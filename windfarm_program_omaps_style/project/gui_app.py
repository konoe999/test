# -*- coding: utf-8 -*-
"""
风电选址助手 GUI（只在“玫瑰图”处做修复；其它逻辑保持）
- 维持：风向抓取 = 原像元×stride（例如 250m×4≈1000m）
- 维持：20m 插值图层仅用于显示
- 维持：固定颜色条轴，避免刷新后主图变小
- 维持：右下实时状态框、导出功能等
- 修复：点击主图显示玫瑰图（采用 inset polar axes），并与“玫瑰指标”联动
"""
from __future__ import annotations

import os, time, random, csv, datetime, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from typing import Optional, Dict, Tuple

import numpy as np

# Tk / Matplotlib
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# GWC（可选）
try:
    from wind_stats import get_gwc_data
    from requests.exceptions import SSLError, ConnectionError, ReadTimeout, HTTPError
except Exception:
    get_gwc_data = None
    SSLError = ConnectionError = ReadTimeout = HTTPError = Exception

# 项目内依赖
from project.src.config import cfg
from project.src.io_kmz import load_polygon, polygon_to_bbox
from project.src.providers.dem_opentopo import fetch_dem_geotiff
from project.alg.flow_field import make_flow_field
from project.alg.layout_engine import greedy_layout, get_last_turbine_lonlat
from project.alg.wake_models import meters_per_degree

# 20m 工具（仅显示）
try:
    from project.alg.grid20 import build_grid20, interp_to_grid
except Exception:
    def build_grid20(*args, **kwargs):
        raise RuntimeError("缺少 project.alg.grid20；请把 grid20.py 放到 project/alg/ 下。")
    def interp_to_grid(*args, **kwargs):
        raise RuntimeError("缺少 project.alg.grid20；请把 grid20.py 放到 project/alg/ 下。")

ATTRIB = "© OpenStreetMap contributors | OpenTopography | GWC"


class BgRunner:
    def __init__(self, app):
        self.app = app
        self.thread: Optional[threading.Thread] = None
        self.cancel = False
    def run(self, fn, done):
        if self.thread and self.thread.is_alive():
            return
        self.cancel = False
        def _wrap():
            err = None
            try:
                fn()
            except Exception as e:
                err = e
            finally:
                self.app.after(0, lambda: done(err))
        self.thread = threading.Thread(target=_wrap, daemon=True)
        self.thread.start()
    def stop(self):
        self.cancel = True


def human_int(n: int) -> str:
    return f"{n:,}".replace(",", "_")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        # UI 基础
        try:
            self.tk.call("tk", "scaling", 1.0)
            tkfont.nametofont("TkDefaultFont").configure(size=12)
            ttk.Style(self).configure(".", font=tkfont.nametofont("TkDefaultFont"))
        except Exception:
            pass
        self.title("风电选址助手 — 20m 网格版")

        # ---- 状态 ----
        self.aoi_poly: Optional[np.ndarray] = None

        # 风速（原）
        self.speed_tif: Optional[str] = None
        self.speed_arr: Optional[np.ndarray] = None
        self.speed_bounds: Optional[Tuple[float,float,float,float]] = None
        self.grid_edges: Optional[Dict[str, np.ndarray]] = None
        self.grid_shape: Optional[Tuple[int,int]] = None

        # DEM（原）
        self.dem_tif: Optional[str] = None
        self.dem_arr: Optional[np.ndarray] = None
        self.dem_bounds: Optional[Tuple[float,float,float,float]] = None

        # 20m 显示层
        self.grid20_edges = None
        self.grid20_shape = None
        self.grid20_bounds = None
        self.speed20_arr = None
        self.dem20_arr = None

        # 风向/抽样网格（原像元×stride）
        self.dir_u = None
        self.dir_v = None
        self.rose_db: Dict[Tuple[int,int], dict] = {}
        self.click_grid_edges = None
        self.click_grid_shape = None
        self.selected_cell = None

        # 流场/排机
        self.V0 = self.FU = self.FV = None
        self.turbines = []

        # UI 变量
        self.var_layer = tk.StringVar(value="风速")
        self.var_showgrid = tk.BooleanVar(value=True)
        self.var_rose_mode = tk.StringVar(value="风向频率")

        self.var_h = tk.StringVar(value="100")
        self.var_z0 = tk.StringVar(value="0.1")
        self.var_stride = tk.IntVar(value=4)
        self.var_workers = tk.IntVar(value=8)
        self.var_cache = tk.BooleanVar(value=True)

        self.var_dem_key = tk.StringVar(value=cfg.OPENTOPO_API_KEY)
        self.var_demtype = tk.StringVar(value=cfg.OPENTOPO_DEMTYPE)
        self.var_tiledeg = tk.DoubleVar(value=cfg.OPENTOPO_MAX_TILE_DEG)

        self.var_n_turbs = tk.IntVar(value=20)
        self.var_D = tk.DoubleVar(value=220.0)
        self.var_spacingD = tk.DoubleVar(value=3.0)
        self.var_Ct = tk.DoubleVar(value=0.8)
        self.var_k = tk.DoubleVar(value=0.05)

        # 绘图与日志
        self.rose_ax = None
        self._cb = None
        self.runner = BgRunner(self)

        self._build()

    # ---------------- UI 构建 ----------------
    def _build(self):
        left = ttk.Frame(self); left.pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=6)

        # AOI
        faoi = ttk.LabelFrame(left, text="厂区 AOI (KML/KMZ)"); faoi.pack(fill=tk.X, pady=6)
        self.lbl_aoi = ttk.Label(faoi, text="未选择…", width=24)
        ttk.Button(faoi, text="选择 AOI", command=self.on_pick_aoi).grid(row=0, column=0, sticky="we", padx=4, pady=2)
        self.lbl_aoi.grid(row=0, column=1, sticky="w")

        # 风速
        fs = ttk.LabelFrame(left, text="风速（本地 GeoTIFF）"); fs.pack(fill=tk.X, pady=6)
        ttk.Button(fs, text="加载风速 GeoTIFF（裁剪到 AOI）", command=self.on_load_local_speed)\
            .grid(row=0, column=0, columnspan=2, sticky="we", padx=4, pady=2)

        # 风向（GWC）
        fw = ttk.LabelFrame(left, text="风向风玫瑰（GWC）"); fw.pack(fill=tk.X, pady=6)
        ttk.Label(fw, text="高度(m)").grid(row=0, column=0, sticky="e")
        ttk.Entry(fw, textvariable=self.var_h, width=8).grid(row=0, column=1, sticky="w")
        ttk.Label(fw, text="z0(m)").grid(row=0, column=2, sticky="e")
        ttk.Entry(fw, textvariable=self.var_z0, width=8).grid(row=0, column=3, sticky="w")
        ttk.Label(fw, text="抽稀 stride").grid(row=1, column=0, sticky="e")
        ttk.Spinbox(fw, from_=1, to=20, textvariable=self.var_stride, width=8).grid(row=1, column=1, sticky="w", padx=4)
        ttk.Label(fw, text="并发").grid(row=1, column=2, sticky="e")
        ttk.Spinbox(fw, from_=1, to=64, textvariable=self.var_workers, width=8).grid(row=1, column=3, sticky="w", padx=4)
        ttk.Checkbutton(fw, text="启用磁盘缓存（可续跑）", variable=self.var_cache).grid(row=2, column=0, columnspan=4, sticky="w", padx=4, pady=2)
        ttk.Button(fw, text="开始批量抓风向（按像元×stride）", command=self.on_fetch_wind_dirs)\
            .grid(row=3, column=0, columnspan=4, sticky="we", padx=4, pady=6)

        # DEM
        fdem = ttk.LabelFrame(left, text="DEM（OpenTopography）"); fdem.pack(fill=tk.X, pady=6)
        ttk.Label(fdem, text="API Key").grid(row=0, column=0, sticky="e")
        ttk.Entry(fdem, textvariable=self.var_dem_key, width=28).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(fdem, text="类型").grid(row=0, column=2, sticky="e")
        ttk.Combobox(fdem, values=("COP30", "SRTMGL3", "SRTMGL1"),
                     textvariable=self.var_demtype, width=10, state="readonly").grid(row=0, column=3, sticky="w", padx=2)
        ttk.Label(fdem, text="分块(°)").grid(row=1, column=2, sticky="e")
        ttk.Entry(fdem, textvariable=self.var_tiledeg, width=12).grid(row=1, column=3, sticky="w", padx=2)
        ttk.Button(fdem, text="获取 DEM", command=self.on_fetch_dem)\
            .grid(row=1, column=0, columnspan=2, sticky="we", padx=4, pady=2)

        # 图层/显示
        disp = ttk.LabelFrame(left, text="图层 / 显示 / 玫瑰"); disp.pack(fill=tk.X, pady=6)
        ttk.Label(disp, text="图层").grid(row=0, column=0, sticky="e")
        cmb = ttk.Combobox(disp, values=("风速","DEM","叠加","风速(20m)","DEM(20m)"),
                           textvariable=self.var_layer, state="readonly", width=12)
        cmb.grid(row=0, column=1, sticky="w", padx=4)
        cmb.bind("<<ComboboxSelected>>", lambda e: self._redraw())
        ttk.Checkbutton(disp, text="显示网格", variable=self.var_showgrid, command=self._on_toggle_redraw)\
            .grid(row=0, column=2, sticky="we", padx=4)
        ttk.Label(disp, text="玫瑰指标").grid(row=1, column=0, sticky="e")
        ttk.Combobox(disp, values=("风向频率","能量(≈v³)"), textvariable=self.var_rose_mode,
                     state="readonly", width=12).grid(row=1, column=1, sticky="w", padx=4)
        ttk.Button(disp, text="清除选中/玫瑰", command=self._clear_selection)\
            .grid(row=1, column=2, sticky="we", padx=4)
        ttk.Button(disp, text="导出格点 CSV", command=self.on_export_grid_csv)\
            .grid(row=1, column=3, sticky="we", padx=4)

        # 流场 / 排机
        fl = ttk.LabelFrame(left, text="流场 / 尾流 / 自动排机"); fl.pack(fill=tk.X, pady=6)
        ttk.Label(fl, text="台数").grid(row=0, column=0, sticky="e")
        ttk.Entry(fl, textvariable=self.var_n_turbs, width=8).grid(row=0, column=1, sticky="w")
        ttk.Label(fl, text="D(m)").grid(row=0, column=2, sticky="e")
        ttk.Entry(fl, textvariable=self.var_D, width=8).grid(row=0, column=3, sticky="w")
        ttk.Label(fl, text="最小间距(D)").grid(row=1, column=0, sticky="e")
        ttk.Entry(fl, textvariable=self.var_spacingD, width=8).grid(row=1, column=1, sticky="w")
        ttk.Label(fl, text="Ct").grid(row=1, column=2, sticky="e")
        ttk.Entry(fl, textvariable=self.var_Ct, width=8).grid(row=1, column=3, sticky="w")
        ttk.Button(fl, text="预览流场（抽样网格）", command=self.on_preview_flow)\
            .grid(row=2, column=0, columnspan=2, sticky="we", padx=4, pady=2)
        ttk.Button(fl, text="自动排机（贪心+Jensen）", command=self.on_auto_layout)\
            .grid(row=3, column=0, columnspan=4, sticky="we", padx=4, pady=6)
        ttk.Button(fl, text="导出机位 CSV", command=self.on_export_layout)\
            .grid(row=4, column=0, columnspan=2, sticky="we", padx=4, pady=2)
        ttk.Button(fl, text="导出机位 KMZ", command=self.on_export_layout_kmz)\
            .grid(row=4, column=2, columnspan=2, sticky="we", padx=4, pady=2)

        # 右侧图窗
        right = ttk.Frame(self); right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=cfg.FIG_SIZE)
        self.ax = self.fig.add_subplot(111)
        # 固定主图 + 固定颜色条轴（不挤压）
        self.ax.set_position([0.08, 0.12, 0.78, 0.80])
        self._ax_pos0 = self.ax.get_position()
        self.cax = self.fig.add_axes([0.88, 0.12, 0.02, 0.80]); self.cax.set_visible(False)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        # ---- 玫瑰：绑定点击（只加这一行） ----
        self.canvas.mpl_connect("button_press_event", self.on_click_map)

        bar = ttk.Frame(right); bar.pack(fill=tk.X)
        self.prog = ttk.Progressbar(bar, mode="indeterminate", length=260)
        self.prog.pack(side=tk.LEFT, padx=6, pady=6)
        self.btn_cancel = ttk.Button(bar, text="取消", command=self.on_cancel, state="disabled")
        self.btn_cancel.pack(side=tk.LEFT, padx=4)

        # 状态框
        logf = ttk.Frame(right); logf.pack(fill=tk.BOTH, padx=6, pady=(2,6))
        self.txt = tk.Text(logf, height=4, wrap="none")
        self.txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb = ttk.Scrollbar(logf, orient="vertical", command=self.txt.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt.configure(yscrollcommand=sb.set)

        self._redraw()

    # ---------------- utils ----------------
    def log(self, msg: str):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}\n"
        print(line.strip())
        try:
            self.txt.configure(state="normal")
            self.txt.insert(tk.END, line)
            self.txt.see(tk.END)
        except Exception:
            pass

    def _busy(self, flag: bool):
        if flag:
            self.btn_cancel.config(state="normal"); self.prog.start(12)
        else:
            self.btn_cancel.config(state="disabled"); self.prog.stop()

    def on_cancel(self):
        self.runner.stop(); self.log("已请求取消")

    def _cache_dir(self) -> Path:
        d = Path.home() / ".gwa_cache" / "rose"; d.mkdir(parents=True, exist_ok=True); return d
    def _rose_key(self, lat: float, lon: float, h: float, z0: float) -> str:
        return f"rose_h{int(round(float(h)))}_z{float(z0):.2f}_lat{lat:.6f}_lon{lon:.6f}.npz"
    def _rose_get(self, lat: float, lon: float, h: float, z0: float):
        if not self.var_cache.get(): return None
        p = self._cache_dir() / self._rose_key(lat, lon, h, z0)
        if p.exists():
            try:
                data = np.load(p, allow_pickle=True)
                return {k: data[k] for k in data.files}
            except Exception: return None
        return None
    def _rose_put(self, lat: float, lon: float, h: float, z0: float, stats: dict):
        if not self.var_cache.get(): return
        p = self._cache_dir() / self._rose_key(lat, lon, h, z0)
        try:
            np.savez_compressed(p, **{k: np.asarray(v) for k, v in stats.items()})
        except Exception: pass

    # ---------------- 20m 显示层 ----------------
    def _ensure_20m_layers(self):
        if self.aoi_poly is None: return
        if self.grid20_edges is None:
            self.grid20_edges, self.grid20_shape, self.grid20_bounds = build_grid20(self.aoi_poly, res_m=20.0)
        if (self.speed_arr is not None) and (self.speed20_arr is None):
            self.speed20_arr = interp_to_grid(self.speed_arr, self.speed_bounds, self.grid20_edges)
        if (self.dem_arr is not None) and (self.dem20_arr is None):
            self.dem20_arr = interp_to_grid(self.dem_arr, self.dem_bounds, self.grid20_edges)
        # —— 关键：用 20m 风速的 shape + bounds 重建一套严格匹配的 edges ——
        if (self.speed20_arr is not None) and (self.grid20_bounds is not None):
            fixed = self._rebuild_edges_from_arr_and_bounds(self.speed20_arr, self.grid20_bounds)
            if fixed is not None:
                self.grid20_edges = fixed

    def _rebuild_edges_from_arr_and_bounds(self, arr, bounds):
        """用数组形状 + (minx,maxx,miny,maxy) 重建一套严格匹配的 edges。"""
        import numpy as np
        if arr is None or bounds is None:
            return None
        minx, maxx, miny, maxy = map(float, bounds)
        H, W = map(int, np.asarray(arr).shape[:2])
        ex = np.linspace(minx, maxx, W + 1)
        ey = np.linspace(miny, maxy, H + 1)
        dx = (maxx - minx) / W
        dy = (maxy - miny) / H
        return {"x": ex, "y": ey, "dx": dx, "dy": dy,
                "minx": minx, "maxx": maxx, "miny": miny, "maxy": maxy}

    # ---------------- 玫瑰/风向 ----------------
    def _fetch_point_rose(self, lat: float, lon: float, height_m: float, z0: float):
        ds = self._fetch_gwc_cached(lat, lon)
        sectors = None
        if isinstance(ds, dict):
            for k in ("sectors_deg","sectors","dir_deg","directions"):
                if k in ds: sectors = np.asarray(ds[k], float); break
        if sectors is None:
            n = len(ds.get("freq", [])) if isinstance(ds, dict) else 16
            sectors = np.linspace(0, 360, num=n, endpoint=False)
        freq = np.asarray(ds.get("freq", np.ones_like(sectors)/len(sectors)), float)
        ws_ms = ds.get("ws_ms") if isinstance(ds, dict) else None
        if ws_ms is not None:
            ws_ms = np.asarray(ws_ms, float); mean_ms = float(np.nansum(freq * ws_ms))
        else:
            mean_ms = float(ds.get("mean_ms", np.nan)) if isinstance(ds, dict) else np.nan
        th = np.deg2rad(sectors)
        u = np.nansum(freq * np.sin(th))          # 来向 → (sinD, -cosD)
        v = np.nansum(freq * (-np.cos(th)))
        return {"sectors_deg": sectors, "freq": freq, "mean_ms": mean_ms,
                "u": float(u), "v": float(v), "height_m": float(height_m), "z0": float(z0)}


    @lru_cache(maxsize=2048)
    def _fetch_gwc_cached(self, lat: float, lon: float):
        if get_gwc_data is None:
            raise RuntimeError("缺少 wind-stats：请安装 pip install wind-stats xarray pint requests")
        last = None
        for k in range(1, 6):
            try:
                time.sleep(random.random()*0.01)
                return get_gwc_data(float(lat), float(lon))
            except (SSLError, ConnectionError, ReadTimeout, HTTPError) as e:
                last = e; time.sleep(min(5.0, 0.5*(k**1.5)) + random.random()*0.3)
            except Exception as e:
                last = e; break
        raise last

    # ---------------- AOI & 栅格 ----------------
    def on_pick_aoi(self):
        path = filedialog.askopenfilename(title="选择 AOI (KML/KMZ)", filetypes=[("KML/KMZ","*.kml *.kmz")])
        if not path: return
        try:
            self.aoi_poly = load_polygon(path)
            self.lbl_aoi.config(text=os.path.basename(path))
            self.log("AOI 加载成功")
            self._ensure_20m_layers()
            self._redraw()
        except Exception as e:
            messagebox.showerror("AOI 失败", str(e))

    def _load_raster(self, path):
        import rasterio
        with rasterio.open(path) as ds:
            arr = ds.read(1, masked=True)
            bounds = (ds.bounds.left, ds.bounds.right, ds.bounds.bottom, ds.bounds.top)
        return arr, bounds

    def _load_speed_tif_cropped(self, path, aoi_poly):
        import rasterio
        from rasterio.mask import mask
        coords = [(float(x), float(y)) for x, y in aoi_poly]
        if coords[0] != coords[-1]: coords.append(coords[0])
        shapes = [{"type":"Polygon", "coordinates":[coords]}]
        max_pix = getattr(cfg, "MAX_PREVIEW_PIX", 8_000_000)
        with rasterio.open(path) as ds:
            out, tfm = mask(ds, shapes, crop=True, filled=True, nodata=np.nan)
            arr = out[0]
            H0, W0 = arr.shape
            left = tfm.c; top = tfm.f; dx = tfm.a; dy = -tfm.e
            minx = left; maxx = left + dx*W0; maxy = top; miny = top - dy*H0
            if H0*W0 > max_pix:
                k = int(np.ceil(np.sqrt((H0*W0)/float(max_pix)))); arr = arr[::k, ::k]
            H, W = arr.shape
            edges_x = np.linspace(minx, maxx, W+1); edges_y = np.linspace(miny, maxy, H+1)
            return np.ma.masked_invalid(arr), (minx, maxx, miny, maxy), edges_x, edges_y

    def on_load_local_speed(self):
        if self.aoi_poly is None:
            messagebox.showwarning("提示","请先加载 AOI (KML/KMZ)"); return
        path = filedialog.askopenfilename(title="选择本地风速 GeoTIFF", filetypes=[("GeoTIFF","*.tif *.tiff")])
        if not path: return
        try:
            arr, bounds, ex, ey = self._load_speed_tif_cropped(path, self.aoi_poly)
            self.speed_tif = path; self.speed_arr = arr; self.speed_bounds = bounds
            minx,maxx,miny,maxy = bounds; H,W = arr.shape
            dx = (maxx-minx)/W; dy = (maxy-miny)/H
            self.grid_edges = {"x":ex, "y":ey, "dx":dx, "dy":dy, "minx":minx, "maxx":maxx, "miny":miny, "maxy":maxy}
            self.grid_shape = (H, W)
            self.log(f"风速 TIF 已按 AOI 裁切：{os.path.basename(path)} → {H}×{W} 像素")
            self.speed20_arr = None; self._ensure_20m_layers(); self._redraw()
        except Exception as e:
            messagebox.showerror("风速加载失败", str(e))

    def on_fetch_dem(self):
        """获取 DEM（OpenTopography），读取到内存，并更新 20m 显示层。"""
        def job():
            if self.aoi_poly is None:
                raise RuntimeError("请先选择 AOI")
            bbox = polygon_to_bbox(self.aoi_poly)
            key = (self.var_dem_key.get() or "").strip()
            demtype = (self.var_demtype.get() or "").strip()
            tiledeg = float(self.var_tiledeg.get())
            if not key:
                raise RuntimeError("请填写 OpenTopography API Key")
            self.log("开始请求 DEM …")
            outp = os.path.join(os.getcwd(), "dem.tif")
            self.dem_tif = fetch_dem_geotiff(bbox, demtype=demtype, api_key=key, max_deg=tiledeg, out_path=outp)

        def done(err):
            self._busy(False)
            if err:
                messagebox.showerror("DEM 失败", str(err))
                self.log(f"失败: {err}")
            else:
                try:
                    self.dem_arr, self.dem_bounds = self._load_raster(self.dem_tif)
                    self.log(f"DEM 已加载: {self.dem_tif}")
                    self.dem20_arr = None
                    self._ensure_20m_layers()
                except Exception as e:
                    self.log(f"读取 DEM 失败: {e}")
                self._redraw()

        self._busy(True)
        self.runner.run(job, done)

    def on_fetch_wind_dirs(self):
        """保持原逻辑：基于原风速像元网格抽稀（stride）。"""
        def job():
            if self.aoi_poly is None: raise RuntimeError("请先选择 AOI")
            if self.speed_arr is None or self.grid_edges is None:
                raise RuntimeError("请先加载本地风速 TIF（作为抓风向的网格参考）")
            stride = max(1, int(self.var_stride.get())); workers = max(1, int(self.var_workers.get()))
            h_m = float(self.var_h.get() or 100.0); z0_m = float(self.var_z0.get() or 0.1)
            base = self.grid_edges; H0,W0 = self.grid_shape
            rows = np.arange(0, H0, stride); cols = np.arange(0, W0, stride)
            H,W = len(rows), len(cols)
            U = np.full((H,W), np.nan); V = np.full((H,W), np.nan)
            self.rose_db.clear()
            path_poly = MplPath(self.aoi_poly[:, [0,1]])
            tasks = []
            for ii, r in enumerate(rows):
                for jj, c in enumerate(cols):
                    lat_c = base["miny"] + (r + 0.5) * base["dy"]
                    lon_c = base["minx"] + (c + 0.5) * base["dx"]
                    if not path_poly.contains_point((lon_c, lat_c)): continue
                    cached = self._rose_get(lat_c, lon_c, h_m, z0_m)
                    if cached is not None and "freq" in cached:
                        sectors = None
                        for kk in ("sectors_deg","sectors","dir_deg","directions"):
                            if kk in cached: sectors = np.asarray(cached[kk], float); break
                        if sectors is None:
                            n = len(cached.get("freq", [])); sectors = np.linspace(0,360,num=n,endpoint=False)
                        th = np.deg2rad(sectors)
                        U[ii,jj] = float(np.nansum(cached["freq"] * np.sin(th))) 
                        V[ii,jj] = float(np.nansum(cached["freq"] * (-np.cos(th))))
                        self.rose_db[(ii,jj)] = {k:(cached[k].tolist() if hasattr(cached[k],"tolist") else cached[k])
                                                 for k in cached.keys()}
                    else:
                        tasks.append((ii,jj,lat_c,lon_c))
            total = len(tasks); self.log(f"开始批量抓风向：stride={stride} → 任务 {human_int(total)}，并发={workers}")
            done_n = 0; t0 = time.time()
            if total > 0:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futs = {ex.submit(self._fetch_point_rose, lat, lon, h_m, z0_m):(ii,jj,lat,lon)
                            for (ii,jj,lat,lon) in tasks}
                    for fut in as_completed(futs):
                        if self.runner.cancel:
                            for f in futs:
                                try: f.cancel()
                                except Exception: pass
                            return
                        ii,jj,lat,lon = futs[fut]
                        try:
                            stats = fut.result()
                            self._rose_put(lat, lon, h_m, z0_m, stats)
                            U[ii,jj] = float(stats["u"]); V[ii,jj] = float(stats["v"])
                            self.rose_db[(ii,jj)] = stats
                        except Exception: pass
                        done_n += 1
                        if time.time()-t0 > 0.7:
                            self.log(f"… {done_n}/{total} 完成"); t0 = time.time()
            self.dir_u = np.ma.masked_invalid(U); self.dir_v = np.ma.masked_invalid(V)
            ex = base["x"][::stride]; ey = base["y"][::stride]
            if ex[-1] != base["x"][-1]: ex = np.r_[ex, base["x"][-1]]
            if ey[-1] != base["y"][-1]: ey = np.r_[ey, base["y"][-1]]
            self.click_grid_edges = {"x":ex,"y":ey,"dx":ex[1]-ex[0],"dy":ey[1]-ey[0],
                                     "minx":ex[0],"maxx":ex[-1],"miny":ey[0],"maxy":ey[-1]}
            self.click_grid_shape = (len(ey)-1, len(ex)-1)
            self.log(f"风向抓取完成：有效格点 {np.isfinite(U).sum()}/{U.size}")
        def done(err):
            self._busy(False)
            if err: messagebox.showerror("风向抓取失败", str(err))
            else: self._redraw()
        self._busy(True); self.runner.run(job, done)

    # ---------------- 导出 ----------------
    def get_grid_points_in_aoi(self):
        if self.speed_arr is None or self.speed_bounds is None or self.aoi_poly is None:
            raise RuntimeError("缺少风速栅格或 AOI")
        minx,maxx,miny,maxy = self.speed_bounds
        h,w = self.speed_arr.shape
        dx = (maxx-minx)/w; dy = (maxy-miny)/h
        xs = minx + (np.arange(w)+0.5)*dx
        ys = miny + (np.arange(h)+0.5)*dy
        XX,YY = np.meshgrid(xs, ys)
        path_poly = MplPath(self.aoi_poly[:, [0,1]])
        mask = np.zeros((h,w), dtype=bool)
        for i in range(h):
            pts = np.c_[XX[i], YY[i]]
            mask[i] = path_poly.contains_points(pts)
        vv = np.asarray(np.ma.filled(self.speed_arr, np.nan))
        return np.c_[XX[mask], YY[mask], vv[mask]]

    def on_export_grid_csv(self):
        try:
            pts = self.get_grid_points_in_aoi()
        except Exception as e:
            messagebox.showerror("导出失败", str(e)); return
        path = filedialog.asksaveasfilename(title="保存格点 CSV", defaultextension=".csv",
                                            filetypes=[("CSV","*.csv")], initialfile="speed_grid_in_aoi.csv")
        if not path: return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["lon","lat","v_ms"]); w.writerows(pts.tolist())
        self.log(f"已导出格点 CSV: {path}（{len(pts)} 行）")

    def on_export_layout(self):
        if not self.turbines or self.click_grid_edges is None:
            messagebox.showwarning("提示", "暂无机位，请先自动排机"); return
        path = filedialog.asksaveasfilename(title="导出机位 CSV", defaultextension=".csv",
                                            filetypes=[("CSV","*.csv")], initialfile="turbine_layout.csv")
        if not path: return
        gx = self.click_grid_edges["x"]; gy = self.click_grid_edges["y"]
        latlon = [((gy[r]+gy[r+1])/2.0, (gx[c]+gx[c+1])/2.0) for (r,c) in self.turbines]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["lat","lon"]); w.writerows([(lat, lon) for lat,lon in latlon])
        self.log(f"机位 CSV 已导出：{path}")

    def _save_layout_kmz(self, kmz_path: str):
        gx = self.click_grid_edges["x"]; gy = self.click_grid_edges["y"]
        try:
            _pts = get_last_turbine_lonlat()
        except Exception:
            _pts = []
        if _pts:
            turbs_lonlat = [(float(lon), float(lat)) for (lon,lat,_) in _pts]
        else:
            turbs_lonlat = [((gx[c]+gx[c+1])/2.0, (gy[r]+gy[r+1])/2.0) for (r,c) in self.turbines]
        aoi_coords = None
        if self.aoi_poly is not None and len(self.aoi_poly) >= 3:
            coords = [(float(x), float(y)) for x,y in self.aoi_poly]
            if coords[0] != coords[-1]: coords.append(coords[0])
            aoi_coords = " ".join([f"{x:.8f},{y:.8f},0" for x,y in coords])
        name = "Turbine Layout"; parts = []
        parts.append('<?xml version="1.0" encoding="UTF-8"?>')
        parts.append('<kml xmlns="http://www.opengis.net/kml/2.2">'); parts.append("<Document>")
        parts.append(f"<name>{name}</name>")
        parts += [
            '<Style id="sty_turbine">'
            '  <IconStyle><scale>1.1</scale>'
            '    <Icon><href>http://maps.google.com/mapfiles/kml/paddle/red-circle.png</href></Icon>'
            '  </IconStyle>'
            '  <LabelStyle><scale>0.8</scale></LabelStyle>'
            '</Style>',
            '<Style id="sty_aoi">'
            '  <LineStyle><color>ff00A5FF</color><width>2</width></LineStyle>'
            '  <PolyStyle><color>3300A5FF</color></PolyStyle>'
            '</Style>',
        ]
        parts.append("<Folder><name>Turbines</name>")
        for i,(lon,lat) in enumerate(turbs_lonlat,1):
            parts.append("<Placemark>"
                         f"<name>T{i:03d}</name>"
                         "<styleUrl>#sty_turbine</styleUrl>"
                         "<Point>"
                         f"<coordinates>{lon:.8f},{lat:.8f},0</coordinates>"
                         "</Point>"
                         "</Placemark>")
        parts.append("</Folder>")
        if aoi_coords is not None:
            parts.append("<Placemark><name>AOI</name><styleUrl>#sty_aoi</styleUrl>"
                         "<Polygon><outerBoundaryIs><LinearRing>"
                         f"<coordinates>{aoi_coords}</coordinates>"
                         "</LinearRing></outerBoundaryIs></Polygon></Placemark>")
        parts.append("</Document></kml>")
        import zipfile
        with zipfile.ZipFile(kmz_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("doc.kml", "".join(parts))
        self.log(f"机位 KMZ 已导出：{kmz_path}")

    def on_export_layout_kmz(self):
        if not self.turbines or self.click_grid_edges is None:
            messagebox.showwarning("提示", "暂无机位，请先自动排机"); return
        path = filedialog.asksaveasfilename(title="导出机位 KMZ", defaultextension=".kmz",
                                            filetypes=[("KMZ","*.kmz")], initialfile="turbine_layout.kmz")
        if not path: return
        try:
            self._save_layout_kmz(path)
        except Exception as e:
            messagebox.showerror("KMZ 导出失败", str(e))

    # ---------------- 玫瑰：点击显示（只改这块） ----------------
    def _clear_selection(self):
        self.selected_cell = None
        if getattr(self, "rose_ax", None) is not None:
            try: self.rose_ax.remove()
            except Exception: pass
            self.rose_ax = None
        self._redraw()

    def on_click_map(self, event):
        """在抽样风向网格内点击，显示嵌入式风玫瑰小面板。"""
        if event.inaxes != self.ax:  # 仅响应主图
            return
        if self.click_grid_edges is None or self.click_grid_shape is None:
            return

        ge = self.click_grid_edges
        H, W = self.click_grid_shape
        x, y = float(event.xdata), float(event.ydata)
        if not (ge["minx"] <= x <= ge["maxx"] and ge["miny"] <= y <= ge["maxy"]):
            return

        col = int(np.clip((x - ge["minx"]) / ge["dx"], 0, W - 1))
        row = int(np.clip((y - ge["miny"]) / ge["dy"], 0, H - 1))
        self.selected_cell = (row, col)

        stats = self.rose_db.get((row, col))
        if stats is None:
            # 该格点没有抓到（可能不在 AOI），仅刷新选框
            self._redraw()
            return

        lon = ge["minx"] + (col + 0.5) * ge["dx"]
        lat = ge["miny"] + (row + 0.5) * ge["dy"]
        self._redraw()
        self._draw_inset_rose(stats, lon=lon, lat=lat)
        self.canvas.draw_idle()

    
    
    def _draw_inset_rose(self, stats, lon, lat):
        """在主图 **外侧** 显示风玫瑰，不遮挡地图。
        规则：优先放在颜色条（cax）右侧；若放不下，则贴在主图右侧空白。
        极坐标：0°=北，顺时针；频率/能量占比与 UI 联动。
        """
        # 清理旧的小面板
        if getattr(self, "rose_ax", None) is not None:
            try: self.rose_ax.remove()
            except Exception: pass
            self.rose_ax = None

        def get_array(keys, default=None, cast=float):
            for k in keys:
                if k in stats and stats[k] is not None:
                    try:
                        arr = np.asarray(stats[k], dtype=cast)
                        if arr.size > 0:
                            return arr
                    except Exception:
                        pass
            return np.asarray(default, dtype=cast) if default is not None else None

        # 字段兼容
        sectors_deg = get_array(["sectors_deg","sectors","dir_deg","directions","wd_deg"])
        freq = get_array(["freq","frequency","p","fi","prob","fraction"])
        energy_share = get_array(["energy_share","Eshare"])
        ws = get_array(["ws_ms","wspd_ms","ws_mean_ms"])

        if sectors_deg is None:
            if freq is not None and freq.size > 0:
                n = int(freq.size); sectors_deg = np.linspace(0, 360, num=n, endpoint=False)
            else:
                return
        if freq is None or freq.size == 0:
            freq = np.ones_like(sectors_deg, dtype=float) / len(sectors_deg)
        if energy_share is None or energy_share.size == 0:
            if ws is not None and ws.size == freq.size:
                es = freq * (ws ** 3.0); s = np.nansum(es)
                energy_share = es / s if s > 0 else es
            else:
                energy_share = freq

        use_energy = (self.var_rose_mode.get() == "能量(≈v³)")
        values = energy_share if use_energy else freq

        deg = np.asarray(sectors_deg, float)
        if deg.size >= 2:
            d = np.diff(np.r_[deg, deg[0]+360.0])
            width = np.deg2rad(np.nanmedian(d))
        else:
            width = np.deg2rad(360.0)
        theta = np.deg2rad(deg)

        # ----- 位置计算（图窗外侧）-----
        # 目标：不遮挡主图。优先把玫瑰放到颜色条右侧。
        fig_w = 1.0
        # 尝试使用 cax 的位置；若 cax 不可见则用主图位置
        try:
            cpos = self.cax.get_position()
            x_anchor = cpos.x1 + 0.02
            y_top = cpos.y1
            y_bot = cpos.y0
            max_h = y_top - y_bot
        except Exception:
            apos = self.ax.get_position()
            x_anchor = apos.x1 + 0.02
            y_top = apos.y1
            y_bot = apos.y0
            max_h = y_top - y_bot

        w = 0.12  # 玫瑰宽度（图百分比）
        h = min(0.42, max_h)  # 高度不超过颜色条高度
        # 若右侧放不下，压缩宽度；若依旧放不下，退回主图右侧（也在外缘，不压主图）
        if x_anchor + w > 0.995:
            w = max(0.08, 0.995 - x_anchor)
        x0 = x_anchor
        if x0 + w > 0.995:
            # 极端情况下，把它贴在主图右侧内边 0.01，但保持不盖住很多区域：使用边缘窄条
            apos = self.ax.get_position()
            x0 = apos.x1 - 0.01 - w
            if x0 < apos.x1 - 0.14:  # 控制最多侵入 0.14 宽度
                x0 = apos.x1 - 0.14
                w = 0.14
        y0 = y_top - h

        # 创建极坐标轴
        self.rose_ax = self.fig.add_axes([x0, y0, w, h], projection="polar")
        self.rose_ax.set_theta_zero_location("N")
        self.rose_ax.set_theta_direction(-1)  # 顺时针
        self.rose_ax.bar(theta, values, width=width, alpha=0.78)

        mean_ms = float(stats.get("mean_ms", np.nan))
        if np.isnan(mean_ms) and ws is not None:
            mean_ms = float(np.nansum(freq * ws))
        h_m = int(float(stats.get("height_m", self.var_h.get() or 100.0)))
        self.rose_ax.set_title(f"{lat:.3f},{lon:.3f}\nmean={mean_ms:.2f} m/s @ {h_m}m", fontsize=10)

    # ---------------- 流场/排机 ----------------
    def on_preview_flow(self):
        if self.dir_u is None or self.dir_v is None or self.click_grid_edges is None:
            messagebox.showwarning("提示", "请先批量抓取风向（GWC）"); return
        # 保险：若没记录 shape，则由点击网格边界推断
        if self.click_grid_shape is None and self.click_grid_edges is not None:
            gx = self.click_grid_edges["x"]; gy = self.click_grid_edges["y"]
            self.click_grid_shape = (len(gy) - 1, len(gx) - 1)
        try:
            # ★ 新接口：仅用于可视化；按点击网格形状重采样/单位化
            FU, FV, _ = make_flow_field(self.dir_u, self.dir_v,
                                        target_shape=self.click_grid_shape,
                                        normalize=True)
        except Exception as e:
            messagebox.showerror("流场失败", str(e)); return

        # 缓存一份（仅供再次预览用；排布不依赖 FU/FV）
        self.FU, self.FV = FU, FV

        # 抽稀箭头预览
        self._redraw()
        xs = self.click_grid_edges["x"]; ys = self.click_grid_edges["y"]
        xc = (xs[:-1] + xs[1:]) / 2.0; yc = (ys[:-1] + ys[1:]) / 2.0
        XX, YY = np.meshgrid(xc, yc)
        step = max(1, int(max(self.FU.shape) / 25))
        self.ax.quiver(XX[::step, ::step], YY[::step, ::step],
                       self.FU[::step, ::step], -self.FV[::step, ::step],
                       angles="xy", scale_units="xy", scale=None, alpha=0.75, width=0.002)
        self.canvas.draw(); self.log("流场预览完成（抽样箭头）")


    def _get_wind_rose_for_layout(self):
        """
        返回 (wind_dirs_deg, wind_weights)：
        - 优先使用 GUI 已抓取/缓存的玫瑰集合（self.rose_db）做 AOI 聚合；
        - 若只有选中格，取该格；
        - 若都没有，回退到均匀 12 扇区。
        """
        # 1) AOI 聚合
        if isinstance(self.rose_db, dict) and len(self.rose_db) > 0:
            # 选出第一个样本的扇区，假设其余样本一致；否则统一重采样到 12 扇区
            any_stats = next(iter(self.rose_db.values()))
            sectors = None
            for k in ("sectors_deg", "sectors", "dir_deg", "directions"):
                if k in any_stats:
                    sectors = np.asarray(any_stats[k], float)
                    break
            if sectors is None or sectors.ndim != 1 or sectors.size < 3:
                sectors = np.linspace(0, 360, 12, endpoint=False)
            # 聚合频率（简单平均）
            F = np.zeros_like(sectors, float)
            cnt = 0
            for stats in self.rose_db.values():
                fr = np.asarray(stats.get("freq", None), float) if isinstance(stats, dict) else None
                if fr is None or fr.shape != sectors.shape:
                    continue
                if np.all(~np.isfinite(fr)):
                    continue
                F += np.nan_to_num(fr, nan=0.0, posinf=0.0, neginf=0.0)
                cnt += 1
            if cnt > 0:
                F = F / max(1, cnt)
                sw = F.sum()
                if sw > 0:
                    return sectors.astype(float), (F / sw).astype(float)

        # 2) 有选中格，就用选中格
        if self.selected_cell is not None and isinstance(self.rose_db, dict):
            stats = self.rose_db.get(tuple(self.selected_cell), None)
            if isinstance(stats, dict) and "freq" in stats:
                sectors = None
                for k in ("sectors_deg", "sectors", "dir_deg", "directions"):
                    if k in stats:
                        sectors = np.asarray(stats[k], float)
                        break
                if sectors is not None:
                    F = np.asarray(stats["freq"], float)
                    sw = np.nansum(F)
                    if sw > 0:
                        return sectors.astype(float), (F / sw).astype(float)

        # 3) 兜底：均匀 12 扇区
        sectors = np.linspace(0, 360, 12, endpoint=False)
        weights = np.ones_like(sectors, float) / sectors.size
        return sectors, weights
    def _on_toggle_redraw(self):
        """
        供 Checkbutton/菜单项等直接调用的回调。
        这里不做重逻辑，只负责安全调度一次 _redraw。
        """
        try:
            # 如果 _build 还没把画布/坐标轴建好，就延迟到下一帧
            if not hasattr(self, "canvas") or self.canvas is None:
                self.after(16, self._redraw)  # ~60fps 的一帧延迟
            else:
                self._redraw()
        except Exception:
            try:
                import traceback; traceback.print_exc()
            except Exception:
                pass

    def on_auto_layout(self):
        # —— 只用 20m 风速/DEM + 风向玫瑰（方向+占比）；流场预览(FU/FV)不参与排布 ——
        if self.aoi_poly is None:
            messagebox.showwarning("提示", "请先加载 AOI (KML/KMZ)")
            return
        if self.grid20_edges is None or self.speed20_arr is None or self.dem20_arr is None:
            messagebox.showwarning("提示", "请先生成 20m 图层（风速与 DEM）")
            return

        # GUI 参数
        try:
            n    = int(self.var_n_turbs.get())
            D    = float(self.var_D.get())
            minD = float(self.var_spacingD.get())
            Ct   = float(self.var_Ct.get())
            kexp = float(self.var_k.get())
        except Exception as e:
            messagebox.showerror("参数错误", str(e))
            return

        # —— 强制用风速 shape/bounds重建edges，并重采样DEM到风速shape ——
        try:
            import numpy as np
            from project.alg.grid20 import interp_to_grid
            Hs, Ws = self.speed20_arr.shape
            # 用风速 shape + bounds重建edges
            bounds = getattr(self, "grid20_bounds", None) or getattr(self, "speed_bounds", None)
            if bounds is None:
                raise RuntimeError("缺少20m或风速的bounds，无法重建edges")
            b = tuple(map(float, bounds))
            minx, maxx = sorted((b[0], b[2]))
            miny, maxy = sorted((b[1], b[3]))
            ex = np.linspace(minx, maxx, Ws + 1)
            ey = np.linspace(miny, maxy, Hs + 1)
            self.grid20_edges = {
                "x": ex, "y": ey,
                "dx": (maxx - minx) / Ws, "dy": (maxy - miny) / Hs,
                "minx": minx, "maxx": maxx, "miny": miny, "maxy": maxy,
            }
            # DEM重采样到风速shape
            self.dem20_arr = interp_to_grid(
                self.dem20_arr.filled(np.nan) if hasattr(self.dem20_arr, 'filled') else self.dem20_arr,
                self.dem_bounds, self.grid20_edges)
            # 强制 DEM shape 和风速 shape 完全一致（如有转置，自动 .T）
            if self.dem20_arr.shape != (Hs, Ws):
                if self.dem20_arr.shape == (Ws, Hs):
                    self.dem20_arr = self.dem20_arr.T
                else:
                    raise RuntimeError(f"DEM重采样后 shape 异常: {self.dem20_arr.shape}, 期望 {(Hs, Ws)}")
            Hd, Wd = self.dem20_arr.shape
            Ey = len(self.grid20_edges["y"]) - 1
            Ex = len(self.grid20_edges["x"]) - 1
            # 最终断言三者shape一致
            assert (Hs, Ws) == (Hd, Wd) == (Ey, Ex), \
                f"20m shape不一致：V0{(Hs, Ws)} DEM{(Hd, Wd)} EDGES{(Ey, Ex)}"
        except Exception as e:
            messagebox.showerror("edges校验/重建失败", str(e))
            return

        # 取风向玫瑰（方向+占比）
        def _get_wind_rose_for_layout():
            import numpy as np
            if isinstance(self.rose_db, dict) and len(self.rose_db) > 0:
                any_stats = next(iter(self.rose_db.values()))
                sectors = None
                for k in ("sectors_deg", "sectors", "dir_deg", "directions"):
                    if isinstance(any_stats, dict) and (k in any_stats):
                        sectors = np.asarray(any_stats[k], float)
                        break
                if sectors is None or sectors.ndim != 1 or sectors.size < 3:
                    sectors = np.linspace(0, 360, 12, endpoint=False)
                F = np.zeros_like(sectors, float); cnt = 0
                for stats in self.rose_db.values():
                    fr = np.asarray(stats.get("freq", None), float) if isinstance(stats, dict) else None
                    if fr is None or fr.shape != sectors.shape:
                        continue
                    if np.all(~np.isfinite(fr)):
                        continue
                    F += np.nan_to_num(fr, nan=0.0, posinf=0.0, neginf=0.0)
                    cnt += 1
                if cnt > 0:
                    F = F / max(1, cnt)
                    sw = F.sum()
                    if sw > 0:
                        return sectors.astype(float), (F / sw).astype(float)
            if self.selected_cell is not None and isinstance(self.rose_db, dict):
                stats = self.rose_db.get(tuple(self.selected_cell), None)
                if isinstance(stats, dict) and "freq" in stats:
                    sectors = None
                    for k in ("sectors_deg", "sectors", "dir_deg", "directions"):
                        if k in stats:
                            sectors = np.asarray(stats[k], float)
                            break
                    if sectors is not None:
                        F = np.asarray(stats["freq"], float)
                        sw = np.nansum(F)
                        if sw > 0:
                            return sectors.astype(float), (F / sw).astype(float)
            sectors = np.linspace(0, 360, 12, endpoint=False)
            weights = np.ones_like(sectors, float) / sectors.size
            return sectors, weights

        wind_dirs_deg, wind_weights = _get_wind_rose_for_layout()

        # 调用布局引擎（不传 FU/FV）
        try:
            turbines_rc, _ = greedy_layout(
                V0=self.speed20_arr,
                FU=None,
                FV=None,
                click_grid_edges=self.grid20_edges,
                aoi_poly=self.aoi_poly,
                dem_grid=self.dem20_arr,
                n_turbines=n,
                rotor_D=D,
                min_spacing_D=minD,
                Ct=Ct,
                k=kexp,
                wind_dirs_deg=wind_dirs_deg,
                wind_weights=wind_weights,
                dir_sample_mode="bilinear",
            )
        except Exception as e:
            messagebox.showerror("自动排机失败", str(e))
            return

        self.turbines = turbines_rc
        self._redraw()
        try:
            self.log(f"排机完成：共 {len(self.turbines)} 台（20m + 玫瑰；edges 已校验）")
        except Exception:
            pass

    # ---------------- 绘制 ----------------
    def _redraw(self):
        # 复位主图，清空颜色条轴
        try:
            self.ax.set_position(self._ax_pos0)
        except Exception:
            pass
        if hasattr(self, "cax") and self.cax is not None:
            try:
                self.cax.cla()
                self.cax.set_visible(False)
            except Exception:
                pass
        # 移除除 ax/cax/rose_ax 外的多余轴
        for _ax in list(self.fig.axes):
            if (_ax is not self.ax) and (_ax is not self.cax) and (_ax is not getattr(self, 'rose_ax', None)):
                try:
                    _ax.remove()
                except Exception:
                    try:
                        self.fig.delaxes(_ax)
                    except Exception:
                        pass
        self._cb = None
        self.ax.clear()

        layer = (self.var_layer.get() or "风速").strip()
        im = None

        # 原图层
        if layer == "DEM":
            if self.dem_arr is not None and self.dem_bounds is not None:
                im = self.ax.imshow(self.dem_arr, extent=self.dem_bounds, origin="upper", alpha=0.9, cmap="terrain")
        elif layer == "风速":
            if self.speed_arr is not None and self.speed_bounds is not None:
                im = self.ax.imshow(self.speed_arr, extent=self.speed_bounds, origin="upper", alpha=0.9, cmap="viridis")
        elif layer == "叠加":
            if self.dem_arr is not None and self.dem_bounds is not None:
                self.ax.imshow(self.dem_arr, extent=self.dem_bounds, origin="upper", alpha=0.6, cmap="terrain")
            if self.speed_arr is not None and self.speed_bounds is not None:
                im = self.ax.imshow(self.speed_arr, extent=self.speed_bounds, origin="upper", alpha=0.5, cmap="viridis")

        # 20m 显示层
        if layer == "风速(20m)":
            if self.speed20_arr is not None and self.grid20_bounds is not None:
                im = self.ax.imshow(self.speed20_arr, extent=self.grid20_bounds, origin="upper", alpha=0.9, cmap="viridis")
        if layer == "DEM(20m)":
            if self.dem20_arr is not None and self.grid20_bounds is not None:
                im = self.ax.imshow(self.dem20_arr, extent=self.grid20_bounds, origin="upper", alpha=0.9, cmap="terrain")

        # 颜色条（固定 cax，不挤压主图）
        if im is not None:
            label = "Mean wind speed (m/s)" if "风速" in layer else "Elevation (m)"
            try:
                self.cax.set_visible(True)
                self._cb = self.fig.colorbar(im, cax=self.cax, label=label)
            except Exception:
                pass

        # AOI 边界（既支持 ndarray 顶点，也支持 shapely）
        if self.aoi_poly is not None:
            try:
                # ndarray: Nx2
                if hasattr(self.aoi_poly, "ndim"):
                    xs, ys = self.aoi_poly[:, 0], self.aoi_poly[:, 1]
                    self.ax.plot(xs, ys, "orange", lw=1.3)
                else:
                    # shapely Polygon / MultiPolygon
                    from shapely.geometry import Polygon, MultiPolygon
                    import numpy as np
                    if isinstance(self.aoi_poly, Polygon):
                        rings = [np.asarray(self.aoi_poly.exterior.coords, float)]
                    elif isinstance(self.aoi_poly, MultiPolygon):
                        rings = [np.asarray(g.exterior.coords, float) for g in self.aoi_poly.geoms]
                    else:
                        rings = None
                    if rings:
                        for rr in rings:
                            self.ax.plot(rr[:, 0], rr[:, 1], "orange", lw=1.3)
            except Exception:
                pass

        # 网格线：20m 图层优先使用 20m edges，其它用原始 edges
        base = self.grid20_edges if layer in ("风速(20m)", "DEM(20m)") else self.grid_edges
        if self.var_showgrid.get() and base is not None:
            gx, gy = base["x"], base["y"]
            step_x = max(1, len(gx) // 120)
            step_y = max(1, len(gy) // 120)
            self.ax.vlines(gx[::step_x], ymin=base["miny"], ymax=base["maxy"], colors="w", alpha=0.14, lw=0.6)
            self.ax.hlines(gy[::step_y], xmin=base["minx"], xmax=base["maxx"], colors="w", alpha=0.14, lw=0.6)

        # 机位标注（优先使用 20m edges 的格点中心）
        if self.turbines:
            try:
                pts = get_last_turbine_lonlat()
            except Exception:
                pts = []
            if pts:
                for lon, lat, elev in pts:
                    self.ax.plot(lon, lat, "r^", ms=8, mec="k", mfc="red", alpha=0.9)
            else:
                edges_for_pts = self.grid20_edges if getattr(self, "grid20_edges", None) else self.click_grid_edges
                if edges_for_pts is not None:
                    gx = edges_for_pts["x"]; gy = edges_for_pts["y"]
                    for (r, c) in self.turbines:
                        if 0 <= r < len(gy) - 1 and 0 <= c < len(gx) - 1:
                            x = (gx[c] + gx[c + 1]) / 2.0
                            y = (gy[r] + gy[r + 1]) / 2.0
                            self.ax.plot(x, y, "r^", ms=8, mec="k", mfc="red", alpha=0.9)

        self.ax.set_xlabel("Longitude")
        self.ax.set_ylabel("Latitude")
        self.ax.grid(True, alpha=0.3)
        self.ax.text(
            0.01, 0.98, ATTRIB, transform=self.ax.transAxes, fontsize=8, va="top", ha="left",
            bbox=dict(facecolor="white", alpha=0.6, edgecolor="none"),
        )
        self.canvas.draw()

if __name__ == "__main__":
    App().mainloop()
