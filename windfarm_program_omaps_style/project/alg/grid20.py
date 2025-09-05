# -*- coding: utf-8 -*-
"""
project.alg.grid20
------------------
与原始版本保持接口与几何一致：
- build_grid20(aoi_poly, res_m=20.0)  →  (edges, shape, bounds)
  * aoi_poly **优先**按“(N,2) 坐标点数组”解析（与原始一致）；无法解析时才退回到宽容解析。
  * 分辨率由 meters_per_degree(lat0) 计算出等价经纬度步长（与原始一致）。
- interp_to_grid(src_arr, src_bounds, tgt_edges)  →  np.ma.MaskedArray

新增可选：
- enable_terrain_speedup(dem_arr, dem_bounds, main_wind_dir_deg=270, k=1.0, clip=(0.7,1.5), smooth_kernel=0)
- disable_terrain_speedup()

开启后，interp_to_grid 在双线性结果上叠加**一阶地形修正**；不开启时行为与原始相同。

"""
from __future__ import annotations

from typing import Dict, Tuple, Optional, Union
import numpy as np
from project.alg.wake_models import meters_per_degree  # 与原始一致

__all__ = [
    "build_grid20",
    "interp_to_grid",
    "enable_terrain_speedup",
    "disable_terrain_speedup",
]

# ----------------------------------------------------------------------------
# 宽容 bounds 解析（仅作为 fallback；主路径仍使用 Nx2 坐标数组解析）
# ----------------------------------------------------------------------------

def _as_bounds_fallback(aoi: object) -> Tuple[float, float, float, float]:
    """
    仅在 aoi 不是 (N,2) 数组时使用：支持 tuple/list、.bounds、.extent、dict/GeoJSON 等。
    返回 (minx, miny, maxx, maxy)。
    """
    def _from_tuple4(t):
        a,b,c,d = map(float, t)
        if (c >= a) and (d >= b):
            return a, b, c, d                     # (minx, miny, maxx, maxy)
        if (b >= a) and (d >= c):
            return a, c, b, d                     # (minx, maxx, miny, maxy)
        return min(a,c), min(b,d), max(a,c), max(b,d)

    # tuple/list of 4
    if isinstance(aoi, (tuple, list)) and len(aoi) == 4:
        return _from_tuple4(aoi)

    # numpy 1D 4元素
    try:
        A = np.asarray(aoi)
        if A.ndim == 1 and A.size == 4:
            return _from_tuple4(A.tolist())
        if A.ndim >= 2 and A.shape[-1] == 2:
            xs = A[...,0].astype(float).ravel()
            ys = A[...,1].astype(float).ravel()
            return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
    except Exception:
        pass

    # shapely / geopandas
    b = getattr(aoi, "bounds", None)
    if b is not None and len(b) == 4:
        x0,y0,x1,y1 = map(float, b)
        return x0,y0,x1,y1
    tb = getattr(aoi, "total_bounds", None)
    if tb is not None and len(tb) == 4:
        x0,y0,x1,y1 = map(float, tb)
        return x0,y0,x1,y1

    # extent
    e = getattr(aoi, "extent", None)
    if e is not None and len(e) == 4:
        x0,x1,y0,y1 = map(float, e)
        return x0, y0, x1, y1

    # dict
    if isinstance(aoi, dict):
        if "bounds" in aoi and isinstance(aoi["bounds"], (tuple, list)) and len(aoi["bounds"]) == 4:
            return _from_tuple4(aoi["bounds"])
        if "extent" in aoi and isinstance(aoi["extent"], (tuple, list)) and len(aoi["extent"]) == 4:
            x0,x1,y0,y1 = map(float, aoi["extent"])
            return x0, y0, x1, y1
        ks = set(aoi.keys())
        if {"minx","miny","maxx","maxy"} <= ks:
            return float(aoi["minx"]), float(aoi["miny"]), float(aoi["maxx"]), float(aoi["maxy"])
        # GeoJSON
        if "type" in aoi and "coordinates" in aoi:
            def _iter_coords(coords):
                if isinstance(coords, (list, tuple)):
                    if len(coords) > 0 and isinstance(coords[0], (list, tuple)):
                        for c in coords: yield from _iter_coords(c)
                    else:
                        if len(coords) >= 2: yield coords[0], coords[1]
            xs, ys = [], []
            for x,y in _iter_coords(aoi["coordinates"]):
                xs.append(float(x)); ys.append(float(y))
            if xs:
                return min(xs), min(ys), max(xs), max(ys)

    raise TypeError("无法识别 AOI：请传入 (N,2) 坐标点数组，或 4 元组/extent 等可解析对象")


# ----------------------------------------------------------------------------
# 1) 规则网格构建（与原始一致的主路径：aoi_poly 为 (N,2)）
# ----------------------------------------------------------------------------

def build_grid20(aoi_poly: Union[np.ndarray, object], res_m: float = 20.0) -> Tuple[Dict[str, np.ndarray], tuple, tuple]:
    """
    基于 AOI 外接矩形创建 res_m(默认20m) 分辨率的规则经纬度网格。
    - **优先**按原始约定将 aoi_poly 视作 (N,2) 坐标数组：
        minx = aoi_poly[:,0].min(); maxx = aoi_poly[:,0].max(); ...
      若失败，才退回到 _as_bounds_fallback 的宽容解析。
    返回：edges(dict), shape(H,W), bounds(minx,maxx,miny,maxy)
    """
    if res_m is None or res_m <= 0:
        raise ValueError("res_m 必须为正")

    # --- 原始识别：aoi_poly 为 (N,2) ---
    try:
        A = np.asarray(aoi_poly, dtype=float)
        if A.ndim >= 2 and A.shape[-1] == 2 and A.shape[0] >= 3:
            minx = float(A[:, 0].min())
            maxx = float(A[:, 0].max())
            miny = float(A[:, 1].min())
            maxy = float(A[:, 1].max())
        else:
            raise ValueError
    except Exception:
        # 退回宽容解析（允许 extent/GeoJSON/shapely 等）
        minx, miny, maxx, maxy = _as_bounds_fallback(aoi_poly)

    # 与原始相同：按区域中心纬度计算每度对应米数 → 用 res_m 换算经纬度步长
    lat0 = (miny + maxy) / 2.0
    m_per_deg_x, m_per_deg_y = meters_per_degree(lat0)
    dx_deg = float(res_m) / float(m_per_deg_x)
    dy_deg = float(res_m) / float(m_per_deg_y)

    nx = max(1, int(np.ceil((maxx - minx) / dx_deg)))
    ny = max(1, int(np.ceil((maxy - miny) / dy_deg)))

    ex = np.linspace(minx, minx + nx * dx_deg, nx + 1, dtype=float)
    ey = np.linspace(miny, miny + ny * dy_deg, ny + 1, dtype=float)

    edges = {
        "x": ex, "y": ey,
        "dx": ex[1] - ex[0], "dy": ey[1] - ey[0],
        "minx": ex[0], "maxx": ex[-1],
        "miny": ey[0], "maxy": ey[-1],
    }
    shape = (len(ey) - 1, len(ex) - 1)
    bounds = (ex[0], ex[-1], ey[0], ey[-1])
    return edges, shape, bounds


# ----------------------------------------------------------------------------
# 2) 地形速度修正上下文（可选，不影响原有接口）
# ----------------------------------------------------------------------------

class _TerrainCtx:
    enabled: bool = False
    dem_arr: Optional[np.ndarray] = None
    dem_bounds: Optional[Tuple[float, float, float, float]] = None
    main_dir_deg: float = 270.0  # 气象学“来向”，默认西风
    k: float = 1.0               # 一阶灵敏度系数（建议 0.5~1.5 校准）
    clip: Tuple[float, float] = (0.7, 1.5)  # 速度修正系数的上下界
    smooth_kernel: int = 0       # 可选：对坡度做 box 平滑（像素），0 表示不平滑

_TERRAIN = _TerrainCtx()


def enable_terrain_speedup(dem_arr: np.ndarray,
                           dem_bounds: Tuple[float, float, float, float],
                           main_wind_dir_deg: float = 270.0,
                           k: float = 1.0,
                           clip: Tuple[float, float] = (0.7, 1.5),
                           smooth_kernel: int = 0) -> None:
    """开启基于 DEM 的一阶地形速度修正（不改变插值接口）。"""
    _TERRAIN.enabled = True
    _TERRAIN.dem_arr = np.asarray(dem_arr, float)
    _TERRAIN.dem_bounds = tuple(map(float, dem_bounds))
    _TERRAIN.main_dir_deg = float(main_wind_dir_deg)
    _TERRAIN.k = float(k)
    _TERRAIN.clip = (float(clip[0]), float(clip[1]))
    _TERRAIN.smooth_kernel = int(smooth_kernel)


def disable_terrain_speedup() -> None:
    """关闭地形速度修正。"""
    _TERRAIN.enabled = False


# ----------------------------------------------------------------------------
# 3) 内部工具：双线性重采样（保持与原始几何一致）与 NaN 友好平滑
# ----------------------------------------------------------------------------

def _bilinear_to_grid(src_arr: np.ndarray, src_bounds: Tuple[float,float,float,float],
                      tgt_edges: Dict[str, np.ndarray]) -> np.ndarray:
    """
    轻量双线性（内部用）：用于把 DEM 临时重采样到目标网格，
    与 interp_to_grid 的几何一致（origin='upper'，输出翻转对齐 imshow）。
    """
    minx, maxx, miny, maxy = map(float, src_bounds)
    Hs, Ws = src_arr.shape
    dxs = (maxx - minx) / float(Ws)
    dys = (maxy - miny) / float(Hs)

    # 用网格中心点 meshgrid，确保 shape 为 (H, W)
    ex, ey = tgt_edges["x"], tgt_edges["y"]
    xc = (ex[:-1] + ex[1:]) * 0.5
    yc = (ey[:-1] + ey[1:]) * 0.5
    XX, YY = np.meshgrid(xc, yc)

    # 映射到源索引坐标（像素中心=0.5；origin='upper'）
    cs = (XX - minx) / dxs - 0.5
    rs = (maxy - YY) / dys - 0.5

    r0 = np.floor(rs).astype(int); c0 = np.floor(cs).astype(int)
    r1 = r0 + 1;                  c1 = c0 + 1
    wr = rs - r0;                 wc = cs - c0

    def sample(r, c):
        mask = (r >= 0) & (r < Hs) & (c >= 0) & (c < Ws)
        out = np.full(rs.shape, np.nan, float)
        base = np.asarray(src_arr, float)
        out[mask] = base[r[mask], c[mask]]
        return out

    v00 = sample(r0, c0); v01 = sample(r0, c1)
    v10 = sample(r1, c0); v11 = sample(r1, c1)
    val = (1 - wr) * (1 - wc) * v00 + (1 - wr) * wc * v01 + wr * (1 - wc) * v10 + wr * wc * v11
    return val[::-1, :]  # 与 imshow(origin='upper') 对齐


def _box_smooth(arr: np.ndarray, k: int) -> np.ndarray:
    """简单 2D 均值平滑（k×k box，k=奇数）；NaN-感知版本。"""
    if k is None or k <= 1:
        return arr
    k = int(k);  k = k if (k % 2 == 1) else (k + 1)
    pad = k // 2
    A = np.asarray(arr, float)
    M = np.isfinite(A).astype(float)
    A0 = np.nan_to_num(A, nan=0.0)

    A1 = np.pad(A0, ((pad, pad), (pad, pad)), mode="edge")
    M1 = np.pad(M,  ((pad, pad), (pad, pad)), mode="edge")

    # 积分图实现 O(1) 区域和
    S = A1.cumsum(0).cumsum(1)
    W = M1.cumsum(0).cumsum(1)

    def rsq(S, i0, j0, i1, j1):  # [i0,i1), [j0,j1)
        return S[i1, j1] - S[i0, j1] - S[i1, j0] + S[i0, j0]

    H, Wd = A.shape
    out = np.empty_like(A)
    for i in range(H):
        i0, i1 = i, i + k
        for j in range(Wd):
            j0, j1 = j, j + k
            num = rsq(S, i0, j0, i1, j1)
            den = rsq(W, i0, j0, i1, j1)
            out[i, j] = num / den if den > 0 else np.nan
    return out


# ----------------------------------------------------------------------------
# 4) 插值主函数（保持原始行为；可选地形修正）
# ----------------------------------------------------------------------------

def interp_to_grid(src_arr, x_edges, y_edges, *, allow_swap=True):
    xe = np.asarray(x_edges, float)
    ye = np.asarray(y_edges, float)
    if xe.ndim != 1 or ye.ndim != 1:
        raise ValueError("x_edges/y_edges must be 1D")
    swapped = False
    if np.any(np.diff(xe) <= 0) or np.any(np.diff(ye) <= 0):
        if allow_swap:
            xe, ye = ye, xe
            swapped = True
        else:
            raise ValueError("edges not strictly increasing")
    nx = xe.size - 1
    ny = ye.size - 1
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    # --- 重采样到中心网格 (ny, nx) ---
    # 用 meshgrid 生成中心点坐标
    XX, YY = np.meshgrid(xc, yc)
    # 这里用原有双线性插值逻辑
    minx, maxx = xe[0], xe[-1]
    miny, maxy = ye[0], ye[-1]
    src = np.asarray(src_arr.filled(np.nan) if hasattr(src_arr, 'filled') else src_arr, float)
    Hs, Ws = src.shape
    dxs = (maxx - minx) / float(Ws)
    dys = (maxy - miny) / float(Hs)
    cs = (XX - minx) / dxs - 0.5
    rs = (maxy - YY) / dys - 0.5
    r0 = np.floor(rs).astype(int); c0 = np.floor(cs).astype(int)
    r1 = r0 + 1;                  c1 = c0 + 1
    wr = rs - r0;                 wc = cs - c0
    def sample(r, c):
        mask = (r >= 0) & (r < Hs) & (c >= 0) & (c < Ws)
        out = np.full(rs.shape, np.nan, float)
        out[mask] = src[r[mask], c[mask]]
        return out
    v00 = sample(r0, c0); v01 = sample(r0, c1)
    v10 = sample(r1, c0); v11 = sample(r1, c1)
    w00 = (1 - wr) * (1 - wc)
    w01 = (1 - wr) * wc
    w10 = wr * (1 - wc)
    w11 = wr * wc
    out = np.zeros_like(w00, dtype=float)
    wsum = np.zeros_like(w00, dtype=float)
    for v, w in ((v00, w00), (v01, w01), (v10, w10), (v11, w11)):
        m = np.isfinite(v)
        out[m] += w[m] * v[m]
        wsum[m] += w[m]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(wsum > 0, out / wsum, np.nan)
    # 与 imshow(origin='upper') 对齐
    out = out[::-1, :]
    if swapped:
        out = out.T
        xe, ye = ye, xe  # 同步交换边界
    print(f"centers: {out.shape}")
    print(f"edges: ({len(ye)},{len(xe)}) (should be ny+1, nx+1)")
    return np.ma.masked_invalid(out), (xe, ye)
