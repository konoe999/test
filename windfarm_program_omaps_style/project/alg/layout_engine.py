# -*- coding: utf-8 -*-
"""
layout_engine.py — 20m 网格专用布局引擎（只用 GUI 的 20m 风速/DEM 与风向玫瑰）
--------------------------------------------------------------------------------
- 彻底忽略 1km 风向栅格（FU/FV/wind_dir_edges 等仅保留兼容参数，内部不使用）
- 入口与 GUI 兼容：greedy_layout(V0, FU, FV, click_grid_edges, aoi_poly, dem_grid=..., ...)
- 评分：脊度(crestness) + 各向异性(anisotropy) + 风玫瑰加权暴露(EXP) + 功率z分 + 坡度罚分
- 选点：圆形最小间距（各向同性）+ 玫瑰加权 Jensen 尾流 veto（期望亏损阈值）
- 结果缓存：始终写入 _LAST_TURBINE_LONLAT，GUI 绘制/导出优先使用它
"""
from __future__ import annotations
import math
import numpy as np
from typing import List, Tuple, Sequence, Optional, Dict

__version__ = "ridge-greedy-v0grid-2.2.0"

# ----------------- 小工具 -----------------
def where_am_i() -> str:
    import os
    return os.path.abspath(__file__)

def meters_per_degree(lat_deg: float) -> Tuple[float, float]:
    """近似：给定纬度的经/纬度对应的米/度（WGS84）。"""
    lat = math.radians(lat_deg)
    my = 111132.92 - 559.82*math.cos(2*lat) + 1.175*math.cos(4*lat) - 0.0023*math.cos(6*lat)
    mx = 111412.84*math.cos(lat) - 93.5*math.cos(3*lat) + 0.118*math.cos(5*lat)
    return float(mx), float(my)

_LAST_TURBINE_LONLAT: List[Tuple[float,float,float]] = []

_DEFAULTS: Dict[str, float] = {
    # 评分权重
    "w_crest": 0.35,
    "w_aniso": 0.25,
    "w_exp":   0.20,
    "w_pband": 0.20,
    # 坡度阈值（度）
    "slope_min_deg": 2.0,
    "slope_max_deg": 15.0,
    # 暴露度计算
    "exp_max_dist_m": 1000.0,
    "exp_step_m": 30.0,
    # 候选近脊带（像素半径按 20m 估算，后续按真实 dx/dy 动态换算）
    "ridge_band_m": 120.0,
    # Jensen 期望亏损 veto
    "wake_eps_veto": 0.15,
    # 随机性
    "rand_seed": 0,
    # 亚像元抖动
    "jitter_frac_D": 0.40,
    "jitter_trials": 6,
}

# ----------------- 网格/插值 -----------------
def _make_edges_like(minx: float, maxx: float, miny: float, maxy: float, W: int, H: int):
    ex = np.linspace(minx, maxx, int(W)+1)
    ey = np.linspace(miny, maxy, int(H)+1)
    dx = (maxx - minx) / float(W)
    dy = (maxy - miny) / float(H)
    return {"x": ex, "y": ey, "dx": dx, "dy": dy, "minx": minx, "maxx": maxx, "miny": miny, "maxy": maxy}

def _grid_centers(ex: np.ndarray, ey: np.ndarray):
    # 用网格中心点 meshgrid，确保 shape 为 (H, W)
    xc = (ex[:-1] + ex[1:]) * 0.5
    yc = (ey[:-1] + ey[1:]) * 0.5
    return np.meshgrid(xc, yc)

def _aoi_mask(edges, aoi_poly: np.ndarray, shape: Tuple[int,int]):
    from matplotlib.path import Path as MplPath
    H, W = shape
    # 用网格中心点 meshgrid，确保 shape 一致
    xc = (edges["x"][:-1] + edges["x"][1:]) * 0.5
    yc = (edges["y"][:-1] + edges["y"][1:]) * 0.5
    XX, YY = np.meshgrid(xc, yc)
    path = MplPath(aoi_poly[:, [0,1]])
    return path.contains_points(np.c_[XX.ravel(), YY.ravel()]).reshape(H, W)

def _box_mean(a: np.ndarray, size: int = 3):
    A = np.asarray(a, float)
    if size <= 1:
        return A.copy()
    k = np.ones(int(size), float)/float(size)
    pad = int(size)//2
    Ax = np.pad(A, ((0,0),(pad,pad)), mode="edge")
    Bx = np.apply_along_axis(lambda m: np.convolve(m, k, mode="valid"), 1, Ax)
    By = np.pad(Bx, ((pad,pad),(0,0)), mode="edge")
    C  = np.apply_along_axis(lambda m: np.convolve(m, k, mode="valid"), 0, By)
    return C

def _bilinear_scalar(grid: np.ndarray, edges, lon: float, lat: float) -> float:
    H, W = grid.shape
    dx = edges["dx"]; dy = edges["dy"]
    minx = edges["minx"]; miny = edges["miny"]
    row = (lat - miny) / dy; col = (lon - minx) / dx
    r0 = int(np.floor(row)); c0 = int(np.floor(col))
    r1 = r0 + 1; c1 = c0 + 1
    if r0 < 0 or c0 < 0 or r1 >= H or c1 >= W:
        return float("nan")
    fr = row - r0; fc = col - c0
    v00 = grid[r0,c0]; v01 = grid[r0,c1]; v10 = grid[r1,c0]; v11 = grid[r1,c1]
    v00 = 0.0 if not np.isfinite(v00) else float(v00)
    v01 = 0.0 if not np.isfinite(v01) else float(v01)
    v10 = 0.0 if not np.isfinite(v10) else float(v10)
    v11 = 0.0 if not np.isfinite(v11) else float(v11)
    wa = (1-fr)*(1-fc) if np.isfinite(grid[r0,c0]) else 0.0
    wb = (1-fr)*fc     if np.isfinite(grid[r0,c1]) else 0.0
    wc = fr*(1-fc)     if np.isfinite(grid[r1,c0]) else 0.0
    wd = fr*fc         if np.isfinite(grid[r1,c1]) else 0.0
    wsum = wa+wb+wc+wd
    if wsum <= 0: return float("nan")
    return float((wa*v00 + wb*v01 + wc*v10 + wd*v11)/wsum)

# ----------------- DEM特征 -----------------
def _dem_gradients(DEM: np.ndarray):
    Z = np.asarray(DEM, float)
    Zx = np.zeros_like(Z); Zy = np.zeros_like(Z)
    Zx[:,1:-1] = 0.5*(Z[:,2:] - Z[:,:-2]); Zx[:,0] = Zx[:,1]; Zx[:,-1] = Zx[:,-2]
    Zy[1:-1,:] = 0.5*(Z[2:,:] - Z[:-2,:]); Zy[0,:] = Zy[1,:]; Zy[-1,:] = Zy[-2,:]
    return Zx, Zy

def _dem_hessian(DEM: np.ndarray, smooth_px: int = 2):
    Z = np.asarray(DEM, float)
    if smooth_px and smooth_px>1:
        Z = _box_mean(Z, int(smooth_px))
    Zxx = np.zeros_like(Z); Zyy = np.zeros_like(Z); Zxy = np.zeros_like(Z)
    Zxx[:,1:-1] = Z[:,2:] - 2*Z[:,1:-1] + Z[:,:-2]; Zxx[:,0] = Zxx[:,1]; Zxx[:,-1] = Zxx[:,-2]
    Zyy[1:-1,:] = Z[2:,:] - 2*Z[1:-1,:] + Z[:-2,:]; Zyy[0,:] = Zyy[1,:]; Zyy[-1,:] = Zyy[-2,:]
    Zxy[1:-1,1:-1] = 0.25*(Z[2:,2:] - Z[2:,:-2] - Z[:-2,2:] + Z[:-2,:-2])
    Zxy[0,:] = Zxy[1,:]; Zxy[-1,:] = Zxy[-2,:]; Zxy[:,0] = Zxy[:,1]; Zxy[:,-1] = Zxy[:,-2]
    return Zxx, Zyy, Zxy

def _eigs2(a: np.ndarray, b: np.ndarray, c: np.ndarray):
    tr = a + b; det = a*b - c*c
    tmp = np.sqrt(np.maximum(tr*tr*0.25 - det, 0.0))
    lam1 = tr*0.5 - tmp; lam2 = tr*0.5 + tmp
    return lam1, lam2

def _crestness(DEM: np.ndarray, smooth_px: int, alpha: float = 0.5):
    """基于 Hessian 的“脊度”指标（负主曲率大、次曲率小→接近山脊）。返回 0~1。"""
    Zxx, Zyy, Zxy = _dem_hessian(DEM, smooth_px=smooth_px)
    lam1, lam2 = _eigs2(Zxx, Zyy, Zxy)
    lam1n = -lam1; eps = 1e-12
    R = np.zeros_like(lam1n, float); mask = lam1 < 0
    R[mask] = lam1n[mask] * np.exp(- (lam2[mask]**2) / (alpha*alpha * (lam1n[mask]**2) + eps))
    if np.isfinite(R).any():
        q2, q98 = np.nanpercentile(R[np.isfinite(R)], [2,98])
        if q98 > q2:
            R = (R - q2) / (q98 - q2 + 1e-12)
            R = np.clip(R, 0.0, 1.0)
        else:
            R[:] = 0.0
    return R

def _anisotropy(DEM: np.ndarray, smooth_px: int = 3):
    gx, gy = _dem_gradients(DEM)
    Jxx = _box_mean(gx*gx, smooth_px)
    Jyy = _box_mean(gy*gy, smooth_px)
    Jxy = _box_mean(gx*gy, smooth_px)
    mu1, mu2 = _eigs2(Jxx, Jyy, Jxy)
    aniso = (mu2 - mu1) / (mu2 + mu1 + 1e-12)
    return np.clip(aniso, 0.0, 1.0)

# ----------------- 暴露度（风玫瑰加权） -----------------
def _exp_with_rose(lon: float, lat: float, DEM: np.ndarray, comp_edges, dirs_deg: np.ndarray, weights: np.ndarray,
                   Lmax: float, step: float) -> float:
    """从点位沿各风向的“来向”回溯，统计 0..Lmax 范围是否被更高地形遮挡，越少遮挡越好。"""
    if DEM is None or (dirs_deg is None) or (len(dirs_deg)==0):
        return 0.5
    H0 = _bilinear_scalar(DEM, comp_edges, lon, lat)
    if not np.isfinite(H0): return 0.5
    mx, my = meters_per_degree(lat)
    n_step = max(1, int(np.ceil(Lmax / max(step, 1e-6))))
    E = 0.0
    for th_deg, wi in zip(dirs_deg, weights):
        th = math.radians((270.0 - float(th_deg)) % 360.0)  # 去向轴
        ux, uy = -math.cos(th), -math.sin(th)               # 来向回溯
        ok = 0; tot = 0; x = lon; y = lat
        for _ in range(n_step):
            x += (ux*step)/mx; y += (uy*step)/my
            h = _bilinear_scalar(DEM, comp_edges, x, y)
            tot += 1
            if np.isfinite(h) and h <= H0 + 0.0:
                ok += 1
        ei = 0.5 if tot==0 else float(ok)/float(tot)
        E += float(wi) * ei
    return float(E)

# ----------------- Jensen 尾流 -----------------
def _xmax_jensen(D: float, Ct: float, k: float, deficit_thresh: float) -> float:
    """Jensen 模型下：当期望亏损 >= deficit_THRESH 时的下游最大距离（米）。"""
    eps = max(1e-6, float(deficit_thresh))
    num = 1.0 - math.sqrt(max(0.0, 1.0 - float(Ct)))
    if num <= 0:
        return 0.0
    factor = math.sqrt(num / eps)
    return max(0.0, (float(D) / (2.0*max(1e-6, float(k)))) * (factor - 1.0))

def _in_wake_axis_coords(lon0: float, lat0: float, lon: float, lat: float, th: float):
    mx, my = meters_per_degree(0.5*(lat0+lat))
    dxm = (lon - lon0) * mx; dym = (lat - lat0) * my
    a  =  math.cos(th) * dxm + math.sin(th) * dym
    c_ = -math.sin(th) * dxm + math.cos(th) * dym
    return a, c_

# ----------------- 主入口 -----------------
def greedy_layout(
    V0: np.ndarray,
    FU, FV,
    click_grid_edges: dict,
    aoi_poly: np.ndarray,
    dem_grid: Optional[np.ndarray] = None,
    n_turbines: int = 20,
    rotor_D: float = 220.0,
    min_spacing_D: float = 3.0,
    Ct: float = 0.8,
    k: float = 0.05,
    target_deficit: float = 0.20,
    main_dir_deg: float = 270.0,
    wind_dir_edges=None,
    dir_sample_mode: str = "nearest",
    wind_dirs_deg: Optional[Sequence[float]] = None,
    wind_weights: Optional[Sequence[float]] = None,
    fill_sector_between_dirs: bool = True,
    fan_step_deg: Optional[float] = None,
):
    """
    只在 20m 网格上工作：V0.shape 是唯一分辨率。FU/FV/wind_dir_edges 参数仅为兼容 GUI，不使用。
    风向来自 GUI 风玫瑰（wind_dirs_deg, wind_weights）。
    返回：(turbines_rc: List[(row,col)], Veff: np.ndarray)
    """
    import numpy as np
    import math

    # --- 基础检查 ---
    if V0.ndim != 2:
        raise ValueError(f"V0 must be 2-D array, got {V0.ndim}D")

    ge = click_grid_edges
    gx, gy = ge["x"], ge["y"]
    minx = ge["minx"]; maxx = ge["maxx"]; miny = ge["miny"]; maxy = ge["maxy"]

    # === 形状对齐：以 edges 的像元数为准（先对齐，再造 ge_comp） ===
    Ht, Wt = len(gy) - 1, len(gx) - 1

    # 强制所有输入 shape 一致，防止广播错误
    V0, _ = _coerce_hw(V0, Ht, Wt)
    if dem_grid is not None:
        dem_grid, _ = _coerce_hw(dem_grid, Ht, Wt)
    # 断言 shape 一致
    assert V0.shape == (Ht, Wt), f"V0 shape {V0.shape} != ({Ht},{Wt})"
    if dem_grid is not None:
        assert dem_grid.shape == (Ht, Wt), f"dem_grid shape {dem_grid.shape} != ({Ht},{Wt})"

    # 调试输出：掩膜和数据统计
    print(f"[DEBUG] V0 shape: {V0.shape}, DEM shape: {dem_grid.shape if dem_grid is not None else None}, Edges: ({Ht},{Wt})")
    print(f"[DEBUG] V0 min/max/nan: {np.nanmin(V0)}, {np.nanmax(V0)}, {np.sum(~np.isfinite(V0))}")
    if dem_grid is not None:
        print(f"[DEBUG] DEM min/max/nan: {np.nanmin(dem_grid)}, {np.nanmax(dem_grid)}, {np.sum(~np.isfinite(dem_grid))}")

    # 用对齐后的 H/W 造 ge_comp 与中心点网格
    Hc, Wc = V0.shape  # == (Ht, Wt)
    ge_comp = _make_edges_like(minx, maxx, miny, maxy, W=Wc, H=Hc)
    XXc, YYc = _grid_centers(ge_comp["x"], ge_comp["y"])

    # DEM 对齐/重采样（若提供）
    DEMc = None
    if dem_grid is not None:
        if dem_grid.shape != V0.shape:
            DEMc = np.empty_like(V0, float)
            ge_dem = _make_edges_like(minx, maxx, miny, maxy, W=dem_grid.shape[1], H=dem_grid.shape[0])
            for r in range(Hc):
                lat = YYc[r,0]
                for c in range(Wc):
                    lon = XXc[0,c]
                    DEMc[r,c] = _bilinear_scalar(dem_grid, ge_dem, lon, lat)
        else:
            DEMc = np.asarray(dem_grid, float)

    # AOI 掩膜（你已有 _aoi_mask）
    inside = _aoi_mask(ge_comp, aoi_poly, (Hc, Wc))
    print(f"[DEBUG] inside mask sum: {np.sum(inside)}")

    # —— 统一形状的工具（数值栅格 / 布尔掩膜），强制成 (Ht, Wt) ——
    def _force_hw_val(A, Ht, Wt):
        A = np.asarray(A)
        H, W = A.shape[:2]
        if H == Ht + 1: A = A[:-1, :]
        elif H == Ht - 1: A = np.pad(A, ((0, 1), (0, 0)), mode="edge")
        if W == Wt + 1: A = A[:, :-1]
        elif W == Wt - 1: A = np.pad(A, ((0, 0), (0, 1)), mode="edge")
        H2, W2 = A.shape[:2]
        if (H2, W2) != (Ht, Wt):
            Hc2, Wc2 = min(H2, Ht), min(W2, Wt)
            A = A[:Hc2, :Wc2]
            if Hc2 < Ht or Wc2 < Wt:
                A = np.pad(A, ((0, Ht - Hc2), (0, Wt - Wc2)), mode="edge")
        return A

    def _force_hw_mask(M, Ht, Wt):
        M = np.asarray(M, dtype=bool)
        H, W = M.shape[:2]
        if H == Ht + 1: M = M[:-1, :]
        elif H == Ht - 1: M = np.pad(M, ((0, 1), (0, 0)), mode="edge")
        if W == Wt + 1: M = M[:, :-1]
        elif W == Wt - 1: M = np.pad(M, ((0, 0), (0, 1)), mode="edge")
        H2, W2 = M.shape[:2]
        if (H2, W2) != (Ht, Wt):
            Hc2, Wc2 = min(H2, Ht), min(W2, Wt)
            M = M[:Hc2, :Wc2]
            if Hc2 < Ht or Wc2 < Wt:
                M = np.pad(M, ((0, Ht - Hc2), (0, Wt - Wc2)), mode="edge")
        return M

    # —— 最终对齐到 (Ht, Wt)，防止后续广播报错 ——（★ 注意这里的缩进：与上面 inside 同级）
    V0 = _force_hw_val(V0, Ht, Wt)
    if dem_grid is not None and DEMc is not None:
        DEMc = _force_hw_val(DEMc, Ht, Wt)
    inside = _force_hw_mask(inside, Ht, Wt)

    # ===== 之后才开始逐元素运算 =====
    Vc = np.array(V0, float, copy=True); Vc[~inside] = np.nan
    Veff = Vc.copy()
    print(f"[DEBUG] Vc valid count: {np.sum(np.isfinite(Vc))}")

    lat_ref = 0.5*(miny+maxy); mx_ref, my_ref = meters_per_degree(lat_ref)
    dx_m = mx_ref * ((maxx - minx) / float(Wc))
    dy_m = my_ref * ((maxy - miny) / float(Hc))

    base_mask = inside & np.isfinite(Vc)
    if DEMc is not None:
        base_mask &= np.isfinite(DEMc)
    print(f"[DEBUG] base_mask sum: {np.sum(base_mask)}")

    # 坡度
    slope_deg = None
    if DEMc is not None:
        gx_, gy_ = _dem_gradients(DEMc)
        sx = gx_ / max(dx_m,1e-6); sy = gy_ / max(dy_m,1e-6)
        slope_deg = np.degrees(np.arctan(np.hypot(sx, sy)))

    # 脊度、各向异性、近脊带
    crest = aniso = ridge_band = None
    if DEMc is not None and np.isfinite(DEMc).any():
        crest = _crestness(DEMc, smooth_px=2)
        aniso = _anisotropy(DEMc, smooth_px=3)
        ridge_hot = (crest >= 0.02) & (aniso >= 0.45) & base_mask
        res_m = max(1e-6, min(dx_m, dy_m))
        px = int(max(1, round(_DEFAULTS["ridge_band_m"] / res_m)))
        if px <= 1:
            ridge_band = ridge_hot.copy()
        else:
            ridge_band = np.zeros_like(ridge_hot, bool)
            H, W = ridge_hot.shape
            for di in range(-px, px+1):
                i0 = max(0, -di); i1 = min(H, H-di)
                if i0 >= i1: continue
                shifted = np.zeros_like(ridge_hot, bool)
                shifted[i0:i1,:] = ridge_hot[i0+di:i1+di,:]
                for dj in range(-px, px+1):
                    j0 = max(0, -dj); j1 = min(W, W-dj)
                    if j0 >= j1: continue
                    tmpm = np.zeros_like(shifted, bool)
                    tmpm[:,j0:j1] = shifted[:,j0+dj:j1+dj]
                    ridge_band |= tmpm
        ridge_band &= base_mask
    if ridge_band is None:
        ridge_band = base_mask.copy()

    # 海拔分层（由高到低）
    elev_layers = [(-np.inf, np.inf)]
    if DEMc is not None and np.isfinite(DEMc[base_mask]).any():
        valid_h = DEMc[base_mask]
        qs = np.nanpercentile(valid_h, (97,95,92,90,88,85,80,75,70,65,60,55,50))
        elev_layers = []
        last = np.inf
        for q in qs:
            elev_layers.append((q, last)); last = q

    # 风玫瑰
    if wind_dirs_deg is None or len(wind_dirs_deg) == 0:
        wind_dirs = np.array([float(main_dir_deg)], float)
        wind_wts  = np.array([1.0], float)
    else:
        wind_dirs = np.asarray(wind_dirs_deg, float)
        wind_wts = np.asarray(wind_weights if wind_weights is not None else np.ones_like(wind_dirs), float)
        wind_wts = np.maximum(wind_wts, 0.0)
        sw = wind_wts.sum()
        if sw <= 0: wind_wts[:] = 1.0; sw = wind_wts.sum()
        wind_wts = wind_wts / sw

    rng = np.random.default_rng(int(_DEFAULTS["rand_seed"]))
    xmax = _xmax_jensen(float(rotor_D), float(Ct), float(k), float(target_deficit))

    # 评分函数
    def score_at(r: int, c: int, p_mu: float, p_std: float) -> float:
        lon = XXc[0,c]; lat = YYc[r,0]
        p = (Vc[r,c]**3) if np.isfinite(Vc[r,c]) else np.nan
        z = 0.0 if (not np.isfinite(p) or p_std<=1e-9) else (p - p_mu)/p_std
        s_crest = float(crest[r,c]) if crest is not None and np.isfinite(crest[r,c]) else 0.0
        s_aniso = float(aniso[r,c]) if aniso is not None and np.isfinite(aniso[r,c]) else 0.0
        s_exp = _exp_with_rose(lon, lat, DEMc if DEMc is not None else Vc, ge_comp,
                               dirs_deg=wind_dirs, weights=wind_wts,
                               Lmax=float(_DEFAULTS["exp_max_dist_m"]), step=float(_DEFAULTS["exp_step_m"]))
        pen = 0.0
        if slope_deg is not None and np.isfinite(slope_deg[r,c]):
            s = slope_deg[r,c]
            if s < _DEFAULTS["slope_min_deg"]:  pen += (_DEFAULTS["slope_min_deg"] - s) * 0.05
            if s > _DEFAULTS["slope_max_deg"]:  pen += (s - _DEFAULTS["slope_max_deg"]) * 0.05
        return _DEFAULTS["w_crest"]*s_crest + _DEFAULTS["w_aniso"]*s_aniso + _DEFAULTS["w_exp"]*s_exp + _DEFAULTS["w_pband"]*z - pen

    chosen: List[Tuple[float,float,float]] = []
    turbines_rc: List[Tuple[int,int]] = []

    # 层级由高到低贪心
    for (lo, hi) in elev_layers:
        mask = ridge_band.copy()
        if DEMc is not None and np.isfinite(DEMc).any():
            if np.isfinite(lo): mask &= (DEMc >= lo)
            if np.isfinite(hi): mask &= (DEMc <  hi)
        if slope_deg is not None:
            mask &= (slope_deg >= _DEFAULTS["slope_min_deg"]) & (slope_deg <= _DEFAULTS["slope_max_deg"])
        mask &= np.isfinite(Vc)
        if not np.any(mask):
            continue

        p_band = (Vc[mask]**3)
        p_mu = float(np.nanmean(p_band)) if p_band.size>0 else 0.0
        p_std = float(np.nanstd(p_band)) if p_band.size>0 else 1.0

        # 粗筛：先按静态项（不含暴露）取 Top-N
        s0 = np.full(Vc.shape, -np.inf, float)
        tmp_crest = np.zeros_like(Vc, float) if crest is None else crest
        tmp_aniso = np.zeros_like(Vc, float) if aniso is None else aniso
        z_grid = np.zeros_like(Vc, float)
        if p_std > 1e-9:
            z_grid[mask] = ((Vc[mask]**3) - p_mu) / p_std
        s0[mask] = _DEFAULTS["w_crest"]*tmp_crest[mask] + _DEFAULTS["w_aniso"]*tmp_aniso[mask] + _DEFAULTS["w_pband"]*z_grid[mask]

        idxs = np.argwhere(mask)
        if idxs.size == 0:
            continue
        flat_scores = s0[mask]
        order = np.argsort(flat_scores)[::-1]
        n_pre = int(min(idxs.shape[0], max(5000, int(0.05*idxs.shape[0]))))
        pick = idxs[order[:n_pre]]

        cand_rc: List[Tuple[int,int,float]] = []
        for rr, cc in pick:
            S = score_at(int(rr), int(cc), p_mu, p_std)
            cand_rc.append((int(rr), int(cc), float(S)))
        cand_rc.sort(key=lambda x: x[2], reverse=True)

        tried = 0
        while len(chosen) < int(n_turbines) and tried < len(cand_rc) and len(cand_rc) > 0:
            K = min(40, len(cand_rc))
            scores = np.array([c[2] for c in cand_rc[:K]], float)
            scores = np.where(np.isfinite(scores), scores, -1e9)
            smax = np.max(scores); probs = np.exp(scores - smax)
            if (not np.isfinite(probs).any()) or probs.sum() <= 0:
                break
            idx = np.random.choice(K, p=probs/np.maximum(probs.sum(),1e-12))
            r = int(cand_rc[idx][0]); c = int(cand_rc[idx][1])

            # 圆形最小间距
            lon0 = XXc[0,c]; lat0 = YYc[r,0]
            ok = True
            for (x0,y0,_) in chosen:
                mx, my = meters_per_degree(0.5*(lat0+y0))
                if ((lon0-x0)*mx)**2 + ((lat0-y0)*my)**2 < (min_spacing_D*rotor_D)**2:
                    ok = False; break
            if not ok:
                cand_rc.pop(idx); tried += 1; continue

            # 玫瑰加权 Jensen 尾流 veto
            veto = False
            for (x0,y0,_) in chosen:
                E_delta = 0.0
                for th_deg, wj in zip(wind_dirs, wind_wts):
                    th = math.radians((270.0 - float(th_deg)) % 360.0)  # 去向轴
                    a, c_ = _in_wake_axis_coords(x0, y0, lon0, lat0, th)
                    if a < 0:     continue
                    if a > xmax:  continue
                    R = 0.5*float(rotor_D); r_eff = R + float(k)*a
                    if abs(c_) > r_eff:  continue
                    num = 1.0 - math.sqrt(max(0.0, 1.0 - float(Ct)))
                    delta = num / ((1.0 + 2.0*float(k)*a/float(rotor_D))**2)
                    if delta < 0.0: delta = 0.0
                    E_delta += float(wj) * float(delta)
                if E_delta >= _DEFAULTS["wake_eps_veto"]:
                    veto = True; break
            if veto:
                cand_rc.pop(idx); tried += 1; continue

            # 亚像元抖动（连续 lon/lat）
            best_lon, best_lat = lon0, lat0
            best_S = cand_rc[idx][2]
            mx0, my0 = meters_per_degree(lat0)
            jR = float(_DEFAULTS["jitter_frac_D"]) * float(rotor_D)

            def _score_lonlat(xlon, xlat):
                V_here = _bilinear_scalar(Vc, ge_comp, xlon, xlat)
                if not np.isfinite(V_here): 
                    return -1e9
                p = V_here**3
                z = 0.0 if p_std <= 1e-9 else (p - p_mu) / p_std
                s_crest = 0.0
                s_aniso = 0.0
                if crest is not None:
                    s_crest = _bilinear_scalar(crest, ge_comp, xlon, xlat); s_crest = 0.0 if not np.isfinite(s_crest) else s_crest
                if aniso is not None:
                    s_aniso = _bilinear_scalar(aniso, ge_comp, xlon, xlat); s_aniso = 0.0 if not np.isfinite(s_aniso) else s_aniso
                s_exp = _exp_with_rose(xlon, xlat, DEMc if DEMc is not None else Vc, ge_comp,
                                       dirs_deg=wind_dirs, weights=wind_wts,
                                       Lmax=float(_DEFAULTS["exp_max_dist_m"]), step=float(_DEFAULTS["exp_step_m"]))
                pen = 0.0
                if slope_deg is not None:
                    s = _bilinear_scalar(slope_deg, ge_comp, xlon, xlat)
                    if np.isfinite(s):
                        if s < _DEFAULTS["slope_min_deg"]:
                            pen += (_DEFAULTS["slope_min_deg"] - s) * 0.05
                        elif s > _DEFAULTS["slope_max_deg"]:
                            pen += (s - _DEFAULTS["slope_max_deg"]) * 0.05
                return (_DEFAULTS["w_crest"]*s_crest + _DEFAULTS["w_aniso"]*s_aniso
                        + _DEFAULTS["w_exp"]*s_exp + _DEFAULTS["w_pband"]*z) - pen

            for _ in range(int(_DEFAULTS["jitter_trials"])):
                ang = rng.uniform(0.0, 2.0 * math.pi)
                rad = rng.uniform(0.0, 1.0) ** 0.5 * jR
                dlon = (rad * math.cos(ang)) / mx0
                dlat = (rad * math.sin(ang)) / my0
                xlon = lon0 + dlon; xlat = lat0 + dlat
                if not (minx <= xlon <= maxx and miny <= xlat <= maxy):
                    continue
                cc = int(np.clip(round((xlon - minx)/ge_comp["dx"]), 0, Wc-1))
                rr = int(np.clip(round((xlat - miny)/ge_comp["dy"]), 0, Hc-1))
                if not inside[rr, cc]:
                    continue
                ok2 = True
                for (x0, y0, _) in chosen:
                    mx, my = meters_per_degree(0.5*(xlat + y0))
                    if ((xlon - x0)*mx)**2 + ((xlat - y0)*my)**2 < (min_spacing_D*rotor_D)**2:
                        ok2 = False; break
                if not ok2:
                    continue
                S2 = _score_lonlat(xlon, xlat)
                if S2 > best_S:
                    best_S, best_lon, best_lat = S2, xlon, xlat

            elev = float("nan") if DEMc is None else _bilinear_scalar(DEMc, ge_comp, best_lon, best_lat)
            chosen.append((best_lon, best_lat, elev))
            turbines_rc.append((r, c))

            # 从候选里清理以当前机位为圆半径的邻域（避免阵列感）
            new_cand: List[Tuple[int,int,float]] = []
            for rr, cc, SS in cand_rc:
                mx, my = meters_per_degree(0.5*(best_lat+YYc[rr,0]))
                if ((XXc[0,cc]-best_lon)*mx)**2 + ((YYc[rr,0]-best_lat)*my)**2 >= (min_spacing_D*rotor_D)**2:
                    new_cand.append((rr,cc,SS))
            cand_rc = new_cand
            tried = 0

        if len(chosen) >= int(n_turbines):
            break

    # 写入缓存（即使 0 台也写空）
    global _LAST_TURBINE_LONLAT
    _LAST_TURBINE_LONLAT = [(float(x), float(y), float(z)) for (x,y,z) in chosen]

    return turbines_rc, Veff.copy()


def get_last_turbine_lonlat() -> List[Tuple[float,float,float]]:
    return list(_LAST_TURBINE_LONLAT)

# 兼容旧接口名：全部转发
def auto_layout(*args, **kwargs): return greedy_layout(*args, **kwargs)
def layout_auto(*args, **kwargs): return greedy_layout(*args, **kwargs)
def grid_layout(*args, **kwargs): return greedy_layout(*args, **kwargs)
def hex_layout(*args, **kwargs):  return greedy_layout(*args, **kwargs)
def rowcol_layout(*args, **kwargs):return greedy_layout(*args, **kwargs)

def _coerce_hw(A, Ht, Wt):
    A = np.asarray(A)
    H, W = A.shape[:2]
    changed = False
    if H == Ht + 1:  A = A[:-1, :]; changed = True
    elif H == Ht - 1: A = np.pad(A, ((0,1),(0,0)), mode="edge"); changed = True
    if W == Wt + 1:  A = A[:, :-1]; changed = True
    elif W == Wt - 1: A = np.pad(A, ((0,0),(0,1)), mode="edge"); changed = True
    H2, W2 = A.shape[:2]
    if (H2, W2) != (Ht, Wt):
        Hc, Wc = min(H2, Ht), min(W2, Wt)
        A = A[:Hc, :Wc]
        if Hc < Ht or Wc < Wt:
            A = np.pad(A, ((0, Ht - Hc), (0, Wt - Wc)), mode="edge")
        changed = True
    return A, changed
