# -*- coding: utf-8 -*-
"""
flow_field.py — 交错风向网格修正与统一（加固版 v1.1）
--------------------------------------------------
- 自动把交错 U/V 压回中心 (H,W)
- 可选 target_shape -> 统一重采样尺寸
- 强校验：
  * dir_u/dir_v 必须是二维数组
  * target_shape 必须是二元 (H,W) 或提供一个 2D 数组，我们将使用其 shape
  * 若不满足，上抛 ValueError，避免“tuple index out of range”这类不明错误
"""
from __future__ import annotations
import numpy as np
from typing import Tuple, Dict, Any, Optional, Union

__all__ = ["centerize_uv", "resize_to_shape", "make_flow_field"]
__version__ = "1.1"


def _to2d(name: str, A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError(f"{name} must be 2-D array, got shape={A.shape} (ndim={A.ndim}). "
                         f"If you have a flattened array, please reshape to (H,W).")
    return A


def _parse_target_shape(target_shape: Optional[Union[Tuple[int,int], np.ndarray]]) -> Optional[Tuple[int,int]]:
    if target_shape is None:
        return None
    # 允许传一个 2D 数组，直接取其 shape
    if isinstance(target_shape, np.ndarray):
        if target_shape.ndim != 2:
            raise ValueError(f"target_shape ndarray must be 2-D, got shape={target_shape.shape}")
        return (int(target_shape.shape[0]), int(target_shape.shape[1]))
    # 允许 tuple/list 长度为 2
    try:
        Ht = int(target_shape[0])  # type: ignore[index]
        Wt = int(target_shape[1])  # type: ignore[index]
        if Ht <= 0 or Wt <= 0:
            raise ValueError
        return (Ht, Wt)
    except Exception:
        raise ValueError(f"target_shape must be (H,W) tuple or 2-D ndarray; got: {target_shape!r}")


def centerize_uv(U: np.ndarray, V: np.ndarray):
    """
    把交错网格 U/V 压回同一套像元中心：
    - 若 U(H,W+1) -> 0.5*(U[:,:-1]+U[:,1:]) => (H,W)
    - 若 V(H+1,W) -> 0.5*(V[:-1,:]+V[1:,:]) => (H,W)
    - 若仍不一致，裁剪到共同中心 (minH, minW)
    返回：Uc, Vc, info(dict)
    """
    info: Dict[str, Any] = {"U_in": None, "V_in": None, "stagger_fixed": False}
    U = _to2d("dir_u", U)
    V = _to2d("dir_v", V)
    info["U_in"] = tuple(U.shape); info["V_in"] = tuple(V.shape)

    Uc, Vc = U, V
    fixed = False

    # U 在列方向多 1
    if Uc.shape[1] == Vc.shape[1] + 1:
        Uc = 0.5 * (Uc[:, :-1] + Uc[:, 1:])
        fixed = True
    # V 在行方向多 1
    if Vc.shape[0] == Uc.shape[0] + 1:
        Vc = 0.5 * (Vc[:-1, :] + Vc[1:, :])
        fixed = True

    # 兜底：仍不一致则裁剪到共同中心
    if Uc.shape != Vc.shape:
        H = min(Uc.shape[0], Vc.shape[0])
        W = min(Uc.shape[1], Vc.shape[1])
        Uc = Uc[:H, :W]; Vc = Vc[:H, :W]
        fixed = True

    info["stagger_fixed"] = fixed
    info["U_center"] = tuple(Uc.shape); info["V_center"] = tuple(Vc.shape)
    return Uc, Vc, info


def resize_to_shape(A: np.ndarray, shape: Tuple[int,int], mode: str = "nearest") -> np.ndarray:
    A = _to2d("A", A)
    Ht, Wt = int(shape[0]), int(shape[1])
    if A.shape == (Ht, Wt):
        return A.copy()
    H, W = A.shape
    if H <= 0 or W <= 0 or Ht <= 0 or Wt <= 0:
        raise ValueError(f"Bad shapes: src={A.shape}, dst={shape}")
    if mode == "nearest":
        rr = (np.arange(Ht) + 0.5) * (H / float(Ht)) - 0.5
        cc = (np.arange(Wt) + 0.5) * (W / float(Wt)) - 0.5
        r_idx = np.clip(np.round(rr).astype(int), 0, H-1)
        c_idx = np.clip(np.round(cc).astype(int), 0, W-1)
        return A[r_idx[:, None], c_idx[None, :]]
    # 简单双线性
    rr = (np.arange(Ht) + 0.5) * (H / float(Ht)) - 0.5
    cc = (np.arange(Wt) + 0.5) * (W / float(Wt)) - 0.5
    r0 = np.floor(rr).astype(int); c0 = np.floor(cc).astype(int)
    r1 = np.clip(r0 + 1, 0, H-1);  c1 = np.clip(c0 + 1, 0, W-1)
    fr = rr - r0; fc = cc - c0
    out = np.empty((Ht, Wt), float)
    for i in range(Ht):
        a0 = r0[i]; a1 = r1[i]; t = fr[i]
        v00 = A[a0, c0]; v01 = A[a0, c1]
        v10 = A[a1, c0]; v11 = A[a1, c1]
        out[i, :] = (1-t) * ((1-fc)*v00 + fc*v01) + t * ((1-fc)*v10 + fc*v11)
    return out

def _box_mean(arr, k):
    """
    NaN/Masked 友好的方框均值平滑（k×k），返回与输入同形。
    - arr: 2D ndarray 或 MaskedArray
    - k  : 窗口大小（>=2），内部会转为奇数
    说明：
      - 忽略 NaN：只对有效像元求均值；
      - 边界采用 edge pad（复制边界值），避免尺寸缩小。
    """
    import numpy as np

    if k is None or int(k) <= 1:
        return np.asarray(arr, dtype=float)

    k = int(k)
    if k % 2 == 0:   # 用奇数窗口更自然
        k += 1
    r = k // 2

    A = np.asarray(arr, dtype=float)
    if np.ma.isMaskedArray(arr):
        A = np.asarray(arr.filled(np.nan), dtype=float)

    # 有效掩码：True = 有效
    valid = np.isfinite(A).astype(float)
    A_zn = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)

    # 边界用 edge 模式填充
    A_pad = np.pad(A_zn, ((r, r), (r, r)), mode="edge")
    V_pad = np.pad(valid, ((r, r), (r, r)), mode="edge")

    # 卷积核（全 1）
    K = np.ones((k, k), dtype=float)

    # 用积分图做 O(1) 区域和（比逐点卷积更稳）
    def _integral_sum(P):
        S = np.cumsum(np.cumsum(P, axis=0), axis=1)
        # 取 (i..i+k-1, j..j+k-1) 的和
        H, W = P.shape
        i0 = np.arange(0, H - k + 1)[:, None]
        j0 = np.arange(0, W - k + 1)[None, :]
        i1 = i0 + k - 1
        j1 = j0 + k - 1
        # 利用积分图计算块和
        TL = S[i0 - 1, j0 - 1]
        TR = S[i0 - 1, j1]
        BL = S[i1, j0 - 1]
        BR = S[i1, j1]
        # 处理 i0-1 或 j0-1 越界（用 0）
        TL[i0 == 0] = 0
        TR[i0 == 0] = 0
        TL[:, j0[0] == 0] = 0
        BL[:, j0[0] == 0] = 0
        return BR - TR - BL + TL

    # 为了简洁，用直接卷积实现同样效果（对 pad 后的数组做滑窗和）
    # 这里用 np.convolve 的 2D 等价实现（利用 FFT 也可以，但窗口小没必要）
    # 简单起见，使用逐维滑动累加（和上面的积分图二选一）
    def _conv2_sum(P, kernel):
        # 用积分图计算，避免 O(k^2HW)
        return _integral_sum(P)

    sum_A = _conv2_sum(A_pad, K)
    sum_V = _conv2_sum(V_pad, K)

    # 去掉 pad，得到与原图同形
    out_sum = sum_A
    out_cnt = sum_V
    eps = 1e-12
    out = out_sum / np.maximum(out_cnt, eps)
    out[out_cnt < 0.5] = np.nan  # 全无效时仍置 NaN
    return out

def make_flow_field(dir_u: np.ndarray,
                    dir_v: np.ndarray,
                    target_shape: Optional[Union[Tuple[int, int], np.ndarray]] = None,
                    normalize: bool = True,
                    smooth_px: int = 0,
                    as_flow_to: bool = True):
    """
    统一 U/V 的形状并返回：
    - 自动识别交错（21×70 vs 20×69），压回中心同形；
    - 如指定 target_shape（例如 (20,69) 或传入某个 2D 数组），则重采样到该形状；
    - normalize=True 时，把向量单位化（仅保方向）；
    - smooth_px>0 时，对 U/V 做方框平滑（像素窗口）；
    - as_flow_to=True：把“来向”矢量翻成“流向”（去向）。

    返回：Uc, Vc, meta(dict)
    meta:
      - 'orientation': 'to' 或 'from'，指明输出朝向
    """
    Uc, Vc, info = centerize_uv(dir_u, dir_v)

    # 解析目标尺寸
    ts = _parse_target_shape(target_shape)
    if ts is not None:
        Ht, Wt = ts
        if Uc.shape != (Ht, Wt):
            Uc = resize_to_shape(Uc, (Ht, Wt), mode="nearest")
            info["resample_U_to"] = (Ht, Wt)
        if Vc.shape != (Ht, Wt):
            Vc = resize_to_shape(Vc, (Ht, Wt), mode="nearest")
            info["resample_V_to"] = (Ht, Wt)

    # 平滑
    if int(smooth_px) > 1:
        Uc = _box_mean(Uc, int(smooth_px))
        Vc = _box_mean(Vc, int(smooth_px))
        info["smoothed"] = int(smooth_px)

    # 单位化
    if normalize:
        L = np.hypot(Uc, Vc)
        mask = L > 1e-12
        Uc = np.where(mask, Uc / L, 0.0)
        Vc = np.where(mask, Vc / L, 0.0)
        info["normalized"] = True

    # ★ 关键：把“来向”翻成“流向”（去向）
    if as_flow_to:
        Uc = -Uc
        Vc = -Vc
        info["orientation"] = "to"
    else:
        info["orientation"] = "from"

    info["U_out"] = tuple(Uc.shape)
    info["V_out"] = tuple(Vc.shape)
    return Uc, Vc, info
