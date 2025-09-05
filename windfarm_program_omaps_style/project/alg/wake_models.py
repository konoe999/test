# -*- coding: utf-8 -*-
"""
wake_models.py
这里只保留对 GUI/布局引擎需要的通用工具。
"""

from __future__ import annotations
import numpy as np

__all__ = ["meters_per_degree"]

def meters_per_degree(lat_deg: float):
    """
    简化的经纬转米系数（适合场区尺度）。
    返回 (mx, my)：每度经度/纬度对应的米数。
    """
    lat = np.deg2rad(float(lat_deg))
    # WGS84 近似
    m_per_deg_lat = 111132.92 - 559.82*np.cos(2*lat) + 1.175*np.cos(4*lat) - 0.0023*np.cos(6*lat)
    m_per_deg_lon = 111412.84*np.cos(lat) - 93.5*np.cos(3*lat) + 0.118*np.cos(5*lat)
    return float(m_per_deg_lon), float(m_per_deg_lat)
