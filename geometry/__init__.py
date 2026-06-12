"""
几何层 (geometry/) —— 负责翼型/机翼/螺旋桨的几何定义
========================================================
当前功能：
  - NACA 4-digit / 5-digit 翼型生成
  - 从本地 .dat 文件读取翼型坐标
  - 【日后】从 UIUC 数据库在线加载翼型

【日后机翼参数化几何插入点】：
  添加 wing.py，定义 WingGeometry(span, chord_distribution, twist, sweep, dihedral)
  可集成 OpenVSP 或自定义参数化方法。

【日后螺旋桨参数化几何插入点】：
  添加 propeller.py，定义 PropellerGeometry(radius, chord, pitch, airfoil_sections)
"""

from .airfoil import AirfoilGeometry, naca_airfoil, dat_airfoil

__all__ = ["AirfoilGeometry", "naca_airfoil", "dat_airfoil"]
