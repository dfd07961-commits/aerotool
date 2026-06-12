"""
分析层 (analysis/) —— 从气动结果中提炼工程判断
=================================================
当前功能：
  - 计算升阻比 (Cl/Cd)、最佳升阻比、失速迎角、零升迎角
  - 批量翼型筛选 + 排序（AirfoilScreener）

已实现核心扩展点：screener.py —— 批量翼型筛选器
【日后】可扩展更多评分策略（多目标优化、Pareto 前沿等）
"""

from .polar_analysis import PolarAnalysis, compute_polar
from .screener import (
    AirfoilScreener,
    ScreeningEntry,
    ScreeningReport,
    screen_airfoil_directory,
)

__all__ = [
    "PolarAnalysis", "compute_polar",
    "AirfoilScreener", "ScreeningEntry", "ScreeningReport",
    "screen_airfoil_directory",
]
