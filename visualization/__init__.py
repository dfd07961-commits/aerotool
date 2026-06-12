"""
显示层 (visualization/) —— 负责把结果画出来
=============================================
当前功能：
  - 2D 极曲线四图（Cl-α, Cd-α, Cl-Cd, Cm-α）
  - 多翼型对比图（极曲线叠加 + 排名柱状图）

【日后三维可视化插入点】：
  添加 plot_3d.py，用 PyVista 绘制机翼/螺旋桨/流场。
"""

from .plot_polar import plot_polar
from .plot_compare import plot_multi_polar, plot_ranking_barchart

__all__ = ["plot_polar", "plot_multi_polar", "plot_ranking_barchart"]
