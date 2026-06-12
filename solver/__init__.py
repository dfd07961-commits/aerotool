"""
求解器层 (solver/) —— 负责气动计算
====================================
定义统一的求解器接口和结果数据结构。
所有求解器（NeuralFoil、XFOIL、涡格法、BEMT）都遵循同一接口，
上层（分析/显示）不需要知道用的是哪个求解器。

设计原则：
  - 求解器是"可插拔"的：换求解器 = 换一个实现了 BaseSolver 的类
  - 求解器输入永远是 AirfoilGeometry + 工况参数
  - 求解器输出永远是 AeroResult（统一数据结构）
"""

from .base import BaseSolver, AeroResult
from .neuralfoil_solver import NeuralFoilSolver

__all__ = ["BaseSolver", "AeroResult", "NeuralFoilSolver"]
