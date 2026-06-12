"""
求解器抽象基类 + 统一气动结果数据结构
========================================
这是求解器层与外部通信的"契约"。所有求解器必须：
  1. 继承 BaseSolver
  2. 实现 solve() 方法
  3. 返回 AeroResult

这样分析层和显示层就不需要知道具体用了哪个求解器。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


@dataclass
class AeroResult:
    """
    统一的气动求解结果。

    无论底层是 NeuralFoil、XFOIL、涡格法还是 BEMT，
    求解结束后都打包成这个结构传给上层。

    Attributes
    ----------
    alpha : np.ndarray, shape (N,)
        迎角数组（度）。
    CL : np.ndarray, shape (N,)
        升力系数。CL = L / (½ρV²S)
        其中 L=升力, ρ=空气密度, V=来流速度, S=参考面积(弦长×1)。
        无量纲。
    CD : np.ndarray, shape (N,)
        阻力系数。CD = D / (½ρV²S)
        包含压差阻力（CDp）和摩擦阻力（CDf）。
    CM : np.ndarray, shape (N,)
        俯仰力矩系数（绕 1/4 弦长点）。
        CM = M / (½ρV²Sc)
        负值表示低头力矩（nose-down pitching moment）。
    confidence : np.ndarray, shape (N,)
        每个计算点的置信度（0~1）。
        1.0 = 完全可信，< 0.5 = 建议谨慎使用。
        NeuralFoil 自带置信度评估；XFOIL 可通过残差判断。
    Top_Xtr : np.ndarray or None, shape (N,)
        上表面转捩位置（x/c，无量纲）。1.0 = 全层流，0 = 前缘即转捩。
        仅粘性求解器提供，无粘求解器为 None。
    Bot_Xtr : np.ndarray or None, shape (N,)
        下表面转捩位置。
    raw_metadata : dict
        求解器特有的附加信息（如 XFOIL 迭代次数、残差等），
        供调试用，分析层不应依赖此字段。
    """
    alpha: np.ndarray
    CL: np.ndarray
    CD: np.ndarray
    CM: np.ndarray
    confidence: np.ndarray
    Top_Xtr: np.ndarray | None = None
    Bot_Xtr: np.ndarray | None = None
    raw_metadata: dict | None = None

    def __post_init__(self):
        """确保所有数组都是 1D。"""
        for field_name in ["alpha", "CL", "CD", "CM", "confidence"]:
            val = getattr(self, field_name)
            if val is not None and val.ndim > 1:
                setattr(self, field_name, val.flatten())

    def filter_valid(self, min_confidence: float = 0.5):
        """
        返回置信度达标的子集。

        参数
        ----
        min_confidence : float
            最小置信度阈值。

        返回
        ----
        AeroResult
            仅包含高置信度点的新 AeroResult。
        """
        mask = self.confidence >= min_confidence
        return AeroResult(
            alpha=self.alpha[mask],
            CL=self.CL[mask],
            CD=self.CD[mask],
            CM=self.CM[mask],
            confidence=self.confidence[mask],
            Top_Xtr=self.Top_Xtr[mask] if self.Top_Xtr is not None else None,
            Bot_Xtr=self.Bot_Xtr[mask] if self.Bot_Xtr is not None else None,
            raw_metadata=self.raw_metadata,
        )


class BaseSolver(ABC):
    """
    求解器抽象基类。

    所有气动求解器必须继承此类并实现 solve() 方法。

    用法示例
    --------
    >>> solver = NeuralFoilSolver()
    >>> result = solver.solve(airfoil_geo, alphas=np.linspace(-10, 15, 51), Re=1e6)
    >>> print(result.CL)
    """

    # 求解器名称，子类覆盖
    name: str = "base"

    @abstractmethod
    def solve(
        self,
        geometry,           # AirfoilGeometry
        alphas: np.ndarray,  # 迎角数组（度）
        Re: float,           # 雷诺数
        **kwargs
    ) -> AeroResult:
        """
        执行气动计算。

        参数
        ----
        geometry : AirfoilGeometry
            翼型几何。
        alphas : np.ndarray
            待计算的迎角数组（度）。
        Re : float
            雷诺数（无量纲）。
        **kwargs
            求解器特有的参数（如 n_crit, mach, model_size 等）。

        返回
        ----
        AeroResult
        """
        ...


# ============================================================
# 【日后 XFOIL 求解器插入点】
# ============================================================
# 在 solver/ 目录创建 xfoil_solver.py：
#
# class XFoilSolver(BaseSolver):
#     """
#     基于 XFOIL 可执行文件的求解器（subprocess 方式）。
#     需要系统中安装 XFOIL（MIT 免费提供）。
#
#     参数
#     ----
#     xfoil_path : str
#         XFOIL 可执行文件路径或命令名（如已在 PATH 中）。
#     n_iter : int
#         最大迭代次数。
#     timeout : float
#         单个迎角计算的超时时间（秒）。
#     """
#     name = "XFOIL"
#
#     def __init__(self, xfoil_path="xfoil", n_iter=200, timeout=30):
#         self.xfoil_path = xfoil_path
#         self.n_iter = n_iter
#         self.timeout = timeout
#
#     def solve(self, geometry, alphas, Re, n_crit=9.0, mach=0.0, **kwargs):
#         # 1. 将 AirfoilGeometry 写入临时 .dat 文件
#         # 2. 通过 subprocess 调用 XFOIL，发送 keystroke 命令
#         # 3. 解析 XFOIL 输出的 polar 文件
#         # 4. 打包为 AeroResult 返回
#         ...


# ============================================================
# 【日后涡格法（VLM）机翼求解器插入点】
# ============================================================
# 在 solver/ 目录创建 vlm_solver.py：
#
# class VLMSolver(BaseSolver):
#     """
#     涡格法（Vortex Lattice Method）求解器。
#     用于三维机翼的气动分析，计算 CL、CDi（诱导阻力）、CM。
#
#     输入不是 AirfoilGeometry，而是 WingGeometry。
#     因此需要扩展 solve() 的 geometry 参数为 Union[AirfoilGeometry, WingGeometry]，
#     或者为三维几何单独定义 Base3DSolver。
#
#     参考实现：AVL (Athena Vortex Lattice)、Tornado VLM。
#     """
#     name = "VLM"
#
#     def __init__(self, n_chordwise=4, n_spanwise=20):
#         self.n_chordwise = n_chordwise   # 弦向涡格数
#         self.n_spanwise = n_spanwise     # 展向涡格数
#
#     def solve(self, wing_geometry, alphas, **kwargs):
#         # 1. 将 WingGeometry 离散为涡格面板
#         # 2. 构建气动影响系数矩阵 (AIC matrix)
#         # 3. 求解涡强度分布
#         # 4. 计算 CL、CDi、CM
#         # 5. 打包为 AeroResult 返回
#         ...


# ============================================================
# 【日后 BEMT 螺旋桨求解器插入点】
# ============================================================
# 在 solver/ 目录创建 bemt_solver.py：
#
# class BEMTSolver(BaseSolver):
#     """
#     叶素动量理论（Blade Element Momentum Theory）求解器。
#     用于螺旋桨/旋翼的气动分析，计算推力、扭矩、效率。
#
#     BEMT 的输入是 PropellerGeometry，输出也不同（推力系数 CT、
#     功率系数 CP、效率 η），因此可能需要定义独立的 PropellerResult，
#     或扩展 AeroResult。
#     """
#     name = "BEMT"
#
#     def __init__(self, tip_loss_model="prandtl", n_sections=20):
#         self.tip_loss_model = tip_loss_model
#         self.n_sections = n_sections
#
#     def solve(self, prop_geometry, advance_ratio, rpm, **kwargs):
#         # 1. 沿径向离散桨叶
#         # 2. 对每个截面用翼型气动数据查表（需要 2D 求解器支持）
#         # 3. 迭代求解轴向和切向诱导因子
#         # 4. 积分得到推力和扭矩
#         # 5. 返回 PropellerResult
#         ...
