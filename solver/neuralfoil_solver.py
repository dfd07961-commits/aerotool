"""
NeuralFoil 求解器实现
=====================
基于 MIT Peter Sharpe 开发的 NeuralFoil（物理信息神经网络）。
纯 Python/NumPy 实现，无需 Fortran 编译器，速度比 XFOIL 快 10~1000 倍。

NeuralFoil 在 XFoil 的数百万次计算结果上训练，在其训练范围内
（α=-25~25°, Re=10⁴~10⁸, 常规翼型）精度接近 XFoil。

模型大小选择：
  - "xxxlarge" : 最高精度，速度最慢
  - "xlarge"   : 推荐默认值（精度和速度的平衡点）
  - "large"    : 较快，略失精度
  - "medium"   : 更快，适合批量粗筛
  - "small"    : 极快，精度较低
"""

import numpy as np
from .base import BaseSolver, AeroResult
from geometry.airfoil import AirfoilGeometry


class NeuralFoilSolver(BaseSolver):
    """
    基于 NeuralFoil 的翼型气动求解器。

    参数
    ----
    model_size : str
        神经网络模型大小，可选：
        "xxxlarge", "xxlarge", "xlarge"（默认）, "large",
        "medium", "small", "xsmall", "xxsmall"
    n_crit : float
        转捩临界 N 因子（默认 9.0）。
        - n_crit=9：标准风洞湍流度，对应大多数工程应用
        - n_crit=12~14：滑翔机/低湍流环境
        - n_crit=5~7：高湍流度环境
    """

    name = "NeuralFoil"

    def __init__(self, model_size: str = "xlarge", n_crit: float = 9.0):
        self.model_size = model_size
        self.n_crit = n_crit

    def solve(
        self,
        geometry: AirfoilGeometry,
        alphas: np.ndarray,
        Re: float,
        n_crit: float | None = None,
        model_size: str | None = None,
        **kwargs
    ) -> AeroResult:
        """
        用 NeuralFoil 计算翼型气动系数。

        参数
        ----
        geometry : AirfoilGeometry
            翼型几何。
        alphas : np.ndarray
            迎角数组（度），支持标量或向量。
        Re : float
            雷诺数。Re = ρ·V·c/μ
            典型值：10⁵~10⁷（小型无人机到大型客机）。
        n_crit : float or None
            转捩 N 因子。若为 None，使用初始化时的值。
        model_size : str or None
            模型大小。若为 None，使用初始化时的值。

        返回
        ----
        AeroResult
        """
        import neuralfoil as nf
        import aerosandbox as asb

        # 使用传入参数或默认值
        _n_crit = n_crit if n_crit is not None else self.n_crit
        _model_size = model_size if model_size is not None else self.model_size

        # NeuralFoil 需要 asb.Airfoil 对象，这里做转换
        # 这是求解器内部的事情，外部（分析层/显示层）不需要知道
        asb_airfoil = asb.Airfoil(
            name=geometry.name,
            coordinates=geometry.coordinates
        )

        # 调用 NeuralFoil（向量化：一次传入所有迎角）
        result = nf.get_aero_from_airfoil(
            airfoil=asb_airfoil,
            alpha=alphas,
            Re=Re,
            n_crit=_n_crit,
            model_size=_model_size,
        )

        # 打包为统一的数据结构
        return AeroResult(
            alpha=np.asarray(alphas, dtype=float),
            CL=np.array(result["CL"]).flatten(),
            CD=np.array(result["CD"]).flatten(),
            CM=np.array(result["CM"]).flatten(),
            confidence=np.array(result["analysis_confidence"]).flatten(),
            Top_Xtr=np.array(result["Top_Xtr"]).flatten(),
            Bot_Xtr=np.array(result["Bot_Xtr"]).flatten(),
            raw_metadata={
                "solver": "NeuralFoil",
                "model_size": _model_size,
                "n_crit": _n_crit,
                "Re": Re,
            }
        )

    def __repr__(self) -> str:
        return (f"NeuralFoilSolver(model_size='{self.model_size}', "
                f"n_crit={self.n_crit})")
