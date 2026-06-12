"""
极曲线分析
==========
从 AeroResult（求解器输出）中提取工程上有意义的指标。

核心指标：
  - 升阻比 L/D = Cl/Cd：衡量翼型气动效率，越高越好
  - 最佳升阻比 (L/D)max：翼型效率的峰值
  - 零升迎角 α_zl：Cl=0 时的迎角，对称翼型 ≈ 0°
  - 失速迎角 α_stall：Cl 开始急剧下降的迎角
  - 升力线斜率 dCl/dα：线性段的斜率，薄翼理论 ≈ 2π/rad ≈ 0.11/deg
"""

from dataclasses import dataclass, field
import numpy as np
from solver.base import AeroResult


@dataclass
class PolarAnalysis:
    """
    翼型极曲线的分析结果。

    所有气动指标都从这里获取——下游的显示层、筛选模块
    只需要 PolarAnalysis，不需要直接操作原始 AeroResult。

    Attributes
    ----------
    alpha : np.ndarray
        迎角数组（度），仅包含高置信度点。
    CL : np.ndarray
        升力系数。
    CD : np.ndarray
        阻力系数。
    CM : np.ndarray
        力矩系数。
    LD_ratio : np.ndarray
        升阻比数组 = CL/CD。
    best_LD : float
        最大升阻比 (Cl/Cd)max。这是衡量翼型效率的最重要指标之一。
        典型值：NACA 0012 @ Re=1e6 约 90~110。
    best_LD_alpha : float
        最佳升阻比对应的迎角（度）。
        飞机巡航时通常在这个迎角附近飞行以获得最大航程。
    best_LD_CL : float
        最佳升阻比对应的升力系数。
    zero_lift_alpha : float
        零升迎角（度），Cl=0 时的迎角。
        对称翼型 ≈ 0°，有弯度翼型 < 0°（负迎角才不产生升力）。
    stall_alpha : float
        失速迎角（度），Cl 达到最大值后开始下降的迎角。
        检测方法：Cl 随 α 一阶导数由正转负的点。
    lift_slope : float
        升力线斜率 dCl/dα（/deg），在线性段拟合得到。
        薄翼理论值 ≈ 0.110/deg（= 2π/180）。
    linear_range : tuple[float, float]
        升力曲线的线性段范围 (α_min, α_max)，用于拟合升力线斜率。
    metadata : dict
        附加分析元数据。
    """
    alpha: np.ndarray
    CL: np.ndarray
    CD: np.ndarray
    CM: np.ndarray
    LD_ratio: np.ndarray
    confidence: np.ndarray       # 过滤后的逐点置信度（和 alpha 等长）
    best_LD: float
    best_LD_alpha: float
    best_LD_CL: float
    zero_lift_alpha: float
    stall_alpha: float
    lift_slope: float
    linear_range: tuple
    metadata: dict = field(default_factory=dict)

    def summary(self) -> str:
        """生成分析摘要文本。"""
        lines = [
            "=" * 50,
            "翼型极曲线分析摘要",
            "=" * 50,
            f"零升迎角 (α_zl)     : {self.zero_lift_alpha:+.2f}°",
            f"失速迎角 (α_stall)   : {self.stall_alpha:.1f}°",
            f"升力线斜率 (dCl/dα)  : {self.lift_slope:.4f} /deg",
            f"最大升阻比 (L/D)max  : {self.best_LD:.1f}",
            f"最佳升阻比迎角       : {self.best_LD_alpha:.1f}°",
            f"最佳升阻比 CL        : {self.best_LD_CL:.4f}",
            f"最大升力系数 Cl_max  : {self.CL.max():.4f}",
            f"最小阻力系数 Cd_min  : {self.CD.min():.5f}",
            f"线性段范围           : "
            f"[{self.linear_range[0]:.1f}°, {self.linear_range[1]:.1f}°]",
            "=" * 50,
        ]
        return "\n".join(lines)


def compute_polar(result: AeroResult, min_confidence: float = 0.5) -> PolarAnalysis:
    """
    从 AeroResult 计算极曲线分析。

    参数
    ----
    result : AeroResult
        求解器返回的气动结果。
    min_confidence : float
        最小置信度阈值，低于此值的点不参与分析。

    返回
    ----
    PolarAnalysis
    """
    # ---- 过滤低置信度点 ----
    valid = result.confidence >= min_confidence
    alpha = result.alpha[valid]
    CL = result.CL[valid]
    CD = result.CD[valid]
    CM = result.CM[valid]
    confidence = result.confidence[valid]

    if len(alpha) < 3:
        raise ValueError(f"高置信度数据点不足 ({len(alpha)} 个)，无法进行有意义的分析。")

    # ---- 升阻比 ----
    # 升阻比 L/D = Cl/Cd，衡量翼型产生升力的效率
    # 越高越好：每单位阻力能产生更多升力
    LD_ratio = np.divide(CL, CD, out=np.full_like(CL, np.nan), where=CD > 1e-9)

    # ---- 最佳升阻比 ----
    # 巡航飞行追求最大 L/D，此时航程最大
    valid_LD = ~np.isnan(LD_ratio) & (LD_ratio > 0)
    if valid_LD.any():
        idx_best = np.argmax(LD_ratio)
        best_LD = float(LD_ratio[idx_best])
        best_LD_alpha = float(alpha[idx_best])
        best_LD_CL = float(CL[idx_best])
    else:
        best_LD = 0.0
        best_LD_alpha = 0.0
        best_LD_CL = 0.0

    # ---- 零升迎角 ----
    # Cl=0 对应的迎角。对称翼型≈0°，有弯度翼型为负值
    idx_zl = np.argmin(np.abs(CL))
    zero_lift_alpha = float(alpha[idx_zl])

    # ---- 失速迎角 ----
    # Cl 随 α 增长的终点：一阶导数由正转负
    dCL_dalpha = np.gradient(CL, alpha)
    # 找到 Cl 最大值对应的迎角
    idx_cl_max = np.argmax(CL)
    stall_alpha = float(alpha[idx_cl_max])

    # ---- 升力线斜率 ----
    # 在线性段（避开失速区）拟合 dCl/dα
    # 策略：取 Cl 绝对值较小的区间（|CL| < 0.6×|CL_max|）
    cl_linear_threshold = 0.6 * np.max(np.abs(CL))
    linear_mask = np.abs(CL) < cl_linear_threshold
    if linear_mask.sum() >= 3:
        # 用最小二乘法拟合线性段
        A = np.vstack([alpha[linear_mask], np.ones(linear_mask.sum())]).T
        slope, _ = np.linalg.lstsq(A, CL[linear_mask], rcond=None)[0]
        lift_slope = float(slope)
        linear_range = (float(alpha[linear_mask].min()), float(alpha[linear_mask].max()))
    else:
        # 如果线性段太窄，用整体估计
        lift_slope = float((CL[-1] - CL[0]) / (alpha[-1] - alpha[0])) if len(alpha) > 1 else 0.0
        linear_range = (float(alpha.min()), float(alpha.max()))

    return PolarAnalysis(
        alpha=alpha,
        CL=CL,
        CD=CD,
        CM=CM,
        LD_ratio=LD_ratio,
        confidence=confidence,
        best_LD=best_LD,
        best_LD_alpha=best_LD_alpha,
        best_LD_CL=best_LD_CL,
        zero_lift_alpha=zero_lift_alpha,
        stall_alpha=stall_alpha,
        lift_slope=lift_slope,
        linear_range=linear_range,
        metadata={
            "n_total_points": len(result.alpha),
            "n_valid_points": int(valid.sum()),
            "min_confidence": min_confidence,
        }
    )


# ============================================================
# 【日后批量翼型筛选插入点】—— 核心扩展
# ============================================================
# 在 analysis/ 目录创建 screener.py：
#
# @dataclass
# class ScreeningResult:
#     """单个翼型的筛选结果"""
#     airfoil_name: str
#     analysis: PolarAnalysis
#     score: float              # 综合评分（可根据需求调整权重）
#
# class AirfoilScreener:
#     """
#     批量翼型筛选器。
#
#     流程：
#       1. 输入翼型列表（名称 或 AirfoilGeometry 列表）
#       2. 对每个翼型调用求解器 → 得到 AeroResult
#       3. 对每个 AeroResult 调用 compute_polar() → 得到 PolarAnalysis
#       4. 按用户指定的指标排序（最大 L/D、最大 Cl_max、最小 Cd_min 等）
#       5. 输出排名表
#
#     用法示例：
#     >>> screener = AirfoilScreener(solver, criteria=["best_LD", "stall_alpha"])
#     >>> results = screener.screen(["naca0012", "naca2412", "naca4412"], Re=1e6)
#     >>> print(results.top_n(10))
#     """
#
#     def __init__(self, solver, criteria: list[str] | None = None):
#         self.solver = solver
#         self.criteria = criteria or ["best_LD"]
#
#     def screen(
#         self,
#         airfoils: list[str | AirfoilGeometry],
#         alphas: np.ndarray,
#         Re: float,
#         **solver_kwargs
#     ) -> list[ScreeningResult]:
#         results = []
#         for af in airfoils:
#             if isinstance(af, str):
#                 geo = naca_airfoil(af)
#             else:
#                 geo = af
#             aero = self.solver.solve(geo, alphas, Re, **solver_kwargs)
#             polar = compute_polar(aero)
#             score = self._compute_score(polar)
#             results.append(ScreeningResult(af_name, polar, score))
#         results.sort(key=lambda r: r.score, reverse=True)
#         return results
#
#     def _compute_score(self, polar: PolarAnalysis) -> float:
#         """根据 criteria 计算综合评分。"""
#         ...
