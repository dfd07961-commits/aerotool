"""
批量翼型筛选器 (Airfoil Screener)
==================================
分析层的核心扩展模块。对一批翼型进行批量气动分析后，
根据关键气动指标排序，找出最适合目标飞行环境的翼型。

筛选指标说明（给学习者）：
  1. (L/D)max（最大升阻比）—— 衡量翼型效率。越高 → 巡航阻力越小 → 航程越长
  2. Cl_max（最大升力系数）—— 衡量翼型高升力能力。越高 → 起降速度越低 / 机动性越强
  3. Cd_min（最小阻力系数）—— 翼型能达到的最低阻力。越低 → 高速巡航越好
  4. stall_alpha（失速迎角）—— Cl 达到峰值对应的迎角。越大 → 可用迎角范围越宽
  5. confidence（置信度）—— NeuralFoil 对计算结果的自信程度，<0.5 需谨慎

排序规则：
  - 默认按 (L/D)max 降序（效率最高排前面）
  - 可按任意指标排序，也支持多指标加权评分
"""

from dataclasses import dataclass, field
import numpy as np
import time
import os
import sys

# 允许从项目根目录导入
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from solver.base import BaseSolver, AeroResult
from geometry.airfoil import AirfoilGeometry, dat_airfoil, naca_airfoil
from analysis.polar_analysis import PolarAnalysis, compute_polar


# ============================================================
# 数据结构
# ============================================================

@dataclass
class ScreeningEntry:
    """
    单个翼型的筛选结果条目。

    包含了该翼型的几何信息、完整极曲线分析、以及在此次筛选中的排名。
    """
    rank: int                          # 排名（1 = 最优）
    airfoil_name: str                  # 翼型名称
    source: str                        # 来源（naca / dat_file / uiuc）
    geometry: AirfoilGeometry          # 翼型几何（保留以便后续细看）
    analysis: PolarAnalysis            # 极曲线分析结果
    score: float                       # 排序评分（越大越好）
    score_metric: str                  # 评分指标名称（如 "best_LD"）
    n_points_total: int = 0            # 总计算点数
    n_points_valid: int = 0            # 有效计算点数
    avg_confidence: float = 0.0        # 平均置信度
    compute_time_sec: float = 0.0      # 计算耗时（秒）

    def summary_line(self) -> str:
        """单行摘要，用于排名表输出。"""
        a = self.analysis
        warn = " (!)" if self.avg_confidence < 0.90 else ""
        return (
            f"{self.rank:4d}  {self.airfoil_name:18s}  "
            f"{a.best_LD:8.1f}  {a.best_LD_alpha:7.1f}°  "
            f"{a.CL.max():7.3f}  {a.stall_alpha:7.1f}°  "
            f"{a.CD.min():8.5f}  {self.avg_confidence:6.3f}{warn}  "
            f"{self.source:10s}"
        )


@dataclass
class ScreeningReport:
    """
    一次批量筛选的完整报告。

    包含所有翼型的排序结果、筛选参数，以及便捷的输出方法。
    """
    entries: list[ScreeningEntry]       # 按排名排序的条目列表
    Re: float                           # 雷诺数
    alpha_range: tuple[float, float]    # 迎角范围 (min, max, step)
    solver_name: str                    # 使用的求解器名称
    sort_metric: str                    # 排序依据的指标
    total_time_sec: float = 0.0         # 总耗时

    def top_n(self, n: int) -> list[ScreeningEntry]:
        """返回前 n 名。"""
        return self.entries[:n]

    def print_table(self, top_n: int | None = None):
        """打印排名表格。"""
        entries = self.entries[:top_n] if top_n else self.entries
        header = (
            f"{'排名':>4s}  {'翼型名称':18s}  "
            f"{'L/Dmax':>8s}  {'α_opt':>7s}  "
            f"{'Cl_max':>7s}  {'α_stall':>7s}  "
            f"{'Cd_min':>8s}  {'置信度':>6s}  "
            f"{'来源':10s}"
        )
        sep = "-" * len(header)
        print(f"\n批量翼型筛选结果 — Re={self.Re:.1e}, 按 {self.sort_metric} 排序")
        print(f"求解器: {self.solver_name}, 迎角: {self.alpha_range[0]:.1f}°~{self.alpha_range[1]:.1f}°")
        print(sep)
        print(header)
        print(sep)
        for e in entries:
            print(e.summary_line())
        print(sep)
        print(f"共 {len(entries)} 个翼型，总耗时 {self.total_time_sec:.1f} 秒\n")

    def to_csv(self, filepath: str):
        """导出完整数据为 CSV。"""
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("rank,name,source,best_LD,best_LD_alpha,best_LD_CL,"
                    "Cl_max,stall_alpha,Cd_min,lift_slope,zero_lift_alpha,"
                    "avg_confidence,n_points_valid,compute_time_sec\n")
            for e in self.entries:
                a = e.analysis
                f.write(f"{e.rank},{e.airfoil_name},{e.source},"
                        f"{a.best_LD:.4f},{a.best_LD_alpha:.4f},{a.best_LD_CL:.6f},"
                        f"{a.CL.max():.6f},{a.stall_alpha:.4f},{a.CD.min():.6f},"
                        f"{a.lift_slope:.6f},{a.zero_lift_alpha:.4f},"
                        f"{e.avg_confidence:.4f},{e.n_points_valid},{e.compute_time_sec:.2f}\n")
        print(f"[OK] 筛选结果已导出到: {filepath}")


# ============================================================
# 筛选引擎
# ============================================================

class AirfoilScreener:
    """
    批量翼型筛选器。

    流程：
      1. 接收翼型列表（可以是文件名、NACA 代码 或 AirfoilGeometry 对象）
      2. 对每个翼型调用求解器 → 得到 AeroResult
      3. 对每个 AeroResult 调用 compute_polar() → 得到 PolarAnalysis
      4. 按指定指标排序 → 输出 ScreeningReport

    用法示例
    --------
    >>> from solver import NeuralFoilSolver
    >>> screener = AirfoilScreener(NeuralFoilSolver(model_size="large"))
    >>> report = screener.screen(
    ...     airfoils=["naca0012", "naca2412", "naca4412"],
    ...     alphas=np.linspace(-5, 15, 41),
    ...     Re=500000,
    ...     sort_by="best_LD",
    ... )
    >>> report.print_table(top_n=10)
    """

    # 支持的排序指标及其在 PolarAnalysis 中的字段名
    SORT_METRICS = {
        "best_LD":       ("best_LD",       True),   # 越大越好
        "Cl_max":        ("CL",            "max"),   # CL 数组取 max
        "Cd_min":        ("CD",            "min"),   # CD 数组取 min（越小越好，自动反转）
        "stall_alpha":   ("stall_alpha",   True),   # 越大越好
        "lift_slope":    ("lift_slope",    True),
        "zero_lift_alpha_abs": ("zero_lift_alpha", "abs_min"),  # 越接近 0 越好
    }

    def __init__(self, solver: BaseSolver):
        """
        参数
        ----
        solver : BaseSolver
            任何实现了 BaseSolver 的求解器（NeuralFoilSolver、日后 XFoilSolver 等）。
            筛选器不关心具体用什么求解器，只要它有 solve() 方法。
        """
        self.solver = solver

    def screen(
        self,
        airfoils: list[str | AirfoilGeometry],
        alphas: np.ndarray,
        Re: float,
        sort_by: str = "best_LD",
        min_confidence: float = 0.5,
        quiet: bool = False,
        **solver_kwargs
    ) -> ScreeningReport:
        """
        执行批量筛选。

        参数
        ----
        airfoils : list
            翼型列表，每个元素可以是：
            - NACA 代码字符串（如 "0012"、"2412"）
            - .dat 文件路径（如 "data/airfoils/e387.dat"）
            - AirfoilGeometry 对象
        alphas : np.ndarray
            迎角数组（度）。
        Re : float
            雷诺数。
        sort_by : str
            排序指标，可选 "best_LD", "Cl_max", "Cd_min", "stall_alpha"。
        min_confidence : float
            最小分析置信度阈值。
        quiet : bool
            True 时抑制逐翼型的进度输出。
        **solver_kwargs
            传给 solver.solve() 的额外参数（如 n_crit, model_size）。

        返回
        ----
        ScreeningReport
        """
        t_start = time.time()
        entries = []

        # ---- 第 1 步：解析翼型 → AirfoilGeometry ----
        geos: list[tuple[str, str, AirfoilGeometry]] = []  # (display_name, source, geo)
        for af in airfoils:
            name, src, geo = self._resolve_airfoil(af)
            geos.append((name, src, geo))

        if not quiet:
            print(f"\n批量筛选: {len(geos)} 个翼型, Re={Re:.1e}, "
                  f"迎角 {alphas[0]:.1f}°~{alphas[-1]:.1f}°, "
                  f"排序依据: {sort_by}")
            print(f"求解器: {self.solver.name}")
            print(f"{'':-^60s}")

        # ---- 第 2 步：逐个求解 + 分析 ----
        for i, (name, src, geo) in enumerate(geos):
            t_af_start = time.time()

            try:
                # 2a. 求解器计算
                result = self.solver.solve(
                    geometry=geo,
                    alphas=alphas,
                    Re=Re,
                    **solver_kwargs
                )
            except Exception as e:
                if not quiet:
                    print(f"  [{i+1:2d}/{len(geos)}] {name:20s}  FAIL (求解器: {e})")
                continue

            # 2b. 气动分析
            try:
                polar = compute_polar(result, min_confidence=min_confidence)
            except ValueError as e:
                if not quiet:
                    print(f"  [{i+1:2d}/{len(geos)}] {name:20s}  FAIL (分析: {e})")
                continue

            # 2c. 提取评分
            score = self._extract_score(polar, sort_by)

            t_af = time.time() - t_af_start
            n_valid = int((result.confidence >= min_confidence).sum())
            avg_conf = float(result.confidence.mean())

            entries.append(ScreeningEntry(
                rank=0,  # 稍后排序后再填
                airfoil_name=name,
                source=src,
                geometry=geo,
                analysis=polar,
                score=score,
                score_metric=sort_by,
                n_points_total=len(result.alpha),
                n_points_valid=n_valid,
                avg_confidence=avg_conf,
                compute_time_sec=t_af,
            ))

            if not quiet:
                warn = " (!)低置信度" if avg_conf < 0.90 else ""
                print(f"  [{i+1:2d}/{len(geos)}] {name:20s}  "
                      f"L/Dmax={polar.best_LD:6.1f}  Cl_max={polar.CL.max():5.3f}  "
                      f"Cd_min={polar.CD.min():.4f}  conf={avg_conf:.3f}{warn}")

        # ---- 第 3 步：排序 ----
        # 对于"越小越好"的指标，在 _extract_score 中已经取负，这里直接降序
        entries.sort(key=lambda e: e.score, reverse=True)

        # 填入排名
        for rank, e in enumerate(entries, start=1):
            e.rank = rank

        total_time = time.time() - t_start

        if not quiet:
            print(f"{'':-^60s}")
            print(f"筛选完成！{len(entries)} 个翼型，总耗时 {total_time:.1f} 秒")
            print(f"平均每个翼型 {total_time/len(entries):.1f} 秒"
                  if entries else "")

        return ScreeningReport(
            entries=entries,
            Re=Re,
            alpha_range=(float(alphas[0]), float(alphas[-1])),
            solver_name=self.solver.name,
            sort_metric=sort_by,
            total_time_sec=total_time,
        )

    # ----------------------------------------------------------
    # 内部方法
    # ----------------------------------------------------------

    def _resolve_airfoil(self, af) -> tuple[str, str, AirfoilGeometry]:
        """
        解析翼型输入 → (名称, 来源标签, AirfoilGeometry)。

        智能识别：
          - 以 .dat 结尾 → 从文件加载
          - 纯数字字符串（如 "0012"）→ NACA 翼型
          - 已经是 AirfoilGeometry → 直接使用
        """
        if isinstance(af, AirfoilGeometry):
            return af.name, "geometry", af

        if isinstance(af, str):
            if af.endswith(".dat"):
                geo = dat_airfoil(af)
                return geo.name, "dat_file", geo
            else:
                # 当作 NACA 代码
                try:
                    geo = naca_airfoil(af)
                    return geo.name, "naca", geo
                except Exception:
                    # 尝试作为 .dat 路径
                    geo = dat_airfoil(af)
                    return geo.name, "dat_file", geo

        raise TypeError(f"无法解析翼型: {type(af)} {af}")

    def _extract_score(self, polar: PolarAnalysis, metric: str) -> float:
        """
        从 PolarAnalysis 中提取排序评分。

        对于"越大越好"的指标（如 best_LD, Cl_max），直接返回值。
        对于"越小越好"的指标（如 Cd_min），返回值取负（使排序统一为降序）。

        返回
        ----
        float
            评分值。越大 = 越好（统一降序排列）。
        """
        if metric == "best_LD":
            return polar.best_LD

        elif metric == "Cl_max":
            return float(polar.CL.max())

        elif metric == "Cd_min":
            # 越小越好 → 取负，使排序统一为降序
            if polar.CD.min() > 0:
                return -polar.CD.min()
            return -1.0

        elif metric == "stall_alpha":
            return polar.stall_alpha

        elif metric == "lift_slope":
            return polar.lift_slope

        elif metric == "zero_lift_alpha_abs":
            # 越接近 0 越好 → 取负绝对值
            return -abs(polar.zero_lift_alpha)

        else:
            # 默认 fallback
            return polar.best_LD


# ============================================================
# 便捷函数
# ============================================================

def screen_airfoil_directory(
    directory: str,
    alphas: np.ndarray,
    Re: float,
    solver: BaseSolver | None = None,
    sort_by: str = "best_LD",
    **solver_kwargs
) -> ScreeningReport:
    """
    一键筛选指定目录下的所有 .dat 翼型文件。

    参数
    ----
    directory : str
        包含 .dat 文件的目录路径。
    alphas, Re, solver, sort_by : 同 AirfoilScreener.screen()。

    返回
    ----
    ScreeningReport

    用法
    ----
    >>> from solver import NeuralFoilSolver
    >>> report = screen_airfoil_directory(
    ...     "data/airfoils",
    ...     alphas=np.linspace(-5, 15, 41),
    ...     Re=50000,
    ...     solver=NeuralFoilSolver(model_size="large"),
    ... )
    """
    import glob

    if solver is None:
        from solver.neuralfoil_solver import NeuralFoilSolver
        solver = NeuralFoilSolver(model_size="large")

    dat_files = sorted(glob.glob(os.path.join(directory, "*.dat")))
    if not dat_files:
        raise FileNotFoundError(f"目录 {directory} 中没有 .dat 文件")

    screener = AirfoilScreener(solver)
    return screener.screen(
        airfoils=dat_files,
        alphas=alphas,
        Re=Re,
        sort_by=sort_by,
        **solver_kwargs
    )
