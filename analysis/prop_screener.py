"""
螺旋桨批量筛选器 (Propeller Screener)
======================================
分析层：给定工况，从一批候选螺旋桨设计中找出最优方案。

评估维度：
  1. 效率 η — 核心指标，越高越好
  2. 推力是否满足需求 T ≥ T_required
  3. 功率/扭矩是否在可用范围内
  4. 桨尖马赫数（M_tip = ωR / a，a≈340m/s）— 过高有激波噪音

输出：按效率排序的排行榜 + 约束标记 + 推荐最优桨。

【日后 eVTOL 多工况扩展】
  可评估同一桨在悬停(V≈0)和巡航(V>0)两个工况下的综合表现。
  接口预留：`multi_condition_screen()` 接受工况列表，加权评分。
"""

from dataclasses import dataclass, field
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.propeller import PropellerGeometry
from solver.bemt_solver import BEMTSolver


# ---- 候选桨设计辅助 ----

def design_pitch_for_advance_ratio(D: float, rpm: float, V: float,
                                   alpha_opt_deg: float = 4.0,
                                   T_estimate: float = 50.0,
                                   r_ref_frac: float = 0.75):
    """
    为给定的设计前进比自动计算桨距分布。

    在参考半径 r_ref（默认 75%R）处，理想桨距为：
      β_ref = atan(V_eff / (ω·r_ref)) + α_opt

    其中 V_eff 包含对诱导速度的估计（尤其悬停 V≈0 时关键）：
      V_eff = sqrt(V² + v_h²),  v_h ≈ sqrt(T / (2ρA))

    返回 (pitch_root_deg, pitch_tip_deg)
    """
    R = D / 2
    omega = rpm * 2 * np.pi / 60
    r_ref = R * r_ref_frac
    # 估计悬停诱导速度（动量理论）
    A = np.pi * R**2
    v_h_est = np.sqrt(T_estimate / (2 * 1.225 * A)) if T_estimate > 0 and A > 0 else 0.0
    V_eff = np.sqrt(V**2 + v_h_est**2)  # 桨盘平均诱导速度
    phi_ref = np.arctan2(max(V_eff, 1e-3), omega * r_ref)
    beta_ref = np.degrees(phi_ref) + alpha_opt_deg
    pitch_root = beta_ref * 2.8
    pitch_tip = beta_ref * 0.35
    return max(pitch_root, 5), max(pitch_tip, 1)


# ---- 数据结构 ----

@dataclass
class PropScreeningResult:
    """单个候选桨的筛选结果。"""
    # 设计参数
    diameter: float
    n_blades: int
    pitch_root_deg: float
    pitch_tip_deg: float
    chord_root: float
    chord_tip: float
    # BEMT 结果
    rpm: float
    V: float
    J: float
    CT: float
    CP: float
    efficiency: float
    thrust_N: float
    torque_Nm: float
    power_W: float
    # 约束评估
    thrust_ok: bool = True
    power_ok: bool = True
    rpm_ok: bool = True
    tip_mach: float = 0.0
    tip_mach_ok: bool = True
    # 元数据
    feasible: bool = True    # 全部约束通过
    score: float = 0.0        # 综合评分（效率为主）
    compute_ok: bool = True   # BEMT 计算是否成功
    error_msg: str = ""


# ---- 筛选引擎 ----

class PropScreener:
    """
    螺旋桨批量筛选器。

    用法
    ----
    >>> screener = PropScreener(airfoil, rho=1.225, speed_of_sound=340)
    >>> candidates = screener.generate_candidates(
    ...     diameters=[0.3, 0.4, 0.5], blades=[2, 3],
    ...     rpm=8000, V=0, design_V=30,
    ... )
    >>> results = screener.evaluate_all(candidates, rpm=8000, V=0)
    >>> screener.print_ranking(results, top_n=10)
    """

    def __init__(self, airfoil, rho=1.225, mu=1.789e-5, speed_of_sound=340.0,
                 nf_model="large"):
        self.airfoil = airfoil
        self.rho = rho
        self.mu = mu
        self.a = speed_of_sound
        self.nf_model = nf_model

    def generate_candidates(
        self,
        diameters: list[float],
        blades: list[int],
        rpm: float,
        V: float,
        design_V: float | None = None,
        chord_root_frac: float = 0.14,   # 弦根/直径（悬停优化）
        chord_tip_frac: float = 0.07,     # 弦尖/直径
        alpha_opt_deg: float = 4.0,
    ) -> list[PropellerGeometry]:
        """
        生成候选螺旋桨几何列表。

        对每个 (D, B) 组合，自动计算合适的桨距分布。

        参数
        ----
        diameters : list[float] — 直径候选 (m)
        blades : list[int] — 桨叶数候选
        rpm : float — 转速
        V : float — 评估工况前进速度
        design_V : float — 设计前进速度（用于自动桨距，默认=V）
        chord_root_frac : float — 弦根/直径比
        chord_tip_frac : float — 弦尖/直径比
        alpha_opt_deg : float — 设计迎角（度）
        """
        if design_V is None:
            design_V = V
        candidates = []
        for D in diameters:
            R = D / 2
            pitch_r, pitch_t = design_pitch_for_advance_ratio(
                D, rpm, design_V, alpha_opt_deg=alpha_opt_deg,
                T_estimate=50.0,  # 默认估计推力，可通过 kwargs 覆盖
            )
            for B in blades:
                prop = PropellerGeometry(
                    radius=R, hub_radius=R * 0.10, n_blades=B,
                    chord_root=D * chord_root_frac,
                    chord_tip=D * chord_tip_frac,
                    pitch_root_deg=pitch_r, pitch_tip_deg=pitch_t,
                    n_elements=20, airfoil=self.airfoil,
                )
                candidates.append(prop)
        return candidates

    def evaluate_one(self, prop: PropellerGeometry, rpm: float, V: float,
                     T_required: float | None = None,
                     P_available: float | None = None,
                     rpm_max: float | None = None,
                     ) -> PropScreeningResult:
        """评估单个候选桨。"""
        r = PropScreeningResult(
            diameter=prop.diameter, n_blades=prop.n_blades,
            pitch_root_deg=prop.pitch_root_deg,
            pitch_tip_deg=prop.pitch_tip_deg,
            chord_root=prop.chord_root, chord_tip=prop.chord_tip,
            rpm=rpm, V=V, J=0, CT=0, CP=0, efficiency=0,
            thrust_N=0, torque_Nm=0, power_W=0,
        )
        try:
            solver = BEMTSolver(prop, nf_model_size=self.nf_model,
                               rho=self.rho, mu=self.mu)
            bem = solver.solve(V=V, rpm=rpm)
            r.J = bem["J"]; r.CT = bem["CT"]; r.CP = bem["CP"]
            r.efficiency = bem["efficiency"]
            r.thrust_N = bem["Thrust_N"]
            r.torque_Nm = bem["Torque_Nm"]
            r.power_W = bem["Power_W"]
            # 桨尖马赫数
            omega = rpm * 2 * np.pi / 60
            r.tip_mach = omega * prop.radius / self.a
            r.tip_mach_ok = r.tip_mach < 0.70
            # 约束
            if T_required is not None:
                r.thrust_ok = r.thrust_N >= T_required
            if P_available is not None:
                r.power_ok = r.power_W <= P_available
            if rpm_max is not None:
                r.rpm_ok = rpm <= rpm_max
            r.feasible = r.thrust_ok and r.power_ok and r.rpm_ok and r.tip_mach_ok
            # 评分：前进飞行用效率；悬停(V≈0)用推力/功率比 (N/W)
            if r.feasible:
                if V < 0.1:
                    r.score = r.thrust_N / max(r.power_W, 1.0)
                else:
                    r.score = r.efficiency
            else:
                r.score = -1.0
        except Exception as e:
            r.compute_ok = False
            r.error_msg = str(e)
            r.feasible = False
            r.score = -99.0
        return r

    def evaluate_all(self, candidates: list[PropellerGeometry],
                     rpm: float, V: float,
                     T_required: float | None = None,
                     P_available: float | None = None,
                     rpm_max: float | None = None,
                     quiet: bool = False,
                     ) -> list[PropScreeningResult]:
        """评估所有候选桨，按评分降序排列。"""
        results = []
        if not quiet:
            n = len(candidates)
            print(f"Evaluating {n} propellers: D={candidates[0].diameter:.2f}~"
                  f"{candidates[-1].diameter:.2f}m, B in {sorted(set(p.n_blades for p in candidates))}")
        for i, prop in enumerate(candidates):
            r = self.evaluate_one(prop, rpm, V,
                                  T_required=T_required,
                                  P_available=P_available,
                                  rpm_max=rpm_max)
            results.append(r)
            if not quiet and (i % 10 == 0 or i == n-1):
                status = "OK" if r.feasible else ("FAIL" if r.compute_ok else "ERR")
                print(f"  [{i+1:2d}/{n}] D={r.diameter:.2f}m B={r.n_blades} "
                      f"eta={r.efficiency:.3f} T={r.thrust_N:.1f}N {status}")
        results.sort(key=lambda x: x.score, reverse=True)
        return results

    def print_ranking(self, results: list[PropScreeningResult],
                      top_n: int = 15):
        """打印排行榜。"""
        feasible = [r for r in results if r.feasible]
        infeasible = [r for r in results if r.compute_ok and not r.feasible]
        errors = [r for r in results if not r.compute_ok]

        print(f"\n{'='*90}")
        print(f"  Propeller Screening Results")
        print(f"  Feasible: {len(feasible)}  |  Infeasible: {len(infeasible)}  |  Errors: {len(errors)}")
        print(f"{'='*90}")

        if feasible:
            print(f"\n  --- FEASIBLE (ranked by efficiency) ---")
            hdr = f"  {'#':>3s} {'D(m)':>6s} {'B':>2s} {'pitch_r/t':>9s} {'eta':>7s} {'T(N)':>8s} {'P(W)':>8s} {'M_tip':>6s} {'J':>6s}"
            print(hdr); print("  " + "-" * (len(hdr)-2))
            for i, r in enumerate(feasible[:top_n]):
                print(f"  {i+1:3d} {r.diameter:6.3f} {r.n_blades:2d} "
                      f"{r.pitch_root_deg:4.0f}/{r.pitch_tip_deg:<4.0f} "
                      f"{r.efficiency:7.3f} {r.thrust_N:8.1f} {r.power_W:8.0f} "
                      f"{r.tip_mach:6.3f} {r.J:6.3f}")

        if infeasible:
            print(f"\n  --- INFEASIBLE (top {min(top_n, len(infeasible))}) ---")
            for r in infeasible[:min(top_n, len(infeasible))]:
                reasons = []
                if not r.thrust_ok: reasons.append(f"T={r.thrust_N:.1f}N")
                if not r.power_ok: reasons.append(f"P={r.power_W:.0f}W")
                if not r.tip_mach_ok: reasons.append(f"M_tip={r.tip_mach:.2f}")
                print(f"     D={r.diameter:.3f} B={r.n_blades} eta={r.efficiency:.3f} "
                      f"[FAIL: {', '.join(reasons)}]")

        if errors:
            print(f"\n  --- ERRORS: {len(errors)} candidates failed to compute ---")

        if feasible:
            best = feasible[0]
            print(f"\n  >>> RECOMMENDED: D={best.diameter:.3f}m B={best.n_blades} "
                  f"eta={best.efficiency:.3f} T={best.thrust_N:.1f}N P={best.power_W:.0f}W")


# ---- 便捷函数 ----

def sweep_diameter_blades(
    airfoil, diameters: list[float], blades: list[int],
    rpm: float, V: float, T_required: float,
    **kwargs,
) -> list[PropScreeningResult]:
    """一键扫 D×B 组合。"""
    screener = PropScreener(airfoil, **kwargs)
    candidates = screener.generate_candidates(
        diameters=diameters, blades=blades, rpm=rpm, V=V,
    )
    return screener.evaluate_all(candidates, rpm=rpm, V=V, T_required=T_required)
