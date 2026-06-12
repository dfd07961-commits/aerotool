"""
叶素动量理论 (BEMT) 螺旋桨求解器
==================================
结合叶素理论（Blade Element）和动量理论（Momentum），
迭代求解螺旋桨的气动性能。

核心物理：
  螺旋桨在气流中旋转，每个半径 r 处的叶素"看到"的来流是：
    轴向分量: V_a = V*(1+a)    （a=轴向诱导因子，加速气流向后）
    切向分量: V_t = Ωr*(1-a')  （a'=切向诱导因子，气流被桨叶带动旋转）

  合成流速及迎角：
    V_rel = sqrt(V_a² + V_t²)
    φ = atan(V_a / V_t)        （ inflow angle，来流角）
    α = β - φ                  （有效迎角 = 桨距角 - 来流角）

  叶素产生的升力和阻力通过二维翼型特性（NeuralFoil）获得，
  动量理论给出该半径处推力/扭矩与诱导因子的关系，
  两者必须一致 → 迭代求解 a, a'。

算法流程（对每个叶素独立迭代）：
  1. 初始猜测 a = a' = 0
  2. 计算 φ = atan(V*(1+a) / (Ωr*(1-a')))
  3. 计算局部迎角 α = β - φ, 局部 Re = ρ*V_rel*c/μ
  4. NeuralFoil 查表得 Cl(α,Re), Cd(α,Re)
  5. 叶素理论：dT = ½ρ V_rel² c (Cl cosφ - Cd sinφ) B dr
                dQ = ½ρ V_rel² c (Cl sinφ + Cd cosφ) B r dr
  6. Prandtl 桨尖损失修正 F
  7. 动量理论: CT' = dT / (½ρ V²(1-a)² 2πr F dr)  → 新 a
               CQ' = dQ / (...)                       → 新 a'
  8. 如果 a > ac (约 0.4), 用 Glauert 修正防止动量理论失效
  9. 检查 |a_new - a| < tol，否则回到步骤 2

参考：Glauert (1935), "Airplane Propellers", Durand Vol.4
      Hansen (2008), "Aerodynamics of Wind Turbines", Ch.6
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.propeller import PropellerGeometry, BladeElement
from solver.neuralfoil_solver import NeuralFoilSolver


class BEMTSolver:
    """
    BEMT 螺旋桨求解器。

    用法
    ----
    >>> prop = PropellerGeometry(radius=0.5, n_blades=2, airfoil=clark_y_airfoil)
    >>> solver = BEMTSolver(prop)
    >>> result = solver.solve(V=20.0, rpm=6000, rho=1.225)
    >>> print(f"T={result['Thrust_N']:.2f}N  eta={result['efficiency']:.3f}")
    """

    def __init__(self, propeller: PropellerGeometry,
                 nf_model_size: str = "large",
                 max_iter: int = 100, tol: float = 1e-4,
                 rho: float = 1.225, mu: float = 1.789e-5):
        self.prop = propeller
        self.nf = NeuralFoilSolver(model_size=nf_model_size)
        self.max_iter = max_iter
        self.tol = tol
        self.rho = rho
        self.mu = mu

        if propeller.airfoil is None:
            raise ValueError("PropellerGeometry 需指定 airfoil 翼型")

    def _prandtl_tip_loss(self, r: float, phi: float) -> float:
        """
        Prandtl 桨尖损失修正因子 F。

        物理意义：桨尖处上下表面压差必须消失（压强连通），
        导致桨尖附近载荷急剧下降。Prandtl 用螺旋涡面模型推导出：
            F = (2/π) * arccos(exp(-f))
            f = (B/2) * (R - r) / (r * sin(φ))

        F ∈ (0, 1]，F=1 无损失（近桨根），F→0 载荷趋于零（桨尖）。
        """
        B = self.prop.n_blades; R = self.prop.radius
        arg = (B / 2) * (R - r) / max(r * abs(np.sin(phi)), 1e-10)
        f = np.clip(arg, 0, 50)  # 防止 exp 溢出
        return (2.0 / np.pi) * np.arccos(np.exp(-f))

    def _glauert_correction(self, a: float, F: float) -> tuple[float, float]:
        """
        Glauert 高载荷修正。

        当轴向诱导因子 a > ac (~0.3-0.4) 时，动量理论的简单抛物线关系
        CT = 4a(1-a) 不再适用（实际中流管膨胀、出现湍流尾流）。
        Glauert 给出经验修正：
            a > ac:  CT = 4F(ac² + (1-2*ac)*a)
        保证在 a→1 时 CT 趋向合理的限值。

        返回: (a 的更新值, CT 值)
        """
        ac = 0.2  # 临界诱导因子
        if a < ac:
            return a, 4.0 * F * a * (1.0 - a)
        else:
            # Glauert 修正: CT = 4F*(ac² + (1-2ac)*a)
            CT = 4.0 * F * (ac**2 + (1.0 - 2.0 * ac) * a)
            return a, CT

    def solve(self, V: float, rpm: float) -> dict:
        """
        执行 BEMT 求解。

        参数
        ----
        V : float — 前进速度 (m/s)（来流速度）
        rpm : float — 转速 (RPM)

        返回
        ----
        result : dict
            Thrust_N, Torque_Nm, Power_W, efficiency,
            CT, CP, J (advance ratio),
            elements: list[dict] 每个叶素的详细结果
        """
        B = self.prop.n_blades
        R = self.prop.radius
        rh = self.prop.hub_radius
        omega = rpm * 2.0 * np.pi / 60.0  # rad/s
        n_rps = rpm / 60.0  # revolutions per second
        D = 2.0 * R
        rho = self.rho; mu = self.mu

        N = self.prop.n_elements
        elem_results = []

        Thrust = 0.0; Torque = 0.0; Power = 0.0

        for elem in self.prop.elements:
            r = elem.r_center; dr = elem.dr
            c = elem.chord; beta = elem.pitch_rad

            # ---- 初始化诱导因子 ----
            a = 0.0; a_prime = 0.0
            # 对于悬停(V≈0)，直接迭代诱导速度 v_h
            v_h = 0.0  # 轴向诱导速度（初始猜测）

            for iteration in range(self.max_iter):
                # 1. 合成来流（包含诱导速度 v_h）
                #    V_total_axial = V + v_h（质子加速后的轴向速度）
                #    动量理论中 a = v_h / V（V≠0），悬停时 V≈0 → 直接迭代 v_h
                Va = V + v_h                    # 轴向速度 = 远前方 + 诱导
                Vt = omega * r * (1.0 - a_prime)  # 切向速度
                V_rel = np.sqrt(Va**2 + Vt**2)
                phi = np.arctan2(Va, Vt)

                # 2. 局部迎角和雷诺数
                alpha_rad = beta - phi
                alpha_deg = np.degrees(alpha_rad)
                Re_local = rho * V_rel * c / mu

                # 3. NeuralFoil
                try:
                    nf_r = self.nf.solve(
                        geometry=self.prop.airfoil,
                        alphas=np.array([alpha_deg]),
                        Re=float(Re_local),
                    )
                    Cl = float(nf_r.CL[0])
                    Cd = float(nf_r.CD[0])
                except Exception:
                    Cl = 0.0; Cd = 0.01

                # 4. Prandtl tip loss
                F = self._prandtl_tip_loss(r, phi)
                F = max(F, 1e-6)

                # 5. 叶素理论
                cos_phi = np.cos(phi); sin_phi = np.sin(phi)
                Cn = Cl * cos_phi - Cd * sin_phi
                Ct = Cl * sin_phi + Cd * cos_phi

                dT = 0.5 * rho * V_rel**2 * c * Cn * B * dr
                dQ = 0.5 * rho * V_rel**2 * c * Ct * B * r * dr

                # 6. 动量理论 → 更新 v_h（轴向诱导速度）
                #    动量理论：dT = 4πr ρ (V + v_h) v_h F dr
                #    若 V≈0（悬停）：dT = 4πr ρ v_h² F dr
                #    解二次方程求 v_h
                denom_h = 4.0 * np.pi * r * rho * F * dr
                if denom_h > 1e-10:
                    # dT = 4πr ρ (V*v_h + v_h²) F dr = denom_h * (V*v_h + v_h²)
                    # → v_h² + V*v_h - dT/denom_h = 0
                    # → v_h = (-V + sqrt(V² + 4*dT/denom_h)) / 2
                    disc = V**2 + 4.0 * max(dT, 0.0) / denom_h
                    v_h_new = 0.5 * (-V + np.sqrt(max(disc, 0.0)))
                else:
                    v_h_new = v_h
                a = v_h_new / max(V, 1.0) if V > 0.1 else 0.5  # 归一化 a 供输出

                # 切向诱导因子（用 V_eff 防零除）
                V_eff = max(V + v_h_new, 1e-3)
                denom_q = 4.0 * np.pi * r**3 * rho * V_eff * omega * (1.0 - min(a, 0.5)) * F * dr
                if denom_q > 1e-10:
                    a_prime_new = dQ / denom_q
                    a_prime_new = np.clip(a_prime_new, -0.5, 0.5)
                else:
                    a_prime_new = a_prime

                # 收敛：检查 v_h 和 a' 变化
                v_h_change = abs(v_h_new - v_h)
                ap_change = abs(a_prime_new - a_prime)
                relax = 0.3
                v_h = v_h + relax * (v_h_new - v_h)
                a_prime = a_prime + relax * (a_prime_new - a_prime)

                if v_h_change < self.tol and ap_change < self.tol:
                    break

            # 记录该叶素结果
            dP = dQ * omega
            Thrust += dT; Torque += dQ; Power += dP
            elem_results.append({
                "r": r, "dr": dr, "chord": c,
                "phi_deg": np.degrees(phi),
                "alpha_deg": alpha_deg, "Re": Re_local,
                "Cl": Cl, "Cd": Cd, "F_tip": F,
                "a": v_h / max(V, 0.1), "a_prime": a_prime,
                "v_h": v_h,  # 诱导速度 (m/s)
                "dT_N": dT, "dQ_Nm": dQ, "dP_W": dP,
            })

        # ---- 积分结果 ----
        Power = Torque * omega  # P = Q * Ω
        # 无量纲系数
        # CT = T/(ρ n² D⁴), CP = P/(ρ n³ D⁵), J = V/(n D)
        CT = Thrust / (rho * n_rps**2 * D**4) if n_rps > 0 else 0
        CP = Power / (rho * n_rps**3 * D**5) if n_rps > 0 else 0
        J = V / (n_rps * D) if n_rps > 0 else 0
        eta = CT * J / CP if CP > 1e-10 else 0.0

        return {
            "V": V, "rpm": rpm, "omega_rad_s": omega,
            "Thrust_N": Thrust, "Torque_Nm": Torque, "Power_W": Power,
            "CT": CT, "CP": CP, "J": J, "efficiency": eta,
            "elements": elem_results,
            "n_iterations_total": sum(
                1 for _ in elem_results),  # approximate
        }

    def sweep_advance_ratio(self, V_list: list[float], rpm: float) -> list[dict]:
        """前进比扫掠：对一系列前进速度求解。"""
        results = []
        for V in V_list:
            r = self.solve(V=V, rpm=rpm)
            results.append(r)
        return results
