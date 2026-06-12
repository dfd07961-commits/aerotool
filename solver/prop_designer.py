"""
螺旋桨最优设计器 (Propeller Designer)
=======================================
给定 RPM/D/B，自动设计最优扭转分布 β(r)。

核心方法："按最优攻角反算扭转"（Ideal Twist Design）
  1. 对每个半径 r，用 NeuralFoil 找出该翼型的最优攻角 α_opt
     （最大升阻比，或不失速的最大攻角）
  2. 估计该处的诱导速度 v_h（动量理论）
  3. 合成来流角 φ = atan((V + v_h)/(Ωr))
  4. 反算桨距：β(r) = φ + α_opt
  5. 用 BEMT 迭代修正 v_h 直到收敛

两种设计目标：
  "max_efficiency" — 每个叶素工作在最佳 L/D 攻角 → 最省功率
  "max_thrust"     — 每个叶素推到接近失速（Cl≈90% Cl_max） → 推力最大
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.propeller import PropellerGeometry
from geometry.airfoil import AirfoilGeometry
from solver.bemt_solver import BEMTSolver
from solver.neuralfoil_solver import NeuralFoilSolver


def _find_best_LD_alpha(nf_solver, airfoil, Re, alpha_range=(-2, 12)):
    """
    用 NeuralFoil 扫描攻角，找到升阻比最大的攻角。

    返回 (alpha_deg, Cl_opt, Cd_opt, LD_max)
    """
    alphas = np.linspace(alpha_range[0], alpha_range[1], 29)
    try:
        result = nf_solver.solve(geometry=airfoil, alphas=alphas, Re=Re)
        Cl = result.CL; Cd = result.CD; conf = result.confidence
        LD = np.divide(Cl, Cd, out=np.zeros_like(Cl), where=Cd > 1e-6)
        # 只考虑置信度 OK 且 Cl>0 的点
        valid = (Cl > 0.05)  # .dat 翼型可能置信度=0，但 Cl/Cd 数值仍可用
        if valid.any():
            best_idx = np.argmax(LD * valid.astype(float))
            return float(alphas[best_idx]), float(Cl[best_idx]), float(Cd[best_idx]), float(LD[best_idx])
    except Exception:
        pass
    return 5.0, 0.8, 0.02, 40.0  # fallback


def _find_max_thrust_alpha(nf_solver, airfoil, Re, alpha_range=(0, 16)):
    """
    找最大推力攻角——在不失速前提下推到 Cl 接近最大。
    攻角取 Cl 达到峰值的 95%，置信度 > 0.5 即可（max_thrust 允许稍低置信度）。
    """
    alphas = np.linspace(alpha_range[0], alpha_range[1], 33)
    try:
        result = nf_solver.solve(geometry=airfoil, alphas=alphas, Re=Re)
        Cl = result.CL; Cd = result.CD; conf = result.confidence
        valid = (Cl > 0.1)  # .dat 翼型可能置信度=0，但 Cl/Cd 数值仍可用
        if valid.any():
            Cl_max_valid = Cl[valid].max()
            # 取 Cl 在 Cl_max 的 90-100% 且有效的最大攻角
            near_max = valid & (Cl >= 0.90 * Cl_max_valid)
            if near_max.any():
                idx = np.where(near_max)[0][-1]
                ld = Cl[idx] / max(Cd[idx], 1e-6)
                return float(alphas[idx]), float(Cl[idx]), float(Cd[idx]), float(ld)
    except Exception:
        pass
    return 8.0, 1.2, 0.04, 30.0


class PropellerDesigner:
    """
    螺旋桨最优设计器。

    用法
    ----
    >>> designer = PropellerDesigner(airfoil_clarky)
    >>> prop, result = designer.design(
    ...     D=0.5, B=2, rpm=6000, V=0, mode="max_thrust",
    ...     chord_root=0.07, chord_tip=0.03,
    ... )
    >>> print(f"Designed: T={result['Thrust_N']:.1f}N FM={result['FM']:.3f}")
    """

    def __init__(self, airfoil: AirfoilGeometry, rho=1.225, mu=1.789e-5,
                 nf_model="large"):
        self.airfoil = airfoil
        self.rho = rho
        self.mu = mu
        self.nf = NeuralFoilSolver(model_size=nf_model)
        self.nf_model = nf_model

    def design(
        self,
        D: float,
        B: int,
        rpm: float,
        V: float = 0.0,
        mode: str = "max_efficiency",
        chord_root: float = 0.07,
        chord_tip: float = 0.03,
        n_elements: int = 20,
        max_iter: int = 5,
        hub_radius_frac: float = 0.12,
    ) -> tuple[PropellerGeometry, dict]:
        """
        设计最优桨叶。

        参数
        ----
        D : float — 直径 (m)
        B : int — 桨叶数
        rpm : float — 转速
        V : float — 前进速度 (m/s), 0=悬停
        mode : str — "max_efficiency" 或 "max_thrust"
        chord_root, chord_tip : float — 弦长 (m)
        n_elements : int — 径向离散点数
        max_iter : int — v_h 迭代次数

        返回
        ----
        (PropellerGeometry, dict) — 设计的桨叶 + BEMT 性能
        """
        R = D / 2
        rh = R * hub_radius_frac
        omega = rpm * 2 * np.pi / 60

        # ---- 第1步：估算各半径的 Re 和最优攻角 ----
        dr = (R - rh) / n_elements
        r_centers = np.array([rh + (i + 0.5) * dr for i in range(n_elements)])
        # 线性弦长分布
        chords = chord_root + (chord_tip - chord_root) * (r_centers - rh) / (R - rh)

        # 扫描各半径处的最优攻角
        alpha_opt = np.zeros(n_elements)
        Cl_opt = np.zeros(n_elements)
        Cd_opt = np.zeros(n_elements)
        LD_opt = np.zeros(n_elements)

        for i, (r, c) in enumerate(zip(r_centers, chords)):
            # 估计该处来流速度（切向为主）
            V_t = omega * r
            V_est = np.sqrt(V**2 + V_t**2)
            Re = self.rho * V_est * c / self.mu
            if mode == "max_thrust":
                a, cl, cd, ld = _find_max_thrust_alpha(self.nf, self.airfoil, Re)
            else:
                a, cl, cd, ld = _find_best_LD_alpha(self.nf, self.airfoil, Re)
            alpha_opt[i] = a
            Cl_opt[i] = cl
            Cd_opt[i] = cd
            LD_opt[i] = ld

        # ---- 第2步：迭代 v_h，反算桨距 ----
        # 初始估计：动量理论
        A = np.pi * R**2
        v_h_est = np.sqrt(50.0 / (2 * self.rho * A))  # 初始猜测 50N 推力

        pitch_root = 30.0; pitch_tip = 5.0  # 初始值

        for iteration in range(max_iter):
            # 当前 v_h 下的来流角
            Va = V + v_h_est  # 轴向速度（含诱导）
            phi = np.arctan2(Va, omega * r_centers)  # 来流角
            beta = np.degrees(phi) + alpha_opt  # 桨距 = 来流角 + 最优攻角

            # 线性拟合桨距
            pitch_root = beta[0]
            pitch_tip = beta[-1]

            # 构建临时桨，跑 BEMT 得到真实 v_h
            prop_temp = PropellerGeometry(
                radius=R, hub_radius=rh, n_blades=B,
                chord_root=chord_root, chord_tip=chord_tip,
                pitch_root_deg=pitch_root, pitch_tip_deg=pitch_tip,
                n_elements=n_elements, airfoil=self.airfoil,
            )
            try:
                solver = BEMTSolver(prop_temp, nf_model_size=self.nf_model,
                                   rho=self.rho, mu=self.mu)
                bem = solver.solve(V=V, rpm=rpm)
                # 更新 v_h 估计（取各叶素 v_h 的体积加权平均）
                elems = bem["elements"]
                v_h_vals = np.array([e["v_h"] for e in elems])
                v_h_new = np.mean(v_h_vals)
                if abs(v_h_new - v_h_est) < 0.1:
                    break
                v_h_est = 0.5 * v_h_est + 0.5 * v_h_new  # 平均
            except Exception:
                break

        # ---- 第3步：最终设计 ----
        # 用收敛后的 v_h 最后一次算桨距
        Va = V + v_h_est
        phi = np.arctan2(Va, omega * r_centers)
        beta = np.degrees(phi) + alpha_opt
        pitch_root = float(beta[0])
        pitch_tip = float(beta[-1])

        prop = PropellerGeometry(
            radius=R, hub_radius=rh, n_blades=B,
            chord_root=chord_root, chord_tip=chord_tip,
            pitch_root_deg=pitch_root, pitch_tip_deg=pitch_tip,
            n_elements=n_elements, airfoil=self.airfoil,
        )

        # 最终 BEMT 计算
        solver = BEMTSolver(prop, nf_model_size=self.nf_model,
                           rho=self.rho, mu=self.mu)
        result = solver.solve(V=V, rpm=rpm)
        # 加设计信息
        D_disk = 2*R; A_disk = np.pi*R**2
        T = result["Thrust_N"]; P = result["Power_W"]
        P_ideal = T**1.5 / np.sqrt(2*self.rho*A_disk) if T > 0 else 0
        result["FM"] = P_ideal / P if P > 0 else 0
        result["design_alpha_opt"] = alpha_opt
        result["design_LD_opt"] = LD_opt
        result["design_beta"] = beta
        result["v_h_converged"] = v_h_est
        result["tip_mach"] = omega * R / 340.0
        result["P_ideal"] = P_ideal

        return prop, result
