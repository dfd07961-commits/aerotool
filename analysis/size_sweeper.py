"""
尺寸扫描反求 (Size Sweeper)
=============================
分析层：固定翼型，扫描尺寸参数（弦长/展长），找出满足性能目标的尺寸。

这是"定翼型选尺寸"的实现——工程设计中的反求流程：
  给定：翼型 + 飞行速度 + 目标升力（或目标 CL）
  扫描：弦长（或机翼尺寸）
  输出：各尺寸下的性能 + 推荐尺寸

同时提供便捷的 Re 计算工具：
  Re = ρ * V * c / μ
  海平面: ρ=1.225 kg/m³, μ=1.789e-5 Pa·s
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.airfoil import AirfoilGeometry, naca_airfoil, dat_airfoil
from solver.neuralfoil_solver import NeuralFoilSolver
from analysis.polar_analysis import compute_polar


def reynolds_from_speed(V: float, c: float, rho: float = 1.225, mu: float = 1.789e-5) -> float:
    """
    根据速度和弦长计算雷诺数。
    Re = ρ * V * c / μ
    """
    return rho * V * c / mu


def speed_from_reynolds(Re: float, c: float, rho: float = 1.225, mu: float = 1.789e-5) -> float:
    """根据雷诺数和弦长反算速度。"""
    return Re * mu / (rho * c)


def sweep_chord(
    airfoil: AirfoilGeometry,
    V: float,
    target_lift_N: float | None = None,
    target_CL: float | None = None,
    span: float = 1.0,
    chord_range: tuple = (0.05, 0.5),
    n_steps: int = 20,
    alphas_deg: np.ndarray | None = None,
    rho: float = 1.225,
    mu: float = 1.789e-5,
) -> list[dict]:
    """
    固定翼型 + 速度，扫描弦长，找出满足目标升力的尺寸。

    对每个弦长：Re = ρVc/μ → NeuralFoil 求解 → 极曲线分析 →
    按目标 CL 或目标升力找对应的迎角 → 记录性能。

    参数
    ----
    airfoil : 翼型
    V : 飞行速度 (m/s)
    target_lift_N : 目标升力 (N)，与 target_CL 二选一
    target_CL : 目标升力系数，与 target_lift_N 二选一
    span : 翼展 (m)，用于把 CL 换算成实际升力 L = ½ρV²·S·CL
    chord_range : (c_min, c_max) 扫描范围
    n_steps : 扫描步数
    alphas_deg : 迎角扫描数组，默认 -5°~15°

    返回
    ----
    results : list[dict] — 每个弦长的分析结果
    """
    if alphas_deg is None:
        alphas_deg = np.linspace(-5, 15, 41)
    chords = np.linspace(chord_range[0], chord_range[1], n_steps)
    solver = NeuralFoilSolver(model_size="large")
    results = []

    for c in chords:
        Re = reynolds_from_speed(V, c, rho, mu)
        aero = solver.solve(geometry=airfoil, alphas=alphas_deg, Re=Re)
        try:
            polar = compute_polar(aero, min_confidence=0.3)
        except ValueError:
            # 低 Re 下 NeuralFoil 可能无足够高置信度数据点 → 跳过该尺寸
            results.append({"chord": c, "Re": Re, "S": c*span, "skip": True})
            continue

        # 查目标 CL 或目标升力对应的性能
        S = c * span  # 机翼面积
        q = 0.5 * rho * V**2

        if target_CL is not None:
            idx = np.argmin(np.abs(polar.CL - target_CL))
            cl_target = polar.CL[idx]
            alpha_target = polar.alpha[idx]
            cd_at_target = polar.CD[idx]
            ld_at_target = cl_target / cd_at_target if cd_at_target > 0 else 0
            lift_N = q * S * cl_target
        elif target_lift_N is not None:
            cl_needed = target_lift_N / (q * S)
            idx = np.argmin(np.abs(polar.CL - cl_needed))
            cl_target = polar.CL[idx]
            alpha_target = polar.alpha[idx]
            cd_at_target = polar.CD[idx]
            ld_at_target = cl_target / cd_at_target if cd_at_target > 0 else 0
            lift_N = target_lift_N
        else:
            # 无目标时用最佳 L/D 点
            idx = np.argmax(polar.LD_ratio)
            cl_target = polar.best_LD_CL
            alpha_target = polar.best_LD_alpha
            cd_at_target = polar.CD[idx]
            ld_at_target = polar.best_LD
            lift_N = q * S * cl_target

        results.append({
            "chord": c, "Re": Re, "S": S,
            "CL_target": cl_target, "alpha_target": alpha_target,
            "CD_at_target": cd_at_target, "LD_at_target": ld_at_target,
            "lift_N": lift_N, "drag_N": q * S * cd_at_target,
            "best_LD": polar.best_LD, "Cd_min": polar.CD.min(),
            "Cl_max": polar.CL.max(),
        })

    # 如果指定了目标，标记最接近的
    if target_lift_N is not None or target_CL is not None:
        for r in results:
            if target_lift_N is not None:
                r["meets_target"] = abs(r["lift_N"] - target_lift_N) / target_lift_N < 0.05
            else:
                r["meets_target"] = abs(r["CL_target"] - target_CL) / target_CL < 0.05

    return results


def sweep_span_for_lift(
    airfoil: AirfoilGeometry,
    V: float,
    chord: float,
    target_lift_N: float,
    span_range: tuple = (0.5, 5.0),
    n_steps: int = 20,
    alphas_deg: np.ndarray | None = None,
    rho: float = 1.225,
    mu: float = 1.789e-5,
) -> list[dict]:
    """
    固定翼型 + 弦长 + 速度，扫描展长，找出产生目标升力所需的尺寸。

    返回 list[dict]，每项包含 span, S, CL_needed, alpha, L/D 等。
    """
    if alphas_deg is None:
        alphas_deg = np.linspace(-5, 15, 41)
    spans = np.linspace(span_range[0], span_range[1], n_steps)
    # Re 由弦长决定（与展长无关）
    Re = reynolds_from_speed(V, chord, rho, mu)
    solver = NeuralFoilSolver(model_size="large")
    aero = solver.solve(geometry=airfoil, alphas=alphas_deg, Re=Re)
    polar = compute_polar(aero, min_confidence=0.3)
    q = 0.5 * rho * V**2

    results = []
    for b in spans:
        S = chord * b
        cl_needed = target_lift_N / (q * S)
        idx = np.argmin(np.abs(polar.CL - cl_needed))
        cl_achieved = polar.CL[idx]
        alpha = polar.alpha[idx]
        cd = polar.CD[idx]
        ld = cl_achieved / cd if cd > 0 else 0
        lift_achieved = q * S * cl_achieved
        results.append({
            "span": b, "S": S, "AR": b/chord,
            "CL_needed": cl_needed, "CL_achieved": cl_achieved,
            "alpha_deg": alpha, "CD": cd, "LD": ld,
            "lift_N": lift_achieved,
            "meets_target": abs(lift_achieved - target_lift_N)/target_lift_N < 0.05,
        })
    return results
