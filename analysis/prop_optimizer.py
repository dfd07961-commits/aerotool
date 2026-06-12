"""
螺旋桨自动优化器 (Propeller Auto-Optimizer)
============================================
自动搜索最优弦长 + 轮毂比组合，内部调 PropellerDesigner.design() 算最优扭转。

评分策略：
  - max_efficiency + 悬停 (V=0) → 按 FM (Figure of Merit) 排序
  - max_efficiency + 有速度 (V>0) → 按 efficiency 排序
  - max_thrust → 按 Thrust_N 排序
"""

import numpy as np

from geometry.propeller import PropellerGeometry
from geometry.airfoil import AirfoilGeometry
from solver.prop_designer import PropellerDesigner


def auto_design(
    airfoil: AirfoilGeometry,
    D: float,
    B: int,
    rpm: float,
    V: float = 0.0,
    mode: str = "max_efficiency",
    n_elements: int = 20,
    rho: float = 1.225,
    mu: float = 1.789e-5,
    nf_model: str = "large",
) -> tuple[PropellerGeometry, dict, list[dict]]:
    """
    自动搜索最优弦长 + 轮毂比组合。

    参数
    ----
    airfoil : AirfoilGeometry — 桨叶翼型
    D : float — 直径 (m)
    B : int — 桨叶数
    rpm : float — 转速
    V : float — 设计速度 (m/s)，0=悬停
    mode : str — "max_efficiency" 或 "max_thrust"
    n_elements : int — 径向离散叶素数
    rho, mu : float — 空气密度/粘度
    nf_model : str — NeuralFoil 模型大小

    返回
    ----
    best_prop : PropellerGeometry — 最优桨几何
    best_result : dict — 最优桨的 design() 完整结果
    all_candidates : list[dict] — 所有候选摘要（按 score 降序）
    """
    R = D / 2

    # 弦长范围按 D 缩放
    chord_roots = [round(D * f, 4) for f in [0.04, 0.06, 0.08, 0.10, 0.14]]
    chord_tips  = [round(D * f, 4) for f in [0.02, 0.03, 0.05, 0.07]]
    hub_fracs   = [0.08, 0.12, 0.18]

    designer = PropellerDesigner(
        airfoil=airfoil, rho=rho, mu=mu, nf_model=nf_model,
    )
    all_candidates = []

    for cr in chord_roots:
        for ct in chord_tips:
            if ct >= cr:
                continue  # 桨尖弦长不应 >= 桨根
            for hf in hub_fracs:
                try:
                    prop, result = designer.design(
                        D=D, B=B, rpm=rpm, V=V, mode=mode,
                        chord_root=cr, chord_tip=ct,
                        n_elements=n_elements,
                        hub_radius_frac=hf,
                    )

                    candidate = {
                        "chord_root": cr,
                        "chord_tip": ct,
                        "hub_radius_frac": hf,
                        "Thrust_N": result["Thrust_N"],
                        "Power_W": result["Power_W"],
                        "efficiency": result["efficiency"],
                        "FM": result.get("FM", 0),
                        "tip_mach": result.get("tip_mach", 0),
                        "feasible": True,
                        "error": None,
                        # 内部传递完整对象
                        "_prop": prop,
                        "_result": result,
                    }

                    # 评分
                    if mode == "max_thrust":
                        candidate["score"] = result["Thrust_N"]
                    else:
                        if V == 0:
                            candidate["score"] = result.get("FM", 0)
                        else:
                            candidate["score"] = result["efficiency"]

                    all_candidates.append(candidate)

                except Exception as e:
                    all_candidates.append({
                        "chord_root": cr, "chord_tip": ct,
                        "hub_radius_frac": hf,
                        "Thrust_N": 0, "Power_W": 0,
                        "efficiency": 0, "FM": 0,
                        "tip_mach": 0, "score": -1,
                        "feasible": False, "error": str(e),
                        "_prop": None, "_result": None,
                    })

    # 按 score 降序排
    all_candidates.sort(key=lambda c: c["score"], reverse=True)

    # 取最优
    best = all_candidates[0]
    best_prop = best.pop("_prop")
    best_result = best.pop("_result")

    # 清理内部对象，只保留摘要
    for c in all_candidates:
        c.pop("_prop", None)
        c.pop("_result", None)

    return best_prop, best_result, all_candidates
