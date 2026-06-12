"""
条带理论 (Strip Theory) 求解器
================================
将 VLM（三维无粘）和 NeuralFoil（二维有粘）结合，
得到包含粘性阻力的完整三维机翼气动特性。

核心原理：
  1. VLM 解出展向环量分布 Γ(y) 和诱导下洗 w(y)
  2. 每个展向条带计算局部有效迎角：
       α_eff(y) = α_geom + twist(y) - α_i(y)
       其中 α_i(y) ≈ w_bound(y) / V∞（下洗角）
     → 三维机翼的下洗效应使各条带实际"看到的"迎角小于几何迎角
  3. 对每个条带，用 NeuralFoil 查该翼型在该有效迎角 + 局部雷诺数下的
     二维特性（Cl_2d, Cd_2d 含粘性, Cm_2d, 置信度/失速判断）
  4. 展向积分：CL 用 VLM 的结果（三维升力更准），
     CDv 用各条带 Cd_2d 沿展向积分，CD = CDi(VLM) + CDv(粘性)

这样就弥补了纯 VLM 没有粘性阻力的缺陷，也弥补了纯 NeuralFoil
没有三维诱导效应的缺陷。

参考文献：
  - Schlichting & Truckenbrodt, "Aerodynamics of the Airplane"
  - Anderson, "Fundamentals of Aerodynamics", Ch.5 (lifting line + viscous)
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.wing import WingGeometry
from geometry.airfoil import AirfoilGeometry
from solver.vlm_solver import VLMSolver
from solver.neuralfoil_solver import NeuralFoilSolver


class StripTheorySolver:
    """
    条带理论求解器：VLM（无粘三维） + NeuralFoil（有粘二维）。

    用法
    ----
    >>> wing = WingGeometry(span=10, chord=1, taper_ratio=0.5, airfoil=naca_airfoil("2412"))
    >>> solver = StripTheorySolver(wing, Re_ref=1e6)
    >>> result = solver.solve(alpha=5.0, V_inf=30.0)
    >>> print(f"CL={result['CL']:.3f}  CDi={result['CDi']:.4f}  CDv={result['CDv']:.4f}")
    """

    def __init__(
        self,
        wing: WingGeometry,
        Re_ref: float = 1e6,          # 参考雷诺数（基于翼根弦长）
        nf_model_size: str = "large",  # NeuralFoil 模型大小
        V_inf_for_Re: float | None = None,  # 算雷诺数的参考速度（默认同 solve 的 V_inf）
        rho: float = 1.225,           # 空气密度
        mu: float = 1.789e-5,         # 动力粘度 (Pa·s)，默认海平面
    ):
        self.wing = wing
        self.Re_ref = Re_ref
        self.nf_model_size = nf_model_size
        self._V_inf_Re = V_inf_for_Re
        self.rho = rho
        self.mu = mu

        if wing.airfoil is None:
            raise ValueError(
                "StripTheorySolver 需要机翼指定剖面翼型。"
                "请在 WingGeometry 中设置 airfoil= 参数，例如：\n"
                "  from geometry.airfoil import naca_airfoil\n"
                "  wing = WingGeometry(..., airfoil=naca_airfoil('2412'))"
            )

        # 内部创建 VLM 和 NeuralFoil 求解器
        self._vlm = VLMSolver(wing)
        self._nf_solver = NeuralFoilSolver(model_size=nf_model_size)

    def solve(self, alpha: float, V_inf: float = 30.0) -> dict:
        """
        执行条带理论分析。

        参数
        ----
        alpha : float
            几何迎角（度）。
        V_inf : float
            来流速度 (m/s)。

        返回
        ----
        result : dict
            CL, CDi, CDv, CD, spanwise 分布等
        """
        N = self.wing.n_spanwise
        dy = self.wing.span / N
        S = self.wing.area
        twist_deg = np.array([p.twist_deg for p in self.wing.panels])
        chords = np.array([p.chord for p in self.wing.panels])

        # ============================================================
        # 第 1 步：VLM 求解 → Γ, 诱导下洗, CDi
        # ============================================================
        vlm_result = self._vlm.solve(alpha=alpha, V_inf=V_inf, rho=self.rho)
        Gamma = vlm_result["Gamma"]
        CDi = vlm_result["CDi"]
        CL_vlm = vlm_result["CL"]
        downwash_bound = vlm_result["downwash"]  # B @ Γ, z 向诱导速度（负=下洗）

        # ============================================================
        # 第 2 步：计算每个条带的局部有效迎角
        # ============================================================
        # 诱导下洗角 α_i = atan(-downwash / V_inf) ≈ -downwash / V_inf
        #   downwash 为负（向下）→ α_i 为正 → 实际有效迎角减小
        # 有效迎角 = 几何迎角 + 扭转角 - 诱导下洗角
        alpha_rad = np.radians(alpha)
        twist_rad = np.radians(twist_deg)
        alpha_i_rad = np.arctan(-downwash_bound / V_inf)  # 诱导角，正值表示向下
        alpha_eff_rad = alpha_rad + twist_rad - alpha_i_rad
        alpha_eff_deg = np.degrees(alpha_eff_rad)

        # ============================================================
        # 第 3 步：每个条带调用 NeuralFoil → 二维粘性特性
        # ============================================================
        # 局部雷诺数：Re(y) = ρ·V_inf·c(y)/μ
        # 各条带弦长不同 → 雷诺数不同（锥度翼的翼尖 Re 小于翼根）
        if self._V_inf_Re is not None:
            Re_V = self._V_inf_Re
        else:
            Re_V = V_inf
        local_Re = self.rho * Re_V * chords / self.mu

        # 对每个条带逐一调用 NeuralFoil
        Cl_2d = np.zeros(N)
        Cd_2d = np.zeros(N)
        confidence_2d = np.zeros(N)
        is_near_stall = np.zeros(N, dtype=bool)

        for j in range(N):
            try:
                nf_result = self._nf_solver.solve(
                    geometry=self.wing.airfoil,
                    alphas=np.array([alpha_eff_deg[j]]),
                    Re=local_Re[j],
                )
                Cl_2d[j] = float(nf_result.CL[0])
                Cd_2d[j] = float(nf_result.CD[0])
                confidence_2d[j] = float(nf_result.confidence[0])

                # 失速判断：置信度低 或 Cl 接近峰值（经验阈值）
                if confidence_2d[j] < 0.8:
                    is_near_stall[j] = True
            except Exception:
                # NeuralFoil 对该条带计算失败 → 标记为不可靠
                Cl_2d[j] = 0.0
                Cd_2d[j] = 0.0
                confidence_2d[j] = 0.0
                is_near_stall[j] = True

        # ============================================================
        # 第 4 步：展向积分 → 粘性阻力
        # ============================================================
        # CDv = (1/S) ∫ Cd_2d(y) · c(y) dy   (二维粘性阻力系数沿展向面积加权)
        # 物理：每个条带的粘性阻力 = ½ρV² · Cd_2d(y) · c(y) · dy
        #       总粘性阻力系数的定义是对 ½ρV²S 归一化
        CDv = np.sum(Cd_2d * chords) * dy / S

        # 总阻力 = 诱导阻力（VLM）+ 粘性阻力（NeuralFoil）
        CD_total = CDi + CDv

        # ============================================================
        # 打包结果
        # ============================================================
        return {
            "alpha": alpha,
            "CL": CL_vlm,           # 总升力系数（来自 VLM）
            "CDi": CDi,             # 诱导阻力系数（来自 VLM）
            "CDv": CDv,             # 粘性阻力系数（来自 NeuralFoil 条带积分）
            "CD": CD_total,         # 总阻力系数
            "Gamma": Gamma,
            "Cl_local": vlm_result["Cl_local"],
            "downwash_bound": downwash_bound,
            # 条带结果（展向分布）
            "alpha_eff_deg": alpha_eff_deg,
            "alpha_i_deg": np.degrees(alpha_i_rad),
            "local_Re": local_Re,
            "Cl_2d": Cl_2d,
            "Cd_2d": Cd_2d,
            "confidence_2d": confidence_2d,
            "is_near_stall": is_near_stall,
            "y_positions": vlm_result["y_positions"],
            "chords": chords,
            # 元数据
            "solver": "StripTheory (VLM + NeuralFoil)",
            "nf_model_size": self.nf_model_size,
        }

    def summary(self, result: dict) -> str:
        """打印粘性修正摘要"""
        lines = [
            "=" * 55,
            "  条带理论粘性修正结果",
            "=" * 55,
            f"  总升力系数 CL   : {result['CL']:.4f}",
            f"  诱导阻力 CDi     : {result['CDi']:.5f}",
            f"  粘性阻力 CDv     : {result['CDv']:.5f}",
            f"  总阻力 CD        : {result['CD']:.5f}",
            f"  粘性占比 CDv/CD  : {result['CDv']/result['CD']*100:.1f}%",
            "=" * 55,
        ]
        # 失速预警
        stall_count = result["is_near_stall"].sum()
        if stall_count > 0:
            lines.append(f"  [!] {stall_count}/{self.wing.n_spanwise} 个条带接近失速")
        return "\n".join(lines)
