"""
涡格法 (Vortex Lattice Method) 求解器
======================================
基于势流理论的三维机翼气动求解器。
实现标准 VLM 流程：马蹄涡 + 毕奥-萨伐尔定律 + 物面无穿透条件。

物理假设：
  - 无粘、不可压、势流（∇²ϕ = 0）
  - 升力面近似（机翼厚度为零，用中弧面代表）
  - 流动附着（无分离），库塔条件自动满足

求解流程：
  1. 展向离散机翼为 N 个面板，每个放一个马蹄涡
  2. 用毕奥-萨伐尔定律计算影响系数矩阵 A[i][j]
  3. 建立右端项 b[i] = -V∞·n（物面无穿透）
  4. 解 A·Γ = b 得环量分布
  5. 由环量计算 CL, CDi, 展向升力分布

参考文献：
  - Katz & Plotkin, "Low-Speed Aerodynamics", 2nd ed., Chapter 12
  - Bertin & Cummings, "Aerodynamics for Engineers", 6th ed.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.wing import WingGeometry, WingPanel


# ============================================================
# 毕奥-萨伐尔定律（Biot-Savart Law）计算
# ============================================================

def biot_savart_segment(
    P: np.ndarray,        # shape (3,) — 目标点
    A: np.ndarray,        # shape (3,) — 涡段起点
    B: np.ndarray,        # shape (3,) — 涡段终点
    gamma: float = 1.0,   # 环量强度
    eps: float = 1e-12,   # 防除零小量
) -> np.ndarray:
    """
    计算一段直涡丝对空间一点 P 的诱导速度（毕奥-萨伐尔定律）。

    涡段从 A 到 B，环量为 Γ（右旋法则：右手拇指指向 A→B 方向，
    四指弯曲方向为诱导速度方向）。

    公式（向量形式）：
        令 r0 = B - A                （涡段方向向量）
           r1 = P - A                （起点到目标点）
           r2 = P - B                （终点到目标点）

        v_ind = (Γ/(4π)) · (r1 × r2) / |r1 × r2|² · [r0·r1/|r1| - r0·r2/|r2|]

    推导思路：
      这是将毕奥-萨伐尔微分形式 dB = (μ₀/4π) (I dl × r̂)/r² 沿直涡段积分
      的结果。对流体力学，μ₀I 替换为 Γ。

    参数
    ----
    P : np.ndarray, shape (3,)
        观察点（如控制点）坐标 (x, y, z)。
    A, B : np.ndarray, shape (3,)
        涡段的起点和终点坐标。
    gamma : float
        涡段环量强度。
    eps : float
        防止数值除零的小量（当目标点恰好落在涡线上时）。

    返回
    ----
    v_ind : np.ndarray, shape (3,)
        诱导速度向量 (vx, vy, vz)。
    """
    r0 = B - A  # 涡段向量
    r1 = P - A  # 起点 → 目标点
    r2 = P - B  # 终点 → 目标点

    # r1 和 r2 的叉乘（垂直于涡段与目标点构成的平面）
    cross = np.cross(r1, r2)
    cross_sq = np.dot(cross, cross)

    # 如果目标点在涡段延长线上（cross ≈ 0），贡献为 0
    if cross_sq < eps:
        return np.zeros(3)

    # 计算标量因子
    norm_r1 = np.linalg.norm(r1)
    norm_r2 = np.linalg.norm(r2)

    if norm_r1 < eps or norm_r2 < eps:
        return np.zeros(3)

    # r0·(r1/|r1| - r2/|r2|) —— 涡段两端对目标点张角的余弦差
    factor = np.dot(r0, r1 / norm_r1 - r2 / norm_r2)

    v_ind = (gamma / (4 * np.pi)) * cross / cross_sq * factor
    return v_ind


def biot_savart_horseshoe(
    P: np.ndarray,              # shape (3,) — 控制点
    panel: WingPanel,           # 当前面板
    gamma: float = 1.0,         # 环量强度
    x_far: float = 1e6,         # 远场下游距离
) -> np.ndarray:
    """
    计算一个完整马蹄涡对空间一点 P 的诱导速度。

    标准 VLM 马蹄涡由三段组成（形成闭环）：
      第 1 段：左尾随涡 —— 从远方(x_far)来到附着涡左端，方向 -x
      第 2 段：附着涡   —— 从左端到右端沿 +y 方向
      第 3 段：右尾随涡 —— 从附着涡右端去远方(x_far)，方向 +x

    三段涡量相同（亥姆霍兹定理：涡管强度处处相等）。

    【关键】左尾随涡方向 -x、右尾随涡方向 +x，与附着涡 +y 共同
    形成闭环（远方由"起动涡"闭合）。这个方向约定是 VLM 矩阵
    对称性的保证，也是正确模拟诱导下洗分布的前提。
    """
    xv = panel.x_bound
    yL = panel.y_left
    yR = panel.y_right

    v_total = np.zeros(3)

    # ---- 第 1 段：左尾随涡 ----
    # 方向：从远方 (x_far, yL, 0) → 附着涡左端 (xv, yL, 0)，沿 -x
    # 物理：环量从远方"收回"到机翼左端
    v_total += biot_savart_segment(
        P,
        np.array([x_far, yL, 0.0]),   # 起点：远方
        np.array([xv, yL, 0.0]),      # 终点：附着涡左端
        gamma=gamma,
    )

    # ---- 第 2 段：附着涡 ----
    # 方向：从 (xv, yL, 0) → (xv, yR, 0)，沿 +y
    # 物理：环量沿翼展方向的"主力"，产生升力
    v_total += biot_savart_segment(
        P,
        np.array([xv, yL, 0.0]),
        np.array([xv, yR, 0.0]),
        gamma=gamma,
    )

    # ---- 第 3 段：右尾随涡 ----
    # 方向：从 (xv, yR, 0) → 远方 (x_far, yR, 0)，沿 +x
    # 物理：环量从机翼右端"释放"到远方
    v_total += biot_savart_segment(
        P,
        np.array([xv, yR, 0.0]),
        np.array([x_far, yR, 0.0]),
        gamma=gamma,
    )

    return v_total


# ============================================================
# VLM 求解器
# ============================================================

class VLMSolver:
    """
    涡格法（VLM）求解器。

    遵循已有求解器接口约定（与 NeuralFoilSolver 风格一致），
    便于上层分析/显示层直接复用。

    用法示例
    --------
    >>> wing = WingGeometry(span=10, chord=1, n_spanwise=20)
    >>> solver = VLMSolver(wing)
    >>> result = solver.solve(alpha=5.0, V_inf=30.0, rho=1.225)
    >>> print(f"CL={result['CL']:.4f}, CDi={result['CDi']:.4f}")
    """

    def __init__(self, wing: WingGeometry, x_far: float | None = None):
        """
        参数
        ----
        wing : WingGeometry
            机翼几何（必须已调用 discretize()）。
        x_far : float or None
            尾随涡的远场下游距离 (m)。若为 None，自动设为 1000×b。
        """
        self.wing = wing
        self.N = wing.n_spanwise  # 面板数

        # 远场距离：默认取 1000 倍翼展，足够近似半无限长
        self.x_far = x_far if x_far is not None else 1000 * wing.span

        # 预计算影响系数矩阵（与迎角无关，只需算一次）
        self._A = None  # 延迟计算，在 solve() 中按需构建

    def _compute_influence_matrix(self) -> np.ndarray:
        """
        计算影响系数矩阵 A（在控制点处，用于边界条件）。
        """
        return self._compute_matrix_at(
            [p.x_control for p in self.wing.panels],
            [p.y_center for p in self.wing.panels],
        )

    def _compute_bound_vortex_matrix(self) -> np.ndarray:
        """
        计算附着涡位置的影响系数矩阵 B（用于诱导阻力）。

        B[i][j] = 面板 j 的马蹄涡在面板 i 附着涡中点处的 z 向诱导速度。
        附着涡中点 = (c/4, y_center, 0)。

        这是因为库塔-茹科夫斯基力的方向取决于附着涡处的局部流速，
        用 B @ Γ 得到的就是用于计算诱导阻力的下洗速度。
        """
        return self._compute_matrix_at(
            [p.x_bound for p in self.wing.panels],
            [p.y_center for p in self.wing.panels],
        )

    def _compute_matrix_at(
        self, x_list: list[float], y_list: list[float]
    ) -> np.ndarray:
        """
        计算所有马蹄涡在所有指定位置处的 z 向诱导速度矩阵。

        参数
        ----
        x_list, y_list : 计算点的 x 和 y 坐标列表，长度 = N

        返回
        ----
        M : np.ndarray, shape (N, N)
            M[i][j] = 面板 j 的单位马蹄涡在 (x_i, y_i, 0) 处的 z 向速度
        """
        N = self.N
        M = np.zeros((N, N))
        for i in range(N):
            P = np.array([x_list[i], y_list[i], 0.0])
            for j in range(N):
                v_ind = biot_savart_horseshoe(
                    P, self.wing.panels[j], gamma=1.0, x_far=self.x_far
                )
                M[i, j] = v_ind[2]
        return M

    def solve(
        self,
        alpha: float | np.ndarray,
        V_inf: float = 30.0,
        rho: float = 1.225,
    ) -> dict:
        """
        执行涡格法求解。

        参数
        ----
        alpha : float or np.ndarray
            迎角（度）。可以是标量或数组（批量计算不同迎角）。
        V_inf : float
            来流速度 (m/s)。
        rho : float
            空气密度 (kg/m³)。海平面标准值 ≈ 1.225。
            注意：VLM 是势流方法，CL 和 CDi 不依赖 ρ。
            ρ 仅在需要实际力（牛顿）时才用到。

        返回
        ----
        result : dict
            包含以下键值：
            - 'alpha': 迎角（度）
            - 'CL': 总升力系数
            - 'CDi': 总诱导阻力系数
            - 'Gamma': 环量分布，shape (N,) 或 (len(alpha), N)
            - 'Cl_local': 展向升力系数分布
            - 'downwash': 各面板的下洗速度 (m/s)
            - 'A': 影响系数矩阵
        """
        # 确保矩阵已预计算
        if self._A is None:
            self._A = self._compute_influence_matrix()
        if not hasattr(self, '_B') or self._B is None:
            self._B = self._compute_bound_vortex_matrix()  # 用于 CDi

        A = self._A
        B = self._B
        N = self.N
        S = self.wing.area  # 机翼面积

        # 支持标量或数组迎角
        alphas = np.atleast_1d(np.asarray(alpha, dtype=float))
        n_alpha = len(alphas)

        # 预分配
        Gamma_all = np.zeros((n_alpha, N))
        CL_all = np.zeros(n_alpha)
        CDi_all = np.zeros(n_alpha)
        downwash_all = np.zeros((n_alpha, N))
        Cl_local_all = np.zeros((n_alpha, N))

        for idx, alpha_deg in enumerate(alphas):
            alpha_rad = np.radians(alpha_deg)

            # ---- 步骤 1+2：构建右端项（边界条件） ----
            # 物面无穿透条件：V∞·n + v_ind·n = 0
            #
            # 对于有扭转的机翼，面板法向量 n 不再是 (0,0,1)，而是绕展向
            # 旋转了 twist 角。但 VLM 通常在小扭转假设下简化处理：
            # 仍然用 (0,0,1) 作为法向量，但把扭转角折合进有效迎角。
            #
            #   局部有效迎角: α_eff(y) = α + twist(y)
            #   V∞·n ≈ V_inf · sin(α + twist(y))
            #
            # 因此右端项沿展向变化：
            #   b[j] = -V_inf · sin(α + twist_j)
            #
            # 对于 washout（负扭转）：
            #   twist_j < 0 → |α+twist_j| < |α| → |b[j]| 减小
            #   → 翼尖面板的 Δp 要求降低 → 翼尖升力"卸载"
            #   → 翼尖 Cl 降低，实现更接近椭圆的展向分布
            twist_deg = np.array([p.twist_deg for p in self.wing.panels])
            effective_alphas_rad = alpha_rad + np.radians(twist_deg)
            b_rhs = -V_inf * np.sin(effective_alphas_rad)

            # ---- 步骤 3：求解线性方程组 ----
            # A · Γ = b
            # 方程数 = N，未知数 = N，A 为满秩方阵 → 唯一解
            Gamma = np.linalg.solve(A, b_rhs)

            Gamma_all[idx, :] = Gamma

            # 计算每个面板的诱导下洗（用于 CDi）
            # 诱导阻力应使用附着涡位置的下洗（非控制点），
            # 因为库塔-茹科夫斯基力的方向取决于附着涡处的局部流速
            downwash_bound = B @ Gamma  # 附着涡中点的 z 向诱导速度
            downwash_all[idx, :] = downwash_bound

            # 4a. 展向升力分布
            local_chord = np.array([p.chord for p in self.wing.panels])
            Cl_local = 2.0 * Gamma / (V_inf * local_chord)
            Cl_local_all[idx, :] = Cl_local

            # 4b. 总升力系数 (Kutta-Joukowski: L' = ρ * V_inf * Γ)
            dy = self.wing.span / N
            CL = 2.0 * np.sum(Gamma) * dy / (V_inf * S)
            CL_all[idx] = CL

            # 4c. 诱导阻力系数
            # D_i = ρ * Σ Γ_j * w_bound_j * Δy
            # 其中 w_bound_j = -downwash_bound[j]（下洗向下为正）
            # CDi = D_i / (½ρV_inf²S)
            w_j = -downwash_bound  # 下洗（向下为正）
            D_i = rho * np.sum(Gamma * w_j) * dy
            CDi = 2.0 * np.sum(Gamma * w_j) * dy / (V_inf ** 2 * S)
            CDi_all[idx] = CDi

        # ---- 打包结果 ----
        # 对标量输入返回标量
        if n_alpha == 1:
            return {
                "alpha": float(alphas[0]),
                "CL": float(CL_all[0]),
                "CDi": float(CDi_all[0]),
                "Gamma": Gamma_all[0],
                "Cl_local": Cl_local_all[0],
                "downwash": downwash_all[0],
                "A": A,
                "y_positions": np.array([p.y_center for p in self.wing.panels]),
            }
        else:
            return {
                "alpha": alphas,
                "CL": CL_all,
                "CDi": CDi_all,
                "Gamma": Gamma_all,
                "Cl_local": Cl_local_all,
                "downwash": downwash_all,
                "A": A,
                "y_positions": np.array([p.y_center for p in self.wing.panels]),
            }

    def compute_alpha_sweep(
        self,
        alpha_min: float = -5.0,
        alpha_max: float = 15.0,
        alpha_step: float = 1.0,
        V_inf: float = 30.0,
        rho: float = 1.225,
    ) -> dict:
        """便捷方法：迎角扫描。"""
        alphas = np.arange(alpha_min, alpha_max + alpha_step / 2, alpha_step)
        return self.solve(alpha=alphas, V_inf=V_inf, rho=rho)


# ============================================================
# 理论对比函数（验证用）
# ============================================================

def elliptic_lift_distribution(CL: float, span: float, y: np.ndarray) -> np.ndarray:
    """
    椭圆升力分布的理论值。

    对于无扭转椭圆机翼，展向环量分布为：
        Γ(y) = Γ₀ · √(1 - (2y/b)²)

    其中 Γ₀ = 2 · V_inf · S · CL / (π · b)

    升力系数分布：
        Cl(y) = Cl_avg · √(1 - (2y/b)²) · (c_avg / c(y))

    对于矩形机翼 c(y)=c，S=b·c，Cl_avg = CL，
    因此 Cl(y) = CL_avg · (4/π) · √(1 - (2y/b)²)

    参数
    ----
    CL : float
        总升力系数。
    span : float
        翼展 b。
    y : np.ndarray
        展向坐标数组。

    返回
    ----
    Cl_ellip : np.ndarray
        椭圆分布下的局部升力系数。
    """
    # 对于矩形机翼，椭圆分布的峰值 Cl₀ 为：
    # CL = (π/4) * Cl₀  →  Cl₀ = 4*CL/π
    Cl_0 = 4.0 * CL / np.pi
    return Cl_0 * np.sqrt(np.maximum(0, 1.0 - (2.0 * y / span) ** 2))


def lifting_line_CL(AR: float, alpha_deg: float, a0_2d: float = 2.0 * np.pi) -> float:
    """
    经典升力线理论对 CL 的预测。

    对于无扭转椭圆机翼：
        a = a₀ / (1 + a₀/(π·AR))

    其中 a₀ = 2π /rad（薄翼理论的二维升力线斜率）。

    参数
    ----
    AR : float
        展弦比。
    alpha_deg : float
        迎角（度）。
    a0_2d : float
        二维升力线斜率，默认 2π /rad。

    返回
    ----
    CL : float
        总升力系数。
    """
    alpha_rad = np.radians(alpha_deg)
    a0 = a0_2d  # 2π per radian
    a = a0 / (1.0 + a0 / (np.pi * AR))  # 三维升力线斜率
    return a * alpha_rad


def lifting_line_CDi(CL: float, AR: float, e: float = 1.0) -> float:
    """
    经典升力线理论对诱导阻力的预测。

    CDi = CL² / (π·AR·e)

    其中 e=1 对应椭圆升力分布（最小诱导阻力）。

    参数
    ----
    CL : float
        升力系数。
    AR : float
        展弦比。
    e : float
        Oswald 效率因子（椭圆分布 = 1.0）。

    返回
    ----
    CDi : float
    """
    return CL ** 2 / (np.pi * AR * e)


def oswald_efficiency(CL: float, CDi: float, AR: float) -> float:
    """
    Oswald 展向效率因子。

    由诱导阻力反算：e = CL² / (π·AR·CDi)

    椭圆升力分布对应 e=1（理论最优）；实际机翼因偏离椭圆分布
    而有 e<1。e>1 偶尔出现（矩形翼 VLM 数值误差），此时返回 1.0。

    参数
    ----
    CL : float — 升力系数
    CDi : float — 诱导阻力系数
    AR : float — 展弦比

    返回
    ----
    e : float — Oswald 效率因子，CDi≤0 时返回 0.0
    """
    if CDi <= 0:
        return 0.0
    return CL ** 2 / (np.pi * AR * CDi)
