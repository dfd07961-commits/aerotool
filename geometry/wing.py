"""
三维机翼几何定义
================
支持矩形、梯形、后掠、扭转的机翼参数化表示 + 涡格法面板离散。

坐标系（右手系）：
  x — 流向（下游为正）
  y — 展向（右翼尖为正）
  z — 竖直向上
  翼根中弧面位于 z=0 平面，翼根前缘 x=0

几何参数：
  span (b)        — 翼展 (m)
  chord (c_root)  — 翼根弦长 (m)，位于 y=0
  taper_ratio (λ) — 翼尖弦长/翼根弦长，λ∈(0,1]。λ=1→矩形
  sweep_deg (Λ)   — 1/4弦线后掠角 (度)，Λ=0→平直翼
  twist_deg (θ)   — 翼尖扭转角 (度)，θ<0→washout（翼尖下扭）
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class WingPanel:
    """涡格法面板。每个面板包含附着涡、尾随涡端点和控制点的三维坐标。"""
    index: int
    y_left: float       # 左边界展向坐标
    y_right: float      # 右边界展向坐标
    y_center: float     # 展向中心
    dy: float           # 展向宽度
    chord: float        # 该展向位置的弦长 c(y)
    x_bound: float      # 附着涡 x 坐标（考虑了后掠）
    x_control: float    # 控制点 x 坐标（考虑了后掠）
    twist_deg: float    # 该面板的局部扭转角（度），用于边界条件


@dataclass
class WingGeometry:
    """
    三维机翼几何定义 —— 支持矩形、梯形、后掠、扭转。

    当前：展向 N 面板，弦向 1 面板 (M=1)
    默认值 (λ=1, Λ=0, θ=0) 自动退化为矩形平直机翼。
    """

    span: float
    chord: float                # 翼根弦长 c_root (m)
    n_spanwise: int = 20
    n_chordwise: int = 1
    sweep_deg: float = 0.0      # 1/4弦线后掠角 (度)
    taper_ratio: float = 1.0    # λ = c_tip / c_root
    twist_deg: float = 0.0      # 翼尖扭转角 (度)，负值=washout
    airfoil: object = None      # 【粘性修正用】剖面翼型 (AirfoilGeometry 或 None)
    # 【日后扩展】airfoils: list[(float, AirfoilGeometry)] — 展向位置→翼型映射

    panels: list[WingPanel] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self):
        self.discretize()

    # ---- 派生几何量 ----

    @property
    def area(self) -> float:
        """梯形机翼面积 S = b × (c_root + c_tip) / 2"""
        c_tip = self.chord * self.taper_ratio
        return self.span * (self.chord + c_tip) / 2

    @property
    def aspect_ratio(self) -> float:
        """展弦比 AR = b² / S"""
        return self.span ** 2 / self.area

    @property
    def mean_aerodynamic_chord(self) -> float:
        """平均气动弦长 MAC = (2/3)·c_root·(1+λ+λ²)/(1+λ)"""
        lam = self.taper_ratio
        return (2.0 / 3.0) * self.chord * (1 + lam + lam**2) / (1 + lam)

    def _chord_at(self, y: float) -> float:
        """
        展向位置 y 处的弦长（线性锥度）。
        c(y) = c_root · [1 - (1-λ) · 2|y|/b]
        """
        lam = self.taper_ratio
        return self.chord * (1.0 - (1.0 - lam) * 2.0 * abs(y) / self.span)

    def _sweep_offset(self, y: float) -> float:
        """
        后掠造成的 1/4弦线 x 偏移。
        在 y=0 处 1/4弦线在 x = c_root/4；
        在 y≠0 处，1/4弦线沿 x 方向偏移 |y|·tan(Λ)。
        """
        if self.sweep_deg == 0.0:
            return 0.0
        return abs(y) * np.tan(np.radians(self.sweep_deg))

    def _twist_at(self, y: float) -> float:
        """
        展向位置 y 处的局部扭转角（度）。
        从翼根 0° 到翼尖 twist_deg°，沿展向线性变化。
        """
        if self.twist_deg == 0.0:
            return 0.0
        return self.twist_deg * abs(y) / (self.span / 2)

    # ---- 离散化 ----

    def discretize(self) -> list[WingPanel]:
        """
        将机翼沿展向离散为 N 个面板，每个面板计算：
          - 弦长 c(y)        ← 锥度
          - 附着涡 x 坐标    ← 后掠 + 1/4弦线
          - 控制点 x 坐标    ← 后掠 + 3/4弦线
          - 局部扭转角        ← 扭转

        返回 list[WingPanel]
        """
        N = self.n_spanwise
        b = self.span
        dy = b / N

        self.panels = []
        for j in range(N):
            y_left = -b / 2 + j * dy
            y_right = y_left + dy
            y_center = (y_left + y_right) / 2

            # 弦长（锥度）
            c_local = self._chord_at(y_center)

            # 后掠偏移
            sweep_dx = self._sweep_offset(y_center)

            # 附着涡: 位于该展向位置的 c/4 处，加后掠偏移
            x_bound = sweep_dx + c_local / 4

            # 控制点: 位于该展向位置的 3c/4 处
            x_control = sweep_dx + 3 * c_local / 4

            # 局部扭转
            twist_local = self._twist_at(y_center)

            panel = WingPanel(
                index=j,
                y_left=y_left,
                y_right=y_right,
                y_center=y_center,
                dy=dy,
                chord=c_local,
                x_bound=x_bound,
                x_control=x_control,
                twist_deg=twist_local,
            )
            self.panels.append(panel)

        return self.panels

    def summary(self) -> str:
        lam = self.taper_ratio
        desc = []
        if lam == 1.0 and self.sweep_deg == 0.0 and self.twist_deg == 0.0:
            desc.append("矩形平直")
        else:
            if lam != 1.0:
                desc.append(f"梯形 λ={lam:.2f}")
            if self.sweep_deg != 0.0:
                desc.append(f"后掠 {self.sweep_deg:.1f}°")
            if self.twist_deg != 0.0:
                desc.append(f"扭转 {self.twist_deg:+.1f}°")
        kind = " + ".join(desc) if desc else "矩形平直"

        return (
            f"{kind}机翼: b={self.span:.2f}m, c_root={self.chord:.2f}m, "
            f"AR={self.aspect_ratio:.1f}, S={self.area:.2f}m^2, "
            f"N={self.n_spanwise}"
        )
