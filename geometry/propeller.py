"""
螺旋桨几何定义
==============
BEMT (Blade Element Momentum Theory) 的几何输入。

坐标系：
  r — 径向坐标（从桨毂到桨尖），单位 m
  β — 桨距角 (pitch angle)，弦线与旋转平面的夹角，单位 rad

当前实现（第一版）：
  - 线性弦长分布: c(r) = c_root + (c_tip - c_root) * (r - r_hub) / (R - r_hub)
  - 线性扭角分布: β(r) = β_root + (β_tip - β_root) * (r - r_hub) / (R - r_hub)
  - 全桨叶同一翼型（复用 geometry.airfoil）
  - Prandtl 桨尖损失修正

【日后扩展】
  - 非线性弦长/扭角分布（如贝塞尔曲线、查表）
  - 沿半径不同翼型
  - 桨毂损失修正（hub loss）
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class BladeElement:
    """
    BEMT 中的单个叶素（沿半径的切片）。

    Attributes
    ----------
    index : int
    r_center : float — 叶素中心径向位置 (m)
    dr : float — 叶素径向宽度 (m)
    chord : float — 该处桨叶弦长 (m)
    pitch_rad : float — 该处桨距角 (rad)（弦线与旋转平面夹角）
    """
    index: int
    r_center: float
    dr: float
    chord: float
    pitch_rad: float


@dataclass
class PropellerGeometry:
    """
    螺旋桨几何定义。

    Parameters
    ----------
    radius : float — 桨尖半径 R (m)
    hub_radius : float — 桨毂半径 r_hub (m)
    n_blades : int — 桨叶数 B
    chord_root : float — 桨根弦长 (m)
    chord_tip : float — 桨尖弦长 (m)
    pitch_root_deg : float — 桨根桨距角 (度)
    pitch_tip_deg : float — 桨尖桨距角 (度)
    n_elements : int — 径向离散叶素数
    airfoil : AirfoilGeometry — 叶素翼型（复用现有翼型加载）
    """
    radius: float
    hub_radius: float = 0.1
    n_blades: int = 2
    chord_root: float = 0.05
    chord_tip: float = 0.02
    pitch_root_deg: float = 48.0  # 近桨根：φ≈44°, α≈4°
    pitch_tip_deg: float = 8.0    # 近桨尖：φ≈5°,  α≈3°
    n_elements: int = 20
    airfoil: object = None  # AirfoilGeometry

    elements: list[BladeElement] = None

    def __post_init__(self):
        self.discretize()

    @property
    def diameter(self) -> float:
        return 2.0 * self.radius

    def discretize(self) -> list[BladeElement]:
        """沿径向将桨叶离散为 n_elements 个叶素。"""
        R, rh = self.radius, self.hub_radius
        dr = (R - rh) / self.n_elements
        beta_root = np.radians(self.pitch_root_deg)
        beta_tip = np.radians(self.pitch_tip_deg)

        self.elements = []
        for i in range(self.n_elements):
            r_center = rh + (i + 0.5) * dr
            frac = (r_center - rh) / (R - rh)  # 0=root, 1=tip
            c = self.chord_root + (self.chord_tip - self.chord_root) * frac
            beta = beta_root + (beta_tip - beta_root) * frac
            self.elements.append(BladeElement(
                index=i, r_center=r_center, dr=dr,
                chord=c, pitch_rad=beta,
            ))
        return self.elements

    def summary(self) -> str:
        return (
            f"Propeller: D={self.diameter:.2f}m, B={self.n_blades}, "
            f"r_hub={self.hub_radius:.2f}m, "
            f"chord=[{self.chord_root:.3f},{self.chord_tip:.3f}]m, "
            f"pitch=[{self.pitch_root_deg:.0f},{self.pitch_tip_deg:.0f}]deg, "
            f"N_elem={self.n_elements}"
            + (f", airfoil={self.airfoil.name}" if self.airfoil else "")
        )
