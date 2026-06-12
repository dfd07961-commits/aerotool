"""
螺旋桨性能图
============
显示层：BEMT 求解结果的二维可视化。

图 1: CT/CP/η vs J（性能曲线，螺旋桨核心图）
图 2: 径向载荷分布 dT/dr, dQ/dr
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os


matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def plot_performance_curves(
    sweep_results: list[dict],
    save_path: str = "prop_performance.png",
    dpi: int = 150,
):
    """
    CT-J, CP-J, η-J 性能曲线。

    参数
    ----
    sweep_results : list[dict] — BEMTSolver.sweep_advance_ratio() 返回
    """
    J = np.array([r["J"] for r in sweep_results])
    CT = np.array([r["CT"] for r in sweep_results])
    CP = np.array([r["CP"] for r in sweep_results])
    eta = np.array([r["efficiency"] for r in sweep_results])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Propeller Performance Curves (BEMT)", fontsize=13, fontweight='bold')

    # CT / CP
    ax1.plot(J, CT, 'b-o', markersize=6, label='CT (Thrust)')
    ax1.plot(J, CP, 'r-s', markersize=6, label='CP (Power)')
    ax1.set_xlabel('Advance Ratio J = V/(nD)')
    ax1.set_ylabel('Coefficient')
    ax1.set_title('Thrust & Power Coefficients')
    ax1.legend(); ax1.grid(True, alpha=0.3)

    # Efficiency
    ax2.plot(J, eta, 'g-D', markersize=8, linewidth=2)
    ax2.set_xlabel('Advance Ratio J = V/(nD)')
    ax2.set_ylabel('Efficiency eta')
    ax2.set_title('Propeller Efficiency')
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, alpha=0.3)
    # 标注峰值
    if len(eta) > 0 and eta.max() > 0:
        i_max = np.argmax(eta)
        ax2.annotate(f'eta_max={eta[i_max]:.3f} @ J={J[i_max]:.2f}',
                     xy=(J[i_max], eta[i_max]),
                     xytext=(J[i_max]+0.02, eta[i_max]-0.1),
                     arrowprops=dict(arrowstyle='->', color='red'), color='red')

    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"[OK] Performance curves saved: {save_path}")
    return fig


def plot_radial_load(
    result: dict,
    save_path: str = "prop_radial.png",
    dpi: int = 150,
):
    """
    径向载荷分布：dT/dr 和 dQ/dr。

    参数
    ----
    result : dict — BEMTSolver.solve() 返回（单工况）
    """
    elems = result["elements"]
    r = np.array([e["r"] for e in elems])
    dT_dr = np.array([e["dT_N"] / e["dr"] for e in elems])
    dQ_dr = np.array([e["dQ_Nm"] / e["dr"] for e in elems])
    F_tip = np.array([e["F_tip"] for e in elems])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"Radial Load Distribution  "
        f"V={result['V']:.1f}m/s  rpm={result['rpm']:.0f}  "
        f"eta={result['efficiency']:.3f}",
        fontsize=12, fontweight='bold',
    )

    ax1.plot(r, dT_dr, 'b-o', markersize=5, label='dT/dr (N/m)')
    ax1.set_xlabel('Radius r (m)')
    ax1.set_ylabel('dT/dr (N/m)')
    ax1.set_title('Thrust Distribution')
    ax1.grid(True, alpha=0.3)

    ax2.plot(r, dQ_dr, 'r-s', markersize=5, label='dQ/dr (Nm/m)')
    ax2_twin = ax2.twinx()
    ax2_twin.plot(r, F_tip, 'g--', linewidth=2, label='Prandtl F (tip loss)')
    ax2_twin.set_ylabel('Prandtl F', color='g')
    ax2_twin.set_ylim(0, 1.1)
    ax2.set_xlabel('Radius r (m)')
    ax2.set_ylabel('dQ/dr (Nm/m)')
    ax2.set_title('Torque Distribution + Tip Loss')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left')
    ax2_twin.legend(loc='upper right')

    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"[OK] Radial load saved: {save_path}")
    return fig


def plot_alpha_distribution(
    result: dict,
    save_path: str = "prop_alpha.png",
    dpi: int = 150,
):
    """局部迎角和雷诺数沿半径分布。"""
    elems = result["elements"]
    r = np.array([e["r"] for e in elems])
    alpha = np.array([e["alpha_deg"] for e in elems])
    phi = np.array([e["phi_deg"] for e in elems])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(r, alpha, 'b-o', markersize=6, label='alpha_eff (local AoA)')
    ax.plot(r, phi, 'r--', linewidth=1.5, label='phi (inflow angle)')
    ax.set_xlabel('Radius r (m)')
    ax.set_ylabel('Angle (deg)')
    ax.set_title('Blade Section Angles')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"[OK] Angle distribution saved: {save_path}")
    return fig
