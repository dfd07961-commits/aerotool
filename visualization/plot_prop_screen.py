"""
螺旋桨筛选可视化
=================
效率 vs 设计参数图 + 最优桨性能曲线。
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def plot_screening_heatmap(
    results: list,            # list[PropScreeningResult]
    save_path: str = "prop_screen.png",
    dpi: int = 150,
    fig = None,               # 可选：传入已有 Figure（GUI 嵌入用）
    base_fontsize: int | None = None,
):
    """
    效率 vs (直径, 桨叶数) 热力图。
    不可行方案用 × 标记。

    参数
    ----
    results : list[PropScreeningResult]
    save_path : str — 保存路径，None 时跳过保存
    fig : matplotlib.figure.Figure or None
    base_fontsize : int or None
    """
    _font_kw = {}
    if base_fontsize is not None:
        _font_kw = {"fontsize": base_fontsize}

    # 按 B 分组
    blades_vals = sorted(set(r.n_blades for r in results if r.compute_ok))
    diameters = sorted(set(r.diameter for r in results if r.compute_ok))

    n_b = len(blades_vals)
    st = (base_fontsize or 13)
    ls = (base_fontsize or 9)

    if fig is not None:
        fig.clear()
        axes = fig.subplots(1, n_b, squeeze=False)
    else:
        fig, axes = plt.subplots(1, n_b, figsize=(5 * n_b, 4.5), squeeze=False)

    fig.suptitle("Propeller Screening: Efficiency vs Diameter", fontsize=st, fontweight='bold')

    for bi, B in enumerate(blades_vals):
        ax = axes[0, bi]
        subset = [r for r in results if r.n_blades == B and r.compute_ok]
        D_vals = [r.diameter for r in subset]
        eta_vals = [r.efficiency for r in subset]
        feasible = [r.feasible for r in subset]
        thrust = [r.thrust_N for r in subset]

        colors = ['green' if f else 'red' for f in feasible]
        markers = ['o' if f else 'x' for f in feasible]
        sizes = [max(30, t * 2) for t in thrust]

        for d, e, c, m, s in zip(D_vals, eta_vals, colors, markers, sizes):
            ax.scatter(d, e, c=c, marker=m, s=s, edgecolors='black', linewidths=0.5,
                       alpha=0.8)

        ax.set_xlabel('Diameter (m)', **_font_kw)
        ax.set_ylabel('Efficiency eta', **_font_kw)
        ax.set_title(f'B={B} blades', **_font_kw)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"[OK] Screening heatmap: {save_path}")
    return fig


def plot_best_performance(best_result, airfoil, prop_geom, save_path="prop_best.png", dpi=150):
    """画出最优桨的完整性能曲线（前进比扫掠）。"""
    from solver.bemt_solver import BEMTSolver

    # 前进比扫掠
    V_vals = np.linspace(0, 80, 16)
    solver = BEMTSolver(prop_geom, nf_model_size="large")
    sweep = solver.sweep_advance_ratio(V_list=list(V_vals), rpm=best_result.rpm)

    J = np.array([r["J"] for r in sweep])
    CT = np.array([r["CT"] for r in sweep])
    CP = np.array([r["CP"] for r in sweep])
    eta = np.array([r["efficiency"] for r in sweep])
    T = np.array([r["Thrust_N"] for r in sweep])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"Best Propeller: D={best_result.diameter:.3f}m B={best_result.n_blades} "
        f"pitch={best_result.pitch_root_deg:.0f}/{best_result.pitch_tip_deg:.0f}deg "
        f"airfoil={airfoil.name}",
        fontsize=12, fontweight='bold',
    )

    ax1.plot(J, CT, 'b-o', ms=6, label='CT')
    ax1.plot(J, CP, 'r-s', ms=6, label='CP')
    ax1.set_xlabel('J'); ax1.set_ylabel('Coefficient')
    ax1.set_title('Thrust & Power Coefficients'); ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(J, eta, 'g-D', ms=8, linewidth=2)
    ax2.set_xlabel('J'); ax2.set_ylabel('eta')
    ax2.set_title('Efficiency'); ax2.set_ylim(0, 1.05); ax2.grid(True, alpha=0.3)
    idx_max = np.argmax(eta)
    ax2.annotate(f'eta_max={eta[idx_max]:.3f} @ J={J[idx_max]:.2f}',
                 xy=(J[idx_max], eta[idx_max]),
                 xytext=(J[idx_max]+0.03, eta[idx_max]-0.12),
                 arrowprops=dict(arrowstyle='->', color='red'), color='red')

    # 标注工况点
    J_op = best_result.J
    if J_op >= J[0] and J_op <= J[-1]:
        eta_op = best_result.efficiency
        ax2.scatter([J_op], [eta_op], c='blue', s=120, zorder=5, marker='*')
        ax2.annotate(f'Design\nJ={J_op:.2f}', xy=(J_op, eta_op),
                     xytext=(J_op+0.03, eta_op+0.05),
                     arrowprops=dict(arrowstyle='->', color='blue'), color='blue')

    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"[OK] Best propeller curves: {save_path}")
    return fig
