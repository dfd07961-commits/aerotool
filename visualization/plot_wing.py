"""
三维机翼气动结果绘图
=====================
显示层扩展：VLM 求解结果的 2D 可视化。

当前实现：
  - 展向升力分布（叠加椭圆分布理论值对比）
  - CL 随迎角 α 变化曲线（叠加升力线理论对比）

【日后三维可视化插入点】
  创建 plot_wing_3d.py，用 PyVista 绘制：
  - 机翼几何 + 面板 + 马蹄涡
  - 表面压力分布云图
  - 尾涡面
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

from solver.vlm_solver import elliptic_lift_distribution, lifting_line_CL

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def plot_spanwise_lift(
    result: dict,
    wing_geom,             # WingGeometry
    save_path: str = "spanwise_lift.png",
    dpi: int = 150,
    fig = None,            # 可选：传入已有 Figure（GUI 嵌入用）
    base_fontsize: int | None = None,  # 可选：GUI 字体联动，None=不修改
):
    """
    展向升力分布图。

    将 VLM 计算的局部 Cl(y) 与椭圆分布理论值对比。
    接近椭圆分布 = 诱导阻力接近最小。

    参数
    ----
    result : dict
        VLMSolver.solve() 的返回结果。
    wing_geom : WingGeometry
        机翼几何。
    save_path : str
        保存路径。
    dpi : int
    fig : matplotlib.figure.Figure or None
        传入则在已有 Figure 上画（清空后重画），不传则新建。
    base_fontsize : int or None
        GUI 字体联动。None 时用默认字号，不修改全局 rcParams。

    返回
    ----
    fig : matplotlib.figure.Figure
    """
    # GUI 字体联动：局部设置字号，不修改全局 rcParams
    _font_kw = {}
    if base_fontsize is not None:
        _font_kw = {"fontsize": base_fontsize}

    y = result["y_positions"]
    Cl_local = result["Cl_local"]
    CL = result["CL"]
    span = wing_geom.span

    # 椭圆分布理论值
    y_fine = np.linspace(-span / 2, span / 2, 200)
    Cl_ellip = elliptic_lift_distribution(CL, span, y_fine)

    # 翼尖标记
    y_tip_left = np.array([-span / 2, -span / 2])
    y_tip_right = np.array([span / 2, span / 2])

    # 传入 fig 则复用，否则新建
    if fig is not None:
        fig.clear()
        ax = fig.subplots()
    else:
        fig, ax = plt.subplots(figsize=(10, 5))

    ls = (base_fontsize or 9)  # legend fontsize

    # VLM 计算结果
    ax.plot(y, Cl_local, 'b-o', markersize=6, linewidth=1.5, label='VLM 计算')

    # 椭圆分布理论值
    ax.plot(y_fine, Cl_ellip, 'r--', linewidth=1.5, label='椭圆分布（理论最优）')

    # 翼尖线
    ax.axvline(x=-span / 2, color='gray', linestyle=':', linewidth=1, alpha=0.7)
    ax.axvline(x=span / 2, color='gray', linestyle=':', linewidth=1, alpha=0.7,
               label=f'翼尖 (±{span / 2:.1f}m)')

    ax.set_xlabel('展向位置 y (m)', **_font_kw)
    ax.set_ylabel('局部升力系数 Cl(y)', **_font_kw)
    ax.set_title(
        f'展向升力分布 — AR={wing_geom.aspect_ratio:.1f}, '
        f'α={result["alpha"]:.1f}°, CL={CL:.4f}',
        **_font_kw
    )
    ax.legend(fontsize=ls)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"[OK] 展向升力分布图已保存: {save_path}")
    return fig


def plot_CL_alpha(
    result: dict,
    wing_geom,             # WingGeometry
    save_path: str = "CL_alpha_wing.png",
    dpi: int = 150,
    fig = None,            # 可选：传入已有 Figure（GUI 嵌入用）
    base_fontsize: int | None = None,  # 可选：GUI 字体联动，None=不修改
):
    """
    CL-α 曲线图。

    VLM 结果对比升力线理论预测。

    参数
    ----
    result : dict
        VLMSolver.solve() 返回（必须是迎角扫掠结果，alpha 为数组）。
    wing_geom : WingGeometry
    save_path : str
    dpi : int
    fig : matplotlib.figure.Figure or None
        传入则在已有 Figure 上画（清空后重画），不传则新建。
    base_fontsize : int or None
        GUI 字体联动。None 时用默认字号，不修改全局 rcParams。

    返回
    ----
    fig : matplotlib.figure.Figure
    """
    # GUI 字体联动：局部设置字号，不修改全局 rcParams
    _font_kw = {}
    if base_fontsize is not None:
        _font_kw = {"fontsize": base_fontsize}

    alphas = np.atleast_1d(result["alpha"])
    CL = np.atleast_1d(result["CL"])
    AR = wing_geom.aspect_ratio

    # 升力线理论预测
    alpha_theory = np.linspace(alphas[0], alphas[-1], 100)
    CL_theory = np.array([lifting_line_CL(AR, a) for a in alpha_theory])

    # 二维理论（无限展弦比极限）：CL_2d = 2π α
    alpha_2d = np.linspace(alphas[0], alphas[-1], 100)
    CL_2d = 2.0 * np.pi * np.radians(alpha_2d)

    # 传入 fig 则复用，否则新建
    if fig is not None:
        fig.clear()
        ax = fig.subplots()
    else:
        fig, ax = plt.subplots(figsize=(8, 5))

    ls = (base_fontsize or 9)  # legend / annotation fontsize

    ax.plot(alphas, CL, 'b-o', markersize=8, linewidth=1.5, label=f'VLM (AR={AR:.0f})')
    ax.plot(alpha_theory, CL_theory, 'r--', linewidth=1.5,
            label=f'升力线理论 (AR={AR:.0f})')
    ax.plot(alpha_2d, CL_2d, 'gray', linestyle=':', linewidth=1,
            label='二维理论 2π·α (AR=∞)')

    ax.axhline(y=0, color='gray', linewidth=0.8)
    ax.set_xlabel('迎角 α (度)', **_font_kw)
    ax.set_ylabel('升力系数 CL', **_font_kw)
    ax.set_title(f'升力曲线 — 矩形机翼 AR={AR:.0f}, N={wing_geom.n_spanwise} 面板', **_font_kw)

    # 标注升力线斜率
    if len(alphas) >= 2:
        slope_vlm = np.polyfit(alphas, CL, 1)[0]
        ax.text(0.05, 0.95, f'dCL/dα (VLM) = {slope_vlm:.4f} /deg',
                transform=ax.transAxes, fontsize=ls, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    ax.legend(fontsize=ls, loc='lower right')
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"[OK] CL-α 曲线已保存: {save_path}")
    return fig


# ============================================================
# 条带理论 / 粘性修正专用图
# ============================================================

def plot_strip_theory_spanwise(
    result: dict,
    wing_geom,               # WingGeometry
    save_path: str = "strip_theory_spanwise.png",
    dpi: int = 150,
    fig = None,              # 可选：传入已有 Figure（GUI 嵌入用）
    base_fontsize: int | None = None,  # 可选：GUI 字体联动，None=不修改
):
    """
    条带理论展向分布图（四合一）：
      1. 局部有效迎角 α_eff(y)
      2. 局部粘性阻力系数 Cd_2d(y)
      3. 二维升力系数 Cl_2d(y) vs VLM Cl(y)
      4. NeuralFoil 置信度

    参数
    ----
    result : dict  — StripTheorySolver.solve() 的返回
    wing_geom : WingGeometry
    save_path : str
    dpi : int
    fig : matplotlib.figure.Figure or None
        传入则在已有 Figure 上画（清空后重画），不传则新建。
    base_fontsize : int or None
        GUI 字体联动。None 时用默认字号，不修改全局 rcParams。
    """
    # GUI 字体联动：不修改全局 rcParams
    # _font_kw — 子图标题用（完整字号）
    # _label_kw — 子图 x/y 轴标签用（缩小 1pt 防拥挤，下限 8pt）
    _font_kw = {}
    _label_kw = {}
    if base_fontsize is not None:
        _font_kw = {"fontsize": base_fontsize}
        label_fs = max(base_fontsize - 1, 8)
        _label_kw = {"fontsize": label_fs}
    legend_fs = max((base_fontsize or 9) - 2, 7)  # 四合一紧凑，图例进一步缩小
    st = (base_fontsize or 12)  # suptitle

    y = result["y_positions"]
    alpha_eff = result["alpha_eff_deg"]
    Cd_2d = result["Cd_2d"]
    Cl_2d = result["Cl_2d"]
    Cl_vlm = result["Cl_local"]
    conf = result["confidence_2d"]
    alpha = result["alpha"]

    # 传入 fig 则复用，否则新建
    if fig is not None:
        fig.clear()
        axes = fig.subplots(2, 2)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        # CLI 模式保留总标题；GUI 模式信息已在面板参数区可见，跳过
        fig.suptitle(
            f"条带理论展向分布 — {wing_geom.summary()}\n"
            f"翼型: {wing_geom.airfoil.name if wing_geom.airfoil else 'N/A'}, "
            f"α_geom={alpha:.1f}°, CL={result['CL']:.4f}",
            fontsize=st, fontweight='bold',
        )

    # 图 1：有效迎角
    ax1 = axes[0, 0]
    ax1.plot(y, alpha_eff, 'b-o', markersize=4, linewidth=1.2)
    ax1.axhline(y=alpha, color='r', linestyle='--', linewidth=1, label=f'α_geom={alpha}°')
    ax1.set_xlabel('展向位置 y (m)', **_label_kw)
    ax1.set_ylabel('α_eff (度)', **_label_kw)
    ax1.set_title('α_eff(y)', **_font_kw)
    ax1.legend(fontsize=legend_fs)
    ax1.grid(True, alpha=0.3)

    # 图 2：粘性阻力分布
    ax2 = axes[0, 1]
    ax2.plot(y, Cd_2d, 'r-s', markersize=4, linewidth=1.2)
    ax2.set_xlabel('展向位置 y (m)', **_label_kw)
    ax2.set_ylabel('Cd_2d', **_label_kw)
    ax2.set_title('Cd_2d(y)', **_font_kw)
    ax2.grid(True, alpha=0.3)

    # 图 3：Cl_2d vs Cl_VLM
    ax3 = axes[1, 0]
    ax3.plot(y, Cl_vlm, 'b-o', markersize=4, linewidth=1.2, label='VLM Cl(y)')
    ax3.plot(y, Cl_2d, 'g--s', markersize=4, linewidth=1.2, label='NeuralFoil Cl_2d(y)')
    ax3.set_xlabel('展向位置 y (m)', **_label_kw)
    ax3.set_ylabel('升力系数', **_label_kw)
    ax3.set_title('Cl: VLM vs NeuralFoil', **_font_kw)
    ax3.legend(fontsize=legend_fs)
    ax3.grid(True, alpha=0.3)

    # 图 4：置信度
    ax4 = axes[1, 1]
    colors = ['red' if c < 0.8 else 'green' for c in conf]
    ax4.bar(y, conf, width=wing_geom.span / len(y) * 0.8, color=colors, alpha=0.7)
    ax4.axhline(y=0.8, color='orange', linestyle='--', linewidth=1, label='阈值 0.8')
    ax4.set_xlabel('展向位置 y (m)', **_label_kw)
    ax4.set_ylabel('置信度', **_label_kw)
    ax4.set_title('Confidence', **_font_kw)
    ax4.set_ylim(0, 1.1)
    ax4.legend(fontsize=legend_fs)
    ax4.grid(True, alpha=0.3)

    fig.tight_layout(pad=1.5, h_pad=2.0, w_pad=2.0)
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"[OK] 条带理论展向分布图已保存: {save_path}")
    return fig


def plot_drag_breakdown(
    result: dict,
    save_path: str = "drag_breakdown.png",
    dpi: int = 150,
    fig = None,              # 可选：传入已有 Figure（GUI 嵌入用）
    base_fontsize: int | None = None,  # 可选：GUI 字体联动，None=不修改
):
    """
    阻力分解图：直观显示 CDi（诱导阻力）和 CDv（粘性阻力）各占多少。

    参数
    ----
    result : dict  — StripTheorySolver.solve() 的返回
    save_path : str
    dpi : int
    fig : matplotlib.figure.Figure or None
        传入则在已有 Figure 上画（清空后重画），不传则新建。
    base_fontsize : int or None
        GUI 字体联动。None 时用默认字号，不修改全局 rcParams。
    """
    # GUI 字体联动：局部设置字号，不修改全局 rcParams
    _font_kw = {}
    if base_fontsize is not None:
        _font_kw = {"fontsize": base_fontsize}

    CDi = result["CDi"]
    CDv = result["CDv"]

    ls = (base_fontsize or 9)

    # 传入 fig 则复用，否则新建
    if fig is not None:
        fig.clear()
        ax = fig.subplots()
    else:
        fig, ax = plt.subplots(figsize=(6, 5))

    bars = ax.bar(["诱导阻力 CDi", "粘性阻力 CDv"], [CDi, CDv],
                  color=["steelblue", "coral"], edgecolor="gray", width=0.5)

    for bar, val in zip(bars, [CDi, CDv]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0005,
                f"{val:.5f}", ha="center", va="bottom", fontsize=ls, fontweight="bold")

    ax.set_ylabel("阻力系数", **_font_kw)
    ax.set_title(f"阻力分解 — CD_total = {result['CD']:.5f}\n"
                 f"粘性占比 = {CDv/result['CD']*100:.1f}%  |  "
                 f"α={result['alpha']:.1f}°  |  CL={result['CL']:.4f}",
                 **_font_kw)
    ax.grid(True, alpha=0.3, axis='y')

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"[OK] 阻力分解图已保存: {save_path}")
    return fig
