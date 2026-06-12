"""
2D 极曲线绘图
=============
从 PolarAnalysis 生成标准的翼型气动特性图。

输出四张子图：
  1. 升力曲线 Cl-α：展示升力随迎角的变化
     - 线性段（附连流）：Cl ≈ dCl/dα × α
     - 失速段：流动分离，Cl 下降或趋于平稳
  2. 阻力曲线 Cd-α：展示阻力随迎角的变化
     - 阻力斗（drag bucket）：低迎角区的低阻平台
  3. 极曲线 Cl-Cd：升力 vs 阻力，最重要的翼型效率图
     - 标注最佳升阻比点
  4. 力矩曲线 Cm-α：俯仰力矩特性
"""

import matplotlib
matplotlib.use('Agg')  # 非交互式后端，保证 headless 环境下正常运行
import matplotlib.pyplot as plt
import numpy as np
import os

# 中文字体设置
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def plot_polar(
    analysis,               # PolarAnalysis
    solver_name: str = "NeuralFoil",
    Re: float = 1e6,
    n_crit: float = 9.0,
    save_path: str | None = None,
    show: bool = False,
    figsize: tuple = (14, 10),
    dpi: int = 150,
    fig = None,             # 可选：传入已有 Figure（GUI 嵌入用）
    airfoil_name: str = "", # 可选：翼型名称（覆盖标题）
    base_fontsize: int | None = None,  # 可选：GUI 字体联动，None=不修改
):
    """
    绘制翼型极曲线四图。
    base_fontsize 为 None 时行为不变（CLI兼容）。
    """
    # GUI 字体联动：局部设置字号，不修改全局 rcParams
    _font_kw = {}
    if base_fontsize is not None:
        _font_kw = {"fontsize": base_fontsize}

    alpha = analysis.alpha
    CL = analysis.CL
    CD = analysis.CD
    CM = analysis.CM
    LD_ratio = analysis.LD_ratio
    conf = getattr(analysis, 'confidence', None)
    low_conf_mask = (conf is not None) and (conf.min() < 0.8)
    if low_conf_mask:
        low_idx = conf < 0.8

    # 传入 fig 则复用，否则新建
    if fig is not None:
        fig.clear()
        axes = fig.subplots(2, 2)
    else:
        fig, axes = plt.subplots(2, 2, figsize=figsize)

    title_line = airfoil_name if airfoil_name else f"翼型气动特性分析 | 求解器: {solver_name}"
    st = base_fontsize or 14  # suptitle
    fs = (base_fontsize or 9)  # annotation
    ls = (base_fontsize or 8)  # legend
    title_str = f"{title_line}\nRe = {Re:.1e}, n_crit = {n_crit}"
    if conf is not None and conf.mean() < 0.8:
        title_str += f"\n[!] Low avg confidence ({conf.mean():.2f}) — results may be unreliable"
    fig.suptitle(title_str, fontsize=st, fontweight='bold')

    # ============================================================
    # 图 1：升力曲线 Cl-α
    # ============================================================
    ax1 = axes[0, 0]
    ax1.plot(alpha, CL, 'b-o', markersize=5, linewidth=1.5, label='Cl')
    if low_conf_mask:
        ax1.scatter(alpha[low_idx], CL[low_idx], marker='x', s=60, c='red', zorder=5, label='Low conf')
    ax1.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
    ax1.axvline(x=0, color='gray', linestyle='--', linewidth=0.8)
    ax1.set_xlabel('迎角 α', **_font_kw)
    ax1.set_ylabel('升力系数 Cl', **_font_kw)
    ax1.set_title('升力曲线 Cl-α', **_font_kw)
    ax1.grid(True, alpha=0.3)

    idx_zl = np.argmin(np.abs(CL))
    ax1.annotate(
        f'零升迎角 ≈ {analysis.zero_lift_alpha:.1f}°',
        xy=(alpha[idx_zl], CL[idx_zl]),
        xytext=(alpha[idx_zl] + 3, CL[idx_zl] + 0.05),
        arrowprops=dict(arrowstyle='->', color='red'),
        fontsize=fs, color='red'
    )
    idx_stall = np.argmax(CL)
    ax1.annotate(
        f'失速 ≈ {analysis.stall_alpha:.1f}°',
        xy=(alpha[idx_stall], CL[idx_stall]),
        xytext=(alpha[idx_stall] - 5, CL[idx_stall] - 0.15),
        arrowprops=dict(arrowstyle='->', color='darkorange'),
        fontsize=fs, color='darkorange'
    )
    ax1.axvspan(
        analysis.linear_range[0], analysis.linear_range[1],
        alpha=0.08, color='blue', label=f'线性段 ({analysis.lift_slope:.4f}/°)'
    )
    ax1.legend(fontsize=ls, loc='upper left', framealpha=0.8)

    # ============================================================
    # 图 2：阻力曲线 Cd-α
    # ============================================================
    ax2 = axes[0, 1]
    ax2.plot(alpha, CD, 'r-s', markersize=5, linewidth=1.5, label='Cd')
    if low_conf_mask:
        ax2.scatter(alpha[low_idx], CD[low_idx], marker='x', s=60, c='red', zorder=5)
    ax2.set_xlabel('迎角 α', **_font_kw)
    ax2.set_ylabel('阻力系数 Cd', **_font_kw)
    ax2.set_title('阻力曲线 Cd-α', **_font_kw)
    idx_cd_min = np.argmin(CD)
    ax2.annotate(
        f'Cd_min = {CD[idx_cd_min]:.5f}\n(α={alpha[idx_cd_min]:.1f}°)',
        xy=(alpha[idx_cd_min], CD[idx_cd_min]),
        xytext=(alpha[idx_cd_min] + 3, CD[idx_cd_min] + 0.005),
        arrowprops=dict(arrowstyle='->', color='red'),
        fontsize=fs, color='red'
    )
    ax2.legend(fontsize=ls, loc='upper left', framealpha=0.8)
    ax2.grid(True, alpha=0.3)

    # ============================================================
    # 图 3：极曲线 Cl-Cd（Drag Polar）
    # ============================================================
    ax3 = axes[1, 0]
    ax3.plot(CD, CL, 'g-o', markersize=5, linewidth=1.0, label='极曲线')
    if low_conf_mask:
        ax3.scatter(CD[low_idx], CL[low_idx], marker='x', s=60, c='red', zorder=5)
    step = max(1, len(alpha) // 15)
    for i in range(0, len(alpha), step):
        ax3.annotate(
            f'{alpha[i]:.0f}°', (CD[i], CL[i]),
            textcoords="offset points", xytext=(5, 5),
            fontsize=ls, alpha=0.7
        )
    ax3.set_xlabel('阻力系数 Cd', **_font_kw)
    ax3.set_ylabel('升力系数 Cl', **_font_kw)
    ax3.set_title('极曲线 Cl-Cd', **_font_kw)
    ax3.grid(True, alpha=0.3)
    idx_best = np.nanargmax(LD_ratio)
    ax3.annotate(
        f'(L/D)max ≈ {analysis.best_LD:.1f}\nα = {analysis.best_LD_alpha:.1f}°',
        xy=(CD[idx_best], CL[idx_best]),
        xytext=(CD[idx_best] + 0.01, CL[idx_best] - 0.2),
        arrowprops=dict(arrowstyle='->', color='red'),
        fontsize=fs, color='red'
    )
    ax3.legend(fontsize=ls, loc='lower right', framealpha=0.8)

    # ============================================================
    # 图 4：力矩曲线 Cm-α
    # ============================================================
    ax4 = axes[1, 1]
    ax4.plot(alpha, CM, 'm-^', markersize=5, linewidth=1.5, label='Cm')
    ax4.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
    ax4.set_xlabel('迎角 α', **_font_kw)
    ax4.set_ylabel('力矩系数 Cm', **_font_kw)
    ax4.set_title('力矩曲线 Cm-α（绕 1/4 弦长）', **_font_kw)
    idx_cm0 = np.argmin(np.abs(CM))
    ax4.annotate(
        f'Cm=0 @ α={alpha[idx_cm0]:.1f}°',
        xy=(alpha[idx_cm0], CM[idx_cm0]),
        xytext=(alpha[idx_cm0] + 2, CM[idx_cm0] + 0.005),
        arrowprops=dict(arrowstyle='->', color='red'),
        fontsize=fs, color='red'
    )
    ax4.legend(fontsize=ls, loc='lower right', framealpha=0.8)
    ax4.grid(True, alpha=0.3)

    fig.subplots_adjust(hspace=0.45, wspace=0.30)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    # 保存图片（save_path 为 None 时不保存，GUI 自己管理显示）
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"[OK] 图片已保存到：{save_path}")

    if show:
        matplotlib.use('TkAgg', force=False)
        plt.show()

    return fig


# ============================================================
# 【日后三维可视化插入点】
# ============================================================
# 在 visualization/ 目录创建 plot_3d.py：
#
# import pyvista as pv
#
# def plot_wing_3d(wing_geometry, aero_result, save_path=None):
#     """
#     用 PyVista 绘制三维机翼和表面压力分布。
#
#     参数
#     ----
#     wing_geometry : WingGeometry
#         机翼几何。
#     aero_result : AeroResult or WingAeroResult
#         气动结果（包含展向 CL 分布等）。
#     save_path : str or None
#         保存路径（支持 .html 交互式导出）。
#
#     实现思路：
#       1. 将 WingGeometry 的截面放样成三维曲面
#       2. 用 PyVista 的 StructuredGrid 构建机翼表面
#       3. 根据气动结果着色（Cp 分布 → 颜色映射）
#       4. 添加流线/尾涡（可选）
#     """
#     plotter = pv.Plotter()
#     ...
#     plotter.show()

# ============================================================
# 【日后批量对比图插入点】
# ============================================================
# 在 visualization/ 目录创建 plot_compare.py：
#
# def plot_multi_polar(
#     analyses: dict[str, PolarAnalysis],
#     save_path: str = "comparison.png",
# ):
#     """
#     多个翼型的极曲线对比图。
#
#     参数
#     ----
#     analyses : dict
#         翼型名称 → PolarAnalysis 的映射。
#     save_path : str
#         保存路径。
#
#     绘制内容：
#       - 叠加的 Cl-α 曲线（不同颜色）
#       - 叠加的极曲线 Cl-Cd
#       - 升阻比对比柱状图
#     """
#     ...
