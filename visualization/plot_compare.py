"""
多翼型极曲线对比图
===================
显示层扩展：在同一张图上叠加多个翼型的极曲线，
用颜色区分，直观判断哪些翼型更优（更靠左上 = 升力大、阻力小）。
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def plot_multi_polar(
    report,                     # ScreeningReport
    save_path: str = "comparison.png",
    top_n: int = 15,
    title: str | None = None,
    figsize: tuple = (16, 10),
    dpi: int = 150,
    show_low_confidence: bool = True,
):
    """
    在一张图上叠加多个翼型的极曲线（Cl-Cd）进行对比。

    极曲线越靠左上 → 升力越大、阻力越小 → 气动效率越高。
    颜色按排名从深到浅，排名越前线条越粗。

    参数
    ----
    report : ScreeningReport
        批量筛选结果（来自 analysis.AirfoilScreener.screen()）。
    save_path : str
        图片保存路径。
    top_n : int
        最多显示前几名翼型。
    title : str or None
        自定义标题。
    figsize : tuple
        图片尺寸。
    dpi : int
        分辨率。
    show_low_confidence : bool
        True 时，低置信度翼型用虚线绘制并标记 ⚠。

    返回
    ----
    fig : matplotlib.figure.Figure
    """
    entries = report.top_n(top_n)

    # 颜色表：排名靠前用深色，靠后用浅色
    cmap = plt.cm.tab10
    n_colors = min(len(entries), 10)

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # ============================================================
    # 图 1：Cl-Cd 极曲线对比（最主要）
    # ============================================================
    ax1 = axes[0]

    for i, entry in enumerate(entries):
        polar = entry.analysis
        color = cmap(i % 10)
        lw = 2.5 - i * 0.15 if i < 10 else 0.8  # 排名靠前线条更粗
        lw = max(lw, 0.5)

        is_low_conf = entry.avg_confidence < 0.90
        linestyle = '--' if (is_low_conf and show_low_confidence) else '-'
        label_suffix = " (!)" if (is_low_conf and show_low_confidence) else ""
        label = f"#{entry.rank} {entry.airfoil_name}{label_suffix}"

        ax1.plot(polar.CD, polar.CL, color=color, linewidth=lw,
                 linestyle=linestyle, alpha=0.85, label=label)

        # 标注最佳 L/D 点
        idx_best = np.nanargmax(polar.LD_ratio)
        ax1.scatter(polar.CD[idx_best], polar.CL[idx_best],
                    color=color, s=30, edgecolors='black', linewidths=0.5, zorder=5)

    ax1.set_xlabel('阻力系数 Cd')
    ax1.set_ylabel('升力系数 Cl')
    ax1.set_title('极曲线对比 Cl-Cd\n（越靠左上 = 效率越高）')
    ax1.legend(fontsize=7, loc='lower right', ncol=2)
    ax1.grid(True, alpha=0.3)

    # ============================================================
    # 图 2：Cl-α 升力曲线对比
    # ============================================================
    ax2 = axes[1]

    for i, entry in enumerate(entries):
        polar = entry.analysis
        color = cmap(i % 10)
        lw = 2.0 - i * 0.12 if i < 10 else 0.8
        lw = max(lw, 0.5)
        linestyle = '--' if (entry.avg_confidence < 0.90 and show_low_confidence) else '-'

        ax2.plot(polar.alpha, polar.CL, color=color, linewidth=lw,
                 linestyle=linestyle, alpha=0.85)

    ax2.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
    ax2.axvline(x=0, color='gray', linestyle='--', linewidth=0.8)
    ax2.set_xlabel('迎角 α (度)')
    ax2.set_ylabel('升力系数 Cl')
    ax2.set_title('升力曲线对比 Cl-α')
    ax2.grid(True, alpha=0.3)

    # ============================================================
    # 整体标题
    # ============================================================
    if title is None:
        title = (f"翼型批量对比 — Re={report.Re:.1e}, "
                 f"排序: {report.sort_metric}, "
                 f"求解器: {report.solver_name}")
    fig.suptitle(title, fontsize=13, fontweight='bold')

    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"[OK] 对比图已保存到：{save_path}")

    return fig


def plot_ranking_barchart(
    report,                     # ScreeningReport
    save_path: str = "ranking.png",
    top_n: int = 10,
    metric: str = "best_LD",
    figsize: tuple = (12, 6),
    dpi: int = 150,
):
    """
    翼型排名柱状图。

    直观展示前 N 名翼型在指定指标上的数值对比。

    参数
    ----
    report : ScreeningReport
    save_path : str
    top_n : int
        显示前几名。
    metric : str
        要展示的指标名称（best_LD, Cl_max, Cd_min, stall_alpha 等）。
    figsize : tuple
    dpi : int

    返回
    ----
    fig : matplotlib.figure.Figure
    """
    entries = report.top_n(top_n)

    names = [e.airfoil_name for e in entries]
    if metric == "best_LD":
        values = [e.analysis.best_LD for e in entries]
        ylabel = "最佳升阻比 (L/D)max"
    elif metric == "Cl_max":
        values = [e.analysis.CL.max() for e in entries]
        ylabel = "最大升力系数 Cl_max"
    elif metric == "Cd_min":
        values = [e.analysis.CD.min() for e in entries]
        ylabel = "最小阻力系数 Cd_min"
    elif metric == "stall_alpha":
        values = [e.analysis.stall_alpha for e in entries]
        ylabel = "失速迎角 (度)"
    else:
        values = [e.score for e in entries]
        ylabel = metric

    # 配色：用色阶突出排名
    colors = plt.cm.viridis(np.linspace(0.9, 0.2, len(entries)))

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(range(len(entries)), values, color=colors, edgecolor='gray', linewidth=0.5)

    # 置信度低的加斜线纹理
    for i, e in enumerate(entries):
        if e.avg_confidence < 0.90:
            bars[i].set_hatch('///')
            bars[i].set_alpha(0.7)

    ax.set_yticks(range(len(entries)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()  # 第 1 名在最上面
    ax.set_xlabel(ylabel)
    ax.set_title(f"翼型排名 — Re={report.Re:.1e}, 按 {report.sort_metric} 排序")
    ax.grid(True, alpha=0.3, axis='x')

    # 在每个柱子右边标数值
    for i, v in enumerate(values):
        ax.text(v + 0.02 * max(values), i, f'{v:.1f}',
                va='center', fontsize=8)

    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"[OK] 排名图已保存到: {save_path}")

    return fig
