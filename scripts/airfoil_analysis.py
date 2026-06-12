"""
翼型气动分析工具 — 基于 NeuralFoil (XFoil 神经网络替代方案)
================================================================
NeuralFoil 是 MIT Peter Sharpe 开发的纯 Python 翼型分析库，
使用物理信息神经网络在 XFoil 的数百万次计算结果上训练而成。
优点：纯 Python（无需 Fortran/C 编译器），速度快 10~1000 倍。

气动参数解释（给学习者）：
- 雷诺数 Re: 惯性力与粘性力之比，Re = ρ·V·c/μ
  通俗理解：Re 越大，流动越容易湍流；Re 越小，粘性越主导。
  本脚本默认 Re=1,000,000（1×10⁶），对应典型小型飞机/无人机巡航状态。
- 迎角 α (alpha): 翼型弦线与来流方向的夹角，单位 度(°)。
- 升力系数 Cl: 无量纲升力，Cl = L/(½ρV²c)，越大越好。
- 阻力系数 Cd: 无量纲阻力，Cd = D/(½ρV²c)，越小越好。
- 力矩系数 Cm: 无量纲俯仰力矩（绕 1/4 弦长点）。
- 极曲线(Drag Polar): Cl 对 Cd 的曲线，是衡量翼型效率的核心图。
- n_crit: 转捩临界放大因子，默认 9（标准风洞湍流度）。
"""

import numpy as np
import matplotlib
# 使用非交互式后端（Agg），这样在无显示器的环境下也能正常保存图片
# 如果你想看到弹窗，把下面这行注释掉即可
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import sys
import io

# 解决 Windows 控制台 GBK 编码无法输出 emoji/特殊字符的问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ============================================================
# 1. 设置中文字体（Windows 用微软雅黑）
# ============================================================
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

print("正在导入 NeuralFoil...")
import neuralfoil as nf
import aerosandbox as asb

# ============================================================
# 2. 参数设置
# ============================================================
# 雷诺数（Reynolds number）
# Re = ρ*V*c/μ，其中 ρ=空气密度, V=飞行速度, c=弦长, μ=动力粘度
# 1×10⁶ 对应：弦长 1m、速度约 15m/s（54km/h）的海平面空气
Re = 1_000_000  # 1 million

# 迎角扫描范围（单位：度）
# NACA 0012 是对称翼型，失速迎角约 10~12°（取决于 Re）
# 从 -10° 到 15°，步长 0.5°，覆盖了线性升力区和轻度失速区
alpha_min = -10.0   # 最小迎角
alpha_max = 15.0    # 最大迎角
alpha_step = 0.5    # 步长
alphas = np.arange(alpha_min, alpha_max + alpha_step/2, alpha_step)

# 转捩临界 N 因子（n_crit）
# n_crit=9 是 XFoil 默认值，对应标准风洞湍流度（约 0.07%）
# n_crit 越大 → 层流保持更久 → 阻力更低（对应更"干净"的气流环境）
# 典型值：滑翔机 n_crit=12~14，一般飞机 n_crit=9，风洞 n_crit=7~9
n_crit = 9.0

# 模型大小（NeuralFoil 特有参数）
# 'xlarge' = 最大最准的模型，'large' = 平衡，'medium' = 更快但略不准
# 我们用 xlarge 追求最大精度
model_size = "xlarge"

print(f"雷诺数 Re = {Re:.0e}")
print(f"迎角范围：{alpha_min}° ~ {alpha_max}°，共 {len(alphas)} 个点")
print(f"模型大小：{model_size}")
print()

# ============================================================
# 3. 加载 NACA 0012 翼型
# ============================================================
# AeroSandbox 内置 NACA 4-digit 和 5-digit 翼型生成器
# NACA 0012 含义：0=无弯度, 0=最大弯度位置(无), 12=最大厚度为弦长的 12%
# 这是最经典的对称翼型，广泛用于理论分析和尾翼设计
print("正在生成 NACA 0012 翼型...")
airfoil = asb.Airfoil("naca0012")
print(f"翼型名称：{airfoil.name}")
print(f"坐标点数：{airfoil.coordinates.shape[0]}")

# （可选）重布点以提高精度
# repanel 将翼型重新划分为每侧指定点数，这里每侧 100 点，总共约 200 点
airfoil = airfoil.repanel(n_points_per_side=100)
print(f"重布点后坐标数：{airfoil.coordinates.shape[0]}")
print()

# ============================================================
# 4. 运行气动分析（一次传入所有迎角，NeuralFoil 自动向量化）
# ============================================================
print("正在计算气动系数...（NeuralFoil 向量化计算，很快）")

result = nf.get_aero_from_airfoil(
    airfoil=airfoil,
    alpha=alphas,       # 传入整个迎角数组
    Re=Re,
    n_crit=n_crit,
    model_size=model_size,
)

# 提取关键气动系数
# 返回的都是 numpy 数组，与 alphas 形状相同
CL = np.array(result["CL"]).flatten()   # 升力系数
CD = np.array(result["CD"]).flatten()   # 阻力系数
CM = np.array(result["CM"]).flatten()   # 力矩系数（绕 1/4 弦长）
confidence = np.array(result["analysis_confidence"]).flatten()  # 置信度 (0~1)

# 检查是否有异常值
valid = confidence > 0.5  # 置信度阈值：低于 0.5 的点标记为低可信度
print(f"\n计算完成！")
print(f"有效数据点：{valid.sum()}/{len(alphas)}")
print(f"平均置信度：{confidence.mean():.3f}")
print(f"CL 范围：{CL[valid].min():.3f} ~ {CL[valid].max():.3f}")
print(f"CD 范围：{CD[valid].min():.4f} ~ {CD[valid].max():.4f}")

# 打印详细数据表
print(f"\n{'迎角(°)':>8s}  {'CL':>8s}  {'CD':>8s}  {'CM':>8s}  {'置信度':>8s}")
print("-" * 48)
for i, a in enumerate(alphas):
    marker = "" if valid[i] else " [!]"  # 标记低置信度点
    print(f"{a:8.1f}  {CL[i]:8.4f}  {CD[i]:8.5f}  {CM[i]:8.4f}  {confidence[i]:8.3f}{marker}")

# ============================================================
# 5. 绘制图表
# ============================================================
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import OUTPUT_DIR; output_dir = OUTPUT_DIR
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f"NACA 0012 翼型气动特性分析\nRe = {Re:.0e}, n_crit = {n_crit}",
             fontsize=14, fontweight='bold')

# ---- 图 1：升力系数 Cl 随迎角 α 变化 ----
ax1 = axes[0, 0]
# 把所有点画出来，用灰色标记低置信度点
ax1.plot(alphas[valid], CL[valid], 'b-o', markersize=5, linewidth=1.5, label='高置信度')
if (~valid).any():
    ax1.scatter(alphas[~valid], CL[~valid], c='gray', marker='x', s=60,
                label='低置信度（参考）', zorder=5)
ax1.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
ax1.axvline(x=0, color='gray', linestyle='--', linewidth=0.8)
ax1.set_xlabel('迎角 α (度)')
ax1.set_ylabel('升力系数 Cl')
ax1.set_title('升力曲线 Cl-α')
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)

# 标注零升迎角（Cl=0 对应的 α）
# 对称翼型的零升迎角理论上为 0°
idx_zero_lift = np.argmin(np.abs(CL))
ax1.annotate(f'零升迎角 ≈ {alphas[idx_zero_lift]:.1f}°',
             xy=(alphas[idx_zero_lift], CL[idx_zero_lift]),
             xytext=(alphas[idx_zero_lift]+3, CL[idx_zero_lift]+0.05),
             arrowprops=dict(arrowstyle='->', color='red'),
             fontsize=9, color='red')

# ---- 图 2：阻力系数 Cd 随迎角 α 变化 ----
ax2 = axes[0, 1]
ax2.plot(alphas[valid], CD[valid], 'r-s', markersize=5, linewidth=1.5, label='高置信度')
if (~valid).any():
    ax2.scatter(alphas[~valid], CD[~valid], c='gray', marker='x', s=60,
                label='低置信度（参考）', zorder=5)
ax2.set_xlabel('迎角 α (度)')
ax2.set_ylabel('阻力系数 Cd')
ax2.set_title('阻力曲线 Cd-α')
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

# ---- 图 3：极曲线 Cl-Cd（Drag Polar） ----
# 这是翼型分析中最重要的图之一，展示升力与阻力的权衡关系
ax3 = axes[1, 0]
ax3.plot(CD[valid], CL[valid], 'g-o', markersize=5, linewidth=1.0, label='高置信度')
if (~valid).any():
    ax3.scatter(CD[~valid], CL[~valid], c='gray', marker='x', s=60,
                label='低置信度（参考）', zorder=5)

# 在每个点上标注迎角（每隔几个点标注一个以避免重叠）
for i in range(0, len(alphas), 4):
    if valid[i]:
        ax3.annotate(f'{alphas[i]:.0f}°', (CD[i], CL[i]),
                     textcoords="offset points", xytext=(5, 5),
                     fontsize=7, alpha=0.7)
ax3.set_xlabel('阻力系数 Cd')
ax3.set_ylabel('升力系数 Cl')
ax3.set_title('极曲线（Drag Polar）Cl-Cd')
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

# 标注最大升阻比 (Cl/Cd)max
# 升阻比 = Cl/Cd，是衡量翼型气动效率的核心指标
LD_ratio = CL[valid] / CD[valid]
idx_best_LD = np.argmax(LD_ratio)
best_alpha_idx = np.where(valid)[0][idx_best_LD]
ax3.annotate(f'最佳升阻比 ≈ {LD_ratio[idx_best_LD]:.1f}\n(α={alphas[best_alpha_idx]:.1f}°)',
             xy=(CD[best_alpha_idx], CL[best_alpha_idx]),
             xytext=(CD[best_alpha_idx]+0.01, CL[best_alpha_idx]-0.2),
             arrowprops=dict(arrowstyle='->', color='red'),
             fontsize=9, color='red')

# ---- 图 4：力矩系数 Cm 随迎角 α 变化 ----
ax4 = axes[1, 1]
ax4.plot(alphas[valid], CM[valid], 'm-^', markersize=5, linewidth=1.5, label='高置信度')
if (~valid).any():
    ax4.scatter(alphas[~valid], CM[~valid], c='gray', marker='x', s=60,
                label='低置信度（参考）', zorder=5)
ax4.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
ax4.set_xlabel('迎角 α (度)')
ax4.set_ylabel('力矩系数 Cm')
ax4.set_title('力矩曲线 Cm-α')
ax4.legend(fontsize=8)
ax4.grid(True, alpha=0.3)

plt.tight_layout()

# ---- 保存图片 ----
output_path = os.path.join(output_dir, "naca0012_polar.png")
fig.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n[OK] 图片已保存到：{output_path}")

# 同时也保存一份关键数据到 CSV
csv_path = os.path.join(output_dir, "naca0012_results.csv")
with open(csv_path, 'w', encoding='utf-8') as f:
    f.write("alpha,CL,CD,CM,confidence\n")
    for i, a in enumerate(alphas):
        f.write(f"{a:.2f},{CL[i]:.6f},{CD[i]:.6f},{CM[i]:.6f},{confidence[i]:.4f}\n")
print(f"[OK] 数据已保存到：{csv_path}")

print("\n[完成] 分析完成！")
print("提示：如需弹窗查看图片，请注释掉脚本开头的 matplotlib.use('Agg') 那一行。")
