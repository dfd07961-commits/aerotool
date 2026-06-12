"""
AeroTool —— 翼型气动分析工具
=============================
四层架构入口脚本，演示完整工作流：

   几何层 → 求解器层 → 分析层 → 显示层

用法：
    python main.py                    # 分析 NACA 0012（默认）
    python main.py --airfoil naca2412 # 分析 NACA 2412
    python main.py --airfoil e387.dat # 分析 .dat 文件中的翼型
    python main.py --Re 500000        # 指定雷诺数
    python main.py --alphas "-5,10,0.25"  # 自定义迎角范围

====================================================================
气动参数速查（给学习者）：
  Re（雷诺数）  : ρ·V·c/μ，惯性力与粘性力之比
                  越大 → 越容易湍流；越小 → 粘性越主导
  α（迎角）     : 翼型弦线与来流方向的夹角（度）
  Cl（升力系数）: L/(½ρV²c)，无量纲升力
  Cd（阻力系数）: D/(½ρV²c)，无量纲阻力
  Cm（力矩系数）: M/(½ρV²c²)，绕 1/4 弦长点的俯仰力矩
  极曲线        : Cl-Cd 曲线，衡量翼型气动效率的核心图
  n_crit        : 转捩临界放大因子，9=标准风洞湍流度
"""

import sys
import os
import io
import argparse
import numpy as np

# 确保项目根目录在 sys.path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import OUTPUT_DIR, AIRFOIL_DIR

# 统一解决 Windows 控制台 GBK 编码问题（入口处统一设置）
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ---- 第 1 层：几何 ----
from geometry import AirfoilGeometry, naca_airfoil, dat_airfoil

# ---- 第 2 层：求解器 ----
from solver import NeuralFoilSolver

# ---- 第 3 层：分析 ----
from analysis import compute_polar

# ---- 第 4 层：显示 ----
from visualization import plot_polar


def main():
    parser = argparse.ArgumentParser(
        description="AeroTool —— 翼型气动分析工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py                                    # NACA 0012, Re=1e6
  python main.py --airfoil naca2412                 # NACA 2412
  python main.py --airfoil e387.dat                 # 从 .dat 文件加载
  python main.py --Re 500000 --model large          # Re=5e5, 更快模型
  python main.py --alphas "-5,15,0.25"              # 自定义迎角扫描
        """
    )
    parser.add_argument(
        "--airfoil", type=str, default="0012",
        help="翼型：NACA 代码（如 0012, 2412）或 .dat 文件路径"
    )
    parser.add_argument(
        "--Re", type=float, default=1_000_000,
        help="雷诺数（默认 1,000,000）"
    )
    parser.add_argument(
        "--alphas", type=str, default="-10,15,0.5",
        help="迎角范围：min,max,step（默认 -10,15,0.5）"
    )
    parser.add_argument(
        "--n-crit", type=float, default=9.0,
        help="转捩临界 N 因子（默认 9.0，标准风洞湍流度）"
    )
    parser.add_argument(
        "--model", type=str, default="xlarge",
        choices=["xxxlarge", "xxlarge", "xlarge", "large",
                 "medium", "small", "xsmall", "xxsmall"],
        help="NeuralFoil 模型大小（默认 xlarge）"
    )
    parser.add_argument(
        "--output", type=str, default=os.path.join(OUTPUT_DIR, "polar_output.png"),
        help="输出图片路径"
    )
    parser.add_argument(
        "--csv", type=str, default=os.path.join(OUTPUT_DIR, "polar_output.csv"),
        help="输出 CSV 数据路径"
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="跳过绘图，仅输出数据"
    )
    parser.add_argument(
        "--show", action="store_true",
        help="显示 Matplotlib 弹窗（需要图形环境）"
    )

    args = parser.parse_args()

    # ---- 解析迎角范围 ----
    alpha_parts = args.alphas.split(",")
    if len(alpha_parts) != 3:
        print("错误：--alphas 格式应为 min,max,step（如 -10,15,0.5）")
        sys.exit(1)
    alpha_min, alpha_max, alpha_step = map(float, alpha_parts)
    alphas = np.arange(alpha_min, alpha_max + alpha_step / 2, alpha_step)

    print("=" * 60)
    print("  AeroTool —— 翼型气动分析工具")
    print("=" * 60)
    print(f"  翼型      : {args.airfoil}")
    print(f"  雷诺数    : {args.Re:.1e}")
    print(f"  迎角范围  : {alpha_min}° ~ {alpha_max}°, 步长 {alpha_step}°")
    print(f"  n_crit    : {args.n_crit}")
    print(f"  模型大小  : {args.model}")
    print(f"  总计算点  : {len(alphas)}")
    print()

    # ============================================================
    # 第 1 层：加载几何
    # ============================================================
    print("[1/4] 几何层：加载翼型...")
    if args.airfoil.endswith('.dat'):
        if not os.path.exists(args.airfoil):
            # 尝试在 data/ 目录下找
            alt_path = os.path.join(AIRFOIL_DIR, os.path.basename(args.airfoil))
            if os.path.exists(alt_path):
                args.airfoil = alt_path
            else:
                print(f"错误：找不到翼型文件 {args.airfoil}")
                sys.exit(1)
        geometry = dat_airfoil(args.airfoil)
    else:
        # 当作 NACA 代码
        geometry = naca_airfoil(args.airfoil)

    print(f"  → 翼型：{geometry.name}, {geometry.n_points} 个坐标点")

    # ============================================================
    # 第 2 层：气动求解
    # ============================================================
    print("[2/4] 求解器层：运行气动计算...")
    solver = NeuralFoilSolver(model_size=args.model, n_crit=args.n_crit)
    print(f"  → 求解器：{solver}")

    result = solver.solve(
        geometry=geometry,
        alphas=alphas,
        Re=args.Re,
    )

    n_valid = int((result.confidence >= 0.5).sum())
    print(f"  → 完成！有效点 {n_valid}/{len(alphas)}，"
          f"平均置信度 {result.confidence.mean():.3f}")

    # ============================================================
    # 第 3 层：气动分析
    # ============================================================
    print("[3/4] 分析层：计算气动指标...")
    polar = compute_polar(result)
    print(polar.summary())

    # ============================================================
    # 第 4 层：显示 & 输出
    # ============================================================
    print("[4/4] 显示层：生成图表...")
    if not args.no_plot:
        plot_polar(
            analysis=polar,
            solver_name=solver.name,
            Re=args.Re,
            n_crit=args.n_crit,
            save_path=args.output,
            show=args.show,
        )

    # ---- 导出 CSV 数据 ----
    csv_dir = os.path.dirname(args.csv) or "."
    os.makedirs(csv_dir, exist_ok=True)
    with open(args.csv, 'w', encoding='utf-8') as f:
        f.write("alpha,CL,CD,CM,LD_ratio\n")
        for i in range(len(polar.alpha)):
            ld = polar.LD_ratio[i]
            f.write(f"{polar.alpha[i]:.4f},{polar.CL[i]:.6f},"
                    f"{polar.CD[i]:.6f},{polar.CM[i]:.6f},"
                    f"{ld:.4f}\n")
    print(f"[OK] 数据已导出到：{args.csv}")

    print("\n=== 完成 ===")
    return polar


if __name__ == "__main__":
    main()
