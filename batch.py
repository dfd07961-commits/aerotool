"""
batch.py —— 批量翼型筛选入口
===============================
对 data/airfoils/ 下的翼型进行批量气动分析，
按指定指标排序，输出排名表 + 对比图。

用法示例：
  # 默认：低雷诺数航模环境，按最佳升阻比排序
  python batch.py --Re 50000 --top 15

  # 大飞机巡航雷诺数
  python batch.py --Re 1000000 --top 10

  # 按最大升力系数排序（找最适合短距起降的翼型）
  python batch.py --Re 50000 --sort Cl_max

  # 按最小阻力排序（找最适合高速巡航的翼型）
  python batch.py --Re 1000000 --sort Cd_min

  # 对比两个雷诺数下排名有什么不同
  python batch.py --Re 50000 --top 10
  python batch.py --Re 1000000 --top 10

====================================================================
排序指标说明：
  best_LD   — 最大升阻比，越大 → 巡航效率越高（默认）
  Cl_max    — 最大升力系数，越大 → 起降/机动能力越强
  Cd_min    — 最小阻力系数，越小 → 高速性能越好
  stall_alpha — 失速迎角，越大 → 可用迎角范围越宽
"""

import sys
import os
import io
import argparse
import numpy as np

# 统一解决 Windows 控制台 GBK 编码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# 确保项目根目录在 sys.path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import OUTPUT_DIR, AIRFOIL_DIR

from solver import NeuralFoilSolver
from analysis import AirfoilScreener, screen_airfoil_directory
from visualization import plot_multi_polar, plot_ranking_barchart


def main():
    parser = argparse.ArgumentParser(
        description="AeroTool 批量翼型筛选",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python batch.py --Re 50000 --top 10           # 航模级低雷诺数
  python batch.py --Re 1000000 --top 10         # 真飞机级高雷诺数
  python batch.py --Re 50000 --sort Cl_max      # 按最大升力排序
  python batch.py --Re 1000000 --sort Cd_min    # 按最小阻力排序
        """
    )
    parser.add_argument(
        "--dir", type=str, default=AIRFOIL_DIR,
        help="翼型 .dat 文件目录"
    )
    parser.add_argument(
        "--Re", type=float, default=50000,
        help="雷诺数（默认 50000 = 小航模级）"
    )
    parser.add_argument(
        "--alphas", type=str, default="-5,15,0.5",
        help="迎角范围：min,max,step（默认 -5,15,0.5）"
    )
    parser.add_argument(
        "--sort", type=str, default="best_LD",
        choices=["best_LD", "Cl_max", "Cd_min", "stall_alpha"],
        help="排序指标（默认 best_LD）"
    )
    parser.add_argument(
        "--top", type=int, default=15,
        help="表格和图中显示前几名（默认 15）"
    )
    parser.add_argument(
        "--model", type=str, default="large",
        choices=["xxxlarge", "xxlarge", "xlarge", "large",
                 "medium", "small", "xsmall", "xxsmall"],
        help="NeuralFoil 模型大小（默认 large，批量用更快模型）"
    )
    parser.add_argument(
        "--n-crit", type=float, default=9.0,
        help="转捩临界 N 因子（默认 9.0）"
    )
    parser.add_argument(
        "--output-prefix", type=str, default=os.path.join(OUTPUT_DIR, "batch"),
        help="输出文件前缀（默认 outputs/batch）"
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="跳过绑图，仅输出表格和 CSV"
    )
    parser.add_argument(
        "--include-naca", action="store_true",
        help="同时加入内置 NACA 翼型（0012, 2412, 4412 等）参与筛选"
    )

    args = parser.parse_args()

    # ---- 解析迎角范围 ----
    parts = args.alphas.split(",")
    if len(parts) != 3:
        print("错误：--alphas 格式应为 min,max,step")
        sys.exit(1)
    a_min, a_max, a_step = map(float, parts)
    alphas = np.arange(a_min, a_max + a_step / 2, a_step)

    print("=" * 70)
    print("  AeroTool 批量翼型筛选")
    print("=" * 70)
    print(f"  数据目录  : {args.dir}")
    print(f"  雷诺数    : {args.Re:.1e}")
    print(f"  迎角范围  : {a_min}° ~ {a_max}°, 步长 {a_step}°")
    print(f"  排序指标  : {args.sort}")
    print(f"  显示前    : {args.top} 名")
    print(f"  模型      : {args.model}")

    # ---- 创建求解器 ----
    solver = NeuralFoilSolver(model_size=args.model, n_crit=args.n_crit)

    # ---- 构建翼型列表 ----
    import glob
    dat_files = sorted(glob.glob(os.path.join(args.dir, "*.dat")))

    if args.include_naca:
        # 添加常用 NACA 翼型
        naca_list = ["0012", "2412", "4412", "6412", "0015", "0024", "23012"]
        airfoils = naca_list + dat_files
    else:
        airfoils = dat_files

    print(f"  翼型总数  : {len(airfoils)}")
    print()

    # ---- 执行筛选 ----
    screener = AirfoilScreener(solver)
    report = screener.screen(
        airfoils=airfoils,
        alphas=alphas,
        Re=args.Re,
        sort_by=args.sort,
    )

    # ---- 输出 ----
    # 1. 终端排名表
    report.print_table(top_n=args.top)

    # 2. CSV 导出
    csv_path = f"{args.output_prefix}_Re{args.Re:.0e}_{args.sort}.csv"
    report.to_csv(csv_path)

    # 3. 极曲线对比图
    if not args.no_plot:
        cmp_path = f"{args.output_prefix}_Re{args.Re:.0e}_{args.sort}_polar.png"
        plot_multi_polar(
            report,
            save_path=cmp_path,
            top_n=min(args.top, len(report.entries)),
        )

        # 4. 排名柱状图
        rank_path = f"{args.output_prefix}_Re{args.Re:.0e}_{args.sort}_ranking.png"
        plot_ranking_barchart(
            report,
            save_path=rank_path,
            top_n=min(args.top, len(report.entries)),
            metric=args.sort,
        )

    # ---- 输出低置信度翼型警告 ----
    low_conf = [e for e in report.entries if e.avg_confidence < 0.90]
    if low_conf:
        print(f"\n[!] 以下翼型平均置信度 < 0.90，建议谨慎参考：")
        for e in low_conf:
            print(f"   {e.airfoil_name} ({e.avg_confidence:.3f}) — "
                  f"有效点 {e.n_points_valid}/{e.n_points_total}")

    print("\n=== 完成 ===")
    print(f"\n提示：换雷诺数对比排名变化：")
    print(f"  python batch.py --Re {args.Re:.0f} --top {args.top}  # 当前")
    print(f"  python batch.py --Re {1000000 if args.Re <= 100000 else 50000} --top {args.top}  # 对比")


if __name__ == "__main__":
    main()
