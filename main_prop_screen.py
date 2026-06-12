"""
main_prop_screen.py —— 螺旋桨批量选型
=======================================
在给定工况下，从一批候选螺旋桨设计中找出最优方案。

用法：
  # 悬停选型（V≈0，需要推力 50N）
  python main_prop_screen.py --V 0 --thrust 50 --rpm 8000

  # 巡航选型
  python main_prop_screen.py --V 30 --thrust 20 --rpm 6000

  # 扫自定义范围
  python main_prop_screen.py --V 10 --thrust 40 --rpm 8000 \
      --D-min 0.3 --D-max 0.7 --D-step 0.05 --blades 2 3 4 \

  # eVTOL 双工况
  python main_prop_screen.py --evtol --V-cruise 40 --thrust-cruise 15 \
      --thrust-hover 50 --rpm 8000
"""

import sys, os, io, argparse, numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import OUTPUT_DIR, AIRFOIL_DIR

from geometry.airfoil import dat_airfoil, naca_airfoil
from analysis.prop_screener import PropScreener
from visualization.plot_prop_screen import plot_screening_heatmap, plot_best_performance


def main():
    p = argparse.ArgumentParser(description="AeroTool Propeller Screening")
    p.add_argument("--V", type=float, default=0.0, help="前进速度 (m/s), 0=悬停")
    p.add_argument("--thrust", type=float, default=50.0, help="需求推力 (N)")
    p.add_argument("--rpm", type=float, default=8000, help="转速 (RPM)")
    p.add_argument("--airfoil", type=str, default="clarky", help="翼型")
    # 扫描范围
    p.add_argument("--D-min", type=float, default=0.25, help="直径下限 (m)")
    p.add_argument("--D-max", type=float, default=0.65, help="直径上限 (m)")
    p.add_argument("--D-step", type=float, default=0.05, help="直径步长 (m)")
    p.add_argument("--blades", type=int, nargs="+", default=[2, 3, 4],
                   help="桨叶数候选")
    # 约束
    p.add_argument("--P-max", type=float, default=None, help="可用功率上限 (W)")
    p.add_argument("--rpm-max", type=float, default=None, help="转速上限")
    # eVTOL
    p.add_argument("--evtol", action="store_true", help="eVTOL 双工况评估")
    p.add_argument("--V-cruise", type=float, default=40.0)
    p.add_argument("--thrust-cruise", type=float, default=15.0)
    p.add_argument("--thrust-hover", type=float, default=50.0)
    # 输出
    p.add_argument("--output", type=str, default=os.path.join(OUTPUT_DIR, "prop_screen"))
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()

    # 加载翼型
    af_name = args.airfoil
    if af_name.endswith('.dat'):
        af = dat_airfoil(af_name)
    else:
        alt = os.path.join(AIRFOIL_DIR, f"{af_name}.dat")
        af = dat_airfoil(alt) if os.path.exists(alt) else naca_airfoil(af_name)

    # 生成直径候选
    diameters = list(np.arange(args.D_min, args.D_max + args.D_step/2, args.D_step))

    if args.evtol:
        # ---- eVTOL 双工况 ----
        print("eVTOL Dual-Condition Screening")
        print(f"  Hover: V=0, T_req={args.thrust_hover}N")
        print(f"  Cruise: V={args.V_cruise}, T_req={args.thrust_cruise}N")
        print(f"  RPM={args.rpm}, D={diameters[0]:.2f}~{diameters[-1]:.2f}m, B={args.blades}\n")

        screener = PropScreener(af)
        # 悬停工况
        candidates = screener.generate_candidates(
            diameters=diameters, blades=args.blades,
            rpm=args.rpm, V=0, design_V=args.V_cruise,
        )
        r_hover = screener.evaluate_all(
            candidates, rpm=args.rpm, V=0,
            T_required=args.thrust_hover,
            P_available=args.P_max,
            rpm_max=args.rpm_max,
        )
        # 巡航工况
        r_cruise = screener.evaluate_all(
            candidates, rpm=args.rpm, V=args.V_cruise,
            T_required=args.thrust_cruise,
            P_available=args.P_max,
            rpm_max=args.rpm_max,
        )
        # 综合评分：两个工况都可行 + 效率加权
        hover_map = {f"{r.diameter:.4f}_{r.n_blades}": r for r in r_hover if r.compute_ok}
        cruise_map = {f"{r.diameter:.4f}_{r.n_blades}": r for r in r_cruise if r.compute_ok}
        combined = []
        for key in set(hover_map.keys()) & set(cruise_map.keys()):
            h = hover_map[key]; c = cruise_map[key]
            h.feasible = h.feasible and c.feasible
            h.score = 0.5 * h.efficiency + 0.5 * c.efficiency
            h.efficiency = h.score  # 显示综合评分
            h.thrust_N = h.thrust_N  # 显示悬停推力
            combined.append(h)
        combined.sort(key=lambda x: x.score, reverse=True)
        screener.print_ranking(combined, top_n=args.top)
        results = combined
    else:
        # ---- 单工况 ----
        print(f"Single-Condition Screening: V={args.V}m/s, T_req={args.thrust}N, RPM={args.rpm}")
        print(f"  D={diameters[0]:.2f}~{diameters[-1]:.2f}m, B={args.blades}\n")

        screener = PropScreener(af)
        candidates = screener.generate_candidates(
            diameters=diameters, blades=args.blades,
            rpm=args.rpm, V=args.V,
        )
        results = screener.evaluate_all(
            candidates, rpm=args.rpm, V=args.V,
            T_required=args.thrust,
            P_available=args.P_max,
            rpm_max=args.rpm_max,
        )
        screener.print_ranking(results, top_n=args.top)

    # 可视化
    if not args.no_plot and results:
        feasible = [r for r in results if r.feasible]
        plot_screening_heatmap(results, save_path=f"{args.output}_heatmap.png")
        if feasible:
            best = feasible[0]
            # 重建最优桨几何
            from geometry.propeller import PropellerGeometry
            best_prop = PropellerGeometry(
                radius=best.diameter/2, hub_radius=best.diameter/2*0.1,
                n_blades=best.n_blades,
                chord_root=best.chord_root, chord_tip=best.chord_tip,
                pitch_root_deg=best.pitch_root_deg,
                pitch_tip_deg=best.pitch_tip_deg,
                n_elements=20, airfoil=af,
            )
            plot_best_performance(best, af, best_prop,
                                  save_path=f"{args.output}_best.png")

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
