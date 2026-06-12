"""
main_prop.py —— 螺旋桨 BEMT 分析入口
======================================
用法：
  python main_prop.py                              # 默认参数
  python main_prop.py --R 0.6 --rpm 5000 --V 30    # 单工况
  python main_prop.py --sweep --rpm 6000            # 前进比扫掠

输出：
  - 推力 T, 扭矩 Q, 功率 P, 效率 eta
  - CT/CP/eta vs J 性能曲线
  - 径向载荷分布
"""

import sys, os, io, argparse, numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import OUTPUT_DIR, AIRFOIL_DIR

from geometry.propeller import PropellerGeometry
from geometry.airfoil import dat_airfoil, naca_airfoil
from solver.bemt_solver import BEMTSolver
from visualization.plot_propeller import (
    plot_performance_curves, plot_radial_load, plot_alpha_distribution,
)


def main():
    p = argparse.ArgumentParser(description="AeroTool BEMT Propeller Analysis")
    p.add_argument("--R", type=float, default=0.5, help="Propeller radius (m)")
    p.add_argument("--hub", type=float, default=0.05, help="Hub radius (m)")
    p.add_argument("--blades", type=int, default=2, help="Number of blades")
    p.add_argument("--chord-root", type=float, default=0.05, help="Root chord (m)")
    p.add_argument("--chord-tip", type=float, default=0.02, help="Tip chord (m)")
    p.add_argument("--pitch-root", type=float, default=48, help="Root pitch (deg)")
    p.add_argument("--pitch-tip", type=float, default=8, help="Tip pitch (deg)")
    p.add_argument("--rpm", type=float, default=8000, help="RPM")
    p.add_argument("--V", type=float, default=25.0, help="Freestream velocity (m/s)")
    p.add_argument("--airfoil", type=str, default="clarky",
                   help="Airfoil: NACA code or .dat path")
    p.add_argument("--Ne", type=int, default=20, help="Number of blade elements")
    p.add_argument("--rho", type=float, default=1.225, help="Air density")
    p.add_argument("--sweep", action="store_true",
                   help="Sweep advance ratio (V from 0 to V_sweep_max)")
    p.add_argument("--V-max", type=float, default=60,
                   help="Max V for advance ratio sweep (m/s)")
    p.add_argument("--V-step", type=int, default=10,
                   help="Number of V steps for sweep")
    p.add_argument("--export-stl", action="store_true",
                   help="导出螺旋桨 STL 文件到 outputs/")
    p.add_argument("--hole-r", type=float, default=0.003,
                   help="安装孔半径 (m)，默认 3mm")
    p.add_argument("--output", type=str, default=os.path.join(OUTPUT_DIR, "prop"))
    args = p.parse_args()

    # ---- 加载翼型 ----
    if args.airfoil.endswith('.dat'):
        af = dat_airfoil(args.airfoil)
    else:
        # 1) 尝试从 data/airfoils/ 加载 .dat
        alt = os.path.join(AIRFOIL_DIR, f"{args.airfoil}.dat")
        if os.path.exists(alt):
            af = dat_airfoil(alt)
        else:
            # 2) 尝试作为纯数字 NACA 代码
            try:
                af = naca_airfoil(args.airfoil)
            except Exception:
                print(f"Airfoil '{args.airfoil}' not found, using NACA 0012")
                af = naca_airfoil("0012")

    # ---- 螺旋桨几何 ----
    prop = PropellerGeometry(
        radius=args.R, hub_radius=args.hub, n_blades=args.blades,
        chord_root=args.chord_root, chord_tip=args.chord_tip,
        pitch_root_deg=args.pitch_root, pitch_tip_deg=args.pitch_tip,
        n_elements=args.Ne, airfoil=af,
    )
    print("=" * 60)
    print("  AeroTool BEMT Propeller Analysis")
    print("=" * 60)
    print(f"  {prop.summary()}")
    print(f"  rho={args.rho} kg/m3, mu={1.789e-5} Pa.s")
    print()

    solver = BEMTSolver(prop, nf_model_size="large", rho=args.rho)

    if args.sweep:
        # ---- 前进比扫掠 ----
        V_vals = np.linspace(5, args.V_max, args.V_step)
        print(f"Advance ratio sweep: V={V_vals[0]:.0f}..{V_vals[-1]:.0f} m/s")
        results = solver.sweep_advance_ratio(V_list=list(V_vals), rpm=args.rpm)
        print(f"{'V(m/s)':>7s} {'J':>7s} {'CT':>8s} {'CP':>8s} {'eta':>7s} {'T(N)':>8s} {'P(W)':>8s}")
        print("-" * 58)
        for r in results:
            print(f"{r['V']:7.1f} {r['J']:7.3f} {r['CT']:8.4f} {r['CP']:8.4f} "
                  f"{r['efficiency']:7.3f} {r['Thrust_N']:8.2f} {r['Power_W']:8.1f}")
        plot_performance_curves(results, save_path=f"{args.output}_curves.png")
    else:
        # ---- 单工况 ----
        result = solver.solve(V=args.V, rpm=args.rpm)
        print(f"V={args.V} m/s, rpm={args.rpm}, J={result['J']:.3f}")
        print(f"Thrust  = {result['Thrust_N']:.2f} N")
        print(f"Torque  = {result['Torque_Nm']:.2f} Nm")
        print(f"Power   = {result['Power_W']:.1f} W")
        print(f"CT={result['CT']:.4f}  CP={result['CP']:.4f}  eta={result['efficiency']:.3f}")

        plot_radial_load(result, save_path=f"{args.output}_radial.png")
        plot_alpha_distribution(result, save_path=f"{args.output}_alpha.png")

    if args.export_stl:
        from visualization.export_stl import export_propeller_stl
        export_propeller_stl(prop, f"{args.output}.stl", hole_radius=args.hole_r)

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
