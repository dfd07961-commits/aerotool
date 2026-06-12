"""
main_prop_design.py —— 螺旋桨最优设计
=======================================
给定 RPM/D/B，自动设计最优扭转分布，算出性能，导出 STL。

用法：
  # 最大效率桨
  python main_prop_design.py --D 0.5 --B 2 --rpm 6000 --V 0 --mode efficiency

  # 最大推力桨（不失速）
  python main_prop_design.py --D 0.5 --B 2 --rpm 6000 --V 0 --mode thrust

  # 最大推力 + 导出 STL
  python main_prop_design.py --D 0.5 --B 2 --rpm 6000 --V 0 --mode thrust --stl
"""

import sys, os, io, argparse, numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import OUTPUT_DIR, AIRFOIL_DIR

from geometry.airfoil import dat_airfoil, naca_airfoil
from solver.prop_designer import PropellerDesigner


def main():
    p = argparse.ArgumentParser(description="AeroTool Propeller Designer")
    p.add_argument("--D", type=float, default=0.5, help="Diameter (m)")
    p.add_argument("--B", type=int, default=2, help="Number of blades")
    p.add_argument("--rpm", type=float, default=6000, help="RPM")
    p.add_argument("--V", type=float, default=0.0, help="Freestream velocity (m/s)")
    p.add_argument("--mode", choices=["efficiency","thrust"], default="thrust",
                   help="Design mode")
    p.add_argument("--airfoil", type=str, default="clarky", help="Airfoil")
    p.add_argument("--chord-root", type=float, default=0.075, help="Root chord (m)")
    p.add_argument("--chord-tip", type=float, default=0.030, help="Tip chord (m)")
    p.add_argument("--stl", action="store_true", help="Export STL")
    p.add_argument("--hole-r", type=float, default=0.003, help="Mounting hole radius (m)")
    args = p.parse_args()

    # 翼型
    af_name = args.airfoil
    if af_name.endswith('.dat'):
        af = dat_airfoil(af_name)
    else:
        alt = os.path.join(AIRFOIL_DIR, f"{af_name}.dat")
        af = dat_airfoil(alt) if os.path.exists(alt) else naca_airfoil(af_name)

    designer = PropellerDesigner(af)
    mode_label = "Max Efficiency" if args.mode == "efficiency" else "Max Thrust (no stall)"

    print("=" * 65)
    print(f"  Propeller Designer — {mode_label}")
    print("=" * 65)
    print(f"  D={args.D}m B={args.B} rpm={args.rpm} V={args.V}m/s")
    print(f"  Airfoil: {af.name}  chord=[{args.chord_root:.3f},{args.chord_tip:.3f}]m")
    print()

    prop, result = designer.design(
        D=args.D, B=args.B, rpm=args.rpm, V=args.V,
        mode=args.mode,
        chord_root=args.chord_root, chord_tip=args.chord_tip,
    )

    T = result['Thrust_N']; P = result['Power_W']
    FM = result['FM']; Mtip = result['tip_mach']

    print(f"  Designed pitch: root={prop.pitch_root_deg:.1f}deg  tip={prop.pitch_tip_deg:.1f}deg")
    print(f"  v_h converged to: {result['v_h_converged']:.1f} m/s")
    print(f"  Thrust  = {T:.1f} N")
    print(f"  Torque  = {result['Torque_Nm']:.2f} Nm")
    print(f"  Power   = {P:.0f} W  (P_ideal={result['P_ideal']:.0f}W)")
    print(f"  FM      = {FM:.3f}  (P/P_ideal = {P/result['P_ideal']:.2f})")
    print(f"  Tip Mach = {Mtip:.2f}")
    print()

    # 打印各半径设计详情
    alpha = result['design_alpha_opt']
    ld = result['design_LD_opt']
    beta = result['design_beta']
    dr = (prop.radius - prop.hub_radius) / prop.n_elements
    print(f"  {'r(m)':>7s} {'chord':>7s} {'beta':>7s} {'alpha':>7s} {'L/D':>7s} {'Re':>9s}")
    print(f"  {'':-<7s} {'':-<7s} {'':-<7s} {'':-<7s} {'':-<7s} {'':-<9s}")
    for i in range(0, prop.n_elements, max(1, prop.n_elements // 8)):
        r = prop.hub_radius + (i + 0.5) * dr
        Re = 1.225 * np.sqrt(args.V**2 + (args.rpm*2*np.pi/60*r)**2) * prop.elements[i].chord / 1.789e-5
        print(f"  {r:7.3f} {prop.elements[i].chord:7.4f} {beta[i]:7.1f} {alpha[i]:7.1f} {ld[i]:7.1f} {Re:9.0f}")

    # STL
    if args.stl:
        from visualization.export_stl import export_propeller_stl
        stl_path = os.path.join(OUTPUT_DIR, f"prop_design_D{args.D:.1f}_B{args.B}_{args.mode}.stl")
        export_propeller_stl(prop, stl_path, hole_radius=args.hole_r)

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
