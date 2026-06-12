"""
main_sizing.py —— 双向选型工具
================================
A. 定尺寸选翼型：给定弦长+速度 → 自动算 Re → 批量筛选排序
B. 定翼型选尺寸：固定翼型+目标升力 → 扫描弦长/展长 → 推荐尺寸

用法：
  # A. 定尺寸选翼型
  python main_sizing.py --mode airfoil --chord 0.2 --V 15

  # B. 定翼型选尺寸（扫弦长）
  python main_sizing.py --mode chord --airfoil clarky --V 15 --lift 10

  # B. 定翼型选展长
  python main_sizing.py --mode span --airfoil naca2412 --chord 0.3 --V 15 --lift 50
"""

import sys, os, io, argparse, numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from geometry.airfoil import naca_airfoil, dat_airfoil
from paths import AIRFOIL_DIR
from analysis.size_sweeper import (
    reynolds_from_speed, sweep_chord, sweep_span_for_lift,
)
from solver.neuralfoil_solver import NeuralFoilSolver


def load_airfoil(name: str):
    """统一的翼型加载逻辑。"""
    if name.endswith('.dat'):
        if os.path.exists(name):
            return dat_airfoil(name)
    alt = os.path.join(AIRFOIL_DIR, f"{name}.dat")
    if os.path.exists(alt):
        return dat_airfoil(alt)
    try:
        return naca_airfoil(name)
    except Exception:
        raise FileNotFoundError(f"Airfoil not found: {name}")


def main():
    p = argparse.ArgumentParser(description="AeroTool Bidirectional Sizing")
    p.add_argument("--mode", choices=["airfoil","chord","span"], default="airfoil",
                   help="airfoil=定尺寸选翼型 | chord=扫弦长 | span=扫展长")
    p.add_argument("--airfoil", default="clarky", help="翼型名称或.dat路径")
    p.add_argument("--chord", type=float, default=0.2, help="弦长 (m)")
    p.add_argument("--span", type=float, default=1.5, help="翼展 (m) [定尺寸选翼型用]")
    p.add_argument("--V", type=float, default=15.0, help="飞行速度 (m/s)")
    p.add_argument("--lift", type=float, default=None,
                   help="目标升力 (N) [定翼型选尺寸用]")
    p.add_argument("--CL", type=float, default=None,
                   help="目标升力系数 [定翼型选尺寸用]")
    p.add_argument("--c-min", type=float, default=0.05, help="弦长扫描下限 (m)")
    p.add_argument("--c-max", type=float, default=0.5, help="弦长扫描上限 (m)")
    p.add_argument("--b-min", type=float, default=0.5, help="展长扫描下限 (m)")
    p.add_argument("--b-max", type=float, default=5.0, help="展长扫描上限 (m)")
    p.add_argument("--N", type=int, default=20, help="扫描步数")
    args = p.parse_args()

    if args.mode == "airfoil":
        # ---- 定尺寸选翼型 ----
        Re = reynolds_from_speed(args.V, args.chord)
        print(f"定尺寸选翼型: chord={args.chord}m V={args.V}m/s → Re={Re:.1e}")
        print(f"翼展 span={args.span}m → 面积 S={args.chord*args.span:.3f}m²")
        print(f"\n运行批量筛选: python batch.py --Re {Re:.0f} --top 15")
        print(f"(batch.py 的 --Re 参数直接接受此雷诺数值)\n")

        # 可选：也跑一个单翼型预览
        af = load_airfoil(args.airfoil)
        nf = NeuralFoilSolver(model_size="large")
        alphas = np.linspace(-5, 15, 41)
        r = nf.solve(geometry=af, alphas=alphas, Re=Re)
        from analysis.polar_analysis import compute_polar
        polar = compute_polar(r, min_confidence=0.3)
        S = args.chord * args.span
        q = 0.5 * 1.225 * args.V**2
        print(f"参考翼型 {af.name} 预览: best_LD={polar.best_LD:.1f} "
              f"CL_max={polar.CL.max():.3f} Cd_min={polar.CD.min():.5f}")
        print(f"在该 Re 下可产生升力: L_max = q·S·CL_max = {q*S*polar.CL.max():.1f} N")

    elif args.mode == "chord":
        # ---- 定翼型扫弦长 ----
        if args.lift is None and args.CL is None:
            p.error("--mode chord 需要 --lift 或 --CL 指定目标")
        af = load_airfoil(args.airfoil)
        print(f"定翼型扫弦长: {af.name} V={args.V}m/s")
        if args.lift:
            print(f"目标升力: {args.lift} N (翼展={args.span}m)")
        else:
            print(f"目标 CL: {args.CL}")

        results = sweep_chord(
            airfoil=af, V=args.V,
            target_lift_N=args.lift, target_CL=args.CL,
            span=args.span, chord_range=(args.c_min, args.c_max),
            n_steps=args.N,
        )
        # 打印表格
        print(f"\n{'c(m)':>7s} {'Re':>9s} {'CL':>7s} {'alpha':>7s} {'L/D':>7s} {'Lift(N)':>9s} {'OK':>4s}")
        print("-" * 57)
        best = None
        for r in results:
            meets = "Y" if r.get("meets_target") else ""
            print(f"{r['chord']:7.3f} {r['Re']:9.0f} {r['CL_target']:7.3f} "
                  f"{r['alpha_target']:7.1f} {r['LD_at_target']:7.1f} {r['lift_N']:9.1f} {meets:>4s}")
            if r.get("meets_target") and best is None:
                best = r
        if best:
            print(f"\n推荐: chord={best['chord']:.3f}m → L={best['lift_N']:.1f}N "
                  f"(α={best['alpha_target']:.1f}°)")
        else:
            print("\n(未找到恰好满足目标的尺寸，请扩大扫描范围)")

    elif args.mode == "span":
        # ---- 定翼型扫展长 ----
        if args.lift is None:
            p.error("--mode span 需要 --lift 指定目标升力")
        af = load_airfoil(args.airfoil)
        print(f"定翼型扫展长: {af.name} chord={args.chord}m V={args.V}m/s 目标升力={args.lift}N")
        results = sweep_span_for_lift(
            airfoil=af, V=args.V, chord=args.chord,
            target_lift_N=args.lift,
            span_range=(args.b_min, args.b_max), n_steps=args.N,
        )
        print(f"\n{'span(m)':>8s} {'S(m2)':>7s} {'AR':>6s} {'CL':>7s} {'alpha':>7s} {'Lift(N)':>9s} {'OK':>4s}")
        print("-" * 55)
        best = None
        for r in results:
            meets = "Y" if r.get("meets_target") else ""
            print(f"{r['span']:8.3f} {r['S']:7.3f} {r['AR']:6.1f} {r['CL_achieved']:7.3f} "
                  f"{r['alpha_deg']:7.1f} {r['lift_N']:9.1f} {meets:>4s}")
            if r.get("meets_target") and best is None:
                best = r
        if best:
            print(f"\n推荐: span={best['span']:.3f}m → L={best['lift_N']:.1f}N "
                  f"(CL={best['CL_achieved']:.3f} α={best['alpha_deg']:.1f}°)")
        else:
            print("\n(未找到恰好满足目标的尺寸，请扩大扫描范围)")


if __name__ == "__main__":
    main()
