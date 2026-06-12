"""
main_wing.py —— 三维机翼涡格法（VLM）分析入口
================================================
对矩形平直机翼进行涡格法气动分析，并与经典理论对比验证。

用法：
  python main_wing.py                           # 默认参数
  python main_wing.py --span 10 --chord 1 --alpha 5  # 自定义
  python main_wing.py --span 20 --chord 1 --N 40     # 高展弦比 + 更多面板

理论验证：
  - 展向升力分布应接近椭圆分布（矩形翼 + 高展弦比）
  - 升力线斜率 dCL/dα 应符合升力线理论：a₀/(1+a₀/(π·AR))
  - 诱导阻力 CDi ≈ CL²/(π·AR)

物理参数默认值：
  展长 b=10m, 弦长 c=1m → 展弦比 AR=10
  这是典型中大型无人机的参数
"""

import sys
import os
import io
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import OUTPUT_DIR

from geometry.wing import WingGeometry
from solver.vlm_solver import (
    VLMSolver,
    elliptic_lift_distribution,
    lifting_line_CL,
    lifting_line_CDi,
    oswald_efficiency,
)
from visualization.plot_wing import plot_spanwise_lift, plot_CL_alpha
from visualization.plot_wing_3d import plot_wing_3d


def main():
    import argparse
    parser = argparse.ArgumentParser(description="AeroTool 三维机翼 VLM 分析")
    parser.add_argument("--span", type=float, default=10.0, help="翼展 b (m)")
    parser.add_argument("--chord", type=float, default=1.0, help="翼根弦长 c_root (m)")
    parser.add_argument("--N", type=int, default=20, help="展向面板数")
    parser.add_argument("--alpha", type=float, default=5.0, help="迎角 (度)")
    parser.add_argument("--V", type=float, default=30.0, help="来流速度 (m/s)")
    parser.add_argument("--taper", type=float, default=1.0,
                        help="尖削比 λ = c_tip/c_root (1.0=矩形)")
    parser.add_argument("--sweep-wing", type=float, default=0.0,
                        help="1/4弦线后掠角 (度)")
    parser.add_argument("--twist", type=float, default=0.0,
                        help="翼尖扭转角 (度), 负值=washout")
    parser.add_argument("--sweep", type=str, default="0,15,1",
                        help="迎角扫掠: min,max,step")
    parser.add_argument("--output", type=str, default=os.path.join(OUTPUT_DIR, "wing"),
                        help="输出文件前缀")
    parser.add_argument("--no-3d", action="store_true",
                        help="不显示三维图（默认开启）")
    parser.add_argument("--solid", action="store_true",
                        help="三维图使用实体翼型放样（默认平板）")
    parser.add_argument("--export-stl", action="store_true",
                        help="导出机翼 STL 文件到 outputs/")
    parser.add_argument("--strip", action="store_true",
                        help="使用条带理论（VLM + NeuralFoil 粘性修正）")
    parser.add_argument("--airfoil", type=str, default="2412",
                        help="剖面翼型 NACA 代码（条带理论用，默认 2412）")
    parser.add_argument("--Re", type=float, default=1e6,
                        help="参考雷诺数（条带理论用）")
    parser.add_argument("--nf-model", type=str, default="large",
                        help="NeuralFoil 模型大小（条带理论用）")
    args = parser.parse_args()

    # ---- 构建机翼几何 ----
    from geometry.airfoil import naca_airfoil
    wing = WingGeometry(
        span=args.span,
        chord=args.chord,
        n_spanwise=args.N,
        taper_ratio=args.taper,
        sweep_deg=args.sweep_wing,
        twist_deg=args.twist,
        airfoil=naca_airfoil(args.airfoil) if (args.strip or args.export_stl) else None,
    )

    if args.strip:
        solver_label = "条带理论 (VLM + NeuralFoil 粘性修正)"
    else:
        solver_label = "涡格法 (VLM)"

    print("=" * 60)
    print(f"  AeroTool 三维机翼{solver_label}分析")
    print("=" * 60)
    print(f"  {wing.summary()}")
    print(f"  来流速度: {args.V} m/s")
    if args.strip:
        print(f"  剖面翼型: NACA {args.airfoil}, Re_ref={args.Re:.1e}")
    print()

    # ---- 创建求解器 ----
    if args.strip:
        from solver.strip_theory_solver import StripTheorySolver
        solver = StripTheorySolver(wing, Re_ref=args.Re,
                                   nf_model_size=args.nf_model)
        result = solver.solve(alpha=args.alpha, V_inf=args.V)
        print(solver.summary(result))
        CL = result["CL"]
        CDi = result["CDi"]
        CDv = result["CDv"]
        AR = wing.aspect_ratio

        # 出条带理论专用图
        from visualization.plot_wing import (
            plot_strip_theory_spanwise, plot_drag_breakdown,
        )
        plot_strip_theory_spanwise(
            result, wing,
            save_path=f"{args.output}_strip_spanwise.png",
        )
        plot_drag_breakdown(
            result,
            save_path=f"{args.output}_strip_drag.png",
        )
    else:
        solver = VLMSolver(wing)
        result = solver.solve(alpha=args.alpha, V_inf=args.V)
        CL = result["CL"]
        CDi = result["CDi"]
        CDv = None
        AR = wing.aspect_ratio
        print(f"      VLM 结果:  CL  = {CL:.4f}")
        print(f"                  CDi = {CDi:.5f}")

    # ---- 理论对比 (仅 VLM 模式才有意义) ----
    if not args.strip:
        CL_theory = lifting_line_CL(AR, args.alpha)
        CDi_theory = lifting_line_CDi(CL, AR)
        print(f"      升力线理论:  CL  = {CL_theory:.4f}")
        print(f"                    CDi = {CDi_theory:.5f}")
        print(f"      CL 相对偏差:  {(CL - CL_theory) / CL_theory * 100:+.2f}%")
        print(f"      CDi 相对偏差: {(CDi - CDi_theory) / CDi_theory * 100:+.2f}%")
        e_val = oswald_efficiency(CL, CDi, AR)
        print(f"      Oswald 效率 e ≈ {e_val:.3f}")
        print(f"                    (e=1 为椭圆分布理论最优值)")

    # ---- 展向升力分布图 (两种模式都画) ----
    plot_spanwise_lift(
        result, wing,
        save_path=f"{args.output}_spanwise_lift.png",
    )

    # 打印展向分布数据
    y = result["y_positions"]
    Cl_local = result["Cl_local"]
    Cl_ellip = elliptic_lift_distribution(CL, args.span, y)
    if args.strip:
        print(f"\n{'  y(m)':>8s}  {'Cl(VLM)':>10s}  {'α_eff(°)':>10s}  {'Cd_2d':>9s}  {'conf':>7s}")
        print("-" * 52)
        for i in range(0, args.N, max(1, args.N // 10)):
            print(f"{y[i]:8.2f}  {Cl_local[i]:10.4f}  "
                  f"{result['alpha_eff_deg'][i]:10.2f}  {result['Cd_2d'][i]:9.5f}  "
                  f"{result['confidence_2d'][i]:7.3f}")
    else:
        print(f"\n{'  y(m)':>8s}  {'Cl(VLM)':>10s}  {'Cl(椭圆)':>10s}  {'偏差%':>8s}")
        print("-" * 42)
        for i in range(0, args.N, max(1, args.N // 10)):
            dev = (Cl_local[i] - Cl_ellip[i]) / Cl_ellip[i] * 100 if Cl_ellip[i] > 0.01 else 0
            print(f"{y[i]:8.2f}  {Cl_local[i]:10.4f}  {Cl_ellip[i]:10.4f}  {dev:+7.1f}%")

    # ============================================================
    # 2. 迎角扫掠：CL-α 曲线
    # ============================================================
    print(f"\n[2] 迎角扫掠分析")
    sweep_parts = args.sweep.split(",")
    a_min, a_max, a_step = float(sweep_parts[0]), float(sweep_parts[1]), float(sweep_parts[2])
    alphas = np.arange(a_min, a_max + a_step / 2, a_step)

    if args.strip:
        # 条带理论：逐迎角求解
        sweep_CL, sweep_CDi, sweep_CDv = [], [], []
        for a in alphas:
            sr = solver.solve(alpha=a, V_inf=args.V)
            sweep_CL.append(sr["CL"])
            sweep_CDi.append(sr["CDi"])
            sweep_CDv.append(sr["CDv"])
        print(f"      迎角范围: {a_min}° ~ {a_max}°, 共 {len(alphas)} 点")
        print(f"\n{'  α(°)':>8s}  {'CL':>10s}  {'CDi':>10s}  {'CDv':>10s}  {'CD':>10s}")
        print("-" * 54)
        for i, a in enumerate(alphas):
            print(f"{a:8.1f}  {sweep_CL[i]:10.4f}  {sweep_CDi[i]:10.5f}  "
                  f"{sweep_CDv[i]:10.5f}  {sweep_CL[i]+sweep_CDi[i]+sweep_CDv[i]:10.5f}")
        sweep_result = {"alpha": alphas, "CL": np.array(sweep_CL)}
    else:
        sweep_result = solver.solve(alpha=alphas, V_inf=args.V)
        print(f"      迎角范围: {a_min}° ~ {a_max}°, 共 {len(alphas)} 点")
        print(f"\n{'  α(°)':>8s}  {'CL(VLM)':>10s}  {'CL(理论)':>10s}  {'CDi(VLM)':>10s}  {'CDi(理论)':>10s}")
        print("-" * 56)
        for i, a in enumerate(alphas):
            cl_vlm = sweep_result["CL"][i]
            cdi_vlm = sweep_result["CDi"][i]
            cl_theory = lifting_line_CL(AR, a)
            cdi_theory = lifting_line_CDi(cl_vlm, AR)
            print(f"{a:8.1f}  {cl_vlm:10.4f}  {cl_theory:10.4f}  {cdi_vlm:10.5f}  {cdi_theory:10.5f}")

    # 三维可视化
    if not args.no_3d:
        print(f"\n[2] 三维升力分布图...")
        try:
            plot_wing_3d(
                wing_geom=wing,
                result=result,
                save_path=f"{args.output}_3d.png",
                interactive=True, solid=args.solid,
            )
            print(f"      交互窗口已弹出 — 鼠标左键旋转、右键缩放、中键平移")
        except Exception as e:
            print(f"      交互模式失败 ({e})，切换到离屏渲染...")
            plot_wing_3d(
                wing_geom=wing,
                result=result,
                save_path=f"{args.output}_3d.png",
                interactive=False, solid=args.solid,
                off_screen=True,
            )
        print(f"      截图已保存: {args.output}_3d.png")

    # STL 导出
    if args.export_stl:
        from visualization.export_stl import export_wing_stl
        export_wing_stl(wing, f"{args.output}.stl", alpha_deg=args.alpha)

    # CL-α 图
    step_label = '3' if not args.no_3d else '2'
    total_label = '3' if not args.no_3d else '2'
    print(f"      迎角范围: {a_min}° ~ {a_max}°, 共 {len(alphas)} 点")
    plot_CL_alpha(
        sweep_result, wing,
        save_path=f"{args.output}_CL_alpha.png",
    )

    # ============================================================
    # 验证总结 / 粘性分析总结
    # ============================================================
    total_steps = 3 if not args.no_3d else 2
    step = total_steps
    print(f"\n[{step}/{total_steps}] {'粘性分析总结' if args.strip else '验证总结'}")

    if args.strip:
        # ---- strip 模式：展示粘性阻力分解 + 失速预警 ----
        print(f"      总升力系数 CL   = {CL:.4f}")
        print(f"      诱导阻力 CDi     = {CDi:.5f}")
        print(f"      粘性阻力 CDv     = {CDv:.5f}")
        print(f"      总阻力 CD        = {CL + CDi + CDv:.5f}")
        stall_n = result["is_near_stall"].sum()
        if stall_n > 0:
            print(f"\n  [!] {stall_n}/{args.N} 个条带接近失速：")
            for j in range(args.N):
                if result["is_near_stall"][j]:
                    print(f"      y={result['y_positions'][j]:+.2f}m  "
                          f"α_eff={result['alpha_eff_deg'][j]:.1f}°  "
                          f"conf={result['confidence_2d'][j]:.3f}")
        else:
            print(f"\n  [OK] 所有 {args.N} 个条带未接近失速")
        print(f"\n  注：上方的 Oswald 效率与升力线对比不适用于 strip 模式")
        print(f"      （它们基于无粘假设，未计入粘性阻力）")
    else:
        # ---- VLM 模式：经典无粘验证 ----
        slope_vlm = np.polyfit(alphas, sweep_result["CL"], 1)[0]
        a0_2d_per_rad = 2.0 * np.pi
        a0_2d_per_deg = a0_2d_per_rad * np.pi / 180
        a_theory_per_deg = (a0_2d_per_rad / (1.0 + a0_2d_per_rad / (np.pi * AR))) / (180 / np.pi)
        print(f"      升力线斜率 (VLM) : {slope_vlm:.4f} /deg")
        print(f"      升力线斜率 (理论): {a_theory_per_deg:.4f} /deg")
        print(f"      相对偏差           : {(slope_vlm - a_theory_per_deg) / a_theory_per_deg * 100:+.2f}%")
        print(f"      二维极限 (AR=∞)    : {a0_2d_per_deg:.4f} /deg")
        if abs(slope_vlm - a_theory_per_deg) / a_theory_per_deg < 0.05:
            print(f"\n  [通过] 升力线斜率与经典理论偏差 < 5%，VLM 实现正确。")
        else:
            print(f"\n  [注意] 偏差 > 5%，请检查。可能原因：面板数不足或展弦比较低。")
        oswald = oswald_efficiency(CL, CDi, AR)
        if oswald > 0.80:
            print(f"  [通过] Oswald 效率 e={oswald:.3f} > 0.8，展向分布合理。")
        else:
            print(f"  [注意] Oswald 效率偏低 (e={oswald:.3f})。")

    print("\n=== 完成 ===")
    print(f"输出目录: {args.output}_*")


if __name__ == "__main__":
    main()
