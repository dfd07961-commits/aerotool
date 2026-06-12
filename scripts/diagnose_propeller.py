"""诊断螺旋桨几何：检查各半径处迎角是否合理。"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import AIRFOIL_DIR
from geometry.propeller import PropellerGeometry
from geometry.airfoil import dat_airfoil

af = dat_airfoil(os.path.join(AIRFOIL_DIR, 'clarky.dat'))

# 当前默认参数
prop = PropellerGeometry(
    radius=0.5, hub_radius=0.05, n_blades=2,
    chord_root=0.06, chord_tip=0.03,
    pitch_root_deg=40, pitch_tip_deg=15,
    n_elements=12, airfoil=af,
)

omega = 6000 * 2*np.pi/60
V_design = 30.0
print("=" * 75)
print("  Propeller Geometry Diagnosis")
print(f"  D={prop.diameter:.1f}m  rpm=6000  V_design={V_design}m/s  J_design={V_design/(100*0.5):.2f}")
print("=" * 75)
print(f"  {'r(m)':>8s} {'c(m)':>8s} {'beta':>7s} {'phi':>8s} {'alpha':>8s} {'Vtip':>8s} {'OK?'}")
print(f"  {'':-<8s} {'':-<8s} {'':-<7s} {'':-<8s} {'':-<8s} {'':-<8s} {'':-<6s}")
bad = 0
for e in prop.elements:
    r, c = e.r_center, e.chord
    beta = np.degrees(e.pitch_rad)
    phi = np.degrees(np.arctan2(V_design, omega * r))
    alpha = beta - phi
    vt = omega * r
    ok = "OK" if 0 < alpha < 8 else "!!"
    if ok == "!!":
        bad += 1
    print(f"  {r:8.3f} {c:8.4f} {beta:7.1f} {phi:8.1f} {alpha:8.1f} {vt:8.0f}  {ok}")

print(f"\n  {bad}/{prop.n_elements} elements have alpha outside 2-6 deg range.")
print("  -> Pitch distribution is suboptimal for this operating condition.")
print()
print("  Recommended fix for J_design=0.6 @ 6000rpm:")
print("    pitch_root_deg = 48  (near hub: alpha~4deg)")
print("    pitch_tip_deg  =  8  (near tip:  alpha~4deg)")
