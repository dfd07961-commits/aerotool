"""
三维机翼气动结果可视化 (PyVista)
=================================
显示层扩展：用 PyVista 三维查看机翼几何和升力分布。

模式：
  - flat (默认): 平板中弧面，快速
  - solid:       真实翼型剖面放样，有厚度，更真实

严格遵守分层约定：只接收已算好的结果，不做任何气动计算。
"""

import numpy as np
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ============================================================
# 平板机翼网格（原有功能）
# ============================================================

def build_wing_mesh(wing_geom, chordwise_points: int = 5):
    """平板中弧面 StructuredGrid。"""
    import pyvista as pv
    N = wing_geom.n_spanwise; b = wing_geom.span
    c_root = wing_geom.chord; lam = wing_geom.taper_ratio
    sweep_rad = np.radians(wing_geom.sweep_deg)
    twist_rad_tip = np.radians(wing_geom.twist_deg)
    y_edges = np.linspace(-b/2, b/2, N+1)
    f_chord = np.linspace(0, 1, chordwise_points)
    X = np.zeros((chordwise_points, N+1))
    Y = np.zeros((chordwise_points, N+1))
    Z = np.zeros((chordwise_points, N+1))
    for j_s, y in enumerate(y_edges):
        c_y = c_root*(1-(1-lam)*2*abs(y)/b)
        dx = abs(y)*np.tan(sweep_rad)
        tw = twist_rad_tip*abs(y)/(b/2)
        for i_f, f in enumerate(f_chord):
            x_le = dx
            X[i_f,j_s] = x_le + f*c_y
            Y[i_f,j_s] = y
            x_c4 = dx + 0.25*c_y
            Z[i_f,j_s] = tw*(X[i_f,j_s]-x_c4)
    return pv.StructuredGrid(X, Y, Z)


def map_cl_to_wing_mesh(wing_geom, Cl_local, chordwise_points=5):
    """展向 Cl 映射到平板网格 cell_data。"""
    N = wing_geom.n_spanwise
    cc = chordwise_points-1
    cl_2d = np.tile(Cl_local[:, None], (1, cc))
    return cl_2d.flatten()


# ============================================================
# 实体机翼网格（新功能：翼型剖面放样）
# ============================================================

def _default_airfoil_coords(n_pts: int = 80):
    """
    默认 NACA 0012 翼型坐标（纯 VLM 模式无翼型时用）。
    返回 shape (n_pts, 2) 的 (x, y) 数组，Selig 格式。
    """
    beta = np.linspace(0, 2*np.pi, n_pts, endpoint=False)
    x = 0.5*(1 - np.cos(beta))
    t = 0.12/0.2  # NACA 0012 thickness factor
    y = t*(0.2969*np.sqrt(x) - 0.126*x - 0.3516*x**2 + 0.2843*x**3 - 0.1015*x**4)
    # Selig format: upper TE -> LE -> lower TE
    # beta 0→π: upper surface (TE to LE),  beta π→2π: lower surface (LE to TE)
    xx = np.concatenate([x[:n_pts//2][::-1], x[n_pts//2:]])
    yy = np.concatenate([y[:n_pts//2][::-1], -y[n_pts//2:]])
    return np.column_stack([xx, yy])


def _transform_airfoil_profile(
    coords_2d: np.ndarray,   # (M,2) airfoil coords, x∈[0,1]
    chord: float,            # local chord
    sweep_dx: float,         # sweep x-offset at this station
    y_span: float,           # spanwise position
    theta_rad: float,        # total rotation (alpha + twist + geom incidence)
    n_pts: int = 100,
) -> np.ndarray:
    """
    将一个二维翼型剖面变换到三维空间中的正确位置。

    三步变换：
      1. 缩放 (scale): 翼型坐标 × 局部弦长 chord → 体现锥度 taper
      2. 平移 (translate): x += sweep_dx → 体现后掠 sweep
      3. 旋转 (rotate): 绕 1/4 弦点旋转 theta → 体现迎角 + 扭转

    参数
    ----
    coords_2d : shape (M,2) — 无量纲翼型坐标 (x_af, y_af), x∈[0,1]
    chord : float — 该展向位置的弦长 c(y)
    sweep_dx : float — 后掠造成的 x 偏移 = |y|·tan(Λ)
    y_span : float — 展向坐标
    theta_rad : float — 总旋转角 = α_geom + twist(y)
    n_pts : int — 输出点数（重采样到均匀点数便于缝合）

    返回
    ----
    profile_3d : shape (n_pts, 3) — (x, y, z) 三维坐标
    """
    # 重采样到固定点数（保证各站剖面点数一致，缝合时一一对应）
    M = len(coords_2d)
    idx = np.linspace(0, M-1, n_pts).astype(int)
    af = coords_2d[idx]  # (n_pts, 2)

    # 步骤1：缩放 —— 体现锥度
    af_scaled = af * chord  # x, y 都缩放

    # 步骤2：平移 —— 体现后掠
    # 翼型前缘 (x=0) 移动到 sweep_dx 处
    af_scaled[:, 0] += sweep_dx

    # 步骤3：绕 1/4 弦线旋转 —— 体现迎角 + 扭转
    x_c4 = sweep_dx + 0.25 * chord  # 1/4弦线 x 坐标（旋转轴）
    x_rel = af_scaled[:, 0] - x_c4  # 相对旋转轴的 x
    z_rel = af_scaled[:, 1]         # 厚度方向 = z 方向

    cos_t = np.cos(theta_rad)
    sin_t = np.sin(theta_rad)
    x_rot = x_c4 + x_rel*cos_t + z_rel*sin_t
    z_rot =        -x_rel*sin_t + z_rel*cos_t

    profile_3d = np.column_stack([x_rot, np.full(n_pts, y_span), z_rot])
    return profile_3d


def build_solid_wing_mesh(
    wing_geom,              # WingGeometry
    alpha_deg: float = 0.0, # 几何迎角
    n_airfoil_pts: int = 100,
) -> "pv.PolyData":
    """
    沿展向放样真实翼型剖面，构建有厚度的封闭三维机翼表面。

    对每个展向站（N+1 个），把翼型剖面经缩放/平移/旋转后摆在正确位置，
    然后连接相邻站的剖面形成三角面片网。

    参数
    ----
    wing_geom : WingGeometry — 需含 airfoil 属性（AirfoilGeometry）
    alpha_deg : float — 几何迎角
    n_airfoil_pts : int — 每个剖面的采样点数

    返回
    ----
    mesh : pyvista.PolyData — 封闭的三维机翼表面
    """
    import pyvista as pv

    N = wing_geom.n_spanwise
    b = wing_geom.span
    c_root = wing_geom.chord
    lam = wing_geom.taper_ratio
    sweep_rad = np.radians(wing_geom.sweep_deg)
    twist_tip_rad = np.radians(wing_geom.twist_deg)
    alpha_rad = np.radians(alpha_deg)

    # 翼型二维坐标
    if wing_geom.airfoil is not None:
        coords_2d = wing_geom.airfoil.coordinates
    else:
        coords_2d = _default_airfoil_coords()

    # 展向站位置（N+1 个：面板边界）
    y_stations = np.linspace(-b/2, b/2, N+1)

    # 对所有展向站生成变换后的剖面
    all_profiles = []  # list of (n_airfoil_pts, 3)
    for y_s in y_stations:
        c_y = c_root*(1 - (1-lam)*2*abs(y_s)/b)
        dx = abs(y_s)*np.tan(sweep_rad)
        tw = twist_tip_rad*abs(y_s)/(b/2)  # 局部扭转
        theta = alpha_rad + tw               # 总旋转角 = 迎角 + 扭转
        prof = _transform_airfoil_profile(
            coords_2d, chord=c_y, sweep_dx=dx,
            y_span=y_s, theta_rad=theta, n_pts=n_airfoil_pts,
        )
        all_profiles.append(prof)

    # 缝合：相邻站之间的三角面片
    n_pts = n_airfoil_pts
    all_verts = np.vstack(all_profiles)  # shape ( (N+1)*n_pts, 3 )
    n_faces = N * n_pts * 2  # 每对相邻站间 n_pts 个四边形 = 2n_pts 个三角形
    faces = np.zeros((n_faces, 4), dtype=int)

    for j in range(N):  # 展向站对 (j, j+1)
        offset = j * n_pts
        for i in range(n_pts):
            i_next = (i+1) % n_pts  # 环形闭合
            a = offset + i
            b = offset + i_next
            c = offset + n_pts + i_next
            d = offset + n_pts + i
            # 两个三角形: (a,b,c) 和 (a,c,d)
            faces[2*(j*n_pts + i)]     = [3, a, b, c]
            faces[2*(j*n_pts + i) + 1] = [3, a, c, d]

    mesh = pv.PolyData(all_verts, faces.ravel())
    return mesh


def map_cl_to_solid_mesh(wing_geom, Cl_local, n_airfoil_pts=100):
    """
    将展向 Cl_local 映射到实体机翼表面的每个顶点。

    每个展向面板的 N 个剖面站均匀分配 Cl 值。
    返回 (n_points,) 的 point_data 数组。
    """
    N = wing_geom.n_spanwise
    # Cl_local 是每个面板中心的 Cl（N 个值）
    # 展向有 N+1 个站（面板边界），需要插值
    # 简单做法：面板边界用相邻面板的 Cl 平均值
    Cl_stations = np.zeros(N+1)
    Cl_stations[1:-1] = 0.5*(Cl_local[:-1] + Cl_local[1:])  # 内部边
    Cl_stations[0]  = Cl_local[0]   # 左翼尖
    Cl_stations[-1] = Cl_local[-1]  # 右翼尖
    # 每个站的所有剖面点赋相同 Cl
    return np.repeat(Cl_stations, n_airfoil_pts)


def build_trailing_vortex_lines(wing_geom, Gamma, x_far=50.0):
    """翼尖涡 + 面板间尾随涡示意线。"""
    N = wing_geom.n_spanwise
    xv = wing_geom.panels[0].x_bound
    lines = []
    gamma_max = max(np.max(np.abs(Gamma)), 1e-10)
    for j in range(N):
        p = wing_geom.panels[j]; gn = abs(Gamma[j])/gamma_max
        lines.append((np.array([[xv,p.y_left,0],[x_far,p.y_left,0]]), 1+3*gn))
        if j==N-1:
            lines.append((np.array([[xv,p.y_right,0],[x_far,p.y_right,0]]), 1+3*gn))
    return lines


# ============================================================
# 主绘图函数
# ============================================================

def plot_wing_3d(
    wing_geom,
    result: dict,
    save_path: str = "wing_3d.png",
    interactive: bool = True,
    off_screen: bool | None = None,
    window_size: tuple = (1200, 800),
    show_trailing_vortices: bool = True,
    vortex_far: float = 50.0,
    solid: bool = False,
):
    """
    绘制机翼三维升力分布图。

    参数
    ----
    wing_geom : WingGeometry
    result : dict — 求解结果
    solid : bool — True=实体翼型放样, False=平板中弧面（默认）
    """
    import pyvista as pv

    Cl_local = result["Cl_local"]
    Gamma = result["Gamma"]
    CL = result["CL"]
    alpha = result["alpha"]

    if off_screen is None:
        off_screen = not interactive

    # ---- 构建网格 ----
    if solid:
        n_af_pts = 80
        mesh = build_solid_wing_mesh(wing_geom, alpha_deg=alpha, n_airfoil_pts=n_af_pts)
        point_cl = map_cl_to_solid_mesh(wing_geom, Cl_local, n_airfoil_pts=n_af_pts)
        mesh.point_data["Cl"] = point_cl
        scalar_key = "Cl"
        edge_kw = {}  # solid mesh already shows shape
    else:
        chordwise_pts = 5
        mesh = build_wing_mesh(wing_geom, chordwise_points=chordwise_pts)
        cell_cl = map_cl_to_wing_mesh(wing_geom, Cl_local, chordwise_points=chordwise_pts)
        mesh.cell_data["Cl"] = cell_cl
        scalar_key = "Cl"
        edge_kw = {"show_edges": True, "edge_color": "gray", "line_width": 0.5}

    # ---- Plotter ----
    plotter = pv.Plotter(off_screen=off_screen, window_size=window_size)

    # 色标（统一范围，便于对比）
    cl_max = Cl_local.max() * 1.1
    plotter.add_mesh(
        mesh, scalars=scalar_key, cmap="jet",
        clim=[0, cl_max],
        scalar_bar_args={
            "title": "Cl(y)", "title_font_size": 12, "label_font_size": 10,
            "position_x": 0.88, "position_y": 0.25,
            "width": 0.04, "height": 0.45,
            "n_labels": 5,
        },
        **edge_kw,
    )

    # 尾随涡
    if show_trailing_vortices:
        lines = build_trailing_vortex_lines(wing_geom, Gamma, x_far=vortex_far)
        for pts, w in lines:
            plotter.add_lines(pts, color="orange", width=w)
        Nw = wing_geom.n_spanwise; xv = wing_geom.panels[0].x_bound
        yL = wing_geom.panels[0].y_left; yR = wing_geom.panels[-1].y_right
        plotter.add_lines(np.array([[xv,yL,0],[vortex_far,yL,0]]), color="red", width=3)
        plotter.add_lines(np.array([[xv,yR,0],[vortex_far,yR,0]]), color="red", width=3)

    # 附着涡线
    import pyvista as pv_m
    Nw = wing_geom.n_spanwise; xv = wing_geom.panels[0].x_bound
    y_ed = np.linspace(-wing_geom.span/2, wing_geom.span/2, Nw+1)
    bp = np.column_stack([np.full(Nw+1,xv), y_ed, np.zeros(Nw+1)])
    plotter.add_mesh(pv_m.lines_from_points(bp), color="cyan", line_width=2.5)

    # 文字标注 (English to avoid GBK encoding issues)
    mode_str = "Solid" if solid else "Flat"
    title_str = (
        f"AR={wing_geom.aspect_ratio:.1f}  alpha={alpha:.1f}  CL={CL:.4f}"
        f"  N={wing_geom.n_spanwise}  [{mode_str}]"
    )
    plotter.add_text(title_str, position="upper_left", font_size=10)

    # 相机
    plotter.camera_position = [
        (wing_geom.span*1.5, wing_geom.chord*3, wing_geom.span*1.2),
        (wing_geom.chord/2, 0, 0),
        (0, 0, 1),
    ]
    plotter.show_axes()

    if interactive and not off_screen:
        plotter.show(title=f"AeroTool VLM 3D [{mode_str}]")
    else:
        plotter.screenshot(save_path)
        print(f"[OK] 3D wing ({mode_str}) saved: {save_path}")

    return plotter
