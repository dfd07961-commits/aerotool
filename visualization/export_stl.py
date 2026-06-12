"""
STL 导出工具
============
从机翼/螺旋桨几何生成水密 STL 文件。
螺旋桨使用 trimesh + manifold3d 做稳健的布尔并/差运算。
"""

import numpy as np
import os


def export_wing_stl(wing_geom, save_path: str, alpha_deg=0.0, n_airfoil_pts=80) -> str:
    """导出三维机翼 STL。"""
    from visualization.plot_wing_3d import build_solid_wing_mesh
    if wing_geom.airfoil is None:
        raise ValueError("需要 wing_geom.airfoil")
    mesh = build_solid_wing_mesh(wing_geom, alpha_deg=alpha_deg, n_airfoil_pts=n_airfoil_pts)
    mesh.save(save_path, binary=True)
    print(f"[OK] Wing STL: {save_path} ({mesh.n_points}v, {mesh.n_cells}t)")
    return save_path


# ============================================================
# 螺旋桨内部构建
# ============================================================

def _blade_profiles(prop_geom, n_airfoil_pts=80):
    """为单个桨叶构建所有径向剖面的三维点（azimuth=0，沿 +x 伸展）。"""
    coords_2d = prop_geom.airfoil.coordinates
    profiles = []
    for elem in prop_geom.elements:
        r, c, beta = elem.r_center, elem.chord, elem.pitch_rad
        M = len(coords_2d)
        idx = np.linspace(0, M-1, n_airfoil_pts).astype(int)
        af = coords_2d[idx].copy()
        af *= c
        half_c = c * 0.5
        chord_y = af[:, 0] - half_c          # LE≈-c/2, TE≈+c/2
        thick_z = af[:, 1]                   # 厚度
        cb, sb = np.cos(beta), np.sin(beta)
        y_rot = chord_y * cb - thick_z * sb  # 切向（绕径向轴旋转后）
        z_rot = chord_y * sb + thick_z * cb  # 轴向
        prof = np.column_stack([np.full(n_airfoil_pts, r), y_rot, z_rot])
        profiles.append(prof)
    return profiles


def _rotate_profiles(profiles, azimuth):
    """绕 z 轴旋转剖面到指定方位角。"""
    cos_a, sin_a = np.cos(azimuth), np.sin(azimuth)
    rotated = []
    for prof in profiles:
        x = prof[:, 0]*cos_a - prof[:, 1]*sin_a
        y = prof[:, 0]*sin_a + prof[:, 1]*cos_a
        z = prof[:, 2]
        rotated.append(np.column_stack([x, y, z]))
    return rotated


def _profiles_to_trimesh(profiles, tip_cap=True, root_cap=False):
    """
    将一叠剖面缝合为 trimesh 网格（封闭管状）。
    可选给尖端/根部加盖。
    """
    import trimesh
    n_pts = len(profiles[0])
    n_stations = len(profiles)
    all_verts = np.vstack(profiles)
    faces = []
    for j in range(n_stations - 1):
        off = j * n_pts
        for i in range(n_pts):
            i2 = (i+1) % n_pts
            faces.append([off+i, off+i2, off+n_pts+i2])
            faces.append([off+i, off+n_pts+i2, off+n_pts+i])
    # 端盖
    if tip_cap:
        tip_center = profiles[-1].mean(axis=0)
        cidx = len(all_verts)
        all_verts = np.vstack([all_verts, tip_center.reshape(1,3)])
        off = (n_stations-1)*n_pts
        for i in range(n_pts):
            i2 = (i+1) % n_pts
            faces.append([off+i, off+i2, cidx])  # 尖端朝外
    if root_cap:
        root_center = profiles[0].mean(axis=0)
        cidx = len(all_verts)
        all_verts = np.vstack([all_verts, root_center.reshape(1,3)])
        off = 0
        for i in range(n_pts):
            i2 = (i+1) % n_pts
            faces.append([off+i2, off+i, cidx])  # 根部朝内
    return trimesh.Trimesh(vertices=all_verts, faces=faces)


def _padded_blade(prop_geom, azimuth, n_airfoil_pts=40):
    """
    构建一个桨叶的 trimesh 网格，根部向轮毂内延伸以保证布尔并集能融合。
    n_airfoil_pts=40 在精度和水密性之间取得最佳平衡。
    """
    profiles = _blade_profiles(prop_geom, n_airfoil_pts=n_airfoil_pts)
    # 根部加两个额外剖面，逐步缩径插入轮毂
    for frac in [0.90, 0.82]:
        root_extra = profiles[0].copy()
        root_extra[:, 0] = prop_geom.hub_radius * frac
        profiles.insert(0, root_extra)
    rotated = _rotate_profiles(profiles, azimuth)
    blade = _profiles_to_trimesh(rotated, tip_cap=True, root_cap=True)
    blade.merge_vertices()
    try:
        blade.fill_holes()
    except Exception:
        pass
    return blade


def build_propeller_mesh(prop_geom, n_airfoil_pts=40,
                         hub_half_height=None, hole_radius=0.0025):
    """
    构建完整螺旋桨水密实体：桨叶 + 轮毂融合 + 中心通孔。

    使用 trimesh + manifold3d 做稳健布尔运算。

    返回 trimesh.Trimesh
    """
    import trimesh

    B = prop_geom.n_blades
    Rh = prop_geom.hub_radius
    if hub_half_height is None:
        hub_half_height = max(prop_geom.chord_root * 0.6, Rh * 0.4)

    # ---- 轮毂 ----
    hub = trimesh.creation.cylinder(radius=Rh, height=2*hub_half_height, sections=64)

    # ---- 桨叶 ----
    for i in range(B):
        az = 2 * np.pi * i / B
        blade = _padded_blade(prop_geom, az, n_airfoil_pts=n_airfoil_pts)
        try:
            hub = hub.union(blade)
        except Exception as e:
            print(f"  [!] blade {i} union failed: {e}")
            # 回退：直接添加顶点/面（不融合但几何相交）
            hub = hub + blade

    # ---- 安装孔 ----
    hole = trimesh.creation.cylinder(
        radius=hole_radius,
        height=2*hub_half_height*1.2,  # 略长确保穿透
        sections=48,
    )
    try:
        hub = hub.difference(hole)
    except Exception as e:
        print(f"  [!] hole difference failed: {e}")

    if not hub.is_watertight:
        print("  [!] Result is NOT watertight — check in viewer")

    return hub


def export_propeller_stl(prop_geom, save_path: str, n_airfoil_pts=40,
                         hub_half_height=None, hole_radius=0.0025) -> str:
    """导出螺旋桨 STL（水密实体：桨叶+轮毂融合+通孔）。"""
    mesh = build_propeller_mesh(prop_geom, n_airfoil_pts=n_airfoil_pts,
                                hub_half_height=hub_half_height,
                                hole_radius=hole_radius)
    mesh.export(save_path)
    print(f"[OK] Propeller STL: {save_path} "
          f"({len(mesh.vertices)}v, {len(mesh.faces)}f, "
          f"watertight={mesh.is_watertight})")
    return save_path
