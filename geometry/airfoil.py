"""
翼型几何定义
============
定义 AirfoilGeometry 数据结构，以及多种加载方式。
这是整个工具链的数据入口——所有层都通过 AirfoilGeometry 来理解翼型。

数据结构设计原则：
  翼型在几何层统一表示为 (N, 2) 的坐标数组（Selig 格式）+
  一个名称字符串。下游求解器不需要知道坐标是怎么来的。
"""

from dataclasses import dataclass, field
import numpy as np
import os


@dataclass
class AirfoilGeometry:
    """
    翼型几何的统一数据结构。

    Attributes
    ----------
    name : str
        翼型名称，如 "NACA 0012"、"e387" 等。
    coordinates : np.ndarray, shape (N, 2)
        翼型表面坐标点，Selig 格式：
        - 从上表面后缘开始，沿逆时针方向绕到前缘，再沿下表面回到后缘
        - x 坐标：0(后缘) → 1(前缘) → 0(后缘)
        - y 坐标：上表面为正，下表面为负
        - 无量纲化到弦长 c（即 x ∈ [0, 1]）
    raw_data : dict
        附加元数据（如原始 NACA code、.dat 文件来源等），方便溯源。
    """
    name: str
    coordinates: np.ndarray  # (N, 2)
    raw_data: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return (f"AirfoilGeometry(name='{self.name}', "
                f"n_points={self.coordinates.shape[0]})")

    @property
    def n_points(self) -> int:
        """翼型坐标点总数。"""
        return self.coordinates.shape[0]

    @property
    def upper_surface(self) -> np.ndarray:
        """
        提取上表面坐标（后缘 → 前缘，x 递增方向）。
        返回 shape (M, 2) 的数组。
        """
        # 找到前缘（x 最大值）的位置
        le_idx = np.argmax(self.coordinates[:, 0])
        return self.coordinates[:le_idx + 1]

    @property
    def lower_surface(self) -> np.ndarray:
        """
        提取下表面坐标（前缘 → 后缘，x 递减方向）。
        返回 shape (M, 2) 的数组。
        """
        le_idx = np.argmax(self.coordinates[:, 0])
        return self.coordinates[le_idx:]

    @property
    def max_thickness(self) -> float:
        """最大相对厚度（无量纲，弦长=1）。"""
        upper = self.upper_surface
        lower = self.lower_surface
        # 用插值近似：上下表面在相同 x 处的 y 差
        # 简化处理：取坐标中 max(y_upper - y_lower) 的近似
        return float(np.max(self.coordinates[:, 1]) - np.min(self.coordinates[:, 1]))

    @property
    def max_camber(self) -> float:
        """最大相对弯度（无量纲）。对称翼型 ≈ 0。"""
        return float((np.max(self.coordinates[:, 1]) + np.min(self.coordinates[:, 1])) / 2)


# ============================================================
# 翼型加载函数
# ============================================================

def naca_airfoil(code: str, n_points_per_side: int = 100) -> AirfoilGeometry:
    """
    从 NACA 代码生成翼型几何。

    参数
    ----
    code : str
        NACA 翼型代码，如 "0012", "2412", "23012"。
        支持 NACA 4-digit 和 5-digit 系列。
    n_points_per_side : int
        翼型每侧（上/下表面）的离散点数。总数约 2×n_points。

    返回
    ----
    AirfoilGeometry

    NACA 4-digit 解读（以 NACA 2412 为例）：
      - 第一位(2)：最大弯度 = 弦长的 2%
      - 第二位(4)：最大弯度位置 = 弦长的 40%
      - 后两位(12)：最大厚度 = 弦长的 12%

    NACA 0012 解读：
      - 最大弯度 0%、最大弯度位置 0%、最大厚度 12%
      → 完全对称的翼型，上下表面镜像。
    """
    import aerosandbox as asb

    asb_airfoil = asb.Airfoil(f"naca{code}")
    # 重布点使点分布更均匀，有助于后续求解器收敛
    asb_airfoil = asb_airfoil.repanel(n_points_per_side=n_points_per_side)

    return AirfoilGeometry(
        name=f"NACA {code}",
        coordinates=asb_airfoil.coordinates.copy(),
        raw_data={"naca_code": code, "n_points_per_side": n_points_per_side}
    )


def dat_airfoil(filepath: str) -> AirfoilGeometry:
    """
    从 Selig 格式的 .dat 文件读取翼型坐标。

    .dat 文件格式（Selig 格式）：
      - 第一行通常是翼型名称（可选）
      - 后续每行：x  y
      - 从上表面后缘开始，逆时针绕到前缘，再沿下表面回到后缘
      - x 和 y 无量纲化到弦长

    参数
    ----
    filepath : str
        .dat 文件的路径。

    返回
    ----
    AirfoilGeometry

    示例文件内容：
        NACA 0012
        1.000000  0.000000
        0.995184  0.000589
        0.980785  0.002362
        ...
        0.980785 -0.002362
        0.995184 -0.000589
        1.000000  0.000000
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"翼型文件不存在: {filepath}")

    # 读取文件，跳过可能的标题行
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()

    # 去掉空行和首尾空白
    lines = [l.strip() for l in lines if l.strip()]

    data_lines = []
    name = os.path.splitext(os.path.basename(filepath))[0]
    first_text_line_used = False

    for line in lines:
        # 尝试解析为两个浮点数
        parts = line.split()
        if len(parts) >= 2:
            try:
                x, y = float(parts[0]), float(parts[1])
                # 过滤明显不合理的坐标（如 Clark Y 的 "61.0 61.0" 注释行）
                # 无量纲翼型的 x ∈ [0, 1]，若 x > 3 则大概率不是真实坐标
                if abs(x) > 3.0:
                    continue
                data_lines.append([x, y])
            except ValueError:
                # 如果还没读到任何坐标，第一行非数字文本当作翼型名称
                if len(data_lines) == 0 and not first_text_line_used:
                    name = line.strip()
                    first_text_line_used = True
                continue
        else:
            # 单数字或空行 — 如果还没坐标数据，可能是名称
            if len(data_lines) == 0 and len(parts) == 1 and not first_text_line_used:
                try:
                    float(parts[0])
                except ValueError:
                    name = line.strip()
                    first_text_line_used = True

    coordinates = np.array(data_lines)

    # 自动归一化：如果 x 坐标范围明显偏离 [0, 1]，缩放到弦长=1
    if len(coordinates) > 0:
        x_max = coordinates[:, 0].max()
        if x_max > 2.0:
            coordinates = coordinates / x_max

    # 自动检测定向：有些 .dat 坐标方向非标准（上下颠倒或从 LE 开始）。
    # 用 NeuralFoil small 模型在 α=4° 快速检测：比较原始和翻转 y 的 Cl，
    # 选 Cl 更大的方向（正确的定向会在正迎角下产生正升力）。
    if len(coordinates) > 10:
        try:
            import neuralfoil as nf
            coords_flipped = coordinates.copy()
            coords_flipped[:, 1] *= -1
            cl_orig = float(nf.get_aero_from_coordinates(
                coordinates=coordinates, alpha=4.0, Re=500000, model_size="small"
            )["CL"][0])
            cl_flip = float(nf.get_aero_from_coordinates(
                coordinates=coords_flipped, alpha=4.0, Re=500000, model_size="small"
            )["CL"][0])
            if cl_flip > cl_orig:
                coordinates[:, 1] *= -1  # 翻转更优
        except Exception:
            pass

    return AirfoilGeometry(
        name=name,
        coordinates=coordinates,
        raw_data={"filepath": filepath, "source": "dat_file"}
    )


# ============================================================
# 【日后 UIUC 在线数据库加载插入点】
# ============================================================
# 目标：从 UIUC 翼型数据库自动下载翼型坐标
# URL: https://m-selig.ae.illinois.edu/ads/coord_database.html
#
# 实现思路：
#   1. 维护一个翼型名称 → 下载链接的映射表
#   2. 首次请求时下载并缓存到 data/ 目录
#   3. 后续直接从缓存加载
#
# def uiuc_airfoil(name: str, cache_dir: str = "data/") -> AirfoilGeometry:
#     """从 UIUC 数据库在线加载翼型"""
#     cache_path = os.path.join(cache_dir, f"{name}.dat")
#     if not os.path.exists(cache_path):
#         _download_uiuc_airfoil(name, cache_path)
#     return dat_airfoil(cache_path)
#
# def _download_uiuc_airfoil(name: str, save_path: str) -> None:
#     """下载 UIUC 翼型文件到本地缓存"""
#     import urllib.request
#     base_url = "https://m-selig.ae.illinois.edu/ads/coord/"
#     url = f"{base_url}{name}.dat"
#     urllib.request.urlretrieve(url, save_path)


# ============================================================
# 【日后机翼参数化几何插入点】
# ============================================================
# 在此文件同级目录创建 wing.py，定义：
#
# @dataclass
# class WingGeometry:
#     """三维机翼几何"""
#     span: float                    # 翼展 (m)
#     sections: list[WingSection]    # 沿展向的截面列表
#     sweep: float = 0.0             # 后掠角 (deg)
#     dihedral: float = 0.0          # 上反角 (deg)
#     twist_distribution: callable   # 扭转角分布函数
#
# @dataclass
# class WingSection:
#     """机翼截面"""
#     span_location: float           # 展向位置 (m)
#     chord: float                   # 弦长 (m)
#     airfoil: AirfoilGeometry       # 该截面的翼型
#     twist: float = 0.0             # 扭转角 (deg)


# ============================================================
# 【日后螺旋桨参数化几何插入点】
# ============================================================
# 在 geometry/ 目录创建 propeller.py，定义：
#
# @dataclass
# class PropellerGeometry:
#     """螺旋桨几何"""
#     radius: float                  # 桨尖半径 (m)
#     hub_radius: float             # 桨毂半径 (m)
#     n_blades: int                 # 桨叶数
#     sections: list[BladeSection]  # 沿径向的截面列表
#
# @dataclass
# class BladeSection:
#     """桨叶截面"""
#     radial_location: float         # 径向位置 (m)
#     chord: float                   # 弦长 (m)
#     airfoil: AirfoilGeometry       # 该截面的翼型
#     pitch_angle: float            # 桨距角 (deg)
