"""
补充下载更多 UIUC 翼型 .dat 文件
=================================
目的：在已有的 20 个翼型基础上，将翼型库扩充到更丰富的覆盖范围，
覆盖更多类型（层流翼型、更多 Eppler/Selig/MH 系列、特殊翼型等）。

来源：https://m-selig.ae.illinois.edu/ads/coord_database.html
下载到：D:/AeroTool/data/airfoils/

用法：
    cd D:/AeroTool/data
    python download_airfoils.py
"""

import urllib.request
import os
import time

OUT_DIR = os.path.dirname(os.path.abspath(__file__))  # 同目录
OUT_DIR = os.path.join(OUT_DIR, "airfoils")
os.makedirs(OUT_DIR, exist_ok=True)

BASE_URL = "https://m-selig.ae.illinois.edu/ads/coord/"

# ---- 补充翼型清单（约 25 个） ----
MORE_AIRFOILS = {
    # ---------- 6-series 层流翼型 ----------
    "naca63a212": "NACA 63A212 — 6-series 层流翼型，2%弯度，12%厚",
    "naca64a212": "NACA 64A212 — 改进层流翼型，阻力斗较宽",
    "naca63212":  "NACA 63-212 — 层流，2%弯度（不带A的后缀）",
    "naca63412":  "NACA 63-412 — 层流，4%弯度，更高升力",

    # ---------- 更多 Eppler 系列 ----------
    "e205":  "Eppler E205 — 低Re，约10%厚，通用性好",
    "e212":  "Eppler E212 — 低Re高升力，航模常用",
    "e214":  "Eppler E214 — 自由飞模型，低Re性能好",
    "e423":  "Eppler E423 — 极高升力低Re翼型",

    # ---------- 更多 Selig-Donovan ----------
    "sd7034": "Selig-Donovan SD7034 — 热气流滑翔机，与7032同系列",
    "sd7043": "Selig-Donovan SD7043 — 同系列变体，略厚",
    "sd8020": "Selig-Donovan SD8020 — 低Re无人机翼型",

    # ---------- 更多 MH 系列 ----------
    "mh20":  "Martin Hepperle MH20 — 飞翼反弯设计，Cm≈0",
    "mh60":  "Martin Hepperle MH60 — 后掠飞翼用，较厚",

    # ---------- Göttingen 德国经典 ----------
    "goe417a": "Göttingen 417A — 德国经典低速翼型（Goe398替代）",
    "goe797":  "Göttingen 797 — 厚翼型，高升力",

    # ---------- Wortmann FX 系列 ----------
    "fx63137": "Wortmann FX 63-137 — 高升力低Re，SAE竞赛常用",
    "fx74120": "Wortmann FX 74-120 — 层流滑翔机翼型",

    # ---------- NASA 层流 ----------
    "nlf0414": "NASA NLF(1)-0414 — 自然层流翼型，通用航空",

    # ---------- 特型 ----------
    "naca0008": "NACA 0008 — 8%对称翼型，介于0006和0012之间",
    "naca0010": "NACA 0010 — 10%对称翼型",
    "naca2410": "NACA 2410 — 2412的薄版，10%厚",
    "naca4415": "NACA 4415 — 高升力，15%厚",
    "naca4424": "NACA 4424 — 超高升力+超厚，重载低速",
    "naca6409": "NACA 6409 — 6%弯度/9%厚，高升力薄翼",
    "naca652415":"NACA 65-2415 — 65-series层流，15%厚",
}

# ---- 下载 ----
new_count = 0
skip_count = 0
fail_count = 0

print(f"目标目录: {OUT_DIR}")
print(f"计划下载: {len(MORE_AIRFOILS)} 个翼型")
print()

for name, desc in MORE_AIRFOILS.items():
    fname = f"{name}.dat"
    fpath = os.path.join(OUT_DIR, fname)

    if os.path.exists(fpath):
        print(f"[SKIP] {fname:20s} — 已存在")
        skip_count += 1
        continue

    url = BASE_URL + fname
    try:
        print(f"[GET]  {fname:20s} — {desc} ... ", end="", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "AeroTool/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read().decode("utf-8", errors="replace")
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(data)
        n_lines = len([l for l in data.split("\n") if l.strip()])
        print(f"OK ({n_lines} 行)")
        new_count += 1
        time.sleep(0.5)  # 礼貌限速
    except Exception as e:
        print(f"FAIL — {e}")
        fail_count += 1

# ---- 汇总 ----
existing = len([f for f in os.listdir(OUT_DIR) if f.endswith(".dat")])
print(f"""
=== 下载完成 ===
新下载    : {new_count}
跳过已存在: {skip_count}
失败      : {fail_count}
翼型库总计: {existing} 个 .dat 文件

目录: {OUT_DIR}
""")
