"""
从 UIUC 翼型数据库批量下载 .dat 坐标文件
来源：https://m-selig.ae.illinois.edu/ads/coord_database.html
"""
import urllib.request
import os
import time

import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import AIRFOIL_DIR

# 下载目录
OUT_DIR = AIRFOIL_DIR

# ---- 精选 25 个代表性翼型 ----
AIRFOILS = {
    # ---------- 对称翼型 ----------
    "naca0012": "NACA 0012 — 经典对称翼型，12% 厚度，尾翼/理论分析基准",
    # NACA 0012 用内置的，跳过
    "naca0015": "NACA 0015 — 对称翼型，15% 厚度，结构刚度更好",

    # ---------- 一般用途 / 低中速 ----------
    "clarky":   "Clark Y — 经典低速翼型（1922年），平底易加工，航模最爱",
    "naca2412": "NACA 2412 — 2%弯度/12%厚，Cessna 172 翼根翼型",
    "naca4412": "NACA 4412 — 4%弯度/12%厚，高升力，农用/短距起降飞机",
    "naca6412": "NACA 6412 — 6%弯度/12%厚，更高升力，低速性能好",

    # ---------- 高升力 / 短距起降 ----------
    "naca23012": "NACA 23012 — 5-digit，最大弯度靠后，高Cl_max，经典",
    "naca23015": "NACA 23015 — 同上但15%厚，结构更强",

    # ---------- 层流翼型（低阻） ----------
    "naca63215": "NACA 63-215 — 6-series 层流翼型，低阻斗宽",
    "naca63415": "NACA 63-415 — 同上但4%弯度",
    "naca65215": "NACA 65-215 — 65-series 层流翼型",

    # ---------- 低雷诺数 / 滑翔机 ----------
    "e387":     "Eppler E387 — 低Re滑翔机翼型，DLG/手掷滑翔机常用",
    "e374":     "Eppler E374 — 低Re，自由飞模型常用",
    "e193":     "Eppler E193 — 低Re，中等升力",
    "s1223":    "Selig S1223 — 极高升力低Re翼型，SAE航空设计竞赛常用",
    "sd7032":   "Selig-Donovan SD7032 — 热气流滑翔机，平顶升力曲线",
    "sd7037":   "Selig-Donovan SD7037 — 同系列，略厚",
    "sd7062":   "Selig-Donovan SD7062 — 低Re高升力，无人机常用",

    # ---------- 飞翼 / 反弯翼型 ----------
    "mh32":     "Martin Hepperle MH32 — 飞翼/滑翔机，Cm≈0 反弯设计",
    "mh45":     "Martin Hepperle MH45 — 飞翼用，反弯更大",

    # ---------- 厚翼型 / 结构 ----------
    "naca0024": "NACA 0024 — 对称24%超厚翼型，内翼段/油箱",
    "goe398":   "Göttingen 398 — 德国经典，25%厚，低速高升力",

    # ---------- 特型 ----------
    "naca0006": "NACA 0006 — 6%超薄对称翼型，高速/低阻",
    "naca1408": "NACA 1408 — 1%弯度/8%厚，薄而略有弯度",
    "naca2415": "NACA 2415 — 15%厚度版 2412，结构强度更好",
}

BASE_URL = "https://m-selig.ae.illinois.edu/ads/coord/"

downloaded = []
skipped = []
failed = []

for name, desc in AIRFOILS.items():
    fname = f"{name}.dat"
    fpath = os.path.join(OUT_DIR, fname)

    if os.path.exists(fpath):
        print(f"[SKIP] {fname} — 已存在 ({desc})")
        skipped.append(name)
        continue

    url = BASE_URL + fname
    try:
        print(f"[GET]  {fname} — {desc} ... ", end="", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "AeroTool/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read().decode("utf-8", errors="replace")
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(data)
        n_lines = len([l for l in data.split("\n") if l.strip()])
        print(f"OK ({n_lines} 行)")
        downloaded.append((name, n_lines))
        time.sleep(0.5)  # 礼貌限速
    except Exception as e:
        print(f"FAIL ({e})")
        failed.append((name, str(e)))
        # 即使失败也写入占位（部分服务器会返回 HTML 404 页面）
        continue

print(f"\n=== 下载完成 ===")
print(f"成功：{len(downloaded)}")
for n, c in downloaded:
    print(f"  {n}.dat ({c} 行)")
print(f"跳过（已存在）：{len(skipped)}")
print(f"失败：{len(failed)}")
for n, e in failed:
    print(f"  {n}: {e}")
