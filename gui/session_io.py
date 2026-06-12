"""
AeroTool 工程存档 — 保存/读取翼型分析结果到 JSON。
"""

import json
import numpy as np
import os
from analysis.polar_analysis import PolarAnalysis


def save_session(filepath: str, inputs: dict, polar: PolarAnalysis):
    """将翼型分析的输入参数和结果写入 JSON 文件。"""
    data = {
        "format_version": 1,
        "type": "airfoil_polar",
        "inputs": inputs,
        "results": {
            "alpha": polar.alpha.tolist(),
            "CL": polar.CL.tolist(),
            "CD": polar.CD.tolist(),
            "CM": polar.CM.tolist(),
            "LD_ratio": polar.LD_ratio.tolist(),
            "confidence": polar.confidence.tolist(),
            "best_LD": polar.best_LD,
            "best_LD_alpha": polar.best_LD_alpha,
            "best_LD_CL": polar.best_LD_CL,
            "zero_lift_alpha": polar.zero_lift_alpha,
            "stall_alpha": polar.stall_alpha,
            "lift_slope": polar.lift_slope,
            "linear_range": list(polar.linear_range),
            "metadata": polar.metadata,
        },
    }
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_session(filepath: str) -> tuple[dict, PolarAnalysis]:
    """从 JSON 文件读取，校验，返回 (inputs, PolarAnalysis)。"""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if data.get("format_version") != 1:
        raise ValueError(f"Unsupported format_version: {data.get('format_version')}")
    if data.get("type") != "airfoil_polar":
        raise ValueError(f"Unknown session type: {data.get('type')}")

    inputs = data["inputs"]
    r = data["results"]

    polar = PolarAnalysis(
        alpha=np.array(r["alpha"]),
        CL=np.array(r["CL"]),
        CD=np.array(r["CD"]),
        CM=np.array(r["CM"]),
        LD_ratio=np.array(r["LD_ratio"]),
        confidence=np.array(r["confidence"]),
        best_LD=float(r["best_LD"]),
        best_LD_alpha=float(r["best_LD_alpha"]),
        best_LD_CL=float(r["best_LD_CL"]),
        zero_lift_alpha=float(r["zero_lift_alpha"]),
        stall_alpha=float(r["stall_alpha"]),
        lift_slope=float(r["lift_slope"]),
        linear_range=tuple(r["linear_range"]),
        metadata=r.get("metadata", {}),
    )
    return inputs, polar
