"""Explicit camera profile loading. No hardware or historical data is needed."""

import json
from pathlib import Path

import numpy as np

CONFIG = Path(__file__).resolve().parents[1] / "config"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_intrinsics(ports=None, size=None, directory=CONFIG):
    profile = read(directory / "intrinsics.json")
    if ports is not None and list(ports) != profile["ports"]:
        raise ValueError("左右相机接口顺序不符")
    if size is not None and list(size) != profile["size"]:
        raise ValueError("画面尺寸与选定内参不符")
    for name in ("K1", "K2"):
        k = np.asarray(profile[name], float)
        if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("无效相机矩阵")
    for name in ("D1", "D2"):
        d = np.asarray(profile[name], float)
        if d.size != 5 or not np.isfinite(d).all():
            raise ValueError("无效畸变参数")
    return profile


def load_rig(ports=None, size=None, directory=CONFIG):
    intrinsics = load_intrinsics(ports, size, directory)
    ext = read(directory / "extrinsics.json")
    if (
        ext["intrinsics_source"] != intrinsics["source"]
        or ext["units"] != "m"
        or ext["reference"] != "A"
    ):
        raise ValueError("内外参来源、单位或参考相机不一致")
    r, t = np.asarray(ext["R"], float), np.asarray(ext["T"], float)
    if (
        r.shape != (3, 3)
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(r), 1)
    ):
        raise ValueError("无效旋转矩阵")
    if (
        t.shape != (3, 1)
        or ext["baseline_mm"] <= 0
        or not np.isclose(np.linalg.norm(t) * 1000, ext["baseline_mm"])
    ):
        raise ValueError("平移向量与基线不符")
    return dict(intrinsics, **ext)


def reference_v1():
    """Frozen reference for calibration comparisons only."""
    return read(CONFIG / "reference-v1.json")
