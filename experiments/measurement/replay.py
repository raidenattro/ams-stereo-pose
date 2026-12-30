"""Replay recorded stereo images using their original frozen cameras."""

import argparse
import base64
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np

from core.board import multiscale
from core.geometry import params
from core.measurement import measure
from desktop.storage import read


def evaluate(file, *, out, mode, rig):
    cv.setNumThreads(1)
    *K, R, T = params(rig)
    data = read(file)
    folder = file.parent
    if (out / folder.name / "data.json").exists():
        old = read(out / folder.name / "data.json")
        if old["seq"] != data["seq"]:
            raise ValueError("回放记录不匹配")
        return bool(old["measurement"])
    jpgs = [base64.b64encode((folder / (nm + ".jpg")).read_bytes()) for nm in "AB"]
    if data["ports"] != rig["ports"]:
        raise ValueError("相机顺序不符")
    alt = [multiscale(j, small=mode == "small") for j in jpgs]
    ids = np.array(sorted(alt[0].keys() & alt[1].keys()), int)
    xy = [np.array([pts[i] for i in ids], float) for pts in alt]
    result = measure(ids, *xy, R, T, *K) if len(ids) >= 6 and abs(data["delta_ms"]) <= 15 else None

    dst = out / folder.name
    dst.mkdir(exist_ok=True)
    data.update(points=alt, ids=ids.tolist(), measurement=result)
    (dst / "data.json").write_text(json.dumps(data, allow_nan=False))
    return int(bool(result))


def replay(folder, mode, workers=1):
    if mode not in ("small", "enhanced") or workers < 1:
        raise ValueError("无效回放模式或进程数")
    files = sorted(folder.glob("[0-9]*/data.json"))
    if not files:
        raise ValueError("目录中没有原始双目记录")
    out = folder / mode
    out.mkdir(exist_ok=True)
    for name in ("setup.json", "candidate.json"):
        if (out / name).exists():
            if read(folder / name) != read(out / name):
                raise ValueError("已回放的参数与原始记录不一致")
        else:
            shutil.copy2(folder / name, out / name)
    rig = dict(read(folder / "setup.json")["intrinsics"], **read(folder / "candidate.json"))
    task = partial(evaluate, out=out, mode=mode, rig=rig)
    if workers == 1:
        valid = sum(map(task, files))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            valid = sum(pool.map(task, files))
    print(mode, valid, "/", len(files))
    return valid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mode", choices=("small", "enhanced"), nargs="?", default="enhanced")
    parser.add_argument("--workers", type=int, default=1)
    opts = parser.parse_args()
    replay(opts.folder, opts.mode, opts.workers)
