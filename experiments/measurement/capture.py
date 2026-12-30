"""Capture a new fixed-rig experiment. Distance label is not a reference reading."""

import base64
import datetime
import json
import sys
import time

import numpy as np

from core.board import detect
from core.config import load_intrinsics, load_rig
from core.geometry import params
from core.measurement import measure
from desktop.frames import fetch
from desktop.storage import DATA, write


def capture(label):
    a = load_intrinsics()
    rig = load_rig()
    *K, R, T = params(rig)
    out = DATA / "captures" / (str(label) + "cm-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(parents=True)
    print(out, flush=True)
    write(out / "setup.json", dict(intrinsics=a, provisional_midpoint_mm=rig["baseline_mm"]))
    write(out / "candidate.json", {k: rig[k] for k in ("R", "T", "method", "experiment")})
    seen = set()
    last = valid = 0
    end = time.monotonic() + 50
    while valid < 30 and len(seen) < 150 and time.monotonic() < end:
        try:
            f = fetch(last)
        except (ValueError, OSError) as e:
            print(e, flush=True)
            time.sleep(0.12)
            continue
        last = f["seq"]
        if last in seen:
            continue
        seen.add(last)
        folder = out / ("%03d" % len(seen))
        folder.mkdir()
        pts = []
        for nm, v in zip("AB", f["views"]):
            (folder / (nm + ".jpg")).write_bytes(base64.b64decode(v["jpeg"]))
            pts.append(detect(v["jpeg"]))
        ids = np.array(sorted(pts[0].keys() & pts[1].keys()), int)
        xy = [np.array([p[i] for i in ids], float) for p in pts]
        result = measure(ids, *xy, R, T, *K) if len(ids) >= 6 and abs(f["delta"]) <= 15 else None
        if result is not None:
            valid += 1
        data = dict(
            seq=last,
            received=datetime.datetime.now().astimezone().isoformat(),
            delta_ms=f["delta"],
            ports=[v["port"] for v in f["views"]],
            points=pts,
            ids=ids.tolist(),
            measurement=result,
        )
        (folder / "data.json").write_text(json.dumps(data, allow_nan=False))
        if len(seen) % 5 == 0 or len(seen) == 1 or valid == 30:
            print(
                len(seen),
                valid,
                len(ids),
                result and [round(result[k], 3) for k in ("dist", "edge", "vertical", "rms")],
                flush=True,
            )
        time.sleep(0.13)
    print("done", valid, len(seen))


if __name__ == "__main__":
    capture(int(sys.argv[1]))
