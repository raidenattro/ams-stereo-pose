"""Historical V1 three-profile experiment."""

import json
import sys
import time
from datetime import datetime

from core.config import reference_v1
from core.correction import correspond, estimate
from core.geometry import params
from desktop.frames import fetch
from desktop.ranging import serve
from desktop.storage import DATA as BASE

DATA = BASE / "range-data"


def freeze():
    frames = []
    deadline = time.monotonic() + 18
    while len(frames) < 8:
        try:
            f = fetch(frames[-1]["seq"] if frames else 0)
        except ValueError:
            if time.monotonic() > deadline:
                raise
            continue
        frames.append(f)
        time.sleep(0.14)
    reference = reference_v1()
    k, d, l, e, r, t = params(reference)
    result = estimate(*correspond(frames), (k, d, l, e), r, t, 0.1035)
    result.update(original=reference, seq=[f["seq"] for f in frames])
    print(
        {
            k: v
            for k, v in result.items()
            if k not in ("xy", "training", "inlierMask", "original", "prior")
        }
    )
    v = result["validation"][2]
    if v["positive"] < 0.80 or v["med"] > 2 or result["spread"] > 0.5:
        raise ValueError("背景约束不稳定，增加近处和远处纹理后重新估计")
    name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder = DATA / name
    folder.mkdir(parents=True)
    with (folder / "frozen.json").open("x", encoding="utf8") as file:
        json.dump(result, file, allow_nan=False)
    print(name)
    return name


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        freeze()
    else:
        serve(sorted(DATA.glob("*/frozen.json"))[-1].parent, 19193)
