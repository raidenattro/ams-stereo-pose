"""Validate saved measurements and export statistics for raw or replayed pairs."""

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from core import geometry as g
from core import measurement as m
from core.board import detect
from desktop.storage import read


def summarize(out, redetect=False):
    replay = out.name in ("small", "enhanced")
    if replay and redetect:
        raise ValueError("增强回放需要使用对应模式保存的角点")
    images = out.parent if replay else out
    a = read(out / "setup.json")["intrinsics"]
    c = read(out / "candidate.json")
    R, T = [np.array(c[k]) for k in ("R", "T")]
    K = [np.array(a[k]) for k in ("K1", "D1", "K2", "D2")]
    rows = []
    digests = [set(), set()]
    for file in sorted(out.glob("*/data.json")):
        data = read(file)
        if not data["measurement"]:
            continue
        ids = np.array(data["ids"])
        xy = []
        for j, n in enumerate("AB"):
            jpg = (images / file.parent.name / (n + ".jpg")).read_bytes()
            digests[j].add(hashlib.sha256(jpg).hexdigest())
            pts = (
                detect(base64.b64encode(jpg))
                if redetect
                else {int(k): v for k, v in data["points"][j].items()}
            )
            xy.append(np.array([pts[i] for i in ids], float))
        result = m.measure(ids, *xy, R, T, *K)
        if result is None or any(abs(v - data["measurement"][k]) >= 1e-5 for k, v in result.items()):
            raise ValueError(f"重算结果不一致 {file}")
        xyz = g.triangulate(*g.normalized(*xy, *K), R, T) * 1000
        grid = np.c_[ids % 6, ids // 6]
        i, j = np.triu_indices(len(ids), 1)
        dif = abs(grid[i] - grid[j])
        lengths = np.linalg.norm(xyz[i] - xyz[j], axis=1)

        def pitch(axis, minimum):
            ok = (dif[:, axis] >= minimum) & (dif[:, 1 - axis] == 0)
            return float(np.median(lengths[ok] / dif[ok, axis])) if ok.any() else None

        gridfit = np.c_[grid - [2.5, 1.5], np.ones(len(grid))]
        center = np.linalg.lstsq(gridfit, np.hstack(xy), rcond=None)[0][2]
        ref = np.linalg.norm(dif * [247 / 7, 179 / 5], axis=1)
        long = np.linalg.norm(dif, axis=1) >= 2
        rows.append(
            dict(
                frame=file.parent.name,
                seq=data["seq"],
                received=data["received"],
                delta_ms=data["delta_ms"],
                common=len(ids),
                **result,
                h_mm=pitch(0, 1),
                v_mm=pitch(1, 1),
                h_long_mm=pitch(0, 2),
                v_long_mm=pitch(1, 2),
                long_diff_pct=np.median(lengths[long] / ref[long] - 1) * 100,
                A_u=center[0],
                A_v=center[1],
                B_u=center[2],
                B_v=center[3],
            )
        )
    if not rows:
        raise ValueError("没有有效测量，无法生成统计")
    with (out / "measurements.csv").open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    stats = {}
    print(
        "unique",
        *[len(d) for d in digests],
        len(set(r["seq"] for r in rows)),
        rows[0]["received"],
        rows[-1]["received"],
    )
    for key in list(rows[0])[3:]:
        v = np.array([r[key] for r in rows if r[key] is not None])
        if not len(v):
            continue
        stats[key] = dict(
            zip(
                ("mean", "median", "sd", "min", "max"),
                map(
                    float,
                    [
                        np.mean(v),
                        np.median(v),
                        np.std(v, ddof=1) if len(v) > 1 else np.nan,
                        np.min(v),
                        np.max(v),
                    ],
                ),
            )
        )
        if len(v) == 1:
            stats[key]["sd"] = None
    print("full", sum(r["common"] == 24 for r in rows))
    (out / "stats.json").write_text(
        json.dumps(
            dict(
                valid=len(rows),
                attempts=len(list(out.glob("*/data.json"))),
                tape_mm=None,
                nominal_pitch_mm=36,
                approximate_printed_extent_mm=[247, 179],
                metric_summary=stats,
            ),
            indent=2,
            allow_nan=False,
        )
    )

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--redetect", action="store_true", help="重新识别普通模式原图")
    args = parser.parse_args()
    summarize(args.folder, args.redetect)
