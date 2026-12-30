import argparse
import csv
from pathlib import Path

import numpy as np

import core.geometry as g
from desktop.storage import read


def compare(p):
    a = read(p[-1] / "setup.json")["intrinsics"]
    c = read(p[-1] / "candidate.json")
    K = [np.array(a[k]) for k in ("K1", "D1", "K2", "D2")]
    R, T = [np.array(c[k]) for k in ("R", "T")]
    with (p[-1] / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.writer(h)
        w.writerow(
            "估放位置_cm 卷尺实测_mm 识别模式 总帧对 普通有效 本模式有效 平均直距_mm 直距中位数_mm 直距标准差_mm 平均Z_mm 平均公共角点数 平均相邻格距_mm 帧间格距标准差_mm 跨格横向每格均值_mm 跨格纵向每格均值_mm 跨格相对粗测纸张偏差中位数_pct 平均重投影RMS_px 角点至拟合平面RMS中位数_mm".split()
        )
        for d in p:
            plain = [read(f) for f in sorted(d.glob("[0-9]*/data.json"))]
            for mode in ("enhanced", "small"):
                if not (d / mode / "stats.json").exists():
                    continue
                q = d / mode
                sx = read(q / "stats.json")
                s = sx["metric_summary"]
                if len(plain) != sx["attempts"]:
                    raise ValueError(f"回放数量与原始记录不符 {q}")
                if not all(
                    read(q / n) == read(p[0] / n) == read(d / n)
                    for n in ("setup.json", "candidate.json")
                ):
                    raise ValueError("不能混合不同的实验参数")
                rms = []
                for orig, f in zip(plain, sorted(q.glob("[0-9]*/data.json"))):
                    data = read(f)
                    if orig["seq"] != data["seq"]:
                        raise ValueError("帧序号不匹配")
                    if not data["measurement"]:
                        continue
                    xy = [np.array([pts[str(i)] for i in data["ids"]], float) for pts in data["points"]]
                    xyz = g.triangulate(*g.normalized(*xy, *K), R, T) * 1000
                    rms.append(
                        np.linalg.svd(xyz - xyz.mean(0), compute_uv=False)[-1] / np.sqrt(len(xyz))
                    )
                if len(rms) != sx["valid"]:
                    raise ValueError("有效记录数量不匹配")
                vals = (
                    [
                        d.name.split("cm")[0],
                        None,
                        "小标记" if mode == "small" else "多尺度增强",
                        len(plain),
                        sum(bool(f["measurement"]) for f in plain),
                        sx["valid"],
                    ]
                    + [
                        round(s[k][m], 4)
                        for k, m in (
                            v.split("/")
                            for v in "dist/mean dist/median dist/sd z/mean common/mean edge/mean edge/sd h_long_mm/mean v_long_mm/mean long_diff_pct/median rms/mean".split()
                        )
                    ]
                    + [round(float(np.median(rms)), 3)]
                )
                w.writerow(vals)
                print(vals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folders", type=Path, nargs="+")
    compare(cli.parse_args().folders)
