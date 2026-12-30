"""Generate a human-readable calibration comparison from a frozen report."""

import csv
import io

import numpy as np

from core.geometry import params
from desktop.storage import V2, read, save


def fmt(v, d=3):
    return "—" if v is None else f"{v:.{d}f}"


def export(path):
    raw = read(path / "report.json")
    c = raw["comparison"]
    v1 = c["V1_original"]
    v2 = raw["cal"]
    di = c["delta"]
    md = [
        "# V1 纸张与 V2 硬板双目标定",
        "",
        raw["created"] + "　·　1280 × 720　·　A 右侧参考，B 左侧",
        "",
        "V1 采用原来的 16 组拟合和 4 组验证。V2 采用 24 组拟合，预留第 3、8、12、18、24、29 组验证。基线由外参独立求得。",
        "",
        "| 指标 | V1 | V2 | 变化 |",
        "|---|---:|---:|---:|",
    ]

    def line(name, a, b, d="—"):
        md.append(f"| {name} | {a} | {b} | {d} |")

    for i, s in [(1, "A"), (2, "B")]:
        for j, (label, y, x) in enumerate([("fx", 0, 0), ("fy", 1, 1), ("cx", 0, 2), ("cy", 1, 2)]):
            a, b = [v["K" + str(i)][y][x] for v in (v1, v2)]
            line(
                s + " " + label + " px",
                fmt(a),
                fmt(b),
                fmt((b / a - 1) * 100) + "%" if j < 2 else fmt(b - a) + " px",
            )
        for j, label in enumerate(["k1", "k2", "p1", "p2", "k3"]):
            a, b = [v["D" + str(i)][0][j] for v in (v1, v2)]
            line(s + " " + label, fmt(a, 7), fmt(b, 7), fmt(b - a, 7))
    lengths = [np.linalg.norm(params(v)[5]) * 1000 for v in (v1, v2)]
    line("基线 mm", *(fmt(z) for z in lengths), fmt(lengths[1] - lengths[0]))
    line(
        "与估测范围 "
        + "～".join(map(str, di.get("baseline_range_mm", [103, 104]) or []))
        + " mm 的差 mm",
        *[" ～ ".join(fmt(v) for v in row) for row in di["baseline_vs_ruler_mm"]],
    )
    line("双目 RMS px", fmt(v1["rms"]), fmt(v2["rms"]), fmt(v2["rms"] - v1["rms"]))
    line("原各自验证投影 P95 px", fmt(v1["p95"]), fmt(v2["p95"]), "不同样本")
    md.extend(
        [
            "",
            f"两版相对旋转差 {fmt(di['rotation_deg'])}°。畸变模型均固定 p1、p2、k3 为零。",
            "",
            "## 同一批 6 组留出验证",
            "",
            "| 指标 | V1 | V2 | 变化 |",
            "|---|---:|---:|---:|",
        ]
    )
    for k, name in [
        ("cross_p95_px", "A 到 B 投影 P95 px"),
        ("vertical_median_px", "校正后垂直视差中位 px"),
        ("vertical_p95_px", "校正后垂直视差 P95 px"),
        ("valid_boards", "全角点正深度组数"),
        ("side_mm", "相邻格边 mm"),
        ("size_abs_pct", "长跨距平均绝对偏差 %"),
        ("shape_rms_mm", "三维刚性对齐形状 RMS mm"),
    ]:
        a, b = c["V1"][k], c["V2"][k]
        line(name, fmt(a), fmt(b), fmt(b - a) if a is not None and b is not None else "—")
    md += [
        "",
        "投影检验用相机 A 对标定板的位姿预测 B 图像。三维指标通过双目三角化单独计算。形状 RMS 仅消除平移、旋转，不缩放。尚未测量卷尺距离，不能从这里推断绝对测距精度。",
        "",
        "## 质量检查",
        "",
    ] + ["- " + w for w in raw["warnings"] or ["未触发设定阈值。独立场景测距仍需验证。"]]
    diagnostic = path / "diagnostic-fixed-V1-intrinsics.json"
    if diagnostic.exists():
        z = read(diagnostic)
        val = z["validation"]
        md += [
            "",
            "## 固定 V1 内参的诊断对照",
            "",
            "仅在 24 组硬板训练样本上重新求解双目外参，使用相同的 6 组留出画面。以下数据仅用于定位问题，不计入多距离实验。",
            "",
            f"投影 P95 为 {fmt(val['cross_p95_px'])} px，垂直视差 P95 为 {fmt(val['vertical_p95_px'])} px，长跨距平均绝对偏差为 {fmt(val['size_abs_pct'])}%。",
            "保留原内参并更新外参后，误差已大幅下降。完整 V2 又进一步降低了误差。两次估计的焦距和主点有变化，现有数据无法区分板面变形、采样覆盖差异、设备变化和参数耦合的贡献。",
        ]
    sensitivity = path / "training-sensitivity.json"
    if sensitivity.exists():
        mm = [r["mm"] for r in read(sensitivity)]
        md += [
            "",
            "## 训练样本敏感性",
            "",
            f"每次排除 1 组训练样本后独立标定，24 次求得的基线范围为 {min(mm):.3f}～{max(mm):.3f} mm。这个范围只反映当次样本的敏感性，不能代替物理测量或置信区间。",
        ]
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(
        [
            "编号",
            "用途",
            "标定版本",
            "公共角点数",
            "A RMS px",
            "B RMS px",
            "A到B RMS px",
            "A到B P95 px",
            "垂直P95 px",
            "格边 mm",
            "长跨距偏差 %",
            "三维形状 RMS mm",
            "复核",
            "源目录",
        ]
    )
    for i, key in enumerate(v2["sources"]):
        for v in ("V1", "V2"):
            p = c[v]["views"][i]
            w.writerow(
                [
                    p["slot"],
                    "独立验证" if p["validation"] else "V2 拟合",
                    v,
                    p["n"],
                    *p["mono_rms_px"],
                    p["cross_rms_px"],
                    p["cross_p95_px"],
                    p["vertical_p95_px"],
                    p["side_mm"],
                    p["size_pct"],
                    p["shape_rms_mm"],
                    p["outlier"],
                    key,
                ]
            )
    save(path / "views.csv", buf.getvalue().encode("utf-8-sig"))
    save(path / "comparison.md", ("\n".join(md) + "\n").encode("utf8"))


if __name__ == "__main__":
    folder = sorted((V2 / "results").glob("*/report.json"))[-1].parent
    export(folder)
    print(folder)
