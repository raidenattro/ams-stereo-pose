"""Static self-contained report for one locked four-way experiment."""

import html

import numpy as np

from desktop import ranging as lab
from desktop.storage import read, save

from .four import ROOT

COLORS = ["#2858ab", "#cf7115", "#057d6b", "#8f46a3"]


def plot(series, title, unit):
    points = [p for s in series for p in s]
    if not points:
        return ""
    xmax = max(1000, max(x for x, y in points)) * 1.08
    ymax = max(1.0, max(y for x, y in points)) * 1.08
    x = lambda a: 60 + 510 * a / xmax
    y = lambda b: 245 - 202 * b / ymax
    svg = [f'<svg viewBox="0 0 600 295"><text x="8" y="19" class="title">{title}（{unit}）</text>']
    for a in np.linspace(0, ymax, 6):
        svg.append(
            f'<path stroke="#dce5ed" d="M60 {y(a)}h510"/><text x="52" y="{y(a) + 4}" text-anchor="end">{a:.1f}</text>'
        )
    for a in np.linspace(0, xmax, 6):
        svg.append(f'<text x="{x(a)}" y="263" text-anchor="middle">{a / 1000:.2f}</text>')
    for c, s in zip(COLORS, series):
        path = " ".join(f"{x(a)},{y(b)}" for a, b in sorted(s))
        svg.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" points="{path}"/>')
        for a, b in s:
            svg.append(
                f'<circle cx="{x(a)}" cy="{y(b)}" r="4" fill="{c}"><title>{a} mm · {b:.3f} {unit}</title></circle>'
            )
    return "".join(svg) + '<text x="315" y="287" text-anchor="middle">卷尺直距（m）</text></svg>'


def build(folder):
    frozen = read(folder / "frozen.json")
    batches = [read(p) for p in sorted(folder.glob("run-*.json"))]
    for detail, name in [(True, "frames"), (False, "summary")]:
        save(folder / (name + ".csv"), lab.export(batches, detail))
    page = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><title>双目测距对照</title>
<style>body{font:15px/1.6 system-ui;color:#1b3447;max-width:1250px;margin:30px auto;padding:0 2%}svg{width:49%;min-width:350px;font-size:12px}.title{font-size:15px;font-weight:bold}b{margin-right:22px}td,th{white-space:nowrap;padding:7px 11px;text-align:right;border-bottom:1px solid #dae5ee}table{border-collapse:collapse;width:100%;font-size:14px}th{background:#f3f7fa}</style>
<h1>同帧双目测距对照</h1>""",
        f"<p>实验 {folder.name}　·　参考相机 A　·　距离和边长均为毫米。相对误差取逐帧绝对误差均值除以卷尺直距。镜头前缘近似光心，未修正起点偏移。</p>",
    ]
    for n, c in zip(frozen["names"], COLORS):
        page.append(f'<b style="color:{c}">● {n}</b>')
    rows = []
    charts = {k: [[] for _ in COLORS] for k in ["mae", "rel", "sd", "sizeErr", "rate"]}
    for b in batches:
        s = lab.summary(b)

        def val(v):
            return "—" if v is None else f"{v:.2f}"

        for i, r in enumerate(s["results"]):
            row = (
                [val(s["tape"]), r["name"], f"{r['n']} / {s['total']}"]
                + [
                    val(r.get(k))
                    for k in [
                        "rate",
                        "mean",
                        "median",
                        "mae",
                        "rel",
                        "sd",
                        "edge",
                        "sizeErr",
                        "vertical",
                        "rms",
                    ]
                ]
                + [s["reason"]]
            )
            rows.append("<tr>" + "".join("<td>" + html.escape(a) + "</td>" for a in row) + "</tr>")
            if not s["tape"]:
                continue
            for k, data in charts.items():
                if r.get(k) is not None and (s["paired"] >= 30 or k == "rate"):
                    data[i].append((s["tape"], r[k]))
    page.append(
        "<p>精度曲线只包含满 30 对且有卷尺读数的批次。有效率保留未满批次。A4 板未检出不能代表双目深度极限。标称 36 mm 用于格边及跨距核验，若按复量 247 × 179 mm 估算，每格横向 35.29 mm，纵向 35.80 mm。</p>"
    )
    for k, title, u in [
        ("mae", "平均绝对误差", "mm"),
        ("rel", "平均绝对相对误差", "%"),
        ("sd", "直距标准差", "mm"),
        ("sizeErr", "长跨距绝对偏差", "%"),
        ("rate", "有效率", "%"),
    ]:
        page.append(plot(charts[k], title, u))
    page.append(
        '<div style="overflow:auto"><table><tr>'
        + "".join(
            "<th>" + s + "</th>"
            for s in "卷尺 方案 有效/尝试 有效率% 平均 中位 MAE 相对误差% 标准差 格边 尺寸偏差% 垂差px 重投影px 状态".split()
        )
        + "</tr>"
        + "".join(rows)
        + "</table></div></html>"
    )
    save(folder / "results.html", "".join(page).encode("utf8"))


if __name__ == "__main__":
    build(sorted(ROOT.glob("*/frozen.json"))[-1].parent)
