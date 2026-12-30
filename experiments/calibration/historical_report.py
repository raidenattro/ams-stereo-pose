from html import escape

from desktop.storage import V2, read, save


def md(text):
    table = False
    out = []
    for l in text.splitlines() + [""]:
        if l.startswith("|"):
            if "---" in l:
                continue
            tag = "td" if table else "th"
            if not table:
                out.append('<div class="scroll"><table>')
            table = True
            out.append(
                "<tr>"
                + "".join(
                    "<" + tag + ">" + escape(v.strip()) + "</" + tag + ">"
                    for v in l.strip("|").split("|")
                )
                + "</tr>"
            )
            continue
        if table:
            out.append("</table></div>")
            table = False
        if l.startswith("# "):
            out.append("<h2>" + escape(l[2:]) + "</h2>")
        elif l.startswith("## "):
            out.append("<h3>" + escape(l[3:]) + "</h3>")
        elif l:
            out.append("<p>" + escape(l) + "</p>")
    return "".join(out)


def build(folder, scene, output):
    c = read(folder / "report.json")["comparison"]
    content = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AMS · 双目标定报告</title>
<style>*{box-sizing:border-box}body{background:#eff4f6;font:15px/1.7 "Microsoft YaHei",sans-serif;color:#183649;margin:0}main{max-width:1100px;margin:24px auto;padding:0 14px}section,header{background:white;border-radius:16px;margin:14px 0;padding:24px}header{background:#102f42;color:white}h1,h2,h3{margin:0 0 10px;line-height:1.4}h3{margin-top:24px}p{margin:9px 0}header small{color:#83ead5}a{color:inherit}table{width:100%;text-align:right;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{padding:6px 10px;border-bottom:1px solid #dce5ea}td:first-child,th:first-child{text-align:left}th{background:#e9f2f4}.scroll{overflow:auto}.chart{display:grid;grid-template-columns:92px 1fr 65px;align-items:center;gap:3px;font-size:13px}i{height:9px;display:block;border-radius:2px;min-width:1px}b{color:#087c6e}.note{border-left:4px solid #e0a030;padding-left:12px}details{margin-top:20px}summary{cursor:pointer} @media print{body{background:white}main{margin:0}section,header{padding:10px;color:#183649;background:white}tr,.chart,h3{break-inside:avoid}h2,h3{break-after:avoid}} @media(max-width:620px){section,header{padding:14px}body{font-size:14px}}</style><main>
<header><small>AMS　/　AIBOX-1688</small><h1>双目硬板标定报告</h1></header>
<section><h2>独立验证</h2><p>三维形状误差不代表绝对测距精度。</p>
<h3>共同验证的跨镜头投影误差 P95</h3><p>各组单独计算，单位为像素。蓝色 V1，绿色 V2，越短越好。</p>"""
    ]
    both = list(zip(c["V1"]["views"], c["V2"]["views"]))
    maximum = max(a["cross_p95_px"] for a, b in both if a["validation"])
    for a, b in both:
        if not a["validation"]:
            continue
        for v, name, col in [(a, "V1", "#3461af"), (b, "V2", "#078276")]:
            z = v["cross_p95_px"]
            content.append(
                f'<div class="chart"><span>组 {v["slot"]:02d}　{name}</span><i style="width:{z / maximum * 100:.3f}%;background:{col}"></i><span>{z:.3f}</span></div>'
            )
    content += [
        "</section><section>",
        md((folder / "comparison.md").read_text(encoding="utf8")),
        "</section><section>",
        md((scene / "README.md").read_text(encoding="utf8")),
    ]
    content.append("""<h3>复核建议</h3><p>请固定支架，用独立样本验证相机姿态及绝对测距精度。</p></section>
<section><h2>逐组误差检查</h2><p>A、B 为各自单目重投影 RMS，跨镜头列为 A 预测 B 的 RMS，单位为像素。尺寸偏差按标称 36 mm 计算。</p>""")
    rows = ["| 组 | 用途 | 角点 | V2 A | V2 B | V1 跨镜头 | V2 跨镜头 | V2 尺寸偏差 | V2 复核 |"]
    for a, b in both:
        x, y = b["mono_rms_px"]
        rows.append(
            f"| {b['slot']} | {'验证' if b['validation'] else '拟合'} | {b['n']} | {x:.3f} | {y:.3f} | {a['cross_rms_px']:.3f} | {b['cross_rms_px']:.3f} | {b['size_pct']:+.2f}% | {'需复核' if b['outlier'] else '通过'} |"
        )
    content += [md("\n".join(rows)), "</section></main></html>"]
    save(output, "".join(content).encode("utf8"))


if __name__ == "__main__":
    build(
        V2 / "results" / "20261229-151039-150697",
        V2 / "distance" / "20261229-151323-033831",
        V2 / "calibration-report.html",
    )
