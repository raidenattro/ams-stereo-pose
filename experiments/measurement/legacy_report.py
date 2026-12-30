from desktop.ranging import NAMES, export, summary
from desktop.storage import DATA as BASE
from desktop.storage import read

DATA = BASE / "range-data"


def report(folder, positions):
    frozen = read(folder / "frozen.json")
    lines = [
        "# 双目实测记录",
        "",
        f"实验编号 {folder.name}。按放置顺序列出各批次。计划位置仅为现场提示，未量时不计算距离误差。",
        "",
        "参考点为右相机 A 的光心，卷尺用镜头前缘中心近似。量到印刷棋盘中心。未标定前缘偏移。三种方案共用角点和内参，未按位置拟合。",
        "",
        "## 背景检查",
        "",
        f"共 {frozen['matches']} 对，训练内点 {frozen['inliers']} 对，独立验证 {frozen['test']} 对。以下为验证点到极线的距离。",
        "",
        "| 方案 | 中位数 px | P90 px |",
        "|---|---:|---:|",
    ]
    for n, v in zip(NAMES + ["上个场地候选，仅作诊断"], frozen["validation"]):
        lines.append(f"| {n} | {v['med']:.2f} | {v['p90']:.2f} |")
    lines += [
        "",
        "## 按批次统计",
        "",
        "直距、标准差、格边及平均绝对误差单位为 mm。极线及重投影单位为 px。长跨距偏差比较相距至少两格的角点与标称距离，负号表示重建偏小。",
        "",
        "| 计划 m | 卷尺 mm | 方案 | 有效 / 尝试 | 有效率 | 直距均值 | 中位数 | 标准差 | 平均绝对误差 | 相对误差 | 格边 | 长跨距偏差 | 极线 | 重投影 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    batches = [read(p) for p in sorted(folder.glob("run-*.json"))]

    def fmt(v, unit=""):
        return "—" if v is None else f"{v:.2f}" + unit

    notes = []
    for b in batches:
        s = summary(b)
        title = positions.get(b["id"], "待标注")
        title = str(title) + [" 标准", " 增强", " 远距"][s["wide"]]
        notes.append(
            f"- {b['id']}　{title}，{s['reason']}。至少 6 个公共角点 {s['detected']} 对，三案同时有效 {s['paired']} 对。"
        )
        for r in s["results"]:
            row = [title, fmt(s["tape"]), r["name"], f"{r['n']} / {s['total']}", fmt(r["rate"], "%")]
            row += [
                fmt(r.get(k), "%" if k in ("rel", "scale") else "")
                for k in "mean median sd mae rel edge scale epi rms".split()
            ]
            lines.append("| " + " | ".join(row) + " |")
    lines += (
        ["", "## 采集质量", ""]
        + notes
        + [
            "",
            "样本标准差包含手持晃动。低波动不能保证绝对精度。板子未检出或公共角点不足时，不能由此推断人体测距的最远距离。",
        ]
    )
    findings = folder / "findings.md"
    if findings.exists():
        lines[4:4] = [findings.read_text(encoding="utf8"), ""]
    (folder / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    for detail, name in [(True, "frames"), (False, "summary")]:
        (folder / (name + ".csv")).write_bytes(export(batches, detail))


if __name__ == "__main__":
    folder = sorted(DATA.glob("*/frozen.json"))[-1].parent
    positions = folder / "positions.json"
    report(folder, read(positions) if positions.exists() else {})
