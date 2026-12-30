"""Hardware board capture. Disk is the source of truth, V1 is read only."""

import base64
import hashlib
import uuid
from pathlib import Path

import cv2 as cv
import numpy as np

from core import board as base
from core.board import gray
from core.calibration import BOARD, COUNT, HOLD
from core.config import load_intrinsics
from desktop.storage import V2, now, read, save, write

STAGES = ["正面九宫格", "左右倾斜", "上下倾斜", "改变远近", "组合倾斜"]
CELLS = [(1, 1), (0, 0), (2, 0), (1, 0), (0, 1), (2, 1), (0, 2), (1, 2), (2, 2)]
LABELS = ["中央", "左上", "右上", "上方", "左侧", "右侧", "左下", "下方", "右下"]


# Angles are approximate live cues only. No V1 parameters are used in the fit.
def guide(slot):
    if slot > 30:
        return dict(title="已收齐 30 组", stage=5, hint="计算后将保存独立版本，保留旧参数。")
    n = slot - 1
    if n < 9:
        col, row = CELLS[n]
        return dict(
            stage=0,
            title="正面 · " + LABELS[n],
            hint="保持横向，板面大致平行于相机。把棋盘中心移入提示区域。",
            target=[(col + 0.5) / 3, (row + 0.5) / 3],
        )
    if n < 21:
        stage = 1 if n < 15 else 2
        j = (n - 9) % 6
        axis = stage - 1
        sign = 1 if j % 2 == 0 else -1
        edge = [["左", "右"], ["上", "下"]][axis][j % 2]
        loc = [["中央", "偏上", "偏下"], ["中央", "偏左", "偏右"]][axis][j // 2]
        return dict(
            stage=stage,
            title=loc + " · " + edge + "边靠近镜头",
            hint="将板子" + edge + "边向镜头转约 20°～40°，对边远离。左右以相机画面为准。",
            axis=axis,
            sign=sign,
        )
    if n < 26:
        place = ["中央靠近", "稍远偏左", "较近偏右", "稍远偏右", "较近偏左"][n - 21]
        return dict(
            stage=3,
            title="远近 · " + place,
            hint="让板子在画面中明显变大或变小，可稍带倾角。以能看清棋盘角点为准。",
        )
    corner = ["左上", "右上", "左下", "右下"][n - 26]
    return dict(
        stage=4,
        title="组合 · " + corner + "角靠近镜头",
        hint="同时左右、上下倾斜，让" + corner + "角最近，两方向各约 15°～30°。",
        signs=[[1, 1], [-1, 1], [1, -1], [-1, -1]][n - 26],
    )


def detect(view):
    im = gray(view)
    p, i, markers, _ = base.detector.detectBoard(im)
    pts = {} if i is None else {int(j): v.tolist() for j, v in zip(i.ravel(), p.reshape(-1, 2))}
    return im, pts, len(markers)


def sharpness(im, xy):
    # Local 2-pixel gradient normalized by square contrast, independent of background.
    values = []
    for x, y in np.rint(xy).astype(int):
        if x < 9 or y < 9 or x + 9 >= im.shape[1] or y + 9 >= im.shape[0]:
            continue
        patch = im[y - 8 : y + 9, x - 8 : x + 9].astype(np.float32)
        contrast = float(np.percentile(patch, 95) - np.percentile(patch, 5))
        grad = np.maximum(
            abs(patch[1:-1, 2:] - patch[1:-1, :-2]), abs(patch[2:, 1:-1] - patch[:-2, 1:-1])
        )
        values.append(np.percentile(grad, 95) / max(70, contrast))
    return float(np.median(values)) if values else 0.0


def geometry(ids, xy):
    profile = load_intrinsics()
    k, d = (np.asarray(profile[key], float) for key in ("K1", "D1"))
    ok, rv, t = cv.solvePnP(base.world[ids], xy[0], k, d)
    if not ok:
        raise ValueError("无法估计板面倾角")
    r = cv.Rodrigues(rv)[0]
    angles = np.degrees(np.arctan2(r[2, :2], np.linalg.norm(r[:2, :2], axis=0)))
    if r[1, 1] < 0:
        angles = -angles
    # Board centre and scale from the observed index grid in each image.
    grid = np.array([[j % 6 - 2.5, j // 6 - 1.5, 1] for j in ids])
    fit = np.array([np.linalg.lstsq(grid, p, rcond=None)[0] for p in xy])
    return dict(
        centers=fit[:, 2, :].tolist(),
        pitch=float(np.linalg.norm(fit[:, :2], axis=2).mean()),
        angles=angles.tolist(),
        roll=float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))),
    )


def inspect(f):
    images, points, markers = zip(*(detect(v) for v in f["views"]))
    ids = sorted(points[0].keys() & points[1].keys())
    xy = np.array([[p[i] for i in ids] for p in points], float).reshape(2, -1, 2)
    m = dict(
        ids=ids,
        xy=xy.tolist(),
        counts=[len(p) for p in points],
        markers=list(markers),
        other=[[p[i] for i in p if i not in ids] for p in points],
    )
    if len(ids) < 14:
        return m, "公共角点不足 14 个，请靠近或避免反光"
    if np.ptp(np.array(ids) % 6) < 4 or np.ptp(np.array(ids) // 6) < 2:
        return m, "请让棋盘的四周都进入画面"
    m.update(geometry(ids, xy))
    m["sharp"] = [sharpness(im, p) for im, p in zip(images, xy)]
    if m["pitch"] < 26:
        return m, "棋盘太小，请向镜头靠近"
    if min(m["sharp"]) < 0.30:
        return m, "角点模糊或光照不足，扶稳并调整光线"
    if np.any(xy < 6) or np.any(xy > [1273, 713]):
        return m, "角点太靠近边缘，请往内移一点"
    if abs(m["roll"]) > 55:
        return m, "请横放棋盘，标题朝上"
    return m, ""


def distance(a, b):
    both = sorted(set(a["ids"]) & set(b["ids"]))
    if len(both) < 7:
        return float("inf")

    def pick(row):
        return np.array(row["xy"])[:, [row["ids"].index(k) for k in both]]

    return float(np.percentile(np.linalg.norm(pick(a) - pick(b), axis=2), 85))


def guidance(m, rows):
    g = guide(len(rows) + 1)
    a, b = m["angles"]
    center = np.mean(m["centers"], axis=0) / [1280, 720]
    if g["stage"] == 0:
        if max(abs(a), abs(b)) > 23:
            return "请把板面转回大致正面"
        if max(abs(center - g["target"])) > 0.175:
            return "请移动棋盘到高亮位置，保持两个画面都能看见"
    if g["stage"] in (1, 2):
        if m["angles"][g["axis"]] * g["sign"] < 12:
            return "倾斜方向或角度不足，" + g["title"]
    if g["stage"] == 4:
        if min(np.array([a, b]) * g["signs"]) < 9:
            return "请同时改变左右、上下倾角，" + g["title"]
    if g["stage"] == 3 and rows:
        ratio = m["pitch"] / rows[-1]["pitch"]
        if len(rows) > 21 and (ratio < 1.13 if len(rows) % 2 else ratio > 0.87):
            return "请再靠近一些" if len(rows) % 2 else "请再远一些"
    for row in rows:
        shift = distance(row, m)
        tilt = np.linalg.norm(np.subtract(row["angles"], m["angles"]))
        size = abs(np.log(row["pitch"] / m["pitch"]))
        if shift < 7 or (shift < 27 and tilt < 14 and size < 0.17):
            return "与第 %d 组过于相似，请拉开位置、倾角或距离" % row["slot"]
    return ""


class Store:
    def __init__(self, root=V2):
        self.root = Path(root)
        self.events = self.root / "events"
        self.events.mkdir(parents=True, exist_ok=True)
        self.rows = []
        for file in sorted(self.events.glob("*.json")):
            event = read(file)
            if event["op"] == "undo":
                assert self.rows and self.rows[-1]["id"] == event["id"]
                self.rows.pop()
            else:
                row = read(self.root / "samples" / event["id"] / "sample.json")
                if row["slot"] != len(self.rows) + 1 or event["id"] != row["id"]:
                    raise ValueError("V2 采集日志顺序不一致")
                self.rows.append(row)
        self.index = len(list(self.events.glob("*.json")))
        for row in self.rows:
            for view in row["views"]:
                raw = (self.root / "samples" / row["id"] / view["file"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != view["sha256"]:
                    raise ValueError("图像校验失败")

    def event(self, op, key):
        file = self.events / ("%06d.json" % (self.index + 1))
        if file.exists():
            raise ValueError("已有另一采集进程，请勿同时写入")
        write(file, dict(op=op, id=key, at=now()))
        self.index += 1

    def add(self, m, f, steady):
        slot = len(self.rows) + 1
        if slot > COUNT or [v["port"] for v in f["views"]] != load_intrinsics()["ports"]:
            raise ValueError("槽位或设备顺序无效")
        key = "%02d-" % slot + uuid.uuid4().hex[:12]
        folder = self.root / "samples" / key
        folder.mkdir(parents=True)
        views = []
        for label, v in zip("AB", f["views"]):
            raw = base64.b64decode(v["jpeg"], validate=True)
            name = label + ".jpg"
            save(folder / name, raw)
            views.append(
                dict(
                    file=name,
                    label=label,
                    port=v["port"],
                    fps=v.get("fps"),
                    sha256=hashlib.sha256(raw).hexdigest(),
                )
            )
        row = dict(
            **m,
            slot=slot,
            id=key,
            plan=guide(slot),
            validation=slot in HOLD,
            board=BOARD,
            host_time=now(),
            seq=f["seq"],
            pair_delta_ms=f["delta"],
            views=views,
            steady_s=steady,
            ports=[v["port"] for v in f["views"]],
            opencv=cv.__version__,
            device="AIBOX-1688 / HDR CAMERA-A / 0bda:5180",
            clock="seq is camera A monotonic receive time in us. delta is unsigned, not exposure.",
        )
        write(folder / "sample.json", row)
        self.event("add", key)
        self.rows.append(row)

    def undo(self):
        if not self.rows:
            raise ValueError("没有可撤销的样本")
        self.event("undo", self.rows[-1]["id"])
        self.rows.pop()
