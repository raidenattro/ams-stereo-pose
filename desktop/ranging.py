"""Local measurement experiment. One producer, shared frames for all solutions."""

import csv
import io
import json
import threading
import time
import traceback
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from core import board
from core.board import multiscale
from core.config import load_rig, reference_v1
from core.geometry import params
from core.measurement import measure
from desktop.frames import fetch
from desktop.storage import DATA, WEB, read, write

NAMES = ["原始标定", "仅改基线", "背景校正"]
FIELDS = "x y z dist edge span ref scale disparity epi rms vertical".split()
TARGET = 30


def stamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def analyze(f, params, wide=False):
    detector = (lambda jpeg: multiscale(jpeg, small=wide == 2)) if wide else board.detect
    pts = [detector(v["jpeg"]) for v in f["views"]]
    ids = sorted(pts[0].keys() & pts[1].keys())
    xy = [np.array([p[i] for i in ids], float).reshape(-1, 2) for p in pts]
    data = [measure(np.array(ids, int), *xy, *model) for model in params]
    return dict(
        seq=f["seq"],
        delta=f["delta"],
        wide=wide,
        ids=ids,
        xy=[a.tolist() for a in xy],
        counts=[len(p) for p in pts],
        data=data,
    )


def summary(batch):
    attempts = batch["frames"]
    names = batch.get("names", NAMES)
    total = len(attempts)

    def describe(i):
        valid = [a["data"][i] for a in attempts if a["data"][i] is not None]
        out = dict(name=names[i], n=len(valid), rate=100 * len(valid) / max(1, total))
        if not valid:
            return out
        distances = np.array([d["dist"] for d in valid])
        tape = batch["tape"]
        out.update(
            mean=distances.mean(),
            median=np.median(distances),
            sd=distances.std(ddof=1) if len(valid) > 1 else None,
            bias=distances.mean() - tape if tape else None,
            mae=np.mean(abs(distances - tape)) if tape else None,
            rel=np.mean(abs(distances - tape)) / tape * 100 if tape else None,
            edgeErr=np.mean([abs(d["edge"] - 36) for d in valid]),
            sizeErr=np.mean([abs(d["scale"]) for d in valid]),
        )
        for key in ["edge", "scale", "epi", "rms", "z", "disparity"]:
            out[key] = np.mean([d[key] for d in valid])
        if "vertical" in valid[0]:
            out["vertical"] = np.mean([d["vertical"] for d in valid])
        return out

    paired = sum(all(a["data"]) for a in attempts)
    return dict(
        id=batch["id"],
        tape=batch["tape"],
        reason=batch["reason"],
        total=total,
        wide=batch.get("wide", False),
        paired=paired,
        detected=sum(len(a["ids"]) >= 6 for a in attempts),
        results=[describe(i) for i in range(len(names))],
    )


def export(batches, detail):
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    prefix = ["实验", "批次", "卷尺直距_mm", "状态", "识别", "方案"]
    keys = "n rate mean median bias mae rel sd edge edgeErr scale sizeErr epi rms z disparity vertical".split()
    if detail:
        w.writerow(
            prefix
            + [
                "帧号",
                "接收差_ms",
                "公共角点",
                "有效",
                "X_mm",
                "Y_mm",
                "Z_mm",
                "直距_mm",
                "格边_mm",
                "最远角点距_mm",
                "最远标称_mm",
                "长跨距偏差_%",
                "校正视差_px",
                "极线_px",
                "重投影RMS_px",
                "垂直视差_px",
            ]
        )
    else:
        w.writerow(
            prefix
            + [
                "尝试帧数",
                "至少6个公共点",
                "全部同时有效",
                "有效数",
                "有效率_%",
                "均距_mm",
                "中位_mm",
                "平均偏差_mm",
                "平均绝对误差_mm",
                "平均绝对相对误差_%",
                "样本标准差_mm",
                "格边_mm",
                "格边平均绝对误差_mm",
                "长跨距偏差_%",
                "长跨距绝对偏差_%",
                "极线_px",
                "重投影RMS_px",
                "平均Z_mm",
                "校正视差_px",
                "垂直视差_px",
            ]
        )
    for b in batches:
        s = summary(b)
        for i, r in enumerate(s["results"]):
            row = [
                b["experiment"],
                b["id"],
                b["tape"],
                b["reason"],
                ["标准", "增强", "远距"][s["wide"]],
                r["name"],
            ]
            if detail:
                for a in b["frames"]:
                    d = a["data"][i]
                    w.writerow(
                        row
                        + [a["seq"], a["delta"], len(a["ids"]), int(bool(d))]
                        + [(d or {}).get(k) for k in FIELDS]
                    )
            else:
                w.writerow(row + [s["total"], s["detected"], s["paired"]] + [r.get(k) for k in keys])
    return buf.getvalue().encode("utf-8-sig")


class Lab:
    def __init__(self, folder):
        self.folder = folder
        frozen = read(folder / "frozen.json")
        if "original" in frozen and frozen["original"] != reference_v1():
            raise ValueError("标定文件不一致")
        self.names = frozen.get("names", NAMES)
        if "versions" in frozen:
            self.params = [
                tuple(np.array(v[k]) for k in ("R", "T", "K1", "D1", "K2", "D2"))
                for v in frozen["versions"]
            ]
            self.info = frozen["info"]
        else:
            # Reproduce three-way V1 runs using their own stored calibration.
            k, d, l, e, r, t = params(frozen["original"])
            scaled = t * 0.1035 / np.linalg.norm(t)
            self.params = [
                (rot, trans, k, d, l, e)
                for rot, trans in [(r, t), (r, scaled), (np.array(frozen["R"]), np.array(frozen["T"]))]
            ]
            self.info = {k: frozen[k] for k in ["matches", "inliers", "test", "spread", "validation"]}
        self.done = [read(p) for p in sorted(folder.glob("run-*.json"))]
        self.history = [summary(b) for b in self.done]
        self.lock = threading.RLock()
        self.batch = None
        self.frame = {}
        self.wide = False
        self.error = "等待画面"
        self.last = 0
        self.updated = 0
        self.recent = deque(maxlen=30)
        self.active = 0

    def start(self, tape):
        if self.batch:
            raise ValueError("正在采集")
        if tape == 0:
            tape = None
        if tape is not None and not 100 <= tape <= 20000:
            raise ValueError("请填写实际直距，单位为毫米")
        if time.monotonic() - self.updated > 3:
            raise ValueError("等待双路画面恢复")
        self.batch = dict(
            experiment=self.folder.name,
            id=stamp(),
            tape=tape,
            frames=[],
            names=self.names,
            wide=self.wide,
            reason="采集中",
        )
        self.began = time.monotonic()
        self.count = 0

    def finish(self, reason):
        if not self.batch:
            return
        b = self.batch
        b["reason"] = reason
        file = self.folder / ("run-" + b["id"] + ".json")
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(b, ensure_ascii=False, allow_nan=False), encoding="utf8")
        tmp.replace(file)
        self.done.append(b)
        self.history.append(summary(b))
        self.batch = None

    def accept(self, a, images):
        if a["seq"] == self.last:
            return
        self.last = a["seq"]
        self.updated = time.monotonic()
        self.error = ""
        if self.batch and self.updated > self.began + 1:
            self.batch["frames"].append(a)
            self.count += int(all(a["data"]))
            if self.count >= TARGET:
                self.finish("完成")
            elif len(self.batch["frames"]) >= 150:
                self.finish("有效帧不足")
        if not all(a["data"]):
            self.recent.clear()
        else:
            self.recent.append([d["dist"] for d in a["data"]])
        self.frame = dict(**a, images=images, series=list(self.recent))

    def run(self):
        while True:
            with self.lock:
                if self.batch and time.monotonic() - self.began > 45:
                    self.finish("超时")
                idle = not self.batch and time.monotonic() - self.active > 15
            if idle:
                time.sleep(0.2)
                continue
            try:
                f = fetch(self.last)
                a = analyze(f, self.params, self.wide)
                with self.lock:
                    if self.wide != a["wide"]:
                        continue
                    self.accept(a, [v["jpeg"] for v in f["views"]])
                time.sleep(0.055)
            except Exception as exc:
                if not isinstance(exc, (ValueError, OSError)):
                    traceback.print_exc()
                with self.lock:
                    self.error = (
                        str(exc) if isinstance(exc, ValueError) else "双路未连接，请启动 preview.cmd"
                    )
                    if time.monotonic() - self.updated > 3:
                        self.recent.clear()
                time.sleep(0.35)

    def state(self, last, images):
        self.active = time.monotonic()
        info = dict(
            experiment=self.folder.name,
            info=self.info,
            error=self.error,
            history=self.history,
            wide=self.wide,
            running=dict(tape=self.batch["tape"], n=self.count, total=len(self.batch["frames"]))
            if self.batch
            else None,
        )
        if not self.error and self.frame:
            info["frame"] = dict(self.frame)
            if not images or self.last == last:
                info["frame"].pop("images", None)
        return info


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def valid(self):
        return (
            self.headers.get("Host")
            in ("127.0.0.1:" + str(self.server.server_port), "localhost:" + str(self.server.server_port))
            and self.headers.get("Sec-Fetch-Site") != "cross-site"
        )

    def send(self, data, mime, name=None):
        try:
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Length", str(len(data)))
            if name:
                self.send_header("Content-Disposition", "attachment; filename=" + name)
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if not self.valid():
            return self.send_error(403)
        if self.path == "/":
            return self.send((WEB / "range.html").read_bytes(), "text/html")
        if self.path in ["/summary.csv", "/frames.csv"]:
            with lab.lock:
                batches = list(lab.done)
            return self.send(
                export(batches, self.path == "/frames.csv"),
                "text/csv",
                lab.folder.name + "-" + self.path[1:],
            )
        self.send_error(404)

    def do_POST(self):
        if not self.valid() or self.headers.get("X-Range") != "1":
            return self.send_error(403)
        try:
            with lab.lock:
                if self.path == "/start":
                    lab.start(float(self.headers.get("X-Tape", "0")))
                elif self.path == "/stop":
                    lab.finish("手动结束")
                elif self.path in ("/wide", "/normal", "/small"):
                    if lab.batch:
                        raise ValueError("请在两批采集之间切换识别方式")
                    lab.wide = ["/normal", "/wide", "/small"].index(self.path)
                    lab.frame = {}
                    lab.recent.clear()
                    lab.error = "正在切换"
                elif self.path not in ("/state", "/frame"):
                    return self.send_error(404)
                out = lab.state(int(self.headers.get("X-Last", "0")), self.path == "/frame")
        except ValueError as e:
            out = dict(message=str(e))
        self.send(json.dumps(out, allow_nan=False, ensure_ascii=False).encode(), "application/json")


def active_folder(directory=DATA / "measurements"):
    """Use a separate directory per fixed profile. Never append to an older setup."""
    import hashlib

    rig = load_rig(size=board.WH)
    name = f"{rig['version']} + {rig['method']} · {rig['baseline_mm']} mm"
    frozen = dict(versions=[rig], names=[name], info=dict(names=[name], fixed=True))
    digest = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()[:16]
    folder = directory / digest
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "frozen.json"
    if not path.exists():
        write(path, frozen)
    if read(path) != frozen:
        raise ValueError("冻结参数不一致，禁止混合测量")
    return folder


def serve(folder=None, port=19190):
    global lab
    lab = Lab(folder or active_folder())
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as http:
        threading.Thread(target=lab.run, daemon=True).start()
        print(f"http://127.0.0.1:{port}/", lab.folder.name, flush=True)
        http.serve_forever()
