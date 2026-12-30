"""Guided hard-board calibration with persistent samples."""

import json
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from core.calibration import COUNT, HOLD, solve
from core.config import load_rig, reference_v1
from desktop.capture import Store, distance, guidance, guide, inspect
from desktop.frames import fetch
from desktop.storage import PDF, WEB, now, read, write


class Session:
    def __init__(self, store):
        self.store = store
        self.rows = store.rows
        self.collect = False
        self.lock = threading.RLock()
        self.reset()
        self.cached = None
        self.last = 0
        self.last_poll = 0
        self.failed = 0
        self.result = None
        self.saved = None
        self.note = ""
        self.show = "等待双目画面"
        if len(self.rows) == COUNT:
            for path in sorted((store.root / "results").glob("*/report.json"), reverse=True):
                result = read(path)
                if result["cal"]["sources"] == [r["id"] for r in self.rows]:
                    self.result = result
                    self.saved = path.parent.name
                    break

    def reset(self):
        self.anchor = None
        self.previous = None
        self.stable = 0
        self.frames = 0

    def compute(self):
        self.collect = False
        self.reset()
        if self.result:
            return
        result = solve(self.rows, reference_v1(), load_rig()["estimated_range_mm"])
        key = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        folder = self.store.root / "results" / key
        folder.mkdir(parents=True)
        result["created"] = now()
        write(folder / "rig-v2.json", result["cal"])
        write(folder / "report.json", result)
        self.result = result
        self.saved = key
        self.note = "已保存 V2 候选，未切换测距或骨骼服务。"

    def process(self, f):
        if f["seq"] == self.last:
            return
        if f["seq"] < self.last or f["seq"] - self.last > 2000000:
            self.reset()
        self.last = f["seq"]
        m, problem = inspect(f)
        self.cached = dict(
            seq=f["seq"],
            delta=f["delta"],
            images=[v["jpeg"] for v in f["views"]],
            ports=[v["port"] for v in f["views"]],
            m=m,
        )
        if len(self.rows) >= COUNT:
            self.show = "已满 30 组，数据已落盘"
            return
        if not problem:
            problem = guidance(m, self.rows)
        if problem:
            self.reset()
            self.show = problem
            return
        if not self.collect:
            self.show = "姿态合适，等待继续采集" if self.rows else "姿态合适，可以开始采集"
            self.reset()
            return
        if f["delta"] > 15:
            self.reset()
            self.show = "双路接收间隔较大，请继续停稳"
            return
        if (
            not self.anchor
            or distance(m, self.anchor[1]) > 6
            or distance(m, self.previous) > 4.6
            or f["seq"] - self.anchor[0] > 1100000
        ):
            self.reset()
            self.anchor = (f["seq"], m)
        self.previous = m
        self.stable = max(0.0, (f["seq"] - self.anchor[0]) / 1e6)
        self.frames += 1
        self.show = "请保持静止 %.1f / 0.4 秒" % min(0.4, self.stable)
        if self.frames >= 3 and self.stable >= 0.4:
            self.store.add(m, f, self.stable)
            self.note = "第 %d 组已保存 · %d 个公共角点" % (len(self.rows), len(m["ids"]))
            self.reset()
            self.show = "请按提示移动到下一姿态"
            if len(self.rows) == COUNT:
                self.collect = False
                self.show = "30 组已保存，请点击计算标定"

    def act(self, action):
        if action == "start":
            if len(self.rows) >= COUNT:
                raise ValueError("已收齐 30 组")
            self.collect = True
            self.note = "自动采集中，换姿态后请停稳约 1 秒"
            self.last_poll = time.monotonic()
            self.reset()
        elif action == "pause":
            self.collect = False
            self.note = "已暂停，样本仍保留"
            self.reset()
        elif action == "undo":
            self.collect = False
            self.store.undo()
            self.result = self.saved = None
            self.note = "已撤销，原文件保留。准备好后请继续采集"
            self.reset()
        elif action == "solve":
            self.compute()
        elif action == "frame":
            t = time.monotonic()
            if self.collect and t - self.last_poll > 12:
                self.collect = False
                self.note = "预览中断，已暂停，请确认设备后继续"
                self.reset()
            self.last_poll = t
            try:
                f = fetch(self.last)
            except (OSError, ValueError) as e:
                self.failed += 1
                self.show = str(e) if isinstance(e, ValueError) else "未连接盒子，请检查网线和 SSH"
                self.cached = None
                self.reset()
                if self.collect and (self.failed >= 3 or "USB" in self.show):
                    self.collect = False
                    self.note = "已暂停，重连后请确认左右顺序再继续"
                return
            self.failed = 0
            if self.last and f["seq"] < self.last and self.collect:
                self.collect = False
                self.note = "设备时钟已重置，请检查设备后继续"
            self.process(f)
        elif action != "status":
            raise ValueError("未知操作")

    def state(self, with_frame=False):
        n = len(self.rows)
        return dict(
            n=n,
            collect=self.collect,
            guide=guide(n + 1),
            hold=HOLD,
            show=self.show,
            note=self.note,
            stable=round(self.stable, 2),
            saved=self.saved,
            ready=bool(self.result),
            samples=[
                dict(
                    slot=r["slot"],
                    centers=r["centers"],
                    n=len(r["ids"]),
                    validation=r["validation"],
                    angles=r["angles"],
                    pitch=r["pitch"],
                )
                for r in self.rows
            ],
            frame=self.cached if with_frame else None,
        )


class Web(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def valid(self):
        return (
            self.headers.get("Host") in ("127.0.0.1:19191", "localhost:19191")
            and self.headers.get("Sec-Fetch-Site") != "cross-site"
        )

    def send(self, data, mime="application/json"):
        try:
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (ConnectionResetError, BrokenPipeError):
            pass

    def do_GET(self):
        if not self.valid():
            return self.send_error(403)
        if self.path == "/":
            return self.send((WEB / "calibration.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/board.pdf":
            return self.send(PDF.read_bytes(), "application/pdf")
        if self.path == "/report.json" and session.result:
            return self.send(json.dumps(session.result, allow_nan=False).encode())
        self.send_error(404)

    def do_POST(self):
        if not self.valid() or self.headers.get("X-AMS") != "calib2":
            return self.send_error(403)
        action = self.path[1:]
        with session.lock:
            err = ""
            try:
                session.act(action)
            except Exception as e:
                session.collect = False
                session.reset()
                traceback.print_exc()
                err = (
                    str(e)
                    if isinstance(e, (ValueError, OSError))
                    else "操作异常，采集已暂停，请检查日志"
                )
            out = session.state(action == "frame")
            out["error"] = err
            data = json.dumps(out, ensure_ascii=False, allow_nan=False).encode("utf8")
        self.send(data)


def serve():
    global session
    with ThreadingHTTPServer(("127.0.0.1", 19191), Web) as server:
        session = Session(Store())
        print("http://127.0.0.1:19191/", len(session.rows), flush=True)
        server.serve_forever()
