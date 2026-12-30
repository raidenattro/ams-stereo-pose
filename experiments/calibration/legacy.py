"""The historical 20-pair calibration and its standalone viewer."""

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2 as cv
import numpy as np

from core.board import WH, detect, world
from core.config import reference_v1
from core.skeleton import reconstruct
from desktop.storage import DATA as STORAGE
from desktop.storage import PDF

DATA = STORAGE / "legacy" / "rig-v5.json"
target = 20
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
lock = threading.Lock()
cv.setNumThreads(3)


def solve(rows, ports):
    if len(rows) < target:
        raise ValueError("样本不足")
    objects = [world[r["ids"]] for r in rows]
    images = [[np.float32(r["xy"][i]) for r in rows] for i in range(2)]
    # Hold back every fifth view to independently check the geometry.
    train = [i for i in range(len(rows)) if i % 5 != 4]
    subset = lambda a: [a[i] for i in train]
    cal = []
    for points in images:
        rms, k, d, rv, _ = cv.calibrateCamera(
            subset(objects),
            subset(points),
            WH,
            None,
            None,
            flags=cv.CALIB_FIX_K3 | cv.CALIB_ZERO_TANGENT_DIST,
        )
        normals = np.array([cv.Rodrigues(r)[0][:, 2] for r in rv])
        centers = np.array([p.mean(axis=0) for p in points])
        if np.ptp(centers[:, 0]) < 340 or np.ptp(centers[:, 1]) < 175:
            raise ValueError("样本集中在画面中央，请补拍左、右、上、下边缘")
        if min(np.ptp(normals[:, :2], axis=0)) < 0.28:
            raise ValueError("倾角变化不足，请补拍向左、右和上下倾斜的板面")
        if not (0.0 <= rms < 1.3 and 200 < k[0, 0] < 3500 and 0.88 < k[0, 0] / k[1, 1] < 1.14):
            raise ValueError("内参不稳定，请检查纸面平整度、焦点和倾角")
        cal.extend([k, d])
    rms, k1, d1, k2, d2, R, T, _, _ = cv.stereoCalibrate(
        subset(objects), *map(subset, images), *cal, WH, flags=cv.CALIB_FIX_INTRINSIC
    )
    base = float(np.linalg.norm(T))
    if not 0.08 < base < 0.28:
        raise ValueError("求得基线超出 V5 支架预期，请检查安装与纸张缩放")
    if not 0 <= rms < 1.6:
        raise ValueError("双目误差过大，请持板静止，确认相机没有移动")
    sol = dict(
        ports=ports,
        size=list(WH),
        K1=k1.tolist(),
        D1=d1.tolist(),
        K2=k2.tolist(),
        D2=d2.tolist(),
        R=R.tolist(),
        T=T.tolist(),
        rms=float(rms),
        mm=round(base * 1000, 1),
    )
    residuals = []
    for i in range(4, len(rows), 5):
        # Predict B from board pose in A alone.
        ok, rv, t = cv.solvePnP(objects[i], images[0][i], k1, d1)
        if not ok:
            raise ValueError("验证样本姿态求解失败")
        out = cv.projectPoints(objects[i], cv.Rodrigues(R @ cv.Rodrigues(rv)[0])[0], R @ t + T, k2, d2)[
            0
        ]
        residuals.extend(np.linalg.norm(out.reshape(-1, 2) - images[1][i], axis=1))
    sol["p95"] = round(float(np.percentile(residuals, 95)), 2)
    if not sol["p95"] < 4:
        raise ValueError("留出样本的投影误差偏大，请检查是否松动或板面弯曲")
    return sol


class Session:
    def __init__(self):
        self.rows = []
        self.ports = None
        self.collect = False
        self.prev = None
        self.cal = json.loads(DATA.read_text(encoding="utf8")) if DATA.exists() else reference_v1()

    def sample(self, draw, ports, seq):
        ids = sorted(draw[0].keys() & draw[1].keys())
        if self.ports and ports != self.ports:
            return "USB 接口发生变化，请清空样本后再开始"
        if len(ids) < 14:
            self.prev = None
            return "共见角点 %d / 24，请让两台相机都看清板面" % len(ids)
        xy = np.array([[v[i] for i in ids] for v in draw])
        if min(np.ptp(a[:, 0]) + np.ptp(a[:, 1]) for a in xy) < 170:
            return "板面太小，请靠近一点"
        if not self.collect:
            return "已识别标定板，点击开始采集"
        old = self.prev
        self.prev = (seq, draw)
        if not old or seq - old[0] < 80000 or seq - old[0] > 1200000:
            return "请保持静止"

        def distance(row):
            common = sorted(set(ids) & set(row[0]) & set(row[1]))
            if len(common) < 6:
                return float("inf")
            return np.mean(
                [np.linalg.norm(np.subtract(draw[j][i], row[j][i])) for j in (0, 1) for i in common]
            )

        if distance(old[1]) > 2.0:
            return "板面移动中，请停稳半秒"
        if any(distance([dict(zip(r["ids"], v)) for v in r["xy"]]) < 24 for r in self.rows):
            return "该位置已采集，请移动或倾斜板面"
        self.ports = ports
        self.rows.append(dict(ids=ids, xy=xy.tolist()))
        if len(self.rows) >= target:
            self.collect = False
            return "可以计算了，点击「计算标定」"
        return "已采集，请换个位置或角度"

    def update(self, frame):
        views = frame["views"]
        ports = [v["port"] for v in views]
        draw = [{}, {}]
        pts = []
        if self.collect or not self.cal:
            draw = [detect(v["jpeg"]) for v in views]
            hint = self.sample(draw, ports, frame["seq"])
            if len(self.rows) >= target and not self.collect:
                hint = "可以计算了，点击「计算标定」"
        else:
            pts, hint = reconstruct(self.cal, views)
        return dict(
            images=[v["jpeg"] for v in views],
            ports=ports,
            marks=[list(d.values()) for d in draw],
            hint=hint,
            xyz=pts,
            delta=frame["delta"],
            seq=frame["seq"],
        )

    def act(self, action, last):
        if action == "start":
            if len(self.rows) >= 40:
                raise ValueError("已采集 40 组，请先计算或清空样本")
            self.prev = None
            self.collect = True
        elif action == "pause":
            self.collect = False
        elif action == "clear":
            self.rows = []
            self.prev = self.ports = None
            self.collect = False
        elif action == "solve":
            self.collect = False
            cal = solve(self.rows, self.ports)
            DATA.parent.mkdir(parents=True, exist_ok=True)
            tmp = DATA.with_suffix(".tmp")
            tmp.write_text(json.dumps(cal, indent=2, allow_nan=False), encoding="utf8")
            tmp.replace(DATA)
            self.cal = cal
        elif action == "frame":
            req = urllib.request.Request(
                "http://127.0.0.1:19188/frame", headers={"X-Pose": "1", "X-Last": last}
            )
            try:
                with opener.open(req, timeout=3) as res:
                    msg = json.load(res)
            except OSError:
                return {"hint": "未连接 2D 服务，请先运行 preview.cmd"}
            if msg["frame"] is None:
                return dict(hint=msg["status"])
            return self.update(msg["frame"])
        return {}


class Web(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, mime, data):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.headers.get("Host") not in ("127.0.0.1:19189", "localhost:19189"):
            return self.send_error(403)
        if self.path == "/":
            return self.send(
                "text/html; charset=utf-8", Path(__file__).with_name("legacy.html").read_bytes()
            )
        if self.path == "/board.pdf":
            return self.send("application/pdf", PDF.read_bytes())
        return self.send_error(404)

    def do_POST(self):
        if (
            self.headers.get("Host") not in ("127.0.0.1:19189", "localhost:19189")
            or self.headers.get("X-AMS") != "stereo"
            or self.headers.get("Sec-Fetch-Site") == "cross-site"
        ):
            return self.send_error(403)
        with lock:
            try:
                out = session.act(self.path[1:], self.headers.get("X-Last", "0"))
            except (ValueError, cv.error, np.linalg.LinAlgError) as exc:
                out = dict(
                    error=str(exc) if isinstance(exc, ValueError) else "标定不稳定，请补拍不同角度"
                )
            out.update(count=len(session.rows), collect=session.collect, cal=session.cal)
            data = json.dumps(out, allow_nan=False).encode()
        self.send("application/json", data)


def serve():
    global session
    session = Session()
    ThreadingHTTPServer(("127.0.0.1", 19189), Web).serve_forever()
