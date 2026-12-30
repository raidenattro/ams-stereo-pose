"""Two camera 2D pose preview. Images live in bounded RAM queues only."""
import base64
from collections import deque
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import signal
import struct
import subprocess
import sys
from threading import Thread, Event, Condition
import time
from types import SimpleNamespace

import cv2
import numpy as np
from inference import YOLOv8

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/BM1688/yolov8s-pose_fp16_1b_2core.bmodel"
lock = Condition()
quit_event = Event()
last_request = 0
result = None
status = "等待连接"
clock = time.monotonic


def cameras():
    found = []
    for d in sorted(Path("/sys/bus/usb/devices").glob("*-*")):
        if not (d/"idVendor").exists():
            continue
        read = lambda name: (d/name).read_text().strip()
        if (read("idVendor"),read("idProduct")) == ("0bda","5180"):
            found.append((d.name, "/dev/bus/usb/%03d/%03d" % (int(read("busnum")), int(read("devnum")))))
    if len(found) != 2:
        raise RuntimeError("当前识别到 %d 台 HDR CAMERA-A，请检查分线器" % len(found))
    # Only inspect the two cameras, not unrelated video devices on the SoC.
    nodes = [str(Path("/dev") / v.name) for port,_ in found
             for v in Path("/sys/bus/usb/devices",port).glob("*/video4linux/video*")]
    if nodes:
        busy = subprocess.run(["sudo", "-n", "fuser", "-s", *nodes], capture_output=True)
        if busy.returncode == 0:
            raise RuntimeError("双目摄像头已被其他进程占用")
        if busy.returncode != 1 or busy.stderr:
            raise RuntimeError("无法检查摄像头占用，请检查 fuser 和 sudo 权限")
    return found


class Camera:
    def __init__(self, device):
        self.port, path = device
        self.queue = deque(maxlen=6)
        self.history = deque(maxlen=60)
        self.done = Event()
        self.proc = subprocess.Popen(["sudo","-n",str(ROOT / "capture"),path], stdout=subprocess.PIPE)
        self.thread = Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        try:
            with self.proc.stdout as pipe:
                while not self.done.is_set():
                    packet = pipe.read(12)
                    if len(packet) != 12:
                        break
                    ts, n = struct.unpack("<QI", packet)
                    if n < 4 or n > 2097152:
                        break
                    jpeg = pipe.read(n)
                    if len(jpeg) != n:
                        break
                    with lock:
                        self.queue.append((ts, jpeg))
                        self.history.append(ts)
                        lock.notify_all()
        finally:
            self.done.set()

    def close(self):
        self.done.set()
        self.thread.join(2)
        self.proc.wait(timeout=4)

    def fps(self):
        times = list(self.history)
        return round(1e6*(len(times)-1)/(times[-1]-times[0]),1) if len(times)>1 and times[-1]>times[0] else 0


def infer(model, jpeg):
    img = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape[:2] != (720,1280):
        raise ValueError("画面解码异常")
    output = model([img])[0]
    persons = []
    for row in output:
        if len(row) != 56 or not np.isfinite(row).all():
            continue
        persons.append(dict(box=[round(float(n),1) for n in row[:4]],
                            score=round(float(row[4]),3),
                            points=[[round(float(x),1),round(float(y),1),round(float(s),3)]
                                    for x,y,s in row[5:].reshape(17,3)]))
    return persons


def run(model):
    global result, status
    cams = []
    try:
        status = "相机预热中"
        for device in cameras():
            cams.append(Camera(device))
        a,b = cams
        previous = [0,0]
        started = clock()
        updates = deque(maxlen=20)
        while not quit_event.is_set() and clock()-last_request < 20:
            if any(c.done.is_set() for c in cams):
                raise RuntimeError("采集已断开，正在重新连接")
            with lock:
                if not a.queue or not b.queue or a.queue[-1][0]<=previous[0] or b.queue[-1][0]<=previous[1]:
                    if clock()-started>7:
                        raise RuntimeError("双路取帧超时，正在重试")
                    lock.wait(.07)
                    continue
                # Pick the newest frame on the slower side and its nearest neighbour.
                ref = min(a.queue[-1][0], b.queue[-1][0])
                pair = [min(c.queue, key=lambda f: abs(f[0]-ref)) for c in cams]
                stamps = [item[0] for item in pair]
                delta = abs(stamps[0]-stamps[1])/1000
                if delta > 20 or any(t<=p for t,p in zip(stamps,previous)):
                    if clock()-started>7:
                        raise RuntimeError("暂时没有足够接近的双路帧")
                    lock.wait(.02)
                    continue
                previous = stamps
            started = clock()
            views = [dict(port=c.port, fps=c.fps(), jpeg=base64.b64encode(jpg).decode("ascii"),
                          persons=infer(model,jpg)) for c,(_,jpg) in zip(cams,pair)]
            updates.append(clock())
            rate = (len(updates)-1)/(updates[-1]-updates[0]) if len(updates)>1 else 0
            with lock:
                result = dict(seq=stamps[0], views=views, delta=round(delta,2),
                              hz=round(rate,1), ms=round((clock()-started)*1000))
                status = "实时识别"
                lock.notify_all()
    finally:
        with lock:
            result = None
        for c in cams:
            c.done.set()
        for c in cams:
            c.close()


def worker(model):
    global status
    while not quit_event.is_set():
        if clock()-last_request >= 20:
            status = "等待连接"
            quit_event.wait(.15)
            continue
        try:
            run(model)
        except Exception as exc:
            print(repr(exc),file=sys.stderr,flush=True)
            status = str(exc) if isinstance(exc, RuntimeError) else "采集失败，正在重试"
            quit_event.wait(2)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        global last_request
        if self.headers.get("Host") not in ("127.0.0.1:19188","localhost:19188") or self.headers.get("Sec-Fetch-Site") == "cross-site":
            return self.send_error(403)
        if self.path == "/":
            data = (ROOT / "index.html").read_bytes()
            mime = "text/html"
        elif self.path == "/frame" and self.headers.get("X-Pose") == "1":
            last_request = clock()
            with lock:
                lock.wait_for(lambda: result and str(result["seq"]) != self.headers.get("X-Last"), timeout=.7)
                msg = dict(status=status, frame=result)
            data = json.dumps(msg, separators=(",",":")).encode()
            mime = "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig,lambda *_: quit_event.set())
    cv2.setNumThreads(2)
    with ThreadingHTTPServer(("127.0.0.1",19188),Handler) as http:
        model = YOLOv8(SimpleNamespace(dev_id=0, bmodel=str(MODEL), conf_thresh=.4, nms_thresh=.5))
        th = Thread(target=worker,args=(model,),daemon=True)
        th.start()
        print("Open http://127.0.0.1:19188/ via SSH",flush=True)
        http.timeout=.5
        try:
            while not quit_event.is_set():
                http.handle_request()
        finally:
            quit_event.set()
            th.join(10)
