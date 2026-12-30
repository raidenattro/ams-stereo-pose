"""Read the edge service via the local SSH tunnel."""

import json
import urllib.request

from core.config import load_intrinsics

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch(last):
    req = urllib.request.Request(
        "http://127.0.0.1:19188/frame", headers={"X-Pose": "1", "X-Last": str(last)}
    )
    with opener.open(req, timeout=4) as r:
        msg = json.load(r)
    f = msg["frame"]
    if not f or f["seq"] == last:
        raise ValueError(msg["status"] if not f else "等待新的双目帧")
    load_intrinsics([v["port"] for v in f["views"]], (1280, 720))
    return f
