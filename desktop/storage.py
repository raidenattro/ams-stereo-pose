"""Runtime paths and atomic writes for local sessions."""

import json
import os
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "desktop" / "web"
DATA = ROOT / "data"
V2 = DATA / "calibration" / "V2"
PDF = ROOT / "docs" / "AMS-Charuco-A4.pdf"


def now():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def save(path, data):
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with tmp.open("xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def write(path, obj):
    save(path, json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2).encode("utf8"))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))
