"""Start a single AMS desktop service from the repository root."""

import argparse
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

import cv2 as cv

PORTS = {"preview": 19188, "calibrate": 19191, "range": 19190, "legacy": 19189, "four": 19192}
MODES = tuple(PORTS)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def reachable(url):
    try:
        with opener.open(url, timeout=1) as response:
            return response.status == 200
    except OSError:
        return False


def launch(mode):
    root = Path(__file__).resolve().parents[1]
    if mode == "four" and not any((root / "data/calibration/V2/distance").glob("*/frozen.json")):
        raise SystemExit(
            "缺少四方案实验记录。请先导入数据或运行 python -m experiments.measurement.four freeze"
        )
    if not reachable("http://127.0.0.1:19188/"):
        subprocess.Popen(
            ["cmd.exe", "/d", "/c", "preview.cmd"],
            cwd=root / "desktop",
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )
        if mode == "preview":
            return
    url = f"http://127.0.0.1:{PORTS[mode]}/"
    if not reachable(url):
        service = subprocess.Popen(
            [sys.executable, "-m", "desktop.app", mode],
            cwd=root,
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )
        for _ in range(45):
            if reachable(url):
                break
            if service.poll() is not None:
                raise SystemExit(f"启动失败，请在工程根目录运行 python -m desktop.app {mode} 查看详情")
            time.sleep(0.35)
        else:
            raise SystemExit(f"本机服务启动超时 {url}")
    webbrowser.open(url)


def main():
    parser = argparse.ArgumentParser(description="AMS 双目工具")
    parser.add_argument("mode", choices=MODES, nargs="?")
    parser.add_argument("--launch", action="store_true", help="Windows 连接盒子并打开页面")
    opts = parser.parse_args()
    mode = opts.mode
    if opts.launch:
        if not mode:
            print("1. 双目预览    2. V2 标定    3. 固定参数测距    4. V1 实验    5. 四方案对比")
            choice = input("选择功能 [1-5] ").strip()
            if choice not in {"1", "2", "3", "4", "5"}:
                parser.error("请选择 1 至 5")
            mode = MODES[int(choice) - 1]
        return launch(mode)
    cv.setNumThreads(3)
    if mode in (None, "calibrate"):
        from desktop.calibrator import serve
    elif mode == "range":
        from desktop.ranging import serve
    elif mode == "legacy":
        from experiments.calibration.legacy import serve
    elif mode == "four":
        from experiments.measurement.four import ROOT, serve

        runs = sorted(ROOT.glob("*/frozen.json"))
        if not runs:
            parser.error("请先导入实验数据或执行 python -m experiments.measurement.four freeze")
        return serve(runs[-1].parent)
    else:
        parser.error("预览请使用 desktop/preview.cmd")
    serve()


if __name__ == "__main__":
    main()
