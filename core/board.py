"""ChArUco detection. Only the calibration and measurement tools require aruco."""

import base64

import cv2 as cv
import numpy as np

WH = (1280, 720)
board = cv.aruco.CharucoBoard(
    (7, 5), 0.036, 0.026, cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
)
detector = cv.aruco.CharucoDetector(board)
world = board.getChessboardCorners()


def gray(view):
    im = cv.imdecode(np.frombuffer(base64.b64decode(view["jpeg"]), np.uint8), 0)
    if im is None or im.shape != (720, 1280):
        raise ValueError("图像与原标定的 1280 × 720 不一致")
    return im


def detect(jpeg):
    img = gray(dict(jpeg=jpeg))
    pts, ids, _, _ = detector.detectBoard(img)
    return {} if ids is None else {int(i): p.tolist() for i, p in zip(ids.ravel(), pts.reshape(-1, 2))}


cp = cv.aruco.CharucoParameters()
cp.minMarkers = 1
far_detector = cv.aruco.CharucoDetector(board, cp)


def multiscale(jpeg, small=False):
    # Relax marker count for small boards. Keep only measured intersections,
    # never generate missing image points from grid geometry or fit 3D scale.
    im = gray(dict(jpeg=jpeg))
    pts = {}
    offset = [380, 200] if small else [180, 90]
    src = im[200:600, 380:980] if small else im[90:650, 180:1120]
    for s in (2.0, 2.5, 3.0, 3.5, 4.0) if small else (1.0, 1.6, 2.25):
        roi = cv.resize(src, None, fx=s, fy=s, interpolation=cv.INTER_CUBIC)
        if small:
            roi = cv.addWeighted(roi, 2.0, cv.GaussianBlur(roi, (0, 0), s * 0.9), -1.0, 0)
        corners, ids, markers, _ = far_detector.detectBoard(roi)
        if ids is None or len(markers) < 3:
            continue
        for k, p in zip(ids.ravel(), corners.reshape(-1, 2)):
            pts.setdefault(int(k), []).append((p + 0.5) / s - 0.5 + offset)
    if len(pts) < 6:
        return {}
    idx = np.array(list(pts))
    xy = np.array([np.median(v, axis=0) for v in pts.values()])
    grid = np.c_[idx % 6, idx // 6].astype(float)
    _, mask = cv.findHomography(grid, xy, cv.RANSAC, 1.4)
    if mask is None or mask.sum() < 6:
        return {}
    return {int(k): p.tolist() for k, p, ok in zip(idx, xy, mask.ravel()) if ok}
