"""Stereo geometry. Coordinates in metres in camera A unless otherwise stated."""

import cv2 as cv
import numpy as np


def params(cal):
    return tuple(np.asarray(cal[k], float) for k in ("K1", "D1", "K2", "D2", "R", "T"))


def normalized(a, b, K1, D1, K2, D2):
    return [
        cv.undistortPoints(np.ascontiguousarray(p, dtype=float), k, d).reshape(-1, 2)
        for p, k, d in ((a, K1, D1), (b, K2, D2))
    ]


def triangulate(a, b, r, t):
    h = cv.triangulatePoints(np.eye(3, 4), np.column_stack((r, t)), a.T, b.T)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (h[:3] / np.where(abs(h[3]) < 1e-10, np.nan, h[3])).T


def residual(a, b, r, t, K2):
    # Signed point-to-epipolar-line distance in undistorted camera B pixels.
    lines = np.cross(t.ravel(), np.c_[a, np.ones(len(a))] @ r.T)
    norm = np.linalg.norm(lines[:, :2] / [K2[0, 0], K2[1, 1]], axis=1)
    return (lines * np.c_[b, np.ones(len(b))]).sum(1) / np.maximum(norm, 1e-12)
