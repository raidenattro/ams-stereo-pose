"""Triangulate a single pair of matched 2D poses."""

import cv2 as cv
import numpy as np

from .geometry import normalized, params, triangulate


def reconstruct(cal, views):
    if [v["port"] for v in views] != cal["ports"]:
        return [], "接口已变化，请按原顺序接线或重新标定"
    tracks = []
    for v in views:
        people = [
            p for p in v["persons"] if p["score"] >= 0.5 and sum(t[2] > 0.45 for t in p["points"]) >= 4
        ]
        if len(people) != 1:
            return [], "单人模式，请让同一个人完整出现在两个画面中"
        tracks.append(np.array(people[0]["points"], float))
    k1, d1, k2, d2, R, T = params(cal)
    Ks = [(k1, d1), (k2, d2)]
    xy = normalized(tracks[0][:, :2], tracks[1][:, :2], k1, d1, k2, d2)
    xyz = triangulate(*xy, R, T)
    valid = (xyz[:, 2] > 0.1) & ((xyz @ R.T + T.ravel())[:, 2] > 0.1) & np.isfinite(xyz).all(1)
    rays = [np.column_stack((x, np.ones(len(x)))) for x in xy]
    rays[1] = rays[1] @ R
    rays = [r / np.linalg.norm(r, axis=1)[:, None] for r in rays]
    valid &= np.linalg.norm(np.cross(*rays), axis=1) > 0.01
    for j, (p, (k, d)) in enumerate(zip(tracks, Ks)):
        proj = cv.projectPoints(
            xyz, np.zeros(3) if j == 0 else cv.Rodrigues(R)[0], np.zeros(3) if j == 0 else T, k, d
        )[0]
        valid &= (p[:, 2] >= 0.45) & (np.linalg.norm(proj.reshape(-1, 2) - p[:, :2], axis=1) < 5)
    if valid.sum() >= 4:
        valid &= abs(xyz[:, 2] - np.median(xyz[valid, 2])) < 1.5
    return [
        p.round(4).tolist() if ok else None for ok, p in zip(valid, xyz)
    ], "有效关节 %d / 17 · 相机 A 坐标系" % valid.sum()
