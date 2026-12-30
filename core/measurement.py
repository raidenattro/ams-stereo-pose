"""Only matched rays determine positions. Known dimensions are for diagnostics."""

import cv2 as cv
import numpy as np

from .geometry import normalized, residual, triangulate


def measure(ids, x, y, r, t, K1, D1, K2, D2):
    # 6 x 4 internal intersections. Use dimensionless indices only for the centre.
    ij = np.column_stack((ids % 6 - 2.5, ids // 6 - 1.5))
    design = np.column_stack((ij, np.ones(len(ids))))
    if len(ids) < 6 or np.linalg.matrix_rank(design) < 3:
        return None
    if cv.pointPolygonTest(cv.convexHull(ij.astype("float32")), (0.0, 0.0), False) < 0:
        return None
    a, b = normalized(x, y, K1, D1, K2, D2)
    xyz = triangulate(a, b, r, t)
    if (
        not np.isfinite(xyz).all()
        or np.any(xyz[:, 2] <= 0)
        or np.any((xyz @ r.T + t.ravel())[:, 2] <= 0)
    ):
        return None
    center = np.linalg.lstsq(design, xyz, rcond=None)[0][2]
    if center[2] <= 0:
        return None
    preds = [
        cv.projectPoints(xyz, rv, tv, k, d)[0].reshape(-1, 2)
        for rv, tv, k, d in [(np.zeros(3), np.zeros(3), K1, D1), (cv.Rodrigues(r)[0], t, K2, D2)]
    ]
    reproj = np.linalg.norm(np.vstack((preds[0] - x, preds[1] - y)), axis=1)
    ra, rb, pa, pb, *_ = cv.stereoRectify(
        K1, D1, K2, D2, (1280, 720), r, t, flags=cv.CALIB_ZERO_DISPARITY
    )
    u, v = [
        cv.undistortPoints(p, k, d, R=rot, P=proj).reshape(-1, 2)
        for p, k, d, rot, proj in [(x, K1, D1, ra, pa), (y, K2, D2, rb, pb)]
    ]
    i, j = np.triu_indices(len(ids), 1)
    spans = np.linalg.norm(ij[i] - ij[j], axis=1)
    lengths = np.linalg.norm(xyz[i] - xyz[j], axis=1) * 1000
    sides = lengths[spans == 1]
    long = spans >= 2
    if not (len(sides) and long.any()):
        return None
    far = spans.argmax()
    return dict(
        x=center[0] * 1000,
        y=center[1] * 1000,
        z=center[2] * 1000,
        dist=np.linalg.norm(center) * 1000,
        edge=np.median(sides),
        span=lengths[far],
        ref=spans[far] * 36,
        scale=np.median(lengths[long] / (spans[long] * 36) - 1) * 100,
        disparity=np.median(v[:, 0] - u[:, 0]),
        vertical=np.median(abs(v[:, 1] - u[:, 1])),
        epi=np.median(abs(residual(a, b, r, t, K2))),
        rms=np.sqrt(np.mean(reproj**2)),
    )
