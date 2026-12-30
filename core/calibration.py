"""Independent hard-board fit. All distances in metres unless a key supplies units."""

import cv2 as cv
import numpy as np

from . import board as base
from .geometry import normalized, params, triangulate

WH = base.WH
BOARD = dict(squares=[7, 5], square_mm=36, marker_mm=26, dictionary="DICT_4X4_50", size=list(WH))
# Fixed before observations. Include two frontal areas and one of each other family.
HOLD = (3, 8, 12, 18, 24, 29)
COUNT = 30
FLAGS = cv.CALIB_FIX_K3 | cv.CALIB_ZERO_TANGENT_DIST


def data(row):
    return (base.world[row["ids"]], *np.asarray(row["xy"], np.float32))


def solve(rows, reference, baseline_range=None):
    if len(rows) != COUNT or [r["slot"] for r in rows] != list(range(1, 31)):
        raise ValueError("需要完整的 30 个采集位置")
    if any(row["ports"] != reference["ports"] or row["board"] != BOARD for row in rows):
        raise ValueError("相机或标定板不同，不能混合求解")
    train = [data(row) for row in rows if row["slot"] not in HOLD]
    obj, aa, bb = map(list, zip(*train))
    warnings = []
    intrinsics = []
    stats = []
    for name, images in zip("AB", (aa, bb)):
        rms, k, d, rv, tv, std, _, per = cv.calibrateCameraExtended(
            obj, images, WH, None, None, flags=FLAGS
        )
        centers = np.array([im.mean(axis=0) for im in images])
        normals = np.array([cv.Rodrigues(v)[0][:, 2] for v in rv])
        spans = np.ptp(centers, axis=0)
        angles = np.ptp(normals[:, :2], axis=0)
        if spans[0] < 400 or spans[1] < 210 or min(angles) < 0.4:
            warnings.append(name + " 训练样本画面覆盖或倾角跨度不足")
        if rms > 1.3 or not (200 < k[0, 0] < 3500 and 0.88 < k[0, 0] / k[1, 1] < 1.14):
            warnings.append(name + " 内参或单目误差需要复核")
        stats.append(
            dict(
                rms=rms,
                std=std.ravel().tolist(),
                per_train_rms=per.ravel().tolist(),
                center_span_px=spans.tolist(),
                normal_span=angles.tolist(),
            )
        )
        intrinsics.extend([k, d])
    # No intrinsic guesses, ruler values or baseline constraints enter either fit.
    rms, k1, d1, k2, d2, r, t, _, _ = cv.stereoCalibrate(
        obj,
        aa,
        bb,
        *intrinsics,
        WH,
        flags=cv.CALIB_FIX_INTRINSIC,
        criteria=(cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_COUNT, 150, 1e-9),
    )
    mm = float(np.linalg.norm(t) * 1000)
    if not np.isfinite(mm) or mm < 0.01:
        raise ValueError("外参退化，无法形成有效双目")
    cal = dict(
        ports=rows[0]["ports"],
        size=list(WH),
        K1=k1.tolist(),
        K2=k2.tolist(),
        D1=d1.tolist(),
        D2=d2.tolist(),
        R=r.tolist(),
        T=t.tolist(),
        rms=rms,
        mm=mm,
        train=[i for i in range(1, 31) if i not in HOLD],
        validation=list(HOLD),
        mono=stats,
        flags=FLAGS,
        opencv=cv.__version__,
        board=BOARD,
        sources=[row["id"] for row in rows],
    )
    if rms > 1.6:
        warnings.append("双目 RMS 偏高")
    if baseline_range and abs(mm - np.mean(baseline_range)) > 3:
        warnings.append("独立求得的基线与尺量范围有明显差异，请核查")
    result = compare(rows, cal, reference, baseline_range)
    cal["p95"] = result["V2"]["cross_p95_px"]
    if cal["p95"] > 4 or result["V2"]["vertical_p95_px"] > 2:
        warnings.append("留出样本的跨相机投影或垂直视差偏大")
    if result["V2"]["valid_boards"] < 6 or (result["V2"]["size_abs_pct"] or 0) > 5:
        warnings.append("留出样本三维尺寸或正深度检查需要复核")
    if any(p["outlier"] for p in result["V2"]["views"]):
        warnings.append("逐组检查发现可疑样本，已保留并标记，未自动剔除")
    return dict(cal=cal, comparison=result, warnings=warnings)


def evaluate(rows, cal, hold):
    k, d, l, e, r, t = params(cal)
    ra, rb, pa, pb, *_ = cv.stereoRectify(k, d, l, e, WH, r, t, flags=cv.CALIB_ZERO_DISPARITY)
    views = []
    vertical = []
    cross = []
    size = []
    side = []
    shape = []
    for row in rows:
        o, x, y = data(row)
        o, x, y = [np.array(z, float, order="C") for z in (o, x, y)]
        # PnP is exclusively for per-camera and A-to-B reprojection diagnostics.
        rms = []
        for points, K, D in ((x, k, d), (y, l, e)):
            ok, v, w = cv.solvePnP(o, points, K, D)
            if not ok:
                raise ValueError("角点姿态计算失败")
            p = cv.projectPoints(o, v, w, K, D)[0].reshape(-1, 2)
            rms.append(float(np.sqrt(np.mean(np.sum((p - points) ** 2, axis=1)))))
            if len(rms) == 1:
                pred = cv.projectPoints(o, cv.Rodrigues(r @ cv.Rodrigues(v)[0])[0], r @ w + t, l, e)[0]
        err = np.linalg.norm(pred.reshape(-1, 2) - y, axis=1)
        a, b = [
            cv.undistortPoints(p, K, D, R=rr, P=pp).reshape(-1, 2)
            for p, K, D, rr, pp in ((x, k, d, ra, pa), (y, l, e, rb, pb))
        ]
        dy = abs(a[:, 1] - b[:, 1])
        # Triangulate raw matched rays. Scale comes entirely from T.
        xyz = triangulate(*normalized(x, y, k, d, l, e), r, t)
        test = row["slot"] in hold
        item = dict(
            slot=row["slot"],
            validation=test,
            n=len(o),
            mono_rms_px=rms,
            cross_rms_px=float(np.sqrt(np.mean(err**2))),
            cross_p95_px=float(np.percentile(err, 95)),
            vertical_p95_px=float(np.percentile(dy, 95)),
            size_pct=None,
            side_mm=None,
            shape_rms_mm=None,
        )
        if test:
            vertical.extend(dy)
            cross.extend(err)
        if (
            np.isfinite(xyz).all()
            and np.all(xyz[:, 2] > 0)
            and np.all((xyz @ r.T + t.ravel())[:, 2] > 0)
        ):
            i, j = np.triu_indices(len(o), 1)
            truth = np.linalg.norm(o[i] - o[j], axis=1)
            est = np.linalg.norm(xyz[i] - xyz[j], axis=1)
            ids = np.array(row["ids"])
            grid = np.c_[ids % 6, ids // 6]
            cells = np.linalg.norm(grid[i] - grid[j], axis=1)
            far = cells >= 2
            near = cells == 1
            # Rigid alignment without scale to quantify 3D shape error only.
            u = xyz - xyz.mean(0)
            v = o - o.mean(0)
            U, _, V = np.linalg.svd(u.T @ v)
            rot = U @ np.diag([1.0, 1.0, np.linalg.det(U @ V)]) @ V
            item.update(
                size_pct=float(np.median(est[far] / truth[far] - 1) * 100),
                side_mm=float(np.median(est[near]) * 1000),
                shape_rms_mm=float(np.sqrt(np.mean(np.sum((u @ rot - v) ** 2, axis=1))) * 1000),
            )
            if test:
                size.append(item["size_pct"])
                side.append(item["side_mm"])
                shape.append(item["shape_rms_mm"])
        views.append(item)
    errs = np.array([v["cross_rms_px"] for v in views if not v["validation"]])
    med = np.median(errs)
    cutoff = max(3.0, med + 3.5 * 1.4826 * np.median(abs(errs - med)))
    for v in views:
        v["outlier"] = bool(
            v["cross_rms_px"] > cutoff or max(v["mono_rms_px"]) > 1.5 or v["size_pct"] is None
        )
    return dict(
        views=views,
        cross_p95_px=float(np.percentile(cross, 95)),
        vertical_p95_px=float(np.percentile(vertical, 95)),
        vertical_median_px=float(np.median(vertical)),
        valid_boards=len(size),
        size_abs_pct=float(np.mean(np.abs(size))) if size else None,
        side_mm=float(np.mean(side)) if side else None,
        shape_rms_mm=float(np.mean(shape)) if shape else None,
        outlier_cutoff_px=float(cutoff),
    )


def compare(rows, cal, reference, baseline_range=None):
    old = params(reference)
    new = params(cal)
    diff = {}
    for i, name in [(0, "A"), (2, "B")]:
        a, b = old[i], new[i]
        diff[name] = dict(
            focal_pct=(100 * (b.diagonal()[:2] / a.diagonal()[:2] - 1)).tolist(),
            principal_px=(b[:2, 2] - a[:2, 2]).tolist(),
        )
    diff["rotation_deg"] = float(np.degrees(np.linalg.norm(cv.Rodrigues(new[4] @ old[4].T)[0])))
    diff["baseline_range_mm"] = baseline_range
    diff["baseline_vs_ruler_mm"] = [
        [float(np.linalg.norm(m[5]) * 1000 - v) for v in reversed(baseline_range or [])]
        for m in (old, new)
    ]
    return dict(
        V1=evaluate(rows, reference, HOLD),
        V2=evaluate(rows, cal, HOLD),
        delta=diff,
        V1_original=reference,
    )
