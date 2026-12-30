"""Offline regression checks. All generated observations stay in temporary directories."""

import base64
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from core import board as base
from core.calibration import BOARD, HOLD, evaluate, solve
from core.config import reference_v1
from core.geometry import params
from desktop.calibrator import Session
from desktop.capture import CELLS, Store, guidance, guide, inspect
from desktop.storage import DATA, read
from experiments.calibration.legacy import solve as solve_legacy

ORIG = reference_v1()
ARCHIVE = DATA / "calibration" / "V1"
K, D, L, E, R, T = params(ORIG)
PAPER = base.board.generateImage((1120, 800))
TARGET = np.array(
    [[-0.126, -0.090, 0], [0.126, -0.090, 0], [0.126, 0.090, 0], [-0.126, 0.090, 0]], float
)


def poses():
    for col, row in CELLS:
        yield (col - 1) * 329, (row - 1) * 184, 0.695, 1, -1
    for i in range(6):
        yield 0, [0, 0, -124, -124, 118, 118][i], 0.57 + 0.035 * (i // 2), (-1) ** i * 30, 3
    for i in range(6):
        yield [0, 0, -210, -210, 200, 200][i], 0, 0.6 + 0.035 * (i // 2), -2, (-1) ** i * 31
    yield 0, 0, 0.407, 3, 3
    yield -185, 11, 0.85, 8, 5
    yield 164, 5, 0.462, -6, 9
    yield 194, -25, 0.817, 8, -7
    yield -167, 8, 0.451, 2, 8
    for i in range(4):
        yield 65, 20, 0.595, (-1) ** i * 27, (-1) ** (i // 2) * 25


def points(pose):
    dx, dy, z, yaw, pitch = pose
    m = cv.Rodrigues(np.deg2rad([pitch, -yaw, 0.0]))[0]
    offset = np.array([dx * z / 750 - 0.052, dy * z / 751 - 0.023, z])
    return [(m, offset, K, D), (R @ m, R @ offset + T.ravel(), L, E)]


def pair(pose, blur=False):
    views = []
    for p, (m, t, k, d) in enumerate(points(pose)):
        pix = (
            cv.projectPoints(TARGET, cv.Rodrigues(m)[0], t, k, None)[0].reshape(-1, 2).astype("float32")
        )
        h = cv.getPerspectiveTransform(np.float32([[0, 0], [1119, 0], [1119, 799], [0, 799]]), pix)
        img = cv.warpPerspective(PAPER, h, (1280, 720), borderValue=239)
        if blur:
            img = cv.GaussianBlur(img, (23, 23), 4.0)
        jpg = base64.b64encode(cv.imencode(".jpg", img)[1]).decode()
        views.append(dict(port=ORIG["ports"][p], jpeg=jpg, fps=30))
    return dict(views=views, seq=10000000, delta=3.1)


def synthetic():
    rng = np.random.default_rng(804)
    for slot, pose in enumerate(poses(), 1):
        xy = []
        for m, t, k, d in points(pose):
            obj = base.world.astype(float) - [0.126, 0.09, 0]
            pts = cv.projectPoints(obj, cv.Rodrigues(m)[0], t, k, d)[0].reshape(-1, 2)
            xy.append((pts + rng.normal(0, 0.08, pts.shape)).tolist())
        yield dict(id=str(slot), slot=slot, xy=xy, ids=list(range(24)), ports=ORIG["ports"], board=BOARD)


class TestCalibration(unittest.TestCase):
    @unittest.skipUnless((ARCHIVE / "samples.json").exists(), "需要本机 V1 归档")
    def test_v1(self):
        orig = read(ARCHIVE / "samples.json")
        cal = solve_legacy(orig["rows"], orig["ports"])
        for k in ["K1", "K2", "D1", "D2", "R", "T", "rms", "p95"]:
            np.testing.assert_allclose(cal[k], ORIG[k], rtol=1e-8, atol=1e-8)
        metrics = evaluate(
            [dict(row, slot=i + 1) for i, row in enumerate(orig["rows"])], ORIG, orig["validation"]
        )
        self.assertEqual(round(metrics["cross_p95_px"], 2), ORIG["p95"])

    def test_no_leakage(self):
        # Parallel OpenCV reductions vary slightly even for identical inputs.
        # Isolate the held-out data change while keeping the strict tolerance.
        self.addCleanup(cv.setNumThreads, cv.getNumThreads())
        cv.setNumThreads(1)
        data = list(synthetic())
        a = solve(data, ORIG)
        self.assertEqual(len(a["cal"]["train"]), 24)
        self.assertAlmostEqual(a["cal"]["mm"], np.linalg.norm(T) * 1000, delta=0.8)
        self.assertLess(a["cal"]["p95"], 1.0)
        for p in data[HOLD[0] - 1]["xy"][1]:
            p[0] += 25
        b = solve(data, ORIG)
        for k in ["K1", "K2", "R", "T", "D1", "D2", "rms"]:
            np.testing.assert_allclose(a["cal"][k], b["cal"][k], atol=1e-10)
        self.assertGreater(b["cal"]["p95"], 20)
        self.assertTrue(b["comparison"]["V2"]["views"][HOLD[0] - 1]["outlier"])

    def test_capture(self):
        with tempfile.TemporaryDirectory() as td:
            sess = Session(Store(td))
            for i, pose in enumerate(poses()):
                f = pair(pose)
                m, err = inspect(f)
                self.assertFalse(err, (i + 1, err, m.get("sharp"), len(m["ids"])))
                self.assertFalse(
                    guidance(m, sess.rows), (i + 1, guide(i + 1), m["angles"], m["centers"])
                )
                sess.act("start")
                for j in range(5):
                    f["seq"] = 10000000 + i * 2000000 + j * 250000
                    sess.process(f)
                    if j < 2:
                        self.assertEqual(len(sess.rows), i)
                self.assertEqual(len(sess.rows), i + 1)
                self.assertFalse(sess.rows[-1]["validation"] != (i + 1 in HOLD))
                if i == 0:
                    self.assertTrue(inspect(pair(pose, True))[1])
                    self.assertTrue(guidance(m, sess.rows))
                    sess.act("pause")
            sess.act("solve")
            self.assertTrue(sess.result)
            self.assertEqual(sess.result["comparison"]["V2"]["valid_boards"], 6)
            ses2 = Session(Store(td))
            self.assertEqual(ses2.saved, sess.saved)
            ses2.act("undo")
            self.assertEqual(len(Store(td).rows), 29)
            self.assertIsNone(Session(Store(td)).result)
            self.assertEqual(len(list(Path(td).glob("samples/*/*.jpg"))), 60)


if __name__ == "__main__":
    unittest.main()
