"""Shared stereo tests for the BM1688 and desktop, without cameras or ArUco."""

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from core.config import CONFIG, load_rig
from core.geometry import params
from core.skeleton import reconstruct


class ProfileTests(unittest.TestCase):
    def test_v2_pose(self):
        rig = load_rig(["3-1.1", "3-1.2.2"], [1280, 720])
        self.assertEqual(rig["version"], "V2")
        self.assertFalse(rig["absolute_distance_verified"])
        k, d, l, e, r, t = params(rig)
        self.assertAlmostEqual(np.linalg.norm(t), 0.1025)
        xyz = np.random.default_rng(21).uniform([-0.25, -0.3, 1.2], [0.25, 0.35, 2.1], (17, 3))
        views = []
        for port, rot, trans, K, D in zip(
            rig["ports"], (np.zeros(3), cv.Rodrigues(r)[0]), (np.zeros(3), t), (k, l), (d, e)
        ):
            xy = cv.projectPoints(xyz, rot, trans, K, D)[0].reshape(-1, 2)
            views.append(
                dict(port=port, persons=[dict(score=0.95, points=np.c_[xy, np.ones(17)].tolist())])
            )
        result, _ = reconstruct(rig, views)
        np.testing.assert_allclose(result, xyz, atol=0.00006, rtol=0)

    def test_mismatched_profile(self):
        with self.assertRaises(ValueError):
            load_rig(["3-1.2.2", "3-1.1"])
        with self.assertRaises(ValueError):
            load_rig(size=(640, 480))
        with TemporaryDirectory() as td:
            path = Path(td)
            shutil.copy2(CONFIG / "intrinsics.json", path)
            for key, bad in [("baseline_mm", 100), ("intrinsics_source", "different"), ("units", "mm")]:
                ext = json.loads((CONFIG / "extrinsics.json").read_text())
                ext[key] = bad
                (path / "extrinsics.json").write_text(json.dumps(ext))
                with self.assertRaises(ValueError):
                    load_rig(directory=path)
