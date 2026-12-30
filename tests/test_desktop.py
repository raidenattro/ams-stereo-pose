import base64
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from core.config import load_rig
from desktop.ranging import Lab, active_folder
from desktop.storage import read
from experiments.measurement.replay import replay
from experiments.measurement.summarize import summarize
from tests.test_calib_v2 import pair, poses


class DesktopTests(unittest.TestCase):
    def test_separate_measurements(self):
        with TemporaryDirectory() as root:
            directory = Path(root)
            folder = active_folder(directory)
            self.assertEqual(active_folder(directory), folder)
            lab = Lab(folder)
            self.assertEqual(len(lab.params), 1)
            self.assertTrue(lab.info["fixed"])
            self.assertEqual(read(folder / "frozen.json")["versions"][0], load_rig())
            (folder / "frozen.json").write_text("{}")
            with self.assertRaises(ValueError):
                active_folder(directory)

    def test_replay(self):
        from core.config import reference_v1
        from desktop.storage import write

        with TemporaryDirectory() as root:
            folder = Path(root)
            rig = reference_v1()
            write(folder / "setup.json", dict(intrinsics=rig))
            write(folder / "candidate.json", dict(R=rig["R"], T=rig["T"]))
            frame = pair(next(poses()))
            sample = folder / "001"
            sample.mkdir()
            for v, name in zip(frame["views"], ("A.jpg", "B.jpg")):
                (sample / name).write_bytes(base64.b64decode(v["jpeg"]))
            write(
                sample / "data.json", dict(ports=rig["ports"], seq=1, delta_ms=1, received="synthetic")
            )
            self.assertEqual(replay(folder, "enhanced"), 1)
            stats = summarize(folder / "enhanced")
            self.assertIsNone(stats["dist"]["sd"])
            self.assertGreater(stats["dist"]["mean"], 500)
            self.assertLess(stats["dist"]["mean"], 900)
            self.assertIsNone(read(folder / "enhanced" / "stats.json")["tape_mm"])
