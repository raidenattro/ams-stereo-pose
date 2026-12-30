"""BM1688 offline check. Never opens a camera or runs a capture session."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import inference
import pose


def main():
    root = Path(__file__).resolve().parent
    assert Path(inference.__file__).resolve().parent == root
    assert root in pose.MODEL.resolve().parents
    model = inference.YOLOv8(SimpleNamespace(
        dev_id=0, bmodel=str(pose.MODEL), conf_thresh=.4, nms_thresh=.5))
    ok, jpg = cv2.imencode(".jpg", np.zeros((720, 1280, 3), dtype=np.uint8))
    assert ok
    detections = pose.infer(model, jpg.tobytes())
    assert isinstance(detections, list)
    # Exercise the pose decoding path even when the blank input yields no boxes.
    pred = np.zeros((1, 56, 1), dtype=np.float32)
    pred[0, :5, 0] = [320, 320, 120, 200, .95]
    pred[0, 5:, 0] = np.tile([320, 320, .9], 17)
    rows = model.postprocess([pred], [(1280, 720)], [(.5, .5)], [(0, 140)])
    people = pose.infer(lambda images: rows, jpg.tobytes())
    assert len(people) == 1 and len(people[0]["points"]) == 17
    assert people[0]["points"][0] == [640., 360., .9]
    print("OK: local model, BM1688 inference, 17 keypoints")


if __name__ == "__main__":
    main()
