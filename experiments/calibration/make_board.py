import cv2 as cv
import numpy as np
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from desktop.storage import DATA


def main():
    # Use the exact dictionary and geometry expected by the detector.
    folder = DATA / "output/pdf"
    folder.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(TTFont("Hei", "C:/Windows/Fonts/simhei.ttf"))
    c = Canvas(str(folder / "AMS-Charuco-A4.pdf"), pagesize=(297 * mm, 210 * mm))
    c.setTitle("AMS | ChArUco 7 x 5 | 36 mm")
    c.setFont("Hei", 10)
    c.setFillColorRGB(0.08, 0.17, 0.22)
    c.drawString(22.5 * mm, 200.5 * mm, "AMS   /   双目标定板     7 × 5     方格 36 mm     标记 26 mm")
    c.drawRightString(274.5 * mm, 200.5 * mm, "A4 横向     100% 实际大小打印")
    c.setFont("Hei", 9)
    c.drawString(22.5 * mm, 7.5 * mm, "贴在平整硬板上，打印后核对右侧两条刻线间距。")
    c.drawRightString(166 * mm, 7.5 * mm, "100 mm")
    c.setLineWidth(0.55)
    for x in [174.5, 274.5]:
        c.line(x * mm, 6.7 * mm, x * mm, 11 * mm)
    c.line(174.5 * mm, 8.85 * mm, 274.5 * mm, 8.85 * mm)
    d = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    board = cv.aruco.CharucoBoard((7, 5), 36.0, 26.0, d)
    im = board.generateImage((1512, 1080))
    # Merge identical consecutive scanlines into lossless vector rectangles.
    ys = np.r_[0, np.where((im[1:] != im[:-1]).any(axis=1))[0] + 1, 1080]
    c.setFillColorRGB(0, 0, 0)
    for top, bottom in zip(ys, ys[1:]):
        runs = np.flatnonzero(np.diff(np.r_[False, im[top] == 0, False]))
        for x1, x2 in runs.reshape(-1, 2):
            c.rect(
                (22.5 + x1 / 6) * mm,
                (195 - bottom / 6) * mm,
                (x2 - x1) / 6 * mm,
                (bottom - top) / 6 * mm,
                fill=1,
                stroke=0,
            )
    c.save()


if __name__ == "__main__":
    main()
