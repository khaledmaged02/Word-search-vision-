"""Make a practice sheet. The solver receives pixels only, never the source text."""
from pathlib import Path
import cv2 as cv
import numpy as np

from .t3_words.search import load_board

ROOT = Path(__file__).resolve().parents[1]
PAPER_CORNERS = np.float32([[407, 26], [932, 107], [878, 694], [295, 586]])


def sheet(board, font=cv.FONT_HERSHEY_SIMPLEX):
    rows, cols = len(board), len(board[0])
    step = 100
    width, height = step*cols+144, step*rows+208
    page = np.full((height, width, 3), 255, np.uint8)
    dark = (33, 30, 21)
    cv.putText(page, "WORD SEARCH", (72, 79), cv.FONT_HERSHEY_DUPLEX, 1.4, dark, 2, cv.LINE_AA)
    cv.putText(page, f"{rows} x {cols}", (width-205, 79), cv.FONT_HERSHEY_SIMPLEX, 1, dark, 2, cv.LINE_AA)
    cv.rectangle(page, (72, 124), (72+step*cols, 124+step*rows), dark, 8)
    for r, line in enumerate(board):
        for c, ch in enumerate(line):
            x, y = 72+step*c+step//2, 124+step*r+step//2
            (w, h), _ = cv.getTextSize(ch, font, 2.2, 4)
            cv.putText(page, ch, (x-w//2, y+h//2), font, 2.2, dark, 4, cv.LINE_AA)
    return page


def simulate(page, destinations=PAPER_CORNERS):
    h, w = page.shape[:2]
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    H = cv.getPerspectiveTransform(corners, destinations)
    # This matrix is used only to generate the test frame.
    paper = cv.warpPerspective(page, H, (1280, 720))
    alpha = cv.warpPerspective(np.ones((h, w), np.float32), H, (1280, 720))
    shade = cv.GaussianBlur(np.roll(alpha, (12, 4), axis=(0, 1)), (0, 0), 12)
    brightness = (1 - 0.25*shade) * np.linspace(1.05, .86, 1280)
    desk = brightness[:, :, None] * np.array([95, 78, 60])
    return np.uint8(np.clip(paper + desk*(1-alpha[:, :, None]), 0, 255))


if __name__ == "__main__":
    page = sheet(load_board(ROOT / "example" / "grid.txt"))
    for name, pixels in (("paper", page), ("scene", simulate(page))):
        (ROOT / "example" / f"{name}.png").write_bytes(cv.imencode(".png", pixels)[1].tobytes())
