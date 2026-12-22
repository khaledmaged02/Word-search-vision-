"""Find the visible parts of the locked sheet in rectified coordinates."""
import cv2 as cv
import numpy as np


def sample_grid(frame, grid, motion):
    """Sample color at twelve pixels per cell without altering the camera frame."""
    rows, cols = grid.rows, grid.cols
    width, height = grid.gray.shape[::-1]
    scale = np.diag([cols*12/width, rows*12/height, 1.])
    transform = scale @ grid.forward @ np.linalg.inv(motion)
    return cv.warpPerspective(frame, transform, (cols*12, rows*12))


def ink_signature(gray, rows, cols):
    detail = cv.blur(gray, (7, 7)) - gray
    cells = detail.reshape(rows, 12, cols, 12).transpose(0, 2, 1, 3).reshape(rows, cols, -1)
    cells -= cells.mean(axis=2, keepdims=True)
    return cells / np.maximum(1., np.linalg.norm(cells, axis=2, keepdims=True))


def appearance(rectified):
    # A short blur makes appearance less sensitive to subpixel flow error.
    return cv.GaussianBlur(cv.cvtColor(rectified, cv.COLOR_BGR2YCrCb), (5, 5), 0)


def foreground_mask(reference, current, previous=None):
    """Detect regions that change appearance after compensation for exposure.

    Estimate the frame-wide change with a robust sample of the plane. With
    partial cover, most samples are still paper. Keep connected regions at
    the sampling resolution, so isolated changes in ink don't cut whole cells.
    """
    delta = current.astype(np.int16) - reference
    bias = np.median(delta[::4, ::4], axis=(0, 1)).astype(np.int16)
    delta = np.abs(delta - bias)
    luma = delta[:, :, 0]
    chroma = np.maximum(delta[:, :, 1], delta[:, :, 2])
    strong = (chroma > 11) | (luma > 30)
    if previous is not None:
        strong |= (previous > 0) & ((chroma > 8) | (luma > 22))
    if not strong.any():
        return None
    mask = np.uint8(strong) * 255
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    if not cv.countNonZero(mask):
        return None
    # Leave a narrow margin where interpolation mixes hand and paper.
    return cv.dilate(mask, kernel)
