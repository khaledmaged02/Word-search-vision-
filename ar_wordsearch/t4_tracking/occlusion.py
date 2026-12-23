"""Classical occlusion masking in the reference sheet's coordinates."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np


MASK_SAMPLES_PER_CELL = 24
SIGNATURE_SAMPLES_PER_CELL = 12
MORPH_CROSS = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))


def sample_grid(frame, grid, motion):
    """Sample color densely enough to locate a finger crossing a cell."""
    rows, cols = grid.rows, grid.cols
    width, height = grid.gray.shape[::-1]
    xpad, ypad = grid.padding_cells
    n = MASK_SAMPLES_PER_CELL
    size = (cols+2*xpad)*n, (rows+2*ypad)*n
    sx, sy = cols*n/width, rows*n/height
    scale = np.float64([[sx, 0, (sx-1)/2+xpad*n],
                        [0, sy, (sy-1)/2+ypad*n],
                        [0, 0, 1]])
    transform = scale @ grid.forward @ np.linalg.inv(motion)
    return cv.warpPerspective(frame, transform, size)


def ink_signature(gray, rows, cols):
    n = SIGNATURE_SAMPLES_PER_CELL
    width, height = cols*MASK_SAMPLES_PER_CELL, rows*MASK_SAMPLES_PER_CELL
    ypad, xpad = (gray.shape[0]-height)//2, (gray.shape[1]-width)//2
    core = gray[ypad:ypad+height, xpad:xpad+width]
    small = cv.resize(core, (cols*n, rows*n), interpolation=cv.INTER_AREA).astype(np.float32)
    detail = cv.blur(small, (7, 7)) - small
    cells = detail.reshape(rows, n, cols, n).transpose(0, 2, 1, 3).reshape(rows, cols, -1)
    cells -= cells.mean(axis=2, keepdims=True)
    return cells / np.maximum(1., np.linalg.norm(cells, axis=2, keepdims=True))


def _ink(gray):
    # Morphological closing estimates the local paper color underneath letters.
    # A shadow scales this dark-on-light contrast, while a hand removes it.
    paper = cv.morphologyEx(gray, cv.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    contrast = cv.subtract(paper, gray).astype(np.float32)
    contrast /= np.maximum(paper.astype(np.float32), 32.)
    return contrast


@dataclass(frozen=True)
class Appearance:
    color: np.ndarray
    ink: np.ndarray
    ink_energy: np.ndarray


def appearance(rectified):
    return _appearance(cv.cvtColor(rectified, cv.COLOR_BGR2YCrCb))


def _appearance(color):
    ink = _ink(color[:, :, 0].copy())
    energy = cv.boxFilter(ink*ink, -1, (25, 25))
    return Appearance(color, ink, energy)


def _outline(mask):
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, MORPH_CROSS)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, MORPH_CROSS)
    if not cv.countNonZero(mask):
        return None
    # Reject isolated letter edges, retaining long narrow objects such as pens.
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask, 8)
    span = np.maximum(stats[:, cv.CC_STAT_WIDTH], stats[:, cv.CC_STAT_HEIGHT])
    keep = (span >= MASK_SAMPLES_PER_CELL) | (stats[:, cv.CC_STAT_AREA] >= 120)
    keep[0] = False
    if not keep.any():
        return None
    clean = np.uint8(keep[labels])*255
    return cv.medianBlur(clean, 3)


def foreground_mask(reference, rectified, previous=None):
    """Prefer visible print over luma-only changes when deciding occlusion."""
    color = cv.cvtColor(rectified, cv.COLOR_BGR2YCrCb)
    if previous is None and cv.norm(color, reference.color, cv.NORM_INF) < 7:
        return None
    delta = cv.subtract(color, reference.color, dtype=cv.CV_16S)
    bias = np.median(delta[::8, ::8], axis=(0, 1)).astype(np.int16)
    luma, red, blue = cv.split(cv.absdiff(delta, (*map(float, bias), 0.)))
    chroma = cv.medianBlur(cv.max(red, blue), 3)
    color_changed = chroma >= 12
    brightness_changed = luma >= 27
    if previous is not None:
        color_changed |= (previous != 0) & (chroma >= 9)
        brightness_changed |= (previous != 0) & (luma >= 21)
    if not (color_changed.any() or brightness_changed.any()):
        return None

    current = _appearance(color)
    overlap = cv.boxFilter(reference.ink*current.ink, -1, (25, 25))
    normalizer = np.sqrt(reference.ink_energy*current.ink_energy)
    print_visible = ((overlap > .62*np.maximum(normalizer, 1e-5))
                     & (current.ink_energy > .16*reference.ink_energy)
                     & (reference.ink_energy > .0008))
    # A registration error creates paired light and dark fringes on letters.
    # Compare local paper levels to reject these fringes without losing a pen.
    kernel = np.ones((7, 7), np.uint8)
    old_paper = cv.dilate(reference.color[:, :, 0], kernel)
    new_paper = cv.dilate(color[:, :, 0], kernel)
    paper_change = cv.subtract(new_paper, old_paper, dtype=cv.CV_16S)
    near_print = cv.dilate(reference.ink, kernel) > .08
    displaced_ink = ((np.abs(paper_change-bias[0]) < 18) & near_print
                     & (current.ink_energy > .0008))
    # A shadow next to a finger can lose local ink correlation. Near a
    # clearly coloured object, use colour for the contour on the paper side.
    nearby_color = cv.dilate(np.uint8(color_changed), kernel)
    shadow_edge = (nearby_color != 0) & (chroma < 8) & (color[:, :, 0] > 50)
    strong = color_changed | (brightness_changed & ~print_visible & ~displaced_ink & ~shadow_edge)
    # A dark pen crossing printed strokes can still correlate with the ink.
    # Require a continuous dark interior wider than a typical glyph stroke.
    dark = (color[:, :, 0] < .30*old_paper) & (old_paper > 70)
    if dark.any():
        solid = cv.morphologyEx(np.uint8(dark), cv.MORPH_OPEN, np.ones((5, 5), np.uint8),
                                borderType=cv.BORDER_CONSTANT, borderValue=0)
        strong |= solid != 0
    return _outline(np.uint8(strong) * 255)
