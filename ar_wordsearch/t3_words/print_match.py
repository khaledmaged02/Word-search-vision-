"""Extra sans-serif strokes for classical matching of small printed letters.

Each entry defines the strokes of one letter on a 20-unit cap height.
The outlines are independent of the puzzle, the word file and camera frames.
"""
from functools import lru_cache

import cv2 as cv
import numpy as np

from .reader import unit_vectors, component_scores, extract_tiles


# A compact block alphabet drawn in a 20-unit cap height with straight polylines.
# Each segment is an ordered path of vertices. Separate paths lift the pen.
OUTLINES = (
    [[(0,20),(7,0),(9,0),(16,20)],[(3,13),(13,13)]],  # A
    [[(0,0),(9,0),(12,1),(14,3),(14,7),(12,9),(9,10),(0,10),(10,10),(13,11),(15,14),(15,16),(13,19),(10,20),(0,20),(0,0)]],  # B
    [[(15,5),(13,2),(10,0),(5,0),(2,2),(0,6),(0,14),(2,18),(5,20),(10,20),(13,18),(15,15)]],  # C
    [[(0,0),(8,0),(12,1),(14,4),(15,8),(15,12),(14,16),(12,19),(8,20),(0,20),(0,0)]],  # D
    [[(13,0),(0,0),(0,20),(13,20)],[(0,10),(12,10)]],  # E
    [[(13,0),(0,0),(0,20)],[(0,10),(11,10)]],  # F
    [[(16,5),(14,2),(11,0),(6,0),(2,2),(0,6),(0,14),(2,18),(6,20),(11,20),(16,18),(16,11),(9,11)]],  # G
    [[(0,0),(0,20)],[(15,0),(15,20)],[(0,10),(15,10)]],  # H
    [[(0,0),(0,20)]],  # I
    [[(0,15),(1,18),(4,20),(7,20),(10,18),(11,15),(11,0)]],  # J
    [[(0,0),(0,20)],[(15,0),(0,14)],[(6,8),(15,20)]],  # K
    [[(0,0),(0,20),(12,20)]],  # L
    [[(0,20),(0,0),(2,0),(8,20),(9,20),(15,0),(17,0),(17,20)]],  # M
    [[(0,20),(0,0),(1,0),(14,20),(15,20),(15,0)]],  # N
    [[(8,0),(12,1),(15,4),(16,8),(16,12),(15,16),(12,19),(8,20),(4,19),(1,16),(0,12),(0,8),(1,4),(4,1),(8,0)]],  # O
    [[(0,20),(0,0),(9,0),(12,1),(14,4),(14,7),(12,10),(9,11),(0,11)]],  # P
    [[(8,0),(12,1),(15,4),(16,8),(16,12),(15,16),(12,19),(8,20),(4,19),(1,16),(0,12),(0,8),(1,4),(4,1),(8,0)],[(10,15),(18,21)]],  # Q
    [[(0,20),(0,0),(10,0),(13,1),(15,4),(15,7),(13,9),(10,10),(0,10)],[(7,10),(10,12),(16,20)]],  # R
    [[(14,5),(12,1),(8,0),(4,0),(1,2),(0,5),(1,7),(4,9),(11,11),(14,13),(15,16),(13,19),(9,20),(5,20),(2,19),(0,15)]],  # S
    [[(0,0),(16,0)],[(8,0),(8,20)]],  # T
    [[(0,0),(0,14),(1,18),(5,20),(10,20),(14,18),(15,14),(15,0)]],  # U
    [[(0,0),(7,20),(9,20),(16,0)]],  # V
    [[(0,0),(5,20),(6,20),(11,0),(12,0),(17,20),(18,20),(23,0)]],  # W
    [[(0,0),(15,20)],[(15,0),(0,20)]],  # X
    [[(0,0),(8,12),(16,0)],[(8,12),(8,20)]],  # Y
    [[(0,0),(14,0),(0,20),(15,20)]],  # Z
)


def blocks(thickness):
    for paths in OUTLINES:
        x = np.zeros((96, 96), np.uint8)
        for path in paths:
            cv.polylines(x, [np.int32(path)*3 + 12], False, 255, thickness, cv.LINE_AA)
        yield x


@lru_cache(maxsize=4)
def printed_templates(side, compressed=None):
    """Render stroke weights and letter heights at the available resolution."""
    if side == 32:
        patch, weights, heights, sigma = 24, (8, 13), (.38, .43, .48), 1.28
    else:
        patch, weights, heights, sigma = 14, (9, 14), (.4, .5), .85
    sx = sy = sigma
    if compressed is not None:
        # A camera pixel stretches more along the foreshortened axis
        # after perspective correction. Blur the reference in that axis.
        heights = (.40, .45, .50)
        sx, sy = (.035 * side, .055 * side)
        if compressed == "x":
            sx, sy = sy, sx
    tiles = []
    center = (patch - 1) / 2
    for thickness in weights:
        for height in heights:
            for glyph in blocks(thickness):
                x, y, w, h = cv.boundingRect(glyph)
                scale = side * height / h
                tx = center - scale * (x + (w-1)/2)
                ty = center - scale * (y + (h-1)/2)
                M = np.float32([[scale, 0, tx], [0, scale, ty]])
                tile = cv.warpAffine(glyph, M, (patch, patch))
                kernel = (0, 0) if compressed else (5, 5)
                tiles.append(cv.GaussianBlur(tile, kernel, sx, sigmaY=sy))
    return patch, unit_vectors(tiles)


def _patch_scores(ink, rows, cols, side, compressed=None, *, aligned=False):
    """NCC over offsets up to three pixels, always within the cell."""
    patch, bank = printed_templates(side, compressed)
    small = cv.resize(ink, (cols*side, rows*side), interpolation=cv.INTER_AREA)
    cells = small.reshape(rows, side, cols, side).transpose(0, 2, 1, 3)
    if side == 32:
        # Keep the better-resolved letters near the center and bound memory.
        cells = cells[:, :, 2:-2, 2:-2]
    windows = np.lib.stride_tricks.sliding_window_view(cells, (patch, patch), axis=(2, 3))
    if aligned:
        # Once orientation and scale are fixed, resample the central nine
        # offsets on each voting frame. Keep all offsets for the first read.
        y, x = windows.shape[2]//2, windows.shape[3]//2
        windows = windows[:, :, y-1:y+2, x-1:x+2]
    vectors = unit_vectors(windows.reshape(-1, patch, patch))
    scores = (vectors @ bank.T).reshape(rows*cols, -1, len(bank)//26, 26)
    return scores.max(axis=1)


def compressed_axis(corners, rows, cols):
    """Compare native camera pixels per cell along the two reading axes."""
    edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    dx, dy = edges[::2].mean()/cols, edges[1::2].mean()/rows
    if min(dx, dy) < .75 * max(dx, dy):
        return "x" if dx < dy else "y"
    return None


def print_scores(original, corrected, rows, cols, corners, *, aligned=False):
    """Use stroke intensity when binarization fragments faint print.

    Combine two background estimates at each template scale, so a single
    bright strip or a shadow boundary has less influence on a letter.
    """
    pitch = min(original.shape[0]/rows, original.shape[1]/cols)
    compressed = compressed_axis(corners, rows, cols)
    if compressed:
        # A local mean suppresses the slow shadow gradient without
        # eroding the few surviving pixels on the shorter axis.
        window = round(.6 * pitch) | 1
        ink = cv.subtract(cv.blur(original, (window, window)), original)
        return _patch_scores(ink, rows, cols, 32, compressed, aligned=aligned).max(axis=1)
    size = max(3, int(pitch*.45) | 1)
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (size, size))
    local = cv.morphologyEx(original, cv.MORPH_BLACKHAT, kernel)
    # Estimate sensor pixels per cell before the perspective enlargement.
    side = 32 if cv.contourArea(corners) >= rows * cols * 32**2 else 20
    first = _patch_scores(255 - corrected, rows, cols, side, aligned=aligned)
    second = _patch_scores(local, rows, cols, side, aligned=aligned)
    return ((first + second) * .5).max(axis=1)


def dense_print_scores(original, rows, cols, *, aligned=False):
    """Keep more detail when a dense grid shrinks the strokes in each cell."""
    pitch = min(original.shape[0] / rows, original.shape[1] / cols)
    size = max(3, int(pitch*.45) | 1)
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (size, size))
    ink = cv.morphologyEx(original, cv.MORPH_BLACKHAT, kernel)
    return _patch_scores(ink, rows, cols, 32, aligned=aligned).max(axis=1)


def recentered_scores(original, rows, cols, *, aligned=False):
    """Match grayscale strokes after rejecting off-center border fragments."""
    height, width = original.shape[0] // rows, original.shape[1] // cols
    size = int(min(height, width) * .42) | 1
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (size, size))
    ink = cv.morphologyEx(original, cv.MORPH_BLACKHAT, kernel)
    centered = np.zeros_like(ink)
    crossbars = np.zeros(rows * cols, dtype=bool)
    for r, c in np.ndindex(rows, cols):
        region = np.s_[r*height:(r+1)*height, c*width:(c+1)*width]
        tile = ink[region]
        _, mask = cv.threshold(tile, 0, 255, cv.THRESH_OTSU)
        count, labels, stats, centers = cv.connectedComponentsWithStats(mask)
        if count <= 1:
            continue
        x, y, w, h, area = stats[1:].T
        distance = np.linalg.norm(centers[1:] / (width, height) - .5, axis=1)
        valid = (w < width*.8) & (h < height*.8) & (distance < .33)
        if not valid.any():
            continue
        index = np.argmax(area * np.exp(-25*distance**2) * valid)
        # A horizontal cap is visible even if thresholding broke it
        # off from the stem. Measure the stroke widths on the raw ink.
        center = int(centers[index+1, 0])
        radius = round(width*.23)
        sample = tile[y[index]:y[index]+h[index], max(0,center-radius):center+radius+1]
        if len(sample) >= 6:
            widths = (sample > .38*sample.max()).sum(axis=1)
            top = widths[:len(sample)//2].max()
            bottom = np.median(widths[len(sample)//2:])
            crossbars[r*cols+c] = top >= 1.5*max(bottom, 1) and top >= .15*width
        # Include the soft edge of the glyph for normalized correlation.
        glyph = cv.dilate(np.uint8(labels == index+1), np.ones((7, 7), np.uint8)) * tile
        dx = (width-w[index])/2 - x[index]
        dy = (height-h[index])/2 - y[index]
        centered[region] = cv.warpAffine(glyph, np.float32([[1, 0, dx], [0, 1, dy]]),
                                         (width, height))
    tiles = extract_tiles(255-centered, rows, cols)
    soft = component_scores(tiles, blurred=True)
    scores = _patch_scores(centered, rows, cols, 32, aligned=aligned).max(axis=1)
    # Use an independently binarized glyph to resolve near ties.
    indices = np.arange(len(scores))
    choices = soft.argmax(axis=1)
    gaps = scores.max(axis=1) - scores[indices, choices]
    tied = (gaps < .018) & (soft.max(axis=1) > .72)
    scores[tied] = .8*scores[tied] + .2*soft[tied]
    # The crossbar makes a sans-serif T wider than an isolated stem.
    stem, crossbar = ord("I")-65, ord("T")-65
    wide = ((scores.argmax(axis=1) == stem) & crossbars
            & (scores[:, stem] - scores[:, crossbar] < .065))
    scores[wide, stem] -= .065
    return scores
