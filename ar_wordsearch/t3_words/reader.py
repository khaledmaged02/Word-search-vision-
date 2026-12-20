"""Printed uppercase English letters. No training and no external OCR."""
from dataclasses import dataclass
from functools import lru_cache
from string import ascii_uppercase

import cv2 as cv
import numpy as np

FONTS = (cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX,
         cv.FONT_HERSHEY_COMPLEX, cv.FONT_HERSHEY_TRIPLEX)


@dataclass(frozen=True)
class Reading:
    letters: str        # Three different letters in descending score order
    scores: tuple       # Similarities, not calibrated probabilities


def isolate(gray):
    """Find the largest ink component and center it on a 32 x 32 canvas."""
    _, mask = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
    n, labels, stats, centers = cv.connectedComponentsWithStats(mask, 8)
    tile = np.zeros((32, 32), np.uint8)
    if n < 2:
        return tile
    areas = stats[1:, cv.CC_STAT_AREA]
    i = 1 + np.argmax(areas)
    # A bent frame can leave a large L-shaped fragment on the cell rim.
    # Prefer a complete inner glyph when the biggest component hits a rim.
    if n > 2:
        left, top, widths, heights, _ = stats[1:].T
        inner = ((left > 0) & (top > 0) & (left + widths < gray.shape[1])
                 & (top + heights < gray.shape[0]))
        if not inner[i-1] and np.any(inner & (areas > .025 * gray.size)):
            distances = np.linalg.norm(centers[1:] / gray.shape[::-1] - .5, axis=1)
            i = 1 + np.argmax(areas * inner * np.exp(-12 * distances**2))
    x, y, w, h, area = stats[i]
    if area < .007 * gray.size:
        return tile
    glyph = (labels[y:y+h, x:x+w] == i).astype(np.uint8) * 255
    ratio = 28 / max(w, h)
    w, h = max(1, round(w * ratio)), max(1, round(h * ratio))
    x, y = (32-w)//2, (32-h)//2
    tile[y:y+h, x:x+w] = cv.resize(glyph, (w, h), interpolation=cv.INTER_AREA)
    return cv.GaussianBlur(tile, (3, 3), .7)


def unit_vectors(tiles):
    # Zero-mean normalized vectors. A dot product now gives NCC.
    values = np.asarray(tiles, np.float32).reshape(len(tiles), -1)
    values -= values.mean(axis=1, keepdims=True)
    return values / np.maximum(1e-6, np.linalg.norm(values, axis=1, keepdims=True))


@lru_cache(maxsize=1)
def templates():
    tiles = []
    for letter in ascii_uppercase:
        for font in FONTS:
            img = np.full((96, 96), 255, np.uint8)
            cv.putText(img, letter, (15, 70), font, 2.2, 0, 4, cv.LINE_AA)
            tiles.append(isolate(img))
    return unit_vectors(tiles)


@lru_cache(maxsize=1)
def blurred_templates():
    """Simulate reduced focus with several stroke widths, without training."""
    tiles = []
    for letter in ascii_uppercase:
        for font in FONTS:
            for thickness in (4, 7, 10):
                img = np.full((96, 96), 255, np.uint8)
                cv.putText(img, letter, (15, 70), font, 2.2, 0, thickness, cv.LINE_AA)
                blurred = cv.GaussianBlur(img, (0, 0), 3)
                tiles.append(isolate(blurred))
    return unit_vectors(tiles)


def extract_tiles(gray, rows, cols):
    height, width = gray.shape
    tiles = []
    for r in range(rows):
        for c in range(cols):
            y1, y2 = round((r + .10)*height/rows), round((r + .90)*height/rows)
            x1, x2 = round((c + .10)*width/cols), round((c + .90)*width/cols)
            tiles.append(isolate(gray[y1:y2, x1:x2]))
    return np.asarray(tiles).reshape(rows, cols, 32, 32)


def rotate_tiles(tiles, turns):
    """Rotate the grid and its glyphs without segmenting the same ink again."""
    if not turns:
        return tiles
    board = np.rot90(tiles, turns, axes=(0, 1))
    rotated = np.rot90(board, turns, axes=(2, 3)).copy()
    # isolate() rounds an odd spare pixel to the bottom/right. A rotation
    # can put it on the top/left, shifting NCC by a full pixel.
    for axis, other in ((2, 3), (3, 2)):
        occupied = rotated.any(axis=other)
        leading = occupied.argmax(axis=-1)
        trailing = occupied[:, :, ::-1].argmax(axis=-1)
        shift = leading > trailing
        rotated[shift] = np.roll(rotated[shift], -1, axis=axis-1)
    return rotated


def component_scores(tiles, *, blurred=False):
    bank = blurred_templates() if blurred else templates()
    vectors = unit_vectors(tiles.reshape(-1, 32, 32))
    return (vectors @ bank.T).reshape(len(vectors), 26, -1).max(axis=2)


def check_close_scores(tiles, scores):
    """Recheck a near tie such as O/D with wider strokes before word search."""
    best_two = np.partition(scores, -2, axis=1)[:, -2:]
    best, second = best_two[:, 1], best_two[:, 0]
    ids = np.flatnonzero((best >= .90) & (best - second < .015))
    if not len(ids):
        return scores
    wide = component_scores(tiles.reshape(-1, 32, 32)[ids], blurred=True)
    alternatives = np.partition(wide, -2, axis=1)[:, -2:]
    # The second observation must confidently favor one of the tied letters.
    use = ((alternatives[:, 1] > best[ids] + .02)
           & (alternatives[:, 1] - alternatives[:, 0] > .03)
           & (scores[ids, wide.argmax(axis=1)] >= second[ids]))
    result = scores.copy()
    result[ids[use]] = wide[use]
    return result


def ranked_readings(scores, rows, cols):
    results = []
    for s in scores:
        if not s.any():
            results.append(Reading("?", (0.0,)))
            continue
        order = np.argsort(-s)[:3]
        results.append(Reading(''.join(ascii_uppercase[i] for i in order),
                               tuple(float(s[i]) for i in order)))
    return tuple(tuple(results[r*cols:(r+1)*cols]) for r in range(rows))


def read(gray, rows, cols):
    tiles = extract_tiles(gray, rows, cols)
    return ranked_readings(component_scores(tiles), rows, cols)
