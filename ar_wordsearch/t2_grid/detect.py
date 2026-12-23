"""Find a regular grid inside a dark frame on a light sheet."""
from dataclasses import dataclass, replace
from functools import cached_property

import cv2 as cv
import numpy as np

from ..t1_input.preprocess import binarize, local_ink, prepare
from .candidates import bent_borders, broken_borders, candidates
from .curvature import (PageCurve, component_centers, estimate_curve,
                        quick_lattice, recover_crease, recover_curve, rectify, regular_lattice)

SIZE = 640
SQUARE = np.float32([[0, 0], [SIZE-1, 0], [SIZE-1, SIZE-1], [0, SIZE-1]])


@dataclass
class Grid:
    corners: np.ndarray
    gray: np.ndarray
    rows: int
    cols: int
    inverse: np.ndarray  # Initial perspective plane -> camera frame
    forward: np.ndarray  # Camera frame -> initial perspective plane
    recovered: bool = False
    curve: PageCurve | None = None


    @cached_property
    def padding_cells(self):
        """Include curved centers and their overlay strokes beyond the border chord."""
        if self.curve is None:
            return 0, 0
        size = np.array(self.gray.shape[::-1])
        pitch = size / (self.cols, self.rows)
        points = self.curve.centers.reshape(-1, 2)
        margin = np.maximum(-points.min(axis=0), points.max(axis=0)-(size-1)) + .36*pitch
        return tuple(np.ceil(np.maximum(0, margin)/pitch).astype(int))


def clockwise(quad):
    """Keep adjacent corners together, even if the sheet is turned."""
    pts = np.float32(quad).reshape(4, 2)
    offsets = pts - pts.mean(axis=0)
    angle = np.arctan2(offsets[:, 1], offsets[:, 0])
    pts = pts[np.argsort(angle)]
    return np.roll(pts, -int(pts.sum(axis=1).argmin()), axis=0).copy()


def count_bands(profile):
    """Each peak of ink represents a row (or column) of letters."""
    # Merge narrow gaps within a letter, e.g. between the two strokes of H.
    mask = (profile > max(2, 0.06 * profile.max())).astype(np.uint8)
    mask = cv.morphologyEx(mask[None, :], cv.MORPH_CLOSE, np.ones((1, 7), np.uint8))[0]
    changes = np.diff(np.r_[0, mask, 0].astype(int))
    starts, stops = np.where(changes == 1)[0], np.where(changes == -1)[0]
    centers = ((starts + stops) / 2)[stops - starts >= 5]
    if not 8 <= len(centers) <= 16:
        return None
    pitch = len(profile) / len(centers)
    expected = (np.arange(len(centers)) + 0.5) * pitch
    error = np.abs(centers - expected) / pitch
    if error.max() > 0.27:
        return None
    return len(centers), float(error.mean())


def _layout(gray, method):
    ink = local_ink(gray, layout=True) if method == "contrast" else binarize(gray, method, inverse=True)
    margin = round(len(gray) * .016)
    ink[:margin] = ink[-margin:] = 0
    ink[:, :margin] = ink[:, -margin:] = 0
    # The profiles have the same units as count_nonzero, without a full
    # temporary boolean array per axis.
    rows = count_bands(cv.reduce(ink, 1, cv.REDUCE_SUM, dtype=cv.CV_32S).ravel() / 255)
    cols = count_bands(cv.reduce(ink, 0, cv.REDUCE_SUM, dtype=cv.CV_32S).ravel() / 255)
    if not rows or not cols:
        return None
    # Two regular 1-D profiles alone can also come from a diagonal or sparse
    # icons. Most of the row/column intersections must actually contain ink.
    cells = cv.resize(ink, (cols[0], rows[0]), interpolation=cv.INTER_AREA)
    if np.mean((cells >= 3) & (cells < 155)) < .85:
        return None
    return rows[0], cols[0], rows[1] + cols[1]


def dimensions(gray):
    return _layout(gray, "local") or _layout(gray, "otsu")


def _refine(full, quad, scale):
    # Map pixel centres, including the half-pixel shift from INTER_AREA.
    corners = (clockwise(quad) + .5) * np.float32(scale) - .5
    initial = corners.copy()
    cv.cornerSubPix(full, corners, (3, 3), (-1, -1),
                    (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 20, .03))
    if not cv.isContourConvex(corners) or np.max(np.abs(corners - initial)) > 5:
        corners = initial
    return corners


def _passes(frame):
    # Keep ink and window sizes comparable in landscape and portrait views.
    height, width = frame.shape[:2]
    ratio = width / max(height, width)
    small, small_scale = prepare(frame, cv, max_width=max(1, round(640 * ratio)))
    yield small, small_scale, "local"
    yield small, small_scale, "otsu"
    # Retry a faint line with more pixels only after both fast masks fail.
    if width > small.shape[1]:
        large, scale = prepare(frame, cv, max_width=max(1, round(1280 * ratio)))
        yield large, scale, "local"
    # Only after the normal passes fail. Keep the small plane's own scale.
    yield small, small_scale, "broken"
    yield small, small_scale, "contrast"


def _build_grid(full, corners, transform, gray, rows, cols, recovered, curve):
    width = height = SIZE
    if rows != cols:
        pitch = SIZE // max(rows, cols)
        width, height = cols*pitch, rows*pitch
        scale = np.array([width-1, height-1]) / (SIZE-1)
        transform = np.diag([*scale, 1]) @ transform
        if curve is not None:
            curve = replace(curve, coefficients=curve.coefficients * scale,
                            centers=np.float32(curve.centers * scale))
    inverse = np.linalg.inv(transform)
    if curve is not None:
        gray = rectify(full, inverse, curve, (width, height))
    elif rows != cols:
        gray = cv.warpPerspective(full, transform, (width, height))
    return Grid(corners, gray, rows, cols, inverse, transform, recovered, curve)


def refine_dense_grid(frame, grid):
    """Try a stronger lattice fit when a dense square looked flat at first."""
    curve = quick_lattice(grid.gray, grid.rows, grid.cols)
    if curve is not None:
        # A good flat alignment can read the original warp immediately.
        x, y = np.meshgrid((np.arange(grid.cols)+.5)*SIZE/grid.cols-.5,
                           (np.arange(grid.rows)+.5)*SIZE/grid.rows-.5)
        offsets = curve.centers - np.stack((x,y), axis=-1)
        if np.percentile(np.abs(offsets), 90) < .045*SIZE/max(grid.rows,grid.cols):
            return None
    full = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    if curve is None:
        curve = recover_curve(full, grid.forward, SIZE, expected=(grid.rows, grid.cols))
    if curve is None:
        return None
    return _build_grid(full, grid.corners, grid.forward, None, grid.rows, grid.cols, True, curve)


def detect(frame, *, diagnostics=None):
    """Local contrast for both border and layout, original pixels for reading."""
    if diagnostics is not None:
        diagnostics.update(attempts=[], selected=None)
    full = None
    checked = []
    recovery_candidates = []
    for plane, scale, method in _passes(frame):
        recovery = method in ("broken", "contrast")
        if method == "contrast":
            ink = local_ink(plane)
            quads = (candidates(ink) + broken_borders(ink))[:6]
            # Previously rejected corners can have usable text in this mask.
            checked = []
        else:
            ink = binarize(plane, "local" if recovery else method, inverse=True)
            quads = broken_borders(ink) if recovery else candidates(ink)
        if diagnostics is not None:
            step = dict(width=plane.shape[1], mask=method, quads=len(quads), checked=0)
            diagnostics["attempts"].append(step)
        best, best_error = None, float("inf")
        for quad in quads:
            if full is None:
                full = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            corners = _refine(full, quad, scale)
            # Each warp already tests both layout masks. A second pass may
            # find the same corners, especially on an empty phone or page.
            if any(np.max(np.abs(prev - corners)) < 1.5 for prev in checked):
                continue
            checked.append(corners)
            transform = cv.getPerspectiveTransform(corners, SQUARE)
            gray = cv.warpPerspective(full, transform, (SIZE, SIZE))
            if diagnostics is not None:
                step["checked"] += 1
            layout = _layout(gray, "contrast") if method == "contrast" else dimensions(gray)
            if method == "broken" and layout is None:
                layout = _layout(gray, "local_strong")
            # A curled sheet can have an excellent outline but split or
            # overlapping ink bands. Fit geometry from the ink positions.
            curve = None
            if layout is None or layout[2] > .045:
                ink_centers = component_centers(local_ink(gray, layout=True))
                curve = estimate_curve(gray, layout[:2] if layout is not None else None,
                                       components=ink_centers)
                if layout is None and curve is None and .88*14**2 <= len(ink_centers) <= 1.15*16**2:
                    # Dense rows can merge in the ink projection at an angle.
                    # Accept a period only if the independent 2-D fit supports it.
                    curve = regular_lattice(gray, points=ink_centers)
            if curve is not None:
                layout = curve.rows, curve.cols, 2 * curve.error
            if layout is None:
                if recovery and not any(np.max(np.abs(prev - corners)) < 4
                                        for prev, _ in recovery_candidates):
                    recovery_candidates.append((corners, transform))
                continue
            rows, cols, error = layout
            if error < best_error:
                best_error = error
                best = corners, transform, gray, rows, cols, recovery, curve
                # Mean displacement below 6% of a cell per axis is a good fit.
                if error < .12:
                    break
        if best is not None:
            grid = _build_grid(full, *best)
            if diagnostics is not None:
                diagnostics["curved"] = grid.curve is not None
                diagnostics["selected"] = f"{method}@{plane.shape[1]} {grid.rows}x{grid.cols}"
            return grid
    # A thin, faint edge may be split into several disconnected pieces.
    # Retry a lower threshold, but require a well-supported letter lattice.
    faint = cv.adaptiveThreshold(plane, 255, cv.ADAPTIVE_THRESH_MEAN_C,
                                 cv.THRESH_BINARY_INV, 31, 4)
    if diagnostics is not None:
        step = dict(width=plane.shape[1], mask="faint", quads=0, checked=0)
        diagnostics["attempts"].append(step)
    outlines = (candidates(faint) + broken_borders(faint))[:6]
    if diagnostics is not None:
        step["quads"] = len(outlines)
    for outline in outlines:
        if full is None:
            full = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        corners = _refine(full, outline, scale)
        transform = cv.getPerspectiveTransform(corners, SQUARE)
        gray = cv.warpPerspective(full, transform, (SIZE, SIZE))
        if diagnostics is not None:
            step["checked"] += 1
        curve = regular_lattice(gray)
        if curve is not None:
            if diagnostics is not None:
                diagnostics.update(curved=True, selected=f"faint {curve.rows}x{curve.cols}")
            return _build_grid(full, corners, transform, None, curve.rows, curve.cols, True, curve)
    # The fingertip can join the frame to a much larger contour. A short
    # local window preserves the thin inner rim beside that interruption.
    fine = cv.adaptiveThreshold(plane, 255, cv.ADAPTIVE_THRESH_MEAN_C,
                                cv.THRESH_BINARY_INV, 15, 3)
    inner = bent_borders(fine)
    if inner and diagnostics is not None:
        step = dict(width=plane.shape[1], mask="inner", quads=len(inner), checked=0)
        diagnostics["attempts"].append(step)
    for outline in reversed(inner):
        if full is None:
            full = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        corners = _refine(full, outline, scale)
        transform = cv.getPerspectiveTransform(corners, SQUARE)
        gray = cv.warpPerspective(full, transform, (SIZE, SIZE))
        if diagnostics is not None:
            step["checked"] += 1
        curve = regular_lattice(gray)
        if curve is not None:
            if diagnostics is not None:
                diagnostics.update(curved=True, selected=f"inner {curve.rows}x{curve.cols}")
            return _build_grid(full, corners, transform, None, curve.rows, curve.cols, True, curve)
    for corners, transform in recovery_candidates:
        curve = recover_curve(full, transform, SIZE)
        if curve is not None:
            if diagnostics is not None:
                diagnostics["curved"] = True
                diagnostics["selected"] = f"lattice {curve.rows}x{curve.cols}"
            return _build_grid(full, corners, transform, None, curve.rows, curve.cols, True, curve)
    # A folded outline can bulge past its corner-to-corner chord. Sample
    # beyond that chord and verify the geometry on the original ink.
    outlines = bent_borders(faint)
    if not outlines:
        return None
    if full is None:
        full = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    if diagnostics is not None:
        diagnostics["attempts"].append(dict(width=plane.shape[1], mask="fold",
                                             quads=len(outlines), checked=0))
    pad = round(SIZE*.08)
    translate = np.float64([[1, 0, pad], [0, 1, pad], [0, 0, 1]])
    for outline in reversed(outlines):
        corners = _refine(full, outline, scale)
        transform = cv.getPerspectiveTransform(corners, SQUARE)
        gray = cv.warpPerspective(full, translate @ transform, (SIZE+2*pad,) * 2,
                                  borderMode=cv.BORDER_REPLICATE)
        if diagnostics is not None:
            diagnostics["attempts"][-1]["checked"] += 1
        curve = recover_crease(gray, pad)
        if curve is not None:
            if diagnostics is not None:
                diagnostics.update(curved=True, selected=f"crease {curve.rows}x{curve.cols}")
            return _build_grid(full, corners, transform, None, curve.rows, curve.cols, True, curve)
    return None
