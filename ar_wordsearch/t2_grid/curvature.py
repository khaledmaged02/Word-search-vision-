"""Residual page deformation after the four-corner perspective transform.

Infer a smooth coordinate correction from the positions of ink components.
This works on a single image and uses neither a word list nor reference text.
"""
from dataclasses import dataclass
from functools import lru_cache

import cv2 as cv
import numpy as np

from ..t1_input.preprocess import binarize, local_ink


@dataclass
class PageCurve:
    rows: int
    cols: int
    coefficients: np.ndarray
    centers: np.ndarray  # row, column -> (x,y) in the initial perspective warp
    error: float         # residual distance in cell units


def _groups(values, extent):
    """Split the projection of component centers at inter-cell gaps."""
    order = np.argsort(values)
    cuts = np.flatnonzero(np.diff(values[order]) > .021 * extent) + 1
    groups = [part for part in np.split(order, cuts) if len(part) >= 5]
    if not 8 <= len(groups) <= 16:
        return None
    centers = np.array([np.median(values[g]) for g in groups])
    pitch = extent / len(groups)
    if np.max(np.abs(np.diff(centers) / pitch - 1)) > .5:
        return None
    if np.max(np.abs(centers / pitch - np.arange(len(groups)) - .5)) > 1.4:
        return None
    return centers


def _basis(x, y):
    """Terms up to degree four in normalized image coordinates."""
    return np.stack((np.ones_like(x), x, y, x*x, x*y, y*y,
                     x**3, x*x*y, x*y*y, y**3,
                     x**4, x**3*y, x*x*y*y, x*y**3, y**4), axis=-1)


def _locations(rows, cols):
    return np.meshgrid((np.arange(cols) + .5)*2/cols - 1,
                       (np.arange(rows) + .5)*2/rows - 1)


def component_centers(ink):
    """Return bounding-box centers of components sized like a letter."""
    _, _, stats, _ = cv.connectedComponentsWithStats(ink, 8)
    _, _, w, h, area = stats.T
    # In the normalized 640-pixel square, 8..16 rows give a 40..80 px pitch.
    mask = ((w >= 3) & (h >= 3) & (np.maximum(w, h) >= 10)
            & (h < 62) & (w < 62) & (area >= 35))
    boxes = stats[mask]
    return boxes[:, :2] + (boxes[:, 2:4] - 1) / 2


def _omits_outer_line(points, centers, size):
    """Reject a fit that leaves a regular line of ink inside the frame."""
    rows, cols = centers.shape[:2]
    pitch = np.asarray(size) / (cols, rows)
    for grid in (centers, centers.swapaxes(0, 1)):
        for edge, neighbor in ((grid[0], grid[1]), (grid[-1], grid[-2])):
            expected = 2 * edge - neighbor
            inside = ((expected >= 0) & (expected < size)).all(axis=1)
            if inside.mean() < .75:
                continue
            distances = np.linalg.norm((expected[:, None] - points) / pitch, axis=2)
            if np.mean(inside & (distances.min(axis=1) < .24)) >= .75:
                return True
    return False


def estimate_curve(gray, expected=None, *, components=None):
    """Reject underconstrained, sparse or irregular arrangements."""
    height, width = gray.shape
    if components is None:
        components = component_centers(local_ink(gray, layout=True))
    # A broken frame can leave a row of small blobs against the crop edge.
    points = components[(components.min(axis=1) > 10)
                        & (components.max(axis=1) < min(gray.shape)-11)]
    if len(points) < 56:
        return None
    xs = _groups(points[:, 0], width)
    ys = _groups(points[:, 1], height)
    if xs is None or ys is None:
        return None
    rows, cols = len(ys), len(xs)
    if expected is not None and (rows, cols) != expected:
        return None
    # Use only cells with one unambiguous component, then discard outliers.
    indices = np.stack([np.abs(points[:, i, None] - axis).argmin(axis=1)
                        for i, axis in enumerate((xs, ys))], axis=1)
    ids = indices[:, 0] + cols * indices[:, 1]
    keep = np.bincount(ids)[ids] == 1
    pitch = np.array([width / cols, height / rows])
    targets = (indices + .5) * pitch - .5
    basis = _basis(*((indices + .5) * 2 / [cols, rows] - 1).T)
    # Higher-order terms can follow a local bend on dense boards. On
    # smaller boards limit the fit to a cubic to avoid chasing noise.
    if keep.sum() < 8 * basis.shape[1]:
        basis = basis[:, :10]
    for _ in range(2):
        if keep.sum() < .88 * rows * cols:
            return None
        coeff, _, rank, _ = np.linalg.lstsq(basis[keep], (points - targets)[keep], rcond=None)
        if rank != basis.shape[1]:
            return None
        errors = np.linalg.norm((basis @ coeff + targets - points) / pitch, axis=1)
        keep &= errors < .115
    if keep.sum() < .88 * rows * cols or errors[keep].mean() > .055:
        return None
    # A phone or a sheet outline may enclose the title as a spurious
    # row. Require support on every axis even after rejecting outliers.
    support = np.bincount(ids[keep], minlength=rows*cols).reshape(rows, cols)
    if min(support.mean(0).min(), support.mean(1).min()) < .6:
        return None
    u, v = _locations(rows, cols)
    offset = _basis(u, v)[..., :len(coeff)] @ coeff
    shift = offset / pitch
    # Disallow folded or wildly stretched cells. Skip a nearly flat sheet.
    if (np.max(np.abs(shift)) > 1.4 or
            any(np.abs(np.diff(shift, axis=i)).max() > .52 for i in (0, 1))):
        return None
    if expected is not None:
        # A uniformly inset printed grid only needs its homography. The
        # first three terms are translation and linear scale/shear.
        nonlinear = np.max(np.abs(coeff[3:]) / pitch)
        # A single displaced cell is not evidence of curvature when the
        # residual is mostly linear (e.g. glare near a screen corner).
        if nonlinear < .035 or (nonlinear < .12 and np.percentile(np.abs(shift), 90) < .08):
            return None
    centers = (np.stack((u, v), axis=-1) + 1) * [width/2, height/2] - .5 + offset
    if _omits_outer_line(components, centers, (width, height)):
        return None
    return PageCurve(rows, cols, coeff, centers.astype(np.float32), float(errors[keep].mean()))


def _axis_seeds(points, axis, known_count=None):
    """Rank possible counts using gently bowed, near-uniform grid lines."""
    along, across = points[:, axis], points[:, 1-axis]
    middle, cross, shift, stretch = np.meshgrid(
        np.arange(-64, 65, 16), np.arange(-32, 33, 32),
        np.arange(-24, 25, 12), np.arange(-48, 49, 24),
    )
    middle, cross, shift, stretch = (value.reshape(-1, 1) / 320
                                     for value in (middle, cross, shift, stretch))
    bend = middle + cross * across
    uniform = along
    # Undo the proposed bow so rounding gives an initial cell assignment.
    for _ in range(3):
        uniform = (along - shift - bend * (1 - uniform**2)) / (1 + stretch)
    ranked = []
    counts_to_try = (known_count,) if known_count is not None else range(8, 17)
    for count in counts_to_try:
        indices = np.rint((uniform + 1) * count / 2 - .5).astype(int).clip(0, count - 1)
        center = (indices + .5) * 2 / count - 1
        predicted = center * (1 + stretch) + shift + bend * (1 - center**2)
        error = np.minimum(np.abs(predicted - along) * count / 2, .48)
        # A low distance alone can favor an assignment shifted by one cell.
        # Prefer seeds that distribute components across the full axis.
        slots = indices + count * np.arange(len(indices))[:, None]
        counts = np.bincount(slots.ravel(), minlength=len(indices)*count).reshape(-1, count)
        occupancy = counts * count / len(points)
        loss = np.mean(error**2, axis=1) + .1 * np.mean((occupancy - 1)**2, axis=1)
        best = loss.argmin()
        ranked.append((loss[best], count, indices[best]))
    return sorted(ranked, key=lambda candidate: candidate[0])[:4]


def _fit_lattice(points, size, rows, cols, assignments):
    """Fit a smooth lattice, retaining at most one component per cell."""
    u, v = _locations(rows, cols)
    basis = _basis(u, v).reshape(rows*cols, -1)[:, :15 if rows*cols >= 120 else 10]
    targets = (np.column_stack((u.ravel(), v.ravel())) + 1) * size / 2 - .5
    pitch = np.array([size / cols, size / rows])
    predicted = targets
    for tolerance in (np.inf, .23, .16, .13):
        if np.isfinite(tolerance):
            dx = (predicted[None,:,0] - points[:,None,0]) / pitch[0]
            dy = (predicted[None,:,1] - points[:,None,1]) / pitch[1]
            assignments = (dx*dx + dy*dy).argmin(axis=1)
        residuals = np.linalg.norm((predicted[assignments] - points) / pitch, axis=1)
        nearest = np.argsort(residuals, kind="stable")
        _, unique = np.unique(assignments[nearest], return_index=True)
        keep = nearest[unique]
        keep = keep[residuals[keep] < tolerance]
        if len(keep) < .82 * rows * cols:
            return None
        ids = assignments[keep]
        coeff, _, rank, _ = np.linalg.lstsq(basis[ids], points[keep] - targets[ids], rcond=None)
        if rank != basis.shape[1]:
            return None
        predicted = targets + basis @ coeff
    support = np.bincount(ids, minlength=rows*cols).reshape(rows, cols)
    residual = float(np.linalg.norm((predicted[ids] - points[keep]) / pitch, axis=1).mean())
    offsets = ((predicted - targets) / pitch).reshape(rows, cols, 2)
    if (len(keep) < .88 * rows * cols or residual > .055
            or min(support.mean(0).min(), support.mean(1).min()) < .6
            or np.abs(offsets).max() > 1.4
            or any(np.abs(np.diff(offsets, axis=i)).max() > .55 for i in (0, 1))):
        return None
    centers = predicted.reshape(rows, cols, 2).astype(np.float32)
    if _omits_outer_line(points, centers, (size, size)):
        return None
    return len(keep), PageCurve(rows, cols, coeff, centers, residual)


def regular_lattice(gray, *, points=None):
    """Use the dominant projection periods to seed a nearly regular lattice."""
    size = gray.shape[0]
    if points is None:
        points = component_centers(local_ink(gray, layout=True))
    if len(points) < 56:
        return None
    periods = np.arange(8, 17)
    # A true period concentrates the ink near half-integer cell centers.
    phases = 2*np.pi*(points[:, :, None]+.5)*periods/size
    strength = np.abs(np.exp(1j*phases).mean(axis=0))
    # Curvature can shift one projection's peak by a band. Try other
    # counts with comparable support, then check every row and column.
    ranked = np.argsort(-strength, axis=1)
    for x in ranked[0, :3]:
        for y in ranked[1, :3]:
            cols, rows = int(periods[x]), int(periods[y])
            if not .88 <= len(points)/(rows*cols) <= 1.15:
                continue
            counts = np.array([cols, rows])
            ids = np.clip(np.floor((points+.5)*counts/size).astype(int), 0, counts-1)
            fit = _fit_lattice(points, size, rows, cols, ids[:, 0] + cols*ids[:, 1])
            if fit is not None:
                return fit[1]
    return None


def recover_curve(full, transform, size, expected=None):
    """Find a lattice when strong page curvature merges projected ink bands."""
    # A bent side can extend beyond the straight chord joining its corners.
    pad = round(size * .075)
    translate = np.float64([[1, 0, pad], [0, 1, pad], [0, 0, 1]])
    gray = cv.warpPerspective(full, translate @ transform, (size + 2*pad,) * 2,
                              borderMode=cv.BORDER_REPLICATE)
    for ink in (local_ink(gray, layout=True), binarize(gray, "local_strong", inverse=True)):
        points = component_centers(ink) - pad
        if len(points) < 56:
            continue
        normalized = (points + .5) * 2 / size - 1
        fits = []
        rows_hint, cols_hint = expected or (None, None)
        columns = _axis_seeds(normalized, 0, cols_hint)
        lines = _axis_seeds(normalized, 1, rows_hint)
        for _, cols, x in columns:
            for _, rows, y in lines:
                if len(points) >= .88 * rows * cols:
                    fit = _fit_lattice(points, size, rows, cols, x + cols*y)
                    if fit is not None:
                        fits.append(fit)
        if fits:
            return max(fits, key=lambda fit: (fit[0], -fit[1].error))[1]
    return None


@lru_cache(maxsize=1)
def _sampling_basis():
    return _basis(*_locations(64, 64))


def rectify(full, inverse, curve, plane_size):
    """Sample the original pixels directly, including ink outside a bent edge."""
    small = np.float32(_sampling_basis()[..., :len(curve.coefficients)] @ curve.coefficients)
    width, height = plane_size
    coords = cv.resize(small, plane_size, interpolation=cv.INTER_LINEAR)
    coords[:, :, 0] += np.arange(width, dtype=np.float32)
    coords[:, :, 1] += np.arange(height, dtype=np.float32)[:, None]
    camera = cv.perspectiveTransform(coords, inverse)
    return cv.remap(full, camera, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
