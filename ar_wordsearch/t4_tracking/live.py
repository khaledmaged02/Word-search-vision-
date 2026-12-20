"""Stateful video recognition. Coordinates stay relative to the locked frame."""
from dataclasses import replace
from time import perf_counter

import cv2 as cv
import numpy as np

from ..still import _solve_grid, mark_uncertain
from ..t1_input.preprocess import flatten_lighting
from ..t2_grid import build_neighbors
from ..t2_grid.curvature import rectify
from ..t2_grid.detect import detect, refine_dense_grid
from ..t3_words.print_match import dense_print_scores, print_scores, recentered_scores
from ..t3_words.reader import (check_close_scores, component_scores, extract_tiles,
                               ranked_readings, rotate_tiles)
from ..t3_words.search import find_exact
from .tracker import GridTracker


def sharp_enough(plane, rows, cols):
    """Compare second and first derivatives at a fixed number of pixels per cell."""
    gray = cv.resize(plane, (cols*16, rows*16), interpolation=cv.INTER_AREA)[6:-6, 6:-6]
    gray = cv.GaussianBlur(gray, (3, 3), .65)
    horizontal = cv.Sobel(gray, cv.CV_32F, 1, 0).var()
    vertical = cv.Sobel(gray, cv.CV_32F, 0, 1).var()
    energy = horizontal + vertical
    return (energy > 75 and min(horizontal, vertical) > .12*energy
            and cv.Laplacian(gray, cv.CV_32F).var() > .024*energy)


def aligned_plane(frame, grid, motion):
    full = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    size = grid.gray.shape[::-1]
    if grid.curve is not None:
        return rectify(full, motion @ grid.inverse, grid.curve, size)
    return cv.warpPerspective(full, grid.forward @ np.linalg.inv(motion), size)


def read_again(plane, grid, turns, method):
    """Reuse the selected orientation and template family without searching again."""
    rows, cols = (grid.cols, grid.rows) if turns % 2 else (grid.rows, grid.cols)
    raw = np.rot90(plane, turns)
    gray = flatten_lighting(plane, grid.rows, grid.cols, recovered=grid.recovered)
    if method == "centered":
        scores = recentered_scores(raw, rows, cols)
    elif method == "dense":
        scores = dense_print_scores(raw, rows, cols)
    else:
        tiles = rotate_tiles(extract_tiles(gray, grid.rows, grid.cols), turns)
        sharp = check_close_scores(tiles, component_scores(tiles))
        if method == "components":
            scores = sharp
        elif method == "blurred":
            scores = component_scores(tiles, blurred=True)
        else:
            scores = print_scores(raw, np.rot90(gray, turns), rows, cols,
                                  np.roll(grid.corners, -turns, axis=0))
            scores[~sharp.any(axis=1)] = 0
            if method in ("combined", "components+gray"):
                soft = component_scores(tiles, blurred=True)
                if method == "combined":
                    scores = .7*scores + .3*np.maximum(sharp, soft)
                else:
                    reliable = ((sharp.argmax(axis=1) == soft.argmax(axis=1))
                                & (soft.max(axis=1) > .72) & (scores.max(axis=1) < .80))
                    scores[reliable] = soft[reliable]
    return ranked_readings(scores, rows, cols)


def vote(first, second, third):
    """A two-out-of-three majority wins. Resolve three-way ties with the first view."""
    def choose(a, b, c):
        if b.letters[0] == c.letters[0] != a.letters[0] and b.letters[0] != "?":
            return max((b, c), key=lambda reading: reading.scores[0])
        return a
    return tuple(tuple(choose(*items) for items in zip(*row)) for row in zip(first, second, third))


def stable_solution(grid, planes, words):
    diagnostics = {}
    base = replace(grid, gray=planes[0])
    result = _solve_grid(base, words, diagnostics)
    other = [read_again(p, grid, result.turns, diagnostics["reader"]) for p in planes[1:]]
    readings = vote(result.readings, *other)
    board = tuple("".join(item.letters[0] for item in row) for row in readings)
    if board == result.board:
        return result
    neighbors = build_neighbors(len(board), len(board[0]))
    matches = {word: find_exact(board, word, neighbors) for word in words}
    voted = replace(result, readings=readings, board=board, matches=matches, uncertain={})
    mark_uncertain(voted, neighbors, result.readings)
    return voted


def cell_signatures(frame, grid, motion):
    """Compare normalized ink in small patches in the original warp coordinates."""
    rows, cols = grid.rows, grid.cols
    width, height = grid.gray.shape[::-1]
    scale = np.diag([cols*12/width, rows*12/height, 1.])
    transform = scale @ grid.forward @ np.linalg.inv(motion)
    small = cv.warpPerspective(frame, transform, (cols*12, rows*12))
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY).astype(np.float32)
    detail = cv.blur(gray, (7, 7)) - gray
    cells = detail.reshape(rows, 12, cols, 12).transpose(0, 2, 1, 3).reshape(rows, cols, -1)
    cells -= cells.mean(axis=2, keepdims=True)
    return cells / np.maximum(1., np.linalg.norm(cells, axis=2, keepdims=True))


class LiveSolver:
    def __init__(self, words):
        self.words = words
        self.detections = 0
        self.read_count = 0
        self.reset()

    def reset(self):
        self.state = "SEARCH"
        self.tracker = self.grid = self.solution = None
        self.reference = None
        self.planes = []
        self.hidden = None
        self.motion = np.eye(3)
        self.delay = 0
        self.notice = ""
        self.timings = {}

    def lock(self, frame, gray, scale, grid, solution=None):
        self.grid = grid
        self.tracker = GridTracker(gray, grid.corners, scale)
        self.reference = cell_signatures(frame, grid, np.eye(3))
        self.planes.clear()
        self.solution = solution
        self.state = "TRACK" if solution is not None else "LOCK"
        self.notice = ""

    def lose(self):
        self.reset()
        self.state = "LOST"
        self.notice = "Looking for the sheet"

    def update(self, frame, gray, scale):
        self.timings = {}
        started = perf_counter()
        if self.state == "LOST":
            self.state = "SEARCH"
        if self.state == "SEARCH":
            if self.delay:
                self.delay -= 1
                return frame
            self.detections += 1
            grid = detect(frame)
            if grid is not None and grid.curve is None and grid.rows == grid.cols >= 15:
                grid = refine_dense_grid(frame, grid) or grid
            self.timings["grid"] = (perf_counter()-started)*1000
            if grid is None:
                self.delay = 5
                self.notice = "Show the complete border"
                return frame
            self.lock(frame, gray, scale, grid)
            return frame

        motion = self.tracker.advance(gray)
        if motion is None:
            self.lose()
            return frame
        self.motion = motion
        signature = cell_signatures(frame, self.grid, motion)
        correlation = (self.reference * signature).sum(axis=2)
        self.hidden = correlation < .42
        # A new puzzle changes most of the letter strokes, even when the
        # border remains in place. Drop the old drawing immediately.
        if self.hidden.mean() > .45 or np.median(correlation) < .54:
            self.lose()
            return frame
        self.timings["track"] = (perf_counter()-started)*1000
        if self.state in ("LOCK", "READ"):
            if self.tracker.displacement > 2.5 or self.hidden.mean() > .08:
                self.planes.clear()
                self.state = "LOCK"
                self.notice = "Hold the sheet still and uncovered"
                return frame
            plane = aligned_plane(frame, self.grid, motion)
            if not sharp_enough(plane, self.grid.rows, self.grid.cols):
                self.planes.clear()
                self.state = "LOCK"
                self.notice = "Waiting for a sharp frame"
                return frame
            self.planes.append(plane)
            self.state = "READ"
            self.notice = f"Stable views {len(self.planes)}/3"
            if len(self.planes) < 3:
                return frame
            start_read = perf_counter()
            words = self.words(self.grid.rows, self.grid.cols) if callable(self.words) else self.words
            if not words:
                self.lose()
                self.notice = "Unknown sample. Use your own list."
                return frame
            self.solution = stable_solution(self.grid, self.planes, words)
            self.read_count += 1
            self.planes.clear()
            self.timings["read"] = (perf_counter()-start_read)*1000
            self.state = "TRACK"
            self.notice = ""
        draw = perf_counter()
        output = self.solution.render(frame, motion=motion, hidden=self.hidden)
        self.timings["draw"] = (perf_counter()-draw)*1000
        return output

