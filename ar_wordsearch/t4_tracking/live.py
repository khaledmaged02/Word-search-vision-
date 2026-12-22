"""Stateful video recognition. Coordinates stay relative to the locked frame."""
from concurrent.futures import ThreadPoolExecutor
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
from .occlusion import appearance, foreground_mask, ink_signature, sample_grid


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
    # Every candidate comes from observed pixels. Keep the more coherent
    # complete reading if two aligned views erased an exact path.
    exact_before = {(word, m.cells) for word, hits in result.matches.items() for m in hits}
    exact_after = {(word, m.cells) for word, hits in voted.matches.items() for m in hits}
    return voted if exact_before <= exact_after else result


def acquire_grid(frame):
    grid = detect(frame)
    if grid is not None and grid.curve is None and grid.rows == grid.cols >= 15:
        grid = refine_dense_grid(frame, grid) or grid
    return grid


class LiveSolver:
    def __init__(self, words, *, background=False):
        self.words = words
        self.detections = 0
        self.read_count = 0
        self.frame_number = 0
        self.epoch = 0
        self.pending = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grid") if background else None
        self.reset()

    def close(self):
        if self.worker is not None:
            self.worker.shutdown(wait=True, cancel_futures=True)

    def reset(self):
        # A running task may finish later. Its generation will be rejected.
        self.epoch += 1
        if self.pending is not None and self.pending[2].cancel():
            self.pending = None
        self.state = "SEARCH"
        self.tracker = self.grid = self.solution = None
        self.reference = self.reference_color = self.occlusion = None
        self.planes = []
        self.hidden = None
        self.motion = np.eye(3)
        self.delay = 0
        self.notice = ""
        self.timings = {}

    def lock(self, frame, gray, scale, grid, solution=None):
        self.grid = grid
        self.tracker = GridTracker(gray, grid.corners, scale)
        rectified = sample_grid(frame, grid, np.eye(3))
        pixels = cv.cvtColor(rectified, cv.COLOR_BGR2GRAY).astype(np.float32)
        self.reference = ink_signature(pixels, grid.rows, grid.cols)
        self.reference_color = appearance(rectified)
        self.occlusion = None
        self.planes.clear()
        self.solution = solution
        self.state = "TRACK" if solution is not None else "LOCK"
        self.notice = ""

    def lose(self):
        self.reset()
        self.state = "LOST"
        self.notice = "Looking for the sheet"

    @staticmethod
    def _timed(function, *args):
        start = perf_counter()
        value = function(*args)
        return value, (perf_counter()-start)*1000

    def _job(self, name, function, args, context=None):
        """One task at a time, with no queue of past video frames."""
        if self.worker is None:
            value, ms = self._timed(function, *args)
            return value, ms, context
        if self.pending is None:
            future = self.worker.submit(self._timed, function, *args)
            self.pending = name, self.epoch, future, context
            return None
        previous_name, epoch, future, previous_context = self.pending
        if not future.done():
            return None
        self.pending = None
        if epoch != self.epoch or previous_name != name:
            return None
        value, ms = future.result()
        return value, ms, previous_context

    def _search(self, frame, gray, scale):
        if self.delay:
            self.delay -= 1
            return
        launching = self.pending is None
        task = self._job("grid", acquire_grid, (frame,), (frame, gray, scale))
        if launching:
            self.detections += 1
        if task is None:
            self.notice = "Finding the grid"
            return
        grid, self.timings["grid"], (origin, small, origin_scale) = task
        if grid is None:
            self.delay = 5
            self.notice = "Show the complete border"
        elif small.shape == gray.shape and origin_scale == scale:
            self.lock(origin, small, origin_scale, grid)
            if origin is not frame and not self._follow(frame, gray):
                self.lose()

    def _follow(self, frame, gray):
        started = perf_counter()
        motion = self.tracker.advance(gray)
        if motion is None:
            return False
        self.motion = motion
        rectified = sample_grid(frame, self.grid, motion)
        pixels = cv.cvtColor(rectified, cv.COLOR_BGR2GRAY).astype(np.float32)
        signature = ink_signature(pixels, self.grid.rows, self.grid.cols)
        correlation = (self.reference * signature).sum(axis=2)
        self.hidden = correlation < .42
        # A different sheet can leave the outer border in the same place.
        interior = correlation[1:-1, 1:-1]
        replaced = ((interior > .80).mean() < .32 and self.tracker.error > .45)
        if self.hidden.mean() > .45 or np.median(correlation) < .54 or replaced:
            return False
        self.occlusion = foreground_mask(self.reference_color, appearance(rectified), self.occlusion)
        self.timings["track"] = (perf_counter()-started)*1000
        return True

    def _read(self, frame):
        words = self.words(self.grid.rows, self.grid.cols) if callable(self.words) else self.words
        if not words:
            self.lose()
            self.delay = 10
            self.notice = "Unknown sample. Use your own list."
            return

        reading = self.pending is not None and self.pending[:2] == ("read", self.epoch)
        if reading:
            if self.hidden.mean() > .08:
                # The worker may finish while a hand covers the sheet.
                # Keep following its pose. Only reveal the result when safe.
                self.notice = "Reading, keep the grid uncovered"
                return
        else:
            # One blurred frame should not erase other recent observations.
            self.planes = [(at, sharp) for at, sharp in self.planes if self.frame_number-at <= 12]
            limit = 3.2 if self.grid.rows >= 15 and self.grid.cols >= 15 else 2.5
            if self.tracker.displacement > limit or self.hidden.mean() > .08:
                self.state = "LOCK"
                self.notice = "Hold the sheet still and uncovered"
                return
            plane = aligned_plane(frame, self.grid, self.motion)
            if not sharp_enough(plane, self.grid.rows, self.grid.cols):
                self.state = "LOCK"
                self.notice = "Waiting for a sharp frame"
                return
            self.planes.append((self.frame_number, plane))
            self.state = "READ"
            self.notice = f"Stable views {len(self.planes)}/3"
            if len(self.planes) < 3:
                return

        task = self._job("read", stable_solution,
                         (self.grid, tuple(plane for _, plane in self.planes), tuple(words)))
        self.planes.clear()
        if task is None:
            self.state = "READ"
            self.notice = "Reading letters"
            return
        self.solution, self.timings["read"], _ = task
        self.read_count += 1
        self.state = "TRACK"
        self.notice = ""

    def update(self, frame, gray, scale):
        self.frame_number += 1
        self.timings = {}
        if self.pending is not None:
            _, epoch, future, _ = self.pending
            if epoch != self.epoch and future.done():
                self.pending = None
        if self.state == "LOST":
            self.state = "SEARCH"
        if self.state == "SEARCH":
            self._search(frame, gray, scale)
            return frame
        if not self._follow(frame, gray):
            self.lose()
            return frame
        if self.state in ("LOCK", "READ"):
            self._read(frame)
            if self.solution is None:
                return frame
        draw = perf_counter()
        output = self.solution.render(frame, motion=self.motion, occlusion=self.occlusion)
        self.timings["draw"] = (perf_counter()-draw)*1000
        return output
