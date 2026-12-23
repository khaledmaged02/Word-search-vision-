"""Stateful video recognition. Coordinates stay relative to the locked frame."""
from collections import deque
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
from .occlusion import (MASK_SAMPLES_PER_CELL, appearance, foreground_mask,
                        ink_signature, sample_grid)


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
    if method == "centered":
        scores = recentered_scores(raw, rows, cols, aligned=True)
    elif method == "dense":
        scores = dense_print_scores(raw, rows, cols, aligned=True)
    else:
        gray = flatten_lighting(plane, grid.rows, grid.cols, recovered=grid.recovered)
        tiles = rotate_tiles(extract_tiles(gray, grid.rows, grid.cols), turns)
        sharp = check_close_scores(tiles, component_scores(tiles))
        if method == "components":
            scores = sharp
        elif method == "blurred":
            scores = component_scores(tiles, blurred=True)
        else:
            scores = print_scores(raw, np.rot90(gray, turns), rows, cols,
                                  np.roll(grid.corners, -turns, axis=0), aligned=True)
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
    # Start with the sharpest aligned observation so a soft first frame
    # cannot dictate the template family and orientation for the vote.
    def sharpness(plane):
        small = cv.resize(plane, (grid.cols*16, grid.rows*16), interpolation=cv.INTER_AREA)
        return cv.Laplacian(cv.GaussianBlur(small, (3, 3), .65), cv.CV_32F).var()

    planes = sorted(planes, key=sharpness, reverse=True)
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


def warm_templates():
    """Build reusable glyph banks while the camera starts streaming."""
    from ..t3_words.reader import templates, blurred_templates
    from ..t3_words.print_match import printed_templates
    templates()
    blurred_templates()
    for side in (20, 32):
        printed_templates(side, None)


class LiveSolver:
    def __init__(self, words, *, background=False):
        self.words = words
        self.detections = 0
        self.read_count = 0
        self.frame_number = 0
        self.epoch = 0
        self.pending = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grid") if background else None
        if self.worker is not None:
            self.worker.submit(warm_templates)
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
        self.lock_view = self.lock_scale = None
        self.initial_cover = None
        self.clear_frames = 0
        self.reference = self.reference_color = self.occlusion = None
        self.planes = []
        self.hidden = None
        self.motion = np.eye(3)
        self.mask_motion = self.motion
        self.delay = 0
        self.failed_view = None
        self.search_views = deque(maxlen=25)
        self.notice = ""
        self.timings = {}

    def lock(self, frame, gray, scale, grid, solution=None):
        self.grid = grid
        self.tracker = GridTracker(gray, grid.corners, scale)
        self.lock_view = gray
        self.lock_scale = scale
        rectified = sample_grid(frame, grid, np.eye(3))
        pixels = cv.cvtColor(rectified, cv.COLOR_BGR2GRAY).astype(np.float32)
        self.reference = ink_signature(pixels, grid.rows, grid.cols)
        self.mask_motion = np.eye(3)
        self.reference_color = appearance(rectified)
        # A finger already present at lock has no background difference.
        # Remember substantial colour outliers inside the printed frame.
        self.initial_cover = None
        self.clear_frames = 0
        if solution is None:
            chroma = self.reference_color.color[:, :, 1:].astype(np.int16)
            paper = np.median(chroma[::8, ::8], axis=(0, 1))
            colored = np.uint8(np.max(np.abs(chroma-paper), axis=2) >= 14)
            colored = cv.morphologyEx(colored, cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
            xpad, ypad = grid.padding_cells
            y = ypad*MASK_SAMPLES_PER_CELL + 2
            x = xpad*MASK_SAMPLES_PER_CELL + 2
            colored[:y] = colored[-y:] = 0
            colored[:, :x] = colored[:, -x:] = 0
            if cv.countNonZero(colored) >= MASK_SAMPLES_PER_CELL**2//4:
                self.initial_cover = colored.astype(bool)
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
        self.search_views.append((self.frame_number, gray))
        if self.delay:
            self.delay -= 1
            if self.failed_view is None:
                return
            newest = cv.resize(gray, (64,36), interpolation=cv.INTER_AREA)
            # Retry promptly when the operator changes pose after a miss.
            # At rest, continue using the normal detection cooldown.
            if cv.absdiff(self.failed_view, newest).mean() < 5.:
                return
            self.delay = 0
        launching = self.pending is None
        task = self._job("grid", acquire_grid, (frame,), (frame, gray, scale, self.frame_number))
        if launching:
            self.detections += 1
        if task is None:
            self.notice = "Finding the grid"
            return
        grid, self.timings["grid"], (origin, small, origin_scale, origin_number) = task
        if grid is None:
            self.delay = 5
            self.failed_view = cv.resize(small, (64,36), interpolation=cv.INTER_AREA)
            self.notice = "Show the complete border"
        elif small.shape == gray.shape and origin_scale == scale:
            self.lock(origin, small, origin_scale, grid)
            if origin is not frame:
                recent = [view for number, view in self.search_views
                          if origin_number < number < self.frame_number and view.shape == gray.shape]
                indices = sorted({len(recent)//3, 2*len(recent)//3})
                between = [recent[index] for index in indices if recent]
                if not self._follow(frame, gray, between):
                    self.lose()
            self.search_views.clear()

    def _follow(self, frame, gray, between=()):
        started = perf_counter()
        motion = self.tracker.advance(gray)
        if motion is None and between:
            # The worker may have taken several frames to finish detection.
            for view in between:
                self.tracker.advance(view)
            motion = self.tracker.advance(gray)
        if motion is None and self.solution is not None:
            # Recover features lost progressively under fingers. Verify the
            # sheet signature below before showing any previous result.
            fresh = GridTracker(self.lock_view, self.grid.corners, self.lock_scale)
            motion = fresh.advance(gray)
            if motion is not None:
                self.tracker = fresh
        if motion is None:
            return False
        self.motion = motion
        # The hand belongs to the current exposure. Pose filtering is for
        # the drawn paths only, otherwise moving letters look like occluders.
        rectified = sample_grid(frame, self.grid, self.tracker.raw_motion)
        pixels = cv.cvtColor(rectified, cv.COLOR_BGR2GRAY).astype(np.float32)
        signature = ink_signature(pixels, self.grid.rows, self.grid.cols)
        correlation = (self.reference * signature).sum(axis=2)
        self.hidden = correlation < .42
        # A different sheet can leave the outer border in the same place.
        interior = correlation[1:-1, 1:-1]
        # Measure identity on visible cells. A hand over the centre can
        # hide almost half the interior while covering only 25% of the page.
        visible = interior[interior >= .42]
        replaced = (not visible.size or
                    ((visible > .80).mean() < .32 and self.tracker.error > .45))
        if self.hidden.mean() > .45 or np.median(correlation) < .54 or replaced:
            return False
        if self.initial_cover is not None and self.solution is not None:
            chroma = cv.cvtColor(rectified, cv.COLOR_BGR2YCrCb)[:, :, 1:]
            paper = np.median(chroma[::8, ::8], axis=(0, 1))
            residual = np.abs(chroma[self.initial_cover]-paper).max(axis=1)
            clear = (residual < 9).mean() > .80 and self.tracker.displacement < 2.5
            self.clear_frames = self.clear_frames+1 if clear else 0
            if self.clear_frames >= 3:
                # Re-read once at the verified pose, keeping the old overlay
                # while the new observations are collected and voted.
                self.reference = signature
                self.reference_color = appearance(rectified)
                self.initial_cover = None
                self.planes.clear()
                self.state = "LOCK"
        self.occlusion = foreground_mask(self.reference_color, rectified, self.occlusion)
        self.mask_motion = self.tracker.raw_motion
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
            # Allow small hand tremor if most printed cells still align.
            limit = 3.2 if self.grid.rows >= 15 and self.grid.cols >= 15 else 2.5
            if self.hidden.mean() < .04 and self.tracker.error < .55:
                limit *= 1.5
            if self.tracker.displacement > limit or self.hidden.mean() > .08:
                self.state = "LOCK"
                self.notice = "Hold the sheet still and uncovered"
                return
            plane = aligned_plane(frame, self.grid, self.mask_motion)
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
        output = self.solution.render(frame, motion=self.motion, occlusion=self.occlusion,
                                      mask_motion=self.mask_motion)
        self.timings["draw"] = (perf_counter()-draw)*1000
        return output
