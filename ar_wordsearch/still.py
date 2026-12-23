"""Read one image and produce a solution in the detected coordinate system."""
from dataclasses import dataclass, field
from functools import cached_property
from time import perf_counter

import cv2 as cv
import numpy as np

from .t1_input.preprocess import flatten_lighting
from .t2_grid import build_neighbors
from .t2_grid.detect import detect, refine_dense_grid, Grid
from .t3_words.reader import (check_close_scores, extract_tiles, rotate_tiles,
                              component_scores, ranked_readings)
from .t3_words.print_match import dense_print_scores, print_scores, recentered_scores
from .t3_words.search import find_exact
from .t3_words.uncertain import consistent_paths, find_uncertain
from .t5_overlay.draw import make_layer, apply_layer


@dataclass
class Solution:
    grid: Grid
    turns: int
    readings: tuple
    board: tuple
    matches: dict
    inverse: np.ndarray
    uncertain: dict = field(default_factory=dict)

    def plane_size(self):
        """Return width and height in the selected reading orientation."""
        height, width = self.grid.gray.shape
        return (height, width) if self.turns % 2 else (width, height)

    def cell_centers(self):
        """Return every cell center in original camera pixels, after rotation."""
        if self.grid.curve is not None:
            centers = np.rot90(self.grid.curve.centers, self.turns).copy()
            return cv.perspectiveTransform(centers, self.grid.inverse)
        rows, cols = len(self.board), len(self.board[0])
        width, height = self.plane_size()
        points = np.stack(np.meshgrid((np.arange(cols)+.5)*width/cols,
                                      (np.arange(rows)+.5)*height/rows), axis=-1)
        return cv.perspectiveTransform(np.float32(points), self.inverse)

    @cached_property
    def curve_padding(self):
        cells_x, cells_y = self.grid.padding_cells
        width, height = self.grid.gray.shape[::-1]
        return round(cells_x*width/self.grid.cols), round(cells_y*height/self.grid.rows)

    def _layer(self, focus):
        centers = None
        size = self.plane_size()
        if self.grid.curve is not None:
            px, py = self.curve_padding
            centers = np.rot90(self.grid.curve.centers, self.turns) + (px, py)
            width, height = self.grid.gray.shape[::-1]
            size = width+2*px, height+2*py
        return make_layer(self.board, self.matches, focus, plane_size=size,
                          centers=centers, uncertain=self.uncertain)

    @cached_property
    def layer(self):
        return self._layer(None)

    def render(self, frame, focus=None, *, motion=None, hidden=None, occlusion=None, mask_motion=None):
        inverse = self.inverse
        if self.grid.curve is not None:
            px, py = self.curve_padding
            inverse = self.grid.inverse @ np.float64([[1, 0, -px], [0, 1, -py], [0, 0, 1]])
            if hidden is not None:
                xpad, ypad = self.grid.padding_cells
                hidden = np.pad(hidden, ((ypad, ypad), (xpad, xpad)))
        else:
            if hidden is not None:
                hidden = np.rot90(hidden, self.turns)
            if occlusion is not None:
                occlusion = np.rot90(occlusion, self.turns)
        mask_inverse = mask_motion @ inverse if mask_motion is not None else None
        if motion is not None:
            inverse = motion @ inverse
        ink = self.layer if focus is None else self._layer(focus)
        return apply_layer(frame, ink, inverse, hidden, occlusion=occlusion, mask_inverse=mask_inverse)


def solve(frame, words, timings=None, *, diagnostics=None):
    start = perf_counter()
    grid = detect(frame, diagnostics=diagnostics)
    located = perf_counter()
    if timings is not None:
        timings["grid"] = (located - start) * 1000
    if grid is None:
        return None
    # The optional sample runner supplies word lists only after detection.
    # Custom puzzles always use their explicitly loaded list.
    if callable(words):
        words = words(grid.rows, grid.cols)
    words = tuple(words)
    result = _solve_grid(grid, words, diagnostics)
    exact = {word for word, hits in result.matches.items() if hits}
    refinement_ms = 0.0
    if grid.curve is None and grid.rows == grid.cols >= 15 and len(set(words) - exact) >= 2:
        before_refinement = perf_counter()
        refined = refine_dense_grid(frame, grid)
        refinement_ms = (perf_counter() - before_refinement) * 1000
        if refined is not None:
            refined_diagnostics = {}
            alternative = _solve_grid(refined, words, refined_diagnostics)
            revised = {word for word, hits in alternative.matches.items() if hits}
            if len(revised) > len(exact) and exact <= revised | alternative.uncertain.keys():
                result = alternative
                if diagnostics is not None:
                    diagnostics.update(refined_diagnostics, curved=True,
                                       selected=f"lattice {refined.rows}x{refined.cols}")
    if timings is not None:
        timings["grid"] += refinement_ms
        timings["read_and_search"] = (perf_counter() - located) * 1000 - refinement_ms
    return result


def _solve_grid(grid, words, diagnostics):
    gray = flatten_lighting(grid.gray, grid.rows, grid.cols, recovered=grid.recovered)
    if diagnostics is not None:
        diagnostics["flattened"] = gray is not grid.gray
    tiles = extract_tiles(gray, grid.rows, grid.cols)
    solutions = []
    geometry = {}
    searches = {}
    height, width = grid.gray.shape
    # Map each CCW-rotated reading plane back to the original perspective plane.
    undo = np.float64((
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((0, -1, width-1), (1, 0, 0), (0, 0, 1)),
        ((-1, 0, width-1), (0, -1, height-1), (0, 0, 1)),
        ((0, 1, 0), (-1, 0, height-1), (0, 0, 1)),
    ))

    def consider(k, scores, method):
        rows, cols = (grid.cols, grid.rows) if k % 2 else (grid.rows, grid.cols)
        readings = ranked_readings(scores, rows, cols)
        board = tuple(''.join(item.letters[0] for item in row) for row in readings)
        if (rows, cols) not in geometry:
            geometry[rows, cols] = build_neighbors(rows, cols)
        neighbors = geometry[rows, cols]
        if board not in searches:
            searches[board] = {word: find_exact(board, word, neighbors) for word in words}
        matches = searches[board]
        inverse = grid.inverse @ undo[k]
        found = sum(bool(hits) for hits in matches.values())
        similarity = float(scores.max(axis=1).mean())
        solutions.append(((found, similarity), Solution(grid, k, readings, board, matches, inverse), method))

    # Rotate the cells AND the glyphs. Each cell is segmented only once.
    oriented = []
    for k in range(4):
        plane = rotate_tiles(tiles, k)
        scores = check_close_scores(plane, component_scores(plane))
        oriented.append((plane, scores))
        consider(k, scores, "components")

    def winner():
        return max(solutions, key=lambda candidate: candidate[0])

    (found, quality), primary, _ = winner()
    if found < len(set(words)):
        k = primary.turns
        plane, sharp = oriented[k]
        soft = component_scores(plane, blurred=True)
        consider(k, soft, "blurred")
        if quality < .92:
            # Match the original intensity pattern as a second observation
            # when connected components are unreliable. Never edit letters
            # to fit a word. Every candidate is a complete reading.
            original = np.rot90(grid.gray, k)
            extra = print_scores(original, np.rot90(gray, k), *plane.shape[:2],
                                 np.roll(grid.corners, -k, axis=0))
            extra[~sharp.any(axis=1)] = 0
            consider(k, extra, "gray")
            fused = .7 * extra + .3 * np.maximum(sharp, soft)
            consider(k, fused, "combined")
            def try_improvement(scores, name):
                # Prefer additional exact matches. Keep the existing
                # reading on a tie to avoid trading away previous hits.
                count = winner()[0][0]
                scores[~sharp.any(axis=1)] = 0
                consider(k, scores, name)
                if solutions[-1][0][0] <= count:
                    solutions.pop()

            if max(plane.shape[:2]) >= 15:
                try_improvement(dense_print_scores(original, *plane.shape[:2]), "dense")
            if min(plane.shape[:2]) >= 14 and winner()[0][0] < len(set(words)):
                centered = recentered_scores(original, *plane.shape[:2])
                try_improvement(centered, "centered")
                # Two independent component readings can recover a stroke
                # obscured by the rim of a warped cell.
                reliable = ((sharp.argmax(axis=1) == soft.argmax(axis=1))
                            & (soft.max(axis=1) > .72) & (extra.max(axis=1) < .80))
                if reliable.any():
                    corrected = extra.copy()
                    corrected[reliable] = soft[reliable]
                    try_improvement(corrected, "components+gray")
    _, result, method = winner()
    # Keep approximate matches separate. They cannot influence orientation,
    # template selection or the exact letters returned by the reader.
    neighbors = geometry[len(result.board), len(result.board[0])]
    second_method = "components" if method == "blurred" else "blurred"
    corroboration = next((s.readings for _, s, m in solutions
                          if s.turns == result.turns and m == second_method), None)
    mark_uncertain(result, neighbors, corroboration)
    if diagnostics is not None:
        diagnostics["reader"] = method
    return result


def mark_uncertain(result, neighbors, corroboration):
    confirmed = {cell for hits in result.matches.values() for hit in hits for cell in hit.cells}
    for word, hits in result.matches.items():
        if not hits:
            likely = find_uncertain(result.readings, word.upper(), neighbors, confirmed, corroboration)
            if likely:
                result.uncertain[word] = likely
    result.uncertain = consistent_paths(result.uncertain)


def solve_file(path, words, output):
    if path.resolve() == output.resolve():
        raise ValueError("Choose a different output path to preserve your input.")
    if output.suffix.lower() != '.png':
        raise ValueError("Use a .png output file.")
    pixels = np.frombuffer(path.read_bytes(), np.uint8)
    frame = cv.imdecode(pixels, cv.IMREAD_COLOR) if pixels.size else None
    if frame is None:
        raise ValueError("Could not decode the image.")
    solution = solve(frame, words)
    if solution is None:
        raise ValueError("No regular grid detected. Check the border, lighting and angle.")
    print(*solution.board, sep='\n')
    for word, hits in solution.matches.items():
        if word in solution.uncertain:
            path = solution.uncertain[word][0]
            print(word, "UNCERTAIN", path.start, path.end)
        else:
            print(word, (hits[0].start, hits[0].end) if hits else "NOT FOUND")
    ok, encoded = cv.imencode(".png", solution.render(frame))
    if not ok:
        raise OSError("Could not encode the result.")
    output.write_bytes(encoded.tobytes())
    print("Saved", output)
