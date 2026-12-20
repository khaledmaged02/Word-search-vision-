"""Exercise the state machine, occlusion handling and cell voting."""
from pathlib import Path
import unittest

try:
    import cv2 as cv
    import numpy as np
except ImportError:
    cv = None

if cv is not None:
    from ar_wordsearch.practice import sheet, simulate
    from ar_wordsearch.t1_input.preprocess import prepare
    from ar_wordsearch.t3_words.reader import Reading
    from ar_wordsearch.t3_words.search import load_board, load_words
    from ar_wordsearch.t4_tracking.live import LiveSolver, vote, sharp_enough
    from ar_wordsearch.t2_grid.detect import detect

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(cv is None, "OpenCV required")
class LiveTests(unittest.TestCase):
    def setUp(self):
        self.board = load_board(ROOT / "example/grid.txt")
        self.frame = simulate(sheet(self.board))
        self.live = LiveSolver(load_words(ROOT / "words.txt"))

    def step(self, frame):
        gray, scale = prepare(frame, cv)
        return self.live.update(frame, gray, scale)

    def test_vote_requires_a_majority(self):
        def reading(ch):
            return ((Reading(ch, (.85,)),),)
        a, b, c = map(reading, "ABC")
        self.assertEqual(vote(a,b,b), b)
        self.assertEqual(vote(a,b,c), a)
        self.assertEqual(vote(a,reading("?"),reading("?")), a)

    def test_blur_and_static_tracking(self):
        grid = detect(self.frame)
        self.assertTrue(sharp_enough(grid.gray, 8, 8))
        self.assertFalse(sharp_enough(cv.blur(grid.gray, (47, 1)), 8, 8))
        states = []
        for _ in range(15):
            self.step(self.frame)
            states.append(self.live.state)
        self.assertEqual(states[:4], ["LOCK", "READ", "READ", "TRACK"])
        self.assertEqual(self.live.detections, 1)
        self.assertEqual(self.live.read_count, 1)
        self.assertEqual(self.live.solution.board, self.board)
        self.assertIs(self.live.solution.layer, self.live.solution.layer)
        blank = np.full_like(self.frame, 174)
        np.testing.assert_array_equal(self.step(blank), blank)
        self.assertEqual(self.live.state, "LOST")
        self.step(blank)
        self.assertEqual(self.live.state, "SEARCH")

    def test_change_sheet_without_moving_border(self):
        for _ in range(5):
            self.step(self.frame)
        replacement = tuple(row[::-1] for row in self.board[::-1])
        new_frame = simulate(sheet(replacement))
        for _ in range(12):
            self.step(new_frame)
        self.assertEqual(self.live.state, "TRACK")
        self.assertEqual(self.live.solution.board, replacement)
        self.assertGreaterEqual(self.live.detections, 2)

    def test_occlusion_and_reappearance(self):
        for _ in range(5):
            self.step(self.frame)
        paper = sheet(self.board)
        paper[324:724, 272:672] = (85, 130, 189)
        covered = simulate(paper)
        out = self.step(covered)
        self.assertEqual(self.live.state, "TRACK")
        mask = cv.inRange(covered, (83, 128, 187), (87, 132, 191))
        inside = cv.erode(mask, np.ones((9,9), np.uint8)) > 0
        self.assertGreater(inside.sum(), 10000)
        np.testing.assert_array_equal(out[inside], covered[inside])
        self.assertTrue(self.live.hidden[2:6,2:6].all())
        self.step(self.frame)
        self.assertEqual(self.live.state, "TRACK")
        self.assertFalse(self.live.hidden.any())

