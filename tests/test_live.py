"""Exercise the state machine, occlusion handling and cell voting."""
from pathlib import Path
from threading import Event
from unittest.mock import patch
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

    def test_oblique_finger_edge_is_smooth_at_camera_resolution(self):
        from ar_wordsearch.t5_overlay.draw import _edge_alpha
        y, x = np.indices((160, 260))
        boundary = 39.5 + .27*x
        hand = y > boundary
        frame = np.where(hand[..., None], np.uint8([88, 135, 188]), np.uint8([182, 181, 178]))
        coarse = cv.resize(np.uint8(hand)*255, (65, 40), interpolation=cv.INTER_NEAREST)
        alpha = _edge_alpha(frame, cv.resize(coarse, (260, 160)))
        # Integrated coverage measures edge position with subpixel precision.
        offset = 160 - alpha.sum(axis=0) - boundary[0] - .5
        self.assertLess(offset[12:-12].std(), .35)
        self.assertGreater(alpha[y > boundary+4].min(), .98)
        self.assertLess(alpha[y < boundary-4].max(), .02)

    def test_shifted_letters_and_dark_pen(self):
        from ar_wordsearch.t4_tracking.occlusion import appearance, foreground_mask
        paper = sheet(self.board)[124:924, 72:872]
        raw = cv.resize(paper, (192, 192), interpolation=cv.INTER_AREA)
        reference = appearance(raw)
        for shift in (1, 2, 3):
            moved = cv.warpAffine(raw, np.float32([[1, 0, shift], [0, 1, 1]]),
                                  (192, 192), borderMode=cv.BORDER_REPLICATE)
            self.assertIsNone(foreground_mask(reference, moved))
        covered = raw.copy()
        cv.line(covered, (0, 10), (130, 10), (32, 32, 32), 6)
        mask = foreground_mask(reference, covered)
        self.assertIsNotNone(mask)
        self.assertTrue(mask[10, 5:125].all())
        self.assertIsNone(foreground_mask(reference, raw, mask))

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

    def test_finger_present_at_lock_triggers_one_read_after_uncovering(self):
        page = sheet(self.board)
        cv.line(page, (420, 860), (430, 690), (85, 130, 189), 72)
        covered = simulate(page)
        for _ in range(6):
            self.step(covered)
        self.assertEqual(self.live.state, "TRACK")
        self.assertFalse(self.live.solution.matches["LEVEL"])
        for _ in range(12):
            self.step(self.frame)
            self.assertTrue(self.live.solution.matches["PIXEL"])
        self.assertTrue(self.live.solution.matches["CODE"])
        self.assertTrue(self.live.solution.matches["LEVEL"])
        self.assertEqual(self.live.read_count, 2)
        self.assertEqual(self.live.detections, 1)

    def test_moving_fingers_keep_visible_paths(self):
        for _ in range(5):
            self.step(self.frame)
        initial = self.live.solution
        for index in range(32):
            translation = np.float32([[1, 0, 12*np.sin(index*.18)],
                                      [0, 1, 7*np.sin(index*.25)]])
            frame = cv.warpAffine(self.frame, translation, (1280, 720))
            hand = np.zeros(frame.shape[:2], np.uint8)
            x = 620 + int(174*np.sin(index*.2))
            for shift in (-1, 0, 1):
                start = x+58*shift, 700
                end = x+58*shift+35, 315+42*abs(shift)
                cv.line(hand, start, end, 255, 40)
            alpha = cv.blur(hand, (9, 1)).astype(np.float32)[:, :, None]/255.
            covered = np.uint8(frame*(1-alpha) + np.float32([94, 128, 169])*alpha)
            output = self.step(covered)
            self.assertEqual(self.live.state, "TRACK")
            self.assertIs(self.live.solution, initial)
            core = cv.erode(hand, np.ones((13, 13), np.uint8)) > 0
            difference = cv.absdiff(output, covered).max(axis=2)
            self.assertFalse((difference[core] > 4).any())
            self.assertGreater(np.count_nonzero(difference > 4), 1000)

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


    def test_slow_detection_does_not_block_updates_and_reset_discards_result(self):
        started, release = Event(), Event()
        grid = detect(self.frame)
        live = LiveSolver(self.live.words, background=True)

        def detect_once(_):
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release the detector")
            return grid

        try:
            with patch("ar_wordsearch.t4_tracking.live.acquire_grid", side_effect=detect_once) as acquire:
                gray, scale = prepare(self.frame, cv)
                np.testing.assert_array_equal(live.update(self.frame, gray, scale), self.frame)
                self.assertTrue(started.wait(2))
                np.testing.assert_array_equal(live.update(self.frame, gray, scale), self.frame)
                self.assertEqual(acquire.call_count, 1)
                old_result = live.pending[2]
                live.reset()
                release.set()
                old_result.result(timeout=3)
                # The completed task belonged to the old sheet generation.
                live.update(self.frame, gray, scale)
                self.assertEqual(live.state, "SEARCH")
                self.assertIsNone(live.solution)
        finally:
            release.set()
            live.close()

    def test_partially_covered_cells_keep_the_visible_tint(self):
        for _ in range(5):
            self.step(self.frame)
        paper = sheet(self.board)
        mask = np.zeros(paper.shape[:2], np.uint8)
        mask[134:161, 130:510] = 255
        mask[195:223, 130:510] = 255
        paper[mask != 0] = (85,130,189)
        covered = simulate(paper)
        out = self.step(covered)
        self.assertEqual(self.live.state, "TRACK")
        self.assertIsNotNone(self.live.occlusion)
        actual = cv.inRange(covered, (83,128,187),(87,132,191))
        inside = cv.erode(actual, np.ones((5,5), np.uint8)) > 0
        self.assertGreater(inside.sum(), 1000)
        np.testing.assert_array_equal(out[inside], covered[inside])
        self.assertGreater(cv.countNonZero(self.live.occlusion), 0)
        self.assertLess(float((self.live.occlusion>0).mean()), .20)
        solution = self.live.solution
        # The true mask keeps more of the solution visible than discarding
        # the four whole cells crossed by both strips.
        hidden_cells = np.zeros((8,8), bool)
        hidden_cells[0,1:5] = True
        blocked = solution.render(covered, motion=self.live.motion, hidden=hidden_cells)
        win = (cv.absdiff(out,covered).max(2)>3) & (cv.absdiff(blocked,covered).max(2)==0)
        self.assertGreater(win.sum(), 100)

    def test_blurred_frame_does_not_discard_recent_sharp_views(self):
        self.step(self.frame)  # LOCK
        self.step(self.frame)  # first acceptable view
        with patch("ar_wordsearch.t4_tracking.live.sharp_enough", return_value=False):
            self.step(self.frame)
        self.assertEqual(self.live.state, "LOCK")
        self.step(self.frame)
        self.step(self.frame)
        self.assertEqual(self.live.state, "TRACK")
        self.assertTrue(self.live.solution.matches["CAMERA"])
