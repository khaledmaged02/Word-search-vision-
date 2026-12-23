"""Grid regression tests. Private photos never ship with the project."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import unittest
from unittest.mock import patch

try:
    import cv2 as cv
    import numpy as np
except ImportError:
    cv = None

from ar_wordsearch.t3_words.search import load_board, load_words

if cv is not None:
    from ar_wordsearch.practice import sheet
    from ar_wordsearch.t1_input.check_photos import sample_lists, score
    from ar_wordsearch.t1_input.preview import preview
    from ar_wordsearch.t1_input.source import VideoSource
    from ar_wordsearch.t2_grid.detect import detect
    from ar_wordsearch.still import solve


ROOT = Path(__file__).resolve().parents[1]
PHOTO = os.environ.get("WORDSEARCH_TEST_PHOTO")
GLARE = os.environ.get("WORDSEARCH_GLARE_PHOTO")


@unittest.skipIf(cv is None, "OpenCV required")
class GridCameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth = load_board(ROOT / "example/grid.txt")
        cls.words = load_words(ROOT / "words.txt")

    def test_phone_outline_is_not_the_grid(self):
        for rows, cols in [(8, 8), (10, 12), (16, 16), (8, 16), (16, 8)]:
            with self.subTest(rows=rows, cols=cols):
                board = tuple("".join(chr(65+(j+i*cols)%26) for j in range(cols))
                              for i in range(rows))
                paper = sheet(board)
                scale = 600 / max(paper.shape[:2])
                small = cv.resize(paper, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
                h, w = small.shape[:2]
                x, y = (1280-w)//2, (720-h)//2
                frame = np.full((720, 1280, 3), 50, np.uint8)
                cv.rectangle(frame, (x-15, y-20), (x+w+15, y+h+20), (5, 5, 5), -1)
                frame[y:y+h, x:x+w] = small
                frame = (frame * np.linspace(.5, 1, 1280)[None, :, None]).astype(np.uint8)
                grid = detect(frame)
                self.assertIsNotNone(grid)
                self.assertEqual((grid.rows, grid.cols), (rows, cols))
                target = np.float32([[72,124], [72+cols*100,124],
                                     [72+cols*100,124+rows*100], [72,124+rows*100]])
                np.testing.assert_allclose(grid.corners, target * scale + (x, y), atol=7)

    def test_reject_empty_phone_text_and_sparse_marks(self):
        screen = np.full((720, 1280, 3), 80, np.uint8)
        cv.rectangle(screen, (350,15), (920,705), (15,15,15), -1)
        cv.rectangle(screen, (365,35), (905,680), (210,210,210), -1)
        cv.rectangle(screen, (390,90), (880,580), (45,45,45), 4)
        self.assertIsNone(detect(screen))
        text, sparse = screen.copy(), screen.copy()
        for i in range(8):
            cv.putText(text, "Plain text paragraph", (407,135+i*60), 0, .8, (0,0,0), 2)
            cv.circle(sparse, (420+i*60,120+i*60), 12, (50,50,50), -1)
        self.assertIsNone(detect(text))
        self.assertIsNone(detect(sparse))

    def test_full_size_retry_only_after_both_maps_fail(self):
        frame = VideoSource(str(ROOT/"example/scene.png"), cv).read()
        from ar_wordsearch.t2_grid.candidates import candidates
        sizes = []
        def lose_thin_line(mask):
            sizes.append(mask.shape[1])
            return [] if mask.shape[1] == 640 else candidates(mask)
        with patch("ar_wordsearch.t2_grid.detect.candidates", side_effect=lose_thin_line):
            result = detect(frame)
        self.assertIsNotNone(result)
        self.assertEqual(sizes, [640, 640, 1280])

    def test_broken_outline_still_needs_a_letter_lattice(self):
        from ar_wordsearch.t2_grid.candidates import broken_borders
        ink = np.zeros((360, 640), np.uint8)
        cv.rectangle(ink, (120, 30), (410, 310), 255, 3)
        ink[210:225, 400:] = 0
        self.assertTrue(broken_borders(ink))
        trace = {}
        self.assertIsNone(detect(cv.cvtColor(255-ink, cv.COLOR_GRAY2BGR), diagnostics=trace))
        self.assertIn("broken", [step["mask"] for step in trace["attempts"]])
        attempted = [step["mask"] for step in trace["attempts"]]
        self.assertLess(attempted.index("contrast"), attempted.index("faint"))
        if "fold" in attempted:
            self.assertLess(attempted.index("faint"), attempted.index("fold"))

    def test_mixed_session_and_explicit_vocabulary(self):
        boards, vocabulary = sample_lists()
        self.assertFalse(vocabulary(9, 9))
        standard = score(ROOT/"example/paper.png", boards, vocabulary)
        self.assertEqual(standard["correct"], 64)
        self.assertEqual(standard["words_found"].split(), self.words[:-1])
        sample = score(ROOT/"validation/examples/example_1.png", boards, vocabulary)
        self.assertEqual((sample["correct"], sample["total"]), (100, 100))
        self.assertEqual(len(sample["words_found"].split()), 8)
        # The solver must never override an ordinary user's own list.
        explicit = score(ROOT/"example/paper.png", self.truth, vocabulary(10,10))
        self.assertEqual(explicit["words_found"].split(), ["CAMERA", "PIXEL"])

    @unittest.skipUnless(GLARE, "Set WORDSEARCH_GLARE_PHOTO to the dim 10x10 sample")
    def test_dim_screen_and_r_key(self):
        boards, vocabulary = sample_lists()
        row = score(Path(GLARE), boards, vocabulary)
        self.assertEqual((row["status"],row["total"]), ("read",100))
        self.assertGreaterEqual(row["correct"], 80)
        self.assertGreaterEqual(len(row["words_found"].split()), 6)
        self.assertNotIn("ROBOT", row["words_found"])
        shown, log = [], StringIO()
        with patch.object(cv, "imshow", side_effect=lambda _, screen: shown.append(screen.copy())), \
             patch.object(cv, "waitKey", side_effect=map(ord, "Rq")), \
             patch.object(cv, "getWindowProperty", return_value=1), \
             patch.object(cv, "destroyAllWindows"), redirect_stdout(log):
            preview(GLARE, words=vocabulary)
        self.assertIn("10x10", log.getvalue())
        self.assertIn("CAMERA", log.getvalue())
        self.assertGreater(cv.absdiff(shown[0][70:], shown[1][70:]).mean(), .1)

    @unittest.skipUnless(PHOTO, "Set WORDSEARCH_TEST_PHOTO to a camera shot of example/paper.png")
    def test_real_camera_pixels_and_r_key(self):
        frame = VideoSource(PHOTO, cv).read()
        trace = {}
        result = solve(frame, self.words, diagnostics=trace)
        self.assertIsNotNone(result, trace)
        self.assertEqual(result.board, self.truth)
        self.assertEqual([w for w,hits in result.matches.items() if hits],
                         ["OPENCV", "PIXEL", "CAMERA", "CODE", "LEVEL"])
        shown = []
        log = StringIO()
        with patch.object(cv, 'imshow', side_effect=lambda _, im: shown.append(im.copy())), \
             patch.object(cv, 'waitKey', side_effect=map(ord,'r q')), \
             patch.object(cv, 'getWindowProperty', return_value=1), \
             patch.object(cv, 'destroyAllWindows'), redirect_stdout(log):
            preview(PHOTO, words=self.words)
        self.assertIn("Grid selected:", log.getvalue())
        self.assertGreater(cv.absdiff(shown[0][70:], shown[1][70:]).mean(), .1)
        np.testing.assert_array_equal(shown[1][70:], result.render(frame)[70:])
