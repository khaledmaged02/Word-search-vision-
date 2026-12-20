"""Regression checks on generated paper and optional local, unmodified captures."""
import os
from pathlib import Path
import unittest

try:
    import cv2 as cv
    import numpy as np
except ImportError:
    cv = None

if cv is not None:
    from ar_wordsearch.still import solve
    from ar_wordsearch.t1_input.check_photos import sample_lists
    from ar_wordsearch.t1_input.source import VideoSource
    from ar_wordsearch.t2_grid import build_neighbors
    from ar_wordsearch.t2_grid.detect import detect
    from ar_wordsearch.t3_words.search import find_exact
    from ar_wordsearch.t3_words.print_match import printed_templates

ROOT = Path(__file__).resolve().parents[1]
SESSION = os.environ.get("WORDSEARCH_DIM_SESSION")


@unittest.skipIf(cv is None, "OpenCV required")
class LowLightTests(unittest.TestCase):
    def test_negative_with_broken_border_and_shadow(self):
        rng = np.random.default_rng(221)
        y, x = np.indices((720, 1280))
        gray = 78 + 36*np.cos(.01*x + .001*y) + rng.normal(0, 3, x.shape)
        frame = cv.cvtColor(gray.astype(np.uint8), cv.COLOR_GRAY2BGR)
        cv.rectangle(frame, (295, 75), (826, 616), (20, 20, 20), 4)
        cv.rectangle(frame, (280, 350), (860, 380), (118, 118, 118), -1)
        self.assertIsNone(detect(frame))

    def test_faint_unlit_sheet_simulation(self):
        refs, words = sample_lists()
        scene = VideoSource(str(ROOT / "example/scene.png"), cv).read()
        light = np.linspace(.14, .46, scene.shape[1], dtype=np.float32)
        dim = (scene * light[None, :, None] + 8).astype(np.uint8)
        for k in (0, 1):
            result = solve(np.rot90(dim, k).copy(), words(8, 8))
            self.assertIsNotNone(result)
            self.assertEqual(result.board, refs[8, 8])
            self.assertFalse(result.matches['ROBOT'])

    def test_extra_alphabet_is_complete(self):
        for side in (20, 32):
            patch, bank = printed_templates(side)
            self.assertEqual(bank.shape[1], patch**2)
            self.assertEqual(len(bank) % 26, 0)
            np.testing.assert_allclose(np.linalg.norm(bank, axis=1), 1, atol=.0001)

    @unittest.skipUnless(SESSION, "Set WORDSEARCH_DIM_SESSION to the 18 Dec 2026 captures")
    def test_local_low_light_paths(self):
        refs, vocab = sample_lists()
        # Ground truth checked against the saved images. Only the word file
        # is passed to solve. Including failures prevents survivor bias.
        labels = {"012335": 10, "012349": 8, "012420": 10, "012437": 8,
                  "012502": 8, "012511": 10, "013120": 10, "013228": 8}
        found = 0
        for tag, n in labels.items():
            path, = Path(SESSION).glob(f"20261218_{tag}_*.png")
            frame = VideoSource(str(path), cv).read()
            result = solve(frame, vocab(n, n))
            self.assertIsNotNone(result, tag)
            self.assertEqual((result.grid.rows, result.grid.cols), (n, n))
            for w, hits in result.matches.items():
                valid = find_exact(refs[n, n], w, build_neighbors(n, n))
                self.assertTrue(set(hits) <= set(valid), (tag, w))
                found += len(hits)
            if tag in ("013120", "013228"):
                self.assertIsNotNone(detect(np.rot90(frame).copy()))
        self.assertGreaterEqual(found, 44)
