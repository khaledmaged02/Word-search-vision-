"""Reproduce bent-page geometry, orientation, and optional real camera checks."""
from pathlib import Path
import os
import unittest

try:
    import cv2 as cv
    import numpy as np
except ImportError:
    cv = None

if cv is not None:
    from ar_wordsearch.practice import ROOT, sheet
    from ar_wordsearch.still import solve
    from ar_wordsearch.t1_input.check_photos import sample_lists
    from ar_wordsearch.t1_input.source import VideoSource
    from ar_wordsearch.t2_grid import build_neighbors
    from ar_wordsearch.t2_grid.curvature import estimate_curve
    from ar_wordsearch.t3_words.search import find_exact, load_board, load_words

SESSION = os.environ.get("WORDSEARCH_PAPER_SESSION")
RESUME_SESSION = os.environ.get("WORDSEARCH_RESUME_SESSION")
INDEPENDENT_SESSION = os.environ.get("WORDSEARCH_INDEPENDENT_SESSION")


@unittest.skipIf(cv is None, "OpenCV required")
class PrintedTests(unittest.TestCase):
    @unittest.skipUnless(INDEPENDENT_SESSION, "Set WORDSEARCH_INDEPENDENT_SESSION to the 16x16 captures")
    def test_reads_all_sixteen_rows_in_the_independent_print(self):
        fixture = ROOT / "results/t1/resume_20261218/independent"
        board = load_board(fixture / "board.txt")
        words = load_words(fixture / "AR_WordSearch_Test_Words.txt")
        neighbors = build_neighbors(16, 16)
        expected = {(word, path.cells) for word in words for path in find_exact(board, word, neighbors)}
        for tag, minimum_exact in (("211639", 6), ("211900", 8)):
            with self.subTest(capture=tag):
                path, = Path(INDEPENDENT_SESSION).glob(f"20261218_{tag}_*.png")
                frame = VideoSource(str(path), cv).read()
                result = solve(frame, words)
                self.assertIsNotNone(result)
                self.assertEqual((len(result.board), len(result.board[0])), (16, 16))
                exact = {(word, hit.cells) for word, hits in result.matches.items() for hit in hits}
                uncertain = {(word, hit.cells) for word, hits in result.uncertain.items() for hit in hits}
                self.assertGreaterEqual(len(exact), minimum_exact)
                self.assertLessEqual(exact | uncertain, expected)

    def test_rectangular_cells_and_overlay_after_rotation(self):
        rng = np.random.default_rng(180)
        words = ["QUARTZ", "ORBIT", "BRIDGE", "LANTERN", "FOREST"]
        for rows, cols in ((10, 12), (12, 10)):
            cells = rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), (rows, cols))
            for row, word in zip(cells, words):
                row[:len(word)] = list(word)
            board = tuple("".join(row) for row in cells)
            page = sheet(board)
            x, y = np.meshgrid(np.arange(cols)*100 + 122, np.arange(rows)*100 + 174)
            expected = np.stack((x, y), axis=-1)
            for k in range(4):
                with self.subTest(rows=rows, cols=cols, turns=k):
                    frame = np.rot90(page, k).copy()
                    result = solve(frame, words)
                    self.assertIsNotNone(result)
                    grid = result.grid
                    h, w = grid.gray.shape
                    self.assertEqual(w / grid.cols, h / grid.rows)
                    np.testing.assert_allclose(grid.forward @ grid.inverse, np.eye(3), atol=1e-8)
                    np.testing.assert_allclose(result.cell_centers(), expected, atol=6)
                    tint = cv.absdiff(result.render(frame, words[0]), frame)
                    for cx, cy in expected[0, :len(words[0])]:
                        self.assertGreater(tint[cy-5:cy+6, cx-5:cx+6].mean(), 1)
                expected = np.stack((expected[..., 1], frame.shape[1]-1-expected[..., 0]), axis=-1)

    @unittest.skipUnless(RESUME_SESSION, "Set WORDSEARCH_RESUME_SESSION to the later captures")
    def test_detects_heavily_bent_paper_in_later_session(self):
        refs, vocab = sample_lists()
        for tag, size in (("154848", 12), ("155442", 10)):
            with self.subTest(capture=tag):
                path, = Path(RESUME_SESSION).glob(f"20261218_{tag}_*.png")
                frame = VideoSource(str(path), cv).read()
                result = solve(frame, vocab)
                self.assertIsNotNone(result)
                self.assertEqual((result.grid.rows, result.grid.cols), (size, size))
                neighbors = build_neighbors(size, size)
                for word, exact in result.matches.items():
                    reported = set(exact) | set(result.uncertain.get(word, ()))
                    self.assertEqual(reported, set(find_exact(refs[size, size], word, neighbors)))

    def test_curved_grid_centers_and_render(self):
        refs, vocab = sample_lists()
        original = sheet(refs[8, 8])
        y, x = np.indices(original.shape[:2], dtype=np.float32)
        # Keep all corners fixed while the middle of the sheet bows by
        # almost half a character pitch. Invert the monotone quadratic.
        def shift(v):
            u = (v - 124) / 800
            return 4 * 48 * u * (1 - u)

        src_y = y.copy()
        for _ in range(8):
            src_y = y - shift(src_y)
        page = cv.remap(original, x, src_y, cv.INTER_LINEAR,
                        borderMode=cv.BORDER_REPLICATE)
        # getTextSize can include the baseline in the nominal height.
        # Compare with actual ink centers, independently of the detector.
        cx, cy = np.meshgrid(np.arange(8)*100 + 122, np.arange(8)*100 + 174)
        cx, cy = cx.astype(float), cy.astype(float)
        for cell in np.ndindex(cx.shape):
            left, top = int(cx[cell])-42, int(cy[cell])-42
            crop = original[top:top+84, left:left+84, 0]
            i, j, w, h = cv.boundingRect((crop < 128).astype(np.uint8))
            cx[cell], cy[cell] = left+i+(w-1)/2, top+j+(h-1)/2
        expected = np.stack((cx, cy + shift(cy)), axis=-1)
        for k in range(4):
            frame = np.rot90(page, k).copy()
            result = solve(frame, vocab)
            self.assertIsNotNone(result)
            self.assertIsNotNone(result.grid.curve)
            self.assertEqual(result.board, refs[8, 8])
            np.testing.assert_allclose(result.cell_centers(), expected, atol=6)
            tint = cv.absdiff(result.render(frame, "PIXEL"), frame)
            for cell in result.matches["PIXEL"][0].cells:
                px, py = np.rint(expected[cell]).astype(int)
                self.assertGreater(tint[py-5:py+6, px-5:px+6].mean(), 1)
            np.testing.assert_array_equal(result.render(frame, "ROBOT"), frame)
            expected = np.stack((expected[..., 1], frame.shape[1]-1-expected[..., 0]), axis=-1)

    def test_stray_title_cannot_create_a_row(self):
        gray = np.full((640, 640), 230, np.uint8)
        for j in range(8):
            for i in range(8):
                cv.circle(gray, (55+j*76, 110+i*68), 10, 0, -1)
        # The title forms a band with several connected components, but
        # cannot support a full, regularly spaced row after the fit.
        for j in range(6):
            cv.circle(gray, (85+34*j, 30), 9, 0, -1)
        self.assertIsNone(estimate_curve(gray))

    @unittest.skipUnless(SESSION, "Set WORDSEARCH_PAPER_SESSION to the printed 18 Dec captures")
    def test_printed_paths(self):
        refs, vocab = sample_lists()
        cases = {
            8: "144041 144050 144059 144109 145146 145200 145210",
            10: "143826 143900 143946 143956 144014 145825 145849 145920 145937 150010",
            12: "151352 151402 151415 151424 151454 151513 151528",
        }
        total_exact = total_likely = 0
        for n, tags in cases.items():
            neighbors = build_neighbors(n, n)
            for tag in tags.split():
                path, = Path(SESSION).glob(f"20261218_{tag}_*.png")
                frame = VideoSource(str(path), cv).read()
                result = solve(frame, vocab)
                self.assertIsNotNone(result, tag)
                self.assertEqual((result.grid.rows, result.grid.cols), (n, n), tag)
                for word in vocab(n, n):
                    exact = set(result.matches[word])
                    likely = set(result.uncertain.get(word, ()))
                    valid = set(find_exact(refs[n, n], word, neighbors))
                    self.assertFalse(exact and likely)
                    self.assertTrue((exact | likely) <= valid, (tag, word))
                    total_exact += len(exact)
                    total_likely += len(likely)
        self.assertGreaterEqual(total_exact, 164)
        self.assertEqual(total_exact + total_likely, 171)
