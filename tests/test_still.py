"""Exercise the image solver using pixels, without any real camera or GUI."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from ar_wordsearch.t3_words.search import load_board, load_words

try:
    import cv2 as cv
    import numpy as np
    from ar_wordsearch.still import solve, solve_file
    from ar_wordsearch.practice import simulate, sheet
    from ar_wordsearch.t1_input.check_photos import sample_lists
    from ar_wordsearch.t1_input.preview import preview
    from ar_wordsearch.t4_tracking.tracker import GridTracker
except ImportError as exc:
    if getattr(exc, 'name', '') not in ('cv2','numpy'):
        raise
    cv = None

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(cv is None, "Install the project's image processing dependencies")
class StillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.words = load_words(ROOT / 'words.txt')
        cls.board = load_board(ROOT / 'example' / 'grid.txt')
        cls.frame = cv.imdecode(np.frombuffer((ROOT/'example'/'scene.png').read_bytes(), np.uint8), 1)

    def test_perspective_and_search(self):
        solution = solve(self.frame, self.words)
        self.assertIsNotNone(solution)
        self.assertEqual(self.board, solution.board)
        self.assertEqual([len(hits) for hits in solution.matches.values()], [1,1,1,1,1,0])
        for row in solution.readings:
            for item in row:
                self.assertEqual(len(set(item.letters)), 3)
                self.assertGreaterEqual(item.scores[0],item.scores[1])

    def test_four_rotations_and_reprojection(self):
        upright = solve(self.frame, self.words).render(self.frame)
        for k in range(4):
            frame = np.rot90(self.frame, k).copy()
            result = solve(frame, self.words)
            self.assertEqual(result.board, self.board)
            restored = np.rot90(result.render(frame), -k)
            self.assertLess(float(cv.absdiff(restored, upright).mean()), 1.5)

    def test_absence_does_not_change_pixels(self):
        solution = solve(self.frame, self.words)
        self.assertTrue(np.array_equal(solution.render(self.frame, "ROBOT"), self.frame))
        self.assertFalse(np.array_equal(solution.render(self.frame, "PIXEL"), self.frame))

    def test_no_grid_in_plain_rectangle(self):
        frame = np.full((720,1280,3),255,np.uint8)
        cv.rectangle(frame, (65,80),(690,650),(8,8,8),5)
        self.assertIsNone(solve(frame,self.words))

    def test_different_board(self):
        board = tuple(row[::-1] for row in self.board[::-1])
        result = solve(simulate(sheet(board)), self.words)
        self.assertEqual(result.board, board)

    def test_photo_input_preserved(self):
        path = ROOT / "example" / "scene.png"
        with self.assertRaises(ValueError):
            solve_file(path, self.words, path)

    def test_selects_bundle_vocabulary_for_sixteen_by_sixteen(self):
        image = ROOT / "validation" / "examples" / "example_16.png"
        frame = cv.imdecode(np.frombuffer(image.read_bytes(), np.uint8), 1)
        _, vocabulary = sample_lists()
        solution = solve(frame, vocabulary)
        self.assertIsNotNone(solution)
        self.assertEqual((solution.grid.rows, solution.grid.cols), (16, 16))
        found = {word for word, hits in solution.matches.items() if hits}
        self.assertEqual(found, {"QUARTZ", "ORBIT", "BRIDGE", "LANTERN",
                                 "FOREST", "WAVES", "NOVA", "SPIRAL"})
        self.assertFalse(solution.matches["BRIDLE"])

    def test_tracking_follows_perspective_and_loses_the_blank_frame(self):
        solution = solve(self.frame, self.words)
        gray = cv.resize(cv.cvtColor(self.frame, cv.COLOR_BGR2GRAY), (640, 360))
        tracker = GridTracker(gray, solution.grid.corners, (2, 2))
        shift = np.float32(((1, .014, 32), (.009, 1, -8), (.00004, .00003, 1)))
        moved = cv.warpPerspective(self.frame, shift, self.frame.shape[1::-1])
        next_gray = cv.resize(cv.cvtColor(moved, cv.COLOR_BGR2GRAY), (640, 360))
        motion = tracker.advance(next_gray)
        self.assertIsNotNone(motion)
        centers = solution.cell_centers()
        expected = cv.perspectiveTransform(centers, shift)
        np.testing.assert_allclose(cv.perspectiveTransform(centers, motion), expected, atol=2)
        diff = cv.absdiff(solution.render(moved, "PIXEL", motion=motion), moved)
        for cell in solution.matches["PIXEL"][0].cells:
            x, y = np.rint(expected[cell]).astype(int)
            self.assertGreater(diff[y-5:y+6, x-5:x+6].mean(), 1)
        self.assertIsNone(tracker.advance(np.zeros_like(next_gray)))

    def test_freeze_and_resume_on_video(self):
        shown = []
        with TemporaryDirectory() as tmp:
            video = str(Path(tmp) / 'clip.avi')
            writer = cv.VideoWriter(video, cv.VideoWriter_fourcc(*'MJPG'), 15, (1280,720))
            self.assertTrue(writer.isOpened())
            for _ in range(3):
                writer.write(self.frame)
            writer.release()
            with patch.object(cv, 'imshow', side_effect=lambda _,img: shown.append(img.copy())), \
                 patch.object(cv, 'waitKey', side_effect=[ord('r'),ord('p'),ord('q')]), \
                 patch.object(cv, 'getWindowProperty', return_value=1), \
                 patch.object(cv, 'destroyAllWindows'):
                preview(video, False, self.words)
            self.assertEqual(len(shown), 3)
            self.assertGreater(cv.absdiff(shown[0][70:],shown[1][70:]).mean(), 1)
            self.assertLess(cv.absdiff(shown[0][70:],shown[2][70:]).mean(), 1)

    def test_preview_tracks_on_t_and_clears_the_overlay_on_loss(self):
        solved = solve(self.frame, self.words)
        transform = np.float32(((1, 0, 52), (0, 1, -8), (0, 0, 1)))
        moved = cv.warpPerspective(self.frame, transform, self.frame.shape[1::-1])
        blank = np.full_like(moved, 110)
        shown = []
        with patch("ar_wordsearch.t1_input.preview.VideoSource") as source, \
             patch.object(cv, 'imshow', side_effect=lambda _, img: shown.append(img.copy())), \
             patch.object(cv, 'waitKey', side_effect=[ord('r'), ord('t'), 0, ord('q')]), \
             patch.object(cv, 'getWindowProperty', return_value=1), \
             patch.object(cv, 'destroyAllWindows'):
            source.return_value.files = None
            source.return_value.read.side_effect = [self.frame, moved, blank]
            preview("0", False, self.words)
        expected = solved.render(moved, motion=transform)
        self.assertLess(cv.absdiff(shown[2][70:], expected[70:]).mean(), 1)
        np.testing.assert_array_equal(shown[3][70:], blank[70:])


if __name__ == '__main__':
    unittest.main()
