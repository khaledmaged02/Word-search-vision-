import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from ar_wordsearch.t1_input.source import VideoSource
from ar_wordsearch.t1_input.preview import prepare

try:
    import numpy as np
except ImportError:
    np = None

try:
    import cv2
except ImportError:
    cv2 = None


class SourceTests(unittest.TestCase):
    def test_camera_settings_and_close(self):
        cv = Mock()
        capture = cv.VideoCapture.return_value
        capture.read.return_value = (True, "frame")
        source = VideoSource("0", cv)
        cv.VideoCapture.assert_called_once_with(0)
        capture.set.assert_any_call(cv.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set.assert_any_call(cv.CAP_PROP_FRAME_HEIGHT, 720)
        self.assertEqual(source.read(), "frame")
        source.close()
        capture.release.assert_called_once()

    def test_camera_failure(self):
        cv = Mock()
        cv.VideoCapture.return_value.isOpened.return_value = False
        with self.assertRaises(OSError):
            VideoSource("0", cv)
        cv.VideoCapture.return_value.release.assert_called_once()

    def test_end_of_video(self):
        cv = Mock()
        cv.VideoCapture.return_value.read.return_value = (False, None)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "clip.mp4"
            path.touch()
            source = VideoSource(str(path), cv)
            self.assertIsNone(source.read())
            source.close()

    def test_empty_folder(self):
        with TemporaryDirectory() as folder, self.assertRaises(ValueError):
            VideoSource(folder, Mock())

    @unittest.skipIf(np is None, "NumPy needed for folder input")
    def test_folder_order_mock_decoder(self):
        with TemporaryDirectory() as folder:
            cv = Mock()
            cv.imdecode.side_effect = lambda data, mode: data.tobytes()
            for name in ("02.jpg", "01.png", "ignored.txt"):
                (Path(folder) / name).write_bytes(name.encode())
            source = VideoSource(folder, cv)
            self.assertEqual(source.read(), b"01.png")
            self.assertEqual(source.read(), b"02.jpg")
            self.assertIsNone(source.read())
            source.close()

    @unittest.skipIf(cv2 is None or np is None, "Requires OpenCV and NumPy")
    def test_real_opencv_downscale(self):
        original = np.full((720, 1280, 3), 127, dtype=np.uint8)
        gray, scale = prepare(original, cv2)
        self.assertEqual(gray.shape, (360, 640))
        self.assertEqual(scale, (2.0, 2.0))
        self.assertTrue(np.all(original == 127))

    @unittest.skipIf(cv2 is None or np is None, "Requires OpenCV and NumPy")
    def test_real_opencv_image(self):
        with TemporaryDirectory() as folder:
            pixels = np.full((16, 16, 3), 200, dtype=np.uint8)
            ok, data = cv2.imencode(".png", pixels)
            self.assertTrue(ok)
            (Path(folder) / "test.png").write_bytes(data.tobytes())
            source = VideoSource(folder, cv2)
            np.testing.assert_array_equal(source.read(), pixels)
            self.assertIsNone(source.read())


if __name__ == "__main__":
    unittest.main()
