"""Regression tests for the one-frame camera buffer and displayed FPS CSV."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

from ar_wordsearch.t1_input.metrics import Measurement
from ar_wordsearch.t1_input.source import LatestCamera


class PerformanceTests(unittest.TestCase):
    def test_slow_consumer_gets_latest_frame(self):
        stop, read_fourth = Event(), Event()

        class TestCamera:
            index = 0
            closed = False

            def read(self):
                self.index += 1
                if self.index == 4:
                    read_fourth.set()
                    if not stop.wait(3):
                        raise OSError("test capture timed out")
                return self.index

            def close(self):
                self.closed = True

        camera = TestCamera()
        buffer = LatestCamera(camera)
        try:
            self.assertTrue(read_fourth.wait(2))
            index, frame, _, _ = buffer.next(0, .1)
            self.assertEqual((index, frame), (3, 3))
            self.assertIsNone(buffer.next(index, .01))
        finally:
            stop.set()
            buffer.close()
        self.assertTrue(camera.closed)

    def test_live_csv_measures_intervals_at_display(self):
        class Frame:
            shape = (720,1280,3)

        measurement = Measurement()
        for i in range(5):
            measurement.add(i*.04, i*.04-.02, Frame(), "TRACK",
                            16, 1, 2, {"draw":5}, int(i==0), int(i==4))
        with TemporaryDirectory() as temp:
            path = Path(temp)
            measurement.save(path)
            with next(path.rglob("summary.csv")).open(encoding="utf-8-sig") as file:
                summary = next(csv.DictReader(file))
            self.assertEqual(summary["negotiated_720p"],"1")
            self.assertEqual(float(summary["median_fps"]),25)
            self.assertEqual(float(summary["detection_pct"]),20)
            self.assertEqual(float(summary["p95_interval_ms"]),40)
            self.assertEqual(summary["skipped_input_frames"],"1")
