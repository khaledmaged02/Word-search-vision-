"""Keep the full frame for reading letters. Only detection uses the smaller copy."""
from pathlib import Path
from threading import Condition, Event, Thread
from time import perf_counter


class VideoSource:
    EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def __init__(self, source: str, cv):
        self.cv = cv
        self.capture = None
        self.files = None
        self.camera = source.isdecimal()
        path = Path(source)
        if path.is_file() and path.suffix.lower() in self.EXTENSIONS:
            self.files = iter([path])
        elif path.is_dir():
            images = sorted(p for p in path.iterdir()
                            if p.is_file() and p.suffix.lower() in self.EXTENSIONS)
            if not images:
                raise ValueError(f"No images in {path}")
            self.files = iter(images)
        else:
            if not self.camera and not path.is_file():
                raise FileNotFoundError(f"Unknown source: {source}")
            self.capture = cv.VideoCapture(int(source) if self.camera else source)
            if not self.capture.isOpened():
                self.close()
                raise OSError(f"Cannot open source: {source}")
            if self.camera:
                self.capture.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
                self.capture.set(cv.CAP_PROP_FRAME_HEIGHT, 720)

    def read(self):
        if self.files is not None:
            import numpy as np
            path = next(self.files, None)
            if path is None:
                return None
            # Read raw bytes first to support Arabic paths on Windows.
            data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
            frame = self.cv.imdecode(data, self.cv.IMREAD_COLOR) if data.size else None
            if frame is None:
                raise ValueError(f"Cannot decode {path.name}")
            return frame
        ok, frame = self.capture.read()
        if not ok and self.camera:
            raise OSError("Camera stopped returning frames.")
        return frame if ok else None

    def close(self):
        if self.capture is not None:
            self.capture.release()


class LatestCamera:
    """One capture thread, one frame slot. Old frames never accumulate."""
    def __init__(self, source):
        self.source = source
        self.condition = Condition()
        self.stopped = Event()
        self.latest = None
        self.failure = None
        self.thread = Thread(target=self._capture, name="camera", daemon=True)
        self.thread.start()

    def _capture(self):
        index = 0
        try:
            while not self.stopped.is_set():
                started = perf_counter()
                frame = self.source.read()
                received = perf_counter()
                index += 1
                item = index, frame, (received-started)*1000, received
                with self.condition:
                    self.latest = item
                    self.condition.notify()
        except Exception as error:
            with self.condition:
                self.failure = error
                self.condition.notify()
        finally:
            self.source.close()

    def next(self, after, timeout):
        with self.condition:
            ok = self.condition.wait_for(
                lambda: self.failure is not None or
                (self.latest is not None and self.latest[0] != after), timeout)
            if self.failure is not None:
                raise self.failure
            return self.latest if ok else None

    def close(self):
        self.stopped.set()
        # The reader owns VideoCapture even if a driver takes time to return.
        self.thread.join(timeout=1.)
