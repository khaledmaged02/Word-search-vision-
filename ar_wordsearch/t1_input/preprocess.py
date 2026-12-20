"""T1 image operations. The preview never draws on the source frame."""


def prepare(frame, cv, max_width=640):
    """Return a smaller grayscale image and the factors mapping it back to full size."""
    if max_width < 1:
        raise ValueError("max_width must be positive")
    height, width = frame.shape[:2]
    ratio = min(1.0, max_width / width)
    size = (round(width * ratio), max(1, round(height * ratio)))
    small = cv.resize(frame, size, interpolation=cv.INTER_AREA) if ratio < 1 else frame
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    return gray, (width / size[0], height / size[1])


def denoise(gray, method):
    import cv2 as cv
    if method == "gaussian":
        return cv.GaussianBlur(gray, (5, 5), 1.1)
    if method == "median":
        return cv.medianBlur(gray, 5)
    if method == "bilateral":
        return cv.bilateralFilter(gray, 5, 45, 3)
    raise ValueError(f"Unknown filter: {method}")


def binarize(gray, method, *, inverse=False):
    """Threshold a uint8 plane. Use white ink for findContours, black for display."""
    import cv2 as cv
    polarity = cv.THRESH_BINARY_INV if inverse else cv.THRESH_BINARY
    if method == "otsu":
        _, binary = cv.threshold(gray, 0, 255, polarity | cv.THRESH_OTSU)
        return binary
    if method in ("adaptive", "local", "local_strong"):
        # Preserve the Gaussian option measured by experiment.py. Mean is faster
        # on the live path and doesn't require smoothing a thin outline first.
        rule = cv.ADAPTIVE_THRESH_MEAN_C if method == "local" else cv.ADAPTIVE_THRESH_GAUSSIAN_C
        block = 31 if method == "adaptive" else min(31, max(11, (min(gray.shape) // 12) | 1))
        # Additional margin for noise and reflections in a recovered border.
        offset = 16 if method == "local_strong" else 7
        return cv.adaptiveThreshold(gray, 255, rule, polarity, block, offset)
    raise ValueError(f"Unknown threshold: {method}")


def local_ink(gray, *, layout=False):
    """Separate dark strokes from slowly varying light, including on paper."""
    import cv2 as cv
    # A small closing bridges the printed frame. For a rectified board the
    # window can be wider to cover strokes, with Otsu applied to contrast.
    if layout:
        gray = cv.GaussianBlur(gray, (3, 3), .8)
    size = 25 if layout else 9
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (size, size))
    contrast = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, kernel)
    threshold = 8
    if layout:
        # Exclude the border itself from the estimate.
        value, _ = cv.threshold(contrast[12:-12, 12:-12], 0, 255, cv.THRESH_OTSU)
        threshold = max(4, value)
    return cv.threshold(contrast, threshold, 255, cv.THRESH_BINARY)[1]


def flatten_lighting(gray, rows, cols, *, recovered=False):
    """Estimate the paper background locally on a low-contrast rectified grid."""
    import cv2 as cv
    # Keep sharp, well-separated ink unchanged. The fallback may contain glare
    # which artificially increases the overall standard deviation.
    if not recovered and cv.meanStdDev(gray)[1][0, 0] >= 40:
        return gray
    pitch = min(gray.shape[0] / rows, gray.shape[1] / cols)
    size = max(3, int(pitch / 3) | 1)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    # Closing fills letter strokes. Subtracting the original leaves the ink
    # against a nearly constant background, even across a bright band.
    return cv.bitwise_not(cv.morphologyEx(gray, cv.MORPH_BLACKHAT, kernel))


def four_views(gray, cv):
    """Both maps use the detector's raw gray input. Median is diagnostic only."""
    clean = denoise(gray, "median")
    views = (gray, clean, binarize(gray, "otsu"), binarize(gray, "local"))
    labels = ("1  GRAY", "2  MEDIAN (preview only)", "3  OTSU", "4  ADAPTIVE MEAN (grid)")
    panels = []
    for label, pixels in zip(labels, views):
        panel = cv.cvtColor(pixels, cv.COLOR_GRAY2BGR)
        panel = cv.copyMakeBorder(panel, 26, 0, 0, 0, cv.BORDER_CONSTANT, value=(53, 48, 30))
        cv.putText(panel, label, (12, 19), cv.FONT_HERSHEY_SIMPLEX, .52, (170, 239, 209), 1, cv.LINE_AA)
        panels.append(panel)
    return cv.vconcat([cv.hconcat(panels[:2]), cv.hconcat(panels[2:])])
