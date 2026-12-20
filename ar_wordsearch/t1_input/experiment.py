"""Controlled T1 comparison on one rectified training grid. No camera access."""
import csv
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import cv2 as cv
import numpy as np

from .preprocess import binarize, denoise
from ..t2_grid.detect import detect
from ..t3_words.reader import read
from ..t3_words.search import load_board

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (7, 17, 27)
FILTERS = ("raw", "gaussian", "median", "bilateral")


def noisy(gray, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "gaussian_noise":
        return np.clip(gray.astype(float) + rng.normal(0, 35, gray.shape), 0, 255).astype(np.uint8)
    if kind == "salt_pepper":
        values = rng.random(gray.shape)
        result = gray.copy()
        result[values < .05] = 0
        result[values > .95] = 255
        return result
    raise ValueError(f"Unknown noise: {kind}")


def motion_blur(gray, length):
    """Average adjacent pixels along a horizontal path."""
    if length <= 0 or length % 2 == 0:
        raise ValueError("Use a positive odd kernel length.")
    kernel = np.ones((1, length), np.float32) / length
    return cv.filter2D(gray, -1, kernel)


def uneven_light(gray):
    shade = np.linspace(.22, 1, gray.shape[1], dtype=np.float32)
    return (gray * shade).astype(np.uint8)


def psnr(reference, actual):
    mse = np.mean((reference.astype(np.float64) - actual.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255**2 / mse))


def timed(operation, repetitions=15):
    result = operation()  # Discard one warm-up run.
    durations = []
    for _ in range(repetitions):
        t = perf_counter_ns()
        result = operation()
        durations.append((perf_counter_ns() - t) / 1e6)
    return result, round(median(durations), 4)


def count_letters(image, expected):
    readings = read(image, len(expected), len(expected[0]))
    predicted = ''.join(v.letters[0] for row in readings for v in row)
    correct = sum(a == b for a, b in zip(predicted, ''.join(expected)))
    return correct, predicted


def mask_f1(reference, image):
    truth, predicted = reference == 0, image == 0
    return 2 * np.count_nonzero(truth & predicted) / max(1, truth.sum() + predicted.sum())


def record(case, method, seed, reference, image, expected, elapsed, as_mask=False):
    correct, predicted = count_letters(image, expected)
    total = sum(map(len, expected))
    return dict(case=case, method=method, seed=seed, correct=correct, total=total,
                accuracy_pct=round(100 * correct / total, 2), median_ms=elapsed,
                psnr_db="" if as_mask else round(psnr(reference, image), 3),
                ink_f1=round(mask_f1(reference,image), 4) if as_mask else "",
                predicted=predicted)


def summary(records):
    groups = {}
    for row in records:
        groups.setdefault((row['case'], row['method']), []).append(row)
    for (case, method), group in groups.items():
        correct = sum(r['correct'] for r in group)
        total = sum(r['total'] for r in group)
        item = dict(case=case, method=method, trials=len(group), correct=correct, total=total,
                    accuracy_pct=round(100*correct/total, 2))
        for key in ('median_ms', 'psnr_db', 'ink_f1'):
            values = [r[key] for r in group if r[key] != ""]
            item[key] = round(median(values), 4) if values else ""
        yield item


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def comparison(panels):
    """All tiles show identical positions in the same grid."""
    mosaic = []
    for row in panels:
        blocks = []
        for label, pixels in row:
            crop = pixels[80:320, 80:320]
            tile = cv.cvtColor(crop, cv.COLOR_GRAY2BGR)
            tile = cv.copyMakeBorder(tile, 36, 4, 4, 4, cv.BORDER_CONSTANT, value=(55, 45, 28))
            cv.putText(tile, label, (12,24), cv.FONT_HERSHEY_SIMPLEX, .53, (216,246,236), 1, cv.LINE_AA)
            blocks.append(tile)
        mosaic.append(cv.hconcat(blocks))
    return cv.vconcat(mosaic)


def experiment(clean, expected):
    rows = [record('clean','raw','',clean,clean,expected,'')]
    panels = []
    # All filters for a seed receive the exact same damaged image.
    for case in ('gaussian_noise','salt_pepper'):
        row = []
        for seed in SEEDS:
            damaged = noisy(clean, case, seed)
            for method in FILTERS:
                if method == 'raw':
                    result, ms = damaged, ''
                else:
                    result, ms = timed(lambda: denoise(damaged, method))
                rows.append(record(case, method, seed, clean, result, expected, ms))
                if seed == SEEDS[0]:
                    title = case.replace('_', ' ') if method == 'raw' else method
                    row.append((title.upper(), result))
        panels.append(row)
    shadow = uneven_light(clean)
    panels.append([('CLEAN', clean), ('SHADOW', shadow)])
    rows.append(record('shadow','raw','',clean,shadow,expected,''))
    truth = binarize(clean, 'otsu')
    for method in ('otsu', 'adaptive'):
        binary, ms = timed(lambda: binarize(shadow, method))
        rows.append(record('shadow', method, '', truth, binary, expected, ms, True))
        panels[-1].append((method.upper(), binary))
    panels.append([('CLEAN',clean)])
    for length in (5, 11, 19):
        blur, ms = timed(lambda: motion_blur(clean, length))
        rows.append(record('motion', f'blur_{length}', '', clean, blur, expected, ms))
        panels[-1].append((f'BLUR {length} PX', blur))
    return rows, comparison(panels)


def main():
    frame = cv.imdecode(np.frombuffer((ROOT/"example/scene.png").read_bytes(), np.uint8), 1)
    expected = load_board(ROOT/"example/grid.txt")
    grid = detect(frame)
    if grid is None or (grid.rows, grid.cols) != (len(expected), len(expected[0])):
        raise ValueError("The training image must match the reference grid.")
    rows, image = experiment(grid.gray, expected)
    totals = list(summary(rows))
    output = ROOT / 'results' / 't1'
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'measurements.csv', rows)
    write_csv(output / 'summary.csv', totals)
    ok, encoded = cv.imencode('.png',image)
    if not ok:
        raise OSError("Could not encode the comparison.")
    (output / 'comparison.png').write_bytes(encoded.tobytes())
    print('Synthetic training grid | timings cover preprocessing only')
    for r in totals:
        print(f"{r['case']:16} {r['method']:12} {r['correct']:3}/{r['total']} letters   {r['accuracy_pct']:6.2f}%")
    print("Measurements in results/t1")


if __name__ == '__main__':
    main()
