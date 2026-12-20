"""Reproduce the camera stills, geometry sweep and 720p video measurements."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import platform
from statistics import median
import sys
import tempfile
from time import perf_counter

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ar_wordsearch.practice import sheet
from ar_wordsearch.still import solve
from ar_wordsearch.t1_input.check_photos import sample_lists
from ar_wordsearch.t1_input.experiment import write_csv
from ar_wordsearch.t1_input.preprocess import prepare
from ar_wordsearch.t1_input.preview import annotate
from ar_wordsearch.t1_input.source import VideoSource
from ar_wordsearch.t2_grid import build_neighbors
from ar_wordsearch.t3_words.search import find_exact, load_board, load_words
from ar_wordsearch.t4_tracking.live import LiveSolver
from ar_wordsearch.t5_overlay.draw import word_bar


def accuracy(frame, board, words, selector):
    trace = {}
    start = perf_counter()
    result = solve(frame, selector, diagnostics=trace)
    elapsed = (perf_counter()-start)*1000
    size = len(board)
    neighbors = build_neighbors(size, size)
    expected = {(word, m.cells) for word in words for m in find_exact(board, word, neighbors)}
    exact, possible = set(), set()
    correct_size = result is not None and (result.grid.rows, result.grid.cols) == (size, size)
    observed = result.board if correct_size else ("?"*size,)*size
    if result is not None:
        exact = {(w, m.cells) for w, hits in result.matches.items() for m in hits}
        possible = {(w, m.cells) for w, hits in result.uncertain.items() for m in hits}
    pairs = Counter(zip("".join(board), "".join(observed)))
    row = dict(size=size, detected=int(correct_size), cells=size**2,
               correct=sum(k for (a, b), k in pairs.items() if a == b),
               present=len(expected), exact=len(expected & exact), tentative=len(expected & possible),
               wrong=len((exact | possible) - expected),
               missed=" ".join(sorted(w for w, _ in expected-exact-possible)),
               reader=trace.get("reader", ""), detection=trace["selected"], ms=round(elapsed, 2))
    return row, pairs


def check_photos(output, folder):
    refs, vocabulary = sample_lists()
    rows, counts = [], Counter()
    with (ROOT/"validation"/"session.csv").open(encoding="utf-8-sig") as src:
        for case in csv.DictReader(src):
            size = int(case["size"])
            frame = VideoSource(str(folder / case["file"]), cv).read()
            # Size and truth are used only for scoring. The callable supplied
            # to solve selects a text list after the image has been detected.
            item, pairs = accuracy(frame, refs[size, size], vocabulary(size, size), vocabulary)
            counts.update(pairs)
            rows.append(dict(file=case["file"], **item))
            print(case["file"], item["detection"], item["exact"], item["tentative"],
                  item["missed"], flush=True)
    write_csv(output/"photos.csv", rows)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    matrix = [dict(truth=a, **{b: counts[a,b] for b in letters+"?"}) for a in letters]
    write_csv(output/"confusion.csv", matrix)


def render_board(page, pitch, tilt=0, angle=0):
    """Project a planar board with a pinhole camera and a known yaw angle."""
    radius = pitch*4
    x = radius*np.float32([-1, 1, 1, -1])
    y = radius*np.float32([-1, -1, 1, 1])
    yaw = np.deg2rad(tilt)
    depth = 1 + x*np.sin(yaw)/1150
    destination = np.float32(np.c_[x*np.cos(yaw)/depth, y/depth])
    rotation = cv.getRotationMatrix2D((0, 0), angle, 1)
    destination = cv.transform(destination[None], rotation)[0] + np.float32([640, 360])
    source = np.float32([[72,124], [872,124], [872,924], [72,924]])
    matrix = cv.getPerspectiveTransform(source, destination)
    scene = cv.warpPerspective(page, matrix, (1280,720), borderValue=(81, 77, 65))
    return scene, destination


def geometry(output):
    board = load_board(ROOT/"example/grid.txt")
    words = load_words(ROOT/"words.txt")
    page = sheet(board)
    rows = []
    for test, values in (("cell_px", range(8, 41, 2)), ("yaw_deg", range(0, 81, 5)),
                         ("rotation_deg", (0, 30, 45, 70, 90, 130, 180, 240, 270, 315))):
        for value in values:
            pitch = value if test == "cell_px" else 48
            frame, _ = render_board(page, pitch, value if test=="yaw_deg" else 0,
                                    value if test=="rotation_deg" else 0)
            item, _ = accuracy(frame, board, words, words)
            rows.append(dict(test=test, value=value, **item))
    write_csv(output/"geometry.csv", rows)


def video(output):
    """Unpaced MJPEG replay, including video decoding, drawing and labels."""
    board = load_board(ROOT/"example/grid.txt")
    words = load_words(ROOT/"words.txt")
    page = sheet(board)
    truth, records = [], []
    with tempfile.TemporaryDirectory() as temp:
        path = str(Path(temp)/"sequence.avi")
        writer = cv.VideoWriter(path, cv.VideoWriter_fourcc(*"MJPG"), 30, (1280,720))
        if not writer.isOpened():
            raise OSError("MJPG unavailable")
        try:
            for index in range(160):
                step = max(0, index-60)
                frame, corners = render_board(page, 54, 18*np.sin(step/30), 14*np.sin(step/22))
                phase = "static" if index < 60 else "motion"
                if 105 <= index < 130:
                    phase = "cover25"
                    mask = np.zeros_like(page)
                    mask[324:724, 272:672] = 255
                    src = np.float32([[72,124],[872,124],[872,924],[72,924]])
                    area = cv.warpPerspective(mask, cv.getPerspectiveTransform(src, corners),
                                              (1280, 720))
                    frame[area[:, :, 0] > 127] = (85, 130, 189)
                writer.write(frame)
                truth.append((phase, corners))
        finally:
            writer.release()
        stream = VideoSource(path, cv)
        live = LiveSolver(words)
        try:
            for index, (phase, expected) in enumerate(truth):
                before = live.detections
                start = perf_counter()
                frame = stream.read()
                gray, scale = prepare(frame, cv)
                view = live.update(frame, gray, scale)
                view = view.copy()
                annotate(view, f"{live.state}  1280x720  {live.timings}", "Video measurement", cv)
                word_bar(view, live.solution)
                elapsed = (perf_counter()-start)*1000
                error = ""
                covered_tint = ""
                if live.state == "TRACK":
                    corners = cv.perspectiveTransform(live.grid.corners[None], live.motion)[0]
                    error = round(float(np.linalg.norm(corners-expected, axis=1).mean()), 3)
                    if phase == "cover25":
                        # Only inspect the colored insert, with a small inset for codec bleed.
                        mask = cv.inRange(frame,(75,120,178),(96,140,200))
                        interior = cv.erode(mask, np.ones((7,7),np.uint8)) > 0
                        covered_tint = int(np.count_nonzero(cv.absdiff(view, frame)[interior].max(1)>3))
                records.append(dict(frame=index, phase=phase, state=live.state,
                                    full_detection=live.detections-before,
                                    frame_ms=round(elapsed, 3), corner_error_px=error,
                                    covered_pixels_tinted=covered_tint,
                                    found=sum(bool(h) for h in live.solution.matches.values())
                                          if live.solution else 0))
        finally:
            stream.close()
    write_csv(output/"video.csv", records)
    metrics = []
    for phase in ("static", "motion", "cover25", "all"):
        part = [r for r in records if r["phase"] == phase or phase == "all"]
        errors = [r["corner_error_px"] for r in part if r["corner_error_px"] != ""]
        tinted = [r["covered_pixels_tinted"] for r in part if r["covered_pixels_tinted"] != ""]
        metrics.append(dict(phase=phase, frames=len(part), tracked=len(errors),
                            full_detections=sum(r["full_detection"] for r in part),
                            median_fps=round(median(1000/r["frame_ms"] for r in part), 2),
                            mean_error_px=round(float(np.mean(errors)), 3) if errors else "",
                            max_tint=max(tinted) if tinted else "",
                            python=platform.python_version(), opencv=cv.__version__, numpy=np.__version__))
    write_csv(output/"video_summary.csv", metrics)
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT/"snapshots"/"20261218_222252_667173")
    parser.add_argument("--out", type=Path, default=ROOT/"results"/"final")
    parser.add_argument("--only", choices=["photos", "geometry", "video"])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.only in (None, "photos"):
        check_photos(args.out, args.folder)
    if args.only in (None, "geometry"):
        geometry(args.out)
    if args.only in (None, "video"):
        video(args.out)

