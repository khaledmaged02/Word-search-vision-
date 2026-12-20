"""Stress the search stage of a frozen reading, not the live vocabulary selector."""
import csv
from pathlib import Path
import cv2 as cv

from audit_t123 import ROOT, paths, AZ
from ar_wordsearch.still import solve
from ar_wordsearch.t1_input.check_photos import sample_lists
from ar_wordsearch.t1_input.experiment import write_csv
from ar_wordsearch.t1_input.preprocess import flatten_lighting
from ar_wordsearch.t1_input.source import VideoSource
from ar_wordsearch.t2_grid import build_neighbors
from ar_wordsearch.t3_words.reader import (component_scores, extract_tiles,
                                           ranked_readings, rotate_tiles)
from ar_wordsearch.t3_words.search import find_exact
from ar_wordsearch.t3_words.uncertain import find_uncertain

PROBES = set("""ROBOT CAT DOG TEST WORD HELLO GRID PAPER CORNERS SHAPE SAND GREEN EARTH OCEAN ROUND
WORLD SHADOW FILTER CORNER PIXEL VISION MATRIX EDGE OPENCV CAMERA CODE LEVEL CLOCK LIGHT PHONE HONEY
LEMON LABEL ROBOTS ROCKET TREE BIRD TONE HOPE COMPUTER PRINT OPAL DOOR ROBOTICS STONE WATER PLANT HAND
KITE FIRE BOOK MOON ROAD MOUSE DESK TABLE GAME RAIN TRAIN SAFE FACE OPEN BLUE ROSE APPLE GLASS DREAM
BLACK WHITE WORK CLOUD SYRIA READ SUNSET FOCUS SCREEN STAR FILE TEXT IRIS""".split())


def challenge(frame, size, ref, vocabulary):
    diag = {}
    result = solve(frame, vocabulary, diagnostics=diag)
    if result is None or (result.grid.rows, result.grid.cols) != (size, size):
        raise ValueError("Check detection first")
    grid = result.grid
    gray = flatten_lighting(grid.gray, size, size, recovered=grid.recovered)
    tiles = rotate_tiles(extract_tiles(gray, size, size), result.turns)
    scores = component_scores(tiles, blurred=diag["reader"] != "blurred")
    secondary = ranked_readings(scores, size, size)
    neighbors = build_neighbors(size, size)
    confirmed = {p for hits in result.matches.values() for hit in hits for p in hit.cells}

    def count(words):
        # Each query is independent. A reference word that is actually in
        # this grid must never be treated as a negative example.
        absent = {w for w in words if not paths(ref, w)}
        exact = {w for w in absent if find_exact(result.board, w, neighbors)}
        likely = {w for w in absent-exact if find_uncertain(
            result.readings, w, neighbors, confirmed, secondary)}
        return len(absent), len(exact), len(likely)

    present = {w for w in vocabulary(size, size) if paths(ref, w)}
    changed = {w[:i]+ch+w[i+1:] for w in present for i in range(len(w))
               for ch in AZ if w[i]!=ch}
    return count(PROBES) + count(changed)


if __name__ == "__main__":
    directory = ROOT/"results"/"t1"/"printed_20261218"
    source = ROOT/"snapshots"/"20261218_142840_049626"
    refs, vocab = sample_lists()
    rows = []
    fields = ("absent", "wrong_exact", "wrong_uncertain", "one_letter_changes",
              "change_wrong_exact", "change_wrong_uncertain")
    with (directory/"comparison.csv").open(encoding="utf-8-sig", newline="") as handle:
        for record in csv.DictReader(handle):
            n = int(record["size"])
            name = Path(record["file"]).name
            pixels = VideoSource(str(source/name), cv).read()
            trials = challenge(pixels, n, refs[n, n], vocab)
            rows.append(dict(image=name, **dict(zip(fields, trials))))
    write_csv(directory/"negative_checks.csv", rows)
    print({k:sum(r[k] for r in rows) for k in fields})
