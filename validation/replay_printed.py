"""Replay a labelled session, using independent paths from the university key.

From the project directory run python -B validation/replay_printed.py.
Input photos stay local. The manifest contains their original pixel hashes.
"""
import argparse
import csv
from collections import Counter
import hashlib
from pathlib import Path
from string import ascii_uppercase
from statistics import median
from time import perf_counter

import cv2 as cv
import numpy as np

from audit_t123 import ROOT, paths, verify_keys
from ar_wordsearch.still import solve
from ar_wordsearch.t1_input.check_photos import sample_lists
from ar_wordsearch.t1_input.experiment import write_csv
from ar_wordsearch.t1_input.source import VideoSource


def evaluate(folder, manifest, output):
    refs, vocab = sample_lists()
    verify_keys(vocab(10, 10))
    with manifest.open(encoding="utf-8-sig", newline="") as src:
        cases = list(csv.DictReader(src))
    seen = set()
    rows, letters = [], Counter()
    for case in cases:
        name, size = case["file"], int(case["size"])
        if Path(name).name != name or Path(name).suffix.lower() != ".png":
            raise ValueError(f"Expected a capture name, got {name}")
        frame = VideoSource(str(folder / name), cv).read()
        key = hashlib.sha256(frame).hexdigest()
        if key in seen or key != case["pixels_sha256"]:
            raise ValueError(f"Duplicate or changed input: {name}")
        seen.add(key)
        start = perf_counter()
        solution = solve(frame, vocab)
        elapsed = (perf_counter()-start)*1000
        # The reference dimensions are used for scoring only, after solve.
        expected = refs[size, size]
        correct_size = (solution is not None and
                        (solution.grid.rows, solution.grid.cols) == (size, size))
        observed = solution.board if correct_size else ("?"*size,)*size
        correct = 0
        for a, b in zip("".join(expected), "".join(observed)):
            correct += a == b
            letters[a, b] += 1
        truth = {(word, p) for word in vocab(size, size) for p in paths(expected, word)}
        exact, uncertain = set(), set()
        if solution is not None:
            exact = {(w, m.cells) for w, hits in solution.matches.items() for m in hits}
            uncertain = {(w, m.cells) for w, hits in solution.uncertain.items() for m in hits}
            if exact & uncertain:
                raise ValueError("A path cannot have both labels")
        rows.append(dict(file=name, size=size, detected=int(correct_size), cells=size**2,
                         correct=correct, present=len(truth), exact=len(truth & exact),
                         tentative=len(truth & uncertain), wrong=len((exact | uncertain)-truth),
                         missed=" ".join(sorted(w for w, _ in truth-exact-uncertain)),
                         solve_ms=round(elapsed, 2)))
    if not rows:
        raise ValueError("The session manifest is empty")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"replay.csv", rows)
    confusion = [dict(actual=a, **{b: letters[a, b] for b in ascii_uppercase+"?"})
                 for a in ascii_uppercase]
    write_csv(output/"paper_confusion.csv", confusion)
    print("Frames", len(rows), "Median solve ms", median(r["solve_ms"] for r in rows))
    for k in ("detected", "cells", "correct", "present", "exact", "tentative", "wrong"):
        print(k, sum(r[k] for r in rows))
    print("Most common errors", [(a,b,n) for (a,b),n in letters.most_common() if a!=b][:10])


if __name__ == "__main__":
    results = ROOT/"results"/"t1"/"printed_20261218"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT/"snapshots"/"20261218_142840_049626")
    parser.add_argument("--manifest", type=Path, default=results/"comparison.csv")
    parser.add_argument("--output", type=Path, default=results)
    args = parser.parse_args()
    evaluate(args.folder, args.manifest, args.output)
