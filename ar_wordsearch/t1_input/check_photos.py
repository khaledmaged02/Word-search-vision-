"""Score a specified puzzle or a mixed session of bundled samples."""
import argparse
import csv
from hashlib import sha256
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2 as cv
import numpy as np

from ..still import solve
from ..t3_words.search import load_board, load_words
from .source import VideoSource

ROOT = Path(__file__).resolve().parents[2]


def sample_lists():
    """Only for the bundled examples, which all have different dimensions.

    The solver receives a vocabulary selector, never the reference boards.
    Explicit --grid/--words evaluation remains independent of detected size.
    """
    folder = ROOT / "validation" / "examples"
    university = load_words(folder / "words.txt")
    references, vocabularies = {}, {}
    for path, vocab in ((ROOT / "example/grid.txt", load_words(ROOT / "words.txt")),
                        (folder / "board_1.txt", university),
                        (folder / "board_2.txt", university),
                        (folder / "board_16.txt", load_words(folder / "words_16.txt"))):
        board = load_board(path)
        shape = (len(board), len(board[0]))
        if shape in references:
            raise ValueError("Ambiguous sample size. Use an explicit grid and vocabulary.")
        references[shape], vocabularies[shape] = board, vocab
    return references, lambda rows, cols: vocabularies.get((rows, cols), ())


def score(path, expected, words):
    """Report separate detection outcomes and end-to-end cell accuracy."""
    mixed = isinstance(expected, dict)
    height, width = (0, 0) if mixed else (len(expected), len(expected[0]))
    row = dict(image=path.name, status="invalid_image", rows="", cols="", correct=0,
               total=height * width, accuracy_pct=0.0, words_found="", uncertain="", elapsed_ms="")
    try:
        pixels = np.frombuffer(path.read_bytes(), np.uint8)
        frame = cv.imdecode(pixels, cv.IMREAD_COLOR) if pixels.size else None
    except (OSError, cv.error):
        return row
    if frame is None:
        return row
    before = perf_counter()
    diagnostics = {}
    result = solve(frame, words, diagnostics=diagnostics)
    row["elapsed_ms"] = round((perf_counter() - before)*1000, 2)
    if result is None:
        print("Rejected:", path.name, diagnostics["attempts"])
        row["status"] = "no_grid"
        return row
    row.update(rows=len(result.board), cols=len(result.board[0]))
    if mixed:
        expected = expected.get((row["rows"], row["cols"]))
        if expected is None:
            row["status"] = "unknown_sample"
            return row
        height, width = len(expected), len(expected[0])
        row["total"] = height * width
    if (row["rows"],row["cols"]) != (height,width):
        row["status"] = "wrong_size"
        return row
    actual, truth = ''.join(result.board), ''.join(expected)
    correct = sum(a == b for a,b in zip(actual,truth))
    row.update(status="read",correct=correct,accuracy_pct=round(100*correct/len(truth),2),
               words_found=" ".join(w for w,hits in result.matches.items() if hits),
               uncertain=" ".join(result.uncertain))
    return row


def evaluate(folder, expected, words, output):
    if not folder.is_dir():
        raise ValueError("No photos yet. Open Run.cmd, select camera mode, and press S to save a photo.")
    photos = [p for p in sorted(folder.iterdir()) if p.is_file()
              and p.suffix.lower() in VideoSource.EXTENSIONS]
    if not photos:
        raise ValueError("No supported images in the selected folder.")
    return score_files(photos, expected, words, output)


def score_files(photos, expected, words, output):
    if isinstance(expected, dict):
        # S on a frozen frame saves the very same pixels under a new name.
        # Preserve the originals and count identical PNG files only once.
        unique = {}
        for path in photos:
            try:
                key = sha256(path.read_bytes()).digest()
            except OSError:
                key = path
            unique.setdefault(key, path)
        if len(unique) != len(photos):
            print("Identical files ignored for scoring:", len(photos) - len(unique))
        photos = unique.values()
    results = [score(path,expected,words) for path in photos]
    output.parent.mkdir(exist_ok=True,parents=True)
    with output.open("w",encoding="utf-8-sig",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    return results


def main():
    parser = argparse.ArgumentParser(description="Score local photos of the same known puzzle.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--folder", type=Path, default=ROOT/"snapshots")
    source.add_argument("--latest", action="store_true", help="Score the most recent saved camera session")
    source.add_argument("--capture", action="store_true", help="Save and score only this camera session")
    source.add_argument("--photo", type=Path, help="Score one image without opening the camera")
    parser.add_argument("--samples", action="store_true", help="Bundled examples only, selected after detection")
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--words", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if args.output is None:
        name = f"session_{stamp}.csv" if args.capture or args.photo else "local_photos.csv"
        args.output = ROOT/"results/t1"/name
    if args.output.suffix.lower() != '.csv':
        parser.error("Choose a CSV file for the output.")
    try:
        if args.samples:
            if args.grid or args.words:
                parser.error("Use --samples or an explicit --grid / --words, not both.")
            expected, words = sample_lists()
        else:
            expected = load_board(args.grid or ROOT/"example/grid.txt")
            words = load_words(args.words or ROOT/"words.txt")
        if args.latest:
            sessions = [path for path in (ROOT/"snapshots").rglob("*")
                        if path.is_file() and path.suffix.lower() in VideoSource.EXTENSIONS]
            if not sessions:
                raise ValueError("No photos saved yet. Press S in camera mode.")
            args.folder = max(sessions, key=lambda path: path.stat().st_mtime).parent
        if args.capture:
            from .preview import preview
            args.folder = ROOT/"snapshots"/stamp
            preview("0", words=words, save_dir=args.folder)
            if not args.folder.exists():
                print("No photos saved. Press S to save a frame before quitting with Q.")
                return
        if args.photo:
            if not args.photo.is_file() or args.photo.suffix.lower() not in VideoSource.EXTENSIONS:
                raise ValueError("Pass an existing JPG or PNG file to --photo, or drop it on Run.cmd.")
            results = score_files([args.photo],expected,words,args.output)
        else:
            results = evaluate(args.folder,expected,words,args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for row in results:
        print(row['image'],row['status'],f"{row['correct']}/{row['total']}",row['words_found'],
              " ".join("?" + w for w in row["uncertain"].split()))
    if any(r["status"] in ("no_grid", "wrong_size") for r in results):
        print("quads = border candidates, checked = distinct outlines tested for a grid.")
        if not args.samples:
            print("A wrong size counts as a miss for the specified reference.")
    valid = [r for r in results if r['status'] != 'invalid_image']
    if valid and args.samples:
        matched = [r for r in valid if r['status'] == 'read']
        print(f"Known sample sizes: {len(matched)}/{len(valid)}. Unmatched frames have no known denominator.")
        if matched:
            accuracy = sum(r['correct'] for r in matched) / sum(r['total'] for r in matched)
            print(f"Letter accuracy on identified samples only: {accuracy:.1%}")
    elif valid:
        accuracy = sum(r['correct'] for r in valid) / sum(r['total'] for r in valid)
        print(f"End-to-end accuracy (misses count as zero): {accuracy:.1%}")
        print(f"Median solve time: {median(r['elapsed_ms'] for r in valid):.2f} ms")
    print("Local CSV:", args.output)


if __name__ == "__main__":
    main()
