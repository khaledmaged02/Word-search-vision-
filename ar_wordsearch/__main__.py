"""Run from the project root using python -m ar_wordsearch --demo."""
import argparse
import sys
from pathlib import Path

from .t2_grid import build_neighbors
from .t3_words.search import find_exact, load_board, load_words

ROOT = Path(__file__).resolve().parent.parent


def text_demo(path, words):
    board = load_board(path)
    neighbors = build_neighbors(len(board), len(board[0]))
    print("TEXT GRID | positions start at 0 (row, column)")
    for row in board:
        print(" ".join(row))
    print()
    for word in words:
        matches = find_exact(board, word, neighbors)
        if not matches:
            print(f"{word:16} NOT FOUND")
        for match in matches:
            print(f"{word:16} {match.direction:>2}  {match.start} -> {match.end}")


def main():
    # Redirected Windows output may use a legacy code page. A valid Arabic
    # path must not make a completed solve appear to have failed.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description="AR Word Search")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="use the practice text grid")
    mode.add_argument("--sample", action="store_true", help="compare preprocessing on the built-in photo")
    mode.add_argument("--grid", type=Path, help="custom text grid")
    mode.add_argument("--source", help="camera, video or image folder. Press R to solve one frame")
    mode.add_argument("--photo", type=Path, help="solve a still image")
    parser.add_argument("--output", type=Path, default=Path("solution.png"), help="PNG for --photo")
    parser.add_argument("--words", type=Path, default=ROOT / "words.txt")
    parser.add_argument("--debug", action="store_true", help="show four processing stages in one window")
    parser.add_argument("--mirror", action="store_true", help="Flip mirrored input before recognition")
    args = parser.parse_args()
    try:
        words = load_words(args.words)
        if args.sample:
            from .t1_input.preview import preview
            preview(str(ROOT / "example" / "scene.png"), True, words)
        elif args.photo is not None:
            from .still import solve_file
            solve_file(args.photo, words, args.output)
        elif args.source is not None:
            from .t1_input.preview import preview
            print("Press R to freeze and solve, P to resume video, Q to quit.")
            preview(args.source, args.debug, words, mirror=args.mirror)
        else:
            text_demo(args.grid or ROOT / "example" / "grid.txt", words)
    except ModuleNotFoundError as ex:
        parser.error(f"{ex}. Install preview dependencies: python -m pip install -r requirements.txt")
    except (ValueError, OSError) as ex:
        parser.error(str(ex))


if __name__ == "__main__":
    main()
