import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ar_wordsearch.t2_grid import build_neighbors
from ar_wordsearch.t3_words.search import find_exact, load_board, load_words

ROOT = Path(__file__).resolve().parents[1]


def search(board, word):
    return find_exact(board, word, build_neighbors(len(board), len(board[0])))


class GridTests(unittest.TestCase):
    def test_corner_edge_center(self):
        for size in (8, 12, 16):
            n = build_neighbors(size, size)
            self.assertEqual(len(n), size * size)
            self.assertEqual(len(n[0, 0]), 3)
            self.assertEqual(len(n[size - 1, 3]), 5)
            self.assertEqual(len(n[3, 3]), 8)
            self.assertEqual(n[1, 1]["NW"], (0, 0))
            self.assertNotIn("W", n[0, 0])

    def test_bad_dimensions(self):
        with self.assertRaises(ValueError):
            build_neighbors(0, 5)

    def test_eight_directions(self):
        board = ("ABC", "DXE", "FGH")
        for letter, direction in zip("ABCDEFGH", ("NW", "N", "NE", "W", "E", "SW", "S", "SE")):
            with self.subTest(direction=direction):
                result, = search(board, "X" + letter)
                self.assertEqual(result.direction, direction)
                self.assertEqual(result.start, (1, 1))

    def test_no_bending_or_wraparound(self):
        self.assertFalse(search(("ABC", "DEF", "GHI"), "ABE"))
        self.assertFalse(search(("ABC", "DEF", "GHI"), "CDE"))

    def test_repeated_word_and_palindrome(self):
        hits = search(("LEVEL", "XXXXX", "LEVEL"), "LEVEL")
        self.assertEqual(len(hits), 2)
        self.assertEqual({hit.start[0] for hit in hits}, {0, 2})

    def test_one_letter(self):
        self.assertEqual(len(search(("AX", "XA"), "A")), 2)

    def test_demo_paths(self):
        board = load_board(ROOT / "example" / "grid.txt")
        words = load_words(ROOT / "words.txt")
        self.assertEqual([len(search(board, w)) for w in words], [1, 1, 1, 1, 1, 0])
        pixel, = search(board, "pixel")
        opencv, = search(board, "OPENCV")
        self.assertEqual(pixel.cells, ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)))
        self.assertIn(pixel.start, opencv.cells)

    def test_words_bom_blank_lines_repeats(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "words.txt"
            p.write_text("test\n\ntest\nQUIZ\nlevel\nword\n", encoding="utf-8-sig")
            self.assertEqual(load_words(p), ["TEST", "TEST", "QUIZ", "LEVEL", "WORD"])

    def test_invalid_lists(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "words.txt"
            for data in ("X\n" * 4, "X\n" * 11, "X\n" * 4 + "X1"):
                p.write_text(data, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_words(p)

    def test_bad_boards(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "grid.txt"
            for data in ("", "A\n", "ABCDEFGH\n" * 7 + "SHORT", "A" * 17 + "\n"):
                p.write_text(data, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_board(p)


if __name__ == "__main__":
    unittest.main()
