from types import SimpleNamespace
import unittest

from ar_wordsearch.t2_grid import build_neighbors
from ar_wordsearch.contracts import Match
from ar_wordsearch.t3_words.uncertain import consistent_paths, find_uncertain


def search(line, word, alternatives):
    rows = []
    for r, text in enumerate(line):
        row = []
        for c, letter in enumerate(text):
            extra, scores = alternatives.get((r, c), ("", (.99,)))
            row.append(SimpleNamespace(letters=letter + extra, scores=scores))
        rows.append(row)
    return find_uncertain(rows, word, build_neighbors(len(line), len(line[0])))


class UncertainTests(unittest.TestCase):
    def test_conflicting_guesses_are_not_drawn(self):
        cells = tuple((0, col) for col in range(5))
        a = Match("HOUSE", "E", cells)
        b = Match("MOUSE", "E", cells)
        self.assertFalse(consistent_paths({"HOUSE": [a], "MOUSE": [b]}))

    def test_protect_an_exact_crossing_and_strong_short_word(self):
        row = tuple(SimpleNamespace(letters=ch, scores=(.98,)) for ch in "REA")
        n = build_neighbors(1, 4)
        readings = (row + (SimpleNamespace(letters="BD", scores=(.88,.86)),),)
        self.assertFalse(find_uncertain(readings, "READ", n, {(0, 3)}))
        readings[0][-1].scores = (.93, .925)
        self.assertFalse(find_uncertain(readings, "READ", n))

    def test_one_or_two_ambiguous_alternatives(self):
        hints = {(0, 0): ("OC", (.82, .81, .80)), (0, 4): ("R", (.85, .83))}
        path, = search(["GAMENA"], "CAMERA", hints)
        self.assertEqual(path.cells, tuple((0, i) for i in range(6)))
        result, = search(["GAMERA"], "CAMERA", hints)
        self.assertEqual(result.direction, "E")

    def test_second_reading_corroborates_a_double_replacement(self):
        glyphs = [("GC", (.82, .81)), ("A", (.99,)), ("M", (.99,)),
                  ("E", (.99,)), ("NR", (.85, .83)), ("A", (.99,))]
        readings = (tuple(SimpleNamespace(letters=letters, scores=scores)
                          for letters, scores in glyphs),)
        neighbors = build_neighbors(1, 6)
        second = [list(readings[0])]
        second[0][0] = SimpleNamespace(letters="GOQ")
        second[0][4] = SimpleNamespace(letters="NHP")
        self.assertFalse(find_uncertain(readings, "CAMERA", neighbors, corroboration=second))
        second[0][4] = SimpleNamespace(letters="NHR")
        self.assertTrue(find_uncertain(readings, "CAMERA", neighbors, corroboration=second))

    def test_reject_confident_unrelated_and_short_guesses(self):
        for scores in [(.99, .98), (.85, .65), (.89, .78)]:
            self.assertFalse(search(["GAMERA"], "CAMERA", {(0,0): ("C", scores)}))
        self.assertFalse(search(["GAMERA"], "ROBOT", {}))
        self.assertFalse(search(["HIT"], "HAT", {(0,1): ("A", (.83, .82))}))

    def test_reject_competing_locations_and_exact_match(self):
        hints = {(r, 0): ("C", (.88, .86)) for r in range(2)}
        self.assertFalse(search(["GAMERA", "GAMERA"], "CAMERA", hints))
        self.assertFalse(search(["GAMERA", "CAMERA"], "CAMERA", hints))
