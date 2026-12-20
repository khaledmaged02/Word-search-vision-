"""Conservative fallback for uncertain letters. Never edit the board."""
from ..contracts import Match


def _plausible(reading, letter):
    """The runner-up must be visually close to a genuinely ambiguous winner."""
    if letter not in reading.letters[1:3]:
        return False
    top = reading.scores[0]
    other = reading.scores[reading.letters.index(letter)]
    return .68 <= other <= top < .96 and top - other <= .045


def find_uncertain(readings, word, neighbors, confirmed=(), corroboration=None):
    """Search a missing word using at most two low-confidence alternatives.

    Require three primary letters for one change and four for two changes.
    For two changes, a second reading must support at least one of them
    when that reading is available.
    Suppress competing locations instead of choosing one arbitrarily.
    """
    budget = min(2, len(word) // 3)
    if len(word) < 4:
        return []
    places = {}
    for start, directions in neighbors.items():
        first = readings[start[0]][start[1]]
        if first.letters[0] != word[0] and not _plausible(first, word[0]):
            continue
        for direction in directions:
            path = []
            cell = start
            changes = 0
            for letter in word:
                if cell is None:
                    break
                reading = readings[cell[0]][cell[1]]
                if reading.letters[0] != letter:
                    if cell in confirmed or changes == budget or not _plausible(reading, letter):
                        break
                    # A four-letter word has little context. Overriding a
                    # strong reading requires a near tie AND a second view.
                    if len(word) == 4 and reading.scores[0] >= .90:
                        if corroboration is None or reading.scores[0] - reading.scores[1] > .01:
                            break
                        other = corroboration[cell[0]][cell[1]]
                        if (letter != reading.letters[1] or letter not in other.letters[:2]
                                or other.scores[0] - other.scores[other.letters.index(letter)] > .03):
                            break
                    changes += 1
                path.append(cell)
                cell = neighbors[cell].get(direction)
            else:
                if not changes:
                    return []
                cells = tuple(path)
                key = min(cells, cells[::-1]) if word == word[::-1] else cells
                places.setdefault(key, Match(word, direction, cells))
                if len(places) > 1:
                    return []
    paths = list(places.values())
    if paths and corroboration is not None:
        changed_cells = [(r, c, letter) for (r, c), letter in zip(paths[0].cells, word)
                         if readings[r][c].letters[0] != letter]
        if len(changed_cells) == 2 and not any(letter in corroboration[r][c].letters[:3]
                                              for r, c, letter in changed_cells):
            return []
    return paths


def consistent_paths(proposals):
    """Two tentative words cannot require different letters at one cell."""
    letters = {}
    for paths in proposals.values():
        for path in paths:
            for cell, ch in zip(path.cells, path.word):
                letters.setdefault(cell, set()).add(ch)
    conflicts = {cell for cell, chars in letters.items() if len(chars) > 1}
    return {word: paths for word, paths in proposals.items()
            if all(conflicts.isdisjoint(p.cells) for p in paths)}
