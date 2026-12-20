"""Exact straight-line search on a board of recognized letters."""
from pathlib import Path

from ..contracts import Board, Cell, Match, Neighbors


def _letters(value: str) -> str:
    if not value.isascii() or not value.isalpha():
        raise ValueError(f"Expected English letters A-Z, got {value!r}.")
    return value.upper()


def load_words(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    words = [_letters(line.strip()) for line in lines if line.strip()]
    if not 5 <= len(words) <= 10:
        raise ValueError("Provide 5 to 10 words, one per line.")
    return words


def load_board(path: Path) -> Board:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    board = tuple(_letters("".join(line.split())) for line in lines if line.strip())
    if not 8 <= len(board) <= 16 or not 8 <= len(board[0]) <= 16:
        raise ValueError("Expected 8 to 16 rows and 8 to 16 columns.")
    if any(len(row) != len(board[0]) for row in board):
        raise ValueError("Rows must have equal length.")
    return board


def _follow(board: Board, word: str, start: Cell, direction: str,
            neighbors: Neighbors) -> tuple[Cell, ...]:
    # The caller already checked the first letter.
    path = [start]
    for letter in word[1:]:
        cell = neighbors[path[-1]].get(direction)
        if cell is None:
            return ()  # We have reached the edge.
        row, col = cell
        if board[row][col] != letter:
            return ()
        path.append(cell)
    return tuple(path)


def find_exact(board: Board, word: str, neighbors: Neighbors) -> list[Match]:
    """Return all distinct paths. An empty list means no exact match."""
    word = _letters(word)
    matches = []
    seen = set()
    for start, directions in neighbors.items():
        row, col = start
        if board[row][col] != word[0]:
            continue
        if len(word) == 1:
            matches.append(Match(word, "HERE", (start,)))
            continue
        for direction in directions:
            path = _follow(board, word, start, direction, neighbors)
            if path and path not in seen:
                matches.append(Match(word, direction, path))
                seen.add(path)
                # With a palindrome, scanning backwards rediscovers the same cells.
                seen.add(path[::-1])
    return matches
