"""Shared coordinates use (row, column), starting at zero. Image points use (x, y)."""
from dataclasses import dataclass

Cell = tuple[int, int]
Board = tuple[str, ...]
Neighbors = dict[Cell, dict[str, Cell]]


@dataclass(frozen=True)
class Match:
    word: str
    direction: str
    cells: tuple[Cell, ...]

    @property
    def start(self) -> Cell:
        return self.cells[0]

    @property
    def end(self) -> Cell:
        return self.cells[-1]
