"""T2. Cell geometry. The image detector is in detect.py."""

from ..contracts import Neighbors

# Image rows grow downwards. Columns grow to the right.
DIRECTIONS = {
    "E":  (0, 1),    "W":  (0, -1),
    "S":  (1, 0),    "N":  (-1, 0),
    "SE": (1, 1),    "NW": (-1, -1),
    "SW": (1, -1),   "NE": (-1, 1),
}


def build_neighbors(rows: int, cols: int) -> Neighbors:
    if rows < 1 or cols < 1:
        raise ValueError("Grid dimensions must be positive.")
    neighbors = {}
    for row in range(rows):
        for col in range(cols):
            valid = {}
            for name, (dr, dc) in DIRECTIONS.items():
                r, c = row + dr, col + dc
                if 0 <= r < rows and 0 <= c < cols:
                    valid[name] = (r, c)
            neighbors[row, col] = valid
    return neighbors
