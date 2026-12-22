import cv2 as cv
import numpy as np

# Colors in OpenCV's BGR order.
COLORS = ((177, 194, 48), (32, 174, 255), (230, 151, 110),
          (164, 135, 231), (108, 197, 149), (202, 152, 157),
          (90, 215, 247), (246, 145, 215), (190, 233, 100), (135, 125, 255))
DOUBTFUL = (20, 140, 255)
MISSING = (158, 158, 164)


def make_layer(board, matches, focus=None, *, plane_size=(640, 640),
            centers=None, uncertain=None):
    """Build the transparent layer in grid coordinates, then map it to the photo."""
    width, height = plane_size
    rows, cols = len(board), len(board[0])
    ink = np.full((height, width, 3), 255, np.uint8)
    thickness = round(.68 * min(width / cols, height / rows))

    def center(cell):
        r, c = cell
        return round((c + .5)*width/cols), round((r + .5)*height/rows)

    for i, (word, paths) in enumerate(matches.items()):
        if focus and word != focus:
            continue
        for match in paths:
            color = COLORS[i % len(COLORS)]
            if centers is None:
                cv.line(ink, center(match.start), center(match.end), color, thickness, cv.LINE_AA)
            else:
                points = np.rint([centers[cell] for cell in match.cells]).astype(np.int32)
                if len(points) == 1:
                    cv.circle(ink, tuple(points[0]), thickness//2, color, -1, cv.LINE_AA)
                else:
                    cv.polylines(ink, [points], False, color, thickness, cv.LINE_AA)

    # Dots, never a solid line, for a path with ambiguous letters.
    for word, paths in (uncertain or {}).items():
        if focus and word != focus:
            continue
        for path in paths:
            for cell in path.cells:
                p = center(cell) if centers is None else tuple(np.rint(centers[cell]).astype(int))
                cv.circle(ink, p, thickness//3, DOUBTFUL, -1, cv.LINE_AA)

    return ink


def apply_layer(frame, ink, inverse, hidden=None, *, occlusion=None):
    height, width = ink.shape[:2]
    plane = np.float32([[[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]]])
    corners = cv.perspectiveTransform(plane, inverse)
    x, y, w, h = cv.boundingRect(corners)
    left, top = max(x-2, 0), max(y-2, 0)
    right, bottom = min(x+w+2, frame.shape[1]), min(y+h+2, frame.shape[0])
    if right <= left or bottom <= top:
        return frame
    size = right-left, bottom-top
    translate = np.float64([[1, 0, -left], [0, 1, -top], [0, 0, 1]])
    local = translate @ inverse
    if hidden is not None and hidden.any():
        ink = ink.copy()
        mask = cv.resize(hidden.astype(np.uint8), (width, height), interpolation=cv.INTER_NEAREST)
        ink[mask != 0] = 255
    warped = cv.warpPerspective(ink, local, size, borderValue=(255, 255, 255))
    if occlusion is not None:
        mask_h, mask_w = occlusion.shape
        scale = np.diag([width/mask_w, height/mask_h, 1.])
        covered = cv.warpPerspective(occlusion, local @ scale, size, flags=cv.INTER_NEAREST)
        warped[covered != 0] = 255
    # Blend only the bounding rectangle of the sheet.
    original = frame[top:bottom, left:right]
    tinted = cv.multiply(original, warped, scale=1/255)
    result = frame.copy()
    result[top:bottom, left:right] = cv.addWeighted(original, .30, tinted, .70, 0)
    return result


def project(frame, board, matches, inverse, focus=None, *, plane_size=(640, 640),
            centers=None, uncertain=None):
    ink = make_layer(board, matches, focus, plane_size=plane_size,
                     centers=centers, uncertain=uncertain)
    return apply_layer(frame, ink, inverse)


def word_bar(screen, solution):
    if solution is None:
        return
    font = cv.FONT_HERSHEY_SIMPLEX
    labels = []
    for index, (word, hits) in enumerate(solution.matches.items()):
        if word in solution.uncertain:
            labels.append(("?" + word, DOUBTFUL))
        elif hits:
            labels.append((word, COLORS[index % len(COLORS)]))
        else:
            labels.append(("-" + word, MISSING))
    width = sum(cv.getTextSize(word, font, .55, 1)[0][0] + 16 for word, _ in labels)
    scale = min(1., (screen.shape[1]-16) / max(width, 1))
    x = 8
    for word, color in labels:
        cv.putText(screen, word, (x, 61), font, .55*scale, color, 1, cv.LINE_AA)
        x += cv.getTextSize(word, font, .55*scale, 1)[0][0] + int(16*scale)
