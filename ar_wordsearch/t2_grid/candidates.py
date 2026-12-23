"""Shortlist plausible printed borders, including ones nested inside a phone."""
import cv2 as cv
import numpy as np


def _quad(contour, area):
    perimeter = cv.arcLength(contour, True)
    for epsilon in (.015, .025, .04):
        poly = cv.approxPolyDP(contour, epsilon * perimeter, True)
        if len(poly) != 4 or not cv.isContourConvex(poly):
            continue
        # A loose approximation of an irregular blob is not a frame.
        if abs(cv.contourArea(poly) / area - 1) > .12:
            continue
        edges = np.diff(np.vstack((poly[:, 0], poly[0, 0])), axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        if lengths.min() >= max(24, .20 * lengths.max()):
            return poly
    return None


def candidates(ink, limit=6):
    """Keep inner contours and rank thin double edges above screen outlines.

    The ratio is a preference only. A single edge is allowed when the other
    edge is broken. The caller must still check the actual letter lattice.
    """
    contours, tree = cv.findContours(ink, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    quads = {}
    for idx, contour in enumerate(contours):
        area = cv.contourArea(contour)
        if not .03 * ink.size <= area <= .985 * ink.size:
            continue
        poly = _quad(contour, area)
        if poly is not None:
            quads[idx] = (area, poly)

    paired = set()
    nested = set()
    for idx, (area, _) in quads.items():
        parent = int(tree[0, idx, 3])
        if parent in quads:
            nested.add(idx)
            if area >= .88 * quads[parent][0]:
                paired.add(parent)

    # Prefer the outside edge of the printed line over its inner duplicate.
    # Never choose the largest quadrilateral solely because of its area.
    def priority(idx):
        return (idx in paired, idx in nested, quads[idx][0])

    return [quads[i][1] for i in sorted(quads, key=priority, reverse=True)[:limit]]


def broken_borders(ink, limit=6):
    """Recover the outline of a thin connected frame interrupted by glare.

    A gap collapses contourArea to the area of the stroke itself. Require
    a long outline spanning a large convex hull, then verify the layout.
    """
    contours, _ = cv.findContours(ink, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    options = []
    for contour in contours:
        _, _, width, height = cv.boundingRect(contour)
        if width * height < .03 * ink.size:
            continue
        hull = cv.convexHull(contour)
        area = cv.contourArea(hull)
        if not .03 * ink.size <= area <= .985 * ink.size:
            continue
        if cv.contourArea(contour) > .25 * area:
            continue
        # A broken outline traces both sides of the remaining stroke.
        if cv.arcLength(contour, True) < 1.35 * cv.arcLength(hull, True):
            continue
        quad = _quad(hull, area)
        if quad is not None:
            options.append((area, quad))
    options.sort(key=lambda pair: pair[0], reverse=True)
    return [quad for _, quad in options[:limit]]


def bent_borders(ink, limit=3):
    """Propose approximate corners for bowed outlines, for lattice validation."""
    contours, _ = cv.findContours(ink, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    options = []
    for contour in contours:
        _, _, width, height = cv.boundingRect(contour)
        if width*height < .034*ink.size:
            continue
        hull = cv.convexHull(contour)
        area = cv.contourArea(hull)
        if not .032*ink.size <= area <= .96*ink.size:
            continue
        perimeter = cv.arcLength(hull, True)
        for epsilon in (.028, .043, .055):
            poly = cv.approxPolyDP(hull, epsilon*perimeter, True)
            if len(poly) != 4 or not cv.isContourConvex(poly):
                continue
            corners = poly[:,0]
            sides = np.linalg.norm(np.roll(corners,-1,axis=0)-corners,axis=1)
            coverage = cv.contourArea(poly)/area
            if coverage >= .76 and sides.min() >= max(25, .18*sides.max()):
                options.append((coverage*area, corners))
                break
    distinct = []
    for _, corners in sorted(options, key=lambda item:item[0], reverse=True):
        if any(np.linalg.norm(corners[:,None]-old[None,:],axis=2).min(axis=1).max() < 5
               for old in distinct):
            continue
        distinct.append(corners)
        if len(distinct) == limit:
            break
    return distinct
