"""Measure bend recovery, shadow preservation and finger boundaries at 720p."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import cv2 as cv
import numpy as np

from live16 import projection, score, write_csv

ROOT = Path(__file__).resolve().parents[1]


def bend(page, amplitude, *, position=.5, axis=0):
    y, x = np.indices(page.shape[:2], dtype=np.float32)
    coordinate = x if axis == 0 else y
    offset = 72 if axis == 0 else 124
    progress = (coordinate-offset)/1600
    shift = amplitude*np.maximum(0, np.minimum(progress/position, (1-progress)/(1-position)))
    if axis == 0:
        y -= shift
    else:
        x -= shift
    return cv.remap(page, x, y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def test_bends(page, words, expected, out):
    from ar_wordsearch.still import solve
    rows = []
    for axis, position, amplitude, yaw in (
            (0,.5,0,10), (0,.5,45,20), (0,.5,85,20), (0,.5,117,24),
            (0,.34,83,36), (0,.66,83,36), (1,.5,90,21), (1,.66,88,36)):
        image, _ = projection(bend(page, amplitude, axis=axis, position=position), 30, yaw, 12)
        traces = {}
        start = perf_counter()
        result = solve(image, words, diagnostics=traces)
        elapsed = (perf_counter()-start)*1000
        exact, uncertain, wrong = score(result, expected)
        rows.append(dict(axis=axis, crease=position, offset=amplitude, yaw=yaw,
                         detected=int(result is not None and
                                      result.grid.rows==result.grid.cols==16),
                         exact=exact, tentative=uncertain, wrong=wrong,
                         method=traces.get("selected") or "", ms=round(elapsed,1)))
    write_csv(out/"bend.csv", rows)
    print("Bends", rows, flush=True)


def test_light(page, words, out):
    from ar_wordsearch.t1_input.preprocess import prepare
    from ar_wordsearch.t4_tracking.live import LiveSolver

    y, x = np.indices(page.shape[:2], dtype=np.float32)
    fingers = np.zeros(page.shape[:2], np.uint8)
    for start, end in (((18,1450),(634,1280)), ((52,1630),(688,1475)), ((60,1300),(562,1075))):
        cv.line(fingers,start,end,255,90,cv.LINE_AA)
    cv.ellipse(fingers, (40,1520), (164,236), 27, 0, 360, 255, -1)
    rows = []
    for exposure in (1.0,.55,.36):
        shaded = x+.32*y >= 995
        factor = np.where(shaded, exposure, 1.).astype(np.float32)
        lighting = cv.GaussianBlur(factor,(0,0),5)
        paper = np.uint8(page*lighting[...,None])
        for with_fingers in (False, True):
            scene = paper.copy()
            if with_fingers:
                skin = np.float32((88.,135.,188.))[None,None,:]
                scene[fingers>0] = (skin*lighting[...,None])[fingers>0]
            first, warp = projection(page, 31, 22, 8)
            frame, _ = projection(scene, 31, 22, 8)
            solver = LiveSolver(words)
            try:
                for _ in range(5):
                    solver.update(first, *prepare(first,cv))
                reference = solver.solution
                result = solver.update(frame, *prepare(frame,cv))
                hand = cv.warpPerspective(fingers, warp, (1280,720))
                core = cv.erode(hand,np.ones((7,7),np.uint8)) == 255
                ring = (cv.dilate(hand,np.ones((13,13),np.uint8))>0) & (hand==0)
                shadow = cv.warpPerspective(np.uint8(shaded)*255,warp,(1280,720))==255
                if with_fingers:
                    shadow &= cv.dilate(hand,np.ones((13,13),np.uint8))==0
                intended = reference.render(frame,motion=solver.motion) if reference is not None else frame
                desired = cv.absdiff(intended,frame).max(2)>5
                effect = cv.absdiff(result,frame).max(2)>5
                same = cv.absdiff(intended,result).max(2)<=4
                overlap = shadow & desired
                retained = (same & overlap).sum()/max(1,overlap.sum())
                rows.append(dict(exposure=exposure,fingers=int(with_fingers),state=solver.state,
                                 tinted_hand_pixels=int((effect & core).sum()) if with_fingers else 0,
                                 ring_pixels_lost=int((ring & desired & ~effect).sum()) if with_fingers else 0,
                                 shadow_highlight_retained_pct=round(100*float(retained),2)))
            finally:
                solver.close()
    write_csv(out/"light.csv", rows)
    print("Light", rows,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation-root",type=Path,default=ROOT)
    parser.add_argument("--out",type=Path,default=ROOT/"results"/"local"/"plan_checks")
    opts=parser.parse_args()
    sys.path.insert(0,str(opts.implementation_root.resolve()))
    cv.setNumThreads(2)
    from ar_wordsearch.practice import sheet
    from ar_wordsearch.t2_grid import build_neighbors
    from ar_wordsearch.t3_words.search import find_exact,load_board,load_words
    board=load_board(ROOT/"validation"/"examples"/"board_16.txt")
    words=load_words(ROOT/"validation"/"examples"/"words_16.txt")
    neighbors=build_neighbors(16,16)
    expected={(w,m.cells) for w in words for m in find_exact(board,w,neighbors)}
    page=sheet(board)
    test_bends(page,words,expected,opts.out)
    test_light(page,words,opts.out)


if __name__=="__main__":
    main()
