"""Compare 16x16 acquisition and displayed frames on repeatable 720p input."""
import argparse
import csv
import inspect
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, sleep

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def projection(page, pitch, yaw, angle):
    half = pitch*8
    signs = np.float32(((-1,-1),(1,-1),(1,1),(-1,1)))
    yaw = np.deg2rad(yaw)
    corners = signs * (half*np.array([np.cos(yaw), 1.]))
    corners /= 1 + signs[:, :1]*np.sin(yaw)*half/1050.
    corners = cv.transform(np.float32(corners[None]),
                           cv.getRotationMatrix2D((0,0), angle, 1))[0]
    corners += (640, 360)
    # The generator knows its own dimensions. The solver receives only pixels.
    source = np.float32(((72,124),(1672,124),(1672,1724),(72,1724)))
    transform = cv.getPerspectiveTransform(source, corners)
    return cv.warpPerspective(page, transform, (1280,720), borderValue=(81,77,65)), transform


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def score(result, expected):
    exact, tentative = set(), set()
    if result is not None:
        exact = {(w, m.cells) for w, hits in result.matches.items() for m in hits}
        tentative = {(w, m.cells) for w, hits in result.uncertain.items() for m in hits}
    return len(exact & expected), len(tentative & expected), len((exact | tentative)-expected)


def grid_cases(page):
    faint = page.copy()
    rim = np.zeros(page.shape[:2], np.uint8)
    cv.rectangle(rim, (72,124), (1672,1724), 255, 13)
    faint[rim != 0] = 170 + .30*faint[rim != 0]
    for i, (pitch, yaw, angle) in enumerate(((30,0,0),(24,30,17),(22,40,90),
                                             (27,50,203),(20,30,-32),(23,60,8),
                                             (16,30,37),(18,50,68),(17,55,-24))):
        for case in ("print", "faint_border"):
            view, _ = projection(page if case == "print" else faint, pitch, yaw, angle)
            if case == "faint_border":
                light = (.66+.28*np.tanh((np.arange(1280)-500)/170)).astype(np.float32)
                view = np.uint8(view*light[None,:,None])
            yield i+1, case, pitch, yaw, angle, view


def geometry(page, board, words, expected, out):
    from ar_wordsearch.still import solve

    rows = []
    for case, kind, pitch, yaw, angle, frame in grid_cases(page):
        timings, trace = {}, {}
        began = perf_counter()
        result = solve(frame, words, timings=timings, diagnostics=trace)
        elapsed = (perf_counter()-began)*1000
        correct_size = result is not None and (result.grid.rows,result.grid.cols)==(16,16)
        correct = sum(a==b for a,b in zip("".join(board), "".join(result.board))) if correct_size else 0
        exact, tentative, wrong = score(result, expected)
        rows.append(dict(case=case, condition=kind, pitch=pitch, yaw=yaw, angle=angle,
                         detected_16=int(correct_size), correct_letters=correct,
                         exact=exact, tentative=tentative, wrong=wrong,
                         method=trace["selected"] or "", grid_ms=round(timings["grid"],2),
                         total_ms=round(elapsed,2)))
    write_csv(out/"geometry16.csv",rows)
    print("16x16 stills:",sum(r["detected_16"] for r in rows),f"/{len(rows)} | median ms",
          round(median(r["total_ms"] for r in rows),2),flush=True)


def video_frames(page, motion=True):
    mask = np.zeros(page.shape[:2], np.uint8)
    for start, end in (((18,1540),(532,1315)),((18,1385),(570,1160)),((18,1230),(560,1010))):
        cv.line(mask, start, end, 255, 106, cv.LINE_AA)
    cv.ellipse(mask, (28,1440),(194,262), 24, 0, 360, 255, -1, cv.LINE_AA)
    covered = page.copy()
    covered[mask!=0] = (85,130,189)
    for i in range(165):
        phase = "static" if i < 55 else "motion"
        t = 0 if i < 55 or not motion else i-55
        if 110 <= i < 135:
            phase = "fingers"
        frame, pose = projection(covered if phase == "fingers" else page,
                                 31, 16+9*np.sin(t/25), 6*np.sin(t/19))
        projected = cv.warpPerspective(mask,pose,(1280,720)) if phase=="fingers" else None
        yield phase,frame,projected


def video(page, words, expected, out, *, use_background, moving=True):
    from ar_wordsearch.t1_input.preprocess import prepare
    from ar_wordsearch.t1_input.preview import annotate
    from ar_wordsearch.t4_tracking.live import LiveSolver
    from ar_wordsearch.t5_overlay.draw import word_bar

    options = dict(background=use_background) if "background" in inspect.signature(LiveSolver).parameters else {}
    solver = LiveSolver(words, **options)
    rows = []
    previous_end = None
    goal = perf_counter()
    began = goal
    try:
        for index,(phase,frame,mask) in enumerate(video_frames(page,moving)):
            slack = goal-perf_counter()
            if slack > 0:
                sleep(slack)
            start = perf_counter()
            before = solver.detections
            rendered = solver.update(frame, *prepare(frame,cv))
            shown = rendered.copy()
            annotate(shown, solver.state, "Benchmark 720p",cv)
            word_bar(shown, solver.solution)
            end = perf_counter()
            exact, tentative, wrong = score(solver.solution, expected)
            tinted = ""
            if mask is not None and solver.state=="TRACK":
                # Exclude antialiasing and the status bar from this measurement.
                interior = cv.erode(mask,np.ones((7,7),np.uint8))>=254
                interior[:68] = False
                tinted = int(np.count_nonzero(cv.absdiff(rendered,frame)[interior].max(1)>3))
            rows.append(dict(frame=index, phase=phase, state=solver.state,
                             full_detection=solver.detections-before,
                             elapsed_ms=round((end-start)*1000,3),
                             since_start_ms=round((end-began)*1000,3),
                             display_interval_ms=round((end-previous_end)*1000,3)
                             if previous_end is not None else "",
                             exact=exact,tentative=tentative,wrong=wrong,
                             covered_pixels_tinted=tinted))
            previous_end = end
            goal = max(goal+1/30,start+1/30)
    finally:
        if hasattr(solver,"close"):
            solver.close()
    write_csv(out/"frames16.csv",rows)
    summary = []
    for phase in ("all","static","motion","fingers"):
        part = [r for r in rows if phase=="all" or r["phase"]==phase]
        costs = [r["elapsed_ms"] for r in part]
        gaps = [r["display_interval_ms"] for r in part if r["display_interval_ms"]!=""]
        summary.append(dict(phase=phase,frames=len(part),
                            tracked=sum(r["state"]=="TRACK" for r in part),
                            detections=sum(r["full_detection"] for r in part),
                            median_display_fps=round(median(1000/x for x in gaps),2),
                            p95_update_ms=round(float(np.percentile(costs,95)),2),
                            max_update_ms=max(costs),max_display_gap_ms=max(gaps),
                            max_tint=max((r["covered_pixels_tinted"] for r in part
                                          if r["covered_pixels_tinted"]!=""),default=""),
                            first_track_frame=next((r["frame"] for r in part if r["state"]=="TRACK"),""),
                            first_track_elapsed_ms=next((r["since_start_ms"] for r in part
                                                         if r["state"]=="TRACK"),"")))
    write_csv(out/"video16_summary.csv",summary)
    print("16x16 video:",summary,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results"/"local"/"dense16")
    parser.add_argument("--only",choices=("geometry","video"))
    parser.add_argument("--implementation-root",type=Path,default=ROOT,
                        help="Measure the same inputs with the saved baseline code")
    parser.add_argument("--sync",action="store_true",help="Measure blocking updates")
    args = parser.parse_args()
    sys.path.insert(0,str(args.implementation_root.resolve()))
    from ar_wordsearch.practice import sheet
    from ar_wordsearch.t2_grid import build_neighbors
    from ar_wordsearch.t3_words.search import find_exact,load_board,load_words

    # Limit oversubscription consistently for old and new implementations.
    cv.setNumThreads(2)
    board = load_board(ROOT/"validation"/"examples"/"board_16.txt")
    words = load_words(ROOT/"validation"/"examples"/"words_16.txt")
    neighbors = build_neighbors(16,16)
    expected = {(word,m.cells) for word in words for m in find_exact(board,word,neighbors)}
    page = sheet(board)
    if args.only in (None,"geometry"):
        geometry(page,board,words,expected,args.out)
    if args.only in (None,"video"):
        video(page,words,expected,args.out,use_background=not args.sync)


if __name__ == "__main__":
    main()
