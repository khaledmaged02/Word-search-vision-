"""Preview raw frames, solve a still image, or track a live solution."""
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter

from .preprocess import prepare, four_views
from .source import LatestCamera, VideoSource
from .metrics import Measurement

WINDOW = "AR Word Search"


def snapshot(frame, cv, directory=Path("snapshots")):
    """Save only on explicit S, always at original resolution with no UI overlays."""
    directory.mkdir(exist_ok=True, parents=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f.png")
    ok, encoded = cv.imencode(".png", frame)
    if not ok:
        raise OSError("Snapshot encoding failed.")
    path = directory / name
    with path.open("xb") as file:
        file.write(encoded.tobytes())
    print(f"Saved {path}")
    return path


def read_frame(frame, words, *, report=True):
    from ..still import solve
    timings = {}
    diagnostics = {}
    result = solve(frame, words, timings=timings, diagnostics=diagnostics)
    if report:
        print("Grid checks:", diagnostics["attempts"])
    if result is None:
        tried = sum(attempt["checked"] for attempt in diagnostics["attempts"])
        reason = f"{tried} outlines failed layout" if tried else "no valid quadrilateral"
        if report:
            print("No grid:", reason, f"({timings['grid']:.1f} ms)")
        return None, "No grid: " + reason
    if not result.matches:
        return None, f"{result.grid.rows}x{result.grid.cols} detected. No matching sample word list."
    found = [w for w, hits in result.matches.items() if hits]
    missing = [w for w, hits in result.matches.items() if not hits and w not in result.uncertain]
    if report:
        print("Grid selected:", diagnostics["selected"], "| Reader:", diagnostics["reader"])
        print("Words:", " ".join(result.matches), "| Lighting correction:", diagnostics["flattened"])
        print("Found:", found, "| Uncertain:", list(result.uncertain), "| Not found:", missing)
        print("Solve time (ms):", {k: round(v, 2) for k, v in timings.items()})
    label = f"{len(result.board)}x{len(result.board[0])} | {len(found)} exact: " + " ".join(found)
    if result.uncertain:
        label += " | uncertain (dots) " + " ".join("?" + w for w in result.uncertain)
    if missing and len(found) + len(result.uncertain) < len(result.matches) - 1:
        label += " | Hold the sheet still and retry R"
    return result, label


def display_frame(frame, gray, frozen, debug, cv):
    if not debug:
        return (frame if frozen is None else frozen).copy()
    comparison = four_views(gray, cv)
    # Leave room for the title and controls on laptop displays.
    h, w = comparison.shape[:2]
    ratio = min(1.0, 1100 / w, 590 / h)
    if ratio < 1:
        comparison = cv.resize(comparison, (round(w*ratio), round(h*ratio)),
                               interpolation=cv.INTER_AREA)
    return cv.copyMakeBorder(comparison, 68, 0, 0, 0, cv.BORDER_CONSTANT, value=(38, 35, 22))


def annotate(screen, label, guide, cv):
    cv.rectangle(screen, (0, 0), (screen.shape[1], 67), (38, 35, 22), -1)
    for y, line in ((18, label), (39, guide)):
        font = cv.FONT_HERSHEY_SIMPLEX
        width = cv.getTextSize(line, font, .55, 1)[0][0]
        size = .55 * min(1, max(1, screen.shape[1]-22) / max(1, width))
        cv.putText(screen, line, (10, y), font, size, (0, 0, 0), 3, cv.LINE_AA)
        cv.putText(screen, line, (10, y), font, size, (230, 248, 242), 1, cv.LINE_AA)


def preview(source, debug=False, words=None, *, save_dir=Path("snapshots"), mirror=False):
    import cv2 as cv
    from ..t4_tracking.live import LiveSolver
    from ..t5_overlay.draw import word_bar

    stream = VideoSource(source, cv)
    previous_threads = cv.getNumThreads()
    cv.setNumThreads(min(2, max(previous_threads, 1)))
    folder = stream.files is not None
    camera = LatestCamera(stream) if stream.camera is True else None
    source_fps = stream.capture.get(cv.CAP_PROP_FPS) if not folder and camera is None else 0
    period = 1/source_fps if isinstance(source_fps, (float, int)) and 1 <= source_fps <= 240 else 0.
    sequence = 0
    samples = []
    previous = None
    paused = False
    frozen = frame = None
    status = ""
    saved = 0
    tracking = bool(words) and not folder
    live = LiveSolver(words, background=not folder)
    solution = None
    measurement = None
    read_ms = prep_ms = 0.
    try:
        while True:
            shown_new = False
            dropped = 0
            started = perf_counter()
            next_frame = None
            if not paused:
                if camera is not None:
                    item = camera.next(sequence, 3. if frame is None else .04)
                    if item is not None:
                        index, next_frame, read_ms, captured = item
                        dropped = max(0, index-sequence-1) if sequence else 0
                        sequence = index
                    elif frame is None:
                        raise ValueError("Camera opened but did not return a frame.")
                else:
                    next_frame = stream.read()
                    captured = perf_counter()
                    read_ms = (captured-started)*1000
                    if next_frame is None:
                        if frame is None:
                            raise ValueError("No readable frames.")
                        break

            if next_frame is not None:
                received = perf_counter()
                frame = cv.flip(next_frame, 1) if mirror else next_frame
                frozen = None
                status = ""
                gray, scale = prepare(frame, cv)
                prep_ms = (perf_counter()-received)*1000
                solution = None
                detections = live.detections
                if tracking:
                    frozen = live.update(frame, gray, scale)
                    solution = live.solution
                    status = live.notice
                detections = live.detections-detections
                ready = perf_counter()
                if previous is not None and not folder and ready > previous:
                    samples.append(1.0 / (ready-previous))
                previous = ready
                paused = folder
                shown_new = True

            start_display = perf_counter()
            screen = display_frame(frame, gray, frozen, debug, cv)
            display_ms = (perf_counter()-start_display)*1000
            fps = f"{median(samples[-30:]):.1f}" if samples and not paused else "--"
            h, w = frame.shape[:2]
            source_size = f"{w}x{h}"
            if debug:
                source_size += f" -> {gray.shape[1]}x{gray.shape[0]}"
            state = "STILL" if folder else ("PAUSED" if paused else "LIVE")
            if tracking and not paused:
                state = live.state
            grid_size = f"{len(solution.board)}x{len(solution.board[0])}" if solution else ""
            stages = " ".join(f"{key} {value:.1f}" for key, value in live.timings.items()) if tracking else ""
            label = (f"{state} {grid_size} | {source_size} | FPS {fps} | capture {read_ms:.1f} "
                     f"prep {prep_ms:.1f} {stages} view {display_ms:.1f} ms | saved {saved}")
            action = "N next" if folder else "P pause   T tracking on/off   X reset"
            guide = f"{action}   D debug   R solve still   S save   M mirror   Q quit"
            if not folder and tracking and not paused:
                guide += "   V end measurement" if measurement is not None else "   V measure"
            annotate(screen, label, guide, cv)
            if solution is not None:
                word_bar(screen, solution)
            elif status:
                cv.putText(screen, status, (10, 61), cv.FONT_HERSHEY_SIMPLEX, .5,
                           (180, 214, 249), 1, cv.LINE_AA)
            cv.imshow(WINDOW, screen)
            shown = perf_counter()
            if measurement is not None and shown_new:
                measurement.add(shown, captured, frame, state, read_ms, prep_ms,
                                (shown-start_display)*1000, live.timings, detections, dropped)
            delay = 35 if paused else max(1, round((period-(shown-started))*1000))
            key = cv.waitKey(delay) & 0xFF
            if 65 <= key <= 90:
                key += 32
            if key in (27, ord("q")) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
                break
            if measurement is not None and key in map(ord, "vtprxmsd"):
                measurement.save()
                measurement = None
                if key == ord("v"):
                    continue
            if key == ord("v") and tracking and not paused:
                measurement = Measurement()
            elif key == ord("s"):
                snapshot(frame, cv, save_dir)
                saved += 1
                previous = None
            elif key == ord("r") and words:
                paused, debug, previous = True, False, None
                tracking = False
                live.reset()
                solution, status = read_frame(frame, words)
                frozen = None if solution is None else solution.render(frame)
            elif key == ord("t") and words and not folder:
                tracking = not tracking
                live.reset()
                if tracking and paused and solution is not None:
                    live.lock(frame, gray, scale, solution.grid, solution)
                paused, debug, previous = False, False, None
            elif key in (ord("x"), ord("m")):
                if key == ord("m"):
                    mirror = not mirror
                    if folder:
                        frame = cv.flip(frame, 1)
                        gray, scale = prepare(frame, cv)
                live.reset()
                tracking = bool(words) and not folder
                paused, debug, previous = folder, False, None
                solution = frozen = None
                status = ""
            elif key == ord("d"):
                debug = not debug
            elif key == ord("n") and folder:
                paused = False
            elif key == ord("p") and not folder:
                paused = not paused
                previous = None
                if not paused:
                    tracking = bool(words)
                    live.reset()
    finally:
        if camera is not None:
            camera.close()
        else:
            stream.close()
        cv.destroyAllWindows()
        live.close()
        cv.setNumThreads(previous_threads)
        if measurement is not None:
            measurement.save()
        if samples:
            print(f"Full detections {live.detections} | Reading bursts {live.read_count}")
            print(f"Preview | median FPS: {median(samples):.2f}")
