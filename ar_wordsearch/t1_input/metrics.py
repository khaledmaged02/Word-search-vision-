"""Collect actual displayed frame intervals when the operator presses V."""
import csv
from datetime import datetime
import math
from pathlib import Path
from statistics import median


class Measurement:
    def __init__(self):
        self.rows = []
        self.previous = None

    def add(self, shown, captured, frame, state, read_ms, prep_ms, view_ms,
            timings, detections, dropped):
        elapsed = "" if self.previous is None else round((shown-self.previous)*1000, 3)
        self.previous = shown
        self.rows.append(dict(frame=len(self.rows)+1, width=frame.shape[1], height=frame.shape[0],
                              state=state, display_interval_ms=elapsed,
                              capture_to_display_ms=round((shown-captured)*1000, 3),
                              capture_ms=round(read_ms, 3), prep_ms=round(prep_ms, 3),
                              display_ms=round(view_ms, 3), detections=detections,
                              skipped_input_frames=dropped,
                              **{stage+"_ms": round(timings[stage], 3) if stage in timings else ""
                                 for stage in ("grid", "track", "read", "draw")}))

    def save(self, output=Path("results/local")):
        if not self.rows:
            return
        intervals = sorted(row["display_interval_ms"] for row in self.rows
                           if row["display_interval_ms"] != "")
        count = len(self.rows)
        summary = dict(frames=count, tracked=sum(r["state"]=="TRACK" for r in self.rows),
                       negotiated_720p=int(all((r["width"], r["height"])==(1280,720)
                                               for r in self.rows)),
                       detection_pct=round(100*sum(r["detections"] for r in self.rows)/count, 2),
                       median_fps=round(median(1000/ms for ms in intervals if ms>0), 2)
                       if intervals and intervals[-1]>0 else "",
                       p95_interval_ms=intervals[math.ceil(.95*len(intervals))-1] if intervals else "",
                       p99_interval_ms=intervals[math.ceil(.99*len(intervals))-1] if intervals else "",
                       longest_interval_ms=intervals[-1] if intervals else "",
                       frames_over_66ms=sum(ms>66.7 for ms in intervals),
                       skipped_input_frames=sum(r["skipped_input_frames"] for r in self.rows))
        target = output / ("live_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        try:
            target.mkdir(parents=True)
            for name, rows in (("frames.csv", self.rows), ("summary.csv", [summary])):
                with (target/name).open("x", encoding="utf-8-sig", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)
        except OSError as exc:
            print("Cannot save measurement:", exc)
        else:
            print("Recorded video performance:", summary, "|", target)
