"""T1 preview only. Short, silent, local MJPG file replay. Does not open the camera."""
import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
from unittest.mock import patch
import cv2 as cv
import numpy as np
from audit_t123 import ROOT, exp, decoded
from ar_wordsearch.t1_input.preview import preview
from ar_wordsearch.t1_input.source import VideoSource


def run(output):
    frames=[]
    for file in ("example_1.png","example_2.jpg"):
        img=decoded((ROOT/'validation'/'examples'/file).read_bytes())
        h,w=img.shape[:2]
        width=round(720*w/h)
        plane=np.full((720,1280,3),174,np.uint8)
        x=(1280-width)//2
        plane[:,x:x+width]=cv.resize(img,(width,720),interpolation=cv.INTER_AREA)
        frames.append(plane)
    measurements=[]
    with tempfile.TemporaryDirectory() as tmp:
        movie=Path(tmp)/'t1.avi'
        writer=cv.VideoWriter(str(movie),cv.VideoWriter_fourcc(*'MJPG'),30,(1280,720))
        if not writer.isOpened():
            raise OSError("MJPG unavailable")
        try:
            for i in range(120):
                writer.write(frames[(i//30)%2])
        finally:
            writer.release()
        original=VideoSource.read
        for debug in (False,True):
            count=0
            log=io.StringIO()
            def counted_read(stream):
                nonlocal count
                frame=original(stream)
                if frame is not None:
                    count+=1
                return frame
            # The real decoder, drawing, GUI output and waitKey are all active.
            with patch.object(VideoSource,'read',counted_read),redirect_stdout(log):
                preview(str(movie),debug=debug)
            if count!=120:
                raise RuntimeError(f"Preview interrupted after {count}/120 frames")
            fps=float(log.getvalue().strip().split()[-1])
            measurements.append(dict(mode='four_views' if debug else 'normal',size='1280x720',
                                     frames=count,median_preview_fps=fps,source='file_MJPG_unpaced'))
    exp.write_csv(output,measurements)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    file=p.parse_args().out
    if file.exists():
        raise FileExistsError(file)
    file.parent.mkdir(exist_ok=True,parents=True)
    run(file)
