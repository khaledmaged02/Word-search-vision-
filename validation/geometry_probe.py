"""Paired diagnostic. Change output geometry only, using the same detected corners.
Run with python -B validation/geometry_probe.py --out results/geometry.csv
"""
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np
from audit_t123 import generated, practice, reader, exp, WORDS, build_neighbors, find_exact
from ar_wordsearch.t2_grid.detect import detect, SIZE


def compare():
    results = []
    for rows, cols in [(10,12), (12,10), (8,16), (16,8), (16,16)]:
        for i in [0,1]:
            truth = generated(rows,cols)
            frame = practice.simulate(practice.sheet(truth,reader.FONTS[i]))
            grid = detect(frame)
            rec = dict(rows=rows,cols=cols,font=i,success=0,current='',square_cells='',
                       total=rows*cols,current_hits='',adjusted_hits='',width='',height='',roundtrip_px='')
            if grid is None or (grid.rows,grid.cols)!=(rows,cols):
                results.append(rec)
                continue
            # Infer the new aspect ratio only from the detector output.
            pitch = SIZE/max(grid.rows,grid.cols)
            w,h = round(grid.cols*pitch),round(grid.rows*pitch)
            dest = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
            H = cv.getPerspectiveTransform(grid.corners,dest)
            new = cv.warpPerspective(cv.cvtColor(frame,cv.COLOR_BGR2GRAY),H,(w,h))
            xy = np.float32([[(c+.5)*w/grid.cols-.5,(r+.5)*h/grid.rows-.5]
                             for r in range(grid.rows) for c in range(grid.cols)]).reshape(1,-1,2)
            uv = cv.perspectiveTransform(xy,np.linalg.inv(H))
            back = cv.perspectiveTransform(uv,H)
            err = float(np.linalg.norm(back-xy,axis=2).max())
            rec.update(success=1,width=w,height=h,roundtrip_px=round(err,6))
            for pixels, letters, hits in ((grid.gray,'current','current_hits'),
                                          (new,'square_cells','adjusted_hits')):
                count, pred = exp.count_letters(pixels,truth)
                board = tuple(pred[j:j+cols] for j in range(0,len(pred),cols))
                rec[letters]=count
                rec[hits]=sum(bool(find_exact(board,t,build_neighbors(rows,cols))) for t in WORDS[:5])
            results.append(rec)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    file=p.parse_args().out
    if file.exists():
        raise FileExistsError(file)
    file.parent.mkdir(exist_ok=True,parents=True)
    exp.write_csv(file,compare())
