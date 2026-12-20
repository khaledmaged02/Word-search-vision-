"""Independent T1–T3 measurements. Run from AR_WordSearch with --examples Examples.zip.
Raw frames and reference text never enter the same solver call. No camera opened.
"""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import platform
from statistics import median
from string import ascii_uppercase as AZ
import sys
import tempfile
from time import perf_counter
from zipfile import ZipFile

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ar_wordsearch import practice
from ar_wordsearch.still import solve
from ar_wordsearch.t1_input import experiment as exp
from ar_wordsearch.t1_input.preprocess import prepare, binarize
from ar_wordsearch.t1_input.source import VideoSource
from ar_wordsearch.t2_grid import build_neighbors
from ar_wordsearch.t3_words import reader
from ar_wordsearch.t3_words.search import find_exact, load_board, load_words

# Human-checked against the supplied pages, including the N at (4,10) in example 2.
# One-based row,col,direction anchors are copied from the coloured answer keys.
BOARDS = [
    ("ELSBKQGBCN", "NGCHCERNBS", "DHDUUSRBSS", "MBHEBRMNEJ", "CAMERAROEN",
     "PERDTESIJL", "IRVRTFDSSS", "XUILGLDIRW", "EXICSBTVGP", "LFVRRENROC"),
    ("MQLEXVGIOCAH", "TOADICWPNOAQ", "UXNSCLYBGRZB", "SLIVFATGXNLS",
     "YOLSJVMKSECP", "NFWPSEZEORVU", "FFZFRKGVRXQL", "GLEXIPSDIADE",
     "CDNBSISREISN", "KDLJRJTYORGR", "IEDTZADWZPHE", "KREXMFILTERK")]
KEYS = [
    "5,1,E 6,1,S 1,5,SE 10,2,NE 10,10,W 9,8,N 4,7,SW 4,4,NW -",
    "3,5,SE 8,6,W 12,12,N 12,6,E 1,10,S 1,6,SW 12,5,NE 9,9,NW -"]
WORDS = "CAMERA PIXEL KERNEL FILTER CORNER VISION MATRIX EDGE ROBOT".split()
DIRS = dict(N=(-1,0), NE=(-1,1), E=(0,1), SE=(1,1), S=(1,0),
            SW=(1,-1), W=(0,-1), NW=(-1,-1))


def paths(board, word):
    """Independent direct coordinate enumeration without the application's neighbors."""
    result = set()
    for r, line in enumerate(board):
        for c, ch in enumerate(line):
            if ch != word[0]:
                continue
            for dy, dx in DIRS.values():
                cells = tuple((r+i*dy, c+i*dx) for i in range(len(word)))
                if all(0 <= y < len(board) and 0 <= x < len(line) and board[y][x] == t
                       for (y, x), t in zip(cells, word)) and cells[::-1] not in result:
                    result.add(cells)
    return result


def verify_keys(words):
    assert words == WORDS
    for board, key in zip(BOARDS, KEYS):
        for word, mark in zip(words, key.split()):
            expected = set()
            if mark != "-":
                row, col, direction = mark.split(",")
                dy, dx = DIRS[direction]
                expected.add(tuple((int(row)-1+i*dy, int(col)-1+i*dx) for i in range(len(word))))
            assert paths(board, word) == expected, (word, mark, paths(board, word))


def decoded(data):
    image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image")
    return image


def read_examples(path):
    with ZipFile(path) as archive, tempfile.TemporaryDirectory() as tmp:
        txt = Path(tmp) / 'words.txt'
        txt.write_bytes(archive.read("words.txt"))
        words = load_words(txt)
        verify_keys(words)
        images = [decoded(archive.read(p)) for p in ("example_1.png", "example_2.jpg")]
    return images, words


def input_checks(images, out):
    """Use a real MJPG decoder and a folder. No claims about live camera rates."""
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        seq = []
        for i, frame in enumerate(images):
            # Preserve the physical aspect ratio.
            h, w = frame.shape[:2]
            width = round(720 * w / h)
            scaled = cv.resize(frame, (width, 720), interpolation=cv.INTER_AREA)
            canvas = np.full((720,1280,3), 160, np.uint8)
            start = (1280-width)//2
            canvas[:, start:start+width] = scaled
            seq.append(canvas)
            (folder/f'{i}.png').write_bytes(cv.imencode('.png', canvas)[1].tobytes())
        movie = folder/'test.avi'
        writer = cv.VideoWriter(str(movie), cv.VideoWriter_fourcc(*'MJPG'), 20, (1280,720))
        if not writer.isOpened():
            raise OSError("MJPG unavailable")
        try:
            for i in range(30):
                writer.write(seq[i//15])
        finally:
            writer.release()
        rows = []
        for name, path, count in (("folder",folder,2), ("video_MJPG",movie,30)):
            stream = VideoSource(str(path), cv)
            try:
                for i in range(count):
                    frame = stream.read()
                    ref = seq[i if count == 2 else i//15]
                    assert frame.shape == ref.shape
                    mae = cv.norm(frame, ref, cv.NORM_L1) / ref.size
                    assert mae < (0.001 if count == 2 else 8)
                    small, scale = prepare(frame, cv)
                    assert small.shape == (360,640) and scale == (2.,2.)
                    rows.append(dict(source=name, frame=i+1, full='1280x720', small='640x360',
                                     mae=round(mae,4), end_checked=(i == count-1)))
                assert stream.read() is None
            finally:
                stream.close()
        exp.write_csv(out/'inputs.csv',rows)


def holes(tile):
    # Compare inner boundaries using the same normalized mid-range threshold.
    low, high = float(tile.min()), float(tile.max())
    mask = (tile > (high+low)*.5).astype('uint8')
    return len(cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]) - int(mask.any())


def hole_options():
    table = {ch:set() for ch in AZ}
    for i, v in enumerate(reader.templates()):
        table[AZ[i//len(reader.FONTS)]].add(holes(v.reshape(32,32)))
    return table


def feature(gray, r, c, n, m, value, options):
    """Exploratory top-3 rerank on near ties. Does not change the app."""
    h, w = gray.shape
    crop = gray[round((r+.1)*h/n):round((r+.9)*h/n),
                round((c+.1)*w/m):round((c+.9)*w/m)]
    count = holes(reader.isolate(crop))
    best = value.letters[0]
    for ch, score in zip(value.letters, value.scores):
        if value.scores[0]-score <= .05 and count in options.get(ch, set()):
            return count, ch
    return count, best


def path_text(found):
    return '|'.join(' '.join(f'{r+1},{c+1}' for r,c in cells) for cells in sorted(found))


def candidates_probe(s, board, vocab):
    """Counterexample probe only: try a single runner-up on a close score pair.
    No production fallback or changed board. Include deliberately absent English words.
    """
    for word in vocab:
        if paths(s.board,word):
            continue
        for r in range(len(board)):
            for c in range(len(board[0])):
                for direction,(dr,dc) in DIRS.items():
                    cells = [(r+i*dr,c+i*dc) for i in range(len(word))]
                    if any(not (0<=y<len(board) and 0<=x<len(board[0])) for y,x in cells):
                        continue
                    diffs = [(y,x,ch) for (y,x),ch in zip(cells,word) if s.board[y][x]!=ch]
                    if len(diffs)!=1:
                        continue
                    y,x,ch = diffs[0]
                    item = s.readings[y][x]
                    if len(item.letters)<2 or ch!=item.letters[1]:
                        continue
                    gap = item.scores[0]-item.scores[1]
                    yield dict(word=word, present=int(bool(paths(board,word))), row=y+1,col=x+1,
                               direction=direction, first=item.letters[0], second=ch, gap=round(gap,6),
                               gap_le_005=int(gap<=.05),path=path_text([cells]))

def generated(rows, cols):
    rng = np.random.default_rng(600*rows + cols)
    values = rng.choice(list(AZ), (rows, cols))
    for i, word in enumerate(WORDS[:5]):
        values[i, :len(word)] = list(word)
    return tuple(''.join(line) for line in values)


def transformations(image):
    yield 'dimmer', cv.convertScaleAbs(image, alpha=.55)
    shade = np.linspace(.22, 1, image.shape[1], dtype=np.float32)
    yield 'uneven', (image * shade[None,:,None]).astype(np.uint8)
    for k in (5,11,19):
        yield 'motion_'+str(k), exp.motion_blur(image,k)
    h,w = image.shape[:2]
    for angle,scale in ((0,.7), (15,.95), (-25,.85), (44,.80), (46,.80)):
        M = cv.getRotationMatrix2D((w/2,h/2),angle,scale)
        yield f'angle{angle}_scale{scale}', cv.warpAffine(image,M,(w,h),borderMode=cv.BORDER_REPLICATE)


class Audit:
    def __init__(self):
        self.cases, self.paths, self.cells, self.probes, self.filters = [], [], [], [], []
        self.options = hole_options()

    def check(self, group, name, frame, board, words, *, filters=False):
        timings, diag = {}, {}
        s = solve(frame, words, timings, diagnostics=diag)
        n,m = len(board),len(board[0])
        ok = s is not None and (len(s.board),len(s.board[0]))==(n,m)
        correct = top3 = alternative = fp = tp = miss = positive = 0
        abc = build_neighbors(n,m)
        for word in words:
            truth = paths(board,word)
            exact = find_exact(board,word,abc)
            assert {hit.cells for hit in exact} == truth, (name,word)
            for hit in exact:
                if len(hit.cells)>1:
                    delta = tuple(b-a for a,b in zip(hit.start,hit.cells[1]))
                    assert DIRS[hit.direction] == delta
            actual = {hit.cells for hit in s.matches[word]} if s else set()
            positive += len(truth)
            tp += len(truth & actual)
            fp += len(actual - truth)
            miss += len(truth - actual)
            self.paths.append(dict(group=group,case=name,word=word,reference=path_text(truth),
                                   from_text=path_text({hit.cells for hit in exact}),
                                   from_image=path_text(actual),correct=int(truth==actual),
                                   detected=int(s is not None)))
        if ok:
            gray = np.rot90(s.grid.gray,s.turns).copy()
            if filters:
                rows,_ = exp.experiment(gray, board)
                # The actual detection mask uses adaptive mean, not the Gaussian comparator.
                shadow = exp.uneven_light(gray)
                local,ms = exp.timed(lambda: binarize(shadow,"local"))
                rows.append(exp.record("shadow","local_mean","",binarize(gray,"otsu"),
                                       local,board,ms,True))
                self.filters.extend(dict(source=name,**row) for row in rows)
            if group=='supplied':
                additional = ['SIP','DIG','FIT','LED']
                self.probes.extend(dict(case=name,**test) for test in
                                   candidates_probe(s,board,words+additional))
            for r,line in enumerate(s.readings):
                for c,item in enumerate(line):
                    truth,first = board[r][c],item.letters[0]
                    correct += int(first==truth)
                    top3 += int(truth in item.letters)
                    count,alt = feature(gray,r,c,n,m,item,self.options)
                    alternative += int(alt==truth)
                    self.cells.append(dict(group=group,case=name,row=r+1,col=c+1,
                                           truth=truth,first=first,top3=item.letters,
                                           scores=' '.join(f'{v:.6f}' for v in item.scores),
                                           rank=item.letters.find(truth)+1,holes=count,reranked=alt))
        self.cases.append(dict(group=group,case=name,pixel_sha256=hashlib.sha256(frame).hexdigest(),
                               width=frame.shape[1],height=frame.shape[0],expected=f'{n}x{m}',
                               selected=diag['selected'] or 'none',dimensions_correct=int(ok),
                               attempts=len(diag['attempts']),turns=s.turns if s else '',
                               correct=correct,total=n*m,top3=top3,reranked=alternative,
                               target_paths=positive,true_paths=tp,missed_paths=miss,false_paths=fp,
                               grid_ms=round(timings['grid'],3),
                               reader_search_ms=round(timings.get('read_and_search',0),3),
                               cell_width=round(gray.shape[1]/m,2) if ok else '',
                               cell_height=round(gray.shape[0]/n,2) if ok else ''))
        return s

    def write(self, out):
        for name,rows in [('cases',self.cases), ('paths',self.paths), ('letters',self.cells),
                          ('probe',self.probes), ('preprocessing',self.filters)]:
            if rows:
                exp.write_csv(out/(name+'.csv'),rows)
        stats=[]
        for source in sorted({v['source'] for v in self.filters})+['supplied_combined']:
            records = [v for v in self.filters if v['source']==source or
                       (source=='supplied_combined' and v['source'] in ('example_1','example_2'))]
            stats.extend(dict(source=source, **v) for v in exp.summary(records))
        if stats:
            exp.write_csv(out/'filters.csv',stats)
        matrices=[]
        for group in sorted({v['group'] for v in self.cells}):
            counts = Counter((v['truth'],v['first']) for v in self.cells if v['group']==group)
            for actual in AZ:
                matrices.append(dict(group=group,truth=actual,
                                     **{pred:counts[actual,pred] for pred in AZ+'?'}))
        if matrices:
            exp.write_csv(out/'confusion.csv',matrices)


def speed(images, out):
    """CPU wall time of solve + render on stills (no display, no camera)."""
    rows = []
    for label, frame, vocab in images:
        for i in range(-2,7):
            times = {}
            start = perf_counter()
            s = solve(frame, vocab, times)
            if not s:
                break
            before = perf_counter()
            s.render(frame)
            end = perf_counter()
            if i>=0:
                rows.append(dict(case=label,run=i+1,grid_ms=round(times['grid'],3),
                                 read_search_ms=round(times['read_and_search'],3),
                                 draw_ms=round(1000*(end-before),3),total_ms=round(1000*(end-start),3)))
    if rows:
        exp.write_csv(out/'speed.csv',rows)
        for label in sorted(set(v['case'] for v in rows)):
            print(label,'median ms',median(v['total_ms'] for v in rows if v['case']==label))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--examples', type=Path, required=True)
    parser.add_argument('--phone', type=Path, action='append',default=[],
                        help='Raw file or session folder for the 8x8 practice board only. Repeatable.')
    parser.add_argument('--out',type=Path,default=ROOT/'results'/'audit_replay')
    args=parser.parse_args()
    images,words=read_examples(args.examples)
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    if any(out.glob('*.csv')):
        raise FileExistsError("Choose a fresh --out folder to preserve previous runs.")
    input_checks(images,out)
    bench = []
    audit = Audit()
    for i,(frame,board) in enumerate(zip(images, BOARDS),1):
        name = f'example_{i}'
        audit.check('supplied',name,frame,board,words,filters=True)
        bench.append((name,frame,words))
        for turn in (1,2,3):
            audit.check('rotated',f'{name}_{turn*90}', np.rot90(frame,turn).copy(),board,words)
    refs = load_board(ROOT/'example'/'grid.txt')
    practice_words = load_words(ROOT/'words.txt')
    seen=set()
    for src in args.phone:
        files = [src] if src.is_file() else sorted(src.glob('*.png'))
        if not files:
            raise ValueError(f'No raw PNGs in {src}')
        for path in files:
            frame=decoded(path.read_bytes())
            key=hashlib.sha256(frame).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            name = 'phone_'+str(len(seen))
            audit.check('phone',name,frame,refs,practice_words,filters=(len(seen)==1))
            if len(seen)==1:
                bench.append((name,frame,practice_words))
                for label,result in transformations(frame):
                    audit.check('phone_derived',name+'_'+label,result,refs,practice_words)
    for n,m,style in [(8,8,0),(9,9,1),(10,12,0),(12,10,0),(13,13,2),(15,15,3),(16,16,0)]:
        board = generated(n,m)
        frame = practice.simulate(practice.sheet(board, reader.FONTS[style]))
        audit.check('generated',f'sim_{n}x{m}',frame,board,words)
    # A different font (PLAIN) than the four reference fonts.
    for n in (8,10,12,16):
        board = generated(n,n)
        frame = practice.simulate(practice.sheet(board, cv.FONT_HERSHEY_PLAIN))
        audit.check('unseen_font',f'plain_{n}',frame,board,words)
    audit.write(out)
    speed(bench, out)
    meta = [f'Python {platform.python_version()}',f'OpenCV {cv.__version__}',f'NumPy {np.__version__}',
            f'Examples.zip SHA256 {hashlib.sha256(args.examples.read_bytes()).hexdigest()}',
            f'Unique phone frames {len(seen)}']
    for path in sorted((ROOT/'ar_wordsearch').rglob("*.py")):
        meta.append(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT).as_posix()}')
    (out/'run.txt').write_text('\n'.join(meta)+'\n',encoding='utf-8')
    for v in audit.cases:
        print(v['case'],v['selected'],v['correct'],v['total'],v['top3'],v['reranked'],
              v['true_paths'],v['missed_paths'],v['false_paths'])


if __name__=="__main__":
    main()
