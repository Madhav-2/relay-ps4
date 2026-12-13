"""Compare two eight-position Qwen3.5 GPU traces, all vocabulary rows."""
from pathlib import Path
from array import array
import sys,math
def compare(a,b):
    if a.stat().st_size!=8*248320*4 or b.stat().st_size!=a.stat().st_size:
        raise ValueError('Expected 8 complete float32 logit rows')
    worst=0.
    with a.open('rb') as left,b.open('rb') as right:
        for pos in range(8):
            x=array('f');y=array('f')
            x.fromfile(left,248320);y.fromfile(right,248320)
            if not all(math.isfinite(v) for row in (x,y) for v in row): raise ValueError('Nonfinite')
            d=max(abs(i-j) for i,j in zip(x,y))
            worst=max(worst,d)
            p=x.index(max(x));q=y.index(max(y))
            print(f'{pos} max_abs={d:.8g} ref={p} split={q}')
            if d>0.005 or p!=q: raise ValueError(f'Failed at {pos}')
    print('PASS 1,986,560 logits. Peak error',worst)
if __name__=='__main__':compare(*map(Path,sys.argv[1:]))
