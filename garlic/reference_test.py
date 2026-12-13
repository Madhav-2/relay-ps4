"""Exercise the complete CPU path with the saved console synthetic reference."""
from synthetic import write_test
from pathlib import Path
import subprocess,tempfile,ctypes as c,array
root=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'q.bin'
    write_test(f)
    dll=f.with_suffix('.dylib')
    subprocess.run(['clang','-fblocks','-O3','-Wall','-Werror','-dynamiclib',root/'prefix.c','-o',dll],check=True)
    lib=c.CDLL(str(dll))
    assert lib.reference_open(bytes(f),8)==0
    scores=(c.c_float*248320)()
    with (root.parent/'recovery/full.f32').open('rb') as ref:
        for token in (1,5,2,9,7,7,7,7):
            best=lib.reference_step(token,scores)
            row=array.array('f');row.fromfile(ref,248320)
            err=max(abs(a-b) for a,b in zip(scores,row))
            print('top',best,'max diff',err,flush=True)
            assert best==7 and err<0.005
    assert lib.reference_step(7,scores)==-1
    lib.prefix_close()
