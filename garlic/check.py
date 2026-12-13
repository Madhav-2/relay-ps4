from synthetic import write_test,oracle
import tempfile,subprocess,time,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
with tempfile.TemporaryDirectory() as d:
    model=Path(d)/'sparse.bin'
    write_test(model)
    test=Path(d)/'prefix-check'
    subprocess.run(['clang','-fblocks','-Wall','-Werror','-O3','prefix.c','test.c','-o',test],check=True)
    for n in (1,2,3):
        start=time.monotonic()
        result=subprocess.check_output([test,model,str(n)],text=True)
        seconds=time.monotonic()-start
        values=list(map(float,result.split()))
        assert len(values)==8
        err=max(abs(a-b) for a,b in zip(values,oracle(n)))
        assert err<1e-5
        print(f'Mac prefix [0,{n}), 8 positions, 20480 scalars, max error {err:.3g}, {seconds:.3f}s incl startup. Synthetic only.')
