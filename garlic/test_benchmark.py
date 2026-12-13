"""Offline protocol regression test. No network or GPU execution."""
import benchmark as b
import hashlib,struct,tempfile
from pathlib import Path
class Worker:
    def __init__(self,status):
        self.reply=struct.pack('<4I4Q',0x32594c52,2560,248320,8192,status,b.SIZE,0,0)+b'RADY'
        self.sha=hashlib.sha256()
        self.count=0
        self.header=None
    def recv(self,n):
        n=min(n,3)
        d=self.reply[:n]
        self.reply=self.reply[n:]
        return d
    def sendall(self,d):
        if self.header is None:self.header=d
        else:
            self.sha.update(d)
            self.count+=len(d)
with tempfile.TemporaryDirectory() as tmp:
    f=Path(tmp)/'test.bin'
    b.write_test(f)
    h=hashlib.sha256()
    with f.open('rb') as stream:
        for offset,length in [(0,357591040),(548543488,1820503040)]:
            stream.seek(offset)
            while length:
                chunk=stream.read(min(length,262144))
                assert chunk
                h.update(chunk)
                length-=len(chunk)
    for status in [1,2,0,3]:
        w=Worker(status)
        try:b.prepare(w,f,h.digest())
        except RuntimeError:
            assert status in (0,3)
        else:assert status in (1,2)
        assert w.header==struct.pack('<II',3,0)+h.digest()
        assert w.count==(b.SIZE if status==1 else 0)
        if status==1:assert w.sha.digest()==h.digest()
print('PASS: cold upload, warm reuse, rejection, invalid status and digest')
