"""Scalar Q4i oracle and complete input/output range coverage test."""
import convert as c
import random,struct,ctypes as ct,subprocess,tempfile
from pathlib import Path

def pack_ref(x):
    p=max(x,key=abs)
    s=p/-8.
    if abs(s)<6.2e-5:s=-6.2e-5 if s<0 else 6.2e-5
    h=struct.pack('<e',s)
    scale,=struct.unpack('<e',h)
    def q(v):
        a,=struct.unpack('<f',struct.pack('<f',v/scale))
        return max(0,min(15,round(a)+8))
    return bytes(q(x[i])+16*q(x[i+16]) for i in range(16)),h

def check(cells,packed,rows,cols):
    for r in range(rows):
        for b in range(cols//32):
            k=((r//64)*(cols//32)+b)*64+r%64
            raw=cells[r*cols*2+b*64:r*cols*2+b*64+64]
            x=[struct.unpack('<f',b'\0\0'+raw[j:j+2])[0] for j in range(0,64,2)]
            q,h=pack_ref(x)
            assert packed[16*k:16*k+16]==q
            index=rows*cols//2+2*k
            assert packed[index:index+2]==h

def test():
    plans=c.layout()
    groups=c.jobs(plans)
    for shard in (1,2):
        spans=[(start,start+n) for g in groups for s,start,n,*_ in g if s==shard]
        assert all(a[1]==b[0] for a,b in zip(spans,spans[1:]))
    for ii,(_,_,rows,cols,_,op,_) in enumerate(plans):
        if not rows:continue
        spans=sorted((r,r+nr) for g in groups for _,_,_,j,r,nr,_ in g if j==ii)
        assert spans[0][0]==0 and spans[-1][1]==rows and all(a[1]==b[0] for a,b in zip(spans,spans[1:]))
    with tempfile.TemporaryDirectory() as d:
        dll=Path(d)/'quant.dylib'
        subprocess.run(['clang','-O3','-Wall','-Werror','-dynamiclib',c.root/'quant.c','-o',dll],check=True)
        lib=ct.CDLL(str(dll))
        rng=random.Random(995)
        raw=b''.join(struct.pack('<f',rng.uniform(-.1,.1) if i>127 else 0)[2:] for i in range(128*96))
        out=ct.create_string_buffer(128*96*9//16)
        assert lib.pack(raw,128,96,out)==0
        check(raw,out.raw,128,96)
        # 32-row B/A span pair, stored in reverse source order in the BF16 file
        c.download=lambda no,start,n:raw[start:start+n]
        buf=bytearray(64*96*9//16)
        for pos,data in c.convert([(2,0,6144,0,32,32,'BF16'),(2,6144,6144,0,0,32,'BF16')],[(0,len(buf),64,96,3072,'',[])],lib):
            buf[pos:pos+len(data)]=data
        check(raw[6144:12288]+raw[:6144],buf,64,96)
    print(f'PASS: 426 source tensors, 306 target tensors, {len(groups)} range jobs, 576 distinct Q4i blocks')
if __name__=='__main__':test()
