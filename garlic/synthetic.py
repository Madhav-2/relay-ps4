"""Full-shape sparse q4i network. No pretrained data and no language ability."""
import struct,math,sys
from pathlib import Path
T=list(struct.iter_unpack('<QQIIQI',Path(__file__).with_name('original.idx').read_bytes()[224:]))
def write_test(path):
    with open(path,'xb') as f:
        f.truncate(2369046528)
        def put(at,data):
            f.seek(at)
            f.write(data)
        def matrix(i,row,col,weight):
            off,_,rows,cols,scales,fmt=T[i]
            assert fmt==3 and row<rows and col<cols
            at=(row//64*(cols//32)+col//32)*64+row%64
            b=bytearray([136]*16)
            b[col%16]+=1 if col%32<16 else 16
            put(off+16*at,b)
            put(off+scales+2*at,struct.pack('<e',weight))
        def unit(i,offset=0):
            put(T[i][0]+4*offset,struct.pack('<f',1.0))
        for row in [1,5,2,9,7]:matrix(0,row,0,2 if row==7 else 1)
        unit(1)
        b=2
        for i in range(32):
            unit(b);unit(b+1)
            if i%4==3:
                unit(b+2);unit(b+3)
                for r in (0,4096,5120,6144):matrix(b+4,r,0,1/64)
                matrix(b+5,0,0,1/8)
                mlp=b+6
            else:
                for r in (0,2048,4096,8192):matrix(b+2,r,0,1/64)
                for c in (0,2048,4096):unit(b+3,4*c+3)
                unit(b+6)
                matrix(b+7,0,0,1/16)
                mlp=b+8
            matrix(mlp,0,0,1/64)
            matrix(mlp,9216,0,1/64)
            matrix(mlp+1,0,0,1/8)
            b=mlp+2
        assert b==len(T)
def oracle(n):
    # Independent scalar reduction of the sparse network's first n recurrent layers.
    state=[0.]*n
    silu=lambda x:x/(1+math.exp(-x))
    norm=lambda x,d:x/math.sqrt(x*x/d+1e-6)
    for token in (1,5,2,9,7,7,7,7):
        x=2. if token==7 else 1.
        for i in range(n):
            z=norm(x,2560)/64
            v=silu(z)
            k=v/math.sqrt(v*v+1e-6)
            state[i]+=k*(v-state[i]*k)*.5
            x+=norm(state[i]*k/math.sqrt(128),128)*v/16
            h=norm(x,2560)/64
            x+=silu(h)*h/8
        yield x
if __name__=='__main__':
    write_test(sys.argv[1])
