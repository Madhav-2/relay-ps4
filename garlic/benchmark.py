"""Warm synthetic benchmark for the existing Relay GPU worker. Load missing synthetic weights before timing."""
import ctypes as c,hashlib,ipaddress,pathlib,socket,statistics,struct,subprocess,sys,tempfile,time
from synthetic import write_test
root=pathlib.Path(__file__).resolve().parent
def read(s,n):
    b=bytearray()
    while len(b)<n:
        chunk=s.recv(n-len(b))
        if not chunk: raise RuntimeError('Worker disconnected')
        b.extend(chunk)
    return b
SIZE=2178094080
def blocks(file):
    with file.open('rb') as stream:
        for offset,end in [(0,357591040),(548543488,2369046528)]:
            stream.seek(offset)
            while stream.tell()<end:
                data=stream.read(min(1048576,end-stream.tell()))
                if not data:raise RuntimeError('Incomplete synthetic file')
                yield data

def prepare(s,file,digest):
    if struct.unpack('<4I',read(s,16)) not in [(v,2560,248320,8192) for v in (0x32594c52,0x33594c52)]:raise RuntimeError('Wrong worker')
    s.sendall(struct.pack('<II',3,0)+digest)
    status,size,used,reserved=struct.unpack('<4Q',read(s,32))
    if status==0:
        raise RuntimeError('Worker rejected split. Close and reopen Relay GPU once, wait for WAITING FOR MAC, then rerun.')
    if status not in (1,2) or size!=SIZE:
        raise RuntimeError('Unexpected worker response. No weights sent.')
    if status==1:
        print('PS4 needs synthetic weights. Sending 2.18 GB over LAN. Keep Relay GPU open.',flush=True)
        t=time.perf_counter()
        sent=0
        milestone=10
        for data in blocks(file):
            s.sendall(data)
            sent+=len(data)
            if sent*100>=size*milestone:
                print(f'Upload {milestone}%',flush=True)
                milestone+=10
        if sent!=size:raise RuntimeError('Incorrect upload length')
    if read(s,4)!=b'RADY':raise RuntimeError('Worker not ready')
    if status==1:print(f'Upload complete in {time.perf_counter()-t:.1f}s (excluded from timing).',flush=True)
    else:print('Reusing PS4 weights.',flush=True)

def trial(s,lib,file,digest):
    prepare(s,file,digest)
    if lib.prefix_open(bytes(file),3):raise RuntimeError('Cannot map prefix')
    try:
        x=(c.c_float*2560)()
        mac=remote=0.0
        start=time.perf_counter()
        for pos in range(68):
            a=time.perf_counter()
            if lib.prefix_run([1,5,2,9][pos] if pos<4 else 7,x): raise RuntimeError('Prefix failure')
            b=time.perf_counter()
            s.sendall(struct.pack('<I',pos)+bytes(x))
            token,=struct.unpack('<I',read(s,4))
            if token!=7:raise RuntimeError(f'Unexpected token {token} at position {pos}')
            end=time.perf_counter()
            if pos==3:first=end
            if pos>=4:
                mac+=b-a
                remote+=end-b
        return 1000*(first-start),64/(end-first),1000*mac/64,1000*remote/64
    finally:lib.prefix_close()
def main():
    host=sys.argv[1] if len(sys.argv)>1 else '192.168.1.20'
    if not any(ipaddress.IPv4Address(host) in ipaddress.ip_network(n) for n in ('172.16.0.0/12','10.0.0.0/8','192.168.0.0/16')):raise ValueError('Private IPv4 required')
    with tempfile.TemporaryDirectory() as d:
        p=pathlib.Path(d)
        subprocess.run(['clang','-O3','-fblocks','-dynamiclib',root/'prefix.c','-o',p/'prefix.dylib'],check=True)
        lib=c.CDLL(str(p/'prefix.dylib'))
        lib.prefix_open.argtypes=[c.c_char_p,c.c_uint]
        lib.prefix_run.argtypes=[c.c_uint,c.POINTER(c.c_float)]
        lib.prefix_close.restype=None
        if lib.prefix_test():raise RuntimeError('Prefix self-test failed')
        f=p/'synthetic.bin'
        write_test(f)
        h=hashlib.sha256()
        for data in blocks(f):h.update(data)
        print(f'Checking Relay GPU at {host}. 4 prompt IDs + 64 decode steps per run.',flush=True)
        results=[]
        for i in range(3):
            with socket.create_connection((host,9431),timeout=30) as s:
                s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                ms,rate,mac,remote=trial(s,lib,f,h.digest())
                results.append((ms,rate,mac,remote))
                print(f'Run {i+1}: {ms:.1f} ms TTFT, {rate:.2f} tokens/s; Mac {mac:.2f} ms, round trip incl. PS4 {remote:.2f} ms per decode step',flush=True)
        print('Median: %.1f ms TTFT, %.2f tokens/s; Mac %.2f ms, round trip incl. PS4 %.2f ms per decode step'%tuple(map(statistics.median,zip(*results))))
if __name__=='__main__':
    try:main()
    except (OSError,RuntimeError,ValueError) as e:sys.exit(str(e))
