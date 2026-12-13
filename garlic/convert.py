"""Bounded-memory, resumable Qwen3.5-4B BF16 to Garlic Q4i converter."""
from pathlib import Path
import os,sys,subprocess,hashlib,json,struct,math,tempfile,ctypes,concurrent.futures as futures,shutil,time,fcntl
root=Path(__file__).resolve().parent
REV='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
TOTAL=2369046528
SIZE=[0,5329398688,3990429408]
sha=lambda b:hashlib.sha256(b).hexdigest()
def layout():
    meta={}
    for no in (1,2):
        h=(root/'headers'/f'{no}.json').read_bytes()
        assert sha(struct.pack('<Q',len(h))+h)==['','fc8cd0862b9e575bfbaa97b5959126776c8faab316adf46ecfb0f3120237fe60','118708adf773eb1ffff51165ad1a703058280b08167f4587ebbd735bb315309d'][no]
        for name,v in json.loads(h).items():
            if name.startswith('model.language_model.'):
                a,b=v['data_offsets']
                meta[name[21:]]=(no,8+len(h)+a,b-a,v['shape'],v['dtype'])
    idx=(root/'original.idx').read_bytes()
    assert sha(idx)=='a40e95a7e4a39a297ffc0c761c30d3f5762f357f944536952d5aa2aa0aa949a0'
    records=iter(struct.iter_unpack('<QQIIQI',idx[224:]))
    plans=[]
    def put(names,op=''):
        off,length,rows,cols,sc,fmt=next(records)
        sources=[]
        for name in names.split():
            src=meta.pop(prefix+name)
            sources.append(src)
            if fmt:assert src[4]=='BF16' and src[3][1]==cols
        if fmt:
            assert fmt==3 and sum(s[2] for s in sources)==2*rows*cols and sc==rows*cols//2 and length==sc+rows*cols//16
        else:assert sum(math.prod(s[3]) for s in sources)*4==length
        plans.append((off,length,rows,cols,sc,op,sources))
    prefix=''
    put('embed_tokens.weight')
    put('norm.weight','plus')
    for i in range(32):
        prefix=f'layers.{i}.'
        put('input_layernorm.weight','plus')
        put('post_attention_layernorm.weight','plus')
        if i%4==3:
            prefix+= 'self_attn.'
            put('q_norm.weight','plus');put('k_norm.weight','plus')
            put('q_proj.weight k_proj.weight v_proj.weight','qg')
            put('o_proj.weight')
        else:
            prefix+='linear_attn.'
            put('in_proj_qkv.weight in_proj_z.weight in_proj_b.weight in_proj_a.weight')
            put('conv1d.weight');put('A_log','A');put('dt_bias');put('norm.weight');put('out_proj.weight')
        prefix=f'layers.{i}.mlp.'
        put('gate_proj.weight up_proj.weight');put('down_proj.weight')
    assert not meta and next(records,None) is None and plans[-1][0]+plans[-1][1]==TOTAL
    return plans

def jobs(plans):
    # Divide on tile boundaries. Keep both halves of the 32-row b/a tile together.
    spans=[]
    for ii,(off,length,rows,cols,sc,op,sources) in enumerate(plans):
        row=0
        for no,start,n,shape,dtype in sources:
            if op=='qg' and row==0:
                for h in range(16):
                    for gate in (0,1):
                        spans.append((no,start+(2*h+gate)*256*cols*2,256*cols*2,ii,gate*6144+h*256,256,dtype))
                row=4096
            elif rows:
                step=max(64,32*1024**2//(cols*128)*64)
                for k in range(0,shape[0],step):
                    nr=min(step,shape[0]-k)
                    spans.append((no,start+k*cols*2,nr*cols*2,ii,row+k,nr,dtype))
                row+=shape[0]
            else:spans.append((no,start,n,ii,0,0,dtype))
    groups=[]
    for item in sorted(spans):
        no,start,n,ii,row,nr,dtype=item
        if not groups or groups[-1][0][0]!=no or start+n-groups[-1][0][1]>40*1024**2:
            groups.append([])
        groups[-1].append(item)
    return groups

def download(no,start,n):
    url=URL.format(no=no) if "URL" in globals() else f'https://huggingface.co/Qwen/Qwen3.5-4B/resolve/{REV}/model.safetensors-0000{no}-of-00002.safetensors'
    for attempt in range(4):
        with tempfile.NamedTemporaryFile() as hdr:
            r=subprocess.run(['curl','-fsSL','--proto','=https','--max-time','180','--connect-timeout','20','--range',f'{start}-{start+n-1}','--max-filesize',str(n),'-D',hdr.name,url],stdout=subprocess.PIPE)
            if r.returncode==0 and len(r.stdout)==n and f'content-range: bytes {start}-{start+n-1}/{SIZE[no]}' in hdr.read().decode('latin1').lower().splitlines():return r.stdout
        time.sleep(2**attempt)
    raise RuntimeError(f'Checkpoint range unavailable: shard {no}, offset {start}')

def convert(group,plans,lib):
    no,start=group[0][:2]
    data=download(no,start,group[-1][1]+group[-1][2]-start)
    for _,at,n,ii,row,nr,dtype in group:
        raw=data[at-start:at-start+n]
        off,length,rows,cols,sc,op,_=plans[ii]
        if not rows:
            values=[v[0] for v in struct.iter_unpack('<f',raw)] if dtype=='F32' else [struct.unpack('<f',b'\0\0'+raw[j:j+2])[0] for j in range(0,n,2)]
            if op=='plus':values=[1+x for x in values]
            if op=='A':values=[-math.exp(x) for x in values]
            if not all(map(math.isfinite,values)):raise ValueError('Nonfinite parameter')
            yield off,struct.pack(f'<{len(values)}f',*values)
            continue
        partial=nr==32
        if partial:
            raw=raw+bytes(n) if row%64==0 else bytes(n)+raw
        count=max(nr,64)*cols
        dest=ctypes.create_string_buffer(count*9//16)
        if lib.pack(raw,max(nr,64),cols,dest):raise ValueError('Q4i conversion failed')
        b=dest.raw
        for base,unit,buf in [(off,16,b[:count//2]),(off+sc,2,b[count//2:])]:
            pos=base+(row//64*64)*(cols//32)*unit
            if partial:
                for j in range(cols//32):
                    k=(64*j+row%64)*unit
                    yield pos+k,buf[k:k+32*unit]
            else:yield pos,buf

def run(folder):
    plans=layout()
    groups=jobs(plans)
    folder.mkdir(exist_ok=True,parents=True)
    final=folder/'qwen3.5-4b-q4i.bin'
    partial=final.with_suffix('.partial')
    log=final.with_suffix('.progress')
    lock=open(folder/'.relay-lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if final.exists():
        print('Existing file left intact:',final);return
    with tempfile.TemporaryDirectory() as d:
        dll=Path(d)/'quant.dylib'
        subprocess.run(['clang','-O3','-dynamiclib',root/'quant.c','-o',dll],check=True)
        lib=ctypes.CDLL(str(dll))
        lib.pack.argtypes=[ctypes.c_char_p,ctypes.c_uint,ctypes.c_uint,ctypes.c_void_p]
        if not partial.exists():
            with partial.open('xb') as f:f.truncate(TOTAL)
        if partial.stat().st_size!=TOTAL:raise RuntimeError('Unexpected partial file')
        with partial.open('r+b',buffering=0) as f:
            progress=json.loads(log.read_text()) if log.exists() else {}
            def valid(i):
                parts=progress.get(str(i),[])
                return parts and all(sha(os.pread(f.fileno(),n,off))==digest for off,n,digest in parts)
            pending=[i for i in range(len(groups)) if not valid(i)]
            print(f'{len(groups)-len(pending)}/{len(groups)} ranges verified. Target {final}',flush=True)
            def task(i):
                records=[]
                for off,b in convert(groups[i],plans,lib):
                    if shutil.disk_usage(folder).free<1100*1024**2+len(b):raise RuntimeError('Space low. Clear space and rerun to resume.')
                    if os.pwrite(f.fileno(),b,off)!=len(b):raise IOError('Short write')
                    records.append((off,len(b),sha(b)))
                return i,records
            workers=int(os.environ.get('RELAY_DOWNLOADS',4))
            with futures.ThreadPoolExecutor(max_workers=workers) as pool:
                it=iter(pending)
                active={pool.submit(task,i) for i in pending[:workers]}
                it=iter(pending[workers:])
                while active:
                    done,active=futures.wait(active,return_when=futures.FIRST_COMPLETED)
                    for result in done:
                        i,records=result.result()
                        progress[str(i)]=records
                        tmp=log.with_suffix('.tmp')
                        tmp.write_text(json.dumps(progress))
                        tmp.replace(log)
                        print(f'{len(progress)}/{len(groups)} converted',flush=True)
                        j=next(it,None)
                        if j is not None:active.add(pool.submit(task,j))
            os.fsync(f.fileno())
            assert all(valid(i) for i in range(len(groups)))
            spans=sorted((off,off+n) for parts in progress.values() for off,n,_ in parts)
            actual=[]
            for a,b in spans:
                if actual and actual[-1][1]==a:actual[-1][1]=b
                else:actual.append([a,b])
            expected=[]
            for off,n,*_ in plans:
                if expected and expected[-1][1]==off:expected[-1][1]+=n
                else:expected.append([off,off+n])
            if actual!=expected:raise RuntimeError('Tensor coverage mismatch')
        partial.rename(final)
        print('Ready:',final)
if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'models')
