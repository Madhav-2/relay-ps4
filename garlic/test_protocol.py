"""Run the actual server framing, cache and sequencing logic on host memory.
GPU entry points are stand-ins. This test never claims device execution.
"""
from pathlib import Path
import tempfile,hashlib,subprocess
root=Path(__file__).resolve().parent
data=bytes(i%251 for i in range(262208))
digest=','.join(map(str,hashlib.sha256(data).digest()))
header=r'''
#include <stdint.h>
#include <assert.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>
#define RELAY_CACHE_FILE "protocol-cache.bin"
#define RELAY_PERSIST
static int first_layer;
static atomic_int cache_state,progress,allocated,cut_display;
typedef struct {
    uint64_t next,weights_size,mem_size,model,logits;
    unsigned ctx_limit,vocab;
} Engine;
static uint8_t weights[262208],incoming[2000000],out[30000];
static float scores[128];
static size_t len,offset,written;
static int calls,projected;
static void sceKernelDebugOutText(int f,const char *s){(void)f;(void)s;}
static void engine_reset(Engine *e){(void)e;calls=0;projected=0;}
static int init_shard(Engine *e,unsigned cut){
    first_layer=cut;
    *e=(Engine){1,sizeof weights,2,(uintptr_t)weights,(uintptr_t)scores,8192,128};
    return 0;
}
static int shard_forward(Engine *e,unsigned pos,const float *x,unsigned token,int project){
    (void)e;(void)token;
    assert(pos==(unsigned)calls++ && x[0]==(float)pos);
    if(project){scores[7]=1;projected++;}
    return 0;
}
static int exchange(int fd,void *buf,size_t n,int send){
    (void)fd;
    if(send){assert(written+n<=sizeof out);memcpy(out+written,buf,n);written+=n;return 1;}
    if(offset+n>len)return 0;
    memcpy(buf,incoming+offset,n);offset+=n;return 1;
}
'''
footer=r'''
static void append(const void *p,size_t n){
    assert(len+n<=sizeof incoming);memcpy(incoming+len,p,n);len+=n;
}
static void run(unsigned mode,int cold,int reload){
    unsigned start[]={3,mode};uint8_t dig[]={DIGEST};
    offset=written=len=0;append(start,8);append(dig,32);
    if(cold)for(size_t i=0;i<sizeof weights;i++)incoming[len++]=i%251;
    if(reload){loaded=0;memset(weights,0,sizeof weights);}
    for(unsigned pos=0;pos<24;pos++){
        float x[2560]={0};x[0]=pos;
        append(&pos,4);append(x,sizeof x);
    }
    session(0);
    uint64_t status;memcpy(&status,out+16,8);
    assert(status==(cold?1:2) && loaded && offset==len);
    for(size_t j=0;j<sizeof weights;j++)assert(weights[j]==j%251);
    assert(calls==24);
    unsigned sampling=mode>>31;mode&=0x7fffffff;
    unsigned skip=mode>1?mode-2:0;
    assert(projected==24-(int)skip);
    assert(written==52+4*(skip/8)+(sampling||mode==1?512:4)*(24-skip));
    if(sampling){
        uint32_t magic;memcpy(&magic,out,4);assert(magic==0x33594c52);
        for(unsigned i=0;i<24-skip;i++){
            uint32_t pairs[128];memcpy(pairs,out+52+4*(skip/8)+512*i,512);
            assert(pairs[0]==7 && pairs[1]==0x3f800000 && pairs[2]==0 && pairs[126]==63);
        }
    }else if(mode!=1){
        for(unsigned i=0;i<(written-52)/4;i++){
            uint32_t val;memcpy(&val,out+52+4*i,4);
            assert(val==(i<skip/8?8*i+7:7));
        }
    }
}
int main(void){
    run(0,1,0);run(1,0,0);run(19,0,1);run(2,0,0);run(10,0,0);
#ifdef RELAY_SAMPLE
    run(0x80000013,0,1);run(0x80000002,0,0);
    puts("PASS: candidate framing, ordering and prompt skip");
#endif
    puts("PASS: server protocol, cache reload, normal and trace modes, 0/8/17 skipped projections");
}
'''
with tempfile.TemporaryDirectory() as folder:
    d=Path(folder)
    server=(root/'server.h').read_text().replace('#include "engine.c"','').replace('__asm__ volatile("sfence" ::: "memory");','')
    (d/'test.c').write_text(header+server+footer.replace('DIGEST',digest))
    subprocess.run(['clang','-O2','-I',root,'test.c','-o','test'],cwd=d,check=True)
    subprocess.run([d/'test'],cwd=d,check=True)

    (d/"protocol-cache.bin").unlink()
    (d/'test.c').write_text('#define RELAY_SAMPLE\n'+header+server.replace('/data/relay-rlay00004.bin','protocol-cache.bin')+footer.replace('DIGEST',digest))
    subprocess.run(['clang','-O2','-I',root,'test.c','-o','test'],cwd=d,check=True)
    subprocess.run([d/'test'],cwd=d,check=True)
