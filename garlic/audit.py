"""Run only the host-side GPU command encoder. No GPU submission or numerical claims."""
import re,subprocess,tempfile,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
s=Path('engine.c').read_text()
s=re.sub(r'#include <orbis/.*','',s)
def section(start,end,replacement):
    global s
    a=s.index(start)
    b=s.index(end,a)
    s=s[:a]+replacement+'\n'+s[b:]
section('static int reserve_garlic','static const GpuKernel* kernel','''
static int reserve_garlic(Engine* e){
    e->mem_size=3ULL<<30;
    e->mem=calloc(1,e->mem_size);
    return !e->mem;
}
''')
section('static int submit_go','static void begin','')
section('static int gpu_selftest(Engine* e) {','static int shard_forward','')
section('static int shard_forward','return submit(e);','static int unused(void){')
s=s.replace('return submit(e);','return 0;').replace('if (gpu_selftest(e)) return -1;','')
s=re.sub(r'__asm__ volatile\(.*?\);','',s)
s=s.replace('uint32_t pgm[2] =','assert(k); if(k==e->k_delta) ndelta++; if(k==e->k_qk) nqk++; if(k==e->k_embed)nembed++; uint32_t pgm[2] =')
s='''#include <assert.h>
static unsigned ndelta,nqk,nembed;
#define sceKernelGetTscFrequency() 1
int sceKernelIsNeoMode(void){return 0;}
#define sceKernelDebugOutText(a,b) ((void)0)
#define sceGnmDrawInitDefaultHardwareState350(a,b) ((void)0)
''' +s+'''
void say(const char* fmt,...){}
int main(void){
    for(unsigned cut=0;cut<=31;cut++){
        Engine e;
        assert(init_shard(&e,cut)==0);
        assert(e.weights_size==2369046528ULL-(cut/4)*251431936ULL-(cut%4)*63650816ULL);
        assert(e.next<=((uint64_t)(cut<25 ? 2560 - 64*cut : 960)<<20));
        for(unsigned i=0;i<32;i++)assert((e.kc[i]!=0 && e.vc[i]!=0)==(i>=cut));
        for(unsigned j=0;j<e.n_tensors;j++){
            Tensor t=e.t[j];
            assert((t.size==0)==(j>=2 && j<e.layer_base[cut]));
            assert(t.off+t.size<=e.weights_size);
        }
        for(unsigned pos=0;pos<8192;pos+=8191){
            ndelta=nqk=nembed=0;
            begin(&e);
            shard_step(&e,pos,1,1);
            assert(ndelta==24-cut+cut/4 && nqk==8-cut/4 && nembed==(cut==0));
            assert(e.ndw<e.dcb_cap && e.kargs_used<e.kargs_cap);
            uint32_t normal=e.ndw;
            begin(&e);
            ndelta=nqk=nembed=0;
            shard_step(&e,pos,1,0);
            assert(ndelta==24-cut+cut/4 && nqk==8-cut/4 && e.ndw<normal);
        }
        printf("Encoder only, cut %u: %u DeltaNet, %u full attention, %u embeddings, %llu parameter bytes, %llu arena used\\n",cut,ndelta,nqk,nembed,(unsigned long long)e.weights_size,(unsigned long long)e.next);
        free(e.mem);free(e.t);free(e.layer_base);free(e.kc);free(e.vc);
    }
}
'''
with tempfile.TemporaryDirectory() as d:
    file=Path(d)/'audit.c'
    file.write_text(s)
    subprocess.run(['clang','-O1','-I.',file,'-o',Path(d)/'audit'],check=True)
    subprocess.run([Path(d)/'audit'],check=True)
