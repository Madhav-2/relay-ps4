"""Check that selectively mapped Mac prefixes match full-model residuals, including history.
This runs the Mac backend. It does not submit anything to a PS4."""
from pathlib import Path
import subprocess,tempfile,sys
from synthetic import write_test
root=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as td:
    tmp=Path(td)
    if len(sys.argv)>1:model=Path(sys.argv[1]).resolve()
    else:
        model=tmp/'test.bin'
        write_test(model)
    s=(root/'prefix.c').read_text().replace('static State *state;', 'static State *state;\nstatic float capture[3][32][H];')
    marker='        mat(w+(full?47208448:50379776),H,I,gu,out);\n        for(int j=0;j<H;j++)x[j]+=out[j];'
    assert s.count(marker)==1
    s=s.replace(marker,marker+'\n        if(layers==32)memcpy(capture[position][i],x,H*sizeof(float));')
    s+='''
#include <stdio.h>
#include <assert.h>
int main(int argc,char **argv){
    float x[H];
    const unsigned ids[]={248045,846,198};
    assert(argc==2);
    assert(!reference_open(argv[1],3));
    for(int j=0;j<3;j++)assert(!reference_step(ids[j],NULL));
    prefix_close();
    for(unsigned n=1;n<32;n++){
        assert(!prefix_open_ctx(argv[1],n,3));
        for(int j=0;j<3;j++){
            assert(!prefix_run(ids[j],x));
            assert(!memcmp(x,capture[j][n-1],sizeof x));
        }
        if(n>=4)assert(prefix_run(1,x)==-1);
        prefix_close();
    }
    puts("PASS: all 31 Mac cuts equal the unpartitioned CPU path at three positions");
}
'''
    (tmp/'cuts.c').write_text(s)
    subprocess.run(['clang','-O3','-fblocks','-I',root,tmp/'cuts.c','-o',tmp/'cuts'],check=True)
    subprocess.run([tmp/'cuts',model],check=True)
