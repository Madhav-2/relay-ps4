"""Reproduce Relay's single-token GPU engine from the pinned Garlic source."""
from pathlib import Path
import hashlib,struct
root=Path(__file__).resolve().parent
def pinned(name,digest):
    b=(root/name).read_bytes()
    if hashlib.sha256(b).hexdigest()!=digest: raise ValueError(name)
    return b
src=pinned('upstream.c','fc5543467c72eca38186dba87ece4f656d37d77b12d795d0a078ae64d0fa4c18').decode().splitlines(True)
idx=pinned('original.idx','a40e95a7e4a39a297ffc0c761c30d3f5762f357f944536952d5aa2aa0aa949a0')
kernels=pinned('kernels.bin','42f3cb8db968d31dc16ccab804a0e8289d053f449a9affc3b6254fd497e82820')
def part(a,b):return ''.join(src[a-1:b])
# Retain absolute tensor IDs. Only resident layers have weight addresses and cache slots.
def owned(a,b):
    return part(a,b).replace('uint32_t i = 0; i < e->n_layers','uint32_t i = first_layer; i < e->n_layers').replace('uint32_t i = 0, j = 0;', 'uint32_t i = first_layer, j = 0;')
engine="""// Relay GPU suffix, derived from Garlic LLM ce3c1497, GPLv3.
// One process owns one fixed partition. No text, batching, speculative or speech paths.
#define GARLIC_4B 1
#include "assets.h"
static unsigned first_layer;
static int upload_weights(void *, unsigned long long);
""" + part(1,54)+part(65,76)+part(123,169)+"""
static int load_kernels(Engine* e) {
    const uint8_t* d = relay_kernels;
"""+part(179,197)+part(199,241)+"""
    e->pf=0; e->tq=0;
    if(!e->k_sig || !e->k_conv || !e->k_delta) return -1;
"""+part(275,276)+"""
static int load_index(Engine* e) {
    const uint8_t *d=relay_index;
"""+part(287,295)+part(298,316)+"""
    if(!e->layer_base) return -1;
"""+part(317,321)+"""
    if(!e->t) return -1;
"""+part(322,331)+"""
    // Keep tied output head and final norm. Excise complete prefix records, including padding.
    uint32_t cut=e->layer_base[first_layer];
    uint64_t removed=e->t[cut].off-e->t[2].off;
    for(uint32_t j=2;j<cut;j++) memset(&e->t[j],0,sizeof(Tensor));
    for(uint32_t j=cut;j<e->n_tensors;j++) e->t[j].off-=removed;
    e->weights_size-=removed;
"""+part(333,339)+part(341,350)+"""
static int init_shard(Engine *e, unsigned cut) {
    if(cut>31) return -1;
    first_layer=cut;
"""+part(352,355)+"""
    if(load_index(e)) return -1;
"""+part(357,371)+"""
    if(!e->stamps || load_kernels(e)) return -1;
"""+part(374,404)+"""
    if(!e->kc || !e->vc) return -1;
"""+owned(405,499)+part(513,514)+part(537,541)+"""
    engine_reset(e);
    return 0;
}
"""+owned(627,733)+part(751,808)+"""
// At cut zero the reference receives token IDs. Otherwise x already holds a complete residual.
static void shard_step(Engine* e,uint32_t pos,uint32_t forced,int project_output) {
    if(first_layer==0) {
"""+part(815,818)+owned(819,888)+'    if(!project_output)return;\n'+part(890,891)+"""
}
"""+part(1016,1082)+part(1091,1153)+"""
static int shard_forward(Engine *e,unsigned pos,const float *residual,unsigned token,int project_output) {
    if(pos>=e->ctx_limit || (!first_layer && token>=e->vocab)) return -1;
    if(first_layer) {
        if(!residual) return -1;
        memcpy((void*)(uintptr_t)e->x,residual,e->hidden*sizeof(float));
        __asm__ volatile("sfence" ::: "memory");
    }
    begin(e);
    shard_step(e,pos,token,project_output);
    return submit(e);
}
"""
engine=engine.replace('static int upload_weights(void *, unsigned long long);','')
# Pinned kernel / cache shapes. Add 32 MiB slack and the margin deducted by reserve_garlic.
engine=engine.replace('uint64_t cap = e->neo ? 4736 : 4608;', 'uint64_t cap = first_layer<25 ? 2624 - 64 * first_layer : 1024;')
engine=engine.replace('if (!e->model) {','if (!e->model || !e->history || !e->logits || !e->last) {')
engine=engine.replace('size -= (uint64_t)eng_margin_mb << 20;', 'if(m < cap) return -1;\n        size -= (uint64_t)eng_margin_mb << 20;')
engine=engine.replace('// /data/garlic_selftest.txt = 0 skips it.', '// Mandatory in Relay.')

(root/'engine.c').write_text(engine)
with (root/'assets.h').open('w') as f:
    for name,data in [('relay_index',idx),('relay_kernels',kernels)]:
        print('static const unsigned char '+name+'[] = {',file=f)
        for i in range(0,len(data),32): print(','.join(map(str,data[i:i+32]))+',',file=f)
        print('};',file=f)
