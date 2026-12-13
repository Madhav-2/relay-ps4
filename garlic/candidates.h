#pragma once
#include <stdint.h>
#include <math.h>
// Wire format: 64 (token ID, IEEE binary32 score bits) pairs, little endian.
static inline int relay_candidates(const float *scores, unsigned n, uint32_t *pairs){
    if(n<64)return 0;
    float top[64];
    unsigned used=0;
    for(unsigned i=0;i<n;i++){
        float s=scores[i];
        if(!isfinite(s))return 0;
        if(used==64 && s<=top[63])continue;
        unsigned j=used<64?used++:63;
        while(j && s>top[j-1]){
            top[j]=top[j-1];pairs[2*j]=pairs[2*j-2];j--;
        }
        top[j]=s;pairs[2*j]=i;
    }
    for(unsigned j=0;j<64;j++)__builtin_memcpy(pairs+2*j+1,top+j,4);
    return 1;
}
