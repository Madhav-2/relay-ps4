// Garlic Q4i tiles. Input is little-endian BF16.
#include <stdint.h>
#include <math.h>
#include <string.h>
int pack(const uint16_t *src, unsigned rows, unsigned cols, uint8_t *dst){
    if(!rows || rows%64 || !cols || cols%32)return -1;
    size_t n=(size_t)rows*cols;
    for(unsigned r=0;r<rows;r++){
        for(unsigned b=0;b<cols/32;b++){
            size_t at=((size_t)(r/64)*(cols/32)+b)*64+r%64;
            float x[32],peak=0;
            for(int j=0;j<32;j++){
                uint32_t bits=(uint32_t)*src++<<16;
                memcpy(x+j,&bits,4);
                if(!isfinite(x[j]))return -2;
                if(fabsf(x[j])>fabsf(peak))peak=x[j];
            }
            float d=peak/(-8.f);
            if(fabsf(d)<0.000062f)d=d<0?-0.000062f:0.000062f;
            _Float16 h=(_Float16)d;
            memcpy(dst+n/2+2*at,&h,2);
            d=(float)h;
            if(!isfinite(d))return -3;
            uint32_t q[32];
            for(int j=0;j<32;j++){
                int v=(int)nearbyintf(x[j]/d)+8;
                q[j]=v<0?0:v>15?15:v;
            }
            for(int j=0;j<16;j++)dst[16*at+j]=q[j]|(q[j+16]<<4);
        }
    }
    return 0;
}
