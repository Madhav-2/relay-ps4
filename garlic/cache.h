// Optional single-entry PS4 model cache. Fixed paths, no prompt or activation logging.
#pragma once
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#ifndef RELAY_CACHE_FILE
#define RELAY_CACHE_FILE "/data/relay-rlay00003.bin"
#endif
#define CACHE_TMP RELAY_CACHE_FILE ".partial"
typedef struct { uint32_t h[8]; uint64_t bytes; } RelayHash;
static uint32_t rotate32(uint32_t x,unsigned n){return (x>>n)|(x<<(32-n));}
static void add_block(RelayHash *sha,const uint8_t *p){
    static const uint32_t round_const[64]={
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32_t w[64],*s=sha->h;
    for(int i=0;i<16;i++,p+=4)w[i]=(uint32_t)p[0]<<24|(uint32_t)p[1]<<16|(uint32_t)p[2]<<8|p[3];
    for(int i=16;i<64;i++){
        uint32_t a=w[i-15],b=w[i-2];
        w[i]=w[i-16]+(rotate32(a,7)^rotate32(a,18)^(a>>3))+w[i-7]+(rotate32(b,17)^rotate32(b,19)^(b>>10));
    }
    uint32_t a=s[0],b=s[1],c=s[2],d=s[3],e=s[4],f=s[5],g=s[6],h=s[7];
    for(int i=0;i<64;i++){
        uint32_t t=h+(rotate32(e,6)^rotate32(e,11)^rotate32(e,25))+((e&f)^(~e&g))+round_const[i]+w[i];
        uint32_t u=(rotate32(a,2)^rotate32(a,13)^rotate32(a,22))+((a&b)^(a&c)^(b&c));
        h=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+u;
    }
    s[0]+=a;s[1]+=b;s[2]+=c;s[3]+=d;s[4]+=e;s[5]+=f;s[6]+=g;s[7]+=h;
}
static RelayHash new_hash(void){
    return (RelayHash){{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19},0};
}
// Every accepted model and chunk is aligned to 64 bytes.
static int add_bytes(RelayHash *ctx,const uint8_t *p,size_t size){
    if(size%64)return 0;
    for(size_t i=0;i<size;i+=64)add_block(ctx,p+i);
    ctx->bytes+=size;
    return 1;
}
static int matches(RelayHash ctx,const uint8_t digest[32]){
    uint8_t block[64]={0x80},out[32];
    for(int j=0;j<8;j++)block[63-j]=(uint8_t)((ctx.bytes*8)>>(8*j));
    add_block(&ctx,block);
    for(int i=0;i<32;i++)out[i]=ctx.h[i/4]>>(24-8*(i%4));
    return !memcmp(out,digest,32);
}
static int storage_io(int fd,void *data,size_t n,int save){
    uint8_t *p=data;
    while(n){
        ssize_t r=save?write(fd,p,n):read(fd,p,n);
        if(r<=0)return 0;
        n-=r;p+=r;
    }
    return 1;
}
static uint8_t stage_buffer[262144];
static int try_cache(void *dst,uint64_t n,const uint8_t digest[32]){
    int f=open(RELAY_CACHE_FILE,O_RDONLY);
    if(f<0)return 0;
    uint8_t tag[32];
    RelayHash check=new_hash();
    int ok=lseek(f,0,SEEK_END)==(off_t)n+32 && lseek(f,0,SEEK_SET)==0 &&
           storage_io(f,tag,32,0)&&!memcmp(tag,digest,32);
    for(uint64_t i=0;ok&&i<n;){
        size_t size=n-i>sizeof stage_buffer?sizeof stage_buffer:n-i;
        ok=storage_io(f,stage_buffer,size,0)&&add_bytes(&check,stage_buffer,size);
        if(ok)memcpy((uint8_t*)dst+i,stage_buffer,size);
        i+=size;
#ifdef RELAY_CACHE_PROGRESS
        RELAY_CACHE_PROGRESS(i,n);
#endif
    }
    close(f);
    return ok&&matches(check,digest);
}
static int start_cache(uint8_t digest[32]){
    unlink(CACHE_TMP);
    int f=open(CACHE_TMP,O_EXCL|O_CREAT|O_WRONLY,0600);
    if(f>=0&&!storage_io(f,digest,32,1)){close(f);unlink(CACHE_TMP);return -1;}
    return f;
}
static int end_cache(int f,int ok){
    if(f<0)return 0;
    if(close(f)==0&&ok&&rename(CACHE_TMP,RELAY_CACHE_FILE)==0)return 1;
    unlink(CACHE_TMP);return 0;
}
