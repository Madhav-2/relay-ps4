#include "engine.c"
#ifdef RELAY_SAMPLE
#include "candidates.h"
#define RELAY_CACHE_FILE "/data/relay-rlay00004.bin"
#endif
void say(const char *fmt,...){
    char line[320];
    va_list ap;
    va_start(ap,fmt);
    vsnprintf(line,sizeof line,fmt,ap);
    va_end(ap);
    sceKernelDebugOutText(0,line);
}
#ifdef RELAY_PERSIST
#define RELAY_CACHE_PROGRESS(done,size) atomic_store(&progress,-1-(int)(100*(done)/(size)))
#include "cache.h"
#endif
static Engine gpu;
static int initialized,loaded;
static uint8_t fingerprint[32];
static void session(int fd){
    uint32_t hello[]={0x32594c52,2560,248320,8192}, mode[2];
#ifdef RELAY_SAMPLE
    hello[0]=0x33594c52;
#endif
    uint8_t digest[32];
    if(!exchange(fd,hello,sizeof hello,1)||!exchange(fd,mode,sizeof mode,0)||
       mode[0]>31)return;
#ifdef RELAY_SAMPLE
    unsigned sample=mode[1]>>31;
    mode[1]&=0x7fffffffu;
    if(sample && mode[1]<2)return;
#endif
    if(mode[1]>8193||!exchange(fd,digest,32,0))return;
    // Modes 0 and 1 retain compatibility. Mode promptLength+1 skips the unused output
    // projection for prompt tokens and permits up to eight in flight.
    unsigned skip=mode[1]>1?mode[1]-2:0;
    if(!initialized){
        initialized=init_shard(&gpu,mode[0])?-1:1;
        if(initialized==1){
            atomic_store(&allocated,gpu.next>>20);
            atomic_store(&cut_display,first_layer);
        }
    }
    uint64_t ack[4]={0};
    if(initialized<0||mode[0]!=first_layer){
        exchange(fd,ack,sizeof ack,1);
        return;
    }
    if(loaded&&memcmp(fingerprint,digest,32))loaded=0;
#ifdef RELAY_PERSIST
    if(!loaded){
        atomic_store(&cache_state,1);
        if(try_cache((void*)(uintptr_t)gpu.model,gpu.weights_size,digest)){
            __asm__ volatile("sfence" ::: "memory");
            loaded=1;
            memcpy(fingerprint,digest,32);
            atomic_store(&cache_state,2);
        }else atomic_store(&cache_state,0);
    }
#endif
    ack[0]=loaded?2:1;ack[1]=gpu.weights_size;ack[2]=gpu.next;ack[3]=gpu.mem_size;
    if(!exchange(fd,ack,sizeof ack,1))return;
    if(!loaded){
#ifdef RELAY_PERSIST
        int disk=start_cache(digest);
        RelayHash hash=new_hash();
#endif
        for(uint64_t done=0;done<gpu.weights_size;){
            uint64_t left=gpu.weights_size-done;
            size_t size=left>262144?262144:(size_t)left;
#ifdef RELAY_PERSIST
            if(!exchange(fd,stage_buffer,size,0)||!add_bytes(&hash,stage_buffer,size)){
                end_cache(disk,0);return;
            }
            if(disk>=0&&!storage_io(disk,stage_buffer,size,1)){
                end_cache(disk,0);disk=-1;
            }
            memcpy((char*)(uintptr_t)gpu.model+done,stage_buffer,size);
#else
            if(!exchange(fd,(char*)(uintptr_t)gpu.model+done,size,0))return;
#endif
            done+=size;
            atomic_store(&progress,-1-(int)(100*done/gpu.weights_size));
        }
#ifdef RELAY_PERSIST
        int ok=matches(hash,digest);
        int saved=end_cache(disk,ok);
        atomic_store(&cache_state,saved?2:3);
        if(!ok)return;
#endif
        __asm__ volatile("sfence" ::: "memory");
        memcpy(fingerprint,digest,32);
        loaded=1;
    }
    engine_reset(&gpu);
    uint32_t ready=0x59444152;
    if(!exchange(fd,&ready,4,1))return;
    static float x[2560];
    for(unsigned pos=0;pos<gpu.ctx_limit;pos++){
        uint32_t seq,tok=0;
        if(!exchange(fd,&seq,4,0)||seq!=pos)return;
        if(first_layer){
            if(!exchange(fd,x,sizeof x,0))return;
            for(int i=0;i<2560;i++)if(!isfinite(x[i]))return;
        }else if(!exchange(fd,&tok,4,0)||tok>=gpu.vocab)return;
        if(shard_forward(&gpu,pos,x,tok,pos>=skip)){
            initialized=-1;
            return;
        }
        atomic_store(&progress,(int)pos+2);
        if(pos<skip){
            if((pos+1)%8==0&&!exchange(fd,&seq,4,1))return;
            continue;
        }
        float *scores=(float*)(uintptr_t)gpu.logits;
#ifdef RELAY_SAMPLE
        if(sample){
            uint32_t pairs[128];
            if(!relay_candidates(scores,gpu.vocab,pairs)||!exchange(fd,pairs,sizeof pairs,1))return;
            continue;
        }
#endif
        if(mode[1]==1){
            if(!exchange(fd,scores,4*gpu.vocab,1))return;
        }else{
            unsigned best=0;
            for(unsigned i=0;i<gpu.vocab;i++){
                if(!isfinite(scores[i]))return;
                if(scores[i]>scores[best])best=i;
            }
            if(!exchange(fd,&best,4,1))return;
        }
    }
}
