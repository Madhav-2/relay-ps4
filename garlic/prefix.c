// Mac reference for Garlic's Qwen3.5-4B q4i Gated DeltaNet prefix.
// One owner, serialized at the Swift inference lock.
#include <math.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
#include <dispatch/dispatch.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include "prefix.h"
enum { H=2560,K=2048,V=4096,D=128,I=9216,C=8192,N=12352,STRIDE=63650816 };
typedef struct {float conv[C][3],s[32][D][D];} State;
static State *state;
typedef struct {
    _Float16 k[4][256];
    int8_t v[4][256];
    float scale[4];
} KV;
static KV *cache;
static unsigned position,limit;
static unsigned layers;
static unsigned char *base;
static size_t length;
static float lin[N],attention[V],tmp[H],out[H],gu[2*I];
static float sigmoid(float x){return 1.f/(1.f+expf(-x));}
static float silu(float x){return x*sigmoid(x);}
static float sqsum(const float *x,int n){
    float sum=0;
    for(int i=0;i<n;i++)sum+=x[i]*x[i];
    return sum;
}
static void norm(const float *x,const float *w,float *y,int n){
    float scale=1.f/sqrtf(sqsum(x,n)/n+1e-6f);
    for(int i=0;i<n;i++)y[i]=x[i]*scale*w[i];
}
// q4i: tiles of 64 output rows, each block packs low 16 then high 16.
static void cpu_mat(const unsigned char *w,int rows,int cols,const float *x,float *y){
    const _Float16 *sc=(const _Float16*)(w+(size_t)rows*cols/2);
    dispatch_apply(rows/64,DISPATCH_APPLY_AUTO,^(size_t tile){
        float sums[64]={0};
        for(int b=0;b<cols/32;b++){
            const float *a=x+32*b;
            size_t start=tile*64*(cols/32)+64*b;
            for(int r=0;r<64;r++){
                const unsigned char *q=w+16*(start+r);
#if defined(__aarch64__) && !defined(RELAY_SCALAR)
                uint8x16_t packed=vld1q_u8(q);
                uint8x16_t lo=vandq_u8(packed,vdupq_n_u8(15));
                uint8x16_t hi=vshrq_n_u8(packed,4);
                // 0x6400 | n is exactly 1024+n in binary16. Subtract bias and zero point.
                float32x4_t acc0=vdupq_n_f32(0),acc1=acc0;
                #define MAC8(bytes,index) { \
                    float16x8_t f=vsubq_f16(vreinterpretq_f16_u16(vorrq_u16(vmovl_u8(bytes),vdupq_n_u16(0x6400))),vdupq_n_f16(1032)); \
                    acc0=vfmaq_f32(acc0,vcvt_f32_f16(vget_low_f16(f)),vld1q_f32(a+index)); \
                    acc1=vfmaq_f32(acc1,vcvt_f32_f16(vget_high_f16(f)),vld1q_f32(a+index+4)); \
                }
                MAC8(vget_low_u8(lo),0)
                MAC8(vget_high_u8(lo),8)
                MAC8(vget_low_u8(hi),16)
                MAC8(vget_high_u8(hi),24)
                #undef MAC8
                float s=vaddvq_f32(vaddq_f32(acc0,acc1));
#else
                float s=0;
                for(int j=0;j<16;j++)
                    s+=((q[j]&15)-8)*a[j]+((q[j]>>4)-8)*a[16+j];
#endif
                sums[r]+=s*(float)sc[start+r];
            }
        }
        memcpy(y+64*tile,sums,sizeof sums);
    });
}
#ifdef RELAY_METAL
#include "metal.h"
static int checkedShapes[16][2], nchecked;
static void mat(const unsigned char *w,int rows,int cols,const float *x,float *y){
    if(relay_mat(w,rows,cols,x,y)){
        for(int i=0;i<nchecked;i++)if(checkedShapes[i][0]==rows && checkedShapes[i][1]==cols)return;
        // Validate first real invocation of every projection shape against the CPU.
        float *control=malloc((size_t)rows*4);
        if(control){
            cpu_mat(w,rows,cols,x,control);
            for(int j=0;j<rows;j++){
                if(!isfinite(y[j]) || fabsf(y[j]-control[j])>0.0005f+fabsf(control[j])*0.0001f){
                    memcpy(y,control,(size_t)rows*4);
                    free(control);
                    relay_disable();
                    return;
                }
            }
            free(control);
            if(nchecked<16){checkedShapes[nchecked][0]=rows;checkedShapes[nchecked++][1]=cols;}
            return;
        }
        relay_disable();
    }
    cpu_mat(w,rows,cols,x,y);
}
#else
#define mat cpu_mat
#endif
static void embed(const unsigned char *w,unsigned token,float *x){
    const _Float16 *sc=(const _Float16*)(w+317849600);
    for(int b=0;b<H/32;b++){
        size_t at=((token/64)*(H/32)+b)*64+token%64;
        for(int j=0;j<16;j++){
            int a=w[at*16+j];
            x[32*b+j]=((a&15)-8)*(float)sc[at];
            x[32*b+j+16]=((a>>4)-8)*(float)sc[at];
        }
    }
}
static void delta(State *st,const float *conv,const float *A,const float *bias,const float *gw){
    for(int i=0;i<C;i++){
        float *s=st->conv[i],v=lin[i];
        const float *w=conv+4*i;
        lin[i]=silu(w[0]*s[0]+w[1]*s[1]+w[2]*s[2]+w[3]*v);
        s[0]=s[1];s[1]=s[2];s[2]=v;
    }
    dispatch_apply(32,DISPATCH_APPLY_AUTO,^(size_t h){
        const float *q=lin+(h/2)*D,*k=q+K,*v=lin+2*K+h*D,*z=v+V;
        float qs=1.f/sqrtf(D*(sqsum(q,D)+1e-6f)),ks=1.f/sqrtf(sqsum(k,D)+1e-6f);
        float beta=sigmoid(lin[2*K+2*V+h]);
        float a=lin[2*K+2*V+32+h]+bias[h];
        float decay=expf(A[h]*(a>20?a:log1pf(expf(a))));
        float pred[D]={0},o[D]={0};
        for(int i=0;i<D;i++){
            float *row=st->s[h][i];
            float kn=k[i]*ks;
            for(int j=0;j<D;j++){row[j]*=decay;pred[j]+=row[j]*kn;}
        }
        for(int j=0;j<D;j++)pred[j]=(v[j]-pred[j])*beta;
        for(int i=0;i<D;i++){
            float *row=st->s[h][i];
            float kn=k[i]*ks,qn=q[i]*qs;
            for(int j=0;j<D;j++){row[j]+=pred[j]*kn;o[j]+=row[j]*qn;}
        }
        float *y=attention+h*D;
        norm(o,gw,y,D);
        for(int j=0;j<D;j++)y[j]*=silu(z[j]);
    });
}
void prefix_close(void){
#ifdef RELAY_METAL
    relay_unmap();
#endif
    if(base)munmap(base,length);
    base=NULL;free(state);state=NULL;layers=0;free(cache);cache=NULL;position=limit=0;
}
static int open_model(const char *path,unsigned count,unsigned context){
    prefix_close();
    if(count<1||count>32||context>8192)return -1;
    int fd=open(path,O_RDONLY);
    if(fd<0)return -1;
    struct stat sb;
    if(fstat(fd,&sb)||sb.st_size!=2369046528LL){close(fd);return -1;}
    length=357591040ULL+(count/4)*251431936ULL+(count%4)*STRIDE;
    base=mmap(NULL,length,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    if(base==MAP_FAILED){base=NULL;return -1;}
    if(context){
        limit=context;
        cache=calloc(context*(count/4),sizeof(KV));
        if(!cache){prefix_close();return -1;}
    }
    state=calloc(count-count/4,sizeof(State));
    if(!state){prefix_close();return -1;}
#ifdef RELAY_METAL
    nchecked=0;
    relay_map(base,length);
#endif
    layers=count;
    return 0;
}
int prefix_open(const char *path,unsigned count){
    return (count>=1 && count<=3)?open_model(path,count,0):-1;
}
int prefix_open_ctx(const char *path,unsigned count,unsigned context){
    if(!context || context>8192 || count<1 || count>31)return -1;
    return open_model(path,count,count>=4?context:0);
}
int reference_open(const char *path,unsigned context){
    return context?open_model(path,32,context):-1;
}
static void full_attention(const unsigned char *w,KV *history){
    mat(w+22528,10240,H,tmp,lin);
    for(int h=0;h<20;h++){
        float *v=lin+256*h;
        norm(v,(const float*)(w+(h<16?20480:21504)),v,256);
        for(int j=0;j<32;j++){
            double theta=position*pow(1e7,-j/32.);
            float a=v[j],b=v[j+32],c=cos(theta),s=sin(theta);
            v[j]=a*c-b*s;v[j+32]=a*s+b*c;
        }
    }
    KV *slot=history+position;
    for(int h=0;h<4;h++){
        float *v=lin+5120+h*256,mx=0;
        for(int j=0;j<256;j++){
            slot->k[h][j]=(_Float16)lin[4096+h*256+j];
            mx=fmaxf(mx,fabsf(v[j]));
        }
        slot->scale[h]=mx/127.f;
        for(int j=0;j<256;j++)slot->v[h][j]=mx?(int8_t)nearbyintf(v[j]*(127.f/mx)):0;
    }
    dispatch_apply(16,DISPATCH_APPLY_AUTO,^(size_t h){
        float *q=lin+256*h,*a=attention+256*h;
        float scores[8192],hi=-INFINITY,sum=0;
        int g=h/4;
        for(unsigned t=0;t<=position;t++){
            float dot=0;
            for(int j=0;j<256;j++)dot+=q[j]*(float)history[t].k[g][j];
            scores[t]=dot/16.f;
            hi=fmaxf(hi,scores[t]);
        }
        memset(a,0,256*sizeof(float));
        for(unsigned t=0;t<=position;t++){
            float p=expf(scores[t]-hi);
            sum+=p;
            float s=p*history[t].scale[g];
            for(int j=0;j<256;j++)a[j]+=s*history[t].v[g][j];
        }
        for(int j=0;j<256;j++)a[j]=a[j]/sum*sigmoid(lin[6144+h*256+j]);
    });
    mat(w+14768128,H,V,attention,out);
}
int prefix_run(unsigned token,float *x){
    if(!layers||token>=248320||(cache&&position>=limit))return -1;
    embed(base,token,x);
    for(unsigned i=0;i<layers;i++){
        const unsigned char *w=base+357591040ULL+(i/4)*251431936ULL+(i%4)*STRIDE;
        int full=i%4==3;
        norm(x,(const float*)w,tmp,H);
        if(full)full_attention(w,cache+(i/4)*limit);
        else {
        mat(w+20480,N,H,tmp,lin);
        delta(state+(i-i/4),(const float*)(w+17807360),(const float*)(w+17938432),
              (const float*)(w+17938688),(const float*)(w+17938944));
        mat(w+17939456,H,V,attention,out);
        }
        for(int j=0;j<H;j++)x[j]+=out[j];
        norm(x,(const float*)(w+10240),tmp,H);
        mat(w+(full?20666368:23837696),2*I,H,tmp,gu);
        for(int j=0;j<I;j++)gu[j]=silu(gu[j])*gu[j+I];
        mat(w+(full?47208448:50379776),H,I,gu,out);
        for(int j=0;j<H;j++)x[j]+=out[j];
    }
    for(int i=0;i<H;i++)if(!isfinite(x[i]))return -1;
    position++;
    return 0;
}
int prefix_test(void){
    unsigned char w[128*36];float x[64]={0},y[128];
    memset(w,0x88,4096);
    for(int i=0;i<256;i++)((_Float16*)(w+4096))[i]=0.5;
    w[(128+64+2)*16+5]=0x6b;
    x[37]=2;x[53]=4;
    mat(w,128,64,x,y);
    for(int i=0;i<128;i++)if(y[i]!=(i==66?-1.f:0.f))return 1;
    State *s=calloc(1,sizeof *s);
    float conv[C*4]={0},a[32]={0},bias[32]={0},gw[D]={0};
    if(!s)return 2;
    gw[0]=1;
    memset(lin,0,sizeof lin);
    conv[3]=conv[K*4+3]=conv[2*K*4+3]=1;
    for(int t=0;t<2;t++){
        lin[0]=lin[K]=lin[2*K]=lin[2*K+V]=1;
        delta(s,conv,a,bias,gw);
        float expected=(t?0.75f:0.5f)*silu(1);
        float o=expected/sqrtf(128.f);
        float ref=o*silu(1)/sqrtf(o*o/128.f+1e-6f);
        if(fabsf(s->s[0][0][0]-expected)>1e-5f||fabsf(attention[0]-ref)>1e-4f){free(s);return 3;}
    }
    free(s);return 0;
}

int reference_step(unsigned token,float *scores){
    float x[H];
    if(!cache||prefix_run(token,x))return -1;
    if(!scores)return 0;
    norm(x,(const float*)(base+357580800),tmp,H);
    mat(base,248320,H,tmp,scores);
    int best=0;
    for(int i=0;i<248320;i++){
        if(!isfinite(scores[i]))return -1;
        if(scores[i]>scores[best])best=i;
    }
    return best;
}
