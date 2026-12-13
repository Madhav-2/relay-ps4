/* Fixed-size second attention layer. Both targets use little-endian binary32. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#ifndef RELAY_GPU
#include "suffix.h"
#endif
#ifdef LAB_PS4
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <orbis/Net.h>
#include <orbis/NetCtl.h>
#include "peer.h"
typedef struct { uint8_t sin_len, sin_family; uint16_t sin_port; struct in_addr sin_addr; uint8_t pad[8]; } RelayAddress;
_Static_assert(sizeof(RelayAddress)==16,"Orbis IPv4 address");
#include "screen.h"
#endif

#ifndef RELAY_GPU
enum { D=8, V=16, CTX=32 };
static float keys[CTX][D], values[CTX][D];
_Static_assert(sizeof(float)==4, "binary32 required");

static void project(const float *weights,const float x[D],int rows,float *y){
    for(int i=0;i<rows;i++){
        float acc=0;
        for(int j=0;j<D;j++) acc+=weights[i*D+j]*x[j];
        y[i]=acc;
    }
}

static void forward(unsigned pos,const float x[D],float logits[V]){
    float q[D],scores[CTX],mix[D]={0},out[D],peak=-INFINITY,total=0;
    project(wq,x,D,q);
    project(wk,x,D,keys[pos]);
    project(wv,x,D,values[pos]);
    for(unsigned t=0;t<=pos;t++){
        float dot=0;
        for(int j=0;j<D;j++) dot+=q[j]*keys[t][j];
        scores[t]=dot/sqrtf(D);
        peak=fmaxf(peak,scores[t]);
    }
    for(unsigned t=0;t<=pos;t++){
        float p=expf(scores[t]-peak);
        total+=p;
        for(int j=0;j<D;j++) mix[j]+=p*values[t][j];
    }
    for(int j=0;j<D;j++) mix[j]/=total;
    project(wo,mix,D,out);
    for(int j=0;j<D;j++) out[j]+=x[j];
    project(head,out,V,logits);
}

#endif
static int exchange(int fd,void *data,size_t size,int sending){
    char *p=data;
    while(size){
#ifdef LAB_PS4
        int n=sending?sceNetSend(fd,p,size,0):sceNetRecv(fd,p,size,0);
#else
        (void)fd;
        int n=sending?(int)fwrite(p,1,size,stdout):(int)fread(p,1,size,stdin);
#endif
        if(n<=0) return 0;
        p+=n;
        size-=(size_t)n;
    }
#ifndef LAB_PS4
    if(sending && fflush(stdout)) return 0;
#endif
    return 1;
}

#ifdef RELAY_GPU
#include "garlic/server.h"
#else
static void session(int fd){
    uint32_t info[]={0x314c4c53,1,sizeof(wq)+sizeof(wk)+sizeof(wv)+sizeof(wo)+sizeof(head),sizeof(keys)+sizeof(values)};
    if(!exchange(fd,info,sizeof(info),1)) return;
    for(uint32_t pos=0;pos<CTX;pos++){
        uint32_t seq;
        float x[D],logits[V];
        if(!exchange(fd,&seq,sizeof(seq),0)||seq!=pos||!exchange(fd,x,sizeof(x),0)) return;
        forward(pos,x,logits);
#ifdef LAB_PS4
        atomic_store(&progress,(int)pos+2);
#endif
        if(!exchange(fd,logits,sizeof(logits),1)) return;
    }
}
#endif
int main(void){
#ifdef LAB_PS4
    sceNetInit();
    sceNetCtlInit();
    OrbisNetCtlInfo info={0};
    RelayAddress addr={.sin_len=sizeof(addr),.sin_family=AF_INET,.sin_port=htons(9431)};
    if(sceNetCtlGetInfo(ORBIS_NET_CTL_INFO_IP_ADDRESS,&info)<0 ||
       inet_pton(AF_INET,info.ip_address,&addr.sin_addr)!=1) return 1;
    uint32_t ip=ntohl(addr.sin_addr.s_addr);
    if((ip>>24)!=10 && (ip>>20)!=0xac1 && (ip>>16)!=0xc0a8) return 1;
    int server=sceNetSocket("LayerLab",AF_INET,SOCK_STREAM,0);
    if(server<0 || sceNetBind(server,(void*)&addr,sizeof(addr))<0 || sceNetListen(server,1)<0) return 1;
    snprintf(console_ip,sizeof console_ip,"%.15s",info.ip_address);
    OrbisPthread thread;
    if(scePthreadCreate(&thread,NULL,monitor,NULL,"relay-ui")!=0)return 1;
    for(;;){
        RelayAddress peer={0};
        OrbisNetSocklen_t len=sizeof(peer);
        atomic_store(&progress,0);
        int fd=sceNetAccept(server,(void*)&peer,&len);
        if(fd<0) return 1;
        if(ntohl(peer.sin_addr.s_addr)==MAC_PEER){atomic_store(&progress,1); session(fd);}
        sceNetSocketClose(fd);
    }
#else
    session(-1);
#endif
    return 0;
}
