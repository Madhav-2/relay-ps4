/* SPDX-License-Identifier: GPL-3.0-or-later */
#include <orbis/libkernel.h>
#include <orbis/VideoOut.h>
#include <stdatomic.h>
#define LAB_WIDTH 1920
#define LAB_HEIGHT 1080
typedef struct {
    int video, registered, queue_ready;
    OrbisKernelEqueue queue;
    off_t offset;
    size_t size;
    void *memory;
    uint32_t *buffers[2];
} Display;

static int display_open(Display *d) {
    memset(d, 0, sizeof(*d)); d->video = -1;
    int rc;
    d->video = sceVideoOutOpen(ORBIS_VIDEO_USER_MAIN, ORBIS_VIDEO_OUT_BUS_MAIN, 0, NULL);
    if (d->video < 0) return d->video;
    rc = sceKernelCreateEqueue(&d->queue, "receiver lab flip");
    if (rc < 0) return rc;
    d->queue_ready = 1;
    rc = sceVideoOutAddFlipEvent(d->queue, d->video, NULL);
    if (rc < 0) return rc;
    size_t stride = ((LAB_WIDTH * LAB_HEIGHT * 4) + 0xffff) & ~(size_t)0xffff;
    d->size = (stride*2+0x1fffff)&~(size_t)0x1fffff;
    rc = sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), d->size, 0x200000, 3, &d->offset);
    if (rc < 0) { d->size = 0; return rc; }
    rc = sceKernelMapDirectMemory(&d->memory, d->size, 0x33, 0, d->offset, 0x200000);
    if (rc < 0) return rc;
    d->buffers[0] = d->memory;
    /* Buffer bases aligned to 64 KiB, including the second buffer. */
    d->buffers[1] = (uint32_t *)((char *)d->memory + stride);
    OrbisVideoOutBufferAttribute attr;
    memset(&attr, 0, sizeof(attr));
    sceVideoOutSetBufferAttribute(&attr, 0x80000000, 1, 0, LAB_WIDTH, LAB_HEIGHT, LAB_WIDTH);
    rc = sceVideoOutRegisterBuffers(d->video, 0, (void *const *)d->buffers, 2, &attr);
    if (rc < 0) return rc;
    d->registered = 1;
    return sceVideoOutSetFlipRate(d->video, 0);
}
static void display_close(Display *d) {
    if (d->video >= 0) {
        if (d->registered) sceVideoOutUnregisterBuffers(d->video, 0);
        sceVideoOutClose(d->video);
    }
    if (d->queue_ready) sceKernelDeleteEqueue(d->queue);
    if (d->memory) sceKernelMunmap(d->memory, d->size);
    if (d->size) sceKernelReleaseDirectMemory(d->offset, d->size);
}
static int display_flip(Display *d, unsigned long frame, int index) {
    int rc = sceVideoOutSubmitFlip(d->video, index, ORBIS_VIDEO_OUT_FLIP_VSYNC, (int64_t)frame);
    if (rc < 0) return rc;
    /* A missed event must not hang the app forever. */
    for (int i = 0; i < 120; ++i) {
        OrbisVideoOutFlipStatus status;
        memset(&status, 0, sizeof(status));
        rc = sceVideoOutGetFlipStatus(d->video, &status);
        if (rc < 0) return rc;
        if (status.flipArg == (int64_t)frame) return 0;
        sceKernelUsleep(1000);
    }
    return -110;
}
static atomic_int progress;
#ifdef RELAY_PERSIST
static atomic_int cache_state;
#endif
#ifdef RELAY_GPU
static atomic_int allocated,cut_display;
#endif
static char console_ip[32];
static void box(uint32_t *p,int x,int y,int w,int h,unsigned c){
    for(int j=0;j<h;j++) for(int i=0;i<w;i++) p[(y+j)*1920+x+i]=c;
}
static void label(uint32_t *p,int x,int y,int scale,const char *s,unsigned color){
    static const char alphabet[]="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.";
    static const char *rows[]={
        "0E11111F111111","1E11111E11111E","0F10101010100F","1E11111111111E","1F10101E10101F","1F10101E101010",
        "0F10101711110F","1111111F111111","0E04040404040E","0702020212120C","11121418141211","1010101010101F",
        "111B1515111111","11191513111111","0E11111111110E","1E11111E101010","0E11111115120D","1E11111E141211",
        "0F10100E01011E","1F040404040404","1111111111110E","11111111110A04","11111115151B11","11110A040A1111",
        "11110A04040404","1F01020408101F","0E11131519110E","040C040404040E","0E11010204081F","1E01010E01011E",
        "02060A121F0202","1F10101E01011E","0E10101E11110E","1F010204080808","0E11110E11110E","0E11110F01010E","00000000000606"
    };
    for(;*s;s++,x+=scale*7){
        const char *g=strchr(alphabet,*s);
        if(!g) continue;
        for(int j=0;j<7;j++){
            unsigned mask=0;
            sscanf(rows[g-alphabet]+2*j,"%2x",&mask);
            for(int i=0;i<5;i++) if(mask&(16>>i)) box(p,x+i*scale,y+j*scale,scale,scale,color);
        }
    }
}
static void *monitor(void *unused){
    (void)unused;
    Display d;
    int ready=display_open(&d)==0;
    int udp=sceNetSocket("Relay discovery",AF_INET,SOCK_DGRAM,0);
    RelayAddress mac={.sin_len=sizeof(mac),.sin_family=AF_INET,.sin_port=htons(9432),.sin_addr={.s_addr=htonl(MAC_PEER)}};
    unsigned frame=0;
    int previous=-1;
    for(unsigned tick=0;;tick++){
        if(udp>=0 && tick%20==0) sceNetSendto(udp,"RELAY01",7,0,(void*)&mac,sizeof mac);
        int n=atomic_load(&progress);
        if(ready && n!=previous){
            previous=n;
            int index=frame%2;
            uint32_t *p=d.buffers[index];
            unsigned mint=0xff59ebc4,white=0xffedf3ff;
            box(p,0,0,1920,1080,0xff091220);
            label(p,164,145,16,"RELAY",mint);
            label(p,1150,188,6,console_ip,white);
            box(p,160,330,1600,556,0xff152337);
            label(p,234,410,9,n?"MAC CONNECTED":"WAITING FOR MAC",white);
#ifdef RELAY_GPU
            char line[80];
            snprintf(line,sizeof line,"GPU   LAYERS %d TO 31   ARENA USED %d MIB",atomic_load(&cut_display),atomic_load(&allocated));
            label(p,234,550,5,line,mint);
#else
            label(p,234,550,5,"CPU    LAYER 1    WEIGHTS 1536 B    KV 2048 B",mint);
#endif
            char msg[64];
#ifdef RELAY_GPU
            if(n<0) snprintf(msg,sizeof msg,"LOADING   %d PERCENT",-n-1);
            else snprintf(msg,sizeof msg,"POSITIONS   %d OF 8192",n?n-1:0);
            int fill=n<0?(-n-1)*1440/100:(n>0?(n-1)%33*45:0);
#else
            int fill=n>0?45*(n-1):0;
            snprintf(msg,sizeof msg,"POSITIONS   %d OF 32",n?n-1:0);
            #endif
#ifdef RELAY_PERSIST
            int disk=atomic_load(&cache_state);
            label(p,230,922,4,disk==1?"CHECKING DISK":disk==2?"CACHE VERIFIED":disk==3?"MEMORY ONLY":"RELAY GPU CACHE",mint);
#endif
            label(p,234,686,6,msg,white);
            box(p,234,775,1440,16,0xff334156);
            if(fill)box(p,234,775,fill,16,mint);
            if(display_flip(&d,++frame,index)<0){display_close(&d);ready=0;}
        }
        sceKernelUsleep(100000);
    }
    return NULL;
}
