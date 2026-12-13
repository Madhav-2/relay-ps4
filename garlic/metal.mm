// Optional shared-memory Q4i matvec. The CPU owns recurrence, RMSNorm, attention and sampling.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <unistd.h>
#include "metal.h"

static const char *src=R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void q4i(device const uchar *w [[buffer(0)]],
                device const half *sc [[buffer(1)]],
                device const float *x [[buffer(2)]],
                device float *y [[buffer(3)]],
                constant uint &nb [[buffer(4)]],
                uint row [[thread_position_in_grid]]) {
    float total=0.f;
    for(uint b=0; b<nb; b++){
        uint k=(row/64*nb+b)*64+(row%64);
        float s=0.f;
        for(uint j=0;j<16;j++){
            uint a=w[k*16+j];
            s+=(float(a&15u)-8.f)*x[32*b+j]+(float(a>>4)-8.f)*x[32*b+j+16];
        }
        total+=float(sc[k])*s;
    }
    y[row]=total;
}
)MSL";
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeline;
static id<MTLBuffer> mapping,input,output;
static uintptr_t beginAddress;
static int enabled;
static const char *statusText="CPU";
void relay_enable_metal(int flag){enabled=flag;}
const char *relay_backend(void){return statusText;}
void relay_unmap(void){mapping=nil;beginAddress=0;}
void relay_disable(void){relay_unmap();statusText="CPU (Metal check failed)";}
void relay_map(void *address,size_t length){
    relay_unmap();
    statusText="CPU";
    if(!enabled)return;
    @autoreleasepool {
        if(!device) device=MTLCreateSystemDefaultDevice();
        if(!device){statusText="CPU (Metal unavailable)";return;}
        const size_t page=getpagesize();
        size_t rounded=(length+page-1)/page*page;
        if(rounded>device.maxBufferLength){statusText="CPU (Metal buffer limit)";return;}
        if(!pipeline){
            NSError *error=nil;
            id<MTLLibrary> library=[device newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&error];
            if(!library){NSLog(@"Relay shader: %@",error);relay_disable();return;}
            id<MTLFunction> fun=[library newFunctionWithName:@"q4i"];
            if(!fun){relay_disable();return;}
            pipeline=[device newComputePipelineStateWithFunction:fun error:&error];
            queue=[device newCommandQueue];
            input=[device newBufferWithLength:9216*4 options:MTLResourceStorageModeShared];
            output=[device newBufferWithLength:248320*4 options:MTLResourceStorageModeShared];
        }
        if(!pipeline || !input || !output || !queue){relay_disable();return;}
        mapping=[device newBufferWithBytesNoCopy:address length:rounded options:MTLResourceStorageModeShared deallocator:nil];
        if(!mapping){relay_disable();return;}
        beginAddress=(uintptr_t)address;
        statusText="Metal Q4i + CPU";
    }
}
int relay_mat(const unsigned char *weights,int rows,int cols,const float *x,float *out){
    if(!mapping)return 0;
    @autoreleasepool {
        if(rows<=0||cols<=0||rows>248320||cols>9216||rows%64||cols%32)return 0;
        size_t at=(uintptr_t)weights-beginAddress;
        size_t bytes=(size_t)rows*cols;
        if(at>=mapping.length||bytes*9/16>mapping.length-at)return 0;
        memcpy(input.contents,x,cols*4);
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if(!enc){relay_disable();return 0;}
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:mapping offset:at atIndex:0];
        [enc setBuffer:mapping offset:at+bytes/2 atIndex:1];
        [enc setBuffer:input offset:0 atIndex:2];
        [enc setBuffer:output offset:0 atIndex:3];
        uint32_t nb=cols/32;
        [enc setBytes:&nb length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rows/64,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc endEncoding];
        [cmd commit];[cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted){relay_disable();return 0;}
        memcpy(out,output.contents,rows*4);
        return 1;
    }
}
