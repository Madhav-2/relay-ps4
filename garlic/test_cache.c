#define RELAY_CACHE_FILE "relay-test.bin"
#include "cache.h"
#include <assert.h>
int main(void){
    static uint8_t b[262208],result[262208];
    for(unsigned i=0;i<sizeof b;i++)b[i]=i%251;
    uint8_t digest[]={91,12,80,140,225,213,248,131,110,163,6,240,206,94,215,114,39,173,107,194,115,7,236,27,56,68,214,133,204,150,30,172};
    RelayHash hash=new_hash();
    assert(add_bytes(&hash,b,262144));
    assert(add_bytes(&hash,b+262144,64));
    assert(matches(hash,digest));
    int fd=start_cache(digest);assert(fd>=0);
    assert(storage_io(fd,b,sizeof b,1));assert(end_cache(fd,1));
    assert(try_cache(result,sizeof b,digest)&&!memcmp(result,b,sizeof b));
    fd=start_cache(digest);assert(fd>=0);assert(!end_cache(fd,0));
    assert(try_cache(result,sizeof b,digest));
    digest[7]^=1;assert(!try_cache(result,sizeof b,digest));digest[7]^=1;
    fd=open(RELAY_CACHE_FILE,O_WRONLY);assert(fd>=0);
    assert(lseek(fd,500,SEEK_SET)==500);assert(write(fd,"x",1)==1);close(fd);
    assert(!try_cache(result,sizeof b,digest));unlink(RELAY_CACHE_FILE);
    puts("PASS: SHA-256, persisted cache, cancelled write, wrong digest and corrupt data");
}
