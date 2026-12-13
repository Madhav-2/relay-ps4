#include "prefix.h"
#include <stdio.h>
#include <time.h>
#include <assert.h>
int main(int argc,char**argv){
 float x[2560];
 assert(argc==2);
 assert(prefix_open_ctx(argv[1],3,68)==0);
 double t=0;
 for(int i=0;i<68;i++){
  if(i==4)t=clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
  assert(prefix_run(1000+i,x)==0);
  assert(fwrite(x,sizeof x,1,stdout)==1);
 }
 fprintf(stderr,"%.3f ms/position\n",(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)-t)/64e6);
 prefix_close();
}
