#include "prefix.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
int main(int argc,char **argv){
    if(prefix_test()!=0||argc!=3)return 1;
    unsigned layers=atoi(argv[2]);
    if(prefix_open(argv[1],layers))return 2;
    unsigned tokens[]={1,5,2,9,7,7,7,7};
    float x[2560];
    for(int i=0;i<8;i++){
        if(prefix_run(tokens[i],x))return 3;
        for(int j=1;j<2560;j++)if(x[j]!=0)return 4;
        printf("%.9g\n",x[0]);
    }
    prefix_close();
    return 0;
}
