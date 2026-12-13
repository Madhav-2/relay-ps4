#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
void relay_enable_metal(int enabled);
const char *relay_backend(void);
void relay_map(void *address,size_t length);
void relay_unmap(void);
int relay_mat(const unsigned char *weights,int rows,int cols,const float *x,float *out);
void relay_disable(void);
#ifdef __cplusplus
}
#endif
