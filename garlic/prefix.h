#include <stdint.h>
int prefix_open(const char *path, unsigned count);
void prefix_close(void);
int prefix_run(unsigned token, float *residual);
int prefix_test(void);
// Mac-only numerical reference. Shares the same serialization lock as the split prefix.
int reference_open(const char *path,unsigned context);
int reference_step(unsigned token,float *scores);
int prefix_open_ctx(const char *path,unsigned count,unsigned context);
