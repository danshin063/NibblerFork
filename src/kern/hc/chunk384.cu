// chunk384.cu - chunk.cu for sub-chunks of 384 rows (GA100; chunk_sub() in chunk.cu picks one).
#if FP4_SM80
#define HC_SUB 384
#include "src/kern/hc/chunk.cu"
#endif
