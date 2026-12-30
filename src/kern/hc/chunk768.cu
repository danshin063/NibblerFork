// chunk768.cu - chunk.cu for sub-chunks of 768 rows (GA100; chunk_sub() in chunk.cu picks one).
#if FP4_SM80
#define HC_SUB 768
#include "src/kern/hc/chunk.cu"
#endif
