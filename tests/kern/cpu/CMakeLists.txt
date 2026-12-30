# kern_cpu_tests: an expert on the CPU (src/kern/cpu/cpuexpert.h) against sums in f64, in every instruction set this processor
# has, and the pool that answers the card (cpupool.h), with this program as the card. Ends with its speed. CPU only, no model.
add_executable(kern_cpu_tests cpuexpert_tests.cpp)
target_link_libraries(kern_cpu_tests PRIVATE fp4_kern_cpu)
