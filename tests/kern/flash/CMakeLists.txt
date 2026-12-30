# flash_tests: the kernels at the sizes of Qwen3.8-Flash-Next (NIBBLER_MODEL=flash-next) on random weights against formulas in
# double precision on the CPU. No model files. Not built for Qwen4, whose kernels have their own tests beside this folder.
if(NIBBLER_MODEL STREQUAL "flash-next")
    add_executable(flash_tests flash_tests.cu expert_speed.cu dflash_test.cu ${CMAKE_SOURCE_DIR}/src/engine/mtp.cu)
    target_link_libraries(flash_tests PRIVATE fp4_kern_hc fp4_kern_moe fp4_kern_gdn fp4_kern_qsa fp4_kern_ple fp4_kern_head fp4_kern_draft fp4_kern_cpu)
    target_compile_options(flash_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
endif()
