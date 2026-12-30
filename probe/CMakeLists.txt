add_executable(probe probe.cu)
# gpucheck: the card itself (throttle, PCIe, memory) and the stand-ins for the instructions 8.0 lacks
if(NIBBLER_GPU STREQUAL "cmp170hx")
    add_executable(gpucheck gpucheck.cu)
    # placement: experts or the KV cache on the card, measured with the reads of Qwen3.8-Flash-Next (no model files)
    add_executable(placement placement.cu)
endif()
