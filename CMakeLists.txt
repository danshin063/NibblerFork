cmake_minimum_required(VERSION 3.28)

# NIBBLER_GPU: the one GPU this build is for. Only its code is compiled (#if FP4_SM80 in the sources), so a program holds
# nothing of the other target.
#   cmp170hx  the CMP 170HX (GA100, compute capability 8.0); src/gpu/sm80.cuh lists what the kernels do without
#   spark     RTX Spark, DGX Spark, N1X laptops (compute capability 12.1); the 'a' unlocks the FP4 tensor-core instructions
cmake_host_system_information(RESULT nibbler_host QUERY OS_PLATFORM)
if(nibbler_host MATCHES "^(x86_64|AMD64)$")
    set(NIBBLER_GPU "cmp170hx" CACHE STRING "the GPU to build for: cmp170hx or spark")
else()
    set(NIBBLER_GPU "spark" CACHE STRING "the GPU to build for: cmp170hx or spark")
endif()
if(NIBBLER_GPU STREQUAL "cmp170hx")
    set(CMAKE_CUDA_ARCHITECTURES "80-real" CACHE STRING "CUDA architecture" FORCE)
    set(nibbler_sm80 1)
elseif(NIBBLER_GPU STREQUAL "spark")
    set(CMAKE_CUDA_ARCHITECTURES "121a-real" CACHE STRING "CUDA architecture" FORCE)
    set(nibbler_sm80 0)
else()
    message(FATAL_ERROR "NIBBLER_GPU: '${NIBBLER_GPU}' (cmp170hx, spark)")
endif()
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
# The C and C++ runtime linked in too (/MT, also for CUDA's host code): the programs need no Visual C++
# Redistributable on another laptop, only Windows' own DLLs.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

project(nibbler LANGUAGES CXX CUDA)
# NIBBLER_MODEL: the one model this build is for (src/model/dims.h).
set(NIBBLER_MODEL "qwen4" CACHE STRING "the model to build for: qwen4 or flash-next")
if(NIBBLER_MODEL STREQUAL "qwen4")
    set(nibbler_flash_next 0)
elseif(NIBBLER_MODEL STREQUAL "flash-next")
    set(nibbler_flash_next 1)
else()
    message(FATAL_ERROR "NIBBLER_MODEL: '${NIBBLER_MODEL}' (qwen4, flash-next)")
endif()
add_compile_definitions(FP4_SM80=${nibbler_sm80} FP4_FLASH_NEXT=${nibbler_flash_next})

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(MSVC)
# Host code: full optimisation, no RTTI, warnings are errors. /GL + /LTCG let the linker inline across files.
add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:/O2> $<$<COMPILE_LANGUAGE:CXX>:/Ob3> $<$<COMPILE_LANGUAGE:CXX>:/Oi>
    $<$<COMPILE_LANGUAGE:CXX>:/Gy> $<$<COMPILE_LANGUAGE:CXX>:/Gw> $<$<COMPILE_LANGUAGE:CXX>:/GL>
    $<$<COMPILE_LANGUAGE:CXX>:/GR-> $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/permissive->
    $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor> $<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/WX>)
add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
add_link_options(/LTCG /OPT:REF /OPT:ICF /INCREMENTAL:NO)
else()
# Linux, on x86-64 (the CMP 170HX's host) or aarch64 (the DGX Spark), built by build.sh with GCC 14.
# The same intent as the MSVC flags: full optimisation, no RTTI, unused code dropped at link time.
# -fsigned-char: char is signed with MSVC on Arm64 and unsigned with GCC on aarch64; the sources were written and
# measured with the signed one (comparisons of bytes, the tokenizer, the JSON scanner), so Linux gets the same.
# NIBBLER_MARCH: the processor to compile for. x86-64-v2 runs on every x86-64 since 2009 and has the byte shuffles that
# src/json/vec16.h wants; -DNIBBLER_MARCH=native when the machine that builds is the one that runs.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(NIBBLER_MARCH "x86-64-v2" CACHE STRING "GCC -march value for the host code")
    set(nibbler_cpu "-march=${NIBBLER_MARCH}")
else()
    set(NIBBLER_MCPU "native" CACHE STRING "GCC -mcpu value for the host code")
    set(nibbler_cpu "-mcpu=${NIBBLER_MCPU}")
endif()
# No source is a C++ module: without this CMake has GCC scan every file for modules before it compiles one.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
# NIBBLER_OPT: the optimisation level, a variable so that another one can be measured against it.
set(NIBBLER_OPT "-O2" CACHE STRING "GCC optimisation level for the host code")
add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:${NIBBLER_OPT}> $<$<COMPILE_LANGUAGE:CXX>:${nibbler_cpu}>
    $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti> $<$<COMPILE_LANGUAGE:CXX>:-fsigned-char>
    # GCC fuses a*b+c into one fma unless told not to (its default for C++ is -ffp-contract=fast); MSVC does not.
    # Host arithmetic must round as it does on Windows: kern_qsa_tests failed 6 of 134 checks against its host
    # twin without this and passes with it (2026-12-19). The same for the host code nvcc hands to GCC.
    $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CXX>:-ffunction-sections> $<$<COMPILE_LANGUAGE:CXX>:-fdata-sections>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    # #pragma warning(...) lines are for MSVC
    $<$<COMPILE_LANGUAGE:CXX>:-Wno-unknown-pragmas>
    # {.ensure_ascii = false} leaves the other members to their defaults on purpose; GCC's -Wextra calls that out
    # for every designated initialiser (77 times in src/json's users alone).
    $<$<COMPILE_LANGUAGE:CXX>:-Wno-missing-field-initializers>
    # A note, not a warning: GCC says how an ABI of older GCC versions passed some types; one binary, one compiler.
    $<$<COMPILE_LANGUAGE:CXX>:-Wno-psabi>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fsigned-char> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wno-unknown-pragmas>)
# The C++ runtime linked in, as /MT does on Windows: the programs need only glibc and the GPU driver where they run.
add_link_options(-static-libstdc++ -static-libgcc -Wl,--gc-sections)
find_package(Threads REQUIRED)
link_libraries(Threads::Threads)
endif()
# A release build for other laptops (tools/release/build-release.ps1): no development folders compiled in
# (src/model/paths.h) and no -lineinfo, whose line tables carry the source files' full paths.
option(NIBBLER_RELEASE "Build for other laptops: no development folders, no CUDA line info" OFF)
if(NIBBLER_RELEASE)
    add_compile_definitions(NIBBLER_RELEASE)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3>)
else()
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3> $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endif()
# NIBBLER_SPLIT_COMPILE: threads nvcc optimises one source with (--split-compile; build.sh sets it). Only for the sources
# that take minutes and end up alone at the end of a build. (nvcc's --threads only runs several architectures at once.)
set(NIBBLER_SPLIT_COMPILE "1" CACHE STRING "threads per large CUDA source; 1: off")
function(nibbler_large_cuda_sources)
    if(NIBBLER_SPLIT_COMPILE GREATER 1)
        set_property(SOURCE ${ARGN} APPEND PROPERTY COMPILE_OPTIONS "--split-compile=${NIBBLER_SPLIT_COMPILE}")
    endif()
endfunction()
# Exact arithmetic (design A1): no contraction of a*b+c into one rounding unless the code asks for fmaf.
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

# Headers are included from the project root: #include "src/text/tokenizer.h"
include_directories(${CMAKE_SOURCE_DIR})
# Code by others is listed in third_party/README.md; its headers are included from the root as well
# ("third_party/stb/stb_image.h").
find_package(CUDAToolkit REQUIRED)

include(components.cmake)
set(FP4_COMPONENTS "all" CACHE STRING "component folders joined with +, or all")
if(FP4_COMPONENTS STREQUAL "all")
    set(fp4_components ${FP4_ALL_COMPONENTS})
else()
    string(REPLACE "+" ";" fp4_components "${FP4_COMPONENTS}")
endif()
foreach(component ${fp4_components})
    if(NOT EXISTS ${CMAKE_SOURCE_DIR}/${component}/CMakeLists.txt)
        message(FATAL_ERROR "component '${component}' has no CMakeLists.txt")
    endif()
    add_subdirectory(${component})
endforeach()
