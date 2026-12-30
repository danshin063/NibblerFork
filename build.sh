#!/bin/bash
# Build for Linux: GCC 14 + CUDA, Ninja, Release. NIBBLER_GPU names the one GPU the programs are for:
#   cmp170hx  (default on x86-64)   the CMP 170HX; CUDA 13.3, its driver's own version
#   spark     (default on aarch64)  RTX Spark, DGX Spark; CUDA 13.5
# NIBBLER_MODEL names the one model: qwen4 (default) or flash-next (docs/cmp170hx.md 11: what it does not have).
# NIBBLER_JOBS: the parallel jobs (default: one per hardware thread, so every core works),
# NIBBLER_KEEP_GOING=1 builds on after an error (to see all of them at once).
# The Linux twin of build.cmd.
#
# usage: build.sh <build name> [components] [target ...]
#   build name   a folder under the build root. Use your own name so builds running at the same time do not collide.
#   components   "all" (default) or component folders joined with +, for example src/text+tests/text
#   target       Ninja targets; none builds everything that was configured
# Binaries land in <build root>/<build name>/bin. The build root is build/ in the source folder; when the source
# folder is a Windows drive seen from WSL (/mnt/c/...), it is ~/nibbler-build/<source folder's name>/ instead, since
# compiling into a Windows drive from WSL is several times slower. NIBBLER_BUILD_ROOT names another one.
set -euo pipefail
if [ $# -lt 1 ]; then
    echo "usage: build.sh <build name> [components|all] [target ...]" >&2
    exit 2
fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
name=$1
comp=${2:-all}
shift
[ $# -gt 0 ] && shift

if [ "$(uname -m)" = x86_64 ]; then gpu=cmp170hx; else gpu=spark; fi
gpu=${NIBBLER_GPU:-$gpu}
case $gpu in
    cmp170hx) cuda_version=13.3 ;;
    spark) cuda_version=13.5 ;;
    *) echo "NIBBLER_GPU: '$gpu' (cmp170hx, spark)" >&2; exit 2 ;;
esac
# The toolchain is in the project folder (toolchain/); the home folder is where earlier versions put it
cuda=${CUDA_DIR:-$root/toolchain/cuda-$cuda_version}
[ -n "${CUDA_DIR:-}" ] || [ -d "$cuda" ] || cuda=$HOME/cuda-$cuda_version
[ -n "${CUDA_DIR:-}" ] || [ -d "$cuda" ] || cuda=/usr/local/cuda-$cuda_version
if [ ! -x "$cuda/bin/nvcc" ]; then
    if [ "$(uname -m)" = x86_64 ]; then
        echo "CUDA $cuda_version not found: run CUDA_VERSION=$cuda_version tools/get-cuda.sh (no root, leaves the driver alone), or set CUDA_DIR" >&2
    else
        echo "CUDA $cuda_version not found in $cuda: install cuda-minimal-build-${cuda_version/./-} from NVIDIA's apt repository, or set CUDA_DIR" >&2
    fi
    exit 1
fi
# The compiler: NIBBLER_CXX, else the folder tools/get-gcc.sh made (GCC 14, CMake, Ninja, libcurl's headers), else g++-14
gcc_dir=${NIBBLER_GCC_DIR:-$root/toolchain/gcc}
[ -n "${NIBBLER_GCC_DIR:-}" ] || [ -d "$gcc_dir" ] || gcc_dir=$HOME/nibbler-gcc
gcc_args=()
if [ -z "${NIBBLER_CXX:-}" ] && [ -x "$gcc_dir/bin/$(uname -m)-conda-linux-gnu-g++" ]; then
    cxx=$gcc_dir/bin/$(uname -m)-conda-linux-gnu-g++
    PATH=$gcc_dir/bin:$PATH
    # Linked against the folder's libcurl, run with the system's: no search path (RPATH) goes into the programs
    gcc_args=("-DCURL_INCLUDE_DIR=$gcc_dir/include" "-DCURL_LIBRARY=$gcc_dir/lib/libcurl.so" -DCMAKE_SKIP_RPATH=ON
              "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,$gcc_dir/lib")
else
    cxx=${NIBBLER_CXX:-g++-14}
fi
if ! command -v "$cxx" >/dev/null; then
    echo "$cxx not found: run tools/get-gcc.sh (Debian 12; no root), install g++-14 (Ubuntu 24.04), or set NIBBLER_CXX" >&2
    exit 1
fi

if [ -n "${NIBBLER_BUILD_ROOT:-}" ]; then
    build_root=$NIBBLER_BUILD_ROOT
elif [[ $root == /mnt/[a-z]/* ]]; then
    build_root=$HOME/nibbler-build/$(basename "$root")
else
    build_root=$root/build
fi
b=$build_root/$name
mkdir -p "$b"

export CUDA_PATH=$cuda CUDAToolkit_ROOT=$cuda CUDACXX=$cuda/bin/nvcc CXX=$cxx PATH=$cuda/bin:$PATH
jobs=${NIBBLER_JOBS:-$(getconf _NPROCESSORS_ONLN)}
# NIBBLER_SPLIT: threads per large CUDA source (default: as many as jobs; 1: off). Off in a release build, since nobody has
# measured yet whether the split costs the kernels any speed.
split=${NIBBLER_SPLIT:-$jobs}
if [ -z "${NIBBLER_SPLIT:-}" ] && [[ ${NIBBLER_CMAKE_ARGS:-} == *NIBBLER_RELEASE=ON* ]]; then split=1; fi
nvcc_help=$("$cuda/bin/nvcc" --help 2>/dev/null || true)
if [[ $nvcc_help != *--split-compile* ]]; then split=1; fi
# NIBBLER_CMAKE_ARGS: more cmake options, e.g. -DNIBBLER_RELEASE=ON
# shellcheck disable=SC2086
if ! cmake -S "$root" -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DFP4_COMPONENTS=$comp" \
        "-DCMAKE_CUDA_HOST_COMPILER=$cxx" "-DNIBBLER_SPLIT_COMPILE=$split" "-DNIBBLER_GPU=$gpu" "-DNIBBLER_MODEL=${NIBBLER_MODEL:-qwen4}" "${gcc_args[@]}" ${NIBBLER_CMAKE_ARGS:-} >"$b/configure.log" 2>&1; then
    cat "$b/configure.log"
    exit 1
fi
echo "build.sh: for $gpu, $jobs parallel jobs, $split threads per large CUDA source"
if [ $# -gt 0 ]; then
    cmake --build "$b" -j "$jobs" --target "$@" ${NIBBLER_KEEP_GOING:+-- -k 0}
else
    cmake --build "$b" -j "$jobs" ${NIBBLER_KEEP_GOING:+-- -k 0}
fi
echo "build.sh: binaries in $b/bin"
