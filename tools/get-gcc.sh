#!/bin/bash
# get-gcc.sh - GCC 14, CMake, Ninja and libcurl's headers for build.sh on a system whose own are too old (Debian 12 has
# GCC 12 without <format> and CMake 3.25). From conda-forge into one folder of your own: no root, no apt, the system's
# compiler, libraries and NVIDIA driver stay as they are. The programs it builds need glibc 2.34 or newer (Debian 12: 2.36)
# and use the system's libcurl.so.4.
#   tools/get-gcc.sh              into toolchain/gcc of the project folder (build.sh finds it there)
# NIBBLER_GCC_DIR chooses another folder. To remove it: delete the folder.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
dest=${NIBBLER_GCC_DIR:-$root/toolchain/gcc}
# micromamba: one static program that resolves and unpacks conda packages; used here once and not kept
arch=$(uname -m)
case $arch in
    x86_64) platform=linux-64 mamba_sha=9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b ;;
    aarch64) platform=linux-aarch64 mamba_sha=890bc4906e6ab17f1b393f0da21547f75e000078e573a156316ec925b92a4a4c ;;
    *) echo "This is for x86-64 and aarch64, not $arch." >&2; exit 1 ;;
esac
mamba_url=https://conda.anaconda.org/conda-forge/$platform/micromamba-2.10.0-0.tar.bz2
packages=("gxx_impl_$platform=14.2.0" "sysroot_$platform=2.34" 'cmake>=3.28,<4' 'ninja' 'libcurl')

for t in curl python3 sha256sum; do command -v $t > /dev/null || { echo "$t is missing" >&2; exit 1; }; done
[ ! -e "$dest" ] || { echo "$dest exists already: use it, or delete it first." >&2; exit 1; }
case $dest in /*) ;; *) echo "NIBBLER_GCC_DIR must be an absolute path" >&2; exit 2 ;; esac
case $dest in *[[:space:]]*) echo "NIBBLER_GCC_DIR must not hold spaces" >&2; exit 2 ;; esac
mkdir -p "$(dirname "$dest")"
tmp=$(mktemp -d "$(dirname "$dest")/.nibbler-gcc.XXXXXX")     # beside the target: the packages can be hard-linked
done=0
cleanup() {
    rm -rf -- "$tmp"
    if [ $done = 0 ]; then rm -rf -- "$dest"; fi              # it did not exist before this run
}
trap cleanup EXIT

curl -fsSL --retry 3 -o "$tmp/mamba.tar.bz2" "$mamba_url"
echo "$mamba_sha  $tmp/mamba.tar.bz2" | sha256sum -c --quiet
python3 -I - "$tmp/mamba.tar.bz2" "$tmp/micromamba" <<'PY'
import shutil, sys, tarfile
with tarfile.open(sys.argv[1]) as t, open(sys.argv[2], "wb") as out:
    shutil.copyfileobj(t.extractfile("bin/micromamba"), out)
PY
chmod +x "$tmp/micromamba"
# HOME in the temporary folder: nothing is written to ~/.conda, ~/.mamba or a shell's start files
mkdir "$tmp/home"
HOME=$tmp/home "$tmp/micromamba" create --yes --no-rc -r "$tmp/root" -p "$dest" --platform "$platform" \
    --override-channels -c conda-forge "${packages[@]}"

cxx=$dest/bin/$arch-conda-linux-gnu-g++
echo 'Trying the compiler:'
cat > "$tmp/t.cpp" <<'CPP'
#include <curl/curl.h>
#include <cstdio>
#include <format>
int main() {
    CURL* c = curl_easy_init();
    std::puts(std::format("  C++23 works; libcurl at run time: {}", curl_version_info(CURLVERSION_NOW)->version).c_str());
    if (!c) return 1;
    curl_easy_cleanup(c);
}
CPP
# As build.sh links: the C++ runtime inside, libcurl from the system where the program runs
"$cxx" -std=c++23 -O2 -isystem "$dest/include" "$tmp/t.cpp" -o "$tmp/t" -static-libstdc++ -static-libgcc \
    "$dest/lib/libcurl.so" "-Wl,-rpath-link,$dest/lib"
echo 'file(RPATH_REMOVE FILE "${PROGRAM}")' > "$tmp/strip.cmake"   # the compiler adds its own lib folder as RPATH
"$dest/bin/cmake" "-DPROGRAM=$tmp/t" -P "$tmp/strip.cmake"
"$tmp/t" || { echo "The test program does not run. Is the system's libcurl there (sudo apt-get install --no-upgrade curl)?" >&2; exit 1; }
"$cxx" --version | head -n 1
"$dest/bin/cmake" --version | head -n 1
done=1
echo "The compiler is in $dest; build.sh finds it in $root/toolchain/gcc, elsewhere set NIBBLER_GCC_DIR=$dest"
