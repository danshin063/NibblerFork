#!/bin/bash
# flash-next.sh - Qwen3.8-Flash-Next beside Nibbler, one at a time on the card, switched by llama-swap.
# Nibbler runs one model only (the sizes of Qwen4-35B-A3B are in its kernels), so Flash-Next runs on llama.cpp.
# Everything goes into this project's folder (toolchain/, llama-swap.yaml), the model into the models folder. No root, no
# apt, the NVIDIA driver is not touched.
#   tools/flash-next.sh engine          cuBLAS, llama.cpp (built here: the ready builds need glibc 2.38, Debian 12 has 2.36)
#                                       and llama-swap into toolchain/; a rerun goes on where the last one stopped
#   tools/flash-next.sh model [iq3|q2]  the model: iq3 (84.5 GB, the default, better answers) or q2 (67.3 GB, faster)
#   tools/flash-next.sh model nvfp4 [--check]   (--check: every file's checksum too, about 15 minutes)
#   tools/flash-next.sh model nvfp4     NVIDIA's NVFP4 weights (132.7 GB) for the port of Flash-Next to Nibbler itself, which
#                                       is not finished (docs/cmp170hx.md 11); llama.cpp does not read them
#   tools/flash-next.sh drafter         the DFlash 2 drafter for it (1.2 GB), which Nibbler uses once it is there (else MTP)
#   tools/flash-next.sh llama           llama.cpp alone, for the comparison (tools/cmp170hx.sh compare)
#   tools/flash-next.sh start           llama-swap on 0.0.0.0:8080, in the background until you log out or stop it
#   tools/flash-next.sh stop | status | log
# SWAP_LISTEN=127.0.0.1:8080 listens elsewhere; NIBBLER_MODELS names another models folder.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
tc=$root/toolchain
tag=b13526 swap=285
swap_sha=2706b7be93cc235a2e78a166cef401bc019b1f8fd41d231e41fbd013acf2a38f
repo=ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF commit=ed59f92082b1e93c0e96d60a8b11aab089b52f09
config=$root/llama-swap.yaml server=$tc/llama.cpp-$tag/build/bin/llama-server
listen=${SWAP_LISTEN:-0.0.0.0:8080}
die() { echo "$*" >&2; exit 1; }
cuda=${CUDA_DIR:-$tc/cuda-13.3}; [ -d "$cuda" ] || cuda=$HOME/cuda-13.3
gcc=${NIBBLER_GCC_DIR:-$tc/gcc}; [ -d "$gcc" ] || gcc=$HOME/nibbler-gcc

# fetch <url> <file> <sha256>: resumes a partial file; the name without .part only appears once the checksum is right
fetch() {
    local url=$1 f=$2 sha=$3 got rc=0
    if [ -f "$f" ]; then echo "  there already: $(basename "$f")"; return 0; fi
    echo "  $(basename "$f")"
    curl -fL --retry 5 --retry-delay 5 -C - --progress-bar -o "$f.part" "$url" || rc=$?
    # 22 / 33: nothing left to fetch, or no ranges; the checksum decides
    if [ $rc -ne 0 ] && [ $rc -ne 22 ] && [ $rc -ne 33 ]; then die "The download stopped (curl $rc). Run the same command again: it goes on from there."; fi
    [ -f "$f.part" ] || die "Nothing was downloaded from $url (curl $rc)."
    echo "  checking its sha256"
    got=$(sha256sum "$f.part" | cut -d' ' -f1)
    if [ "$got" != "$sha" ] && [ $rc -ne 0 ]; then die "The server refused the download (curl $rc) before the file was complete. Run the same command again later."; fi
    [ "$got" = "$sha" ] || die "$f.part has a wrong checksum. Delete that one file and run the command again."
    mv -- "$f.part" "$f"
}

cublas() {
    if [ -e "$cuda/lib64/libcublas.so" ] && [ -e "$cuda/include/cublas_v2.h" ] && [ -e "$cuda/include/nvml.h" ] && [ -e "$cuda/include/curand.h" ]; then echo 'cuBLAS: there already'; return; fi
    [ -x "$cuda/bin/nvcc" ] || die "No CUDA compiler in $cuda: run tools/get-cuda.sh first"
    local base=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64 n sha file
    echo "cuBLAS and the headers nvml.h and curand.h (vLLM compiles with them) into $cuda (about 820 MB to download, less what is there)"
    mkdir -p "$tc/downloads"
    curl -fsSL "$base/Packages.gz" | gzip -dc > "$tc/downloads/Packages"
    python3 -I - "$tc/downloads/Packages" > "$tc/downloads/cublas.list" <<'PY'
import re, sys
best = {}
for b in open(sys.argv[1], encoding="utf-8", errors="replace").read().split("\n\n"):
    d = dict(re.findall(r"^([A-Z][\w-]*): (.*)$", b, re.M))
    if d.get("Package") in ("libcublas-13-3", "libcublas-dev-13-3", "cuda-nvml-dev-13-3", "libcurand-dev-13-3"):
        v = [int(x) for x in re.findall(r"\d+", d["Version"])]
        if d["Package"] not in best or v > best[d["Package"]][0]: best[d["Package"]] = (v, d)
if len(best) != 4 or best["libcublas-13-3"][0] != best["libcublas-dev-13-3"][0]: sys.exit("no matching cuBLAS packages")
for n, (v, d) in sorted(best.items()): print(n, d["SHA256"], re.sub(r"^\./", "", d["Filename"]))
PY
    [ "${1:-}" = list ] && { cat "$tc/downloads/cublas.list"; return; }
    while read -r n sha file; do
        fetch "$base/$file" "$tc/downloads/$n.deb" "$sha"
        # only adds files to the folder; the static libraries (over 1 GB) are not needed
        dpkg-deb --fsys-tarfile "$tc/downloads/$n.deb" | tar -x -C "$cuda" --strip-components=4 --exclude='*.a' \
            --exclude='libnvidia-ml.so' ./usr/local/cuda-13.3      # nvml.h alone is needed: the library itself is the driver's
    done < "$tc/downloads/cublas.list"
    [ -e "$cuda/lib64/libcublas.so" ] && [ -e "$cuda/include/cublas_v2.h" ] && [ -e "$cuda/include/nvml.h" ] && [ -e "$cuda/include/curand.h" ] || die "cuBLAS, nvml.h or curand.h did not arrive in $cuda"
}

llama() {
    # GGML_CUDA_NO_VMM: only for several cards, and it would have to link with the driver's own library
    if [ -x "$server" ] && [ -x "${server%/*}/llama-perplexity" ]; then echo "llama.cpp $tag: there already"; return; fi
    local cxx=$gcc/bin/x86_64-conda-linux-gnu-g++ src=$tc/llama.cpp-$tag
    [ -x "$cxx" ] || die "No compiler in $gcc: run tools/get-gcc.sh first"
    if [ ! -f "$src/CMakeLists.txt" ]; then
        echo "llama.cpp $tag, the source"
        mkdir -p "$src"
        curl -fsSL --retry 3 "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$tag.tar.gz" | tar -xz -C "$src" --strip-components=1
    fi
    echo "Building llama-server; the log: $src/build.log"
    export PATH=$cuda/bin:$gcc/bin:$PATH CUDAToolkit_ROOT=$cuda
    if ! { cmake -S "$src" -B "$src/build" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_C_COMPILER=${cxx%g++}gcc" \
            "-DCMAKE_CXX_COMPILER=$cxx" "-DCMAKE_CUDA_COMPILER=$cuda/bin/nvcc" "-DCMAKE_CUDA_HOST_COMPILER=$cxx" \
            -DCMAKE_CUDA_ARCHITECTURES=80 -DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_OPENSSL=OFF \
            -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF &&
           cmake --build "$src/build" -j "${NIBBLER_JOBS:-$(getconf _NPROCESSORS_ONLN)}" --target llama-server llama-perplexity; } > "$src/build.log" 2>&1; then
        grep -iE 'error|undefined' "$src/build.log" | head -n 15 || true
        die "The build failed; the whole log: $src/build.log"
    fi
    "$server" --list-devices || die 'llama-server does not start'
}

swap() {
    if [ -x "$tc/llama-swap/llama-swap" ]; then echo 'llama-swap: there already'; return; fi
    echo "llama-swap v$swap"
    mkdir -p "$tc/downloads" "$tc/llama-swap"
    fetch "https://github.com/mostlygeek/llama-swap/releases/download/v$swap/llama-swap_${swap}_linux_amd64.tar.gz" \
        "$tc/downloads/llama-swap-$swap.tar.gz" "$swap_sha"
    tar -xzf "$tc/downloads/llama-swap-$swap.tar.gz" -C "$tc/llama-swap" llama-swap
}

models_dir() {
    local m=${NIBBLER_MODELS:-}
    [ -n "$m" ] || m=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1])).get("modelsDir") or "")' "$root/installed/settings.json" 2> /dev/null) || true
    echo "${m:-/mnt/1tbm2ssd/NibblerModels}"
}

model() {
    local kind=${1:-iq3} check=${2:-} m need=0 free have name sha size dir rest got
    m=$(models_dir)
    case $kind in
        iq3) dir=IQ3_S rest="00001-of-00002 4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3 54817524224" ;;
        q2) dir=Q2_0 rest="00001-of-00002 69820c02ec7d0b45ef2ebb19d6620299db749fe2aded7f39f93c6b88b199b720 37623740192" ;;
        nvfp4) dir=NVFP4 rest='' repo=nvidia/Qwen3.8-Flash-Next-NVFP4 commit=fc694b54fb0174e0913e6adf86691ef85a4ead47 ;;
        *) die 'model: iq3, q2 or nvfp4' ;;
    esac
    [ -d "$m" ] || die "The models folder $m does not exist (is its drive mounted?)"
    if [[ $m == /mnt/* || $m == /media/* ]] && [ "$(stat -c %d "$m")" = "$(stat -c %d /)" ]; then die "$m is on the system disk: its drive is not mounted"; fi
    local list="$dir/Qwen3.8-Flash-Next-GSQ-RCO-$dir-$(echo "$rest" | cut -d' ' -f1).gguf $(echo "$rest" | cut -d' ' -f2-)
$dir/Qwen3.8-Flash-Next-GSQ-RCO-$dir-00002-of-00002.gguf 316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113 28800138432
mmproj-Qwen3.8-Flash-Next-BF16.gguf b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0 907543008"
    [ "$kind" != nvfp4 ] || list=$(cat "$root/tools/flash-next-nvfp4.txt")
    [ -z "${FLASH_TEST_LIST:-}" ] || list=$(cat "$FLASH_TEST_LIST")      # tests only: small files
    if [ "$kind" = nvfp4 ]; then m=$m/qwen3.8-flash-next-nvfp4; else m=$m/qwen3.8-flash-next; fi
    # A file of the wrong size (an earlier download without the checksum, or one cut short) is not taken: a shorter one goes on
    # from where it ends, any other is put aside as <name>.bad (delete those yourself). --check also reads every file's checksum.
    while read -r name sha size; do
        [ -f "$m/$name" ] || continue
        got=$(stat -c %s "$m/$name")
        if [ "$got" = "$size" ] && { [ "$check" != --check ] || { echo "  checking $name"; echo "$sha  $m/$name" | sha256sum -c --status; }; }; then continue; fi
        if [ "$got" -lt "$size" ] && [ ! -e "$m/$name.part" ]; then
            echo "  $name: $got of $size bytes, the download goes on"; mv -- "$m/$name" "$m/$name.part"
        else
            echo "  $name: wrong ($got bytes, $size expected, or its checksum): put aside as $name.bad"; mv -- "$m/$name" "$m/$name.bad"
        fi
    done <<< "$list"
    while read -r name sha size; do
        if [ -f "$m/$name" ]; then continue; fi
        have=$(stat -c %s "$m/$name.part" 2> /dev/null || echo 0); need=$((need + size - have))
    done <<< "$list"
    mkdir -p "$m"
    free=$(df -B1 --output=avail "$m" | tail -n 1)
    echo "Qwen3.8-Flash-Next $dir into $m: $((need / 1000000000)) GB to fetch, $((free / 1000000000)) GB free"
    [ "$free" -gt $((need + 5000000000)) ] || die 'Not enough room there.'
    while read -r name sha size; do
        mkdir -p "$m/$(dirname "$name")"
        fetch "${FLASH_TEST_BASE:-https://huggingface.co/$repo/resolve/$commit}/$name" "$m/$name" "$sha"
    done <<< "$list"
    if [ "$kind" = nvfp4 ]; then echo "The weights for Nibbler's own Flash-Next are in $m"; return; fi
    if [ -f "$config" ]; then echo "$config stays as it is (it may hold changes of yours)"; else write_config "$m" "$dir"; fi
}

drafter() {
    local m free u=https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/resolve/a22a1744e85c17364dcc54a6a420af7135d4c7f6
    m=$(models_dir)
    [ -d "$m" ] || die "The models folder $m does not exist (is its drive mounted?)"
    if [[ $m == /mnt/* || $m == /media/* ]] && [ "$(stat -c %d "$m")" = "$(stat -c %d /)" ]; then die "$m is on the system disk: its drive is not mounted"; fi
    m=$m/dflash2-flash-next
    if [ ! -f "$m/model.safetensors" ]; then
        free=$(df -B1 --output=avail "$(dirname "$m")" | tail -n 1)
        [ "$free" -gt 3000000000 ] || die "Not enough room for the drafter in $m (1.2 GB)"
    fi
    mkdir -p "$m"
    echo "The DFlash 2 drafter of Qwen3.8-Flash-Next (1.2 GB) into $m"
    fetch "$u/config.json" "$m/config.json" 2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9
    fetch "$u/model.safetensors" "$m/model.safetensors" d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f
}

write_config() {   # model folder, quantization
    cat > "$config" <<YAML
# llama-swap.yaml - written once by tools/flash-next.sh; change it freely, llama-swap reads it at its start.
# One model at a time: a request for the other one stops the running server and starts its own.
healthCheckTimeout: 600     # seconds a model may take to load
unloadTimeout: 60
sendLoadingState: true
models:
  "qwen4-35b-a3b-nibbler":
    name: "Qwen4-35B-A3B (Nibbler)"
    # settings.json decides context and slots. It listens on this machine only, behind llama-swap, which takes over the
    # question who may ask: therefore any Host and Origin.
    cmd: |
      "$root/installed/start-nibbler.sh" --port \${PORT} --
      --host 127.0.0.1 --allowed-host "*" --trusted-origin "*"
  "qwen3.8-flash-next":
    name: "Qwen3.8-Flash-Next $2 (llama.cpp)"
    # The n-gram table (28.8 GB, the second file) stays on the disk and in the RAM's file cache; the rest is on the card.
    # -c 131072: the context; less of it leaves more memory, up to 262144 when it fits.
    cmd: |
      "$server" --host 127.0.0.1 --port \${PORT}
      -m "$1/$2/Qwen3.8-Flash-Next-GSQ-RCO-$2-00001-of-00002.gguf"
      --mmproj "$1/mmproj-Qwen3.8-Flash-Next-BF16.gguf"
      -lm mmap --lazy-mode on -c 131072 -np 1
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
YAML
    echo "Wrote $config"
}

start() {
    [ -x "$tc/llama-swap/llama-swap" ] || die 'No llama-swap yet: tools/flash-next.sh engine'
    [ -f "$config" ] || die 'No llama-swap.yaml yet: tools/flash-next.sh model'
    if systemctl --user is-active --quiet nibbler.service 2> /dev/null; then
        die "Nibbler runs as its own service and holds the card: installed/stop-nibbler.sh, then start again (llama-swap starts it itself)"
    fi
    if systemctl --user is-active --quiet llama-swap.service 2> /dev/null; then die 'llama-swap runs already'; fi
    # A transient unit: no file is written for it
    systemd-run --user --quiet --collect --unit=llama-swap "--working-directory=$root" "--setenv=PATH=$PATH" \
        "$tc/llama-swap/llama-swap" --config "$config" --listen "$listen"
    local url=http://127.0.0.1:${listen##*:} i
    for i in $(seq 50); do
        if curl -fsS -m 2 "$url/v1/models" > /dev/null 2>&1; then
            echo "llama-swap is ready: $url/ui/ (address for programs: $url/v1). The models:"
            curl -fsS "$url/v1/models" | python3 -I -c 'import json, sys; [print("  " + m["id"]) for m in json.load(sys.stdin)["data"]]'
            return
        fi
        systemctl --user is-active --quiet llama-swap.service || break
        sleep 0.2
    done
    journalctl --user -u llama-swap -n 20 --no-pager >&2 || true
    die 'llama-swap did not start'
}

case ${1:-} in
    engine) [ "$(uname -m)" = x86_64 ] || die "This is for x86-64, not $(uname -m)."
            cublas; llama; swap; echo 'The engine is ready. Next: tools/flash-next.sh model' ;;
    llama) [ "$(uname -m)" = x86_64 ] || die "This is for x86-64, not $(uname -m)."; cublas; llama ;;
    cublas-list) cublas list ;;
    model) model "${2:-}" "${3:-}" ;;
    drafter) drafter ;;
    start) start ;;
    stop) systemctl --user stop llama-swap.service && echo 'llama-swap and its model are stopped' ;;
    status) curl -fsS -m 5 "http://127.0.0.1:${listen##*:}/running" || echo 'llama-swap does not answer'; echo ;;
    log) journalctl --user -u llama-swap -n "${2:-60}" --no-pager ;;
    *) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
