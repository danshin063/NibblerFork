#!/bin/bash
# get-vllm.sh - vLLM for the comparison (tools/cmp170hx.sh compare), into toolchain/vllm of this project: no root, no apt, no Docker.
# The NVIDIA driver is not touched: the CUDA libraries come as Python packages into the same folder, and none of them holds a driver.
#   tools/get-vllm.sh            installs it (several GB to download), or says that it is there
#   tools/get-vllm.sh gguf       the Qwen4 checkpoint and its drafter as GGUF for llama.cpp, into the models folder (47 GB): experts NVFP4,
#                                n-gram table FP8, the rest BF16, all values as they are (needs tools/flash-next.sh llama first)
#   tools/get-vllm.sh gguf-flash the Flash-Next checkpoint as GGUF, every value as it is: the model with its MTP layer (84 GB) and the n-gram
#                                table (52 GB), each on the drive that has room: the models folder or toolchain/gguf
#   tools/get-vllm.sh folders    only makes the folders with the models as vLLM wants them (links to the weights, nothing copied)
# Qwen4 needs vLLM 0.36, which is not released yet: one fixed nightly build is taken, so that every run measures the same program.
# To remove it: delete the folder toolchain/vllm.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
tc=$root/toolchain vllm=$root/toolchain/vllm
commit=4940aaca67f4cc162a1d11280f0561ca2e35aef0 version=0.36.0rc1.dev443+g4940aaca6
uv_version=0.14.0 uv_sha=5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9
die() { echo "$*" >&2; exit 1; }
models=${NIBBLER_MODELS:-/mnt/1tbm2ssd/NibblerModels}

install() {
    if [ "$(cat "$vllm/installed" 2> /dev/null)" = "$version" ]; then echo "vLLM $version: there already"; return; fi
    [ "$(uname -m)" = x86_64 ] || die 'This is for x86-64.'
    mkdir -p "$tc/downloads" "$vllm/uv" "$vllm/home"
    local free; free=$(df -B1 --output=avail "$vllm" | tail -n 1)
    [ "$free" -gt 30000000000 ] || die "vLLM needs about 30 GB free in $vllm while it installs, there are $((free / 1000000000)) GB."
    local f=$tc/downloads/uv-$uv_version.tar.gz
    if [ ! -x "$vllm/uv/uv" ]; then
        curl -fL --retry 5 --progress-bar -o "$f" "https://github.com/astral-sh/uv/releases/download/$uv_version/uv-x86_64-unknown-linux-gnu.tar.gz"
        echo "$uv_sha  $f" | sha256sum -c --quiet || die 'uv has a wrong checksum.'
        tar -xzf "$f" -C "$vllm/uv" --strip-components=1
    fi
    # uv keeps everything in these folders, also Python itself
    export UV_CACHE_DIR=$vllm/cache UV_PYTHON_INSTALL_DIR=$vllm/python UV_NO_CONFIG=1 UV_HTTP_TIMEOUT=300
    export HOME=$vllm/home
    [ -x "$vllm/venv/bin/python" ] || "$vllm/uv/uv" venv --managed-python --python 3.12 "$vllm/venv"
    "$vllm/uv/uv" pip install --python "$vllm/venv/bin/python" ninja \
        "vllm @ https://wheels.vllm.ai/$commit/vllm-${version/+/%2B}-cp311-abi3-manylinux_2_28_x86_64.whl"
    "$vllm/uv/uv" pip freeze --python "$vllm/venv/bin/python" > "$vllm/packages.txt"
    if grep -iE '^(nvidia-driver|libnvidia|cuda-drivers)' "$vllm/packages.txt"; then die 'A driver package came along: not used.'; fi
    "$vllm/venv/bin/python" -I - <<'PY' || die 'vLLM does not work here.'
import torch
from importlib.metadata import version
print("vllm", version("vllm"), "torch", torch.__version__, "for", torch.cuda.get_arch_list())
if not torch.cuda.is_available(): raise SystemExit("PyTorch does not see the card")
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
if "sm_80" not in torch.cuda.get_arch_list(): raise SystemExit("this PyTorch has no code for sm_80")
torch.ones(8, device="cuda").sum().item()
PY
    echo "$version" > "$vllm/installed"
}

# vLLM wants the index, the tokenizer's program and a few settings beside the weights; Nibbler does not need them. They go into a
# folder of links here, so the models folder stays as it is.
folders() {
    local src=$models/qwen4-nvfp4 n=0 dst=$vllm/models/qwen4-nvfp4 key repo com name sha
    if [ -e "$src/model-00001-of-00011.safetensors" ]; then n=11; elif [ -e "$src/model-00001-of-00004.safetensors" ]; then n=4; fi
    if [ $n = 0 ]; then echo "Qwen4: no checkpoint in $src"; else
        dst=$dst-$n; mkdir -p "$dst"
        while read -r key repo com name sha; do
            [ "$key" = $n ] || continue
            if [ -f "$dst/$name" ] && echo "$sha  $dst/$name" | sha256sum -c --status; then continue; fi
            mkdir -p "$(dirname "$dst/$name")"
            curl -fsSL --retry 5 -o "$dst/$name.part" "https://huggingface.co/$repo/resolve/$com/$name"
            echo "$sha  $dst/$name.part" | sha256sum -c --quiet || die "$repo: $name has a wrong checksum."
            mv -- "$dst/$name.part" "$dst/$name"
        done < "$root/tools/vllm-qwen4.txt"
        local i; for ((i = 1; i <= n; i++)); do
            name=$(printf 'model-%05d-of-%05d.safetensors' $i $n)
            [ -e "$src/$name" ] || die "$src/$name is missing"
            ln -sfn "$src/$name" "$dst/$name"
        done
        echo "Qwen4: $dst"
        # The drafter's settings do not say where in the target it reads; vLLM asks for it. hc_mix: what a layer's attention reads,
        # layers 20, 24, 28, 32, 36, the same as in src/kern/draft/draft.h.
        if [ -f "$models/dflash2/model.safetensors" ]; then
            mkdir -p "$vllm/models/dflash2"
            ln -sfn "$models/dflash2/model.safetensors" "$vllm/models/dflash2/model.safetensors"
            python3 -I -c 'import json, sys; c = json.load(open(sys.argv[1])); c["aux_hidden_state"] = "hc_mix"; json.dump(c, open(sys.argv[2], "w"), indent=1)' \
                "$models/dflash2/config.json" "$vllm/models/dflash2/config.json"
            echo "drafter: $vllm/models/dflash2"
        fi
    fi
}
gguf() {
    local out=$models/gguf n=4 src lc=$tc/llama.cpp-b13526 py=$vllm/venv/bin/python free
    [ -e "$models/qwen4-nvfp4/model-00001-of-00011.safetensors" ] && n=11
    src=$vllm/models/qwen4-nvfp4-$n
    if [ -f "$out/qwen4-nvfp4-$n.gguf" ] && [ -f "$out/qwen4-dflash2.gguf" ]; then echo "GGUF: there already, $out"; return; fi
    [ -f "$lc/convert_hf_to_gguf.py" ] || die 'No llama.cpp yet: tools/flash-next.sh llama'
    [ -x "$py" ] && [ -f "$src/tokenizer-compat/tokenizer.json" ] || die 'First: tools/get-vllm.sh'
    mkdir -p "$out"
    export HF_HUB_OFFLINE=1 HOME=$vllm/home
    if [ ! -f "$out/qwen4-nvfp4-$n.gguf" ]; then
        free=$(df -B1 --output=avail "$out" | tail -n 1)
        [ "$free" -gt 55000000000 ] || die "The GGUF takes 47 GB, $out has $((free / 1000000000)) GB free."
        "$py" "$lc/convert_hf_to_gguf.py" --outtype auto --outfile "$out/qwen4-nvfp4-$n.part" "$src"
        mv -- "$out/qwen4-nvfp4-$n.part" "$out/qwen4-nvfp4-$n.gguf"
    fi
    if [ ! -f "$out/qwen4-dflash2.gguf" ]; then
        "$py" "$lc/convert_hf_to_gguf.py" --outtype bf16 --target-model-dir "$src" --outfile "$out/qwen4-dflash2.part" "$vllm/models/dflash2"
        mv -- "$out/qwen4-dflash2.part" "$out/qwen4-dflash2.gguf"
    fi
    ls -l "$out"
}
gguf_flash() {
    local src=$models/qwen3.8-flash-next-nvfp4 lc=$tc/llama.cpp-b13526 py=$vllm/venv/bin/python a=$models/gguf b=$tc/gguf keep=15 back='' table='' d x fa fb nb=0 nt=0 same=0
    for d in "$a" "$b"; do
        [ ! -f "$d/flash-next-nvfp4.gguf" ] || back=$d
        [ ! -f "$d/flash-next-ngram-fp8.gguf" ] || table=$d
    done
    if [ -n "$back" ] && [ -n "$table" ]; then echo "GGUF of Flash-Next: there already"; echo "model $back/flash-next-nvfp4.gguf"; echo "table $table/flash-next-ngram-fp8.gguf"; return; fi
    [ -f "$lc/convert_hf_to_gguf.py" ] || die 'No llama.cpp yet: tools/flash-next.sh llama'
    [ -x "$py" ] || die 'The converter needs the Python of tools/get-vllm.sh'
    for x in config.json tokenizer.json model.safetensors.index.json model-fp8-mtp-ple.safetensors model-00010-of-00010.safetensors; do
        [ -f "$src/$x" ] || die "$src/$x is missing: tools/flash-next.sh model nvfp4"
    done
    mkdir -p "$a" "$b"
    for d in "$a" "$b"; do for x in flash-next-nvfp4 flash-next-ngram-fp8; do rm -f -- "${d:?}/$x.part"; done; done      # of a conversion that was stopped
    fa=$(($(df -B1 --output=avail "$a" | tail -n 1) / 1000000000 - keep)); fb=$(($(df -B1 --output=avail "$b" | tail -n 1) / 1000000000 - keep))
    [ "$(stat -c %d "$a")" != "$(stat -c %d "$b")" ] || same=1
    [ -n "$back" ] || nb=84
    [ -n "$table" ] || nt=52
    if [ $((nb + nt)) -le "$fa" ]; then back=${back:-$a} table=${table:-$a}
    elif [ $same = 0 ] && [ $nb -le "$fa" ] && [ $nt -le "$fb" ]; then back=${back:-$a} table=${table:-$b}
    elif [ $same = 0 ] && [ $nb -le "$fb" ] && [ $nt -le "$fa" ]; then back=${back:-$b} table=${table:-$a}
    else die "Not enough room: $((nb + nt)) GB to write, for use are $fa GB in $a and $fb GB in $b ($keep GB stay free on each)"; fi
    export HF_HUB_OFFLINE=1 HOME=$vllm/home
    if [ $nt != 0 ]; then
        echo "the n-gram table into $table"
        "$py" "$lc/convert_hf_to_gguf.py" --outtype auto --ple-only --outfile "$table/flash-next-ngram-fp8.part" "$src"
        mv -- "$table/flash-next-ngram-fp8.part" "$table/flash-next-ngram-fp8.gguf"
    fi
    if [ $nb != 0 ]; then
        echo "the model into $back"
        "$py" "$lc/convert_hf_to_gguf.py" --outtype auto --no-ple --outfile "$back/flash-next-nvfp4.part" "$src"
        mv -- "$back/flash-next-nvfp4.part" "$back/flash-next-nvfp4.gguf"
    fi
    echo "model $back/flash-next-nvfp4.gguf"; echo "table $table/flash-next-ngram-fp8.gguf"
}
case ${1:-} in
    gguf) gguf ;;
    gguf-flash) gguf_flash ;;
    '') install; folders ;;
    folders) folders ;;
    *) sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
