#!/bin/bash
# cmp170hx.sh - builds and tests the CMP 170HX port on the machine with the card and packs what a bug report needs.
# Every step logs into a folder of its own and a failing step does not stop the next one; GPU programs run one at a time.
#   tools/cmp170hx.sh export [file.tar.gz]   the source tree as it is now (also uncommitted files), without .git
#   tools/cmp170hx.sh env                    the machine, the card, the toolchain
#   tools/cmp170hx.sh build                  everything, past errors (so that one run shows them all)
#   tools/cmp170hx.sh host                   tests without a GPU
#   tools/cmp170hx.sh gpu                    tests on the card that need no model files
#   tools/cmp170hx.sh mem                    the card's whole memory, written and read back
#   tools/cmp170hx.sh placement              experts or the KV cache on the card: what costs less per token (no model files)
#   tools/cmp170hx.sh flash                  Qwen3.8-Flash-Next's kernels: builds them and tests them on random weights (no model files)
#   tools/cmp170hx.sh flash-server           Flash-Next's server: builds it, starts it, three questions (its weights: tools/flash-next.sh model nvfp4)
#   tools/cmp170hx.sh engines                installs what the comparison needs: vLLM (toolchain/vllm, several GB), llama.cpp (built here),
#                                            Qwen4 as GGUF (47 GB in the models folder), HumanEval+. NIBBLER_NO_VLLM=1: none of them
#   tools/cmp170hx.sh kl                     what Nibbler's savings cost in accuracy: KL divergence, and perplexity beside llama.cpp
#   tools/cmp170hx.sh compare                the same requests to one server after the other: Qwen4 on llama.cpp, vLLM and Nibbler, with and
#                                            without drafts and savings; Flash-Next on Strata, vLLM and Nibbler; HumanEval+. Starts Strata
#                                            and stops it again (STRATA_BIN, STRATA_DATA, STRATA_MODEL when they are not the usual ones).
#                                            COMPARE_CARD_STEPS=42.6,39.6: Flash-Next again with so many GiB of experts on the card
#                                            COMPARE_ONLY=qwen4|flash: one model. Servers whose numbers did not change
#                                            (llama.cpp, Strata, Nibbler with savings) come from tools/compare-known.json;
#                                            COMPARE_FULL=1 measures them again; COMPARE_EXAM=0: without HumanEval+;
#                                            COMPARE_LOSSY=1: also the 8-bit forms of dense weights and KV cells;
#                                            COMPARE_TEXTS=code,edit: only the speed of writing these (all: everything)
#   tools/cmp170hx.sh ollama                 the same requests to Ollama, with the models of its own library (Q4_K_M, 37 and 120 GB, fetched into
#                                            the models folder at the first run). OLLAMA_BIN; COMPARE_ONLY=qwen4|flash: one model;
#                                            OLLAMA_EXAM=1: HumanEval+ for Flash-Next too, which may take hours
#   tools/cmp170hx.sh kernels                each kernel family against its references (model files: RadixArk's checkpoint)
#   tools/cmp170hx.sh server                 starts the server, sends it three prompts, stops it
#   tools/cmp170hx.sh stress [minutes]       pictures, video, 8 requests at once, long prompts, then a mixed load (10 minutes)
#   tools/cmp170hx.sh longctx                a conversation from 7K to 252K tokens in a context window that doubles (LONG_TOP=<tokens>)
#   tools/cmp170hx.sh needles                codes to find in 100K, 200K and 300K tokens: Nibbler beside vLLM on the same weights, and beside
#                                            llama.cpp where its GGUF is there already; downloads and converts nothing
#   tools/cmp170hx.sh formats                the server's speed with the dense weights as NVFP4, 8-bit and BF16
#   tools/cmp170hx.sh report                 packs the logs: nibbler-cmp-report-<time>.tar.gz
#   tools/cmp170hx.sh hang [boot]            after a reset: packs the last check's logs and the kernel's messages of the boot before (-1)
#   tools/cmp170hx.sh check                  everything below one after the other, into a log folder of its own, then the report:
#                                            stops the installed server, env build host gpu placement flash kernels server
#                                            flash-server engines compare (kl only when asked for), and
#                                            starts the server again if it ran as the service (tools/update.sh fetches first).
#                                            COMPARE_ONLY=flash: only Flash-Next's build, the kernel tests in FLASH_TESTS and the
#                                            comparison of code and edit without HumanEval+ (COMPARE_TEXTS=all, COMPARE_EXAM=1:
#                                            with the rest); COMPARE_ONLY=qwen4: the same for Qwen4 (QWEN4_TESTS);
#                                            CHECK_FULL=1: everything all the same
#                                            CHECK_READING=1: only the kernels of prompt chunks and how fast both models read
#                                            CHECK_OLLAMA=1: only the step ollama
#                                            CHECK_REST=1: only Flash-Next on llama.cpp, the short tasks for Qwen4 there, both models on Ollama from these GGUF files; REST_WHAT=ollama: Ollama alone;
#                                            REST_WHAT=strata: both models on Strata (fetches its Qwen4, up to 50 GB), the short tasks on vLLM;
#                                            REST_WHAT=flash: Flash-Next on llama.cpp from Nibbler's own weights (writes 136 GB of GGUF)
#                                            CHECK_LONG=1: only the step longctx (crowd: of it, only four conversations at once on Flash-Next)
#                                            CHECK_NEEDLES=1: only the step needles (COMPARE_ONLY=flash|qwen4: one model)
#                                            CHECK_FINAL=1: the final run for both models, about an hour and a half: every test, kl, the
#                                            comparison with all texts and sizes, HumanEval+, the tasks of tools/accuracy.py, a context
#                                            of 200K tokens, 10 minutes of mixed load. The other servers' numbers are the stored ones
#                                            (tools/compare-known.json); COMPARE_FULL=1 measures those again too (two hours more)
#   tools/cmp170hx.sh all                    env build host gpu mem kernels server report
# Model files: NIBBLER_MODELS, else the folder install.sh was given (settings.json "modelsDir"), else
# /mnt/1tbm2ssd/NibblerModels; NIBBLER_MODEL_DIR for a checkpoint elsewhere.
# NIBBLER_JOBS: parallel compile jobs (default: one per hardware thread).
# The user, host and home folder names are replaced in the report.
set -uo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root" || exit 1
name=cmp
bin=${NIBBLER_BUILD_ROOT:-$root/build}/$name/bin
logs=${NIBBLER_LOGS:-$root/cmp-logs}
installed=$root/installed
[ -f "$installed/settings.json" ] || installed=${XDG_DATA_HOME:-$HOME/.local/share}/nibbler     # where earlier versions put it
cuda_dir=${CUDA_DIR:-$root/toolchain/cuda-13.3}; [ -d "$cuda_dir" ] || cuda_dir=$HOME/cuda-13.3
gcc_dir=${NIBBLER_GCC_DIR:-$root/toolchain/gcc}; [ -d "$gcc_dir" ] || gcc_dir=$HOME/nibbler-gcc
if [ -z "${NIBBLER_MODELS:-}" ]; then
    NIBBLER_MODELS=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1])).get("modelsDir") or "")' "$installed/settings.json" 2> /dev/null)
    [ -z "$NIBBLER_MODELS" ] && [ -f "$installed/models/.verified.json" ] && NIBBLER_MODELS=$installed/models
fi
export NIBBLER_MODELS=${NIBBLER_MODELS:-/mnt/1tbm2ssd/NibblerModels}

# Flash-Next's build: the kernels, their tests and the server
flash_parts='src/gpu+src/json+src/net+src/text+src/chat+src/media+src/model+src/load+src/kern/cpu+src/kern/prod+src/kern/moe+src/kern/gdn+src/kern/qsa+src/kern/hc+src/kern/head+src/kern/draft+src/kern/ple+src/engine+src/server+tests/gpu+tests/kern/cpu+tests/kern/flash'

# step <name> <seconds> <command ...>: output into $logs/<name>.log, one line into summary.txt
step() {
    local n=$1 limit=$2 t0=$SECONDS code
    shift 2
    mkdir -p "$logs"
    # tools/watch.py saw damaged memory, a hardware error or no RAM left: nothing more is started
    if [ -f "$logs/stop-now" ]; then printf '%-28s left out: the check was stopped\n' "$n" | tee -a "$logs/summary.txt"; return 1; fi
    printf '%-28s ' "$n"
    # timeout gives the step a process group of its own, which Ctrl+C does not reach: the trap passes it on, so that no
    # server stays on the card
    echo "\$ $*" > "$logs/$n.log"
    timeout --signal=KILL "$limit" "$@" < /dev/null >> "$logs/$n.log" 2>&1 &
    local pid=$!
    echo "$n $pid" > "$logs/.step"
    trap 'trap "" INT TERM; echo "interrupted"; kill -TERM '$pid' 2> /dev/null; wait '$pid'; exit 130' INT TERM
    wait $pid
    code=$?
    trap - INT TERM
    rm -f -- "$logs/.step"
    local word=ok
    [ $code -ne 0 ] && word="FAILED (exit $code)"
    [ $code -eq 137 ] && word="STOPPED after $limit s or killed"
    printf '%s, %d s\n' "$word" $((SECONDS - t0))
    printf '%s  %-28s %s, %d s\n' "$(date +%H:%M:%S)" "$n" "$word" $((SECONDS - t0)) >> "$logs/summary.txt"
    [ $code -ne 0 ] && grep -E 'error|FAIL|fail|rror:' "$logs/$n.log" | head -n 20 | cut -c1-200 | sed 's/^/    /'
    return $code
}
# test <name> <seconds> <program> [arguments]: through the GPU lock; says so when the build did not make the program
gtest() {
    local n=$1 limit=$2 p=$3
    shift 3
    if [ ! -x "$bin/$p" ]; then
        mkdir -p "$logs"
        printf '%-28s not built\n' "$n" | tee -a "$logs/summary.txt"
        return 1
    fi
    step "$n" $((limit + 60)) bash tools/gpu.sh -t "$limit" "$bin/$p" "$@"
}

machine() {
    uname -srm; . /etc/os-release; echo "$PRETTY_NAME"
    lscpu | grep -E 'Model name|^CPU\(s\)|NUMA node0'
    free -g
    sudo -n dmidecode -t memory 2> /dev/null | grep -E 'Size:|Locator:|Configured Memory Speed' | grep -v 'Bank'
    df -h "$root" "$NIBBLER_MODELS" 2> /dev/null
    echo "models: $NIBBLER_MODELS"; ls -l "$NIBBLER_MODELS" 2>&1 | head -n 20
    echo '--- card'
    nvidia-smi || return 1
    nvidia-smi --query-gpu=index,name,compute_cap,driver_version,vbios_version,memory.total,memory.used,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.limit,clocks.max.sm,clocks.max.mem,ecc.mode.current,temperature.gpu --format=csv
    nvidia-smi -q | grep -vi -E 'serial|uuid' | sed -n '1,220p'
    lspci -nn 2> /dev/null | grep -i nvidia
    echo '--- toolchain'
    "$cuda_dir/bin/nvcc" --version || /usr/local/cuda-13.3/bin/nvcc --version
    getconf GNU_LIBC_VERSION
    local g=$gcc_dir      # tools/get-gcc.sh; the same choice as build.sh
    if [ -z "${NIBBLER_CXX:-}" ] && [ -x "$g/bin/x86_64-conda-linux-gnu-g++" ]; then
        echo "from $g"; local PATH=$g/bin:$PATH NIBBLER_CXX=x86_64-conda-linux-gnu-g++
    fi
    "${NIBBLER_CXX:-g++-14}" --version | head -n 1
    cmake --version | head -n 1
    ninja --version
    ls "$g/include/curl/curl.h" /usr/include/*/curl/curl.h /usr/include/curl/curl.h 2> /dev/null
    echo "--- sources: $(cat SOURCE_COMMIT 2> /dev/null || git rev-parse HEAD)"
    return 0
}

ask() {   # ask <port> <file name> <max tokens> <prompt file>
    python3 -I - "$@" "$logs" <<'PY'
import json, os, sys, time, urllib.request
port, name, limit, prompt, logs = sys.argv[1:6]
body = {"model": os.environ.get("NIBBLER_MODEL_ID", "qwen4-35b-a3b-nibbler"), "temperature": 0, "max_tokens": int(limit),
        "messages": [{"role": "user", "content": open(prompt, encoding="utf-8").read()}]}
t = time.time()
req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port, json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=600))
json.dump(r, open("%s/answer-%s.json" % (logs, name), "w"), ensure_ascii=False, indent=1)
m = r["choices"][0]["message"]
print(name, "%.1f s" % (time.time() - t), r.get("usage"))
print((m.get("reasoning_content") or "")[-400:], "\n>>>", (m.get("content") or "")[:800])
PY
}
# serve_flash: Flash-Next's server once; 17 * 23 must come out right, the other answers are for reading. With NIBBLER_PROMPT_CHUNK
# set (another way to read the prompt: the same bits) the answers must be those of the run without it.
serve_flash() {
    # these steps compare answers bit by bit: the card alone, unless the CPU is what is tested
    local cpu=${NIBBLER_CPU_EXPERTS:-}; [ "$cpu" = 0 ] && cpu=; export NIBBLER_CPU_EXPERTS=${cpu:-0}
    local port=8095 pid ok=0 t0=$SECONDS code=0 b=${bin%/*/bin}/flash/bin d v=${NIBBLER_PROMPT_CHUNK:+-chunk$NIBBLER_PROMPT_CHUNK}${NIBBLER_EXPERT_LEAST:+-least$NIBBLER_EXPERT_LEAST}${NIBBLER_MTP:+-mtp$NIBBLER_MTP}${cpu:+-cpu}${NIBBLER_STAGE2:+-$(printf %s "$NIBBLER_STAGE2" | tr , -)} q loose=
    [ -n "$cpu${NIBBLER_STAGE2:-}" ] && loose=1   # other arithmetic: another answer is no fault
    export NIBBLER_EXPERT_LOG=1
    "$b/nibbler" --models "$NIBBLER_MODELS" --port $port --ctx 32768 --slots 2 > "$logs/nibbler-flash$v.log" 2>&1 &
    pid=$!
    while [ $((SECONDS - t0)) -lt 1200 ] && kill -0 $pid 2> /dev/null; do
        if curl -fsS -m 2 -o /dev/null "http://127.0.0.1:$port/health" 2> /dev/null; then ok=1; break; fi
        sleep 1
    done
    if [ $ok = 0 ]; then
        echo "FAIL the server did not come up in $((SECONDS - t0)) s; the end of its log:"; tail -n 60 "$logs/nibbler-flash$v.log"
        kill -KILL $pid 2> /dev/null
        return 1
    fi
    echo "up after $((SECONDS - t0)) s"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; free -g | head -n 2
    d=$(mktemp -d); export NIBBLER_MODEL_ID=qwen3.8-flash-next-nibbler
    echo 'What is 17 * 23? Answer with the number.' > "$d/short"
    echo $'\xd0\x9e\xd0\xb1\xd1\x8a\xd1\x8f\xd1\x81\xd0\xbd\xd0\xb8 \xd0\xb2 \xd1\x82\xd1\x80\xd1\x91\xd1\x85 \xd0\xbf\xd1\x80\xd0\xb5\xd0\xb4\xd0\xbb\xd0\xbe\xd0\xb6\xd0\xb5\xd0\xbd\xd0\xb8\xd1\x8f\xd1\x85, \xd0\xbf\xd0\xbe\xd1\x87\xd0\xb5\xd0\xbc\xd1\x83 \xd0\xbd\xd0\xb5\xd0\xb1\xd0\xbe \xd0\xb3\xd0\xbe\xd0\xbb\xd1\x83\xd0\xb1\xd0\xbe\xd0\xb5.' > "$d/russian"      # in Russian: why the sky is blue, in three sentences
    { echo 'Below is the start of a source file. Say in two sentences what it is for.'; head -c 6000 src/kern/moe/moe.h; } > "$d/long"
    { echo 'What is the first kernel in this file called? Answer with its name.'; head -c 60000 src/kern/moe/moe.cu; } > "$d/read1"   # ~20,000 tokens
    { echo 'What is the last function in this file called? Answer with its name.'; tail -c 60000 src/kern/moe/moe.cu; } > "$d/read2"
    if [ -z "$v" ] || [ -n "$loose" ]; then
        ask $port flash-short$v 1500 "$d/short" || code=1
        python3 -I -c 'import json, sys; t = json.load(open(sys.argv[1]))["choices"][0]["message"].get("content") or ""; ok = "391" in t; print("17 * 23:", "ok" if ok else "FAIL: " + t[:300]); sys.exit(not ok)' "$logs/answer-flash-short$v.json" || code=1
    fi
    ask $port flash-russian$v 600 "$d/russian" || code=1
    ask $port flash-long$v 600 "$d/long" || code=1
    ask $port flash-read1$v 16 "$d/read1" || code=1
    ask $port flash-read2$v 16 "$d/read2" || code=1
    if [ -n "$v" ]; then
        for q in russian long read1 read2; do
            python3 -I - "$logs/answer-flash-$q.json" "$logs/answer-flash-$q$v.json" "$q" "$loose" <<'PY' || code=1
import json, sys
def text(p):
    m = json.load(open(p))["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + "\n>>>" + (m.get("content") or "")
a, b = text(sys.argv[1]), text(sys.argv[2])
n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
print(sys.argv[3] + ":", "the same answer" if a == b else "%sanother answer from character %d of %d on" % ("" if sys.argv[4] else "FAIL: ", n, len(a)))
sys.exit(a != b and not sys.argv[4])
PY
        done
    fi
    curl -s -m 5 "http://127.0.0.1:$port/metrics" > "$logs/metrics-flash$v.txt"
    kill -TERM $pid; wait $pid || { echo "FAIL the server ended with $?"; code=1; }
    rm -f -- "$d/short" "$d/russian" "$d/long" "$d/read1" "$d/read2"; rmdir "$d"
    return $code
}
serve() {   # serve <tag>: one start of the server with three prompts; extra environment is the caller's
    local port=8095 pid ok=0 t0=$SECONDS code=0
    "$bin/nibbler" --help > /dev/null 2>&1 || true
    "$bin/nibbler" --models "$NIBBLER_MODELS" ${NIBBLER_MODEL_DIR:+--model-dir "$NIBBLER_MODEL_DIR"} --plan --ctx 65536 --slots 2 --no-vision
    "$bin/nibbler" --models "$NIBBLER_MODELS" ${NIBBLER_MODEL_DIR:+--model-dir "$NIBBLER_MODEL_DIR"} --port $port --ctx 65536 --slots 2 --no-vision \
        > "$logs/nibbler-$1.log" 2>&1 &
    pid=$!
    while [ $((SECONDS - t0)) -lt 600 ] && kill -0 $pid 2> /dev/null; do
        if curl -fsS -m 2 -o /dev/null "http://127.0.0.1:$port/health" 2> /dev/null; then ok=1; break; fi
        sleep 1
    done
    if [ $ok = 0 ]; then
        echo "FAIL the server did not come up in $((SECONDS - t0)) s; the end of its log:"; tail -n 40 "$logs/nibbler-$1.log"
        kill -KILL $pid 2> /dev/null
        return 1
    fi
    echo "up after $((SECONDS - t0)) s"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
    local d; d=$(mktemp -d)
    echo 'What is 17 * 23? Answer with the number.' > "$d/short"
    echo 'Write a C++ function that merges two sorted std::vector<int> into one, with a short test in main().' > "$d/code"
    { echo 'Below is a source file. Name the five most important kernels in it and say in one sentence what each does.'; head -c 60000 src/kern/moe/moe.cu; } > "$d/long"   # over 4,096 tokens: the K8 prompt path
    ask $port "$1-short" 2000 "$d/short" || code=1
    ask $port "$1-code" 1500 "$d/code" || code=1
    ask $port "$1-long" 1500 "$d/long" || code=1
    curl -s -m 5 "http://127.0.0.1:$port/metrics" > "$logs/metrics-$1.txt"
    nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem,clocks_event_reasons.active --format=csv
    kill -TERM $pid; wait $pid || { echo "FAIL the server ended with $?"; code=1; }
    rm -rf -- "$d"
    return $code
}

# The driver must stay the one the first run saw; nothing here changes it, so a difference means the system did.
driver_same() {
    local now seen=$logs/driver.txt
    now=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2> /dev/null | head -n 1) || return 0
    [ -n "$now" ] || return 0
    mkdir -p "$logs"
    [ -f "$seen" ] || printf '%s\n' "$now" > "$seen"
    [ "$now" = "$(cat "$seen")" ] || echo "WARNING: the NVIDIA driver is $now, it was $(cat "$seen")" | tee -a "$logs/summary.txt"
}
run() {
    case $1 in env | build | gpu | mem | placement | flash | flash-server | reading | compare | ollama | kernels | server | stress | longctx | needles | formats | engines | kl | report) driver_same ;; esac
    case $1 in
    env) step env 120 bash "$0" _machine ;;
    build) NIBBLER_KEEP_GOING=1 step build 14400 bash build.sh "$name" all
           cp -- "${bin%/bin}/configure.log" "$logs/" 2> /dev/null ;;
    host)
        for t in softfp_tests vec16_tests json_tests engine_memplan_tests engine_expertplan_tests engine_expertmove_tests engine_ctxgrow_tests engine_cachehost_tests kern_cpu_tests engine_ctxstore_tests fragment_tests mtp_tests engine_sha256_tests net_tests media_tests; do
            [ -x "$bin/$t" ] && step "host-$t" 300 "$bin/$t" || { [ -x "$bin/$t" ] || echo "$t: not built" | tee -a "$logs/summary.txt"; }
        done ;;
    gpu)
        gtest gpucheck 120 gpucheck
        gtest probe 120 probe
        gtest gpu-basics 120 gpu_basics
        gtest vision-kernels 300 vision_kernels
        gtest draft-hotsel 300 kern_draft_tests hotsel
        gtest draft-rows 600 kern_draft_tests rows
        gtest spec-stat 300 spec_tests stat ;;
    wide) gtest wide 900 engine_wide_tests ;;
    mem) gtest gpucheck-mem 600 gpucheck --mem ;;
    flash)
        local fl='src/kern/cpu+src/kern/prod+src/kern/moe+src/kern/gdn+src/kern/qsa+src/kern/hc+src/kern/head+src/kern/draft+src/kern/ple+tests/kern/flash'
        NIBBLER_MODEL=flash-next NIBBLER_KEEP_GOING=1 step flash-build 3600 bash build.sh flash "$fl" flash_tests || return 1
        local bin=${bin%/*/bin}/flash/bin t
        [ ! -f "$NIBBLER_MODELS/dflash2-flash-next/model.safetensors" ] || export NIBBLER_DFLASH2_FILE=$NIBBLER_MODELS/dflash2-flash-next/model.safetensors
        for t in hc prod formats shapes gdn qsa mtp ple moe head dflash heads; do gtest "flash-$t" 600 flash_tests "$t"; done
        grep -hE 'FAIL|^TIME|^RESULT|^ *[0-9]+ +[0-9]+ \|' "$logs"/flash-*.log | sed 's/^/    /' ;;
    flash-quick)
        # What the open questions need and no more (check with COMPARE_ONLY=flash): one build, the tests of what changed last, then
        # `compare` starts the server once per question and asks it the same things as flash-server does.
        # FLASH_TESTS: the kernel tests to run (hc prod formats shapes gdn qsa mtp ple moe head dflash heads)
        if [ ! -f "$NIBBLER_MODELS/qwen3.8-flash-next-nvfp4/config.json" ]; then echo "flash-quick                  no weights in $NIBBLER_MODELS/qwen3.8-flash-next-nvfp4" | tee -a "$logs/summary.txt"; return 1; fi
        NIBBLER_MODEL=flash-next NIBBLER_KEEP_GOING=1 step flash-build 7200 bash build.sh flash "$flash_parts" nibbler flash_tests kern_cpu_tests softfp_tests || return 1
        local bin=${bin%/*/bin}/flash/bin t code=0
        step host-kern_cpu_tests 300 "$bin/kern_cpu_tests" || code=1
        step host-softfp_tests 300 "$bin/softfp_tests" || code=1
        # the DFlash 2 drafter: fetched once; without it its test runs on random weights and compare leaves its row out
        step fetch-drafter 1800 bash tools/flash-next.sh drafter || { echo 'The DFlash 2 drafter did not arrive:'; tail -n 3 "$logs/fetch-drafter.log"; }
        [ ! -f "$NIBBLER_MODELS/dflash2-flash-next/model.safetensors" ] || export NIBBLER_DFLASH2_FILE=$NIBBLER_MODELS/dflash2-flash-next/model.safetensors
        for t in ${FLASH_TESTS:-shapes dflash moe prod mtp head hc gdn heads}; do gtest "flash-$t" 600 flash_tests "$t" || code=1; done
        grep -hE 'FAIL|^TIME|^RESULT' "$logs"/host-kern_cpu_tests.log "$logs"/flash-*.log | sed 's/^/    /'
        return $code ;;
    qwen4-quick)
        # The same for Qwen4 (check with COMPARE_ONLY=qwen4): the tests of the kernels that changed last, then `compare` with code and edit.
        # QWEN4_TESTS: which kernel tests (prod moe head draft); engine_wide_tests: long copy rounds give the same tokens and state
        NIBBLER_KEEP_GOING=1 step build 14400 bash build.sh "$name" all nibbler kern_prod_tests kern_moe_tests kern_head_tests kern_draft_tests engine_wide_tests || return 1
        local t code=0
        for t in ${QWEN4_TESTS:-prod moe head draft}; do
            case $t in moe | draft) gtest "$t" 900 "kern_${t}_tests" check || code=1 ;; *) gtest "$t" 900 "kern_${t}_tests" || code=1 ;; esac
        done
        gtest wide 900 engine_wide_tests || code=1
        return $code ;;
    why)
        # Where Qwen4's time goes, Nibbler beside vLLM, without drafts (check with CHECK_WHY=1): reading 8K and 32K tokens with three
        # sizes of the prompt's chunks, then stage by stage; then vLLM's kernels by name from the PyTorch profiler.
        step build 14400 bash build.sh "$name" all nibbler kern_moe_tests || return 1
        gtest moe 900 kern_moe_tests check || return 1
        local code=0 v=$root/toolchain/vllm m t
        step compare 1800 python3 -I tools/compare.py --logs "$logs" --models "$NIBBLER_MODELS" --only qwen4 --why --texts code --bin-qwen4 "$bin/nibbler" || code=1
        grep -A 30 '^RESULT' "$logs/compare.log"
        m=$v/models/qwen4-nvfp4-11; [ -f "$m/config.json" ] || m=$v/models/qwen4-nvfp4-4
        if [ ! -x "$v/venv/bin/python" ] || [ ! -f "$m/config.json" ]; then echo 'vllm-profile                 left out: vLLM is not installed here' | tee -a "$logs/summary.txt"; return $code; fi
        t=$v/profile-$(date +%Y%m%d-%H%M%S); mkdir -p "$t"
        step vllm-profile 1800 env -u PYTHONPATH -u PYTHONHOME -u LD_LIBRARY_PATH HOME="$v/home" XDG_CACHE_HOME="$v/cache-run" XDG_CONFIG_HOME="$v/home/.config" \
            TRITON_CACHE_DIR="$v/cache-run/triton" FLASHINFER_WORKSPACE_BASE="$v/cache-run" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 \
            TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 CUDA_HOME="$cuda_dir" \
            CXX="$gcc_dir/bin/x86_64-conda-linux-gnu-g++" CC="$gcc_dir/bin/x86_64-conda-linux-gnu-gcc" \
            NVCC_PREPEND_FLAGS="-ccbin $gcc_dir/bin/x86_64-conda-linux-gnu-g++" LD_PRELOAD="$gcc_dir/lib/libstdc++.so.6:$gcc_dir/lib/libgcc_s.so.1" \
            PATH="$v/venv/bin:$cuda_dir/bin:$PATH" "$v/venv/bin/python" tools/vllm_profile.py "$m" "$t" || code=1
        grep -E '^vLLM|^FAIL' "$logs/vllm-profile.log"
        echo "vLLM's traces: $t ($(du -sh "$t" | cut -f1)); not needed any more once the report is there"
        return $code ;;
    reading)
        # The kernels of prompt chunks (check with CHECK_READING=1): their tests for both models, bit for bit, then how fast both
        # models read with the kernels as before and as now, and where the time of a chunk goes.
        local code=0 q=$bin fl=${bin%/*/bin}/flash/bin
        local only=(); [ -z "${COMPARE_ONLY:-}" ] || only=(--only "$COMPARE_ONLY")   # COMPARE_ONLY=flash: Flash-Next alone
        local texts=(--texts code); [ "${COMPARE_ONLY:-}" != flash ] || texts=(--texts "${COMPARE_TEXTS:-code,edit}")
        [ "${COMPARE_ONLY:-}" = flash ] || step build 14400 bash build.sh "$name" all nibbler kern_gdn_tests kern_hc_tests kern_moe_tests forward_tests || return 1
        NIBBLER_MODEL=flash-next step flash-build 7200 bash build.sh flash "$flash_parts" nibbler flash_tests || return 1
        if [ "${COMPARE_ONLY:-}" != flash ]; then
            gtest gdn 900 kern_gdn_tests || code=1
            gtest forward-prompt 900 forward_tests prompt identity short || code=1
            for t in 0 1 2 3; do NIBBLER_EXP_TILE=$t gtest "moe-$t" 900 kern_moe_tests prompt || code=1; done
        fi
        bin=$fl; for t in hc gdn moe; do gtest "flash-$t" 600 flash_tests "$t" || code=1; done; bin=$q
        # the shape of the experts' kernel (NIBBLER_EXP_TILE) that its test finds fastest; compare.py tries it if it is not the present one
        export TRY_FLASH_TILE TRY_QWEN4_TILE
        TRY_FLASH_TILE=$(sed -nE 's/^TIME  experts of one layer, 8192 rows, shape ([0-9]): .* in RAM ([0-9]+) us$/\2 \1/p' "$logs/flash-moe.log" | sort -n | head -n 1 | cut -d' ' -f2)
        TRY_QWEN4_TILE=$(for t in 0 1 2 3; do sed -nE "s/^SPEED moe_prompt layer 0 N=4096 +x16 rows: +([0-9.]+) us.*/\1 $t/p" "$logs/moe-$t.log" 2> /dev/null; done | sort -n | head -n 1 | cut -d' ' -f2)
        for t in 0 1 2 3; do sed -nE "s/^SPEED (moe_prompt layer 0 N=4096 +x16.*)/TIME  shape $t: \1/p" "$logs/moe-$t.log" 2> /dev/null; done
        echo "The experts' kernel, fastest shape: Flash-Next ${TRY_FLASH_TILE:--}, Qwen4 ${TRY_QWEN4_TILE:--}" | tee -a "$logs/summary.txt"
        grep -hE 'FAIL|^TIME|^RESULT (hc chunk|gdn prompt)' "$logs"/gdn.log "$logs"/hc-*.log "$logs"/flash-hc.log "$logs"/flash-gdn.log "$logs"/flash-moe.log 2> /dev/null | sed 's/^/    /'
        [ $code = 0 ] || { echo 'A test of the kernels failed: nothing is measured.' | tee -a "$logs/summary.txt"; return 1; }
        step compare 2400 python3 -I tools/compare.py --logs "$logs" --models "$NIBBLER_MODELS" --reading "${only[@]}" "${texts[@]}" --bin-qwen4 "$q/nibbler" --bin-flash "$fl/nibbler" || code=1
        grep -A 26 '^RESULT' "$logs/compare.log"
        grep -HE '^chunk( times)?: ' "$logs"/compare-nibbler-read-flash-*.log | sed "s|^$logs/compare-nibbler-read-||" | cut -c1-330
        return $code ;;
    flash-server)
        local b=${bin%/*/bin}/flash/bin w=$NIBBLER_MODELS/qwen3.8-flash-next-nvfp4
        if [ ! -f "$w/config.json" ]; then echo "flash-server                 left out: no weights in $w (132.7 GB: tools/flash-next.sh model nvfp4)" | tee -a "$logs/summary.txt"; return 0; fi
        NIBBLER_MODEL=flash-next NIBBLER_KEEP_GOING=1 step flash-server-build 7200 bash build.sh flash "$flash_parts" nibbler nibbler-run flash_tests kern_cpu_tests || return 1
        step flash-server 3600 bash "$0" _serve_flash
        local code=$? c
        # The prompt read in windows of 32 rows (0) and in smaller and larger chunks than the default 8192: the same answers?
        for c in 0 16384 32768; do NIBBLER_PROMPT_CHUNK=$c step flash-chunk-$c 1500 bash "$0" _serve_flash || code=1; done
        # without the model's own drafts: slower, the same answers
        NIBBLER_MTP=0 step flash-mtp-0 1500 bash "$0" _serve_flash || code=1
        # forms that take bits from the weights are not part of the final run: the server does not use them
        if [ "${CHECK_FINAL:-0}" = 1 ]; then
            NIBBLER_CPU_EXPERTS=auto step flash-cpu 1500 bash "$0" _serve_flash || code=1
            grep -HE '^up after|^17|same answer|another answer|FAIL' "$logs"/flash-server.log "$logs"/flash-chunk-*.log "$logs"/flash-mtp-*.log "$logs"/flash-cpu.log | sed "s|^$logs/||" | cut -c1-220 | sed 's/^/    /'
            return $code
        fi
        # the experts in RAM computed by the CPU, and the dense products and the KV cells in 8 bits: right answers, not the same bits
        NIBBLER_CPU_EXPERTS=auto step flash-cpu 1500 bash "$0" _serve_flash || code=1
        NIBBLER_STAGE2=gdn,attn step flash-dense8 1500 bash "$0" _serve_flash || code=1
        NIBBLER_STAGE2=kv8 step flash-kv8 1500 bash "$0" _serve_flash || code=1
        # from how many expected rows on an expert is copied ahead (default 6): the speed of reading, the same answers
        for c in ${FLASH_LEAST:-15}; do NIBBLER_EXPERT_LEAST=$c step flash-least-$c 1500 bash "$0" _serve_flash || code=1; done
        grep -HE '^up after|^17|^flash-|same answer|another answer|FAIL|tok/s|the CPU computed|computed by|of the choices|copied ahead for|^MTP drafts|^mtp:' "$logs"/flash-server.log "$logs"/flash-chunk-*.log "$logs"/flash-mtp-*.log "$logs"/flash-cpu.log "$logs"/flash-dense8.log "$logs"/flash-kv8.log "$logs"/flash-least-*.log "$logs"/nibbler-flash*.log | sed "s|^$logs/||" | cut -c1-220 | sed 's/^/    /'
        return $code ;;
    engines)
        # what the comparison needs besides Nibbler; each part may fail alone, and the rest goes on without it
        local got=0 url=https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz
        local f=$root/toolchain/downloads/HumanEvalPlus.jsonl.gz sum=272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101
        engines_done=1
        mkdir -p "$root/toolchain/downloads"
        if [ ! -f "$f" ]; then curl -fsSL --retry 3 -o "$f.part" "$url" && echo "$sum  $f.part" | sha256sum -c --quiet && mv -- "$f.part" "$f" || { echo 'HumanEval+ did not arrive'; got=1; }; fi
        command -v bwrap > /dev/null || echo 'bwrap is not installed: the HumanEval+ answers are only saved, and judged where it is (sudo apt install bubblewrap)' | tee -a "$logs/summary.txt"
        if [ "${NIBBLER_NO_VLLM:-0}" = 1 ]; then echo 'without vLLM, and so without the GGUF for llama.cpp'; return $got; fi
        echo "The first time several GB are downloaded and llama.cpp is built; to watch it: tail -f $logs/vllm-install.log"
        if step vllm-install 7200 bash tools/get-vllm.sh; then cp -- "$root/toolchain/vllm/packages.txt" "$logs/vllm-packages.txt"; else got=1; fi
        step llama-build 7200 bash tools/flash-next.sh llama || got=1
        step llama-gguf 3600 bash tools/get-vllm.sh gguf || got=1
        return $got ;;
    kl)
        [ "${engines_done:-0}" = 1 ] || run engines
        local with=() py=$root/toolchain/vllm/venv/bin/python g=$NIBBLER_MODELS/gguf/qwen4-nvfp4-4.gguf
        [ -e "$NIBBLER_MODELS/qwen4-nvfp4/model-00001-of-00011.safetensors" ] && g=$NIBBLER_MODELS/gguf/qwen4-nvfp4-11.gguf
        [ -x "$py" ] || py=python3
        "$py" -c 'import numpy' 2> /dev/null || { echo 'kl                           left out: no numpy (tools/get-vllm.sh, or apt install python3-numpy)' | tee -a "$logs/summary.txt"; return 1; }
        [ -x "$bin/gate_run" ] || { echo 'gate_run: not built' | tee -a "$logs/summary.txt"; return 1; }
        local lp=$root/toolchain/llama.cpp-b13526/build/bin/llama-perplexity
        [ -x "$lp" ] && [ -f "$g" ] && with=(--perplexity "$lp" --gguf "$g")
        # the score files are large: they stay in build/, the report gets the tables
        step kl 5400 "$py" -I tools/kl.py --bin "$bin/gate_run" --out "${bin%/*/bin}/kl" --logs "$logs" "${with[@]}"
        local code=$?
        grep -E '^SKIP|FAIL' "$logs/kl.log"; grep -A 6 '^RESULT' "$logs/kl.log"
        return $code ;;
    compare)
        local b=${bin%/*/bin}/flash/bin/nibbler with=(--models "$NIBBLER_MODELS" --cuda "$cuda_dir" --gcc "$gcc_dir") bad=0 n=4 v=$root/toolchain/vllm l=$root/toolchain/llama.cpp-b13526/build/bin/llama-server
        [ "${engines_done:-0}" = 1 ] || run engines || bad=1
        if [ -x "$b" ] && [ -f "$NIBBLER_MODELS/qwen3.8-flash-next-nvfp4/config.json" ]; then with+=(--bin-flash "$b"); else echo 'Flash-Next on Nibbler is not ready here (flash-server): it is left out'; fi
        [ -x "$bin/nibbler" ] && with+=(--bin-qwen4 "$bin/nibbler")
        [ -n "${COMPARE_ONLY:-}" ] && with+=(--only "$COMPARE_ONLY")
        [ "${NIBBLER_NO_VLLM:-0}" != 1 ] && [ -f "$v/installed" ] && with+=(--vllm "$v")
        [ -e "$NIBBLER_MODELS/qwen4-nvfp4/model-00001-of-00011.safetensors" ] && n=11
        [ -x "$l" ] && [ -f "$NIBBLER_MODELS/gguf/qwen4-nvfp4-$n.gguf" ] && with+=(--llama "$l" --gguf "$NIBBLER_MODELS/gguf/qwen4-nvfp4-$n.gguf")
        [ -f "$NIBBLER_MODELS/gguf/qwen4-dflash2.gguf" ] && with+=(--gguf-draft "$NIBBLER_MODELS/gguf/qwen4-dflash2.gguf")
        [ -n "${COMPARE_TEXTS:-}" ] && [ "$COMPARE_TEXTS" != all ] && with+=(--texts "$COMPARE_TEXTS")
        [ "${COMPARE_EXAM:-1}" = 1 ] && [ -f "$root/toolchain/downloads/HumanEvalPlus.jsonl.gz" ] && with+=(--humaneval "$root/toolchain/downloads/HumanEvalPlus.jsonl.gz")
        [ "${CHECK_FINAL:-0}" = 1 ] && with+=(--final)
        [ -n "${COMPARE_CARD_STEPS:-}" ] && with+=(--card-steps "$COMPARE_CARD_STEPS")
        [ "${COMPARE_FULL:-0}" = 1 ] || with+=(--known tools/compare-known.json)
        echo "To watch it from another terminal: tail -f $logs/compare.log"
        step compare 43200 python3 -I tools/compare.py --logs "$logs" --strata-data "${STRATA_DATA:-/mnt/1tbm2ssd/strata}" --strata-model "${STRATA_MODEL:-UD-Q5_K_XL}" "${with[@]}"
        local code=$? pid
        # killed before it could: the servers it started are stopped here. vLLM: its process group, if it is still vLLM's
        if [ -f "$logs/vllm-started" ]; then
            pid=$(cat "$logs/vllm-started")
            if [[ $pid =~ ^[0-9]+$ ]] && tr '\0' ' ' < "/proc/$pid/cmdline" 2> /dev/null | grep -F "$root/toolchain/vllm" > /dev/null; then echo 'stopping vLLM'; kill -TERM -- "-$pid"; sleep 20; kill -KILL -- "-$pid" 2> /dev/null; fi
            rm -f -- "$logs/vllm-started"
        fi
        if [ -f "$logs/strata-started" ]; then echo 'stopping Strata'; "${STRATA_BIN:-strata}" launch --stop --data-dir "${STRATA_DATA:-/mnt/1tbm2ssd/strata}" && rm -f -- "$logs/strata-started"; fi
        grep -E '^SKIP|^FAIL' "$logs/compare.log"; grep -A $([ "${CHECK_FINAL:-0}" = 1 ] && echo 42 || echo 26) '^RESULT' "$logs/compare.log"
        return $((code | bad)) ;;
    ollama)
        local o=${OLLAMA_BIN:-$(command -v ollama)} with=(--models "$NIBBLER_MODELS") need=0 d=$NIBBLER_MODELS/ollama/models/manifests/registry.ollama.ai/library free
        if [ ! -x "$o" ]; then echo 'ollama                       left out: no such program (OLLAMA_BIN=<path>)' | tee -a "$logs/summary.txt"; return 1; fi
        [ "${COMPARE_ONLY:-}" = flash ] || [ -e "$d/qwen4/35b-a3b-q4_K_M" ] || need=$((need + 40))
        [ "${COMPARE_ONLY:-}" = qwen4 ] || [ -e "$d/qwen3.8-flash-next/125b-a6b-q4_K_M" ] || need=$((need + 125))
        free=$(($(df -Pk "$NIBBLER_MODELS" | awk 'NR == 2 { print $4 }') / 1000000))
        if [ "$free" -lt "$need" ]; then echo "ollama                       left out: its models need $need GB in $NIBBLER_MODELS, $free are free" | tee -a "$logs/summary.txt"; return 1; fi
        NIBBLER_NO_VLLM=1 run engines      # HumanEval+ alone
        [ -f "$root/toolchain/downloads/HumanEvalPlus.jsonl.gz" ] && with+=(--humaneval "$root/toolchain/downloads/HumanEvalPlus.jsonl.gz")
        [ -n "${COMPARE_ONLY:-}" ] && with+=(--only "$COMPARE_ONLY")
        echo "To watch it from another terminal: tail -f $logs/compare.log"
        step compare 86400 python3 -I tools/compare.py --logs "$logs" --ollama "$o" "${with[@]}"
        local code=$?
        grep -E '^SKIP|^FAIL' "$logs/compare.log"; grep -A 26 '^RESULT' "$logs/compare.log"
        return $code ;;
    rest)
        # what llama.cpp and Ollama were not asked yet; nothing is downloaded
        local with=(--models "$NIBBLER_MODELS" --rest) l=$root/toolchain/llama.cpp-b13526/build/bin/llama-server n=4 g=${FLASH_GGUF:-} m=${FLASH_MTP_GGUF:-} s=${STRATA_DATA:-/mnt/1tbm2ssd/strata} o=${OLLAMA_BIN:-$(command -v ollama)} x of
        NIBBLER_NO_VLLM=1 run engines
        if [ -x "$l" ]; then with+=(--llama "$l"); else step llama-build 7200 bash tools/flash-next.sh llama && with+=(--llama "$l"); fi
        [ -e "$NIBBLER_MODELS/qwen4-nvfp4/model-00001-of-00011.safetensors" ] && n=11
        [ -f "$NIBBLER_MODELS/gguf/qwen4-nvfp4-$n.gguf" ] && with+=(--gguf "$NIBBLER_MODELS/gguf/qwen4-nvfp4-$n.gguf") || echo 'no GGUF of Qwen4: llama.cpp does not do its tasks' | tee -a "$logs/summary.txt"
        [ -f "$NIBBLER_MODELS/gguf/qwen4-dflash2.gguf" ] && with+=(--gguf-draft "$NIBBLER_MODELS/gguf/qwen4-dflash2.gguf")
        if [ "${REST_WHAT:-}" = flash ]; then      # from the very weights Nibbler reads
            step gguf-flash 21600 bash tools/get-vllm.sh gguf-flash || { tail -n 4 "$logs/gguf-flash.log"; return 1; }
            g=$(sed -n 's/^model //p' "$logs/gguf-flash.log" | tail -n 1); with+=(--gguf-table "$(sed -n 's/^table //p' "$logs/gguf-flash.log" | tail -n 1)")
        fi
        # Strata's own download serves llama.cpp too; a folder with parts missing is not taken
        if [ -z "$g" ]; then
            while IFS= read -r x; do
                of=${x##*-of-}; of=${of%.gguf}
                if [ "$(find -L "${x%/*}" -maxdepth 1 -name "$(basename "${x%-00001-of-*}")-*-of-$of.gguf" -size +0 | wc -l)" -eq "$((10#$of))" ]; then g=$x; break; fi
                echo "parts are missing: $x" | tee -a "$logs/summary.txt"
            done < <(find -L "$s" "$NIBBLER_MODELS" -iname '*Flash-Next*-00001-of-*.gguf' ! -iname '*IQ[123]*' ! -iname '*Q2*' 2> /dev/null | sort)
        fi
        [ -n "$m" ] || [ "${REST_WHAT:-}" = flash ] || m=$(find -L "$s" "$NIBBLER_MODELS" -iname 'mtp-*Flash-Next*.gguf' ! -iname '*shared*' -size +1G 2> /dev/null | sort | tail -n 1)
        if [ -n "$g" ]; then echo "Flash-Next for llama.cpp: $g; MTP: ${m:-none}" | tee -a "$logs/summary.txt"; with+=(--gguf-flash "$g" ${m:+--gguf-mtp "$m"})
        else echo "no whole GGUF of Flash-Next in $s or $NIBBLER_MODELS (FLASH_GGUF=<its first file>)" | tee -a "$logs/summary.txt"; fi
        if [ "${REST_WHAT:-}" = strata ]; then
            x=${STRATA_BIN:-$(command -v strata)}; x=${x:-$HOME/.local/bin/strata}
            [ -x "$x" ] || { echo 'no Strata here (STRATA_BIN=<path>)' | tee -a "$logs/summary.txt"; return 1; }
            { "$x" --version; "$x" launch --plan --family qwen4-35b-a3b --model "${STRATA_QWEN4:-Ultra}" --data-dir "$s" --no-tui; } < /dev/null > "$logs/strata-plan.log" 2>&1 || {
                tail -n 5 "$logs/strata-plan.log"; echo 'this Strata does not know Qwen4-35B-A3B or cannot plan it: strata update, then again' | tee -a "$logs/summary.txt"; return 1; }
            head -n 1 "$logs/strata-plan.log" | tee -a "$logs/summary.txt"
            # would it take the very weights of the others? only asked, not started
            [ ! -f "$NIBBLER_MODELS/gguf/qwen4-nvfp4-$n.gguf" ] || "$x" launch --plan --model-path "$NIBBLER_MODELS/gguf/qwen4-nvfp4-$n.gguf" --data-dir "$s" --no-tui < /dev/null > "$logs/strata-plan-own.log" 2>&1
            of=$(($(df -Pk "$s" | awk 'NR == 2 { print $4 }') / 1000000))
            if [ "$of" -lt 60 ] && [ -z "$(find -L "$s" -name 'Qwen4-35B-A3B-Ultra.strata' -size +20G 2> /dev/null)" ]; then echo "Strata's Qwen4 needs up to 60 GB in $s, $of are free" | tee -a "$logs/summary.txt"; return 1; fi
            with+=(--strata "$x" --strata-data "$s" --cuda "$cuda_dir" --gcc "$gcc_dir")
            [ -f "$root/toolchain/vllm/installed" ] && with+=(--vllm "$root/toolchain/vllm")
        elif [ "${REST_WHAT:-}" = flash ]; then :
        elif [ -x "$o" ]; then
            with+=(--ollama "$o"); x=$NIBBLER_MODELS/gguf/qwen4-nvfp4-$n-f16.gguf      # the same values; Ollama's check of the file does not know their 8-bit type
            if [ ! -f "$x" ] && [ -f "$NIBBLER_MODELS/gguf/qwen4-nvfp4-$n.gguf" ]; then step gguf-f16 3600 python3 -I tools/gguf_f16.py "$NIBBLER_MODELS/gguf/qwen4-nvfp4-$n.gguf" "$x"; tail -n 1 "$logs/gguf-f16.log"; fi
            [ -f "$x" ] && with+=(--gguf-ollama "$x")
        else echo 'no Ollama here (OLLAMA_BIN=<path>)' | tee -a "$logs/summary.txt"; fi
        [ -f "$root/toolchain/downloads/HumanEvalPlus.jsonl.gz" ] && with+=(--humaneval "$root/toolchain/downloads/HumanEvalPlus.jsonl.gz")
        [ -n "${COMPARE_ONLY:-}" ] && with+=(--only "$COMPARE_ONLY")
        echo "To watch it from another terminal: tail -f $logs/compare.log"
        step compare 43200 python3 -I tools/compare.py --logs "$logs" "${with[@]}"
        local code=$?
        if [ -f "$logs/strata-started" ]; then echo 'stopping Strata'; "$x" launch --stop --data-dir "$s" && rm -f -- "$logs/strata-started"; fi
        grep -E '^SKIP|^FAIL|^experts|tasks with' "$logs/compare.log"; grep -A 26 '^RESULT' "$logs/compare.log"
        return $code ;;
    placement) gtest placement 300 placement && cat "$logs/placement.log" ;;
    kernels)
        gtest prod 900 kern_prod_tests
        gtest k8 900 k8_tests
        gtest moe 900 kern_moe_tests check
        gtest gdn 900 kern_gdn_tests
        gtest qsa 900 kern_qsa_tests check
        gtest qsa-prompt 900 kern_qsa_tests prompt
        gtest hc 900 kern_hc_tests
        gtest hc-e4m3 900 kern_hc_tests e4m3
        gtest ple 900 kern_ple_tests
        gtest head 900 kern_head_tests
        gtest head2 900 kern_head2_tests check
        gtest draft 900 kern_draft_tests check
        gtest forward-ref 900 forward_tests ref
        gtest forward-prompt 900 forward_tests prompt identity short
        gtest forward-greedy 900 forward_tests greedy ;;
    server)
        if [ ! -x "$bin/nibbler" ]; then echo 'nibbler: not built' | tee -a "$logs/summary.txt"; return 1; fi
        step server 1800 bash "$0" _serve default
        # the same prompts with the prompt path in the form of the decode path: tells a wrong K8 path from a wrong model
        NIBBLER_PROMPT_K8=0 step server-no-k8 1800 bash "$0" _serve nok8 ;;
    stress)
        if [ ! -x "$bin/nibbler" ]; then echo 'nibbler: not built' | tee -a "$logs/summary.txt"; return 1; fi
        local m=${2:-10}
        [[ $m =~ ^[0-9]+$ ]] && [ "$m" -ge 1 ] && [ "$m" -le 720 ] || { echo 'stress: whole minutes, 1 to 720' >&2; return 2; }
        echo "To watch it from another terminal: tail -f $logs/stress.log"
        step stress $((m * 60 + 3600)) python3 -I tools/stress.py --bin "$bin/nibbler" --models "$NIBBLER_MODELS" \
            ${NIBBLER_MODEL_DIR:+--model-dir "$NIBBLER_MODEL_DIR"} --logs "$logs" --minutes "$m"
        local code=$?
        grep -E '^SPEED|^SKIP|^NOTE|^PASS|^FAIL| C  |power W' "$logs/stress.log" | sed 's/^/    /'
        return $code ;;
    longctx)
        # a conversation that outgrows the context window (check with CHECK_LONG=1; LONG_TOP=<tokens>; COMPARE_ONLY=flash|qwen4: one model)
        local fl=${bin%/*/bin}/flash/bin with=()
        step build 14400 bash build.sh "$name" all nibbler engine_ctxgrow_tests engine_expertmove_tests engine_cachehost_tests || return 1
        for t in engine_ctxgrow_tests engine_expertmove_tests engine_cachehost_tests; do step "host-$t" 300 "$bin/$t" || return 1; done
        if [ "${COMPARE_ONLY:-}" != qwen4 ]; then
            NIBBLER_MODEL=flash-next step flash-build 7200 bash build.sh flash "$flash_parts" nibbler || return 1
            with+=(--bin-flash "$fl/nibbler")
        fi
        [ "${COMPARE_ONLY:-}" = flash ] || with+=(--bin-qwen4 "$bin/nibbler")
        [ "${CHECK_LONG:-}" != crowd ] || with+=(--crowd)
        echo "To watch it from another terminal: tail -f $logs/longctx.log"
        step longctx 7200 python3 -B -I tools/longctx.py --logs "$logs" --models "$NIBBLER_MODELS" --top "${LONG_TOP:-300000}" "${with[@]}"
        local code=$?
        grep -E '^==|^CHECK|^NOTE|^SPEED|^LOG|^PASS|^FAIL|^     window' "$logs/longctx.log" | cut -c1-330 | sed 's/^/    /'
        return $code ;;
    needles)
        # are wrong answers from very long texts the model's or the engine's? (check with CHECK_NEEDLES=1; COMPARE_ONLY=flash|qwen4: one model)
        local fl=${bin%/*/bin}/flash/bin with=(--models "$NIBBLER_MODELS" --cuda "$cuda_dir" --gcc "$gcc_dir") v=$root/toolchain/vllm l=$root/toolchain/llama.cpp-b13526/build/bin/llama-server n=4 d a='' b=''
        if [ "${COMPARE_ONLY:-}" != flash ]; then step build 14400 bash build.sh "$name" all nibbler || return 1; with+=(--bin-qwen4 "$bin/nibbler"); fi
        if [ "${COMPARE_ONLY:-}" != qwen4 ]; then
            NIBBLER_MODEL=flash-next step flash-build 7200 bash build.sh flash "$flash_parts" nibbler || return 1
            with+=(--bin-flash "$fl/nibbler")
        fi
        [ -n "${COMPARE_ONLY:-}" ] && with+=(--only "$COMPARE_ONLY")
        if [ -f "$v/installed" ]; then with+=(--vllm "$v"); else echo 'vLLM is not installed (tools/get-vllm.sh): left out' | tee -a "$logs/summary.txt"; fi
        [ -e "$NIBBLER_MODELS/qwen4-nvfp4/model-00001-of-00011.safetensors" ] && n=11
        if [ -x "$l" ]; then
            with+=(--llama "$l")
            [ -f "$NIBBLER_MODELS/gguf/qwen4-nvfp4-$n.gguf" ] && with+=(--gguf "$NIBBLER_MODELS/gguf/qwen4-nvfp4-$n.gguf")
            for d in "$NIBBLER_MODELS/gguf" "$root/toolchain/gguf"; do
                [ ! -f "$d/flash-next-nvfp4.gguf" ] || a=$d/flash-next-nvfp4.gguf
                [ ! -f "$d/flash-next-ngram-fp8.gguf" ] || b=$d/flash-next-ngram-fp8.gguf
            done
            [ -n "$a" ] && [ -n "$b" ] && with+=(--gguf-flash "$a" --gguf-table "$b")
        fi
        echo "To watch it from another terminal: tail -f $logs/needles.log"
        step needles 28800 python3 -B -I tools/needles.py --logs "$logs" "${with[@]}"
        local code=$? pid
        # killed before it could: vLLM is stopped here, its process group, if it is still vLLM's
        if [ -f "$logs/vllm-started" ]; then
            pid=$(cat "$logs/vllm-started")
            if [[ $pid =~ ^[0-9]+$ ]] && tr '\0' ' ' < "/proc/$pid/cmdline" 2> /dev/null | grep -F "$v" > /dev/null; then echo 'stopping vLLM'; kill -TERM -- "-$pid"; sleep 20; kill -KILL -- "-$pid" 2> /dev/null; fi
            rm -f -- "$logs/vllm-started"
        fi
        grep -E '^SKIP|^FAIL|^NOTE' "$logs/needles.log"; grep -A 9 '^RESULT' "$logs/needles.log"
        return $code ;;
    formats)
        if [ ! -x "$bin/nibbler" ]; then echo 'nibbler: not built' | tee -a "$logs/summary.txt"; return 1; fi
        gtest gpucheck 120 gpucheck && grep NVFP4 "$logs/gpucheck.log"
        step formats 3600 python3 -I tools/formats.py --bin "$bin/nibbler" --models "$NIBBLER_MODELS" \
            ${NIBBLER_MODEL_DIR:+--model-dir "$NIBBLER_MODEL_DIR"} --logs "$logs"
        local code=$?
        grep -A 20 '^RESULT' "$logs/formats.log"
        return $code ;;
    report)
        mkdir -p "$logs"
        { dmesg 2> /dev/null || sudo -n dmesg 2> /dev/null || echo 'dmesg needs root: sudo dmesg | grep -i -E "NVRM|Xid"'; } | grep -i -E 'nvrm|xid|dmesg|pcieport.*error' | tail -n 80 > "$logs/kernel-log.txt"
        local out t; t=$(mktemp -d); out=$root/nibbler-cmp-report-$(date +%Y%m%d-%H%M%S).tar.gz
        cp -r -- "$logs" "$t/report"
        find "$t/report" -type f ! -name "*.trace" -exec sed -i -e "s|$HOME|~|g" -e "s|\b$(uname -n)\b|HOST|g" -e "s|\b$(id -un)\b|USER|g" {} +
        tar -czf "$out" -C "$t" report && rm -rf -- "$t"
        mkdir -p "$root/cmp-logs"; printf '%s\n' "$out" > "$root/cmp-logs/last-report"
        echo; cat "$logs/summary.txt" 2> /dev/null; echo; echo "Send this file: $out" ;;
    hang)
        # After a reset: the last check's logs with the kernel's messages of the boot before, as a report
        logs=$(ls -d "$root"/cmp-logs/check-* 2> /dev/null | tail -n 1)
        [ -n "$logs" ] || { echo 'There is no check yet.' >&2; return 1; }
        python3 -B -I tools/watch.py --kernel-log "${2:--1}" 5000 > "$logs/kernel-before.log" 2>&1 || tail -n 1 "$logs/kernel-before.log"
        echo "$logs"; tail -n 12 "$logs/watch.log" 2> /dev/null
        run report ;;
    check)
        local was=0 mine=0 s bad=0 t0=$SECONDS
        if systemctl --user is-active --quiet nibbler.service 2> /dev/null; then was=1; fi
        if systemctl --user is-active --quiet llama-swap.service 2> /dev/null; then echo 'llama-swap runs and may start a model at any time: tools/flash-next.sh stop, then again.' >&2; return 1; fi
        if [ -f "$installed/stop-nibbler.sh" ]; then
            bash "$installed/stop-nibbler.sh" || { echo 'The installed server did not stop (requests still running?). Nothing was tested.' >&2; return 1; }
        fi
        if bash tools/server.sh running; then mine=1; bash tools/server.sh stop || return 1; fi      # the permanent server: started again at the end
        # Strata, Ollama or anything else on the card would spoil the times and take the memory
        local used; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -n 1 | tr -dc 0-9)
        if [ "${used:-0}" -gt 1500 ]; then
            echo "The card is in use ($used MiB). Nothing was tested. On it now:" >&2
            nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader >&2
            echo 'Strata: strata launch --stop --data-dir /mnt/1tbm2ssd/strata     Ollama: ollama stop <model>' >&2
            if [ $was = 1 ]; then bash "$installed/start-nibbler.sh" --service; fi
            if [ $mine = 1 ]; then bash tools/server.sh start; fi
            return 1
        fi
        # A folder of its own: the report holds this run alone
        logs=$root/cmp-logs/check-$(date +%Y%m%d-%H%M%S); export NIBBLER_LOGS=$logs; mkdir -p "$logs"
        [ ! -f "$root/cmp-logs/driver.txt" ] || cp -- "$root/cmp-logs/driver.txt" "$logs/"
        cp -- "$root/SOURCE_COMMIT" "$logs/" 2> /dev/null || echo 'sources: no SOURCE_COMMIT' > "$logs/SOURCE_COMMIT"
        { echo "sources: $(tr '\n' ' ' < "$logs/SOURCE_COMMIT")"; echo "on the card before: $(nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu,power.limit --format=csv,noheader 2> /dev/null)"; } | tee -a "$logs/summary.txt"
        # the flight recorder: what the machine did up to a hang (watch.log, kernel.log)
        python3 -B -I tools/watch.py "$logs" $$ &
        local watcher=$!
        # a stick that drops out shows here, before anything is built on damaged memory
        local ram seen=$root/cmp-logs/ram.txt; ram=$(awk '/^MemTotal/ { printf "%d", $2 / 1048576 + 0.5 }' /proc/meminfo)
        [ -s "$seen" ] || echo "$ram" > "$seen"
        echo "RAM: $ram GiB" | tee -a "$logs/summary.txt"
        if [ $((ram + 4)) -lt "$(cat "$seen")" ]; then echo "STOPPED: the RAM is $ram GiB, it was $(cat "$seen"): is a stick missing? (taken out on purpose: write $ram into cmp-logs/ram.txt)" | tee -a "$logs/summary.txt" "$logs/stop-now"; bad=1; fi
        local steps='env build host gpu placement flash kernels server flash-server engines compare'
        if [ "${COMPARE_ONLY:-}" = flash ] && [ "${CHECK_FULL:-0}" != 1 ]; then steps='env flash-quick engines compare' COMPARE_TEXTS=${COMPARE_TEXTS:-code,edit} COMPARE_EXAM=${COMPARE_EXAM:-0}; echo 'the short check for Flash-Next (CHECK_FULL=1: everything)' | tee -a "$logs/summary.txt"; fi
        if [ "${COMPARE_ONLY:-}" = qwen4 ] && [ "${CHECK_FULL:-0}" != 1 ]; then steps='env qwen4-quick engines compare' COMPARE_TEXTS=${COMPARE_TEXTS:-code,edit} COMPARE_EXAM=${COMPARE_EXAM:-0}; echo 'the short check for Qwen4 (CHECK_FULL=1: everything)' | tee -a "$logs/summary.txt"; fi
        if [ "${CHECK_WHY:-0}" = 1 ]; then steps='env why'; echo 'where the time goes: Qwen4 on Nibbler and vLLM' | tee -a "$logs/summary.txt"; fi
        if [ "${CHECK_READING:-0}" = 1 ]; then steps='env reading'; echo 'reading prompts: both models' | tee -a "$logs/summary.txt"; fi
        if [ "${CHECK_OLLAMA:-0}" = 1 ]; then steps='env ollama'; echo 'Ollama beside the known numbers' | tee -a "$logs/summary.txt"; fi
        if [ "${CHECK_REST:-0}" = 1 ]; then steps='env rest'; echo 'llama.cpp and Ollama: what was not measured yet' | tee -a "$logs/summary.txt"; fi
        if [ "${CHECK_LONG:-0}" = crowd ]; then COMPARE_ONLY=flash; fi
        if [ "${CHECK_LONG:-0}" = 1 ] || [ "${CHECK_LONG:-0}" = crowd ]; then steps='env longctx'; echo 'a conversation that outgrows the context window' | tee -a "$logs/summary.txt"; fi
        if [ "${CHECK_NEEDLES:-0}" = 1 ]; then steps='env needles'; echo 'codes to find in very long texts: Nibbler beside other engines' | tee -a "$logs/summary.txt"; fi
        if [ "${CHECK_FINAL:-0}" = 1 ]; then
            unset COMPARE_ONLY; steps='env build host gpu mem placement flash kernels wide server flash-server engines kl compare stress'
            export COMPARE_TEXTS=all COMPARE_EXAM=1
            [ "${COMPARE_FULL:-0}" = 1 ] || export NIBBLER_NO_VLLM=1
            echo 'the final run, both models' | tee -a "$logs/summary.txt"
            command -v bwrap > /dev/null || echo 'NOTE: without bubblewrap (sudo apt install bubblewrap) HumanEval+ is not judged'
        fi
        for s in $steps; do
            [ ! -f "$logs/stop-now" ] || break
            echo "== $s"; run $s || bad=1
            if [ -f "$logs/stop-now" ]; then bad=1; cat "$logs/stop-now"; break; fi
            if [ $s = build ] && ! tail -n 1 "$logs/summary.txt" | grep ' ok, ' > /dev/null; then echo 'The build failed: the tests are left out.' | tee -a "$logs/summary.txt"; break; fi
            # never an older program under the new sources' name
            if [ $s = flash-quick ] && ! grep -E ' flash-build +ok, ' "$logs/summary.txt" > /dev/null; then echo 'The build failed: nothing is measured.' | tee -a "$logs/summary.txt"; break; fi
            if [ $s = qwen4-quick ] && ! grep -E ' build +ok, ' "$logs/summary.txt" > /dev/null; then echo 'The build failed: nothing is measured.' | tee -a "$logs/summary.txt"; break; fi
            if [ $s = qwen4-quick ] && [ "${COMPARE_ANYWAY:-0}" != 1 ] && grep -E '^([0-9:]+ +)?(prod|moe|head|draft) .*(FAILED|STOPPED|not built)' "$logs/summary.txt" > /dev/null; then echo 'A test of the kernels failed: nothing is measured.' | tee -a "$logs/summary.txt"; break; fi
            # nor the speed of kernels that compute something wrong (COMPARE_ANYWAY=1: do it all the same)
            # (flash-dflash: a drafter never changes an answer, and the main row does not use it; its failure is reported and all is measured)
            if [ $s = flash-quick ] && [ "${COMPARE_ANYWAY:-0}" != 1 ] && grep -v ' flash-dflash ' "$logs/summary.txt" | grep -E '^([0-9:]+ +)?(host|flash)-.*(FAILED|STOPPED|not built)' > /dev/null; then echo 'A test of the kernels failed: nothing is measured.' | tee -a "$logs/summary.txt"; break; fi
        done
        : > "$logs/.watch-end"; wait $watcher; rm -f -- "$logs/.watch-end"
        if [ -f "$logs/stop-now" ]; then was=0; mine=0; echo 'No server is started again: look at the machine first.'; fi
        if [ $was = 1 ]; then echo '== the service again'; bash "$installed/start-nibbler.sh" --service || echo 'It did not start: installed/start-nibbler.sh --service'; fi
        if [ $mine = 1 ]; then echo '== the permanent server again'; bash tools/server.sh start || echo 'It did not start: tools/server.sh log'; fi
        echo "all in $(((SECONDS - t0) / 60)) min, failed: $(grep -cE 'FAILED|STOPPED' "$logs/summary.txt")" | tee -a "$logs/summary.txt"
        run report
        ! grep -E 'FAILED|STOPPED|not built' "$logs/summary.txt" > /dev/null && [ $bad = 0 ] ;;
    all) rm -f -- "$logs/summary.txt"; for s in env build host gpu mem kernels server report; do echo "== $s"; run $s; done ;;
    _machine) machine ;;
    _serve) serve "$2" ;;
    _serve_flash) serve_flash ;;
    export)
        local f=${2:-$root/../nibbler-cmp170hx-src.tar.gz} l; l=$(mktemp)
        { git rev-parse HEAD; git status --short | wc -l | sed 's/$/ files changed on top,/'; date '+exported %Y-%m-%d %H:%M:%S'; } > SOURCE_COMMIT
        git ls-files -co --exclude-standard | while IFS= read -r p; do [ -e "$p" ] && printf '%s\n' "$p"; done | sort -u > "$l"; echo SOURCE_COMMIT >> "$l"
        # --rsyncable: a small change in the sources changes a small part of the archive, so tools/update.sh fetches only that
        tar -cf - --transform 's|^|Nibbler/|' -T "$l" | gzip -6 --rsyncable > "$f.new" && gzip -t "$f.new" && mv -- "$f.new" "$f" && ls -lh "$f"
        rm -f -- "$l" SOURCE_COMMIT ;;
    *) sed -n '2,60p' "$0" | sed 's/^# \{0,1\}//'; return 2 ;;
    esac
}
run "${1:-help}" "${2:-}"; exit   # bash reads no further: tools/update.sh may replace this file while it runs
