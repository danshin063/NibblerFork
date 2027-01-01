# Building and running on the CMP 170HX

From an empty folder to a running server.

## 1. What you need

| | Requirement | Tested on |
| --- | --- | --- |
| Card | NVIDIA CMP 170HX for which `nvidia-smi` shows **65536 MiB** | 64 GB, VBIOS 92.00.67.00.01, 250 W limit |
| Driver | an NVIDIA driver that supports CUDA 13.3 | **610.43.03** |
| System | Linux x86-64, glibc 2.34 or newer | Debian 12, kernel 6.1.0-37, glibc 2.36 |
| CPU | Flash-Next: AVX2 and 6 cores or more, AVX-512 is better | Core i9-7900X, 10 cores, AVX-512 |
| RAM | Qwen4: 32 GB or more; Flash-Next: 128 GB (it pins about 79 GiB) | 125 GiB |
| Disk | tools and build 20 GB; Qwen4 45 GB; Flash-Next 134 GB | NVMe |

**A card that shows 8 GB will not do.** That is how a CMP 170HX leaves the factory. The layers of Flash-Next that are not experts take 8.0 GiB alone, and about 60 GiB
are needed on the card in all. The project expects a card whose memory is already unlocked; how to do that is not covered here.

The tools (fetched into `toolchain/`, no root):

| Tool | Version | Fetched by |
| --- | --- | --- |
| CUDA (nvcc and the static runtime) | 13.3 (V13.3.73) | `tools/get-cuda.sh`, ~120 MB |
| GCC | 14.2 | `tools/get-gcc.sh` |
| CMake | 3.31 (3.28 or newer needed) | `tools/get-gcc.sh` |
| Ninja | 1.13 | `tools/get-gcc.sh` |

Of the system, the program needs only glibc, `libcurl.so.4` and the driver's `libcuda.so.1`. Python 3 is for the scripts, not for the server.

## 2. Preparation

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
sudo apt-get install --no-upgrade git curl python3 binutils pciutils ca-certificates rsync bubblewrap
```

`bubblewrap` is only for the HumanEval+ exam: code written by the model runs isolated.

Do not add NVIDIA's CUDA apt repository and do not run the `.run` installer: either may replace your driver. Then:

```bash
git clone --depth 1 --branch cmp170hx https://github.com/danshin063/NibblerFork.git
cd NibblerFork
tools/get-gcc.sh
tools/get-cuda.sh
```

## 3. Build

The model's sizes are compiled into the kernels, so each model has a program of its own.

```bash
tools/server.sh build            # both; or: tools/server.sh build qwen4, tools/server.sh build flash
```

A first build takes a few minutes on 20 threads, a repeated one seconds. Short of RAM: `NIBBLER_JOBS=6 tools/server.sh build`.
The programs are copied into `server/bin/`, so later builds and tests do not change the one that serves.

By hand:

```bash
bash build.sh cmp all nibbler                                    # Qwen4 -> build/cmp/bin/nibbler
parts=$(sed -n "s/^flash_parts='\(.*\)'$/\1/p" tools/cmp170hx.sh)
NIBBLER_MODEL=flash-next bash build.sh flash "$parts" nibbler    # Flash-Next -> build/flash/bin/nibbler
```

## 4. Models

The models folder is `/mnt/1tbm2ssd/NibblerModels` unless `export NIBBLER_MODELS=<folder>` names another. Files are checked by SHA-256; an interrupted download goes on
with the same command.

```bash
export NIBBLER_MODELS=/mnt/1tbm2ssd/NibblerModels     # or your own folder

# Qwen3.8-Flash-Next: NVIDIA's NVFP4 weights (132.7 GB) and the DFlash 2 drafter (1.2 GB)
tools/flash-next.sh model nvfp4
tools/flash-next.sh drafter

# Qwen4-35B-A3B: the NVFP4 checkpoint, DFlash 2 and the side file (45 GB)
tools/release/build-release.sh
tools/release/package.sh --no-smoke
cd build/release/Nibbler-*-linux-x86_64 && ./install.sh --checkpoint radixark --no-autostart --models-dir "$NIBBLER_MODELS" && cd -
```

Both need the Qwen4 folder: Flash-Next takes the tokenizer's file `tiktoken.model` from there.

## 5. Tests

```bash
tools/get-test-data.sh           # the tests' references, ~300 MB; only if the folder does not hold them
tools/cmp170hx.sh host           # without the card
tools/cmp170hx.sh gpu            # the card, no models
tools/cmp170hx.sh mem            # all of the card's memory, written and read
CHECK_FINAL=1 tools/cmp170hx.sh check     # everything for both models, about an hour and a half
```

The last one checks the kernels against references, the speed on code, prose, Russian and edits, reading from 2,000 to 190,000 tokens, accuracy (HumanEval+, arithmetic,
edits line by line, facts, codes hidden in long texts, KL divergence and perplexity for Qwen4) and runs 10 minutes of mixed load. The result is
`nibbler-cmp-report-<time>.tar.gz`, with user, host and home folder names replaced. A running permanent server is stopped and started again afterwards.

## 6. The permanent server

One model fits on the card. A new start stops the one before it.

```bash
tools/server.sh start auto             # both models at one address, see below; the context grows from 8k to 256k as needed
tools/server.sh start flash            # one model
tools/server.sh start qwen4
tools/server.sh start auto 16k --ctx-max 128k                     # other limits for the context
tools/server.sh start auto --max-time 120 --max-tokens 4096       # limits for an answer
tools/server.sh start auto --localhost                            # for this machine only
tools/server.sh start auto --api-key mySecretKey                  # with a key
tools/server.sh start flash 200k       # the room for a long context at once: 5.6 GiB for conversations
tools/server.sh status
tools/server.sh log
tools/server.sh stop
```

**The request picks the model.** `start auto` puts a router (`tools/router.py`) in front of the models: it reads a request's `model` and loads that
one. The names are `qwen4-35b-a3b-nibbler` and `qwen3.8-flash-next-nibbler`, in short `qwen4` and `flash`; `GET /v1/models` lists both.

- There is still one model on the card. A change waits for the answers under way and takes 20 to 90 s, and the request waits with it. Models asked
  for in turns will be changed all the time. The old model's conversation cache is lost with each change.
- Without `model` the loaded one answers. An unknown name is an error (404). Other names: a line `ALIASES=claude-*=flash,gpt-*=qwen4` in
  `server/server.conf`.
- A start loads the model that ran last, the first time Qwen4. One more port is taken, `PORT` + 1 (8087), for this machine only.

- Address: `http://127.0.0.1:8086/v1` (OpenAI) and `/v1/messages` (Anthropic). Flash-Next loads in about 90 s, Qwen4 in about 20 s.
- Context sizes: `8k` is 8,192 tokens, `256k` is 262,144, prompt and answer together.
- It answers every machine in the network and asks for no key. `--localhost`: this machine only. `--api-key mySecretKey`: requests must carry
  `Authorization: Bearer mySecretKey`. The key is kept in `server/api-key` and travels unencrypted (HTTP), so this is for a network you trust.
- Without a key, requests must name the server by an IP address, `localhost`, its host name or `<host name>.local`; another name, such as one of your router's
  DNS: `-- --allowed-host NAME`. Web pages of other sites need a key or `-- --trusted-origin URL`.
- With the machine: `tools/server.sh autostart on`, then once `sudo loginctl enable-linger $USER`. Off: `autostart off`.
- Will it fit: `tools/server.sh plan flash 200k` while the card is free.
- Settings: `server/server.conf`, then `tools/server.sh restart`.

At 200K, Flash-Next has about 1,380 of 18,176 experts fewer on the card, so it writes somewhat slower. The card's cache is shared by all requests: one conversation of 200,000
tokens takes nearly all of it, the others wait in 8 GiB of RAM. For several conversations at once 72K is the better choice. Only the Qwen4 build understands pictures.

## 7. When it does not work

| What you see | What to do |
| --- | --- |
| `CUDA 13.3 not found` | `tools/get-cuda.sh` |
| no `<format>`, CMake older than 3.28 | `tools/get-gcc.sh` |
| the compiler is killed by the system | `NIBBLER_JOBS=4` |
| `The card is in use` | stop the program it lists |
| `NOTE: the server has room for ... tokens` | the context was cut to the cache: start through `tools/server.sh` or give `--kv-gib` |
| slower under long load | temperature: `nvidia-smi -q -d TEMPERATURE,PERFORMANCE`. The CMP 170HX is passive and needs a fan |
| the card is at 100 % and does not answer | save `sudo dmesg \| grep -iE 'NVRM\|Xid'`, then reboot |
