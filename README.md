<h1><img src="docs/readme/mark.svg" height="26" alt=""> NibblerFork: Nibbler for the CMP 170HX</h1>

**Two large 4-bit models at full speed on one mining card.**

NibblerFork is a fork of [Nibbler](https://github.com/HelgeMagnusKeck/Nibbler), the open-source inference server by Helge Keck. It brings Nibbler from NVIDIA's Blackwell chips to the
**NVIDIA CMP 170HX** (64 GB) and adds a second model that is larger than the card's memory:

| Model | What it is | On the card |
| --- | --- | --- |
| **Qwen3.8-Flash-Next** (NVFP4, 133 GB) | new in this fork | the most used experts; the CPU computes the rest from RAM |
| **Qwen4-35B-A3B** (NVFP4, 45 GB) | Nibbler's own model | all of it |

- One C++/CUDA program per model; no Python and no CUDA libraries at run time.
- OpenAI and Anthropic APIs, contexts of 72K and 200K tokens.
- Both models at one address: a small router loads the one a request names.
- The weights are used as published. Nothing is quantized further for speed.

> [!IMPORTANT]
> **`nvidia-smi` must show 65536 MiB.** The CMP 170HX is sold as an 8 GB card, and with 8 GB neither model fits.
> Everything here was built for and measured on a card with its 64 GB unlocked. Unlocking is not covered by this project.

[Speed](#speed) · [Accuracy](#accuracy) · [Install and run](#install-and-run) · [Good to know](#good-to-know) · [Documentation](#documentation) · [Licence](#licence)

## Speed

Tokens per second, more is better; the best value of a row on the CMP 170HX is bold. All engines ran on the same card with the same requests, timed at the client; only the numbers of the original Nibbler come from its author's own computer.

### Qwen3.8-Flash-Next

| | NibblerFork | Original Nibbler | Strata | vLLM | llama.cpp ² | Ollama |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Writing new code | **177.0** | N/A | 122.1 | 10.9 | 40.7 | not measured |
| Editing a file | **245.3** | N/A | 149.1 | 10.8 | 37.2 | not measured |
| Prose | **110.5** | N/A | 94.1 | 10.8 | 42.4 | not measured |
| Russian text | **86.4** | N/A | 76.1 | 10.9 | 43.1 | not measured |
| Four requests at once | **199.2** | N/A | 131.9 | 12.6 | 72.8 | not measured |
| Reading a prompt of 62-64K tokens | 2760 | N/A | 2712-**2976** | 345 | 1110 | not measured |
| Start, seconds (less is better) | 82 | N/A | 80 | 365 | **65** | not measured |

### Qwen4-35B-A3B

| | NibblerFork | Original Nibbler, on RTX Spark ¹ | Strata, other weights ³ | vLLM | llama.cpp | Ollama |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Writing new code | **329.5** | 217-264 | 198.4 | 329.2 | 123.9 | 88.0 |
| Editing a file | **809.1** | 526-629 | 247.0 | 375.0 | 261.1 | 93.6 |
| Prose | **195.0** | 186 | 132.7 | 168.2 | 69.1 | 65.8 |
| Russian text | **152.4** | not published | 117.5 | 139.3 | 59.5 | 65.4 |
| Four requests at once | 516.1 | 436-466 | 152.1 | **576.3** | 161.4 | 142.1 |
| Reading a prompt of 32K tokens | 6795 | 15698 | 6074 | **9735** | 3434 | 2216 |
| Start, seconds (less is better) | 21 | not published | not measured | 139 | **10** | 124 |

¹ **Another computer and other tests: a guide, not a race.** The [original Nibbler](https://github.com/HelgeMagnusKeck/Nibbler) by Helge Keck is built for the RTX Spark and DGX Spark
and does not run on a CMP 170HX. Its numbers are the author's, from the [benchmarks of its Qwen4 kernel](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-Nvidia-Qwen4-35B-A3B/blob/main/BENCHMARKS.md)
(read on 30 December 2026): a laptop with the RTX Spark, tests of its own at temperature 1.0, the server's own timings. A range covers several tests of a kind (prose: the mean of six).
N/A: the original has no published data for Qwen3.8-Flash-Next; support for this model was added in this fork.

² **The fastest of six ways to run llama.cpp here.** It keeps the busiest experts in its cache on the card and copies the missing ones over PCIe. Letting the CPU compute 50, 85 or 95 % of the missing ones
was 3-9 % slower on code and edits (four requests at once: 67-69 tok/s against 58 in the same short test, 73 in the full run shown). Its MTP drafts were slower too (33.0 on code, 30.7 on edits),
and so was keeping part of the experts in RAM for good (32.8 and 32.7, but a start in 24 s).

³ **Strata has no NVFP4 build of Qwen4-35B-A3B.** It ran its own "Ultra" weights, so this column compares other files, not the engines alone. With DFlash 2 it answers one request at a time.

<img src="docs/readme/flash.en.svg" width="100%" alt="Qwen3.8-Flash-Next, tok/s: the first table as a bar chart">
<img src="docs/readme/qwen4.en.svg" width="100%" alt="Qwen4-35B-A3B, tok/s: the second table as a bar chart">

**How to read this**

- On new code, NibblerFork and vLLM are level on Qwen4. Runs differ by 3-4 %.
- All engines measured on this card used the same NVFP4 weights, except Strata on Qwen4; llama.cpp and Ollama ran them converted to GGUF, values unchanged (for Ollama the n-gram table was widened from 8 to 16 bits, which `tools/gguf_f16.py` does without loss).
- On Qwen4 all of them used the DFlash 2 drafter, except Ollama: this version drafted with the model's own MTP head, and ran with its default settings. On Flash-Next vLLM ran without drafts and read the experts that do not fit over PCIe, which holds it back.
- Strata ran Flash-Next on its engine 0.1.97. The numbers shown here before, from engine 0.1.73, were lower: 103.3 on code and 123.5 on edits. Its context was set to 128K, NibblerFork's to 72K.
- Strata's two numbers for reading 64K tokens are from engine 0.1.97 (2712) and 0.1.73 (2976). In both runs the card was hot and its power limit was lowered for part of the time, so the difference may not come from the engine.
- Measured 21-31 December 2026: vLLM and llama.cpp on the 21st (llama.cpp with Flash-Next on the 31st), Strata on the 31st, NibblerFork on the 24th (Qwen4) and the 26th (Flash-Next, and reading for both), Ollama 0.40.23 on the 30th. vLLM was a nightly build of 0.36.
- Machine: one CMP 170HX (64 GB, 250 W), Core i9-7900X, 128 GB of DDR4 at 2400 MT/s (2600 since the 26th), Debian 12, driver 610.43.03.
- "Not measured" means just that. `CHECK_REST=1 tools/cmp170hx.sh check` measures what is missing where there is room for the weights. Strata's first start with Qwen4 included the download, so it has no time here.
- Ollama's start was timed once, on the first load of the model.

## Accuracy

| Test | Model | NibblerFork | Strata | vLLM | llama.cpp | Ollama |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HumanEval+, tasks solved of 164 | Qwen4-35B-A3B | 146-147 | 148 | 150-152 | 145-146 | 147 |
| HumanEval+, tasks solved of 164 | Qwen3.8-Flash-Next | 155-157 | 156 | - | - | - |
| Perplexity on source code, lower is better | Qwen4-35B-A3B | 1.950 | - | - | 1.947 | - |
| Arithmetic, right of 40 | both | 40 and 40 | 40 and 40 | 40 (Qwen4) | 40 and 40 | 40 (Qwen4) |
| Facts, right of 24 | both | 24 and 24 | 24 and 24 | 24 (Qwen4) | 24 and 24 | 24 (Qwen4) |
| Codes looked up in records, right of 8 | both | 8 and 8 | 8 and 8 | 8 (Qwen4) | 8 and 8 | 8 (Qwen4) |
| Exact edit of a file, right of 8 | Qwen4 and Flash-Next | 7 and 6 | 7 and 5 | 6 (Qwen4) | 5 and 6 | 6 (Qwen4) |

- A dash: not measured. A range: the lowest and highest of several runs.
- Differences of a few HumanEval+ tasks, or of one or two of eight edits, between engines are within chance.
- In texts of up to 64K tokens every engine measured here found all hidden codes; NibblerFork also at 190K, with both models.
- llama.cpp has no HumanEval+ result with Flash-Next: the one run, with MTP drafts, ran out of card memory after 52 minutes, before the last tasks.
- Drafts do not decide an answer: the main model checks every token.
- HumanEval+ runs with `tools/humaneval.py`, the small tasks with `tools/accuracy.py`, perplexity with `tools/kl.py`.

## Install and run

**You need:** a CMP 170HX that shows 64 GB, an x86-64 Linux (tested: Debian 12), an NVIDIA driver with CUDA 13.3 (tested: **610.43.03**), 20 GB of disk for the tools, and

| | RAM | Disk for the model |
| --- | --- | --- |
| Qwen4-35B-A3B | 32 GB | 45 GB |
| Qwen3.8-Flash-Next | 128 GB, a CPU with AVX2 (better AVX-512) | 134 GB, and the Qwen4 folder for its tokenizer |

**1. Check the card**

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
```

**2. Get the source and the compilers.** They go into the project folder; your driver and system compilers stay as they are.

```bash
sudo apt-get install --no-upgrade git curl python3 binutils pciutils ca-certificates
git clone --depth 1 --branch cmp170hx https://github.com/danshin063/NibblerFork.git
cd NibblerFork
tools/get-gcc.sh
tools/get-cuda.sh
```

**3. Build** (a few minutes)

```bash
tools/server.sh build
```

**4. Fetch the models** (checked by SHA-256; run it again after an interruption)

```bash
export NIBBLER_MODELS=$HOME/models && mkdir -p "$NIBBLER_MODELS"
# Qwen4
tools/release/build-release.sh && tools/release/package.sh --no-smoke
(cd build/release/Nibbler-*-linux-x86_64 && ./install.sh --checkpoint radixark --no-autostart --models-dir "$NIBBLER_MODELS")
# Flash-Next
tools/flash-next.sh model nvfp4 && tools/flash-next.sh drafter
```

**5. Start**

```bash
tools/server.sh start auto          # both models: each request picks one
tools/server.sh status
```

| Command | What it does |
| --- | --- |
| `start qwen4`, `start flash` | one model only |
| `start auto 16k --ctx-max 128k` | other limits for the context, which grows from 8k to 256k unless given |
| `start auto --max-time 120 --max-tokens 4096` | limits for an answer: what was written so far comes back with an error code |
| `start auto --localhost` | for this machine only; unless given, the whole network can use the server |
| `start auto --api-key mySecretKey` | ask for a key, `Authorization: Bearer mySecretKey`; unless given, none is asked for |
| `stop`, `restart`, `status`, `log` | stop, start again, state, log |
| `autostart on` | start with the machine |

**6. Ask**

```bash
curl http://127.0.0.1:8086/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Write quicksort in Python."}]}'
```

Any OpenAI-compatible program works with the address `http://127.0.0.1:8086/v1`. The models are `qwen4-35b-a3b-nibbler` and `qwen3.8-flash-next-nibbler`, in short `qwen4` and `flash`.
One model is on the card at a time: with `auto`, changing to the other takes 20 to 90 seconds, and the request waits. Set the timeout of your program accordingly.

All steps in detail, tests and troubleshooting: **[docs/build.md](docs/build.md)**.

## Good to know

- Changing the model took 84 s to Flash-Next and 31 s back to Qwen4, from the request to the whole short answer (one run each, 30 December 2026). The router has not been through a long run yet.
- The CMP 170HX is passively cooled: give it a fan. During the measurements it drew 148-193 W on average.
- Two identical requests to Flash-Next may differ in wording, because the CPU's share of the sums rounds differently. `NIBBLER_CPU_EXPERTS=0` makes answers repeatable, at less speed.
- With 200K of context Flash-Next has fewer experts on the card: new code 160 instead of 163 tok/s, edits 185 instead of 243 (same day, RAM at 2400).
- Pictures and video: Qwen4 only.
- This fork is based on Nibbler 0.4.5; later changes of the original are not in it. For other cards use the [original](https://github.com/HelgeMagnusKeck/Nibbler).
- The tests' reference data (300 MB) is not in this branch; `tools/get-test-data.sh` fetches it.

## Documentation

| | |
| --- | --- |
| [docs/build.md](docs/build.md) | building, models, tests, the server, troubleshooting |
| [docs/options.md](docs/options.md) | every flag, variable and script parameter |
| [docs/optimizations.md](docs/optimizations.md) | what made it faster and what did not, with numbers |
| [docs/cmp170hx.md](docs/cmp170hx.md) | how the port works |
| [slides/](slides/NibblerFork-CMP170HX.pptx) | the presentation (PowerPoint) |
| [README.upstream.md](README.upstream.md) | the README of Nibbler 0.4.5; it describes the original, not this fork |

## Licence

[MIT](LICENSE). Copyright © 2026 Helge Keck, author of [Nibbler](https://github.com/HelgeMagnusKeck/Nibbler), on whose engine, kernels and server this fork is built. Copyright © 2026 Vadim Danshin for the
fork's changes: the port to the CMP 170HX and Flash-Next.

Other people's work, and the licences of the models, which are downloaded and not included: [THIRD-PARTY-NOTICES.md](installer/THIRD-PARTY-NOTICES.md).
This is not a product of NVIDIA or of the Qwen team.
