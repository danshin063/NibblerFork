# Nibbler on the NVIDIA CMP 170HX: notes on the port

How to build and run: [build.md](build.md). All flags and variables: [options.md](options.md). What made it faster and what did not:
[optimizations.md](optimizations.md). This file explains how the port works and why.

**State on 26 December 2026.** Both models run on Nibbler itself. Flash-Next: code 177.0, edits 245.3 tok/s (Strata on the same weights 103.3 / 123.5, and 122.1 / 149.1 on its engine 0.1.97 of 31 December). Qwen4:
code 329.5, edits 809.1 (vLLM 329 / 375). Strata and vLLM read long texts faster.

The port starts from Nibbler 0.4.5 for Blackwell (sm_121a, Arm, memory shared by CPU and GPU) and targets the GA100 (sm_80, a discrete card, Linux x86-64).

## 1. The card

Measured with `tools/cmp170hx.sh gpu` and `placement` on a CMP 170HX with its 64 GB unlocked:

| | |
| --- | --- |
| SMs | 74 |
| FMA | 10.7 TFLOPS: not throttled (separate multiply and add: 5.4) |
| Tensor cores, f16 | 171 TFLOPS |
| Reading the card's memory | 1.31-1.38 TB/s |
| PCIe Gen2 x16 | 6.3-6.7 GB/s |
| Memory test | 62 GiB written and read back without an error |
| One expert from RAM over PCIe | +0.448 ms |
| KV of 131,072 tokens | 0.33 ms from the card, 40.8 ms from RAM |

What to look for in `cmp-logs/gpucheck.log`:

- `THROTTLED`: the limit on FMA is in place. The kernels use FMA everywhere and would be several times slower.
- `PCIe host -> card`: the real speed of the bus; about 3.2 GB/s for x16 Gen1, about 25 for Gen4.
- `FAIL memory`: broken or wrongly addressed memory. Further tests make no sense: the model's errors would be random.

## 2. What was changed

| Before (Blackwell) | Now (GA100) | Price |
| --- | --- | --- |
| FP4/FP8 tensor products for the experts (`moe_a8`, `k4x2`) | the same model in its f16 form, which the project had | slower; accuracy not lower |
| E2M1/E4M3 conversions in hardware | `src/gpu/softfp.h` | a few integer operations |
| programmatic dependent launch | kernels run strictly one after the other | pauses between kernels |
| clusters: linear attention, the drafter's top-k, staged products | a kernel of its own for the history; exchange through the card's memory; an ordinary loop | more launches and reads |
| TMA and mbarrier: hyper-connections, attention bounds | `cp.async`; a form with one barrier per block | less overlap of loads |
| 48 SMs written into the code | the number is read from the card | - |
| memory shared by CPU and GPU | a discrete card, the tables in its memory | - |
| NEON, Arm SHA2 | GCC's vector extensions, plain C++ | - |

The list of replacements for authors of kernels: `src/gpu/sm80.cuh`.

On a discrete card `cudaMemcpy` from ordinary memory and `cudaMemset` return before the data is in place, and the server's streams do not wait for them. Such
calls need `cudaDeviceSynchronize()` after them.

## 3. One card, one build

The sources are shared; a program holds the code of one card only (`#if FP4_SM80`) and the sizes of one model (`src/model/dims.h`).

| `NIBBLER_GPU` | Card | Code | CUDA |
| --- | --- | --- | --- |
| `cmp170hx` (default on x86-64) | CMP 170HX | sm_80 | 13.3 |
| `spark` (default on aarch64) | RTX Spark, DGX Spark, N1X | sm_121a | 13.5 |

The `spark` branch was byte for byte the original 0.4.5 in the files with conditions when they were merged; it has not been built or run on a Spark since. Use the
[original project](https://github.com/HelgeMagnusKeck/Nibbler) there.

## 4. Tools and the driver

**Do not add NVIDIA's CUDA apt repository and do not run the CUDA `.run` installer.** Both bring drivers of their own, and an ordinary `apt upgrade` could then replace
yours. `tools/get-gcc.sh` and `tools/get-cuda.sh` put everything into `toolchain/`, without root. Debian 12's own GCC 12 has no `<format>` and its CMake 3.25 is
too old; do not take `g++-14` from Debian 13, since apt would upgrade the system's glibc with it.

If the driver came as packages, `apt-mark hold` protects it from a later upgrade. `cmp170hx.sh` remembers the driver's version and warns when it changes.

## 5. Tests

| Command | What it does |
| --- | --- |
| `tools/cmp170hx.sh host`, `gpu`, `mem` | without the card; the card without models; all of its memory |
| `tools/cmp170hx.sh kernels` | every kernel family of Qwen4 against references (RadixArk's checkpoint) |
| `tools/cmp170hx.sh flash` | Flash-Next's kernels against formulas computed on the CPU, random weights |
| `tools/cmp170hx.sh stress [minutes]` | pictures, video, eight requests at once, records of up to 190,000 tokens, then mixed load |
| `tools/cmp170hx.sh compare` | the same requests to one server after the other (`tools/compare.py`) |
| `tools/cmp170hx.sh ollama` | the same requests to Ollama with its library's models |
| `tools/cmp170hx.sh kl` | what the optional savings on weights cost in accuracy, and perplexity beside llama.cpp |
| `tools/cmp170hx.sh report` | packs the logs; user, host and home folder names are replaced |

`stress` stops at 85 °C on the card or 95 °C in its memory. If a kernel hangs (step `STOPPED`, the card at 100 %), save `sudo dmesg | grep -iE 'NVRM|Xid'`, then reboot.

## 6. How the engines are compared

- **One card, one server at a time, the same requests**, timed at the client from the same stream of events.
- **Qwen4**: llama.cpp, vLLM and Nibbler run the same NVFP4 checkpoint. For llama.cpp it is converted to GGUF by its own converter, values unchanged. Each runs
  with the DFlash 2 drafter.
- **Flash-Next**: vLLM, Strata and Nibbler run NVIDIA's NVFP4 weights. The model does not fit on the card: vLLM reads the missing experts over PCIe and had no drafts.
- **vLLM** has no NVFP4 arithmetic for this card; it runs 4-bit weights with 16-bit activations (Marlin). A pinned nightly build of 0.36 was used, since 0.35 did not
  know Qwen4.
- **Ollama** (`tools/cmp170hx.sh ollama`) runs the Q4_K_M models of its own library: other weights than the rest. With `CHECK_REST=1 tools/cmp170hx.sh check` it runs the same GGUF files as llama.cpp instead; the numbers in the README were measured that way.
- **HumanEval+** (`tools/humaneval.py`, 164 tasks): the model's code runs only inside a bubblewrap sandbox, without network and the user's files.

vLLM needed two things to start: FlashInfer compiles kernels at the start and lacked `curand.h`, and what GCC 14 had built needed a newer libstdc++ than Debian 12's;
the scripts supply both.

## 7. Flash-Next: where the weights are

`nvidia/Qwen3.8-Flash-Next-NVFP4` is loaded as it is. Of 24,576 experts, 18,176 are on the card at 72K of context; the others stay in pinned RAM, and so does
the n-gram table (51 GB), of which a token reads only a few rows. `src/engine/expertplan.*` decides by the card's free memory. If all experts fit, the placement is fixed.

`src/engine/expertmove.*` swaps experts while the server runs: decaying counts of use, up to 96 pairs per swap, only when the gain is clear. The kernel writes the chosen
experts into shared memory; copies go into spare blocks on two streams, and addresses change once a copy is there. The counts are kept in
`nibbler-expert-counts.bin` in the model's folder, so the next start puts the busiest experts on the card at once. After a change of subject the first answers are slower.

## 8. Flash-Next: experts on the CPU

`src/kern/cpu`, `kern::MoeMail` in `moe.h`; for windows of up to 32 rows. After the choice of experts, the card's kernel takes those that are not on the card off
its list and writes tasks and rows into pinned memory. The card computes its experts, the CPU the others where they lie, without a second copy, and the sum
waits for both. AVX-512, AVX2 or plain code is chosen at the start. The order of additions differs, so answers are close but not bit for bit the same, and they depend on which
experts are on the card at that moment.

The CPU reads weights at 30-36 GB/s; nine threads just reading that memory reach 40.5 GB/s, so little is left. 18 threads are slower than 9.

## 9. Flash-Next: reading prompts

Prompts are read in blocks of up to 8192 tokens. A block gives the same bits as windows of 32 rows, but an expert from RAM crosses PCIe far fewer times. While one layer is
computed, the engine copies the experts that the next layers will most likely choose, each once per block, through a ring of 256 places (`StageRing`). A wrong guess costs time, not
accuracy. The experts of the next block's first two layers are copied during the last layers of the present one.

## 10. Drafts

- **DFlash 2** (`incoai/Qwen3.8-Flash-Next-DFlash2`, 1.2 GB, Apache 2.0) is the default once `tools/flash-next.sh drafter` has fetched it.
- **MTP**, a layer in NVIDIA's own weights, is used otherwise. Its 512 experts are converted from FP8 to NVFP4 at the first start and kept in `nibbler-mtp-experts.bin` (1.4 GB).
- **Copies** from the prompt or the answer itself.

The main model checks every drafted token. The drafter's head is a compressed NVFP4 copy that preselects 16 words; the full matrix decides between them.

## 11. What the Flash-Next build does not have

Pictures and video; the 4-bit forms of the dense weights; wide copy rounds; conversations on the SSD (`src/engine/ctxstore.*` exists and is tested, but is not connected to the
conversation cache). The 8-bit forms of dense layers and KV cells work, but are off: speed is not to be bought with accuracy.

## 12. NVFP4 without FP4 instructions

sm_80 has no FP4 instructions. The 4-bit codes serve directly as the selector of a byte permutation, four weights at a time, and the E4M3 scales are converted by a shift and an
exact multiplication by 256 (`ptx::weights8`, `ptx::scales4`). The gate+up kernel went from 2784 to 1424 instructions with the same bits. A trap for others: the intrinsic
`__byte_perm` clears bit 3 of the selector, and the weights lose their sign; `prmt.b32` itself is needed.

## 13. Ideas not tried

The gains are estimates from the stages of a round, not measurements.

| Idea | Code | Edits |
| --- | --- | --- |
| choosing the number of MTP drafts during an answer | 3-6 % | 0-2 % |
| faster arithmetic and hand-over of tasks for the experts on the CPU | 2-5 % | 2-5 % |
| hyper-connections in one launch for 9-32 rows too | 0-1 % | 3-4 % |
| round sizes 12 and 24 between 8, 16 and 32 | 1-2 % | 3-5 % |
| a new conversation's experts on the card before the first token | 2-4 % | 2-4 % |
| handing the CPU its experts earlier, right after the choice | 2-4 % | 2-3 % |

## 14. Another way to run Flash-Next: llama.cpp

`tools/flash-next.sh engine`, `model` and `start` build llama.cpp and llama-swap and run a GGUF of the model. This was the first way, before Nibbler itself could run it, and it is
no longer needed.
