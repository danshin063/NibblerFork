# All options

Three groups: server flags, environment variables, script parameters. Short help: `nibbler --help`. How much memory each flag takes:
[memory.md](memory.md). What wins: the server flag, then the variable, then the default (exceptions are noted).

Marks: **Q** - the Qwen4 build only, **F** - the Flash-Next build only, no mark - both. Flash-Next does not use the 8-bit reading path,
`--copy-wide` or `--qsa-key16`: it accepts these flags, but they change nothing.

## `--small-kv 0|1` (F): memory for conversations or for experts

Flash-Next's experts do not all fit on the card, and reading the missing ones from RAM is the main delay when it writes. The conversation
cache (KV) takes the same card memory. This flag decides who gets it.

| | `--small-kv 1` (default) | `--small-kv 0` |
| --- | --- | --- |
| Cache on the card | 2 GiB, 75,776 tokens for all conversations together | 4 GiB, 151,808 tokens |
| Experts on the card | 776 more | as before |
| Speed (report 20261223-153741) | code 146.3, edits 220.0 tok/s (148.3 and 224.6 in report 20261223-155738) | code 139.1, edits 204.4 tok/s |
| Conversations moved out | into 8 GiB of pinned RAM, if there is enough; they return without being read again | dropped, unless `--host-cache-gib` is given |

The size grows with `--ctx`: 2 GiB up to 73,728 tokens, about 3.6 for 131,072, but never more than 4 GiB. **So a context longer than
151,808 tokens does not come by itself:** the server cuts it to the size of the cache. For 200K (204,800) give the size:
`--kv-gib 5.6 --host-cache-gib 8`; `tools/server.sh start flash 200k` does so. That is 3.6 GiB, or about 1,380 experts, less on the card than
at 72K. The gain in speed therefore exists only with a moderate `--ctx`; without `--ctx` it is 524,288, and the cache stays at 4 GiB.

`--small-kv 0` is worth it when:

- several long requests run at once, more than about 75,000 tokens in all (prompts and answers together). When the room ends and no idle
  conversation can be moved out, the server cuts off the newest answer;
- you often switch between many long conversations, and the spare room in RAM was not enabled;
- other programs need the RAM: the flag gives back 8 GiB of pinned memory.

It is not needed for one user, short requests or one long conversation. It has no effect with `--kv-gib N`, when all experts are on the card
(`--experts-card all`), and in the Qwen4 build, which does not have it. Neither value changes the quality of the answers.

The log at the start says what was chosen: `conversation cache: 2.00 GiB on the card ... 8 GiB of RAM behind it`; without this line the old size
is in use. The same as a variable: `NIBBLER_SMALL_KV=0`. In between: `--kv-gib 3 --host-cache-gib 8`.

## A context that grows: `--ctx-max`

`--ctx` is the context at the start. With `--ctx-max N`, a conversation that reaches its end doubles it: 8,192 → 16,384 → 32,768 → 65,536 →
131,072 → 262,144 tokens, without a restart and without reading anything again. `tools/server.sh start` does this by itself, from 8,192 to
262,144; other limits: `tools/server.sh start auto 16k --ctx-max 128k`, and `--fixed` for no growth. Flash-Next is made for 262,144 tokens at most;
Qwen4 may be given more (`start qwen4 --ctx-max 512k`).

- **When**: a prompt or an answer needs more than the context has, or conversations that run at the same time fill the cache.
- **Condition**: after the step at least 4 GiB of the RAM are free (`--ctx-ram-gib`). Otherwise the context stays: a longer prompt gets
  error 400 (`context_length_exceeded`), an answer ends with `length`.
- **Flash-Next**: up to 65,536 tokens a step moves nothing, the cache's 2 GiB hold them. For 131,072 and 262,144 the room comes from the experts on
  the card: about 1.5 and then 3.5 GiB. The least used ones move to RAM and the CPU computes them, so writing gets slower. At least half of the
  experts stay on the card.
- **Qwen4**: its cache is usually large enough already, so a step moves nothing.
- The context does not shrink again; a restart brings back the size of `--ctx`.
- `/health`: `context_window` is the size now, `max_context` what it could become with the RAM that is free. Each step is a line in the log.
- Not together with `--qsa-key16`.

`CHECK_LONG=1 tools/update.sh` or `tools/cmp170hx.sh longctx` tests it with a conversation that grows from 7K to 252K tokens;
`CHECK_LONG=crowd` is the short form: only four conversations at once that fill Flash-Next's cache together.
`CHECK_NEEDLES=1 tools/update.sh` or `tools/cmp170hx.sh needles` asks Nibbler and vLLM, on the same weights, for the same 90 codes in 100K, 200K
and 300K tokens (Flash-Next: 245K): it shows whether wrong answers come from the model or from the engine.

Measured on 31 December 2026, codes given back right:

| Model | Engine | 100K | 200K | longest | together |
|---|---|---|---|---|---|
| Qwen4-35B-A3B (longest 300K) | Nibbler | 30 of 30 | 28 of 30 | 28 of 30 | 86 of 90 |
| | vLLM | 30 of 30 | 28 of 30 | 27 of 30 | 85 of 90 |
| | llama.cpp | 30 of 30 | 28 of 30 | 29 of 30 | 87 of 90 |
| Qwen3.8-Flash-Next (longest 245K) | Nibbler | 29 of 30 | 25 of 30 | 23 of 30 | 77 of 90 |
| | vLLM | 30 of 30 | 25 of 30 | 24 of 30 | 79 of 90 |

All engines lose accuracy in very long texts in much the same way: a wrong answer is usually the code of another record. For exact lookups, keep
the text near 100K tokens or check the answers.

## Limits of an answer: `--max-time` and `--max-tokens`

An answer that reaches a limit ends there. The client gets everything written so far, and a code that names the limit:

```
"limit_error": {"code": "time_limit_exceeded", "message": "the answer was cut off at the request's time limit of 30 s", "limit": 30}
```

| `code` | What ended the answer | Set by the request | Set for the whole server |
| --- | --- | --- | --- |
| `time_limit_exceeded` | the time, in seconds from the request's arrival: the queue and the reading of the prompt count too | `"max_time": 30` | `--max-time 30` |
| `token_limit_exceeded` | the number of tokens, reasoning included | `"max_tokens": 500` (Responses: `max_output_tokens`) | `--max-tokens 500` |
| `context_length_exceeded` | the end of the context | | |

- The smaller limit counts. A request may ask for less than the server allows; when it asks for more, it gets the server's limit, not an error.
- All four routes know both: Chat Completions, Completions, Messages and Responses. In a stream the field is in the closing event: the
  last chunk with a `finish_reason`, `message_delta`, or `response.incomplete`.
- The HTTP status stays 200 and the usual field says "cut off" in its own words: `finish_reason: "length"`, `stop_reason: "max_tokens"`, or
  `status: "incomplete"`. With an error status, common client libraries drop the text and send the request again.
- Out of time while the model still reasons or reads: the answer's text is empty, the reasoning written so far is returned. A token limit
  keeps room for the answer (`--answer-room`), a time limit does not.
- The time is checked between the model's steps, so an answer may end a little later, most of all while a long prompt is read.
- With `start auto`, the time the router needs to change the model on the card is not counted.
- `/props` shows the server's limits (`nibbler.max_tokens`, `nibbler.max_time`; 0 is none).

## Server flags

| Flag | Default | What it does |
| --- | --- | --- |
| `--host ADDRESS`, `--port N` | 127.0.0.1, 8086 | where to listen; `0.0.0.0` is the whole network |
| `--alias NAME` | the model's name | the model's name in the API |
| `--api-key KEY` | none | ask for the key everywhere except `/health` |
| `--allowed-host NAME` | IPs and localhost | without a key: one more accepted Host name (`*`: any); may be repeated |
| `--trusted-origin URL` | none | without a key: a web page that may POST (`*`: any); may be repeated |
| `--models FOLDER` | `models` beside the program | the models folder |
| `--model-dir`, `--drafter-dir`, `--w4-file` | from `--models` | separate paths: weights; DFlash 2 drafter (Q); the `dense_w4` file (Q). `NIBBLER_W4_FILE` wins over the flag |
| `--ctx N` | 524288 | longest conversation, a multiple of 256 |
| `--ctx-max N` | off | let the context grow while the server runs, up to N tokens: [see below](#a-context-that-grows---ctx-max) |
| `--ctx-ram-gib G` | 4 | a step of that growth leaves so much RAM free |
| `--slots N` | 8 | requests served at once, 1-64 |
| `--kv-gib G` | 0 = automatic | size of the conversation cache on the card |
| `--small-kv 0\|1` (F) | 1 | see above |
| `--experts-card X` (F) | auto | experts on the card: `auto` - as many as fit, `all`, or a number of GiB |
| `--host-cache-gib N` | 0; 8 for F with the small cache | RAM for conversations moved out |
| `--snapshots N\|auto` | auto | points from which conversations resume; 0 - every turn is read again |
| `--snap-stride N` | 0 | also a point after every N tokens of a long prompt |
| `--prompt-chunk N` | 8192 | largest block when reading a prompt: 0, 64, 256, 1024, 4096, 8192, 16384, for F also 32768 |
| `--kv8` | off | 8-bit cache: twice the tokens, **lower accuracy**; for F only through the variable `NIBBLER_KV8=1` |
| `--copy-wide 0\|64\|128` (Q) | 128 on the CMP, else 0 | check up to 128 rows per round when the answer copies the prompt; same answers, +0.6 GiB |
| `--qsa-key16` (Q) | off | writes faster in very long conversations (from 128K); same answers |
| `--tables-gpu` (Q) | on by itself on a CMP with 56 GiB or more | the tables (20 GiB) in the card's memory |
| `--prompt-k8-min N` (Q) | 4096 | from which length a prompt takes the 8-bit path |
| `--prompt-r16`, `--prompt-hc2`, `--prompt-gdnc`, `--prompt-a16` (Q) | off | speed-ups of the 8-bit path that change numbers slightly; `hc2` needs `r16`, `a16` needs `--kv8` |
| `--prompt-k4x2`, `--no-prompt-k4x2` (Q) | on | the experts' form in the 8-bit path; always off on the CMP 170HX (no FP4) |
| `--no-vision` | pictures on where the module exists | no pictures and video |
| `--image-max-pixels N`, `--image-cache-mib N` | 4194304, 512 | largest picture; picture cache |
| `--no-image-fetch` | fetching on | do not download pictures by link |
| `--answer-room N` | -1 | tokens of the limit kept for the answer after reasoning; 0 - none |
| `--max-time S` | 0 = none | longest wait for a whole answer, in seconds: [see above](#limits-of-an-answer---max-time-and---max-tokens) |
| `--max-tokens N` | 0 = none | longest answer in tokens, reasoning included, whatever a request asks for |
| `--thinking-loop N` | 256 | so many equal tokens in a row end the reasoning; 0 - never |
| `--late-system-as-user` | off | treat late system messages as user messages |
| `--build-info TEXT` | its own line | the field `build_info` in `/props` |
| `--plan` | | count the memory and exit; the model is not loaded |
| `--help`, `-h` | | help |
| `--fake` | | a server without a model, to test clients |
| `--fake-speed T`, `--fake-read T`, `--fake-round N`, `--fake-reply N`, `--fake-think-control` | 150, 6500, 4, 200, off | for `--fake`: speed of writing and reading, tokens per round, answer length, end of reasoning inside the engine |

Without the `dense_w4` set there is no 8-bit reading path, so `--prompt-k8-min`, `-r16`, `-hc2`, `-gdnc` and `-a16` do nothing on the CMP 170HX in
normal use: there the server computes the weights as they are in the checkpoint.

## Environment variables

Written before the command: `NIBBLER_MTP=5 build/flash/bin/nibbler ...`.

### The same as a flag

`NIBBLER_EXPERTS_CARD`, `NIBBLER_SMALL_KV=0`, `NIBBLER_HOST_CACHE_GIB`, `NIBBLER_SNAPSHOTS`, `NIBBLER_SNAP_STRIDE`, `NIBBLER_COPY_WIDE`,
`NIBBLER_QSA_KEY16`, `NIBBLER_TABLES_GPU`, `NIBBLER_KV8`, `NIBBLER_PROMPT_K8_MIN`, `NIBBLER_PROMPT_R16`, `NIBBLER_PROMPT_HC2`, `NIBBLER_PROMPT_GDNC`,
`NIBBLER_PROMPT_A16`, `NIBBLER_PROMPT_K4X2`. `NIBBLER_PROMPT_CHUNK` (F) wins over the flag; 0 - read in windows of 32 rows.

### Flash-Next: speed and memory

| Variable | Default | What it does |
| --- | --- | --- |
| `NIBBLER_CPU_EXPERTS=auto\|0\|threads` | auto with AVX2 and 4 free cores | the CPU computes the experts in RAM; 0 - the card reads them over PCIe, and answers then repeat bit for bit |
| `NIBBLER_CPU_PCIE=%` | 0 | the share of them the card reads all the same |
| `NIBBLER_FLASH_DRAFTER=mtp\|dflash2` | dflash2 if its weights are there, else mtp | whose drafts; `tools/flash-next.sh drafter` fetches DFlash 2 (1.2 GB) into `<models>/dflash2-flash-next`, another folder: `--drafter-dir`. Setting `NIBBLER_MTP` selects MTP |
| `NIBBLER_MTP=0-7` | 7 | drafts per round, 0 - none |
| `NIBBLER_MTP_MANY=1-7` | 3 | the same while several requests are answered at once |
| `NIBBLER_DRAFT_HEAD4=0` | on | drafts through the full `lm_head`, without the compressed copy |
| `NIBBLER_CARD_RESERVE=GiB` | 1.2 | how much of the card stays free, 0.5-32 |
| `NIBBLER_EXPERT_MOVES=pairs[,rounds]` | 96 pairs | swapping experts between card and RAM, 0 - off |
| `NIBBLER_EXPERT_COUNTS=file\|0` | `nibbler-expert-counts.bin` in the model's folder | where the demand for experts is remembered; 0 - not at all |
| `NIBBLER_EXPERT_PREFETCH=places` | 256 | copying experts ahead while reading a prompt, 0 - off |
| `NIBBLER_EXP_TILE=0` .. `3` | 3 for blocks of 4096 rows or more, else 0 | reading a prompt: launch shape of the experts' kernel. 0 - 32 rows per unpacking of the weights, 3 - 64, 1 and 2 in between; same bits |
| `NIBBLER_EXPERT_PRE=0` | on | reading a prompt: do not copy the experts of the next block's first two layers during the present block; same answers |
| `NIBBLER_EXPERT_LEAST=rows` | 16 | from how many expected rows an expert is copied ahead |
| `NIBBLER_EXPERT_AHEAD=1` | off | swapping by the text being copied; gained nothing |
| `NIBBLER_HUGE_PAGES=1` | off | experts in RAM on 2 MiB pages; did not speed up writing |
| `NIBBLER_LEND=1` | off | keep expert copies in the prompt buffers; cost 16 % on code and 15 % on edits |
| `NIBBLER_PROD_TUNE=0` | on | do not tune the launch shapes of the attention products to this card at the start (tuning takes 1.6 s, same bits) |
| `NIBBLER_GDN_PARTS=0`, `1` | Qwen4 on, Flash-Next off | reading a prompt: a head of linear attention is divided among the card's blocks; same bits |
| `NIBBLER_HC_SUB=256`, `768` | 384 | reading a prompt, Qwen4 only: rows of hyper-connections computed at a time; same bits |
| `NIBBLER_HC_FEW=0` | on | the former six launches of the hyper-connection kernel; same bits |

### Drafts and sampling

| Variable | Default | What it does |
| --- | --- | --- |
| `NIBBLER_DRAFTS=off\|dflash\|lookup` | both kinds | which drafts are allowed: none, only the model's, only repeats from the text |
| `NIBBLER_COPY_ROWS=2-32` | no limit | largest round of an ordinary copy, for measuring |
| `NIBBLER_COPY_WATCH=0` | on | do not follow a copy in rounds that did not use it |
| `NIBBLER_SPEC=match\|rs` | rs in the server | `match`: the same seed repeats the text; `rs` is faster at temperatures above 0 |
| `NIBBLER_SPEC_Q=head`, `NIBBLER_SPEC_QT=x` (Q) | 0.8 of the request's | distribution and temperature of the drafts in `rs` |
| `NIBBLER_TREE=0\|1\|2` (Q) | 1 | a second candidate for the first draft: never, at temperatures above 0, always |
| `NIBBLER_DRAFT_VOCAB=N`, `NIBBLER_DRAFT_VOCAB_ORDER=file`, `NIBBLER_DRAFT_EXTRA=0` (Q) | 131072, its own list, on | the drafter's vocabulary: size, order, the prompt's words outside the list |
| `NIBBLER_DRAFT16=1` | off | DFlash 2 drafter in 16 bits |
| `NIBBLER_THINK_CONTROL=0` | on | the end of reasoning by a second pass |

### Precision of the weights: these change numbers

All of it is off by default on the CMP 170HX.

| Variable | What it does |
| --- | --- |
| `NIBBLER_STAGE2=groups` | compressed forms: `gdn hc head attn attn_q attn_k attn_v attn_o shared moe_y kv8 moe_a8 dense_a8 dense_w4`, separated by commas; F: only `gdn,attn,kv8` |
| `NIBBLER_STAGE=1\|2` | 1 - weights as in the checkpoint, 2 - all groups; read when `NIBBLER_STAGE2` is not set |
| `NIBBLER_HEAD_APPROX=0-480` (Q) | with the group `head`: words preselected by the compressed head, 128; 0 - the exact head |
| `NIBBLER_MOE_A8=gu\|full` (Q) | the form of `moe_a8` |
| `NIBBLER_W4_FILE`, `_W4_SHA256`, `_W4_SKIP`, `_W4_SEARCH` (Q) | the `dense_w4` file, its checksum, matrices to skip, search for the scale |
| `NIBBLER_PROMPT_K8=0` (Q) | the prompt in the same form as the answer |

### Logs and measurements

| Variable | What it does |
| --- | --- |
| `NIBBLER_ROUND_LOG=1` | what a round costs, by requests, drafts and rows (lines `rounds:`) |
| `NIBBLER_STAGE_TIMES=1` | a round and a prompt block by stages, for each size (lines `stages:`); the server is a little slower meanwhile |
| `NIBBLER_EXPERT_LOG=1` (F) | misses, swaps, time of a window between reads; lines `round kind:` - rounds by size: rows accepted, the CPU's work, whether missing experts were seen in the prompt or earlier in the answer |
| `NIBBLER_EXPERT_TRACE=file` (F) | every choice of experts, to tune the rules without a card |
| `NIBBLER_TRACE=file` | one line for every round of the engine |
| `NIBBLER_TRIM_STATS=file` (Q) | the experts of every row |
| `NIBBLER_DUMP_QSA=folder`, `NIBBLER_DUMP_H=file`, `NIBBLER_CUT_TAP=layer` (Q) | internal values for research |

### For development: another kernel form, or quality checks

They compare an old form with a new one or check accuracy, and are not set in normal use. Details are in the modules' READMEs.

- engine (`src/engine/README.md`): `NIBBLER_PART_LAYERS`, `NIBBLER_PART_FAR`, `NIBBLER_SCRATCH_SHARE`, `NIBBLER_DEAD_TAIL`, `NIBBLER_PLE_BRANCH`,
  `NIBBLER_PLE_RING`, `NIBBLER_GDN_GATE`, `NIBBLER_SCORE_FORM`;
- accuracy checks: `NIBBLER_GATE_NULL`, `NIBBLER_GATE_FAKEQ`, `NIBBLER_GATE_LAYERS`, `NIBBLER_GATE_DFAKE`, `NIBBLER_KV8_EMU`, `NIBBLER_W4_HESS`,
  `NIBBLER_W4_HESS_SET`;
- kernels: `NIBBLER_A8_OUT`, `NIBBLER_A8_GATE`, `NIBBLER_A8_GROUP`, `NIBBLER_A8_SHARED` (`src/kern/prod`), `NIBBLER_GDN_KSHARE`, `NIBBLER_GDNC_SPLIT`
  (`src/kern/gdn`), `NIBBLER_SEL8`, `NIBBLER_BOUND_FORM` (`src/kern/qsa`);
- paths for the tests: `NIBBLER_MODELS`, `NIBBLER_MODEL_DIR` (a release build does not read them; it has `--models`).

## Scripts

### Building (`build.sh`)

| Variable | What it does |
| --- | --- |
| `NIBBLER_MODEL=qwen4\|flash-next` | the model to build for |
| `NIBBLER_GPU` | the card to build for; normally found by itself |
| `NIBBLER_JOBS=N` | parallel compilers, by default one per CPU thread |
| `NIBBLER_SPLIT=N` | threads per large CUDA file, 1 - do not split |
| `NIBBLER_KEEP_GOING=1` | go on after an error |
| `NIBBLER_CMAKE_ARGS` | more CMake arguments |
| `NIBBLER_BUILD_ROOT`, `NIBBLER_GCC_DIR`, `NIBBLER_CXX`, `CUDA_DIR` | build folder, compilers |
| `NIBBLER_CUDA_INDEX` | where `tools/get-cuda.sh` takes the list of packages from |

### Checks on the machine with the card (`tools/cmp170hx.sh`, `tools/update.sh`)

`tools/update.sh [archive address] [--no-send] [--only-fetch]`: fetch the archive, run the checks, send the report; without sending; only unpack.

| Variable | Default | What it does |
| --- | --- | --- |
| `COMPARE_ONLY=flash\|qwen4` | both models | one model, the short check |
| `CHECK_FULL=1` | off | the full check, with `COMPARE_ONLY` too |
| `COMPARE_TEXTS=code,edit\|all` | `code,edit` in the short check | which texts are measured |
| `COMPARE_EXAM=0\|1` | 0 in the short check, 1 in the full one | HumanEval+ |
| `COMPARE_FULL=1` | off | measure again what is otherwise taken from `compare-known.json` |
| `COMPARE_LOSSY=1` | off | also Flash-Next's 8-bit forms |
| `COMPARE_CARD_STEPS=42.6,39.6` | none | Flash-Next with so many GiB of experts on the card |
| `CHECK_OLLAMA=1` | off | only Ollama, with its library's Q4_K_M models (157 GB, fetched into the models folder); `OLLAMA_BIN` names the program, `OLLAMA_EXAM=1` adds HumanEval+ for Flash-Next |
| `CHECK_REST=1` | off | Flash-Next on llama.cpp (a GGUF found in Strata's folder or the models folder, or `FLASH_GGUF`; its drafter `FLASH_MTP_GGUF`), the short tasks for Qwen4 on llama.cpp, and both models on Ollama from the same GGUF files (linked into its folder; for Qwen4 `tools/gguf_f16.py` first writes one with the same values in types Ollama accepts, about 62 GB). `REST_WHAT=ollama`: Ollama alone. `REST_WHAT=strata`: both models on the installed Strata, which fetches its own Qwen4 build for it (up to 50 GB; `STRATA_QWEN4`, default `Ultra`), and the short tasks on vLLM. `REST_WHAT=flash`: Flash-Next on llama.cpp from the weights Nibbler reads; `tools/get-vllm.sh gguf-flash` writes them as GGUF for it (136 GB on one or two drives). Otherwise: Downloads no models; `LLAMA_EXAM=1` adds HumanEval+ for Flash-Next |
| `CHECK_READING=1` | off | only the kernels of prompt reading and how fast both models read |
| `CHECK_FINAL=1` | off | the final run of both models, about an hour and a half: all tests, texts and lengths, HumanEval+, tasks with one answer (`tools/accuracy.py`), KL and perplexity, a 200K context, 10 minutes of load |
| `COMPARE_ANYWAY=1` | off | measure even if a kernel test failed |
| `FLASH_TESTS`, `QWEN4_TESTS` | `shapes dflash moe prod mtp head hc gdn heads`; `prod moe head draft` | kernel tests of the short check |
| `FLASH_LEAST` | 15 | values of `NIBBLER_EXPERT_LEAST` for the steps `flash-least-*` |
| `NIBBLER_NO_VLLM=1` | off | do not install or start vLLM |
| `NIBBLER_MODELS`, `NIBBLER_MODEL_DIR`, `NIBBLER_MODEL_ID` | from `settings.json` | models folder, weights, the model's name for the questions |
| `NIBBLER_LOGS` | `cmp-logs` | folder of the logs |
| `NIBBLER_SMI_GPU` | 0 | the card's number for `nvidia-smi` |
| `CHECK_WHY=1` | off | a short check: where the time of Qwen4 without drafts goes in Nibbler (by stage) and in vLLM (by kernel) |
| `STRATA_NVFP4=NVFP4-NVIDIA` | off | also Strata on the NVFP4 weights of Nibbler and vLLM; it downloads them (128 GB) itself, beforehand |
| `STRATA_BIN`, `STRATA_DATA`, `STRATA_MODEL` | `strata`, `/mnt/1tbm2ssd/strata`, `UD-Q5_K_XL` | where Strata is, and which model |

`FLASH_TEST_LIST` and `FLASH_TEST_BASE` only serve to test `tools/flash-next.sh` itself.

### The permanent server (`tools/server.sh`)

Both models, one at a time on the card; details in [build.md](build.md#6-the-permanent-server).

| Command | What it does |
| --- | --- |
| `build [qwen4\|flash]` | build, and put the program into `server/bin/` |
| `start ... N`, `start ... --ctx-min N` | context at the start, 8k unless given; N is tokens (`8192`) or `8k`, `16k` ... |
| `start ... --ctx-max N`, `start ... --fixed` | how far the context may grow (256k unless given; Qwen4 up to 512k, Flash-Next 256k), or not at all; `--grow-to` is the older name |
| `start ... --max-time S`, `start ... --max-tokens N` | limits of an answer; none unless given |
| `start ... --localhost`, `start ... --lan` | answer this machine only, or the whole network (unless given) |
| `start ... --api-key KEY`, `start ... --no-api-key` | ask for `Authorization: Bearer KEY`, or for no key (unless given); kept in `server/api-key` |
| `start qwen4\|flash [N] [--ctx-max N] [-- flags]` | start in the background and remember it; without arguments - the remembered one |
| `start auto [N] [--ctx-max N] [-- flags]` | both models at one address: a request's `model` picks ([build.md](build.md#6-the-permanent-server)) |
| `stop`, `restart`, `status`, `log` | stop, start again, state, log |
| `plan`, `print` | how much memory it will take; the command line |
| `autostart on\|off` | start with the machine (a systemd user service) |

Settings in `server/server.conf`: `MODEL`, `CTX`, `GROW`, `MAX_TIME`, `MAX_TOKENS`, `HOST` (`0.0.0.0` or `127.0.0.1`), `KEY` (`on` or `off`), `PORT` (8086), `SLOTS` (Qwen4 8, Flash 4), `MORE` (more flags), `ALIASES` (other model names for
`auto`), `MODELS`.

### The installed server

`installed/start-nibbler.sh` takes the same settings from `installed/settings.json`; which is which: [memory.md](memory.md). It runs Qwen4.
