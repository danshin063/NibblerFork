# Optimizations on the CMP 170HX: what worked and what did not

Speed in tok/s, code / edits. The numbers come from the test machine's reports (named by their time); background in [cmp170hx.md](cmp170hx.md),
parameters in [options.md](options.md). Runs differ by a few percent (one build with 5 drafts: 133.0 / 208.8 and 137.5 / 202.1), so a difference
of up to about 3 % proves nothing.

**Work on writing speed ended on 23 December 2026.** Going on would have meant fitting the set of experts on the card to the test's texts, not
making the engine faster. On 26 December 2026 only prompt reading was made faster, with the same bits. Of what was tried:

| | Worked | No gain | Rejected for accuracy |
| --- | ---: | ---: | ---: |
| Flash-Next | 21 | 21 | 2 |
| Qwen4 | 10 | 1 | - |

What gave Flash-Next the most: keeping the busiest experts on the card and updating that set (code x4.5), computing the others on the CPU instead of
reading them over PCIe (edits x2.3), DFlash 2 drafts (code +14 %), fast NVFP4 unpacking (edits +15 %). The lesson: what removed reads from RAM or
kernel launches won; spare copies and more frequent swaps did not pay for themselves.

## Flash-Next: the result

| | Code | Edits |
| --- | ---: | ---: |
| Strata, the same NVFP4 weights (20261226-182340) | 103.3 | 123.5 |
| Strata, UD-Q5_K_XL weights | 87.2 | 93.3 |
| vLLM | 10.8 | 10.8 |
| Nibbler, first version | 9.0 | 19.7 |
| Nibbler (20261223-224849, RAM at 2400) | 174.3 | 246.6 |
| Nibbler, final (20261226-182340, RAM at 2600) | **177.0** (+71 % on Strata) | **245.3** (+99 %) |

Against Strata on the same NVIDIA NVFP4 weights, one run (20261226-182340):

| | Strata | Nibbler | Difference |
| --- | ---: | ---: | ---: |
| prose, tok/s | 79.7 | 110.5 | +39 % |
| Russian, tok/s | 70.8 | 86.4 | +22 % |
| four requests at once, tok/s | 102.1 | 199.2 | +95 % |
| reading 2.6K tokens, tok/s | 814 | 865 | +6 % |
| reading 62-64K tokens, tok/s | 2976 | 2377 | -20 % |
| the same after the work on reading (20261226-221826, Strata not measured again) | 2976 | 2760 | -7 % |
| HumanEval+, of 164 | 156 | 155 | within chance |

Strata measured again on its engine 0.1.97 (20261231-010051), the same weights: code 122.1, edits 149.1, prose 94.1, Russian 76.1, four at once 131.9,
reading 64K 2712 (partly at 145 W), HumanEval+ 156. Against that Nibbler is ahead by 45 % on code and 65 % on edits.

The expert counts saved from earlier runs of the same texts give no advantage: without them (`N no counts`) 180.5 / 259.5. One thing was unequal:
Strata's context of 128K against 72K. vLLM ran without drafts.

## Flash-Next: worked

All of it is on by default.

| Optimization | Before | After | Report |
| --- | --- | --- | --- |
| swapping experts between card and RAM by demand, counts kept between starts | 9.0 / 19.7 | 40.9 / 69.5 | 20261223-015929 |
| reading prompts in blocks of up to 8192, not windows of 32 (32K tokens) | 350 | 1351 | -034435 |
| copying experts ahead while reading (32K) | 1351 | 1968 | -042907 |
| copy threshold of 6 rows, not 1.5 (21,400 tokens) | 1886 | 2033 | -051716 |
| hyper-connections in one launch for up to 8 rows, same bits | 72.7 us | 29.5 us | -051716 |
| MTP drafts (3 per round) | 46.6 / 61.4 | 68.7 / 62.5 | -064643 |
| the CPU computes the experts in RAM | 68.8 / 62.6 | 102.0 / 140.9 | -120233 |
| card reserve of 1.2 GiB, not 3: 694 more experts | 101.6 / 143.2 | 105.8 / 155.9 | -122706 |
| prefetching the CPU's cache lines: 20 -> 30-34 GB/s | 105.8 / 155.9 | 111.4 / 183.9 | -132830 |
| new NVFP4 unpacking: a layer of experts on 8 rows 514 -> 327 us | 111.4 / 183.9 | 120.5 / 210.8 | -140414 |
| compressed drafter head: 978 -> 463 us, the full one checks the answer | 121.4 / 196.6 | 126.7 / 199.7 | -150501 |
| 5 drafts, not 3 (after the head was compressed) | 126.7 / 199.7 | 133.0 / 208.8 | -150501 |
| 7 drafts, not 5 | 137.5 / 202.1 | 141.8 / 206.9 | -152016 |
| 3 drafts with several requests and a table of round costs of its own (four at once) | 162.7 | 184.3 | -153741 |
| conversation cache of 2 GiB, not 4: 776 more experts | 139.1 / 204.4 | 146.3 / 220.0 | -153741 |
| conversations moved out to RAM: returning to a text of 62K tokens | read again, ~27 s | first token after 0.91 s | -155738 |
| DFlash 2 drafts instead of MTP, now the default (`NIBBLER_FLASH_DRAFTER`) | 144.6 / 225.9 | 164.3 / 231.8 | -183005 |
| launch shapes of the attention products tuned to the card, same bits (`NIBBLER_PROD_TUNE`); a round of 8 rows is 0.7-1.1 ms shorter | 167.7 / 245.0 | 174.3 / 246.6 | -224849 |
| copy threshold of 16 rows, not 6: reading 64K tokens (`NIBBLER_EXPERT_LEAST`) | 2377 | 2531 | 20261226-200800 |
| the experts' kernel when reading: 64 rows per unpacking of the weights, not 32, same bits; reading 64K (`NIBBLER_EXP_TILE`) | 2672 | 2760 | 20261226-221826 |
| the experts of the next block's first two layers are copied during the present block: reading 64K (`NIBBLER_EXPERT_PRE`) | 2588 | 2652 | 20261226-211059 |

Computing on the CPU changes the last bits of the sums: two identical requests may differ. The weights and their precision are the same.
`NIBBLER_CPU_EXPERTS=0` brings repeatability back, and the former speed. HumanEval+ (20261223-120233): 156 of 164 when the card computes everything; also
156 with the CPU and 8-bit layers. The present combination (CPU, DFlash 2, uncompressed weights): 157 (20261224-005325) and 155 (20261226-182340).

## Flash-Next: did not work

| Idea | What came of it | Report | Now |
| --- | --- | --- | --- |
| expert copies in idle prompt buffers | 148.3 / 224.6 -> 124.5 / 190.6; a copy does not pay before the next prompt | -155738 | off |
| swapping by the experts of the text being copied | edits 62.6 -> 60.0; a copy repeats only 21-24 % of the choices | -073750 | off |
| one block for both of two twin layers | the weights differ: ~1 % of the bytes agree | checked on the machine | not done |
| 64 pairs every 2 rounds, not 96 every 4 | 101.6 / 143.2 -> 100.8 / 136.3 | -122706 | no |
| part of the missing experts over PCIe | first 99.1 / 161.4 against 101.6 / 143.2, after the CPU got faster 111.3 / 181.3 against 111.4 / 183.9 | -122706, -132830 | 0 % |
| 18 CPU threads, not 9 | slower | -132830 | 9 |
| prompt blocks of 32K | reading +17-18 %, writing 11-28 % slower | -104147 | 8192 |
| 5 MTP drafts before the head was compressed | 1-8 % slower than three | -104147 | worked later |
| 4 drafts | 133.1 / 177.1: one edit ran at 140 | -150501 | 7 |
| following copies in rounds without a copy | 137.5 / 202.1 against 139.3 / 201.4: no difference | -152016 | on, as a safeguard |
| the dense layers in NVFP4 | a block of 4096 rows takes 647 ms, not 287 | `flash-formats` | not connected |
| 32 pairs per swap, not 96 | 142.2 / 220.0 and 140.2 / 226.8: within the spread | -161351 | 96 |
| 160 and 256 pairs per swap, not 96 | 171.7 / 234.9 -> 166.3 / 239.3 and 165.2 / 235.4: within the spread | -215626 | 96 |
| copies of 16 rows at most (a round of 46-57 ms, not 107) | edits 219.2 -> 206.5 | -164509 | up to 32 |
| prompt block of 4096: ~305 more experts | 146.5 / 219.2 -> 148.6 / 221.8, but reading 62K 2338 -> 1600 | -164509 | 8192; there is a flag |
| experts in RAM on 2 MiB pages | 145.5 / 218.9 against 148.4 / 218.6 on 4 KiB; weights read at 30.5 and 30.2 GB/s | -165952 | off |
| DFlash 2 drafter in 16 bits, not NVFP4 | 166.5 / 235.6 -> 161.3 / 227.1; as many accepted, a round 1.5 ms longer | -175750 | NVFP4 |
| prompt block of 16384 | reading 64K 2531 -> 2838, but 8K 2525 -> 2287 and edits 252 -> 237 | 20261226-200800 | 8192; there is a flag |
| a block's hyper-connections in parts, to stay in the card's cache | 4096 rows: whole 2028 us, by 1024 rows 2766, by 512 4234, by 256 6937; reading 64K 2659 -> 2411 | 20261226-213942 | removed |
| linear attention: a head divided among the card's blocks | 4096 rows: 4553 -> 5985 us | 20261226-213942 | off |
| RAM faster than 2400 MT/s, at first | unstable then; a later run at 2600 was stable | | 2400-2600 |

Rejected because they change accuracy: 8-bit KV (68.6 / 62.5 -> 75.5 / 73.8) and 8-bit dense layers. They can only be enabled by hand.

Not measured: int4 weights instead of NVFP4. The card's tensor cores multiply int4 only by int4, so the intermediate data would have to shrink to 4 bits
too; with exact data, int4 is unpacked to 16 bits just like NVFP4, and as much memory is read.

## Qwen4

| Optimization | Result | Report |
| --- | --- | --- |
| **Worked:** n-gram tables and embeddings on the card | all weights on the card, no PCIe in a round | |
| **Worked:** DFlash 2 drafts | x1.29-3.40 | 20261221-002020 |
| **Worked:** copying from the prompt | x1.55 on edits | 20261221-002020 |
| **Worked:** dense layers as in the checkpoint, uncompressed | without drafts 101 -> 110, reading 32K 4103 -> 5287 | 20261221-002020 |
| **Worked:** new NVFP4 unpacking and the compressed drafter head (together) | 282 / 524 -> 316.8 / 633.3; four at once 395 -> 475; reading 32K 4873 -> 5992 | 20261223-162047 |
| **Worked:** copies of up to 128 rows per round, same tokens; now the default | edits 633.3 -> 773.1, code unchanged | 20261223-162047 |
| **Worked:** a table of round costs of its own, and a look past the step from 16 to 17 rows | four at once 475 -> 500; code and edits the same | 20261223-163428 |
| **Worked:** hyper-connection kernels for the card's 74 blocks, and a head of linear attention divided among blocks | reading without drafts 8K 5959 -> 6491, 32K 6053 -> 6583 | 20261226-190411 |
| **Worked:** linear attention without checks between the rows of a full tile | 207 -> 194 ms per block of 8192; reading 8K 6584, 32K 6696 | 20261226-213942 |
| **Worked:** the experts' kernel when reading, 64 rows per unpacking, not 32; only blocks of 4096 or more, short ones are slower with it | reading without drafts 8K 6579 -> 6664, 32K 6693 -> 6810; with drafts 32K 6795 | 20261226-231517 |
| **Did not work:** compressing the dense layers (it helped on the Spark) | x0.92 | 20261221-002020 |

Final run 329.5 / 809.1, four at once 516.1 (20261224-005325); vLLM with DFlash 2 (21 December 2026): 329 / 375, four at once 576.

They are level on code. vLLM is faster with four requests at once (by 12 %) and at reading (32K: 9735 against 6795 tok/s); Nibbler is twice as fast on edits and
starts in 21 s, not 139. On HumanEval+ vLLM solves 150-152, Nibbler 146-147, llama.cpp 145-146 of 164: within chance.

Ideas that were not tried are in [cmp170hx.md](cmp170hx.md#13-ideas-not-tried); work on them has stopped.
