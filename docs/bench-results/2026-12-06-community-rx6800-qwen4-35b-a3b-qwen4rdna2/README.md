# Community benchmark: AMD Radeon RX 6800 16 GB (gfx1030), Qwen4-35B-A3B on the unixyo qwen4-rdna2 patch stack

Measured on 2026-12-06. Same machine, same model pack and same benchmark tool as the
[2026-12-05 report](../2026-12-05-community-rx6800-qwen4-35b-a3b/README.md); the only change is the
engine: instead of the fork's plain PR #7774 port it runs the
[unixyo/strata-rdna2-gfx1030-recipe](https://github.com/unixyo/strata-rdna2-gfx1030-recipe) qwen4
patch series (`patches/qwen4/0001..0007`) on Strata `0.2.25` development commit `4e4ec7e28`
(upstream PR #7774 head plus #7786/#7782/#7784/#7797). The seven patches applied with `git am`
cleanly (7/7); no source edits were made on top.

## Hardware and software

Same machine as the 2026-12-05 report: RX 6800 15.98 GiB (gfx1030, wave32, no matrix cores),
Ryzen 7 5700X, 47 GiB RAM, model on a SATA SSD, ROCm/HIP 7.17.0 in `/opt/rocm-10.2.0`,
Linux 7.2.11-zen1. A browser was open; nothing else used the GPU.

- Engine: Strata `0.2.25` (engine `0.1.73`) at `4e4ec7e28` + the seven patches (the recipe's
  `cc0fa3709` tree), built with
  `cmake -S engine -B build-hip-qwen4 -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF
  -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DSTRATA_GEOMETRY=q4_lite
  -DCMAKE_PREFIX_PATH=/opt/rocm-10.2.0 -DCMAKE_HIP_COMPILER=.../clang++`.
  Two build notes for anyone repeating this on ROCm 10.2: the recipe README's
  `-DSTRATA_HIP_ARCHS=gfx1030` flag is not this tree's variable (the build silently targets
  gfx1100 without `-DCMAKE_HIP_ARCHITECTURES`), and without `-DSTRATA_GEOMETRY=q4_lite` the
  flash_next default geometry fails at expert load with "expert geometry is not whole blocks".
  The tree's `strata_mgpu_core` (multi-GPU tests only, not the engine) does not compile with
  GCC 16.2.1 (recursive-JSON header that clang accepts); those targets were skipped.
- Parity gates: all ten pass on this build — `mmvq_il_parity` (bitwise), `route_window_parity`,
  `gr_parity`, `gr_multi_parity`, `dense_i8_parity`, `gdn_parity`, `qsa_parity`,
  `qsa_topk_parity`, `kv_stream_parity`, `kv_window_parity`.
- Engine environment (the recipe's kernel switches that apply to an IQ4_XS pack; the Q6_K-specific
  switches and the not-exact W8A8 paths are left off):
  `STRATA_HIP_ADAPT_KERNEL_COPY=1` (the gfx1030 SDMA-copy hang workaround, as in the 2026-12-05
  report), `STRATA_GR_RDNA=1`, `STRATA_HC_Q8=1`, `STRATA_MMVQ_RDNA2_IL=1`, `STRATA_MMVQ_IL_WIDE=1`,
  `STRATA_RDNA2_HEAD=1`, `STRATA_ROUTE_WIN=1`, `STRATA_LFUSE=1`, `STRATA_MMVF_ROWS=1`,
  `STRATA_SMALL_UNR=2`, `STRATA_IDX_FP16=1`, `STRATA_ADAPT_NOWAIT=1`, `STRATA_ADAPT_FETCH=2`.
  The suite run below used these; the Q6_K zero-repack kernels (`STRATA_Q6K_RDNA2`) do not apply
  to this pack (the experts are IQ4_XS, not Q6_K).
- Model: the same Unsloth UD-IQ4_XS pack as the 2026-12-05 report (revision `93903a4`, trunk view
  via `qwen4_split_gguf.py`, pack via `iq_pack.py --compat-bf16`, uniform expert profile).
- Context: 131,072 tokens; `--kv int8`; `--prefill 4096`; `--expert-cache auto`;
  `--vram-reserve-mib 512`; `--spec 2` (lookup drafting, no drafter) for the suite; MTP measured
  separately with `--spec 4 --mtp mtp/qwen4-rt` as before. Thinking off, temperature 0.

## Method

Same tool and invocation as the 2026-12-05 report:
`python tools/strata_bench.py --url http://127.0.0.1:8087 --runs 3` (the fork checkout's tool),
one warm-up discarded by the tool, unique tags per prompt, medians with ranges, speeds are the
engine's own timings, first-token times are client-side over HTTP. The engine loaded before the
run; no request failed and no GPU pause appeared in the log (the 2026-12-05 report's 16K/agent
stalls did not recur; the `STRATA_HIP_ADAPT_KERNEL_COPY=1` workaround was set throughout).

## Results

| Configuration | Prompt tokens | Generated | Runs | Prompt tok/s (median, range) | Decode tok/s (median, range) | TTFT s (median, range) |
| --- | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 100 | 9 | not measured | 58.6 (57.5-59.3) | 0.53 (0.49-0.64) |
| 4K prompt, fresh | 4020 | 24 cap | 3 | 983.6 (980.1-983.9) | not measured | 4.13 (4.12-4.14) |
| 16K prompt, fresh | 16058 | 24 cap | 3 | 1027.4 (1024.0-1034.9) | not measured | 15.68 (15.56-15.73) |
| agent session, follow-up turns | 13862 at the last turn | up to 64 | 3 | see results.json | 58.8 (56.6-61.9) | 4.22 (2.99-4.64) |

Against the same tests on the fork's plain PR #7774 engine (2026-12-05 report, same machine and
pack): chat decode **53.8 -> 58.6 tok/s (+8.9 %)**, agent decode **53.4 -> 58.8 tok/s (+10.1 %)**
with a tighter range (the old run's 23.6 tok/s low outlier is gone), chat TTFT 0.58 -> 0.53 s,
agent TTFT 4.58 -> 4.22 s. Prefill moved **-1.3 % (4K) / -1.4 % (16K)** — 996.2 -> 983.6 and
1041.5 -> 1027.4 tok/s, n=3 each; the ranges do not overlap, so the small prefill loss looks real
rather than noise, and it is the price of the decode kernels in this configuration.

### MTP drafter (measured separately, after the suite)

Same one-request style as the 2026-12-05 report (`--mtp mtp/qwen4-rt --spec 4`, one ~400-token
greedy request after the server reload; the first attempt's output was consumed by the thinking
budget, the measured request ran 643 content tokens):

| Configuration | Decode tok/s (engine timing) | Draft acceptance |
| --- | ---: | ---: |
| `--mtp mtp/qwen4-rt --spec 4` | 66.4 (one request) | 39.4 % (506 of 1283) |

Against the fork engine's MTP run (58.8 tok/s, 38.2 % acceptance): **+12.9 % decode at the same
acceptance**. One request each; treat both rows as indications, but they were measured the same
way on the same hardware.

### Ad-hoc 7.6 K ablation (not part of the suite; one run per cell)

A 7.6 K-token code-prompt prefill + a ~400-token chat decode, run while comparing engine builds
side by side on the same card, to attribute the differences:

| Engine and environment | Prefill tok/s at 7.6 K | Chat decode tok/s |
| --- | ---: | ---: |
| fork engine (0.2.22 port, no patch switches) | 790 | 54.1 |
| patched engine, `STRATA_HIP_ADAPT_KERNEL_COPY=1` only | 800 | 55.1 |
| patched engine + the kernel switches above | 828 | 62.8-67.8 (three prompts) |
| patched + switches + `STRATA_DENSE_I8*` (W8A8, not exact) | 873 | not measured |

The opt-in W8A8 prompt GEMMs (`STRATA_DENSE_I8=1` with its sub-switches) add roughly +5 % prefill
on top of the exact paths here; the recipe's own README marks them as not exact against the FP16
prompt GEMM with no end-to-end quality measurement, so they stay off in the serving config.

## What this run does not cover

- The recipe's headline numbers (2,105 tok/s 4K prefill, 103.8 tok/s chat) come from a different
  machine (RX 6900 XT + Ryzen 7 7800X3D + 64 GiB DDR5 + Gen4 NVMe) and a Q6_K pack with experts in
  a pinned RAM arena; they are not comparable to this card and were not reproduced here.
- DFlash2 drafting (the recipe's drafter) was not set up; the MTP sidecar was kept instead.
- The `STRATA_Q6K_RDNA2` zero-repack kernels do not apply to an IQ4_XS pack; their gain is not in
  these numbers.
- No quality benchmark, no recall test, no concurrency test, no 32K+ prompt, n=3 per cell,
  single session. The 7.6 K ablation cells are one run each on a busy desktop and are indicative
  only.
- Per-request data: `results.json` in this folder, as the tool wrote it (it again recorded no GPU
  name and no model name; the text above corrects both).
