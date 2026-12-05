# Community benchmark: AMD Radeon RX 6800 16 GB (gfx1030), Qwen4-35B-A3B

Measured on 2026-12-05. First-run speed numbers for Qwen4-35B-A3B on a single RDNA2 card, from a
local port of [PR #7774](https://github.com/Niko1221/Strata/pull/7774) (qwen4exp / q4_lite support)
onto a fork checkout. The engine had generated correct text before the run; the port itself is
uncommitted work, so these numbers belong to that port, not to a released engine.

## Hardware and software

- GPU: AMD Radeon RX 6800, 15.98 GiB VRAM, gfx1030 (RDNA2, wave32, 30 compute units), PCIe 4.0.
  RDNA2 has no matrix cores; the engine runs the plain kernels and the RDNA2 FP16 prompt path
  (on by default for gfx1030). rocBLAS community tuning tables were not present at this rocBLAS
  build, so the prompt GEMMs ran through plain hipBLAS.
- CPU: AMD Ryzen 7 5700X (8 cores, 16 threads).
- RAM: 47.0 GiB installed (36 GiB available during the run).
- Storage: the model sits on a Kingston SA400S37 960 GB SATA SSD.
- OS: Linux 7.2.11-zen1.
- ROCm / HIP: 7.17.0 (`/opt/rocm-10.2.0`), engine built for gfx1030 only
  (`-DCMAKE_HIP_ARCHITECTURES=gfx1030 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON`).
- Strata: engine 0.1.69, local source build of the `0xra0/Strata` fork with PR #7774's changes
  applied by hand (uncommitted at measurement time). The qsa_pattn `G` and tap-plan changes of the
  PR are in the build; `tap_plan_test` passes.
- Background workloads: a browser was open; nothing else used the GPU. No power limit was set.

## Model and configuration

- Model: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), revision
  `93903a4`, `UD-IQ4_XS` (shard 1 20.5 GB + shard 2 11.5 GB engram).
- The published file is a 41-block `qwen4exp` file with llama.cpp's merged tensors. The 40-block
  trunk view was written with `terminal/tools/qwen4_split_gguf.py` (the in-file MTP block `blk.40`
  is left out; 320 fused tensors split along the output dimension). The pack was written with
  `terminal/tools/iq_pack.py --compat-bf16` (901 tensors, 252 served natively). The expert profile
  is the uniform ranking from `tools/make_profile.py --no-base --n-layer 40 --n-expert 256`
  (10,240 pairs).
- Context: 131,072 tokens; `--kv int8`; `--prefill 4096`; `--expert-cache auto`;
  `--vram-reserve-mib 512`; `--spec 2` (lookup drafting, no drafter model); one parallel slot;
  single card (`gpu: [0]`). Thinking off, temperature 0 for the suite.
- `STRATA_HIP_ADAPT_KERNEL_COPY=1` in the engine's environment (the gfx1030 SDMA-copy hang
  workaround; see "Failed and skipped").
- Vision: the own-tower `strata-vision` (source build, 2026-12-04) with the repo's
  `mmproj-BF16.gguf`, on the CPU. It answered the run config's picture requests during the bench
  window; the image path was not benchmarked.
- The benchmark ran **without the MTP drafter**. MTP was measured separately afterwards (below).

```text
# server
python serve/server.py --engine strata --config /mnt/ssd/Strata-data/strata-qwen4-35b.json \
    --host 127.0.0.1 --port 8087

# the config's engine args (exe: build-rocm102-gfx1030-q4lite/strata)
--pack /mnt/ssd/Strata-data/packs/qwen4-ud-iq4_xs
--native       .../qwen4-35b-a3b-trunk40.gguf
--native-dense-gguf .../qwen4-35b-a3b-trunk40.gguf
--ple-gguf     .../UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
--expert-profile .../expert-profile-qwen4.bin
--expert-cache auto --prefill 4096 --max-context 131072 --kv int8
--spec 2 --vram-reserve-mib 512
```

## Method

Run by `python tools/strata_bench.py --url http://127.0.0.1:8087` against the running server
(model loading not timed; one warm-up chat and a 1K prompt discarded first). Three runs per test,
medians with ranges; speeds are the engine's own timings, first-token times are client-side over
HTTP. Every prompt carries a unique tag, so the conversation cache cannot help the fresh-prompt
tests. Per-request data: `results.json` in this folder. Note on the raw file: the tool recorded no GPU
(`machine.gpu` is empty) and no model name, because `rocm-smi` was not installed on this PC and the
run config named no model - the tool's own README draft therefore said "CPU only" and
"qwen3.8-flash-next". This file corrects both; `results.json` is kept as the tool wrote it.

The expert cache started cold (first requests of the session). The engine's adaptive tier filled
during the run; no separate warm/cold split was recorded.

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 53.8 (52.2-54.5) | 0.58 (0.53-0.70) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 996.2 (991.0-1000.4) | not measured | 4.09 (4.08-4.10) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 2 | 1041.5 (1041.2-1041.9) | not measured | 15.47 (15.46-15.47) |
| agent session, follow-up turns | 13828 (13826-13847) at the last turn | see below | up to 64 | 3 | see below | 53.4 (23.6-65.8) | 4.58 (2.97-7.21) |

Agent session cache hit over the follow-up turns: 69.6 % (69.6-69.7); the 13,027 new tokens of the
files are read once per session, earlier turns re-read 5 tokens.

### MTP drafter (measured separately, after the suite)

The published MTP sidecar (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, same revision) was converted with
`tools/mtp_qwen4_rt.py` and added as `--mtp mtp/qwen4-rt --spec 4`. One 400-token decode request
after the server reload:

| Configuration | Decode tok/s | Draft acceptance |
| --- | ---: | ---: |
| `--mtp mtp/qwen4-rt --spec 4` | 58.8 (one request) | 38.2 % (213 of 558) |

That is +9 % over the no-drafter chat decode (53.8). The PR's measured MTP gains on one 16 GB CUDA
card were +6 %, on two or three cards +15-27 %; the drafter's ~1.96 GiB of VRAM costs expert-cache
residency on a single 16 GB card, which is the likely reason the gain stays small here. One request
is not a median; treat the row as an indication.

### Failed and skipped

- **Diagnosed after publication of the first numbers**: one of the three 16K prompt requests (and, in a
  later run, the agent session) ended with the engine stopping itself: `no progress for 60 s during a
  request (reading the prompt (batched): waiting for the GPU (attention, router) at layer 3 ...)`.
  The engine's stall report showed 584 MiB of VRAM free at request start and "the AMD driver pauses all
  of the engine's GPU work while Linux moves memory the GPU uses" - the batched prompt read stalled
  waiting for the GPU right after the conversation cache had parked 1.66 GB.
  This is the documented gfx1030 hang class, and the documented workaround fixed it:
  **`STRATA_HIP_ADAPT_KERNEL_COPY=1`** (adaptive-tier swaps copied by a kernel instead of the SDMA
  engine, docs/AMD_HIP.md) - with it the full suite ran twice with **0 failures**, agent session and
  16K included. The flag is now in the run config's `env`.
- The suite's concurrency test was not run; no `--long` (32K) prompt was run.

## Correctness and limitations

Correctness checks done outside the suite:

- A five-token prompt ("The capital of France is") produced a coherent continuation with the
  correct capital and four further correct country/capital pairs.
- A chat request about the solar system answered correctly through the HTTP API.
- A four-quadrant color image through `/v1/chat/completions` was read correctly ("Red, green,
  blue, yellow") by the CPU vision reader.

Not tested: needle-in-a-haystack recall at length, thinking mode, concurrency, 32K+ prompts, a
same-day Flash-Next comparison run on this card, and any quality benchmark. The 16K SIGABRT above
is undiagnosed. The numbers describe one session on one card with an uncommitted port; a released
build of PR #7774 may differ.
