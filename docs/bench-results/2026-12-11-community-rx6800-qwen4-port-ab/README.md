# 2026-12-11: RX 6800 (gfx1030), Qwen4-35B-A3B UD-IQ4_XS — RDNA2 port and prompt/tool tuning A/B

**Not a `strata bench run` result.** These are custom, same-day A/B requests through the OpenAI-compatible
HTTP API, run by the scripts in `scripts/`. They compare two local source builds and a few configuration
variants on one machine. Use them as a local tuning record, not as standard benchmark numbers.

## Machine and build

| | |
|---|---|
| GPU | AMD Radeon RX 6800, 16 GiB, gfx1030 (Navi 21) |
| CPU / RAM | AMD Ryzen 7 5700X (16 threads), 46 GiB RAM |
| ROCm | 10.2.0, HIP clang++ `/opt/rocm-10.2.0/lib/llvm/bin/clang++` |
| Engine B (ported) | `strata 0.1.78`, branch `int/upstream-0.2.29` at `c9283348b`; sha256 `1c22cce27399a44ca59137b6815e7acda98f450f31696572d41ef9ba0863b924` |
| Engine A (pre-port) | rebuilt from `977226f31`; sha256 `4f4e940696e4f2d1d6d5a12698f3b1f1bc819b234f5af1fedd56d6b8d07f0b68`. The source at that commit needed the same `prefill.cpp` loop-build compile guard as B to build; that guard is a compile fix, not a speed change. |
| Model | Qwen4-35B-A3B Unsloth UD-IQ4_XS single-file GGUF + native-expert pack + PLE shard + MTP sidecar |
| Context / KV | 131,072 tokens, `--kv int8`, `--vram-reserve-mib 512` |
| Config | `config.json`; `--prefill 8192`, `--spec 4 --mtp`, `--prompt-cache 12 --prompt-cache-spread --prompt-cache-tail`, 16 conversation-cache slots, `reasoning_auto_budget_tokens: 4096`, `codex_compaction_cache: true` |
| B-only env | `STRATA_GR_RDNA`, `STRATA_HC_Q8`, `STRATA_MMVQ_RDNA2_IL`, `STRATA_MMVQ_IL_WIDE`, `STRATA_RDNA2_HEAD`, `STRATA_ROUTE_WIN`, `STRATA_LFUSE`, `STRATA_MMVF_ROWS`, `STRATA_SMALL_UNR=2`, `STRATA_IDX_FP16`, `STRATA_ADAPT_NOWAIT`, `STRATA_ADAPT_FETCH=2` (and the shared SDMA workaround `STRATA_HIP_ADAPT_KERNEL_COPY=1`) |
| Port commits | `ac50bd08d` (Q6_K/MMVQ), `f7b0b1c73` (kv_stream), `93fcbb8a8` (IDX_FP16/lazy RoPE), `9e43c42ee` (adaptive tier), `567b7c16f` / `c9283348b` (merge and q4_lite build fixes) |

Engine B is the port of the rebased PR heads `#8987`, `#8986`, `#8988` and `#8984` from
`unixyo/strata-rdna2-gfx1030-recipe`. The older patch series `0001..0007` targets Strata `4e4ec7e28` and
conflicts with this 0.2.29 tree; the rebased PRs were used instead. PR `#8985` (arena cache) was not ported;
`#8318`/`#8315` had already shipped upstream.

## Method

The server was restarted for every phase (model load about 80–90 s), and the config differed only in the
engine executable or the one named tuning knob. Requests were greedy (`temperature=0`) and used
`reasoning_effort: "off"` unless a row says otherwise, so generated token counts were identical in the
paired tool cases. The order was ABBA (A1, B1, B2, A2) to reduce drift.

Three harnesses:

1. `scripts/ab-pair.py` — short text, tool call and image requests, three repeats per phase.
2. `scripts/ab-long.py` / `scripts/tune-prefill-confirm.py` — a shared 9,783–9,936-token prefix, a
   question, a tool call and a follow-up; used for long-prompt and `--prefill` checks.
3. `scripts/agent-soak.py` — an 11,086-token system prompt built from real repository docs
   (`AGENTS.md`, `docs/DETAILS.md`, `docs/TERMINAL.md`, `CONTRIBUTING.md`), two tools (`read_doc`,
   `search_docs`) and three tasks, each run twice per phase.

Per-request JSON is under `results/`. All timings are the engine's own HTTP `timings` block plus client wall time.

## Results

### Long-prompt tool loop, ported engine vs pre-port (same config, `prefill=8192`)

Median of warm repetitions 2–3, A1/A2 vs B1/B2:

| Case | Wall | Decode | Prompt read |
|---|---|---|---|
| Question | 0.25 → 0.24 s | 34.7 → 36.7 tok/s | 170 → 158 ms |
| Tool call | 0.71 → 0.65 s | 65.4 → 73.1 tok/s | 124 → 120 ms |
| Follow-up | 0.21 → 0.21 s | 36.7 → 36.9 tok/s | 126 → 118 ms |

Cold 9.8K prompt reads were A 12.72/14.81 s, B 13.28 s and one 46.69 s outlier; no cold-read gain is claimed
for the port. Tool-call completions were 37 tokens in both arms.

### Agent-doc soak, same config

Median of warm second-pass requests, A1/A2 vs B1/B2:

| Metric | A → B |
|---|---|
| Warm tool-call decode | 75.45 → 77.80 tok/s (+3.1%) |
| Warm tool-call wall | 0.641 → 0.631 s |
| Follow-up after tool result | 0.264 → 0.247 s (−6.4%) |
| Cold 11K prompt read | 13,465 → 13,462 ms (flat) |

Tool calls and arguments were identical across arms: `search_docs {"query":"STRATA_ADAPT_FETCH"}`,
`read_doc {"path":"docs/DETAILS.md"}`, `read_doc {"path":"AGENTS.md"}`. The first "read" task did not emit a
tool call in any arm and is excluded from tool metrics; one B1 first request was a cold-start outlier.

### `--prefill` confirmation (ported engine, A=4096, B=8192)

ABBA with one cold and one warm long request per phase:

| | A (4096) | B (8192) |
|---|---:|---:|
| Cold prompt, median | 12,959 ms | 11,973 ms (−7.6%) |
| Warm prompt, median | 38 ms | 38 ms |
| Warm decode, median | 71.3 tok/s | 69.0 tok/s |

This is the only repeatable cold-prompt-read improvement found. `--prefill 2048` measured 17,218 ms cold,
`STRATA_QSA_PA_V3=1` measured 17,325 ms cold, `--spec 6` dropped warm decode to 54–58 tok/s (against
70–83 at `--spec 4`), and `reasoning_budget_tokens=1024` did not reduce the 17 reasoning tokens in the
checked tool call. Those knobs were not adopted.

## What was not tested

- One machine, one model and one quant; no CUDA, SYCL, Metal, other AMD generations or other packs.
- Not the standard `strata bench run` protocol: no twelve sanity checks, no multi-length prompt sweep,
  no 128K context requests, no clock/power capture.
- Most comparisons used `reasoning_effort: "off"`; real clients may ask for long reasoning. The default
  `reasoning_auto_budget_tokens=4096` remains configured.
- No KL/PPL or answer-quality comparison for the non-bitwise switches, notably `STRATA_IDX_FP16`.
- Image comparisons had unequal completion lengths in some arms, so their wall times are not like-for-like.
- First requests in a freshly started engine were noisy (one 46.7 s outlier); conclusions here use warm
  repetitions or paired medians.
- `python tools/check` was run. GPU parity gates passed (`mmvq_il_parity`, `gr_parity`, `kv_stream_parity`,
  `kv_window_parity`, `qsa_parity`, `route_window_parity`, `adapt_rank_test`). Four check steps failed with
  issues reproduced on the pre-port commit or from this machine's environment: GCC 16 in `mgpu/json_lite.hpp`,
  an invalid `shipped` status in the settings register, local sibling-data-path tests, and one flaky host test
  that passed on rerun.

Raw data: `results/`. Reproduction scripts: `scripts/`.
