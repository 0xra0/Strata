<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.
<p align="center">
  <b>High-Performance Inference Engine for 125B MoE Models on Consumer Hardware</b><br>
  Run Qwen3.8-Flash-Next on ordinary gaming PCs (NVIDIA or AMD graphics card + system RAM) · Windows & Linux · Free & Open Source
</p>

<p align="center">
  <a href="https://github.com/0xra0/Strata/releases"><img src="https://img.shields.io/github/v/release/0xra0/Strata?style=flat-square&color=blue" alt="Latest Release"></a>
  <img src="https://img.shields.io/badge/license-MIT-green.svg?style=flat-square" alt="License: MIT">
  <img src="https://img.shields.io/badge/C%2B%2B-20-blue.svg?style=flat-square" alt="C++20">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/CUDA-12%2B-brightgreen.svg?style=flat-square" alt="CUDA">
  <img src="https://img.shields.io/badge/ROCm%2FHIP-gfx1030%20%7C%20gfx1100%2B-brightgreen.svg?style=flat-square" alt="ROCm/HIP">
</p>

---

Strata runs **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** and **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** (and its Coder, Swift 1.5, and Unsloth variants) directly on consumer gaming hardware. By orchestrating a hybrid memory architecture across your GPU VRAM, host system RAM, and storage tiers, Strata enables a 125-billion parameter mixture-of-experts (MoE) model to run entirely locally without requiring enterprise server clusters.

This repository includes **advanced memory lifecycle management, dynamic working-set replacement, kernel-level swap prefetching, cache-avoidant prompt streaming, and reasoning recovery enhancements**.

---

## New in this fork: Qwen4-35B-A3B (q4_lite)

This fork carries a port of [PR #7774](https://github.com/Niko1221/Strata/pull/7774): **Qwen4-35B-A3B** (`qwen4exp`, the same architecture as Flash-Next at the q4_lite shape) runs on it, including on **AMD RDNA2 cards** the PR was not measured on.

- The engine accepts the official Unsloth GGUF's in-file MTP block, the trunk view comes out of `terminal/tools/qwen4_split_gguf.py`, the pack from `terminal/tools/iq_pack.py`, and the MTP sidecar converts with `terminal/tools/mtp_qwen4_rt.py`. The recipe is in `docs/QWEN4_35B.md`.
- Prebuilt binaries are in the [v0.1.69 release](https://github.com/0xra0/Strata/releases/tag/v0.1.69): `strata-q4lite-gfx1030` (this model), `strata-flashnext-gfx1030` (Flash-Next), and the CPU `strata-vision` reader. They are gfx1030 builds and need a ROCm 7.x runtime on the host.
- Measured on one **RX 6800 16 GB** with Unsloth UD-IQ4_XS, 128k context, int8 KV ([full report](docs/bench-results/2026-12-05-community-rx6800-qwen4-35b-a3b/README.md)):

| Test | Result |
| :--- | :---: |
| Chat decode | **53.8 tok/s** |
| Chat decode with the MTP drafter | **58.8 tok/s** (38.2 % draft acceptance) |
| Prompt ingestion (4K / 16K) | 996 / 1,042 tok/s |
| Agent turn decode, 69.6 % cache hit | 53.4 tok/s |

Fits a 16 GB GPU + ~36 GB free RAM. No needle, thinking-mode, or concurrency testing has been done on this card yet; one 16K prompt request hit an undiagnosed engine abort (reported in the benchmark folder).

---

## Table of Contents

- [New in this fork: Qwen4-35B-A3B (q4_lite)](#new-in-this-fork-qwen4-35b-a3b-q4_lite)
- [Key Enhancements in this Release](#key-enhancements-in-this-release)
- [Performance & Benchmarks](#performance--benchmarks)
- [Hardware Requirements](#hardware-requirements)
- [Model Selection Guide](#model-selection-guide)
- [Quick Start & Installation](#quick-start--installation)
  - [Automated Setup](#automated-setup)
  - [Building from Source (Linux / ROCm / CUDA)](#building-from-source-linux--rocm--cuda)
  - [Applying Advanced Rebuild Scripts](#applying-advanced-rebuild-scripts)
- [Configuration & Runtime Flags](#configuration--runtime-flags)
- [API & Agent Integrations](#api--agent-integrations)
  - [OpenAI Compatible API](#openai-compatible-api)
  - [Anthropic Messages API (Claude Code)](#anthropic-messages-api-claude-code)
  - [OpenAI Responses API (Codex CLI)](#openai-responses-api-codex-cli)
  - [Zed Editor Integration](#zed-editor-integration)
  - [Model Context Protocol (MCP)](#model-context-protocol-mcp)
- [Testing & Validation](#testing--validation)
- [How It Works](#how-it-works)
- [Troubleshooting](#troubleshooting)
- [License & Credits](#license--credits)

---

## Key Enhancements in this Release

This version incorporates a suite of memory, I/O, and inference stability improvements engineered specifically for high-load sessions, massive context windows, and multi-modal workloads:

### 1. Idle GPU Shadows Reclaim (`STRATA_MEMORY_LIFECYCLE=1`)
- **Zero-Waste Idle Footprint:** The resident expert complement retains pageable host copies of GPU-cached experts to allow prefill scratch borrowing. While idle, duplicate host pages are safely discarded without re-reading model files.
- **Live Ownership v2:** Validates against the live dynamic `host_res` routing table rather than stale startup profiles, preventing wrong-expert restoration and repetition loops across continuous chats.
- **Fail-Closed Safety:** If memory cannot be safely synchronized or verified, inference fails closed rather than producing corrupted tokens.

### 2. CPU Vision Compute Workspace Release (`vision.release_workspace: true`)
- **Immediate Scheduler Reclamation:** After image encoding, the GGML graph scheduler compute workspace buffers are immediately released (`strata-vision --release-workspace`) and glibc heap pages are trimmed before engine prefill begins.
- **Weight Retention:** Vision model and projector weights remain resident at constant memory addresses; only transient execution buffers are freed.

### 3. Eviction-First GDN Checkpoint Reuse
- **Double-Allocation Elimination:** The LRU cache captures GDN state vectors by reusing the state memory of evicted victim checkpoints directly, avoiding memory spikes during long chat histories.

### 4. Long-Context Dynamic RAM Working Set (`STRATA_RAM_WORKING_SET=1`)
- **Bounded In-Place Replacement:** In long-context requests, frequently routed file-tier experts are dynamically promoted into colder resident RAM slots within the existing complement allocation (bounded at 4 experts / 8 MiB per cycle).
- **Reduced Disk Traffic:** Achieves up to an **86.7% reduction** in storage I/O on repetitive multi-turn contexts without expanding system RAM allocations.

### 5. Decoupled Thinking Allowance (`reasoning_auto_budget_tokens`)
- **Context-Independent Reasoning:** Decouples default thinking allowances from expanding context windows. While standard models could consume 50,000+ thinking tokens on 64k+ contexts, the engine sets an intelligent default (e.g. 4,096 tokens for medium/high effort, 2,048 for low, 8,192 for xhigh).
- **Explicit Override Support:** Requests specifying explicit `reasoning_budget_tokens` take immediate priority.

### 6. Resident Swap Read-Ahead (`STRATA_RESIDENT_SWAP_PREFETCH=1`)
- **Kernel-Level Lookahead:** Inspects page residency via `mincore` and issues asynchronous `MADV_WILLNEED` advice for predicted resident experts that Linux has paged into swap.
- **Safety Floors:** Enforces a 2,560 MiB free system RAM floor and strict rate caps (128 MiB per 100 ms) to avoid thrashing or memory exhaustion.

### 7. Cache-Avoidant Prompt Stream Reader (`STRATA_PROMPT_STREAM=1`)
- **Direct & Uncached I/O:** Reads prompt expert spans via `preadv2` with `RWF_DONTCACHE` or aligned `O_DIRECT`.
- **Page-Cache Protection:** Prevents multi-gigabyte prompt prefill streams from evicting hot resident experts from the Linux buffer cache.

### 8. Reasoning-Only Completion Recovery (`reasoning_close_retry v2`)
- **Guaranteed Answer Generation:** When reasoning models hit natural EOS stops after thinking without outputting an answer or tool call, the server performs a bounded single continuation in the same HTTP stream to ensure an answer is delivered.
- Eliminates "empty reply" issues observed in agentic workflows such as the Zed editor.

---

## Performance & Benchmarks

Measured on consumer hardware running Qwen3.8-Flash-Next (1 token ≈ ¾ of an English word):

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |
| Quantization | Answer Generation | Prompt Ingestion (32K) |
| :--- | :---: | :---: |
| **Q2_0** | **94 tok/s** | 2,650 tok/s |
| **IQ2_XS** | **79 tok/s** | 2,090 tok/s |
| **IQ3_XXS** | **62 tok/s** | 1,750 tok/s |
| **IQ3_S** | **53 tok/s** | 1,620 tok/s |
| **Coder** | **55 tok/s** | 2,180 tok/s |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.
| Quantization | Answer Generation | Prompt Ingestion (32K) |
| :--- | :---: | :---: |
| **Q2_0** | **60 tok/s** | 1,160 tok/s |
| **IQ2_XS** | **52 tok/s** | 1,110 tok/s |
| **Coder** | **44 tok/s** | 1,420 tok/s |

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).
- GPUs with 24 GB VRAM (e.g., RTX 3090 / 4090) achieve **100–140+ tokens/s**.
- Multi-GPU setups (2–3 cards) can pool VRAM across PCIe buses.

---

## Hardware Requirements

| Component | Minimum Requirement | Recommended |
| :--- | :--- | :--- |
| **GPU** | **NVIDIA:** RTX 20/30/40/50 series with 12 GB+ VRAM<br>**AMD:** RX 6800/6900, 7700/7800/7900, 9060/9070 series with 12 GB+ VRAM | 16 GB – 24 GB VRAM (RTX 4080/4090, RX 7900 XTX) |
| **System RAM** | 32 GB RAM (for Coder variant) | 48 GB – 64 GB+ RAM |
| **Storage** | 80 GB free disk space | Fast NVMe PCIe 4.0 SSD |
| **OS** | Linux (Ubuntu 22.04+, Arch, Fedora) or Windows 10/11 | Linux with ROCm 6.x or CUDA 12.x |

---

## Model Selection Guide

Your system RAM determines the ideal model size:

| System RAM | Recommended Model | Notes |
| :--- | :--- | :--- |
| **32 GB** | **Coder (IQ1_M)** | Coding variant with non-critical experts pruned. 91% SWE-bench Verified. |
| **48 GB** | **IQ2_XS** or **Q2_0** | Full model capabilities; Q2_0 provides the fastest generation speeds. |
| **64 GB** | **IQ2_XS** (Recommended) or **IQ3_S** | Every size fits comfortably; IQ3_S provides top-tier reasoning. |
| **96 GB+** | **IQ3_S** or **Unsloth UD-IQ4_XS** | Maximum precision and complete expert complement in RAM. |

---

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.29-windows-x64-setup.exe` · `Strata-0.2.29-linux-x86_64.AppImage` · `Strata-0.2.28-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>
## Quick Start & Installation

### Automated Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/0xra0/Strata.git
   cd Strata
   ```

2. **Run the setup script:**
   - **Linux:**
     ```bash
     chmod +x setup.sh START-HERE.sh
     ./setup.sh
     ```
   - **Windows:** Double-click `START-HERE.bat` or run:
     ```cmd
     setup.bat
     ```

3. **Follow the interactive wizard:**
   - The installer inspects your GPU, VRAM, and RAM, suggests the best quantization, sets up Python virtual environments, builds the engine if needed, and downloads the model shards.
   - Access the web interface at `http://127.0.0.1:8080`.

---

### Building from Source (Linux / ROCm / CUDA)

#### Prerequisites
- CMake 3.22+, GCC/Clang with C++20 support
- Python 3.10+
- **For AMD:** ROCm / HIP SDK (6.0+)
- **For NVIDIA:** CUDA Toolkit 12.x+

#### Building the Engine
```bash
# Set up Python virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Configure and compile with HIP (AMD gfx1030 example)
cmake -B build-hip -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES="gfx1030" \
  -DSTRATA_NATIVE_EXPERTS=ON

cmake --build build-hip --target strata -j$(nproc)

# Or compile for NVIDIA CUDA:
cmake -B build-cuda -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_CUDA=ON \
  -DSTRATA_NATIVE_EXPERTS=ON

cmake --build build-cuda --target strata -j$(nproc)
```

#### Building the Vision Module
```bash
cmake -B build-vision -S tools/vision -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision --target strata-vision -j$(nproc)
```

---

### Applying Advanced Rebuild Scripts

To enable memory lifecycle, swap prefetch, and prompt streaming optimizations on an existing build:

```bash
# 1. Build the engine (add --vision to rebuild the CPU vision encoder too).
#    The old engine is kept as engine/strata.prev.
bash tools/rebuild-hip.sh

# 2. Switch the features on in the run config (each makes a backup first)
python3 tools/configure_memory_lifecycle.py
python3 tools/configure_long_context.py
python3 tools/configure_swap_prefetch.py
python3 tools/configure_prompt_stream.py

# 3. Enable reasoning-only completion recovery in server configuration
python3 tools/enable_reasoning_answer_fix.py
```

---

## Configuration & Runtime Flags

Model profiles are defined in `strata-<model>.json`. Key configuration parameters include:

```json
{
  "model_name": "qwen3.8-flash-next",
  "port": 8080,
  "args": [
    "--pack", "/path/to/packs",
    "--native", "/path/to/model-00001-of-00002.gguf",
    "--ple-gguf", "/path/to/model-00002-of-00002.gguf",
    "--expert-profile", "/path/to/expert-profile.bin",
    "--resident-experts"
  ],
  "env": {
    "STRATA_MEMORY_LIFECYCLE": "1",
    "STRATA_RAM_WORKING_SET": "1",
    "STRATA_RESIDENT_SWAP_PREFETCH": "1",
    "STRATA_PROMPT_STREAM": "1"
  },
  "vision": {
    "model": "/path/to/model.gguf",
    "mmproj": "/path/to/mmproj.gguf",
    "release_workspace": true
  },
  "reasoning_auto_budget_tokens": {
    "low": 2048,
    "medium": 4096,
    "high": 4096,
    "xhigh": 8192
  },
  "reasoning_close_retry": true,
  "runtime_memory_log": true
}
```

### Environment Variables
| Variable | Description |
| :--- | :--- |
| `STRATA_MEMORY_LIFECYCLE=1` | Discards duplicate host expert pages during idle; verifies via Live Ownership v2. |
| `STRATA_RAM_WORKING_SET=1` | Bounded dynamic promotion of file experts into cooler resident RAM slots during long contexts. |
| `STRATA_RESIDENT_SWAP_PREFETCH=1` | Uses `mincore` and `MADV_WILLNEED` to prefetch swapped resident experts during generation. |
| `STRATA_PROMPT_STREAM=1` | Activates `preadv2(RWF_DONTCACHE)` and `O_DIRECT` for uncached prompt expert reading. |
| `STRATA_RESIDENT_HEADROOM_GIB=N` | Leaves $N$ GiB of RAM unreserved for system and vision tasks (default: 4 GiB). |

---

## API & Agent Integrations

Strata exposes a production-ready HTTP server compatible with OpenAI and Anthropic specifications.

### OpenAI Compatible API

Point your client or library to `http://127.0.0.1:8080/v1`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="default",
    messages=[
        {"role": "system", "content": "You are an expert AI assistant."},
        {"role": "user", "content": "Explain kernel prefetch in operating systems."}
    ],
    temperature=0.6,
    extra_body={"reasoning_effort": "high"}
)

print(response.choices[0].message.content)
```

### Anthropic Messages API (Claude Code)

Strata supports the Anthropic Messages specification natively at `/v1/messages`:

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8080"
export ANTHROPIC_API_KEY="local"
claude
```

### OpenAI Responses API (Codex CLI)

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

Supports `/v1/responses` for coding agents and modern OpenAI protocol implementations.

### Zed Editor Integration

Add Strata as an OpenAI-compatible provider in `~/.config/zed/settings.json`:

```json
{
  "language_models": {
    "openai": {
      "api_url": "http://127.0.0.1:8080/v1",
      "available_models": [
        {
          "name": "qwen3.8-flash-next",
          "display_name": "Strata Qwen3.8 Flash Next",
          "max_tokens": 131072
        }
      ]
    }
  }
}
```

*Note: The included `reasoning_close_retry v2` patch guarantees completed answers when using reasoning in Zed.*

### Model Context Protocol (MCP)

Strata functions as an MCP client and server. AI coding tools can query status, execute commands, or control inference through documented MCP tool definitions (see [`docs/MCP_SERVER.md`](docs/MCP_SERVER.md)).

---

## Testing & Validation

The codebase includes comprehensive unit and integration test fixtures covering server operations, memory lifecycles, and low-level kernel I/O:

```bash
# Run server test suite
python3 -m unittest discover -s serve -p "test_*.py"

# Run memory lifecycle and reasoning tests
python3 -m unittest serve/test_reasoning_completion.py \
                     serve/test_reasoning_policy.py \
                     serve/test_resident_recovery.py \
                     serve/test_vision_memory.py

# Run tool configuration test suite
python3 -m unittest tools/test_configure_memory_lifecycle.py \
                     tools/test_long_context_fix.py \
                     tools/test_prompt_stream_fix.py \
                     tools/test_reasoning_answer_fix.py \
                     tools/test_rebuild_hip.py \
                     tools/test_swap_prefetch_fix.py
```

---

## How It Works

Models like Qwen3.8-Flash-Next distribute computation across 24,576 individual experts. In standard server environments, all parameters reside in high-bandwidth GPU memory (HBM). Strata partitions these responsibilities across hardware tiers:

1. **GPU Cache Tier (VRAM):** Keeps the hottest, most repeatedly activated experts in fast graphics memory.
2. **Resident Memory Tier (RAM):** Retains the broader complement of active experts in host memory, processed in parallel by CPU kernels.
3. **Storage Tier (NVMe SSD):** Hosts cold experts and lookup indices, accessed on-demand using cache-avoidant asynchronous I/O.
4. **Speculative Decoding:** A lightweight helper draft model predicts upcoming tokens in batches; the primary MoE model validates them in a single parallel pass, delivering 1.6×–1.8× faster generation.

For architectural deep-dives, consult [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md), [`docs/DETAILS.md`](docs/DETAILS.md), and the research paper in [`docs/paper/Strata-Paper.pdf`](docs/paper/Strata-Paper.pdf).

---

## Troubleshooting

- **Server fails with "out of memory" or is killed by earlyoom:**
  Ensure you are using a quantization that matches your system RAM (e.g., Coder for 32 GB, IQ2_XS for 48–64 GB). Enable `STRATA_MEMORY_LIFECYCLE=1` and set `vision.release_workspace: true`.
- **Repetitive generation after long conversations:**
  Ensure the engine was rebuilt with Live Ownership v2 (`idle GPU shadows: live ownership v2` in logs).
- **Thinking concludes but no answer is displayed:**
  Enable `reasoning_close_retry: true` in your configuration (`python3 tools/enable_reasoning_answer_fix.py`).
- **Additional Diagnostics:**
  Consult [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) or submit an issue with your log attached.

---

## License & Credits

- **Strata Engine:** Released under the [MIT License](LICENSE).
- **Base Model:** [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by Alibaba Qwen Team.
- **Quantization & Derivatives:** ISTA-DASLab, UkisAI (Swift 1.5), Unsloth, and OrcaRouter.
- **Compute Kernels:** Utilizes components from [llama.cpp](https://github.com/ggml-org/llama.cpp) and GGML under their respective open-source licenses.
