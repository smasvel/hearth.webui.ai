# Hearth

**A self-hosted workspace for local AI chat, model evaluation, and coding agents — including [Hearth-NPU](#hearth-npu-custom-c-kernels), a built-from-scratch C++20 and MLIR-AIE kernel runtime for AMD Ryzen AI XDNA2 NPUs.**

> **Live GPU Benchmark (AMD Radeon AI PRO R9700 + Ryzen AI 9 HX 470):** Identical 128-token prompt (`temperature=0`, 3 runs) across all backends and Hearth-NPU architectures:
>
> | Model | Backend / Path | Median Decode | Peak Decode |
> |---|---|---|---|
> | `Qwen3.8-2B-Q8_0` | **Hearth-NPU** (`qwen35_vulkan_gpu`) | **160.3 tok/s** | **164.13 tok/s** (`211.2 tok/s` prefill) |
> | `Qwen3.8-2B-Q8_0` | `llama.cpp` (`b12977`, `-ngl 99`) | 146.84 tok/s | 147.68 tok/s |
> | `Qwen4-35B-A3B` | **Hearth-NPU** (`cpp_vulkan_gpu`, 100k ctx) | **86.68 tok/s** | **92.03 tok/s** |
> | `Qwen4-35B-A3B` | `llama.cpp` (`b12977`, `-ngl 99`, 32k ctx) | 87.19 tok/s | 89.30 tok/s |
> | `Qwen4-35B-A3B` | Lemonade (`llamacpp` recipe, NVFP4-MTP) | 74.93 tok/s | 88.71 tok/s |
> | `Qwen4-35B-A3B` | LM Studio (`--gpu max`, 32k ctx) | 71.53 tok/s | 80.57 tok/s |
> | `Ornith-1.5-9B-Q4_K_M` | **Hearth-NPU** (`qwen35_vulkan_gpu`, 32L) | **54.63 tok/s** | **55.38 tok/s** (`63.1 tok/s` prefill) |
> | `Inkling-2-Mini-UD-Q4_K_M` | **Hearth-NPU** (`inkling2_vulkan_gpu`, 48L, 32k FP16 KV) | **44.07 tok/s** | **44.07 tok/s** (`54.5 tok/s` prefill) |
> | `Inkling-2-Mini-UD-Q4_K_M` | `llama.cpp` (`b12977`, `-ngl 99`, 32k ctx) | 41.69 tok/s | 41.85 tok/s |

[Install Hearth](#installation) · [Features](#features) ·
[Supported backends](#supported-model-backends) ·
[Hearth-NPU kernels](#hearth-npu-custom-c-kernels) ·
[Development](#development)

## Features

| Area | Capabilities |
|---|---|
| Chat | Streaming, saved conversations, remembered model selection, attachments, Markdown, inline charts, and HTML previews |
| Model management | Device-aware OS/hardware compatibility checks, universal Hugging Face search and direct downloads (including MLX, LookAtMyQuant, and multi-part GGUF repos without requiring the `lms` CLI, plus encrypted Hugging Face credentials for gated/private repos), native Apple MLX / LookAtMyQuant model loading without LM Studio, direct GGUF loading in Hearth-MLX and Hearth-NPU (no pre-conversion required), automatic tool-calling detection, consistent `<short model name> - <backend>` labels, model upload, load/unload with Settings-enforced context windows, max/loaded context labels, and per-model reasoning preferences |
| Model evaluation | 4,600+ strictly unique, zero-clone executable model evaluations across 23 domains (compatibility, coding workflows, instruction formatting, reasoning, multi-language coding & 2,300 program solutions covering SQL and data read/write across Python, Java, Node.js, JavaScript, Groovy, C, C++, Embedded, .NET/C#, Ruby, and SQL, extraction & grounding, tool calling, safety/injection defense, 25 world languages, insurance, real estate, automotive, general knowledge, history, world religions, multimodal image recognition & vision, software testing & QA, agentic workflows, and decision making), paginated & searchable test scenario catalog seeded via first-time SQL, pause/resume from interrupted or stopped runs, saved reports, and AI-assisted custom scenarios |
| Coding agents | OpenCode tasks, live progress, workspace checkpoints, verification commands, schedules, and reusable skills |
| Research and memory | AI-direct online research and DuckDuckGo-backed Playwright browser retrieval across chat and voice calls, searchable browse history, and cross-chat recall using local embeddings |
| Voice and translation | Accurate local speech recognition with faster-whisper, spoken replies, a floating hands-free voice call with an animated assistant (with silent thinking and AI-chosen online research or Playwright DuckDuckGo lookup), and supported local text, image, and video translation workflows |
| Image and video | Local image generation through Lemonade and Anima-Turbo; text-to-video with Wan 2.2 through Lemonade's bundled sd.cpp runtime |
| Hosted models | Optional opencode.ai catalog access for chat and agent assignments |
| [Shared API access](deploy/FIRST_TIME_INSTALL.md#one-chat-endpoint) | Save an exact client IP allowlist in PostgreSQL for LAN, localhost and Tailscale connections. |
| [Automatic chat routing](deploy/FIRST_TIME_INSTALL.md#one-chat-endpoint) | Use one OpenAI-compatible base URL for chat, OpenCode and tool calls with the stable model ID `hearth/auto` across backend switches. |
| Coding clients | Authenticated unbuffered OpenAI-compatible SSE endpoints (`flush_interval -1`) and generated OpenCode (`opencode.jsonc`) configurations for LAN and Tailscale access across all local backends |
| Monitoring and learning | Live logs with per-request kill and model-free controls across all backends, request metrics, admin-only header CPU/RAM/disk/temperature stats, quizzes, and DMV practice tests |
| Administration | Tabbed feature and backend settings, encrypted database credentials, user accounts and roles, service controls, and host security reports |

Feature availability depends on the configured runtime, installed models, and host
hardware. See the [installation guide](deploy/FIRST_TIME_INSTALL.md) for prerequisites
and operational details.

## Architecture

Hearth provides the web interface and coordinates supported inference backends. It
stores application data in PostgreSQL and keeps model execution in the selected local
runtime or optional hosted provider.

<p align="center">
  <img src="docs/architecture.svg" alt="Hearth web app connected to eight local inference backends (including custom Hearth-NPU C++20/AIE2P), model evaluation and test suites, coding agents, Caddy gateway, PostgreSQL, and hosted opencode.ai" width="100%">
</p>

## Supported model backends

| Backend | Typical use | Notes |
|---|---|---|
| [Hearth-MLX](deploy/FIRST_TIME_INSTALL.md#hearth-mlx) | Independent GGUF inference with Apple Silicon Metal GPU decoding (single GPU command buffer per token, GPU-resident attention/recurrent state, Split-K Flash-Decoding) and packed C++ CPU kernels | Dense and MoE text models, dynamic `--models-dir` discovery, Qwen3.5 MTP, OpenCode Build tool calls, streaming reasoning, prefix caching, progress and cancellation |
| [Apple MLX (Local)](deploy/FIRST_TIME_INSTALL.md#apple-mlx-local) | Direct local `mlx-lm` and LookAtMyQuant model loading on Apple Silicon Macs without LM Studio | Managed on-demand subprocess (`mlx-lm` / `runtime_mlx`) for models under `~/.lmstudio/models`, streaming reasoning, and full memory release on unload |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Local GGUF chat models (`llama-server`) | Single-model handling for multi-part GGUFs and live-log proxy shim |
| [LM Studio](https://lmstudio.ai) | Local chat, GGUF, and Apple Silicon MLX models | CPU or GPU execution supported by the installed runtime |
| [Lemonade](https://github.com/lemonade-sdk/lemonade) | Local chat, speech, image, and video models | Supports compatible CPU, GPU, and Ryzen AI NPU recipes |
| [vLLM](https://github.com/vllm-project/vllm) | Local model serving | Connect Hearth to a configured vLLM OpenAI-compatible endpoint |
| [KoboldCPP](https://github.com/LostRuins/koboldcpp) | Local GGUF chat models | CPU or GPU execution supported by the installed build |
| [FastFlowLM](https://github.com/ROCm/FastFlowLM) | Ryzen AI NPU chat models | Runs as a separate host service |
| Hearth-NPU | AMD XDNA2 (AIE2P) custom NPU + AVX-512 direct GGUF and Q4NX models (`qwen4exp`, `qwen35`, `dense_transformer`, `inkling2_loop`) | Source in `hearth-npu/`; loads compatible `.gguf` files directly from `~/.lmstudio/models`, `~/.cache/huggingface/hub`, and `~/.local/share/hearth-npu/models` with on-demand Q8NX/Q4K tile packing (no pre-conversion required), while retaining compatibility with pre-converted `.q4nx` packages; native OpenAI tool calling (OpenCode Build agent), 8-slot LRU RAM + persistent disk KV+DeltaNet+PLE prefix caching, live `prompt_progress`, and cooperative `/v1/cancel`; runs via `hearth-npu.service` (`:52630`) behind `hearth-npu-shim.service` (`:13310`) and private loopback Caddy (`:8450`) with configurable context length |
| q38rocm | Qwen 3.8 local inference | Optional Radeon Vulkan backend served on `:8008` and private loopback Caddy (`:8451`); see the setup guide |
| [opencode.ai](https://opencode.ai) | Optional hosted chat and coding models | Account and plan access are managed by the provider |

Admins can unload and permanently delete GGUF models from **Models** for Hearth-MLX and llama.cpp. Deleting a split model removes its listed parts together.

Check each model's license and hardware requirements before downloading. See the
[installation guide](deploy/FIRST_TIME_INSTALL.md) for backend configuration.

## Hearth-NPU: custom C++ kernels

Hearth ships with **Hearth-NPU** (`hearth-npu/`), a custom open-source inference backend and kernel suite written from scratch in **C++20** and **MLIR-AIE (IRON)** to run quantized models (`qwen4exp`, `qwen35`, `dense_transformer`, and `inkling2_loop`) directly from `.gguf` files (with on-demand Q8NX/Q4K tile packing and zero offline conversion) or pre-converted `.q4nx` packages on AMD Ryzen AI XDNA2 (AIE2P) `/dev/accel/accel0` hardware via **Peano (`llvm-aie`)** and **XRT**.

- **AIE2P device kernels built from scratch in C++20** (`hearth-npu/kernels/*.cc`):
  - 1-column and 8-column 512-bit `aie::mac` BF16 tiled GEMM (`bf16_gemm_tile.cc`, `bf16_gemm_vec_tile.cc`)
  - 16-core and 32-core SIMD `Q4_K` nibble-unpack + GEMV (`q4k_gemv_tile.cc`) and `Q8NX` dequant + GEMV (`q8nx_gemv_tile.cc`)
  - 32-core (`8×4` array) 1-BD host-pre-quantized `int16 × int8` GEMV (`q8nx_m7_tile.cc`) and native `aie::mmul<8,8,8,int8,int8,acc32>` (`512` MACs/cycle/core, `115 GFLOP/s`) batched `M=16` prefill GEMM (`q8nx_gemm_m16_m7_tile.cc`)
- **C++20 heterogeneous XRT host engine & 40-layer Qwen4 runner** (`hearth-npu/src/npu_engine.cpp`, `hearth-npu/src/qwen4_runner.cpp`):
  - Qwen4-35B-A3B Q4NX can keep all 40 layers, routed experts and the attention cache on a discrete Vulkan GPU. [Setup and local generation benchmark](deploy/FIRST_TIME_INSTALL.md#qwen4-on-a-discrete-vulkan-gpu)
  - Persistent XRT pool with max-performance QoS (`gops=50000`, `dma_bandwidth=100`, `latency=1`), zero-copy pre-staged weight BOs, and weight-stationary double-queued 2-in-flight `xrt::run` hardware pipelining (`0` NPU evicts)
  - Lock-free work-stealing across all 32 AIE2P NPU cores and Zen 5 CPU cores for both `Qwen4` and `GenericNpuEngine` (`qwen35` / `dense_transformer`), with `M=256` weight-stationary NPU+CPU prefill, hand-written `AVX512_VNNI` (`vpdpwssd`) `Q8NX`/`Q4_K` kernels, `AVX512_BF16` (`_mm512_dpbf16_ps`) batched Hyper-Connections, and AVX-512 Gated DeltaNet state updates
  - 8-slot LRU RAM + persistent binary disk KV + DeltaNet + PLE prefix caching (`~/.cache/hearth-npu/prefix_cache/` with `</tools>` and 2K incremental checkpoints), live `prompt_progress` reporting, cooperative mid-prefill/decode cancellation (`/v1/cancel`), and native OpenAI tool calling for OpenCode Build workflows (`read`, `edit`, `glob`, `grep`, `shell`)
  - Measured on AMD Ryzen AI 9 HX 470 (`RyzenAI-npu4`): up to **`81+ tok/s`** cold prefill / **`9.13 tok/s`** peak decode on `Qwen4-35B-A3B-NPU2`, **`158+ tok/s`** cold prefill on `Qwen3.8-2B-Q8_0-NPU2`, and **`<1s`** cached multi-turn/resumed turns

Build the AIE2P kernels and C++20 host library (`libhearth_npu.so`) from source:

```bash
cd hearth-npu

# Compile custom AIE2P .xclbin kernels & instruction sequences
.venv/bin/python kernels/build_aie2p_gemm.py
.venv/bin/python kernels/build_aie2p_gemm_8col.py
.venv/bin/python kernels/build_aie2p_multicore.py
.venv/bin/python kernels/build_aie2p_m6_fast.py
.venv/bin/python kernels/build_aie2p_m7.py

# Build the C++20 OpenMP / AVX-512 / XRT engine
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp -j"$(nproc)"
```

See [hearth-npu/README.md](hearth-npu/README.md) for the complete kernel architecture, hardware benchmarks, and `systemd --user` installation (`sudo bash deploy/install-user-service.sh` once, then `systemctl --user restart hearth-npu.service` without `sudo`).

### Observed local model speeds

These are peak successful generation speeds recorded by this Hearth installation
through **December 5, 2026**, on an AMD Ryzen AI 9 HX 470 system with Radeon 890M
graphics, 12 CPU cores / 24 threads, and 43.7 GiB RAM. They are observations from
different prompts, context sizes, quantizations, and backend settings. Samples count
successful local measurements.

| Backend | Model | Peak recorded speed (tokens/s) | Samples |
|---|---|---:|---:|
| FastFlowLM | `llama3.2:1b` | 51.00 | 106 |
| FastFlowLM | `minicpm-v-4.7:1b` | 40.80 | 270 |
| FastFlowLM | `qwen3.5:2b` | 22.70 | 244 |
| FastFlowLM | `qwen3.8-mtp:27b` | 4.30 | 278 |
| KoboldCPP | `Qwen3.8-2B-Q8_0` | 19.10 | 274 |
| Lemonade | `Devstral-Small-2507-GGUF` | 2.80 | 475 |
| Lemonade | `esatapedico-Qwen3.8-27B-NVFP4-MTP-GGUF` | 7.10 | 1,259 |
| Lemonade | `Gemma-4-26B-A4B-it-GGUF` | 10.30 | 500 |
| Lemonade | `Gemma-4-26B-A4B-it-MTP-GGUF` | 18.80 | 500 |
| Lemonade | `GLM-4.7-Flash-GGUF` | 14.70 | 876 |
| Lemonade | `granite-4.0-h-tiny-GGUF` | 29.80 | 224 |
| Lemonade | `K2-Horizon-32B-GGUF` | 1.91 | 268 |
| Lemonade | `K2-Horizon-MoVA-36B-A4B-GGUF` | 10.90 | 1,492 |
| Lemonade | `mradermacher-Moon-Beam-16B-A3B-i1-GGUF` | 21.10 | 333 |
| Lemonade | `Muse-Glimmer-30B-GGUF` | 8.00 | 1,844 |
| Lemonade | `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` | 17.60 | 387 |
| Lemonade | `Ornith-1.5-35B-A3B-GGUF` | 19.30 | 214 |
| Lemonade | `Ornith-1.5-9B-GGUF` | 16.40 | 531 |
| Lemonade | `PhillyLabs-KAT-Coder-V2.5-Dev-35B-A3B-ABLITERATED-UNCENSORED-PHILADELPHIA-CLASS` | 14.90 | 575 |
| Lemonade | `PhillyLabs-Qwen3.8-27B-ABLITERATED-UNCENSORED-PHILADELPHIA-CLASS` | 2.30 | 259 |
| llama.cpp | `Qwen4-35B-A3B-Q4_K_M` | 7.87 | 20 |
| LM Studio | `mimo-v2.6-distill-qwen-9b` | 7.11 | 200 |
| LM Studio | `qwen3.8-2b-distill` | 29.70 | 479 |
| LM Studio | `qwen4-35b-a3b` | 8.50 | 1,011 |
| q38rocm | `Qwen3.8-27B-Q3_K_M` | 2.80 | 538 |

#### Qwen4-35B-A3B-Q4_K_M token metrics (`llama.cpp`)

Recorded on **December 5, 2026** through `llama-server` (`--parallel 1`, 65,536-token context window) across 20 successful metered requests (`819,306` total tokens processed; max single turn `59,846` tokens):

| Source | Samples | Peak (tokens/s) | Median (tokens/s) | Average (tokens/s) | Prompt tokens (total / max) | Completion tokens (total / max) |
|---|---:|---:|---:|---:|---:|---:|
| Hearth Chat | 3 | 7.70 | 7.00 | 7.20 | 2,316 / 1,326 | 1,005 / 576 |
| OpenCode | 17 | 7.87 | 7.33 | 5.99 | 797,115 / 59,675 | 18,870 / 3,489 |
| **Combined** | **20** | **7.87** | **7.30** | **6.17** | **799,431 / 59,675** | **19,875 / 3,489** |

#### qwen4-35b-a3b token metrics (`LM Studio`)

Recorded on **December 5, 2026** through LM Studio (65,536-token context window) across 1,011 deduplicated successful metered requests (`1,010,677` total tokens processed; max single turn `26,076` tokens):

| Source | Samples | Peak (tokens/s) | Median (tokens/s) | Average (tokens/s) | Prompt tokens (total / max) | Completion tokens (total / max) |
|---|---:|---:|---:|---:|---:|---:|
| Hearth Chat | 3 | 4.70 | 3.60 | 3.37 | 9,827 / 6,181 | 573 / 420 |
| Model tests | 1,008 | 8.50 | 7.30 | 6.70 | 848,489 / 25,995 | 151,788 / 1,024 |
| **Combined** | **1,011** | **8.50** | **7.30** | **6.69** | **858,316 / 25,995** | **152,361 / 1,024** |

## Screenshots

[![Hearth feature demo](docs/screenshots/hearth-feature-demo.gif)](docs/screenshots/hearth-feature-demo.mp4)

| Chat | Models |
|---|---|
| ![Hearth chat workspace](docs/screenshots/chat.png) | ![Hearth model management](docs/screenshots/models.png) |

| Model tests | Coding agents |
|---|---|
| ![Hearth model tests and saved results](docs/screenshots/model-tests.png) | ![Hearth agent task editor](docs/screenshots/agents.png) |

| Voice call |
|---|
| ![Hearth floating voice call](docs/screenshots/voice-call.png) |

## Installation

Prerequisites for macOS, Windows, and non-Ubuntu Linux: **Python 3.12+** and **Docker Desktop / Docker Engine**.

- **Ubuntu Linux (full automated setup with systemd, Hearth-MLX build, & media models):**
  `bash deploy/install-first-time.sh`
- **macOS and other Linux distributions (checkout or release bundle):**
  `bash deploy/install-release.sh` (installs optional Apple Silicon `mlx-lm` and builds Hearth-MLX Metal/CPU kernels automatically; start Hearth with `bash deploy/start-hearth.sh` and optional Hearth-MLX with `bash deploy/start-hearth-mlx.sh`)
- **Windows (PowerShell, checkout or release bundle):**
  `.\deploy\install-release.ps1` (then start with `.\deploy\start-hearth.ps1`)
- **Linux Docker deployment:**
  `bash deploy/install-docker.sh`

Prepackaged bundles for Linux (`.tar.gz`), macOS (`.tar.gz`), and Windows (`.zip`) are also attached to GitHub Releases. The cross-platform installer configures PostgreSQL (including all 4,623 built-in model evaluation scenarios via SQL), generates local TLS certificates, builds Hearth-MLX where a C++ compiler is available, enables native Apple MLX loading on Apple Silicon Macs, and connects to your chosen backend (`LM Studio`, `llama.cpp / Hearth-MLX`, `KoboldCPP`, `vLLM`, or Linux `Lemonade`/`FastFlowLM`/`Hearth-NPU`).

The first visit (`https://localhost:5443`) prompts you to create the administrator account. Configure at least one model backend in **Settings**, then download and load a model from **Downloads** or **Models**. See [deploy/FIRST_TIME_INSTALL.md](deploy/FIRST_TIME_INSTALL.md) for the complete installation, backend, networking, and maintenance instructions.

## Local model evaluation

The **Model tests** page separates **Test execution**, **Test results**, and **Test scenarios**
into dedicated tabs. It evaluates supported chat models with compatibility, reasoning,
safety, and tool-use checks, and lets administrators save reusable custom scenarios with expected answers.

## Coding agents and client access

Hearth can run project tasks through OpenCode in isolated agent environments. Tasks can
include project files, requirements, verification commands, and reusable skills. The
Agents pages show progress and results, and support scheduled work where configured.
Assignments are private by default. Explicit sharing gives recipients read access
to status and completed results. Controls, schedules, and private workspace files
remain available to the owner. You can draft a task from Chat and see its status
and results in the linked conversation.

For desktop or LAN coding clients, Hearth generates OpenCode (`opencode.jsonc`)
configurations for supported model endpoints using standardized
`<short model name> - <backend>` labels and single canonical model names. The gateway
uses authentication and TLS. Hosts and clients configured for Tailscale can use it for
remote access.

## OpenCode context compaction

OpenCode compaction budgets scale with the selected model's loaded context. When Keep
and Buffer are blank, Hearth calculates them as follows:

```text
buffer         = max(1, context // 12)
prompt_reserve = max(1, context // 64)
keep           = max(0, context - buffer - prompt_reserve)
```

For a 65,536-token context, this yields a 5,461-token buffer, a 1,024-token prompt
reserve, and 59,051 tokens to keep. Explicit settings are bounded so the combined
budget fits the loaded context.

## Data, access, and safety

- PostgreSQL stores accounts, conversations, settings, model-test reports, metrics, and
  agent task records. Back up PostgreSQL and any local files you want to retain.
- Model files and generated media are stored in configured local directories or backend
  caches. Their storage requirements depend on the models you choose.
- Account ownership protects private content. Administrators can view system-wide Live Logs.
  The coding gateway uses separate
  authenticated endpoints; configure TLS and network access for your environment.
- Chat requests go to the selected local backend or optional hosted provider. Web
  research and other integrations may contact the providers you configure.
- **Use at your own risk.** Hearth is not a platform for investment advice, including
  advice about stocks, securities, tickers, Nasdaq or S&P indexes, index funds, ETFs,
  or trading. It is not a healthcare provider and does not provide medical advice,
  diagnoses, or treatment plans. Consult qualified financial or medical professionals
  for decisions in those areas; seek emergency care for urgent medical concerns.
- Hearth is not responsible for model-generated results, errors, or decisions made
  from them. Model responses may be inaccurate or unsuitable; review them and check
  model licenses and provider terms before use.

## Development

Application code is organized under `hearth/` by domain. `app.py` is the web entry
point, `deploy/` contains installation and service configuration, and `tests/` contains
the regression suite.

Run the project checks from the repository root:

```bash
.venv/bin/python tools/run_tests.py
```

To include browser coverage:

```bash
.venv/bin/python tools/run_tests.py --browser
```

The browser runner discovers `tools/check_*_ui.py` suites and lists named checks
for desktop and mobile pages, route permissions, and sign-in flows.

For a live Playwright MCP chat regression, keep Hearth running with a chat model
selected for the `admin` account and run:

```bash
.venv/bin/python tests/run_playwright_mcp_chat_regression.py
```

This sends a real Hearth chat request through that account's saved active model and
the running Playwright MCP, checks a Great Clips salon in Rochester, NY, and removes
the successful test conversation afterward. It does not load or switch models.

For environment setup and deployment options, see the
[installation guide](deploy/FIRST_TIME_INSTALL.md).
