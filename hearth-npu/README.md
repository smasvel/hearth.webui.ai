# Hearth-NPU

Custom open-source **AMD Ryzen AI NPU2 (AIE2P / XDNA2)** kernel & OpenAI-compatible inference backend built to run Qwen4 (`qwen4exp`), Qwen3.5 (`qwen35`), Inkling-2 (`inkling2_loop`), and dense transformer (`dense_transformer`) models directly from `.gguf` files (zero offline conversion) or pre-converted `.q4nx` packages on `/dev/accel/accel0` via **MLIR-AIE (IRON)**, **Peano (`llvm-aie`)**, and **XRT**.

## Architecture

| Layer | Files | Purpose |
|---|---|---|
| AIE2P BF16 GEMM (1-col & 8-col SIMD) | `kernels/bf16_gemm_tile.cc`, `kernels/bf16_gemm_vec_tile.cc` | C++20 scalar & 512-bit `aie::mac` vectorized BF16 `32×32` kernels compiled with Peano (`--target=aie2p-none-unknown-elf`) |
| AIE2P FLM `Q4_K` Dequant + GEMV (16/32-core SIMD) | `kernels/q4k_gemv_tile.cc` | Zero-scalar-loop SIMD nibble unpack (`aie::bit_and` + `aie::downshift` + `aie::interleave_zip`) + `aie::mac` over 4,736-byte `q4k_block_t` (`512×2048`, `2048×512`, and 4-expert `2048×2048` 32-core mega-kernel) |
| AIE2P FLM `Q8NX` Dequant + GEMV (16/32-core SIMD) | `kernels/q8nx_gemv_tile.cc` | 512-bit 2-column unrolled `aie::load_v<64>` + `aie::mac` over 8,704-byte `Q8NX` (`512×2048`, `2048×512`, and `2048×2048` 32-core mega-kernel) |
| MLIR-AIE IRON Dataflow | `kernels/build_aie2p_multicore.py` | 16-core (`8×2`) & 32-core (`8×4`) MemTile `.split()`/`.join()` + 4D Shim DMA strided graphs lowered via `aiecc` to `.xclbin` + `insts_main_sequence.bin` |
| AIE2P FLM `Q8NX` Host-Pre-Quantized & `M=16` `mmul<8,8,8>` | `kernels/q8nx_m7_tile.cc`, `kernels/q8nx_gemm_m16_m7_tile.cc`, `kernels/build_aie2p_m7.py` | 1-BD contiguous 32-core (`8×4`) host-pre-quantized `int16` GEMV (`q8nx_1024_m7`) + native `aie::mmul<8,8,8,int8,int8,acc32>` 512 MACs/cycle batched `M=16` GEMM (`q8nx_gemm_m16_m7`, `115 GFLOP/s`) |
| C++20 Heterogeneous XRT Pool & 40-Layer Qwen4 Runner | `include/hearth_npu.h`, `src/npu_engine.cpp`, `src/qwen4_runner.cpp` | Max-perf XRT QoS (`gops=50000`, `dma_bandwidth=100`), zero-copy pre-staged weight BOs with 2-in-flight `xrt::run` pipelining, lock-free NPU + Zen 5 `AVX512_VNNI` (`vpdpwssd`) / `AVX512_BF16` work-stealing, 8-slot LRU RAM + persistent disk KV+DeltaNet+PLE prefix caching, live `prompt_progress`, and cooperative mid-prefill/decode cancellation |
| Direct GGUF Store & On-Demand AIE2P Packer | `hearth_npu/gguf_direct.py` | Zero-copy mmap GGUF reader (single & split shards, all 17 GGML quant types), in-memory config/tokenizer extraction, on-demand `Q8NX`/`Q4_K` tile packing with bounded LRU RAM cache (`HEARTH_NPU_GGUF_RAM_CACHE_GB`), zero-RAM embedding/PLE row lookups, and zero-copy Inkling-2 MoE expert views |
| OpenAI Backend Server, Generic/Inkling-2 Engines, Tool Parser & Tokenizer | `hearth_npu/runtime.py`, `hearth_npu/qwen4_engine.py`, `hearth_npu/generic_engine.py`, `hearth_npu/inkling2_engine.py`, `hearth_npu/tokenizer.py`, `hearth_npu/tool_parser.py`, `hearth_npu/server.py` | Flask OpenAI-compatible server (`/v1/models`, `/v1/load`, `/v1/unload`, `/v1/cancel`, `/v1/npu/status`, streaming SSE & JSON `/v1/chat/completions`), native Qwen4/ChatML tool calling (OpenCode Build agent), direct `.gguf` + `.q4nx` discovery (`~/.local/share/hearth-npu/models`, `~/.lmstudio/models`, `~/.cache/huggingface/hub`, `~/.config/flm/models`, `--gguf-dir`), `Qwen4Engine`, `GenericNpuEngine`, `Inkling2NpuEngine`, and multi-format BPE tokenizer |

## Build Kernels & C++ Host Engine

```bash
cd hearth-npu

# 1. Compile all custom AIE2P kernels (1-col, 8-col, 16/32-core SIMD, M6 fast, and M7 mmul<8,8,8> kernels)
.venv/bin/python kernels/build_aie2p_gemm.py
.venv/bin/python kernels/build_aie2p_gemm_8col.py
.venv/bin/python kernels/build_aie2p_multicore.py
.venv/bin/python kernels/build_aie2p_m6_fast.py
.venv/bin/python kernels/build_aie2p_m7.py

# 2. Build C++20 OpenMP/AVX-512 XRT engine & 40-layer Qwen4 runner
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp -j"$(nproc)"
```

## Discrete GPU decoding for Qwen4

Install the Vulkan development headers, driver and `glslc` before configuring
CMake. The native Qwen4-35B-A3B Q4NX runner prefers a discrete Vulkan GPU with
at least 24 GiB of available host-visible local memory. It records all 40 layers
and the vocabulary head at model load and submits them together for each decoded
token. The model keeps its original Q8NX and Q4_K precision. Batched prompts
reuse the GPU expert tables alongside CPU and NPU kernels.

The device cache is sized at model load for the requested context, subject to
available VRAM, the Vulkan buffer range and a 262,144-token cap. Longer contexts
continue on the host. GPU decode skips host speculative verification. The existing
hybrid runner remains available with `HEARTH_NPU_GPU_DECODE=0`. The service
journal reports the GPU name and allocation or the reason for fallback.

To check a running instance, use `python3 deploy/benchmark-qwen4.py`. Add
`--restart` on an idle user service after rebuilding to measure the current
model, restart and reload it at the same context length, then benchmark the new
build. Check for `cpp_vulkan_gpu` and the median generation rate. To run the
attention regression test independently with a Vulkan driver, including Mesa
lavapipe, build and run the optional target.

```bash
cmake --build build/cpp --target qwen4_attention_test
build/cpp/qwen4_attention_test
```

## Verified Hardware Results (`RyzenAI-npu4`, `/dev/accel/accel0`)

| Kernel / Workload | Real Qwen4-35B-A3B Shape | AIE2P Cores | Measured Performance | Accuracy / Verification |
|---|---|---|---|---|
| `gemm_1col` (M1 scalar BF16) | 16 × `32×32` BF16 tiles | 1 | `3,598 µs` (`0.29 GFLOP/s`) | `cos = 0.99999195`, `max_err = 0.03125` |
| `gemm_8col` (M2 512-bit `aie::mac` BF16) | 128 × `32×32` BF16 tiles | 8 | `251.4 µs` (`33.37 GFLOP/s`, **115× speedup**) | `cos = 0.99999565`, `max_err = 0.0625` |
| `q4k_gemv_8col` / `q4k_down_8col` (M5 SIMD `Q4_K`) | MoE `gate`/`up` `512×2048` & `down` `2048×512` | 16 / 32 | `1.39 ms` / `2.76 ms` single-shot | `cos = 0.99999237`, `max_err = 0.003906` |
| `q8nx_2048_32core` (M5 SIMD `Q8NX` mega-kernel) | `qkv_proj` (`8192×2048`), `ssm_out_proj`, `lm_head` (`248k×2048`) | **32** | **`61.2 ms` full `lm_head` (`8.8 GB/s`)** | `cos = 0.99999195`, `max_err = 0.007812` |
| **Full 256×8 MoE + Shared Expert** | 8 routed + 1 shared expert (**27 NPU dispatches**) | 16 / 32 | `14.77 ms` warm NPU kernel | **`cos = 0.99997509`**, `max_err = 0.000193` |
| **Full 40-Layer Qwen4-35B-A3B (M4 Python loop)** | End-to-end `/v1/chat/completions` (JSON + SSE) | 8 | `0.26 tok/s` decode / `0.22 tok/s` prefill | Exact (`"2 + 2 = **4**"`, `"Paris"`) |
| **Full 40-Layer Qwen4-35B-A3B (M5 Dual-32-Core C++20)** | End-to-end `/v1/chat/completions` (0 NPU evicts, `60 ms/tok` CPU) | 32 | `1.79 tok/s` decode / `1.77 tok/s` prefill | Fluent exact multi-sentence answers |
| **Full 40-Layer Qwen4-35B-A3B (M6 Zero-Switch `int16×int8` + `M=8` GEMM)** | End-to-end `/v1/chat/completions` (0 evicts, 0 intra-layer switches, `9.54 GB/s` NPU) | 32 | `3.68 tok/s` decode (14.1×) / `11.64 tok/s` prefill (52×) | Fluent exact multi-sentence answers |
| `q8nx_gemm_m16_m7` (M7 native `aie::mmul<8,8,8>`) | `16 × 8192×2048` (`qkv_proj`, 512 MACs/cycle/core) | **32** | **`4.67 ms` (`115.0 GFLOP/s`, 3.77× over M6)** | **`cos = 0.99998862`**, `max_err = 0.015625` |
| **Full 40-Layer Qwen4-35B-A3B (M7 Hetero Work-Stealing + `M=16` `mmul`)** | End-to-end `/v1/chat/completions` (`17.4 ms/tok` `lm_head`, `0` evicts) | **32 + 12 Zen 5** | **`7.71 tok/s` decode (29.7×) / `38.00 tok/s` prefill (173×)** | Fluent exact JSON & SSE streaming |
| **Full 40-Layer Qwen4-35B-A3B (M8+ Zero-Copy BO + `AVX512_VNNI` + Prefix Cache)** | End-to-end `/v1/chat/completions` & OpenCode Build (`42.8%` / `21.4 TOPS` NPU, `0` evicts) | **32 + 12 Zen 5** | **`9.13 tok/s` peak / `8.43 tok/s` coding decode, `40.18 tok/s` prefill** | Exact JSON/SSE + OpenCode Build tool calling (`read`/`edit`/`glob`/`shell`) |

## Enable AMD NPU Memlock Limit & Run on `/dev/accel/accel0`

The Linux `amdxdna` driver allocates a 64 MiB `MAP_LOCKED` buffer when opening `xrt::device(0)`. Interactive Ubuntu shells default to `ulimit -l = 8192` (8 MiB), so either:

1. **Allow interactive NPU runs for the `render` group (recommended for kernel dev):**
   ```bash
   echo '@render soft memlock unlimited' | sudo tee /etc/security/limits.d/99-amd-npu-memlock.conf
   echo '@render hard memlock unlimited' | sudo tee -a /etc/security/limits.d/99-amd-npu-memlock.conf
   # Open a new login shell, then run:
   ./build/cpp/hearth_npu_bench build/kernels/aie.xclbin build/kernels/insts_main_sequence.bin 16 5
   ```
2. **Or run via systemd (with `LimitMEMLOCK=infinity`, resolving paths relative to this checkout):**
   ```bash
   sudo bash deploy/install-service.sh
   curl -s http://127.0.0.1:52630/v1/npu/status
   curl -sS -N -X POST http://127.0.0.1:52630/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model":"Qwen4-35B-A3B-NPU2","messages":[{"role":"user","content":"Capital of France? One word."}],"max_tokens":16,"temperature":0.0,"stream":true}'
   ```

## Connect Hearth to `hearth-npu`

Hearth includes native integration for Hearth-NPU on `http://127.0.0.1:52630` (behind `hearth-npu-shim.service` on `:13310` and Caddy on `:8450`). Compatible `.gguf` files in `~/.local/share/hearth-npu/models`, `~/.lmstudio/models`, and `~/.cache/huggingface/hub` (or `--gguf-dir` / `HEARTH_NPU_GGUF_DIRS`) as well as pre-converted `.q4nx` packages appear automatically in **Models → Hearth-NPU (XDNA2)** with configurable context length and thinking toggles — no offline conversion step required. Optional Q4NX pre-conversion remains available in **Tools → Hearth-NPU Converter**. See `../deploy/FIRST_TIME_INSTALL.md` for full setup instructions.

## N-gram Speculative Decoding (single-request speedup)

Opt-in via `HEARTH_NPU_SPECULATIVE=1` (Qwen4 C++ runner only). Draft tokens come from a
free prompt-lookup n-gram match over the prompt + generated text; the target model
verifies up to `HEARTH_NPU_SPEC_K` (default 16, range 4–16) tokens in one batched pass
(`hearth_qwen4_verify_tokens`, per-position logits) and every emitted token is sampled
from the target's own verified logits. Rejected
or early-stopped rounds roll back through a dedicated state snapshot
(`hearth_qwen4_save_spec`/`restore_spec`, KV + DeltaNet + PLE + token history) and
re-commit only the emitted tokens. Two consecutive near-zero-acceptance rounds disable
speculation for the rest of the request, bounding worst-case overhead. Knobs:
`HEARTH_NPU_SPEC_K`, `HEARTH_NPU_SPEC_NGRAM_N` (default 3). Measured on Ryzen AI 9 HX 470
with Qwen4-35B-A3B-NPU2: ~1.5× decode on repetitive output (100% draft acceptance at
n=4), ~1.1× on semi-repetitive code, neutral on prose (no drafts proposed). Response
`timings` include `spec_rounds`, `spec_draft_tokens`, `spec_accepted_tokens`,
`spec_rejected_rounds`.

**Known limitation (batched-vs-sequential numerics):** the M>1 verify kernels are not
bit-identical to the M=1 decode kernels (reduction order / BF16 accumulation across the
40 layers), so verified logits can differ from sequential logits by up to ~2.7. Greedy
output can therefore diverge at near-tied top-2 margins (probe: 1 argmax flip in 90 prose
steps, top-2 margin 0.125). Repetitive/structured output with large margins is exactly
equivalent (A/B: repeat, code, truncation, seeded sampling all identical); the strict
prose equivalence case currently flags this. Aligning the batched and sequential kernel
numerics is the fix required before claiming exact distribution preservation.

## Qwen4 (`qwen4exp`) NPU2 Kernel Roadmap

1. **Milestone 1 (Complete)**: MLIR-AIE IRON + Peano toolchain, custom AIE2P BF16 `32×32` tiled GEMM `.xclbin`, C++ XRT engine (`libhearth_npu.so`), and OpenAI server discovering `~/.config/flm/models/Qwen4-35B-A3B-NPU2`.
2. **Milestone 2 (Complete)**: Vectorized 8-column AIE2P `aie::mac` BF16 GEMM (`33.37 GFLOP/s`) + native 8-column FLM `Q4_K` (`32×256` `q4k_block_t`) dequant+GEMV verified directly on real Qwen4-35B-A3B MoE expert weights from `model.q4nx` (`cos = 0.999993`, `1 BF16 ULP`).
3. **Milestone 3 (Complete)**: Multi-slot persistent XRT pool (`q4k_gemv_8col`, `q4k_down_8col`, `q8nx_gemv_8col`, `q8nx_down_8col`), full 256×8 MoE + shared expert verified on silicon (`cos = 0.999975`, 27 NPU dispatches), 4-stream Hyper-Connections, Gated DeltaNet SSM, Full GQA + Sparse Attention Indexer, and zero-RAM 72-byte `IQ4_NL` PLE sidecar lookup (`827 µs`).
4. **Milestone 4 (Complete)**: Full 40-layer autoregressive Qwen4-35B-A3B engine (`Qwen4Tokenizer` → `embed_tokens` → 40 layers with persistent DeltaNet SSM + KV caches + Layer 1 16-head PLE → `output_hc_*` → NPU `lm_head`) with verified live JSON & SSE streaming `POST /v1/chat/completions`.
5. **Milestone 5 (Complete)**: Upgraded to **32-core (`8×4`) SIMD AIE2P mega-kernels** (`q8nx_2048_32core`, `q4k_2048_32core` batching 4 MoE experts/launch) with ping-pong async XRT pool (0 evictions) + pure C++20 40-layer runner + Zen 5 AVX-512 (12 physical cores) zero-copy BF16 HC/down/shared ops → **`1.79 tok/s` decode (6.8×)** and **`1.77 tok/s` prefill (7.9×)**, with `61 ms/tok` `lm_head` (`8.8 GB/s`) and `60 ms/tok` total CPU ops.
6. **Milestone 6 (Complete)**: 1-BD contiguous 32-core `int16 × int8` / `int16 × uint8` SIMD AIE2P kernels (`q8nx_1024_fast`, `q4k_1024_fast`, `q8nx_gemm_m8_fast`, `insts` cut 10–24× to `3–10 KB`) + batched `M = 8` GEMM prompt prefill + zero-switch NPU/Zen 5 fused MoE hybrid → **`11.64 tok/s` prefill (52× over M4)** and **`3.68 tok/s` decode (14.1× over M4)** at **`9.54 GB/s`** sustained on all 32 AIE2P cores with `0` evicts.
7. **Milestone 7 (Complete)**: Host-pre-quantized `q8nx_1024_m7` + native AIE2P **`aie::mmul<8,8,8,int8,int8,acc32>`** (`512` MACs/cycle/core, **`115.0 GFLOP/s`**) batched `M = 16` prefill kernel (`q8nx_gemm_m16_m7`) + lock-free double-ended **heterogeneous NPU + 11-core Zen 5 AVX-512 work-stealing** (`hearth_npu_pool_exec_steal_front`) + `AVX512_BF16` (`_mm512_dpbf16_ps`) batched Hyper-Connections + expert-grouped batched `M ≤ 16` MoE prefill → **`38.00 tok/s` prefill (173× over M4)** and **`7.71 tok/s` decode (29.7× over M4)**, cutting `lm_head` (`540 MB`) from `59 ms` → **`17.4 ms/tok`** with `0` NPU evicts.
8. **Milestone 8+ (Complete)**: Max-perf XRT QoS (`gops=50000`, `dma_bandwidth=100`, `latency=1`), zero-copy pre-staged weight BOs with double-queued 2-in-flight `xrt::run` pipelining, fused `qkv_proj + gate_proj`, Zen 5 `AVX512_VNNI` (`vpdpwssd`) `Q8NX`/`Q4_K` kernels (`cos = 1.000000000`), weight-stationary multi-batch `M=256` NPU+CPU prefill (`hearth_npu_pool_exec_steal_front_multi_in0` + `hearth_q8nx_gemm_hetero_f32` across both `Qwen4` and `GenericNpuEngine`), AVX-512 DeltaNet & Sparse Indexer updates, 8-slot LRU RAM + persistent binary disk KV+DeltaNet+PLE prefix caching (`~/.cache/hearth-npu/prefix_cache/` with `</tools>` + 2K incremental checkpoints), live `prompt_progress`, cooperative `/v1/cancel`, and native OpenAI tool calling (OpenCode Build verified) → **`81+ tok/s` cold prefill on `Qwen4-35B-A3B` (`158+ tok/s` on `Qwen3.8-2B`)**, **`9.13 tok/s` peak decode**, and **`<1s` cached multi-turn/resumed turns**.
