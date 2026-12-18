# DeepSeek-V4.1-Flash-1214 on REXL3 v0.1.4 — Single NVIDIA DGX Spark (GB10) Recipe

Run [`vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw`](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw) on a **single 128 GB NVIDIA DGX Spark (GB10)** using open-source [`REXL3 v0.1.4`](https://github.com/REXL3/REXL3/releases/tag/v0.1.4) at **262,144 (256K) context**, **100% resident routed experts** (`streamed_gib = 0.000`), and **~56 tok/s decode** with lossless 3-layer MTP speculative decoding.

## Why this patch exists

Public `REXL3 v0.1.4` rejects `24,341` tensors in `DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw` because the DeepSeek V4.1 MoE path expects EXL3 trellis widths in multiples of `16`, whereas the `1214` SAGE pack uses fractional-bit trellis widths (`24`, `40`, and `56`).

[`patches/rexl3-v0.1.4-dsv41-1214-fractional-k.patch`](patches/rexl3-v0.1.4-dsv41-1214-fractional-k.patch) wires widths `24`, `40`, and `56` into `REXL3`'s existing fractional-bit CUDA kernels and adds a `mixed1214` kernel accuracy test (`crates/cuda/tests/mixed1214.rs`).

## Verified Results (1× NVIDIA DGX Spark GB10)

| Metric | Measured Value |
| --- | --- |
| **Model** | `vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw` (1.55 bpw SAGE EXL3, 40 layers, 384 routed + 1 shared experts, top-6) |
| **Context length** | **`262,144` (256K)** with `--kv-dtype q4` |
| **Memory admission** | `113.49 GiB` total (`7.80` resident + `2.39` MTP + `98.32` expert slab + `3.44` Q4 KV + `1.55` scratch/rope/reserve) |
| **Streamed experts** | **`0.000 GiB`** (100% of routed experts resident in unified memory; ~`188.8 GiB` FP8 Engram tables mmap'd from NVMe) |
| **Headroom after load** | **`4.52 GiB`** admitted free (`4.88 GiB` `MemAvailable`, `3.84 GiB` `cuda_free_gib`) |
| **Cold load time** | **~33.9 s** |
| **Kernel validation (`mixed1214`)** | 8 batch sizes (`rows=1..128`) vs reference path: max relative L2 error **`0.0082%`** |
| **Streaming Python codegen (384 tokens)** | **`56.23 tok/s` decode** / **`54.51 tok/s` e2e**, **`0.233 s` TTFT**, **`305/386` (79.0%)** lossless MTP acceptance |
| **512-token Python median (3 runs, spec on vs off)** | **`52.22 tok/s`** vs **`20.48 tok/s`** (**`2.55×`** speedup, token-for-token identical) |
| **Agent / Tool calling & Reasoning** | Verified OpenAI `tools` (`finish_reason=tool_calls`) and `reasoning_effort: high` |

## Prerequisites

- **Hardware:** 1× NVIDIA DGX Spark (`GB10`, `aarch64`, 128 GB unified memory)
- **Storage:** ~`320 GB` free NVMe space for the model weights + Engram shards
- **Toolchain:** CUDA `13.0` (`/usr/local/cuda-13.0`), Rust `1.89.0` (auto-installed by `scripts/build-rexl3-1214.sh` if missing)
- **Model weights:** Download [`vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw`](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw) to a local directory (e.g. `~/models/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw`)

## Quick Start

### 1. Build patched `rexl3-serve` on your DGX Spark

```bash
chmod +x scripts/build-rexl3-1214.sh scripts/serve-dsv41-1214.sh
./scripts/build-rexl3-1214.sh
```

This script:
1. Fetches the `REXL3 v0.1.4` source archive (`github.com/REXL3/REXL3`)
2. Applies `patches/rexl3-v0.1.4-dsv41-1214-fractional-k.patch`
3. Compiles `rexl3-serve` for `REXL3_CUDA_ARCH=sm_121` with Rust `1.89.0`
4. Runs the `mixed1214` CUDA kernel verification test

### 2. Serve at 262K context

```bash
MODEL_DIR=~/models/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw \
CTX=262144 \
PORT=8940 \
./scripts/serve-dsv41-1214.sh
```

> **Note:** `CTX=262144` requires ~`115 GiB` `MemAvailable` at boot. If your Spark runs heavier background services, set `CTX=131072` (128K) for ~`1.7 GiB` extra headroom while keeping full agent tool-use compatibility.

Key runtime flags enabled by `serve-dsv41-1214.sh`:
- `REXL3_DSV41_KV=q4` and `--kv-dtype q4` — Vic's qualified 4-bit compressed KV cache
- `REXL3_DSV41_FAST_MOE=1` — fast MoE dispatch
- `REXL3_DSV41_SPEC_LEARN=1` and `--spec auto` — adaptive 3-layer NextN MTP lossless speculative decoding
- `REXL3_DSV41_MOE_TOPP=1.0` — exact MoE routing (no quality truncation)
- `--prefix-cache on` + `REXL3_DSV41_PREFIX_SNAPSHOTS=4` — accelerates repeated system + tool prompts while capping host-RAM KV snapshots (default `32` can grow RSS by ~`3.7 GiB` under long multi-turn agent sessions)
- `--no-vision --no-video` — keeps `0.9 GiB` extra unified memory free for 262K KV + headroom
- `--allow-unvalidated-pack` — required because `1214`'s pack hash is newer than `v0.1.4`'s built-in allowlist (bind to `127.0.0.1` with an API key)

### 3. Verify quality, tool calling, and TPS

```bash
python3 scripts/verify-dsv41-1214.py \
  --base-url http://127.0.0.1:8940/v1 \
  --api-key YOUR_API_KEY
```

## Hermes Agent / OpenAI Client Settings

Recommended sampling (matches upstream DeepSeek V4.1):
- `temperature: 1.0`
- `top_p: 1.0`
- `context_length: 262144` (or `131072` if running 128K)
- `chat_template_kwargs: { "preserve_thinking": false }` (keeps prior-turn reasoning out of subsequent turns while preserving current-turn tool-call reasoning)

## Credits & Attribution

- **REXL3 inference engine:** [REXL3 / v0.1.4](https://github.com/REXL3/REXL3)
- **1.55 bpw SAGE EXL3 quantization:** [vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw)
- **Base model:** [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)

## License

MIT (see [`LICENSE`](LICENSE)). Upstream `REXL3` and `DeepSeek-V4.1-Flash-1214` retain their respective licenses.
