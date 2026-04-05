# Gemma 4 TurboQuant Setup

This fork carries the CUDA and server-side changes we used for the local
`Gemma 4 26B A4B` workstation setup on Linux with an `RTX 5080`.

## Target Runtime

- upstream base: `ggml-org/llama.cpp` at `d006858`
- promoted model family: `google/gemma-4-26B-A4B-it`
- promoted GGUF repo: `unsloth/gemma-4-26B-A4B-it-GGUF`
- promoted runtime file: `gemma-4-26B-A4B-it-UD-IQ4_NL.gguf`

## What This Fork Adds

- TurboQuant CUDA cache support for the Gemma 4 path
- Gemma 4 iSWA split-cache handling for the mixed full-attention and SWA layers
- dual-slot stream-K routing that keeps shared-weight long-context serving stable

## Clone, Build, Run

Assuming the host already has a working NVIDIA driver, CUDA toolchain, and
enough VRAM for the chosen model quant:

```bash
git clone <your-fork-url> gym4-turboquant
cd gym4-turboquant
./scripts/gym4-build-cuda.sh
MODEL_PATH=/path/to/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf ./scripts/gym4-run-dual-slot.sh
```

The run script also auto-builds if `llama-server` is missing, so the shortest
path after cloning is:

```bash
cd gym4-turboquant
MODEL_PATH=/path/to/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf ./scripts/gym4-run-dual-slot.sh
```

## Promoted Server Shape

- `ctx-size`: `262144`
- `parallel`: `2`
- KV cache:
  - non-SWA `turbo4_0/turbo4_0`
  - SWA `f16/f16`
- launch tuning: `-b 1024 -ub 32`
- env: `LLAMA_ATTN_ROT_DISABLE=1`

## Operational Notes

- A single worker can use the full `262144` token context budget.
- The dual-worker setup shares that total budget across active slots.
- On the `RTX 5080 16 GB`, the promoted dual-slot setup is effectively a
  near-saturation VRAM configuration.
- The exact GGUF weights are not stored in this repo.

## Optional Container Base

If you want to reproduce the build environment in a container first, start from
[Dockerfile.gym4.cuda](/Users/rexputnam/Documents/projects/gemma_4/gym4-turboquant-fork/Dockerfile.gym4.cuda).
