#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build-gym4-turboquant}"
SERVER_BIN="${SERVER_BIN:-$BUILD_DIR/bin/llama-server}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the Gemma 4 GGUF file}"
PORT="${PORT:-8087}"
THREADS="${THREADS:-8}"

if [[ ! -x "$SERVER_BIN" ]]; then
  echo "llama-server not found at $SERVER_BIN; building first"
  "$REPO_ROOT/scripts/gym4-build-cuda.sh"
fi

export LLAMA_ATTN_ROT_DISABLE=1

exec "$SERVER_BIN" \
  -m "$MODEL_PATH" \
  -c 262144 \
  -ctk turbo4_0 \
  -ctv turbo4_0 \
  --parallel 2 \
  -ngl 99 \
  -fa on \
  --host 127.0.0.1 \
  --port "$PORT" \
  --threads "$THREADS" \
  --fit on \
  --no-warmup \
  --cache-ram 0 \
  -sps 0 \
  --ctx-checkpoints 0 \
  --checkpoint-every-n-tokens -1 \
  -b 1024 \
  -ub 32
