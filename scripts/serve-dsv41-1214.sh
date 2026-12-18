#!/usr/bin/env bash
set -euo pipefail

# Serve vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw on a single DGX Spark (GB10)

REXL3_BIN="${REXL3_BIN:-$PWD/rexl3-1214-build/src/target/release/rexl3-serve}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to your DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw directory}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8940}"
CTX="${CTX:-262144}"
SERVED_NAME="${SERVED_NAME:-DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw}"
API_KEY_FILE="${API_KEY_FILE:-}"

export REXL3_DSV41_KV="q4"
export REXL3_DSV41_FAST_MOE="1"
export REXL3_DSV41_SPEC_LEARN="1"
export REXL3_DSV41_MOE_TOPP="1.0"
export REXL3_DSV41_PREFIX_SNAPSHOTS="${REXL3_DSV41_PREFIX_SNAPSHOTS:-4}"

ARGS=(
  --model "$MODEL_DIR"
  --host "$HOST"
  --port "$PORT"
  --slots 1
  --max-model-len "$CTX"
  --kv-dtype q4
  --no-video
  --no-vision
  --spec auto
  --prefix-cache on
  --served-model-name "$SERVED_NAME"
  --allow-unvalidated-pack
)

if [ -n "$API_KEY_FILE" ]; then
  ARGS+=(--api-key-file "$API_KEY_FILE")
fi

exec "$REXL3_BIN" "${ARGS[@]}"
