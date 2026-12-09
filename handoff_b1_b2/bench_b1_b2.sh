#!/usr/bin/env bash
# Standardized A/B benchmark runner for STRATA-DISIRI Track B1 & B2 (125B Qwen3.8-Flash-Next + shared Q8_0 MTP).
# Usage:
#   ./bench_b1_b2.sh --label b1_test --cache-mib 21504
#   GGML_CUDA_REGISTER_HOST=1 ./bench_b1_b2.sh --label b1_pin_test --cache-mib 21504 -- --extra-flag
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
PY="$ROOT/.venv/bin/python"
BENCH="$ROOT/tools/bench_server.py"
SRV="$ROOT/build-hip/bin/llama-server"

S1="/home/asens/Models/qwen3.8-flash-next-iq3s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
MTP="/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
EPF="$ROOT/profiles/qwen38_iq3s.epf1"
OUT_DIR="$ROOT/handoff_b1_b2/results"
mkdir -p "$OUT_DIR"

LABEL=""
CACHE_MIB="21504"
CTX="16384"
PROMPTS="512 4096"
N_PREDICT="512"
MODEL="$S1"
PORT="8094"
EXTRA_SERVER_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --label) LABEL="$2"; shift 2 ;;
    --cache-mib) CACHE_MIB="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    --prompts) PROMPTS="$2"; shift 2 ;;
    --n-predict) N_PREDICT="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --) shift; EXTRA_SERVER_ARGS+=("$@"); break ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [[ -z "$LABEL" ]]; then
  echo "ERROR: --label is required" >&2
  exit 1
fi

ENV_ARGS=(
  --env "LLAMA_MOE_CACHE_PROFILE=${LLAMA_MOE_CACHE_PROFILE:-$EPF}"
  --env "LLAMA_MOE_CACHE_DISJOINT=${LLAMA_MOE_CACHE_DISJOINT:-1}"
)
for var in GGML_CUDA_REGISTER_HOST LLAMA_MOE_CACHE_PIN_MIB LLAMA_MOE_CACHE_PIN_COLD LLAMA_PIN_COLD_EXPERTS LLAMA_PREFILL_PREFETCH GGML_SCHED_PROFILE; do
  if [[ -n "${!var:-}" ]]; then
    ENV_ARGS+=(--env "${var}=${!var}")
  fi
done

echo "================================================================"
echo "B1/B2 BENCH: $LABEL (cache=${CACHE_MIB} MiB, ctx=${CTX}, prompts=[${PROMPTS}])"
echo "================================================================"

# shellcheck disable=SC2086
OMP_PROC_BIND=close OMP_PLACES=cores "$PY" "$BENCH" \
  --label "$LABEL" \
  --port "$PORT" \
  --warmup 1 \
  --prompt-tokens $PROMPTS \
  --n-predict "$N_PREDICT" \
  --log "$OUT_DIR/${LABEL}.server.log" \
  "${ENV_ARGS[@]}" \
  -- "$SRV" -lv 4 -m "$MODEL" -md "$MTP" \
     --spec-type draft-mtp \
     --device ROCm0 --split-mode none -ngl 999 -cmoe \
     -ot per_layer_token_embd=CPU \
     --fit off -fa on -ctk q8_0 -ctv q8_0 \
     -c "$CTX" -b 2048 -ub 2048 --parallel 1 \
     --moe-cache-mib "$CACHE_MIB" \
     --moe-cache-cpu-share 0.95 \
     -t 16 --spec-draft-n-max 4 --spec-draft-p-min 0.0 \
     "${EXTRA_SERVER_ARGS[@]}" \
  | tee "$OUT_DIR/${LABEL}.result.txt"

echo "--- Prefetch & Pinning Summary ---"
grep -E "prefill async expert prefetch|pin:|pinned|LLAMA_PIN_COLD" "$OUT_DIR/${LABEL}.server.log" | tail -n 10 || true
