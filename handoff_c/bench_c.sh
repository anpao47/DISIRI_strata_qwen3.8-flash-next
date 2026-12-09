#!/usr/bin/env bash
# Standardized A/B benchmark runner for STRATA-DISIRI Track C (supports both Dynamic MoE Cache & Contiguous Dual-Band).
# Examples:
#   ./bench_c.sh --label c0_mtp_n6_p05 --mode cache --cache-mib 22272 --draft-max 6 --draft-p-min 0.05
#   ./bench_c.sh --label c1_zerocopy_p --mode cache --cache-mib 21504
#   ./bench_c.sh --label c1_zerocopy_db --mode dualband --model /path/to/dualband-00001-of-00002.gguf
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
PY="$ROOT/.venv/bin/python"
BENCH="$ROOT/tools/bench_server.py"
SRV="$ROOT/build-hip/bin/llama-server"

S1="/home/asens/Models/qwen3.8-flash-next-iq3s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
MTP="/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
EPF="$ROOT/profiles/qwen38_iq3s.epf1"
OUT_DIR="$ROOT/handoff_c/results"
mkdir -p "$OUT_DIR"

LABEL=""
MODE="cache"          # cache | dualband | hybrid
CACHE_MIB="21504"
CTX="16384"
BATCH="2048"
UBATCH="2048"
KV_TYPE="q8_0"
PROMPTS="512 4096"
N_PREDICT="512"
DRAFT_MAX="4"
DRAFT_P_MIN="0.0"
USE_MTP="1"
MODEL="$S1"
PLE=""
PORT="8094"
EXTRA_SERVER_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --label) LABEL="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --cache-mib) CACHE_MIB="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --ub) UBATCH="$2"; shift 2 ;;
    --kv-type) KV_TYPE="$2"; shift 2 ;;
    --prompts) PROMPTS="$2"; shift 2 ;;
    --n-predict) N_PREDICT="$2"; shift 2 ;;
    --draft-max) DRAFT_MAX="$2"; shift 2 ;;
    --draft-p-min) DRAFT_P_MIN="$2"; shift 2 ;;
    --no-mtp) USE_MTP="0"; shift ;;
    --model) MODEL="$2"; shift 2 ;;
    --ple) PLE="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --) shift; EXTRA_SERVER_ARGS+=("$@"); break ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$LABEL" ]]; then
  echo "ERROR: --label is required" >&2
  exit 1
fi

ENV_ARGS=()
MODE_ARGS=()

case "$MODE" in
  cache)
    ENV_ARGS+=(
      --env "LLAMA_MOE_CACHE_PROFILE=${LLAMA_MOE_CACHE_PROFILE:-$EPF}"
      --env "LLAMA_MOE_CACHE_DISJOINT=${LLAMA_MOE_CACHE_DISJOINT:-1}"
    )
    MODE_ARGS+=(-cmoe --moe-cache-mib "$CACHE_MIB" --moe-cache-cpu-share 0.95 -ot "per_layer_token_embd=CPU")
    ;;
  dualband)
    ENV_ARGS+=(--env "LLAMA_PIN_COLD_EXPERTS=${LLAMA_PIN_COLD_EXPERTS:-1}")
    MODE_ARGS+=(-ot "_exps_cold=CPU,per_layer_token_embd=CPU" -lzm on)
    ;;
  hybrid)
    ENV_ARGS+=(
      --env "LLAMA_PIN_COLD_EXPERTS=${LLAMA_PIN_COLD_EXPERTS:-1}"
      --env "LLAMA_MOE_CACHE_DISJOINT=${LLAMA_MOE_CACHE_DISJOINT:-1}"
    )
    MODE_ARGS+=(-ot "_exps_cold=CPU,per_layer_token_embd=CPU" -lzm on --moe-cache-mib "$CACHE_MIB" --moe-cache-cpu-share 0.95)
    ;;
  *)
    echo "ERROR: --mode must be cache, dualband, or hybrid" >&2
    exit 1
    ;;
esac

for var in GGML_CUDA_REGISTER_HOST LLAMA_MOE_CACHE_PIN_MIB LLAMA_PREFILL_PREFETCH LLAMA_PREFILL_ZEROCOPY GGML_SCHED_PROFILE; do
  if [[ -n "${!var:-}" ]]; then
    ENV_ARGS+=(--env "${var}=${!var}")
  fi
done

MTP_ARGS=()
if [[ "$USE_MTP" == "1" && -f "$MTP" ]]; then
  MTP_ARGS+=(-md "$MTP" --spec-type draft-mtp --spec-draft-n-max "$DRAFT_MAX" --spec-draft-p-min "$DRAFT_P_MIN")
fi

PLE_ARGS=()
if [[ -n "$PLE" ]]; then
  PLE_ARGS+=(--ple "$PLE")
fi

echo "================================================================"
echo "TRACK C BENCH: $LABEL (mode=${MODE}, cache=${CACHE_MIB} MiB, ctx=${CTX}, b=${BATCH}/ub=${UBATCH}, kv=${KV_TYPE}, mtp=${USE_MTP}:${DRAFT_MAX}/${DRAFT_P_MIN})"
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
  -- "$SRV" -lv 4 -m "$MODEL" "${PLE_ARGS[@]}" "${MTP_ARGS[@]}" \
     --device ROCm0 --split-mode none -ngl 999 \
     "${MODE_ARGS[@]}" \
     --fit off -fa on -ctk "$KV_TYPE" -ctv "$KV_TYPE" \
     -c "$CTX" -b "$BATCH" -ub "$UBATCH" --parallel 1 -t 16 \
     "${EXTRA_SERVER_ARGS[@]}" \
  | tee "$OUT_DIR/${LABEL}.result.txt"

echo "--- Prefetch, Pinning & Scheduler Summary ---"
grep -E "prefill async expert prefetch|LLAMA_PIN_COLD|GGML_SCHED_PROFILE|draft acceptance|pin:|pinned" "$OUT_DIR/${LABEL}.server.log" | tail -n 12 || true
