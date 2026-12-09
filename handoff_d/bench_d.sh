#!/usr/bin/env bash
# Standardized Track D long-context, concurrency, and hybrid sweep runner for Option 5A 125B Mixed-Precision Dual-Band.
# Examples:
#   ./bench_d.sh --label d1_ctx32k_p1_q8 --ctx 32768 --parallel 1 --kv-type q8_0 --prompts "512 4096 16384"
#   ./bench_d.sh --label d1_ctx64k_p2_q8 --ctx 65536 --parallel 2 --kv-type q8_0 -- --no-kv-unified --cache-ram 0
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
PY="$ROOT/.venv/bin/python"
BENCH="$ROOT/tools/bench_server.py"
SRV="$ROOT/build-hip/bin/llama-server"

MODEL="/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB35-Fused-00001-of-00002.gguf"
MTP="/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
OUT_DIR="$ROOT/handoff_d/results"
mkdir -p "$OUT_DIR"

LABEL=""
CTX="32768"
PARALLEL="1"
BATCH="2048"
UBATCH="2048"
KV_TYPE="q8_0"
PROMPTS="512 4096"
N_PREDICT="512"
DRAFT_MAX="3"
DRAFT_P_MIN="0.0"
HYBRID_MIB="0"
LOAD_MODE="none"
PORT="8095"
EXTRA_SERVER_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --label) LABEL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --ub) UBATCH="$2"; shift 2 ;;
    --kv-type) KV_TYPE="$2"; shift 2 ;;
    --prompts) PROMPTS="$2"; shift 2 ;;
    --n-predict) N_PREDICT="$2"; shift 2 ;;
    --draft-max) DRAFT_MAX="$2"; shift 2 ;;
    --draft-p-min) DRAFT_P_MIN="$2"; shift 2 ;;
    --hybrid-mib) HYBRID_MIB="$2"; shift 2 ;;
    --load-mode) LOAD_MODE="$2"; shift 2 ;;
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
MODE_ARGS=(-ot "_exps_cold=CPU,per_layer_token_embd=CPU" --load-mode "$LOAD_MODE" -lzm on)
if [[ "$LOAD_MODE" == "none" ]]; then
  ENV_ARGS+=(--env "LLAMA_PIN_COLD_EXPERTS=0")
else
  ENV_ARGS+=(--env "LLAMA_PIN_COLD_EXPERTS=1")
fi

if [[ "$HYBRID_MIB" != "0" ]]; then
  ENV_ARGS+=(--env "LLAMA_MOE_CACHE_DISJOINT=1")
  if [[ -n "${LLAMA_MOE_CACHE_PROFILE:-}" ]]; then
    ENV_ARGS+=(--env "LLAMA_MOE_CACHE_PROFILE=${LLAMA_MOE_CACHE_PROFILE}")
  fi
  MODE_ARGS+=(--moe-cache-mib "$HYBRID_MIB" --moe-cache-cpu-share 0.95)
fi

echo "================================================================"
echo "TRACK D BENCH: $LABEL (ctx=${CTX}, p=${PARALLEL}, kv=${KV_TYPE}, hybrid=${HYBRID_MIB} MiB, load=${LOAD_MODE}, mtp=n${DRAFT_MAX})"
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
  -- "$SRV" -lv 4 -m "$MODEL" \
     -md "$MTP" --spec-type draft-mtp --spec-draft-n-max "$DRAFT_MAX" --spec-draft-p-min "$DRAFT_P_MIN" \
     --device ROCm0 --split-mode none -ngl 999 \
     "${MODE_ARGS[@]}" \
     --fit off -fa on -ctk "$KV_TYPE" -ctv "$KV_TYPE" \
     -c "$CTX" -b "$BATCH" -ub "$UBATCH" --parallel "$PARALLEL" -t 16 \
     "${EXTRA_SERVER_ARGS[@]}" \
  | tee "$OUT_DIR/${LABEL}.result.txt"

echo "--- VRAM, KV, Prefetch & MTP Summary ---"
grep -E "KV buffer size|model buffer size|compute buffer size|prefill async expert prefetch|llama_moe_cache:|draft acceptance" \
  "$OUT_DIR/${LABEL}.server.log" | tail -n 16 || true
