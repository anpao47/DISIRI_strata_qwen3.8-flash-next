#!/usr/bin/env bash
# Standardized Track F benchmark runner for upstream ade3100 in-graph MoE cache
# (both pure IQ3_S Dynamic Cache and DB33-Blend50 Hybrid Dual-Band).
#
# Examples:
#   ./bench_f.sh --label f1_iq3s_ingraph_21504_n3 --mode iq3s-ingraph --cache-mib 21504 --ctx 16384 --draft-max 3
#   ./bench_f.sh --label f3_db33_pure_64k_n3 --mode db33-pure --ctx 65536 --prompts "512 4096 24576"
#   ./bench_f.sh --label f3_db33_ingraph_512_64k_n3 --mode db33-hybrid-ingraph --hybrid-mib 512 --ctx 65536 --prompts "512 4096 24576"
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
PY="$ROOT/.venv/bin/python"
BENCH="$ROOT/tools/bench_server.py"
SRV="$ROOT/build-hip/bin/llama-server"

DB33_MODEL="/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused-00001-of-00002.gguf"
IQ3S_MODEL="/home/asens/Models/qwen3.8-flash-next-iq3s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
MTP="/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
EPF_IQ3S="$ROOT/profiles/qwen38_iq3s.epf1"
OUT_DIR="$ROOT/handoff_f/results"
mkdir -p "$OUT_DIR"

LABEL=""
MODE="db33-hybrid-ingraph"  # iq3s-ingraph | db33-pure | db33-hybrid-ingraph
CACHE_MIB="21504"
HYBRID_MIB="512"
CPU_SHARE="0"
CTX="65536"
PARALLEL="1"
KV_TYPE="q8_0"
PROMPTS="512 4096"
N_PREDICT="512"
DRAFT_MAX="3"
DRAFT_P_MIN="0.0"
PORT="8095"
EXTRA_SERVER_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --label) LABEL="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --cache-mib) CACHE_MIB="$2"; shift 2 ;;
    --hybrid-mib) HYBRID_MIB="$2"; shift 2 ;;
    --cpu-share) CPU_SHARE="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    --kv-type) KV_TYPE="$2"; shift 2 ;;
    --prompts) PROMPTS="$2"; shift 2 ;;
    --n-predict) N_PREDICT="$2"; shift 2 ;;
    --draft-max) DRAFT_MAX="$2"; shift 2 ;;
    --draft-p-min) DRAFT_P_MIN="$2"; shift 2 ;;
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
MODEL=""

case "$MODE" in
  iq3s-ingraph)
    MODEL="$IQ3S_MODEL"
    ENV_ARGS+=(--env "LLAMA_MOE_CACHE_PROFILE=${LLAMA_MOE_CACHE_PROFILE:-$EPF_IQ3S}")
    MODE_ARGS+=(-cmoe --moe-cache-mib "$CACHE_MIB" --moe-cache-cpu-share "$CPU_SHARE" --load-mode none -lzm on -ot "per_layer_token_embd=CPU")
    ;;
  db33-pure)
    MODEL="$DB33_MODEL"
    ENV_ARGS+=(--env "LLAMA_PIN_COLD_EXPERTS=0")
    MODE_ARGS+=(-ot "_exps_cold=CPU,per_layer_token_embd=CPU" --load-mode none -lzm on)
    ;;
  db33-hybrid-ingraph)
    MODEL="$DB33_MODEL"
    ENV_ARGS+=(--env "LLAMA_PIN_COLD_EXPERTS=0")
    MODE_ARGS+=(-ot "_exps_cold=CPU,per_layer_token_embd=CPU" --load-mode none -lzm on --moe-cache-mib "$HYBRID_MIB" --moe-cache-cpu-share "$CPU_SHARE")
    ;;
  *)
    echo "ERROR: --mode must be iq3s-ingraph, db33-pure, or db33-hybrid-ingraph" >&2
    exit 1
    ;;
esac

for var in LLAMA_MOE_CACHE_IN_GRAPH LLAMA_MOE_CACHE_DISJOINT LLAMA_PREFILL_PREFETCH LLAMA_PREFILL_ZEROCOPY; do
  if [[ -n "${!var:-}" ]]; then
    ENV_ARGS+=(--env "${var}=${!var}")
  fi
done

echo "================================================================"
echo "TRACK F BENCH: $LABEL (mode=${MODE}, ctx=${CTX}, p=${PARALLEL}, kv=${KV_TYPE}, cache/hybrid=${CACHE_MIB}/${HYBRID_MIB} MiB, cpu_share=${CPU_SHARE}, mtp=n${DRAFT_MAX})"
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
     -c "$CTX" -b 2048 -ub 2048 --parallel "$PARALLEL" -t 16 \
     --cache-ram 0 --ctx-checkpoints 2 --slot-prompt-similarity 0.50 \
     "${EXTRA_SERVER_ARGS[@]}" \
  | tee "$OUT_DIR/${LABEL}.result.txt"

echo "--- In-Graph Cache, VRAM, Prefetch & MTP Summary ---"
grep -E "within the graph|MoE cache size|KV buffer size|ROCm0 model buffer|prefill async expert prefetch|llama_moe_cache: ubatch|draft acceptance" \
  "$OUT_DIR/${LABEL}.server.log" | tail -n 18 || true
