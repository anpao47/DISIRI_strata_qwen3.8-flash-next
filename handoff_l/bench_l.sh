#!/usr/bin/env bash
# Standardized Track L benchmark runner covering:
#   - L0: Track K baseline confirmation & post-Track-K profiling
#   - L1: Producer-fused Q8_1, dual-band ID gather fusion & RDNA4 dense mmvq<4>/mmvf tuning
#   - L2: Zero-repack stall-guided hot-band demotion + multi-layer zero-split warm rebalancing
#   - L3: Speculative decoding v2 (n=5 MMVQ / draft_max=4, shortlist, MTP+N-gram hybrid)
#   - L4: Multi-agent 2x64K acceleration (dual-CCD 9950X threading + L2 vs Hybrid cache)
#
# Examples:
#   ./bench_l.sh --label l0_baseline_speed64k --static-warm-spec "0:341,47:341,2:341" --prompts "512 4096 24576"
#   ./bench_l.sh --label l2_rebal_64k --hot-demote-spec "8-16:112,39-45:112" --static-warm-spec "0:341,47:341,2:341,22:341,28:341,7:341"
#   ./bench_l.sh --label l3_ngram_mtp --spec-type "ngram-mod,draft-mtp" --draft-max 3
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
PY="$ROOT/.venv/bin/python"
BENCH="$ROOT/tools/bench_server.py"
SRV="$ROOT/build-hip/bin/llama-server"

MODEL="/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused-00001-of-00002.gguf"
MTP="/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf"
OUT_DIR="$ROOT/handoff_l/results"
mkdir -p "$OUT_DIR"

LABEL=""
CTX="65536"
PARALLEL="1"
KV_K="q8_0"
KV_V="q8_0"
DRAFT_KV_K=""
DRAFT_KV_V=""
UBATCH="2048"
THREADS="16"
OMP_BIND="close"
SHORTLIST="98304"
STATIC_WARM_MIB="0"
STATIC_WARM_LAYERS=""
STATIC_WARM_SPEC=""
HOT_DEMOTE_SPEC=""
HYBRID_CACHE_MIB="0"
HYBRID_CPU_SHARE=""
SPEC_TYPE="draft-mtp"
CACHE_RAM="0"
NO_KV_UNIFIED="0"
PROMPTS="512 4096 24576"
N_PREDICT="512"
DRAFT_MAX="3"
DRAFT_P_MIN="0.0"
DRAFT_UBATCH="256"
HIP_GRAPH_DEBUG="0"
SCHED_PROFILE="0"
PORT="8097"
EXTRA_SERVER_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --label) LABEL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --mtp) MTP="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    --kv-type) KV_K="$2"; KV_V="$2"; shift 2 ;;
    --kv-k) KV_K="$2"; shift 2 ;;
    --kv-v) KV_V="$2"; shift 2 ;;
    --draft-kv-type) DRAFT_KV_K="$2"; DRAFT_KV_V="$2"; shift 2 ;;
    --draft-kv-k) DRAFT_KV_K="$2"; shift 2 ;;
    --draft-kv-v) DRAFT_KV_V="$2"; shift 2 ;;
    --ubatch) UBATCH="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --omp-bind) OMP_BIND="$2"; shift 2 ;;
    --shortlist) SHORTLIST="$2"; shift 2 ;;
    --static-warm-mib) STATIC_WARM_MIB="$2"; shift 2 ;;
    --static-warm-layers) STATIC_WARM_LAYERS="$2"; shift 2 ;;
    --static-warm-spec) STATIC_WARM_SPEC="$2"; shift 2 ;;
    --hot-demote-spec) HOT_DEMOTE_SPEC="$2"; shift 2 ;;
    --hybrid-cache-mib) HYBRID_CACHE_MIB="$2"; shift 2 ;;
    --hybrid-cpu-share) HYBRID_CPU_SHARE="$2"; shift 2 ;;
    --spec-type) SPEC_TYPE="$2"; shift 2 ;;
    --cache-ram) CACHE_RAM="$2"; shift 2 ;;
    --no-kv-unified) NO_KV_UNIFIED="1"; shift 1 ;;
    --prompts) PROMPTS="$2"; shift 2 ;;
    --n-predict) N_PREDICT="$2"; shift 2 ;;
    --draft-max) DRAFT_MAX="$2"; shift 2 ;;
    --draft-p-min) DRAFT_P_MIN="$2"; shift 2 ;;
    --draft-ubatch) DRAFT_UBATCH="$2"; shift 2 ;;
    --hip-graph-debug) HIP_GRAPH_DEBUG="1"; shift 1 ;;
    --sched-profile) SCHED_PROFILE="1"; shift 1 ;;
    --port) PORT="$2"; shift 2 ;;
    --) shift; EXTRA_SERVER_ARGS+=("$@"); break ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$LABEL" ]]; then
  echo "ERROR: --label is required" >&2
  exit 1
fi

ENV_ARGS=(
  --env "HIP_VISIBLE_DEVICES=0"
  --env "LLAMA_PIN_COLD_EXPERTS=0"
  --env "OMP_PROC_BIND=${OMP_BIND}"
  --env "OMP_PLACES=cores"
  --env "LLAMA_MTP_VOCAB_SHORTLIST=${SHORTLIST}"
)
if [[ "$STATIC_WARM_MIB" != "0" ]]; then
  ENV_ARGS+=(--env "LLAMA_DUAL_BAND_STATIC_WARM_MIB=${STATIC_WARM_MIB}")
fi
if [[ -n "$STATIC_WARM_LAYERS" ]]; then
  ENV_ARGS+=(--env "LLAMA_DUAL_BAND_STATIC_WARM_LAYERS=${STATIC_WARM_LAYERS}")
fi
if [[ -n "$STATIC_WARM_SPEC" ]]; then
  ENV_ARGS+=(--env "LLAMA_DUAL_BAND_STATIC_WARM_SPEC=${STATIC_WARM_SPEC}")
fi
if [[ -n "$HOT_DEMOTE_SPEC" ]]; then
  ENV_ARGS+=(--env "LLAMA_DUAL_BAND_HOT_DEMOTE_SPEC=${HOT_DEMOTE_SPEC}")
fi
if [[ "$HIP_GRAPH_DEBUG" == "1" ]]; then
  ENV_ARGS+=(--env "GGML_CUDA_GRAPH_DEBUG=1")
fi
if [[ "$SCHED_PROFILE" == "1" ]]; then
  ENV_ARGS+=(--env "GGML_SCHED_PROFILE=1")
fi

SERVER_EXTRA=()
if [[ "$NO_KV_UNIFIED" == "1" ]]; then
  SERVER_EXTRA+=(--no-kv-unified)
fi
if [[ -n "$DRAFT_KV_K" ]]; then
  SERVER_EXTRA+=(-ctkd "$DRAFT_KV_K")
fi
if [[ -n "$DRAFT_KV_V" ]]; then
  SERVER_EXTRA+=(-ctvd "$DRAFT_KV_V")
fi
if [[ "$HYBRID_CACHE_MIB" != "0" ]]; then
  SERVER_EXTRA+=(--moe-cache-mib "$HYBRID_CACHE_MIB")
  if [[ -n "$HYBRID_CPU_SHARE" ]]; then
    SERVER_EXTRA+=(--moe-cache-cpu-share "$HYBRID_CPU_SHARE")
  fi
fi

echo "================================================================"
echo "TRACK L BENCH: $LABEL (model=$(basename "$MODEL"), mtp=$(basename "$MTP"), spec=${SPEC_TYPE}, ctx=${CTX}, p=${PARALLEL}, ub=${UBATCH}, kv=${KV_K}/${KV_V}, sl=${SHORTLIST}, dmax=${DRAFT_MAX}, pmin=${DRAFT_P_MIN}, ubd=${DRAFT_UBATCH}, warm=${STATIC_WARM_SPEC:-none}, demote=${HOT_DEMOTE_SPEC:-none}, hybrid=${HYBRID_CACHE_MIB}M, cache_ram=${CACHE_RAM}M)"
echo "================================================================"

# shellcheck disable=SC2086
"$PY" "$BENCH" \
  --label "$LABEL" \
  --port "$PORT" \
  --warmup 1 \
  --prompt-tokens $PROMPTS \
  --n-predict "$N_PREDICT" \
  --log "$OUT_DIR/${LABEL}.server.log" \
  "${ENV_ARGS[@]}" \
  -- "$SRV" -lv 4 -m "$MODEL" \
     -md "$MTP" --spec-type "$SPEC_TYPE" --spec-draft-n-max "$DRAFT_MAX" --spec-draft-p-min "$DRAFT_P_MIN" \
     --spec-draft-n-ubatch "$DRAFT_UBATCH" \
     --device ROCm0 --split-mode none -ngl 999 \
     -ot "_exps_cold=CPU,per_layer_token_embd=CPU" --load-mode none -lzm on \
     --fit off -fa on -ctk "$KV_K" -ctv "$KV_V" \
     -c "$CTX" -b 2048 -ub "$UBATCH" --parallel "$PARALLEL" -t "$THREADS" \
     --cache-ram "$CACHE_RAM" --ctx-checkpoints 2 --slot-prompt-similarity 0.50 \
     "${SERVER_EXTRA[@]}" \
     "${EXTRA_SERVER_ARGS[@]}" \
  | tee "$OUT_DIR/${LABEL}.result.txt"

echo "--- VRAM, Splits, Prefetch, Realloc & MTP Summary ---"
grep -E "ROCm0 model buffer|ROCm0 KV buffer|ROCm0 compute buffer|ROCm_Host compute buffer|sched_reserve: graph|prefill async expert prefetch|static warm|hot demote|draft acceptance|statistics        draft-mtp|graph reallocs|splits =|GGML_SCHED_PROFILE" \
  "$OUT_DIR/${LABEL}.server.log" | tail -n 35 || true
