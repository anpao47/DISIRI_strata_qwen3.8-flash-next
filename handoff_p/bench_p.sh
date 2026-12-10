#!/usr/bin/env bash
# Track P benchmark wrapper around tools/bench_server.py for STRATA-DISIRI.
#
# Defaults to DB33-Blend50-Fused + MTP-shared-IQ4_NL-exps-Fused, ROCm0 exclusive,
# LLAMA_MTP_VOCAB_SHORTLIST=98304, LLAMA_MTP_GPU_ARGMAX=1, LLAMA_MTP_DRAFT_KV_WINDOW=4096,
# LLAMA_MTP_DRAFT_KV_SINKS=256, GGML_MMID_CCD_GROUPS=-1, --load-mode none -lzm on.
#
# Examples:
#   ./bench_p.sh --label p1_speed64k_admax --static-warm-spec "0:341,47:341,2:341,1:341" --draft-max 6 --adaptive-dmax 1 --dmax-min 2 --dmax-max 6 --draft-lm-head-q4 q4_0 --hip-graph-debug
#   ./bench_p.sh --label p2_ctx256k_216k_w0 --ctx 262144 --kv-type q4_0 --draft-kv-type q4_0 --static-warm-spec "0:341" --ubatch 1024 --draft-ubatch 64 --draft-max 3 --draft-lm-head-q4 q4_0 --draft-kv-window 4096 --prompts "112640" --n-predict 256
#   ./bench_p.sh --label p2_ctx160k_w0 --ctx 163840 --kv-type q8_0 --draft-kv-type q8_0 --static-warm-spec "0:341" --ubatch 1024 --draft-ubatch 64 --draft-max 4 --draft-lm-head-q4 q4_0 --draft-kv-window 4096 --prompts "512 4096 24576 81920" --n-predict 256
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
PY="$ROOT/.venv/bin/python"
SRV="$ROOT/build-hip/bin/llama-server"
BENCH="$ROOT/tools/bench_server.py"
OUT_DIR="$ROOT/handoff_p/results"
mkdir -p "$OUT_DIR"

MODEL="/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused-00001-of-00002.gguf"
MTP="/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf"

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
CCD_GROUPS="-1"
SHORTLIST="98304"
DRAFT_LM_HEAD_Q4=""
GPU_ARGMAX="1"
DRAFT_KV_WINDOW="4096"
DRAFT_KV_SINKS="256"
ADAPTIVE_DMAX="0"
DMAX_MIN="2"
DMAX_MAX="6"
EARLY_STOP_MARGIN=""
STATIC_WARM_SPEC=""
HOT_DEMOTE_SPEC=""
SPEC_TYPE="draft-mtp"
CACHE_RAM="0"
NO_KV_UNIFIED="0"
PROMPTS="512 4096 24576"
N_PREDICT="512"
DRAFT_MAX="4"
DRAFT_P_MIN="0.0"
DRAFT_UBATCH="256"
HIP_GRAPH_DEBUG="0"
SCHED_PROFILE="0"
PORT="8098"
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
    --ccd-groups) CCD_GROUPS="$2"; shift 2 ;;
    --shortlist) SHORTLIST="$2"; shift 2 ;;
    --draft-lm-head-q4) DRAFT_LM_HEAD_Q4="$2"; shift 2 ;;
    --gpu-argmax) GPU_ARGMAX="$2"; shift 2 ;;
    --draft-kv-window) DRAFT_KV_WINDOW="$2"; shift 2 ;;
    --draft-kv-sinks) DRAFT_KV_SINKS="$2"; shift 2 ;;
    --adaptive-dmax) ADAPTIVE_DMAX="$2"; shift 2 ;;
    --dmax-min) DMAX_MIN="$2"; shift 2 ;;
    --dmax-max) DMAX_MAX="$2"; shift 2 ;;
    --early-stop-margin) EARLY_STOP_MARGIN="$2"; shift 2 ;;
    --static-warm-spec) STATIC_WARM_SPEC="$2"; shift 2 ;;
    --hot-demote-spec) HOT_DEMOTE_SPEC="$2"; shift 2 ;;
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
  --env "GGML_MMID_CCD_GROUPS=${CCD_GROUPS}"
  --env "LLAMA_MTP_VOCAB_SHORTLIST=${SHORTLIST}"
)
if [[ -n "$DRAFT_LM_HEAD_Q4" && "$DRAFT_LM_HEAD_Q4" != "0" ]]; then
  ENV_ARGS+=(--env "LLAMA_MTP_DRAFT_LM_HEAD_Q4=${DRAFT_LM_HEAD_Q4}")
fi
if [[ "$GPU_ARGMAX" != "0" ]]; then
  ENV_ARGS+=(--env "LLAMA_MTP_GPU_ARGMAX=${GPU_ARGMAX}")
fi
if [[ "$DRAFT_KV_WINDOW" != "0" ]]; then
  ENV_ARGS+=(--env "LLAMA_MTP_DRAFT_KV_WINDOW=${DRAFT_KV_WINDOW}")
  ENV_ARGS+=(--env "LLAMA_MTP_DRAFT_KV_SINKS=${DRAFT_KV_SINKS}")
fi
if [[ "$ADAPTIVE_DMAX" != "0" ]]; then
  ENV_ARGS+=(--env "LLAMA_MTP_ADAPTIVE_DMAX=${ADAPTIVE_DMAX}")
  ENV_ARGS+=(--env "LLAMA_MTP_DMAX_MIN=${DMAX_MIN}")
  ENV_ARGS+=(--env "LLAMA_MTP_DMAX_MAX=${DMAX_MAX}")
fi
if [[ -n "$EARLY_STOP_MARGIN" ]]; then
  ENV_ARGS+=(--env "LLAMA_MTP_EARLY_STOP_MARGIN=${EARLY_STOP_MARGIN}")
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

echo "================================================================"
echo "TRACK P BENCH: $LABEL (model=$(basename "$MODEL"), mtp=$(basename "$MTP"), spec=${SPEC_TYPE}, ctx=${CTX}, p=${PARALLEL}, ub=${UBATCH}, kv=${KV_K}/${KV_V}, dkv=${DRAFT_KV_K:-f16}/${DRAFT_KV_V:-f16}, sl=${SHORTLIST}, q4head=${DRAFT_LM_HEAD_Q4:-off}, gargmax=${GPU_ARGMAX}, dwin=${DRAFT_KV_WINDOW}, admax=${ADAPTIVE_DMAX}[${DMAX_MIN}..${DMAX_MAX}], esm=${EARLY_STOP_MARGIN:-off}, dmax=${DRAFT_MAX}, pmin=${DRAFT_P_MIN}, ubd=${DRAFT_UBATCH}, warm=${STATIC_WARM_SPEC:-none}, bind=${OMP_BIND}, ccd=${CCD_GROUPS}, cache_ram=${CACHE_RAM}M)"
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
grep -E "ROCm0 model buffer|ROCm0 KV buffer|ROCm0 compute buffer|ROCm_Host compute buffer|sched_reserve: graph|prefill async expert prefetch|static warm|draft lm_head|draft acceptance|statistics        draft-mtp|graph reallocs|graphs reused|splits =|GGML_SCHED_PROFILE" \
  "$OUT_DIR/${LABEL}.server.log" | tail -n 35 || true
