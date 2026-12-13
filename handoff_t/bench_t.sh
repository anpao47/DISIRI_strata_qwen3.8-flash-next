#!/usr/bin/env bash
# Track T benchmark wrapper around tools/bench_server.py for STRATA-DISIRI.
#
# Defaults to Track S production baseline: DB33-Blend50-Fused + MTP-shared-IQ4_NL-exps-Fused,
# ROCm0 exclusive, GGML_SCHED_MAPPED_SPLIT=1, GGML_CUDA_FUSE_HC_PRE_WUP=1,
# LLAMA_MTP_VOCAB_SHORTLIST=98304, LLAMA_MTP_GPU_ARGMAX=1, LLAMA_MTP_DEV_DRAFT_H=1,
# LLAMA_MTP_DRAFT_KV_WINDOW=4096, LLAMA_MTP_DRAFT_KV_SINKS=256,
# GGML_MMID_CCD_GROUPS=-1, --load-mode none -lzm on.
#
# Examples:
#   ./bench_t.sh --label t1_1_dense_fuse --global-warm-mib 2580 --global-warm-epf1 /home/asens/Projects/STRATA/profiles/qwen38_125b_blend50_coding_merged8k.epf1 --draft-max 4 --draft-lm-head-q4 q4_0 --hip-graph-debug
#   ./bench_t.sh --label t1_2_dev_loop --global-warm-mib 2580 --global-warm-epf1 /home/asens/Projects/STRATA/profiles/qwen38_125b_blend50_coding_merged8k.epf1 --dev-mtp-loop 1 --draft-max 4 --draft-lm-head-q4 q4_0 --hip-graph-debug
#   ./bench_t.sh --label t2_1_spec_beam --global-warm-mib 2500 --global-warm-epf1 /home/asens/Projects/STRATA/profiles/qwen38_125b_blend50_coding_merged8k.epf1 --spec-branches 2 --draft-max 4 --draft-lm-head-q4 q4_0 --hip-graph-debug
#   ./bench_t.sh --label t2_2_distill_s2 --mtp /home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS2.gguf --global-warm-mib 2580 --global-warm-epf1 /home/asens/Projects/STRATA/profiles/qwen38_125b_blend50_coding_merged8k.epf1 --draft-max 6 --adaptive-dmax 1 --draft-lm-head-q4 q4_0
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
PY="$ROOT/.venv/bin/python"
SRV="$ROOT/build-hip/bin/llama-server"
BENCH="$ROOT/tools/bench_server.py"
OUT_DIR="$ROOT/handoff_t/results"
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
DEV_DRAFT_H="1"
DEV_MTP_LOOP=""
SPEC_BRANCHES=""
FUSE_DENSE_PAIR=""
DRAFT_KV_WINDOW="4096"
DRAFT_KV_SINKS="256"
ADAPTIVE_DMAX="0"
DMAX_MIN="2"
DMAX_MAX="6"
HYBRID_NGRAM="0"
HYBRID_NGRAM_MIN="4"
HYBRID_NGRAM_MAX="12"
HYBRID_NGRAM_CORPUS=""
HYBRID_CHAIN=""
MAPPED_SPLIT="1"
FUSE_HC_PRE_WUP="1"
GLOBAL_WARM_MIB=""
GLOBAL_WARM_EPF1=""
ADAPTIVE_WARM=""
STATIC_WARM_SPEC=""
SPEC_TYPE="draft-mtp"
CACHE_RAM="0"
NO_KV_UNIFIED="0"
PROMPTS="512 4096 24576"
N_PREDICT="256"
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
    --dev-draft-h) DEV_DRAFT_H="$2"; shift 2 ;;
    --dev-mtp-loop) DEV_MTP_LOOP="$2"; shift 2 ;;
    --spec-branches) SPEC_BRANCHES="$2"; shift 2 ;;
    --fuse-dense-pair) FUSE_DENSE_PAIR="$2"; shift 2 ;;
    --draft-kv-window) DRAFT_KV_WINDOW="$2"; shift 2 ;;
    --draft-kv-sinks) DRAFT_KV_SINKS="$2"; shift 2 ;;
    --adaptive-dmax) ADAPTIVE_DMAX="$2"; shift 2 ;;
    --dmax-min) DMAX_MIN="$2"; shift 2 ;;
    --dmax-max) DMAX_MAX="$2"; shift 2 ;;
    --hybrid-ngram) HYBRID_NGRAM="$2"; shift 2 ;;
    --hybrid-ngram-min) HYBRID_NGRAM_MIN="$2"; shift 2 ;;
    --hybrid-ngram-max) HYBRID_NGRAM_MAX="$2"; shift 2 ;;
    --hybrid-ngram-corpus) HYBRID_NGRAM_CORPUS="$2"; shift 2 ;;
    --hybrid-chain) HYBRID_CHAIN="$2"; shift 2 ;;
    --mapped-split) MAPPED_SPLIT="$2"; shift 2 ;;
    --fuse-hc-pre-wup) FUSE_HC_PRE_WUP="$2"; shift 2 ;;
    --global-warm-mib) GLOBAL_WARM_MIB="$2"; shift 2 ;;
    --global-warm-epf1) GLOBAL_WARM_EPF1="$2"; shift 2 ;;
    --adaptive-warm) ADAPTIVE_WARM="$2"; shift 2 ;;
    --static-warm-spec) STATIC_WARM_SPEC="$2"; shift 2 ;;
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
  --env "GGML_SCHED_MAPPED_SPLIT=${MAPPED_SPLIT}"
  --env "GGML_CUDA_FUSE_HC_PRE_WUP=${FUSE_HC_PRE_WUP}"
  --env "LLAMA_MTP_VOCAB_SHORTLIST=${SHORTLIST}"
  --env "LLAMA_MTP_DEV_DRAFT_H=${DEV_DRAFT_H}"
)
if [[ -n "$DRAFT_LM_HEAD_Q4" && "$DRAFT_LM_HEAD_Q4" != "0" ]]; then
  ENV_ARGS+=(--env "LLAMA_MTP_DRAFT_LM_HEAD_Q4=${DRAFT_LM_HEAD_Q4}")
fi
if [[ "$GPU_ARGMAX" != "0" ]]; then
  ENV_ARGS+=(--env "LLAMA_MTP_GPU_ARGMAX=${GPU_ARGMAX}")
fi
if [[ -n "$DEV_MTP_LOOP" ]]; then
  ENV_ARGS+=(--env "LLAMA_MTP_DEV_LOOP=${DEV_MTP_LOOP}")
fi
if [[ -n "$SPEC_BRANCHES" ]]; then
  ENV_ARGS+=(--env "LLAMA_MTP_SPEC_BRANCHES=${SPEC_BRANCHES}")
fi
if [[ -n "$FUSE_DENSE_PAIR" ]]; then
  ENV_ARGS+=(--env "GGML_CUDA_FUSE_DENSE_PAIR=${FUSE_DENSE_PAIR}")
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
if [[ "$HYBRID_NGRAM" != "0" ]]; then
  ENV_ARGS+=(--env "LLAMA_MTP_HYBRID_NGRAM=${HYBRID_NGRAM}")
  ENV_ARGS+=(--env "LLAMA_MTP_HYBRID_NGRAM_MIN=${HYBRID_NGRAM_MIN}")
  ENV_ARGS+=(--env "LLAMA_MTP_HYBRID_NGRAM_MAX=${HYBRID_NGRAM_MAX}")
fi
if [[ -n "$HYBRID_NGRAM_CORPUS" ]]; then
  ENV_ARGS+=(--env "LLAMA_MTP_HYBRID_NGRAM_CORPUS=${HYBRID_NGRAM_CORPUS}")
fi
if [[ -n "$HYBRID_CHAIN" ]]; then
  ENV_ARGS+=(--env "LLAMA_MTP_HYBRID_CHAIN=${HYBRID_CHAIN}")
fi
if [[ -n "$GLOBAL_WARM_MIB" ]]; then
  ENV_ARGS+=(--env "LLAMA_DUAL_BAND_GLOBAL_WARM_MIB=${GLOBAL_WARM_MIB}")
fi
if [[ -n "$GLOBAL_WARM_EPF1" ]]; then
  ENV_ARGS+=(--env "LLAMA_DUAL_BAND_GLOBAL_WARM_EPF1=${GLOBAL_WARM_EPF1}")
fi
if [[ -n "$ADAPTIVE_WARM" ]]; then
  ENV_ARGS+=(--env "LLAMA_DUAL_BAND_ADAPTIVE_WARM=${ADAPTIVE_WARM}")
fi
if [[ -n "$STATIC_WARM_SPEC" ]]; then
  ENV_ARGS+=(--env "LLAMA_DUAL_BAND_STATIC_WARM_SPEC=${STATIC_WARM_SPEC}")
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
echo "TRACK T BENCH: $LABEL (model=$(basename "$MODEL"), mtp=$(basename "$MTP"), ctx=${CTX}, p=${PARALLEL}, ub=${UBATCH}, kv=${KV_K}/${KV_V}, dkv=${DRAFT_KV_K:-f16}/${DRAFT_KV_V:-f16}, q4head=${DRAFT_LM_HEAD_Q4:-off}, admax=${ADAPTIVE_DMAX}[${DMAX_MIN}..${DMAX_MAX}], hngram=${HYBRID_NGRAM}[${HYBRID_NGRAM_MIN}..${HYBRID_NGRAM_MAX}], chain=${HYBRID_CHAIN:-default}, branches=${SPEC_BRANCHES:-1}, devloop=${DEV_MTP_LOOP:-default}, densepair=${FUSE_DENSE_PAIR:-default}, gwarm=${GLOBAL_WARM_MIB:-none}, warm=${STATIC_WARM_SPEC:-none}, dmax=${DRAFT_MAX}, bind=${OMP_BIND}, cache_ram=${CACHE_RAM}M)"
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
grep -E "ROCm0 model buffer|ROCm0 KV buffer|ROCm0 compute buffer|ROCm_Host compute buffer|ROCm0 RS buffer|sched_reserve: graph|prefill async expert prefetch|static warm|global warm|adaptive warm|draft lm_head|draft acceptance|statistics        draft-mtp|graph reallocs|graphs reused|splits =|GGML_SCHED_PROFILE" \
  "$OUT_DIR/${LABEL}.server.log" | tail -n 35 || true
