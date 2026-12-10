#!/usr/bin/env bash
# Standardized Track J benchmark runner covering:
#   - J1: MTP draft lm_head acceleration & ctx_dft dual-graph reuse
#   - J2: Non-uniform per-layer hot band & RDNA4 IQ3_XXS optimization
#   - J3: RDNA4 quantize_q8_1 reuse & qwen4exp micro-op fusion
#   - J4: Extended context (1x160K q8_0, 1x256K q4_0) & agentic --cache-ram
#   - J5: 2x64K multi-agent Zen 5 AVX-512 ny=6..8 cold-band kernels
#
# Examples:
#   ./bench_j.sh --label j0_baseline_64k --prompts "512 4096 24576"
#   ./bench_j.sh --label j1_mtp_iq4xs_lmhead --mtp /home/asens/Models/.../mtp-IQ4_NL-lmhead-IQ4_XS.gguf
#   ./bench_j.sh --label j4_ctx_160k_q8 --ctx 163840 --prompts "512 4096 24576 65536 140000"
#   ./bench_j.sh --label j4_ctx_256k_q4 --ctx 262144 --kv-k q4_0 --kv-v q4_0 --prompts "512 4096 24576 65536 200000"
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
PY="$ROOT/.venv/bin/python"
BENCH="$ROOT/tools/bench_server.py"
SRV="$ROOT/build-hip/bin/llama-server"

MODEL="/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused-00001-of-00002.gguf"
MTP="/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf"
OUT_DIR="$ROOT/handoff_j/results"
mkdir -p "$OUT_DIR"

LABEL=""
CTX="65536"
PARALLEL="1"
KV_K="q8_0"
KV_V="q8_0"
THREADS="16"
OMP_BIND="close"
STATIC_WARM_MIB="0"
CACHE_RAM="0"
NO_KV_UNIFIED="0"
PROMPTS="512 4096 24576"
N_PREDICT="512"
DRAFT_MAX="3"
DRAFT_P_MIN="0.0"
DRAFT_UBATCH="256"
HIP_GRAPH_DEBUG="0"
SCHED_PROFILE="0"
PORT="8096"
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
    --threads) THREADS="$2"; shift 2 ;;
    --omp-bind) OMP_BIND="$2"; shift 2 ;;
    --static-warm-mib) STATIC_WARM_MIB="$2"; shift 2 ;;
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
  --env "LLAMA_PIN_COLD_EXPERTS=0"
  --env "OMP_PROC_BIND=${OMP_BIND}"
  --env "OMP_PLACES=cores"
)
if [[ "$STATIC_WARM_MIB" != "0" ]]; then
  ENV_ARGS+=(--env "LLAMA_DUAL_BAND_STATIC_WARM_MIB=${STATIC_WARM_MIB}")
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

echo "================================================================"
echo "TRACK J BENCH: $LABEL (model=$(basename "$MODEL"), mtp=$(basename "$MTP"), ctx=${CTX}, p=${PARALLEL}, kv=${KV_K}/${KV_V}, dmax=${DRAFT_MAX}, ubd=${DRAFT_UBATCH}, cache_ram=${CACHE_RAM} MiB)"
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
     -md "$MTP" --spec-type draft-mtp --spec-draft-n-max "$DRAFT_MAX" --spec-draft-p-min "$DRAFT_P_MIN" \
     --spec-draft-n-ubatch "$DRAFT_UBATCH" \
     --device ROCm0 --split-mode none -ngl 999 \
     -ot "_exps_cold=CPU,per_layer_token_embd=CPU" --load-mode none -lzm on \
     --fit off -fa on -ctk "$KV_K" -ctv "$KV_V" \
     -c "$CTX" -b 2048 -ub 2048 --parallel "$PARALLEL" -t "$THREADS" \
     --cache-ram "$CACHE_RAM" --ctx-checkpoints 2 --slot-prompt-similarity 0.50 \
     "${SERVER_EXTRA[@]}" \
     "${EXTRA_SERVER_ARGS[@]}" \
  | tee "$OUT_DIR/${LABEL}.result.txt"

echo "--- VRAM, Prefetch, Realloc & MTP Summary ---"
grep -E "ROCm0 model buffer|ROCm0 KV buffer|ROCm0 compute buffer|prefill async expert prefetch|static warm|draft acceptance|statistics        draft-mtp|graph reallocs|GGML_SCHED_PROFILE" \
  "$OUT_DIR/${LABEL}.server.log" | tail -n 25 || true
