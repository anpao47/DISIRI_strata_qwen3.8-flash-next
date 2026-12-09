#!/usr/bin/env bash
# Standardized Track H benchmark runner for DB33-Blend50 CPU cold-band tuning,
# zero-repack static warm VRAM slice, extended context (96K/128K), and 2x64K dual-slot.
#
# Examples:
#   ./bench_h.sh --label h0_t12_close --threads 12 --omp-bind close --prompts "512 4096 24576"
#   ./bench_h.sh --label h2_warm_1024_64k --static-warm-mib 1024 --ctx 65536 --prompts "512 4096 24576"
#   ./bench_h.sh --label h3_db33_1x128k_q8 --ctx 131072 --parallel 1 --prompts "512 4096 24576 65536"
#   ./bench_h.sh --label h3_db33_2x64k_q8_f16d --ctx 131072 --parallel 2 --no-kv-unified --prompts "512 4096 24576"
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
PY="$ROOT/.venv/bin/python"
BENCH="$ROOT/tools/bench_server.py"
SRV="$ROOT/build-hip/bin/llama-server"

DB33_MODEL="/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused-00001-of-00002.gguf"
MTP="/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
OUT_DIR="$ROOT/handoff_h/results"
mkdir -p "$OUT_DIR"

LABEL=""
CTX="65536"
PARALLEL="1"
KV_K="q8_0"
KV_V="q8_0"
CTKD=""
CTVD=""
THREADS="16"
OMP_BIND="close"
STATIC_WARM_MIB="0"
NO_KV_UNIFIED="0"
PROMPTS="512 4096 24576"
N_PREDICT="512"
DRAFT_MAX="3"
DRAFT_P_MIN="0.0"
DRAFT_UBATCH="256"
PORT="8096"
EXTRA_SERVER_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --label) LABEL="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    --kv-type) KV_K="$2"; KV_V="$2"; shift 2 ;;
    --ctk) KV_K="$2"; shift 2 ;;
    --ctv) KV_V="$2"; shift 2 ;;
    --ctkd) CTKD="$2"; shift 2 ;;
    --ctvd) CTVD="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --omp-bind) OMP_BIND="$2"; shift 2 ;;
    --static-warm-mib) STATIC_WARM_MIB="$2"; shift 2 ;;
    --no-kv-unified) NO_KV_UNIFIED="1"; shift 1 ;;
    --prompts) PROMPTS="$2"; shift 2 ;;
    --n-predict) N_PREDICT="$2"; shift 2 ;;
    --draft-max) DRAFT_MAX="$2"; shift 2 ;;
    --draft-p-min) DRAFT_P_MIN="$2"; shift 2 ;;
    --draft-ubatch) DRAFT_UBATCH="$2"; shift 2 ;;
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
for var in OMP_WAIT_POLICY LLAMA_PREFILL_PREFETCH LLAMA_PREFILL_ZEROCOPY LLAMA_DUAL_BAND_WARM_EXPERTS; do
  if [[ -n "${!var:-}" ]]; then
    ENV_ARGS+=(--env "${var}=${!var}")
  fi
done

SERVER_EXTRA=()
if [[ -n "$CTKD" ]]; then
  SERVER_EXTRA+=(-ctkd "$CTKD")
fi
if [[ -n "$CTVD" ]]; then
  SERVER_EXTRA+=(-ctvd "$CTVD")
fi
if [[ "$NO_KV_UNIFIED" == "1" ]]; then
  SERVER_EXTRA+=(--no-kv-unified)
fi

echo "================================================================"
echo "TRACK H BENCH: $LABEL (ctx=${CTX}, p=${PARALLEL}, kv=${KV_K}/${KV_V}, dkv=${CTKD:-f16}/${CTVD:-f16}, t=${THREADS}, bind=${OMP_BIND}, warm=${STATIC_WARM_MIB} MiB, ubd=${DRAFT_UBATCH})"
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
  -- "$SRV" -lv 4 -m "$DB33_MODEL" \
     -md "$MTP" --spec-type draft-mtp --spec-draft-n-max "$DRAFT_MAX" --spec-draft-p-min "$DRAFT_P_MIN" \
     --spec-draft-n-ubatch "$DRAFT_UBATCH" \
     --device ROCm0 --split-mode none -ngl 999 \
     -ot "_exps_cold=CPU,per_layer_token_embd=CPU" --load-mode none -lzm on \
     --fit off -fa on -ctk "$KV_K" -ctv "$KV_V" \
     -c "$CTX" -b 2048 -ub 2048 --parallel "$PARALLEL" -t "$THREADS" \
     --cache-ram 0 --ctx-checkpoints 2 --slot-prompt-similarity 0.50 \
     "${SERVER_EXTRA[@]}" \
     "${EXTRA_SERVER_ARGS[@]}" \
  | tee "$OUT_DIR/${LABEL}.result.txt"

echo "--- VRAM, KV, RS, Prefetch & MTP Summary ---"
grep -E "KV buffer size|RS buffer size|ROCm0 model buffer|ROCm0 compute buffer|prefill async expert prefetch|static warm|draft acceptance" \
  "$OUT_DIR/${LABEL}.server.log" | tail -n 20 || true
