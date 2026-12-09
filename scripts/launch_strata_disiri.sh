#!/usr/bin/env bash
# Launch our model-independent Strata-like HIP engine on DISIRI (Radeon AI PRO R9700 + Ryzen 9 9950X)
#
# Track G Production Defaults (DB33-Blend50 125B Mixed-Precision Dual-Band, eager 3-slot ZC + shared-expert overlap + ubd=256):
#   DUAL_BAND=1  CTX=65536  PARALLEL=1  KV_TYPE=q8_0  HYBRID_CACHE_MIB=0  DRAFT_MAX=3  DRAFT_UBATCH=256
#   -> 33.4% UD-IQ4_XS (50/50 blended merged8k+coding EPF1) + 66.6% IQ3_S ROCm_Host, -72.3% KLD vs IQ3_S,
#      3-slot zero-copy prefill (~1,238 / 1,479 / 1,242 t/s @ 962/7.7K/46.8K), ~72.8 t/s synth / 68.0 t/s real-task / 73.7 t/s coding decode,
#      33.3 GiB Host RSS, 30,984 MiB peak VRAM (1,640 MiB headroom).
#
# Alternate verified profiles (via environment overrides):
#   2-Slot Concurrent (32K/slot x 2, 3-slot ZC):   CTX=65536 PARALLEL=2 NO_KV_UNIFIED=1
#   Extended 96K (3-slot ZC with ubd=256, q8_0):   CTX=98304 PARALLEL=1 KV_TYPE=q8_0
#   In-Graph Hybrid (DB33, 2048 MiB, 70.4 coding): HYBRID_CACHE_MIB=2048 HYBRID_CPU_SHARE=0 CTX=32768
#   In-Graph Pure Dynamic Cache (IQ3_S, 78.8 t/s): DUAL_BAND=0 CACHE_MIB=22272 CPU_SHARE=0 CTX=16384
#   Dynamic Cache Decode (IQ3_S, mmap, 1-slot):    DUAL_BAND=0 CACHE_MIB=22272 CTX=16384
#   Dynamic Cache Prefill (IQ3_S, mmap, 2-slot):   DUAL_BAND=0 CACHE_MIB=21504 CTX=16384
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
VENV="$ROOT/.venv"
ROCM_DEVEL="$VENV/lib/python3.12/site-packages/_rocm_sdk_devel"
ROCM_CORE="$VENV/lib/python3.12/site-packages/_rocm_sdk_core"
ROCM_LIBS="$VENV/lib/python3.12/site-packages/_rocm_sdk_libraries_gfx120X_all"
export LD_LIBRARY_PATH="$ROCM_LIBS/lib:$ROCM_CORE/lib:$ROCM_DEVEL/lib:${LD_LIBRARY_PATH:-}"

DEFAULT_CACHE_MODEL="/home/asens/Models/qwen3.8-flash-next-iq3s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
DEFAULT_DB_MODEL="/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused-00001-of-00002.gguf"
MTP="${MTP:-/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf}"
PROFILE="${LLAMA_MOE_CACHE_PROFILE:-$ROOT/profiles/qwen38_iq3s.epf1}"

DUAL_BAND="${DUAL_BAND:-1}"
if [[ -n "${MODEL:-}" ]]; then
  : # honor explicit MODEL override
elif [[ "$DUAL_BAND" == "1" && -f "$DEFAULT_DB_MODEL" ]]; then
  MODEL="$DEFAULT_DB_MODEL"
else
  MODEL="$DEFAULT_CACHE_MODEL"
fi

LOAD_MODE="${LOAD_MODE:-none}"
HYBRID_CACHE_MIB="${HYBRID_CACHE_MIB:-0}"
HYBRID_CPU_SHARE="${HYBRID_CPU_SHARE:-0}"
CACHE_MIB="${CACHE_MIB:-22272}"
CPU_SHARE="${CPU_SHARE:-0.95}"
CTX="${CTX:-65536}"
PARALLEL="${PARALLEL:-1}"
KV_TYPE="${KV_TYPE:-q8_0}"
THREADS="${THREADS:-16}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
DRAFT_MAX="${DRAFT_MAX:-3}"
DRAFT_P_MIN="${DRAFT_P_MIN:-0.0}"
DRAFT_UBATCH="${DRAFT_UBATCH:-256}"

# Optional production endpoint flags (set to empty string to omit)
API_KEY_FILE="${API_KEY_FILE:-}"
ALIAS="${ALIAS:-}"
REASONING_FORMAT="${REASONING_FORMAT:-deepseek}"
REASONING_BUDGET="${REASONING_BUDGET:-512}"
SLOT_SIMILARITY="${SLOT_SIMILARITY:-0.50}"
CACHE_RAM="${CACHE_RAM:-0}"
CTX_CHECKPOINTS="${CTX_CHECKPOINTS:-2}"
NO_KV_UNIFIED="${NO_KV_UNIFIED:-0}"
NO_CONTEXT_SHIFT="${NO_CONTEXT_SHIFT:-0}"
CACHE_REUSE="${CACHE_REUSE:-}"
LOG_VERBOSITY="${LOG_VERBOSITY:-4}"

export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"

MOE_ARGS=()
if [[ "$DUAL_BAND" == "1" ]]; then
  if [[ "$LOAD_MODE" == "none" ]]; then
    # Contiguous ROCm_Host (hipHostMalloc) cold slab + lazy mmap PLE: faster load, faster prefill, flat ~32.7 GiB RSS
    export LLAMA_PIN_COLD_EXPERTS="${LLAMA_PIN_COLD_EXPERTS:-0}"
    MOE_ARGS+=(-ot "_exps_cold=CPU,per_layer_token_embd=CPU" --load-mode none -lzm on)
  else
    export LLAMA_PIN_COLD_EXPERTS="${LLAMA_PIN_COLD_EXPERTS:-1}"
    MOE_ARGS+=(-ot "_exps_cold=CPU,per_layer_token_embd=CPU" --load-mode "$LOAD_MODE" -lzm on)
  fi
  if [[ "$HYBRID_CACHE_MIB" != "0" ]]; then
    if [[ "$LOAD_MODE" != "none" ]]; then
      export LLAMA_MOE_CACHE_DISJOINT="${LLAMA_MOE_CACHE_DISJOINT:-1}"
    fi
    MOE_ARGS+=(--moe-cache-mib "$HYBRID_CACHE_MIB" --moe-cache-cpu-share "$HYBRID_CPU_SHARE")
  fi
else
  if [[ -f "$PROFILE" ]]; then
    export LLAMA_MOE_CACHE_PROFILE="$PROFILE"
  fi
  if [[ "$CPU_SHARE" == "0" || "$CPU_SHARE" == "0.0" ]]; then
    # HIP In-Graph MoE cache mode (ROCm_Host pinned experts, ~50 GiB RSS, exploratory/fast IQ3_S decode)
    MOE_ARGS+=(-cmoe --moe-cache-mib "$CACHE_MIB" --moe-cache-cpu-share 0 --load-mode none -lzm on -ot "per_layer_token_embd=CPU")
  else
    export LLAMA_MOE_CACHE_DISJOINT="${LLAMA_MOE_CACHE_DISJOINT:-1}"
    MOE_ARGS+=(-cmoe --moe-cache-mib "$CACHE_MIB" --moe-cache-cpu-share "$CPU_SHARE" -ot "per_layer_token_embd=CPU")
  fi
fi

EXTRA_ARGS=()
if [[ -n "$MTP" && -f "$MTP" ]]; then
  EXTRA_ARGS+=(-md "$MTP" --spec-type draft-mtp --spec-draft-n-max "$DRAFT_MAX" --spec-draft-p-min "$DRAFT_P_MIN")
  if [[ -n "$DRAFT_UBATCH" && "$DRAFT_UBATCH" != "0" ]]; then
    EXTRA_ARGS+=(--spec-draft-n-ubatch "$DRAFT_UBATCH")
  fi
fi
if [[ -n "$API_KEY_FILE" ]]; then
  EXTRA_ARGS+=(--api-key-file "$API_KEY_FILE")
fi
if [[ -n "$ALIAS" ]]; then
  EXTRA_ARGS+=(--alias "$ALIAS")
fi
if [[ -n "$REASONING_FORMAT" && "$REASONING_FORMAT" != "none" ]]; then
  EXTRA_ARGS+=(--reasoning-format "$REASONING_FORMAT")
fi
if [[ -n "$REASONING_BUDGET" ]]; then
  EXTRA_ARGS+=(--reasoning-budget "$REASONING_BUDGET")
fi
if [[ -n "$SLOT_SIMILARITY" ]]; then
  EXTRA_ARGS+=(--slot-prompt-similarity "$SLOT_SIMILARITY")
fi
if [[ -n "$CACHE_RAM" ]]; then
  EXTRA_ARGS+=(--cache-ram "$CACHE_RAM")
fi
if [[ -n "$CTX_CHECKPOINTS" ]]; then
  EXTRA_ARGS+=(--ctx-checkpoints "$CTX_CHECKPOINTS")
fi
if [[ "$NO_KV_UNIFIED" == "1" ]]; then
  EXTRA_ARGS+=(--no-kv-unified)
fi
if [[ "$NO_CONTEXT_SHIFT" == "1" ]]; then
  EXTRA_ARGS+=(--no-context-shift)
fi
if [[ -n "$CACHE_REUSE" ]]; then
  EXTRA_ARGS+=(--cache-reuse "$CACHE_REUSE")
fi
if [[ -n "$LOG_VERBOSITY" ]]; then
  EXTRA_ARGS+=(-lv "$LOG_VERBOSITY")
fi

exec "$ROOT/build-hip/bin/llama-server" \
  -m "$MODEL" \
  --device ROCm0 --split-mode none \
  -ngl 999 \
  "${MOE_ARGS[@]}" \
  --fit off -fa on -ctk "$KV_TYPE" -ctv "$KV_TYPE" \
  --parallel "$PARALLEL" \
  -c "$CTX" -t "$THREADS" -b 2048 -ub 2048 \
  --jinja --metrics \
  --host "$HOST" --port "$PORT" \
  "${EXTRA_ARGS[@]}" \
  "$@"
