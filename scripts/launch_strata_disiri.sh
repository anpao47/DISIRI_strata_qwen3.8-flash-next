#!/usr/bin/env bash
# Launch our model-independent Strata-like HIP engine on DISIRI (Radeon AI PRO R9700 + Ryzen 9 9950X)
#
# Track K Production Defaults (DB33-Blend50 125B Mixed-Precision Dual-Band, IQ4_NL-Fused MTP, KV-only MTP + rotated-KV fast path + shortlist=98304, RDNA4 MMVQ/MMQ fast-neg + qwen4exp micro-op fusions + selective full-layer GPU warm):
#   PROFILE=speed-64k  (default) -> 1x64K, 3-slot ZC, warm=0:341,47:341,2:341, 73.04 t/s prod (6/6), 78.51 t/s coding (86.14 peak), 31,885 MiB VRAM, 36.0 GiB RSS (cache-ram 3072)
#   PROFILE=ctx-96k              -> 1x96K, 3-slot ZC, ~30,450 MiB VRAM
#   PROFILE=ctx-128k             -> 1x128K, 3-slot ZC, ~31,290 MiB VRAM
#   PROFILE=ctx-160k             -> 1x160K, q8_0/q8_0, 3-slot ZC, 1,271/1,303/1,161/821 t/s pp, 79.8/76.5/63.9/40.3 t/s tg @ 153K, 31,341 MiB VRAM (-ub 1024, ubd=64)
#   PROFILE=ctx-256k             -> 1x256K native, q4_0/q4_0, 3-slot ZC, 65.98 t/s prod (6/6), 233K needle PASS @ 31,998 MiB VRAM (-ub 1024, ubd=64)
#   PROFILE=dual-2x64k           -> 2x64K dedicated slots, 3-slot ZC, warm=0:341, 99.82 t/s (512g) / 104.08 t/s (256g) combined 2-slot decode, 32,076 MiB VRAM, 35.3 GiB RSS
#
# Alternate verified profiles (via environment overrides):
#   2-Slot Concurrent (32K/slot x 2, 3-slot ZC):   CTX=65536 PARALLEL=2 NO_KV_UNIFIED=1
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
DEFAULT_MTP_IQ4NL="/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf"
DEFAULT_MTP_Q8="/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
if [[ -n "${MTP:-}" ]]; then
  : # honor explicit MTP override
elif [[ -f "$DEFAULT_MTP_IQ4NL" ]]; then
  MTP="$DEFAULT_MTP_IQ4NL"
else
  MTP="$DEFAULT_MTP_Q8"
fi
EPF_PROFILE="${LLAMA_MOE_CACHE_PROFILE:-$ROOT/profiles/qwen38_iq3s.epf1}"

# Named runtime profiles (explicit CTX / PARALLEL / KV_TYPE / DRAFT_KV_TYPE / UBATCH / DRAFT_UBATCH / CACHE_RAM / NO_KV_UNIFIED env vars override profile defaults)
PROFILE="${PROFILE:-speed-64k}"
PROF_KV_TYPE="q8_0"
PROF_DRAFT_KV_TYPE=""
PROF_UBATCH=2048
PROF_DRAFT_UBATCH=256
PROF_CACHE_RAM=2048
PROF_STATIC_WARM_SPEC=""
case "$PROFILE" in
  speed-64k)
    PROF_CTX=65536;  PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_CACHE_RAM=3072; PROF_STATIC_WARM_SPEC="0:341,47:341,2:341" ;;
  ctx-96k)
    PROF_CTX=98304;  PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_CACHE_RAM=2048 ;;
  ctx-128k)
    PROF_CTX=131072; PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_CACHE_RAM=2048 ;;
  ctx-160k)
    PROF_CTX=163840; PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_KV_TYPE="q8_0"; PROF_DRAFT_KV_TYPE="q8_0"; PROF_UBATCH=1024; PROF_DRAFT_UBATCH=64; PROF_CACHE_RAM=0 ;;
  ctx-256k)
    PROF_CTX=262144; PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_KV_TYPE="q4_0"; PROF_DRAFT_KV_TYPE="q4_0"; PROF_UBATCH=1024; PROF_DRAFT_UBATCH=64; PROF_CACHE_RAM=0 ;;
  dual-2x64k)
    PROF_CTX=131072; PROF_PARALLEL=2; PROF_NO_KV_UNIFIED=1; PROF_CACHE_RAM=2048; PROF_STATIC_WARM_SPEC="0:341" ;;
  *)
    echo "ERROR: unknown PROFILE='$PROFILE' (expected speed-64k, ctx-96k, ctx-128k, ctx-160k, ctx-256k, or dual-2x64k)" >&2
    exit 1 ;;
esac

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
CTX="${CTX:-$PROF_CTX}"
PARALLEL="${PARALLEL:-$PROF_PARALLEL}"
KV_TYPE="${KV_TYPE:-$PROF_KV_TYPE}"
DRAFT_KV_TYPE="${DRAFT_KV_TYPE:-$PROF_DRAFT_KV_TYPE}"
UBATCH="${UBATCH:-$PROF_UBATCH}"
THREADS="${THREADS:-16}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
DRAFT_MAX="${DRAFT_MAX:-3}"
DRAFT_P_MIN="${DRAFT_P_MIN:-0.0}"
DRAFT_UBATCH="${DRAFT_UBATCH:-$PROF_DRAFT_UBATCH}"

# Optional production endpoint flags (set to empty string to omit)
API_KEY_FILE="${API_KEY_FILE:-}"
ALIAS="${ALIAS:-}"
REASONING_FORMAT="${REASONING_FORMAT:-deepseek}"
REASONING_BUDGET="${REASONING_BUDGET:-512}"
SLOT_SIMILARITY="${SLOT_SIMILARITY:-0.50}"
CACHE_RAM="${CACHE_RAM:-$PROF_CACHE_RAM}"
CTX_CHECKPOINTS="${CTX_CHECKPOINTS:-2}"
NO_KV_UNIFIED="${NO_KV_UNIFIED:-$PROF_NO_KV_UNIFIED}"
NO_CONTEXT_SHIFT="${NO_CONTEXT_SHIFT:-0}"
CACHE_REUSE="${CACHE_REUSE:-}"
LOG_VERBOSITY="${LOG_VERBOSITY:-4}"

export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export LLAMA_MTP_VOCAB_SHORTLIST="${LLAMA_MTP_VOCAB_SHORTLIST:-98304}"
STATIC_WARM_SPEC="${STATIC_WARM_SPEC-${LLAMA_DUAL_BAND_STATIC_WARM_SPEC-$PROF_STATIC_WARM_SPEC}}"
if [[ "$DUAL_BAND" == "1" && "$HYBRID_CACHE_MIB" == "0" && -n "$STATIC_WARM_SPEC" ]]; then
  export LLAMA_DUAL_BAND_STATIC_WARM_SPEC="$STATIC_WARM_SPEC"
fi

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
  if [[ -f "$EPF_PROFILE" ]]; then
    export LLAMA_MOE_CACHE_PROFILE="$EPF_PROFILE"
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
  if [[ -n "$DRAFT_KV_TYPE" ]]; then
    EXTRA_ARGS+=(-ctkd "$DRAFT_KV_TYPE" -ctvd "$DRAFT_KV_TYPE")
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
  -c "$CTX" -t "$THREADS" -b 2048 -ub "$UBATCH" \
  --jinja --metrics \
  --host "$HOST" --port "$PORT" \
  "${EXTRA_ARGS[@]}" \
  "$@"
