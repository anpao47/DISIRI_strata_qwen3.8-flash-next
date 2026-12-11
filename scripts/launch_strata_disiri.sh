#!/usr/bin/env bash
# Launch our model-independent Strata-like HIP engine on DISIRI (Radeon AI PRO R9700 + Ryzen 9 9950X)
#
# Track P Production Defaults (DB33-Blend50 125B Mixed-Precision Dual-Band, IQ4_NL-Fused MTP, RDNA 4 direct Q4_0/Q8_0 WMMA+Tile FA + sparse WMMA prefill, F32 Split-K mmvf, fused Q4_0 indexer, per-n decode arenas, 24 MiB async pinned host staging):
#   PROFILE=speed-64k  (default) -> 1x64K, 3-slot ZC, warm=0:341,47:341,2:341,1:341, admax=1[2..6]+q4_0, dwin=4096, gargmax=1, 6/6 prod (85.15 peak), 91.31 t/s coding (108.30 peak), 94.2/86.2/91.6 (256g), 32,175 MiB VRAM, 33.75 GiB RSS (cache-ram 3072)
#   PROFILE=ctx-96k              -> 1x96K, 3-slot ZC, dmax=4+q4_0, dwin=4096, gargmax=1, ~30,600 MiB VRAM
#   PROFILE=ctx-128k             -> 1x128K, 3-slot ZC, dmax=4+q4_0, dwin=4096, gargmax=1, ~31,450 MiB VRAM
#   PROFILE=ctx-160k             -> 1x160K, q8_0/q8_0, 3-slot ZC, warm=0:341, dmax=4+q4_0, dwin=4096, gargmax=1, 90.6/92.9/87.9/87.2 t/s tg & 1,048.6 t/s pp @ 157K, 32,250 MiB VRAM (-ub 1024, ubd=64)
#   PROFILE=ctx-256k             -> 1x256K native, q4_0/q4_0, 3-slot ZC, warm=0:288, dmax=4+q4_0, dwin=4096, gargmax=1, 6/6 prod (88.47 peak), 80.78 t/s tg & 1,025.3 t/s pp @ 216K, 233K needle PASS (1,165.4 t/s pp) @ 32,176 MiB VRAM (-ub 1024, ubd=64)
#   PROFILE=dual-2x64k           -> 2x64K dedicated slots, 3-slot ZC, warm=0:341,47:341,22:100, dmax=3, spread, dwin=4096, gargmax=1, 110.94 t/s combined 2-slot decode, 86.19 t/s parked 34K reuse (99.99%), 32,229 MiB VRAM, 33.55 GiB RSS
#   PROFILE=quad-4x32k           -> 4x32K dedicated slots, 3-slot ZC, q8_0/q8_0, warm=0:256, dmax=2+q4_0, spread, dwin=4096, gargmax=1, 128.69 t/s (4K) combined 4-slot decode, 73.04 t/s 25K reuse (99.98%), 32,124 MiB VRAM, 34.19 GiB RSS
#   PROFILE=dual-2x128k          -> 2x128K dedicated slots, 3-slot ZC, q4_0/q4_0, warm=0:341, dmax=3+q4_0, spread, dwin=4096, gargmax=1, 101.38 t/s combined 2-slot decode, 83.97 t/s @ 102K parked reuse (100.0%) & 1,281.4 t/s pp, 31,999 MiB VRAM, 33.07 GiB RSS (-ub 1024, ubd=64)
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

# Named runtime profiles (explicit CTX / PARALLEL / KV_TYPE / DRAFT_KV_TYPE / UBATCH / DRAFT_UBATCH / DRAFT_MAX / CACHE_RAM / NO_KV_UNIFIED / OMP_PROC_BIND env vars override profile defaults)
PROFILE="${PROFILE:-speed-64k}"
PROF_KV_TYPE="q8_0"
PROF_DRAFT_KV_TYPE=""
PROF_UBATCH=2048
PROF_DRAFT_UBATCH=256
PROF_DRAFT_MAX=3
PROF_DRAFT_LM_HEAD_Q4=""
PROF_OMP_PROC_BIND="close"
PROF_CACHE_RAM=2048
PROF_STATIC_WARM_SPEC=""
PROF_ADAPTIVE_DMAX=0
PROF_DMAX_MIN=2
PROF_DMAX_MAX=6
case "$PROFILE" in
  speed-64k)
    PROF_CTX=65536;  PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_CACHE_RAM=3072; PROF_STATIC_WARM_SPEC="0:341,47:341,2:341,1:341"; PROF_DRAFT_MAX=6; PROF_ADAPTIVE_DMAX=1; PROF_DMAX_MIN=2; PROF_DMAX_MAX=6; PROF_DRAFT_LM_HEAD_Q4="q4_0" ;;
  ctx-96k)
    PROF_CTX=98304;  PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_CACHE_RAM=2048; PROF_DRAFT_MAX=4; PROF_DRAFT_LM_HEAD_Q4="q4_0" ;;
  ctx-128k)
    PROF_CTX=131072; PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_CACHE_RAM=2048; PROF_DRAFT_MAX=4; PROF_DRAFT_LM_HEAD_Q4="q4_0" ;;
  ctx-160k)
    PROF_CTX=163840; PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_KV_TYPE="q8_0"; PROF_DRAFT_KV_TYPE="q8_0"; PROF_UBATCH=1024; PROF_DRAFT_UBATCH=64; PROF_CACHE_RAM=0; PROF_STATIC_WARM_SPEC="0:341"; PROF_DRAFT_MAX=4; PROF_DRAFT_LM_HEAD_Q4="q4_0" ;;
  ctx-256k)
    PROF_CTX=262144; PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_KV_TYPE="q4_0"; PROF_DRAFT_KV_TYPE="q4_0"; PROF_UBATCH=1024; PROF_DRAFT_UBATCH=64; PROF_CACHE_RAM=0; PROF_STATIC_WARM_SPEC="0:288"; PROF_DRAFT_MAX=4; PROF_DRAFT_LM_HEAD_Q4="q4_0" ;;
  dual-2x64k)
    PROF_CTX=131072; PROF_PARALLEL=2; PROF_NO_KV_UNIFIED=1; PROF_KV_TYPE="q8_0"; PROF_DRAFT_KV_TYPE="q8_0"; PROF_CACHE_RAM=2048; PROF_STATIC_WARM_SPEC="0:341,47:341,22:100"; PROF_DRAFT_MAX=3; PROF_DRAFT_LM_HEAD_Q4=""; PROF_OMP_PROC_BIND="spread" ;;
  quad-4x32k)
    PROF_CTX=131072; PROF_PARALLEL=4; PROF_NO_KV_UNIFIED=1; PROF_KV_TYPE="q8_0"; PROF_DRAFT_KV_TYPE="q8_0"; PROF_CACHE_RAM=0; PROF_STATIC_WARM_SPEC="0:256"; PROF_DRAFT_MAX=2; PROF_DRAFT_LM_HEAD_Q4="q4_0"; PROF_OMP_PROC_BIND="spread" ;;
  dual-2x128k)
    PROF_CTX=262144; PROF_PARALLEL=2; PROF_NO_KV_UNIFIED=1; PROF_KV_TYPE="q4_0"; PROF_DRAFT_KV_TYPE="q4_0"; PROF_UBATCH=1024; PROF_DRAFT_UBATCH=64; PROF_CACHE_RAM=0; PROF_STATIC_WARM_SPEC="0:341"; PROF_DRAFT_MAX=3; PROF_DRAFT_LM_HEAD_Q4="q4_0"; PROF_OMP_PROC_BIND="spread" ;;
  *)
    echo "ERROR: unknown PROFILE='$PROFILE' (expected speed-64k, ctx-96k, ctx-128k, ctx-160k, ctx-256k, dual-2x64k, quad-4x32k, or dual-2x128k)" >&2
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
DRAFT_MAX="${DRAFT_MAX:-$PROF_DRAFT_MAX}"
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

export OMP_PROC_BIND="${OMP_PROC_BIND:-$PROF_OMP_PROC_BIND}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export LLAMA_MTP_VOCAB_SHORTLIST="${LLAMA_MTP_VOCAB_SHORTLIST:-98304}"
export LLAMA_MTP_GPU_ARGMAX="${LLAMA_MTP_GPU_ARGMAX:-1}"
export LLAMA_MTP_DRAFT_KV_WINDOW="${LLAMA_MTP_DRAFT_KV_WINDOW:-4096}"
export LLAMA_MTP_DRAFT_KV_SINKS="${LLAMA_MTP_DRAFT_KV_SINKS:-256}"
ADAPTIVE_DMAX="${ADAPTIVE_DMAX-${LLAMA_MTP_ADAPTIVE_DMAX-$PROF_ADAPTIVE_DMAX}}"
if [[ -n "$ADAPTIVE_DMAX" && "$ADAPTIVE_DMAX" != "0" ]]; then
  export LLAMA_MTP_ADAPTIVE_DMAX="$ADAPTIVE_DMAX"
  export LLAMA_MTP_DMAX_MIN="${DMAX_MIN:-${LLAMA_MTP_DMAX_MIN:-$PROF_DMAX_MIN}}"
  export LLAMA_MTP_DMAX_MAX="${DMAX_MAX:-${LLAMA_MTP_DMAX_MAX:-$PROF_DMAX_MAX}}"
fi
DRAFT_LM_HEAD_Q4="${DRAFT_LM_HEAD_Q4-${LLAMA_MTP_DRAFT_LM_HEAD_Q4-$PROF_DRAFT_LM_HEAD_Q4}}"
if [[ -n "$DRAFT_LM_HEAD_Q4" && "$DRAFT_LM_HEAD_Q4" != "0" ]]; then
  export LLAMA_MTP_DRAFT_LM_HEAD_Q4="$DRAFT_LM_HEAD_Q4"
fi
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
