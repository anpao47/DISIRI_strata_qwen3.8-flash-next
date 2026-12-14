#!/usr/bin/env bash
# Launch our model-independent Strata-like HIP engine on DISIRI (Radeon AI PRO R9700 + Ryzen 9 9950X)
#
# Track Z Production Defaults (DB33-Blend50 125B Mixed-Precision Dual-Band, IQ4_NL-Fused MTP + opt-in MTP_DISTILL=s4/s3/s2/s1/r1/dflash, Track Z bit-exact pure-GDDR6 hot+warm 2-band MoE dispatch + decode-gated ADD+HC_POST+RMS_NORM+MUL+INJECT fusion [-37 dispatches/c vs Y; -341/c vs X] + safe Z3 VRAM reinvestment, Track Y GDN/QSA/MoE megafusion, X1 host-bubble trim, W1.1 Dual-Bus Split-Cold ROCm_Host, W1.2 CPU trim + GOMP_SPINCOUNT=5M, opt-in ADAPTIVE_WARM=1):
#   PROFILE=speed-64k  (default) -> 1x64K, 3-slot ZC, mapped-split=1, split-cold=1[35%,min10,g5], gwarm=2740+epf1, admax=1[2..6]+q4_0, hngram=1[4..12]+chain=1, dwin=4096, gargmax=1, 6/6 prod (97.03 avg / 110.41 peak; 96.64 w/ MTP_DISTILL=s1), 119.56/142.12 t/s edit/multi-turn cache-ram, 32,166 MiB VRAM, 35.37 GiB RSS
#   PROFILE=ctx-96k              -> 1x96K, 3-slot ZC, mapped-split=1, split-cold=1[35%,min10,g5], gwarm=1830+epf1, dmax=4+q4_0, dwin=4096, gargmax=1
#   PROFILE=ctx-128k             -> 1x128K, 3-slot ZC, mapped-split=1, split-cold=1[35%,min10,g5], gwarm=1310+epf1, dmax=4+q4_0, dwin=4096, gargmax=1
#   PROFILE=ctx-160k             -> 1x160K, q8_0/q8_0, 3-slot ZC, mapped-split=1, split-cold=1[35%,min10,g5], gwarm=1280+epf1, admax=1[2..6]+q4_0, hngram=1[4..12]+chain=1, dwin=4096, gargmax=1, 1,309.6 t/s pp & needle PASS @ 145K (46.74 tg), 32,187 MiB VRAM, 32.55 GiB RSS (-ub 1024, ubd=64)
#   PROFILE=ctx-256k             -> 1x256K native, q4_0/q4_0, 3-slot ZC, mapped-split=1, split-cold=1[35%,min10,g5], gwarm=1410+epf1, admax=1[2..6]+q4_0, hngram=1[4..12]+chain=1, dwin=4096, gargmax=1, 6/6 prod (86.22 avg / 96.40 peak), 86.73 t/s 57K repo-edit, 233K needle PASS (1,228.3 t/s pp, 50.18 tg) @ 32,192 MiB VRAM, 33.87 GiB RSS (-ub 1024, ubd=64)
#   PROFILE=dual-2x64k           -> 2x64K dedicated slots, 3-slot ZC, mapped-split=1, split-cold=1[35%,min10,g5], gwarm=1460+epf1, dmax=3, spread, dwin=4096, gargmax=1, 160.13 t/s combined 2-slot decode (147.43 wall agg), 76.30 t/s parked 37.8K reuse, 32,173 MiB VRAM, 34.12 GiB RSS
#   PROFILE=quad-4x32k           -> 4x32K dedicated slots, 3-slot ZC, mapped-split=1, split-cold=1[35%,min10,g6], q8_0/q8_0, gwarm=1020+epf1 (L0:72,L47:341), dmax=2+q4_0, spread, dwin=4096, gargmax=1, 179.64 t/s combined 4-slot decode (159.34 wall agg), 93.36 t/s 28.4K reuse, 32,199 MiB VRAM, 33.58 GiB RSS
#   PROFILE=dual-2x128k          -> 2x128K dedicated slots, 3-slot ZC, mapped-split=1, split-cold=1[35%,min10,g5], q4_0/q4_0, gwarm=1440+epf1, dmax=3+q4_0, spread, dwin=4096, gargmax=1, 153.94 t/s combined 2-slot decode (139.13 wall agg), 1,335.5 t/s pp & key PASS @ 97.8K parked reuse (79.57 tg), 32,171 MiB VRAM, 32.73 GiB RSS (-ub 1024, ubd=64)
#
# Alternate verified profiles (via environment overrides):
#   2-Slot Concurrent (32K/slot x 2, 3-slot ZC):   CTX=65536 PARALLEL=2 NO_KV_UNIFIED=1
#   In-Graph Hybrid (DB33, 2048 MiB, 70.4 coding): HYBRID_CACHE_MIB=2048 HYBRID_CPU_SHARE=0 CTX=32768
#   In-Graph Pure Dynamic Cache (IQ3_S, 78.8 t/s): DUAL_BAND=0 CACHE_MIB=22272 CPU_SHARE=0 CTX=16384
#   Dynamic Cache Decode (IQ3_S, mmap, 1-slot):    DUAL_BAND=0 CACHE_MIB=22272 CTX=16384
#   Dynamic Cache Prefill (IQ3_S, mmap, 2-slot):   DUAL_BAND=0 CACHE_MIB=21504 CTX=16384
set -euo pipefail

DRY_RUN=0
PASS_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    DRY_RUN=1
  else
    PASS_ARGS+=("$arg")
  fi
done

ROOT="${STRATA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODELS_DIR="${MODELS_DIR:-/home/asens/Models}"
VENV="${STRATA_VENV:-$ROOT/.venv}"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-$ROOT/build-hip/bin/llama-server}"
ROCM_DEVEL="$VENV/lib/python3.12/site-packages/_rocm_sdk_devel"
ROCM_CORE="$VENV/lib/python3.12/site-packages/_rocm_sdk_core"
ROCM_LIBS="$VENV/lib/python3.12/site-packages/_rocm_sdk_libraries_gfx120X_all"
export LD_LIBRARY_PATH="$ROCM_LIBS/lib:$ROCM_CORE/lib:$ROCM_DEVEL/lib:${LD_LIBRARY_PATH:-}"

DEFAULT_CACHE_MODEL="$MODELS_DIR/qwen3.8-flash-next-iq3s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
DEFAULT_DB_MODEL="$MODELS_DIR/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused-00001-of-00002.gguf"
DEFAULT_MTP_IQ4NL="$MODELS_DIR/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf"
DEFAULT_MTP_DISTILL_R1="$MODELS_DIR/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillR1.gguf"
DEFAULT_MTP_DISTILL_S1="$MODELS_DIR/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS1.gguf"
DEFAULT_MTP_DISTILL_S2="$MODELS_DIR/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS2.gguf"
DEFAULT_MTP_DISTILL_S3="$MODELS_DIR/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS3.gguf"
DEFAULT_MTP_DISTILL_S4="$MODELS_DIR/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS4.gguf"
DEFAULT_DFLASH_5L_Q8="$MODELS_DIR/qwen3.8-flash-next-iq3s/MTP/dflash-Qwen3.8-Flash-Next-5L-Q8_0.gguf"
DEFAULT_MTP_Q8="$MODELS_DIR/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
MTP_DISTILL="${MTP_DISTILL:-0}"
SPEC_TYPE="${SPEC_TYPE:-}"
MTP_EXPLICIT=0
if [[ -n "${MTP:-}" ]]; then
  if [[ "$MTP" == "none" || "$MTP" == "0" ]]; then
    MTP=""
  else
    MTP_EXPLICIT=1
  fi
else
  case "$MTP_DISTILL" in
    0|base|BASE)
      if [[ -f "$DEFAULT_MTP_IQ4NL" ]]; then
        MTP="$DEFAULT_MTP_IQ4NL"
      else
        echo "ERROR: default MTP draft not found: $DEFAULT_MTP_IQ4NL" >&2
        exit 1
      fi
      ;;
    s4|S4)
      if [[ ! -f "$DEFAULT_MTP_DISTILL_S4" ]]; then
        echo "ERROR: requested MTP_DISTILL=$MTP_DISTILL not found: $DEFAULT_MTP_DISTILL_S4" >&2
        exit 1
      fi
      MTP="$DEFAULT_MTP_DISTILL_S4"
      ;;
    s3|S3)
      if [[ ! -f "$DEFAULT_MTP_DISTILL_S3" ]]; then
        echo "ERROR: requested MTP_DISTILL=$MTP_DISTILL not found: $DEFAULT_MTP_DISTILL_S3" >&2
        exit 1
      fi
      MTP="$DEFAULT_MTP_DISTILL_S3"
      ;;
    dflash|DFLASH)
      if [[ ! -f "$DEFAULT_DFLASH_5L_Q8" ]]; then
        echo "ERROR: requested MTP_DISTILL=$MTP_DISTILL not found: $DEFAULT_DFLASH_5L_Q8" >&2
        exit 1
      fi
      MTP="$DEFAULT_DFLASH_5L_Q8"
      SPEC_TYPE="${SPEC_TYPE:-draft-dflash}"
      ;;
    s2|S2)
      if [[ ! -f "$DEFAULT_MTP_DISTILL_S2" ]]; then
        echo "ERROR: requested MTP_DISTILL=$MTP_DISTILL not found: $DEFAULT_MTP_DISTILL_S2" >&2
        exit 1
      fi
      MTP="$DEFAULT_MTP_DISTILL_S2"
      ;;
    s1|S1)
      if [[ ! -f "$DEFAULT_MTP_DISTILL_S1" ]]; then
        echo "ERROR: requested MTP_DISTILL=$MTP_DISTILL not found: $DEFAULT_MTP_DISTILL_S1" >&2
        exit 1
      fi
      MTP="$DEFAULT_MTP_DISTILL_S1"
      ;;
    1|r1|R1)
      if [[ ! -f "$DEFAULT_MTP_DISTILL_R1" ]]; then
        echo "ERROR: requested MTP_DISTILL=$MTP_DISTILL not found: $DEFAULT_MTP_DISTILL_R1" >&2
        exit 1
      fi
      MTP="$DEFAULT_MTP_DISTILL_R1"
      ;;
    q8|Q8)
      if [[ ! -f "$DEFAULT_MTP_Q8" ]]; then
        echo "ERROR: requested MTP_DISTILL=$MTP_DISTILL not found: $DEFAULT_MTP_Q8" >&2
        exit 1
      fi
      MTP="$DEFAULT_MTP_Q8"
      ;;
    *)
      echo "ERROR: unknown MTP_DISTILL='$MTP_DISTILL' (expected 0|base, s4, s3, s2, s1, r1|1, q8, or dflash)" >&2
      exit 1
      ;;
  esac
fi
if [[ "$SPEC_TYPE" == "dflash" ]]; then
  SPEC_TYPE="draft-dflash"
fi
SPEC_TYPE="${SPEC_TYPE:-draft-mtp}"
if [[ "$MTP_EXPLICIT" == "1" && ! -f "$MTP" ]]; then
  echo "ERROR: explicit MTP draft not found: $MTP" >&2
  exit 1
fi
EPF_PROFILE="${LLAMA_MOE_CACHE_PROFILE:-$ROOT/profiles/qwen38_iq3s.epf1}"
GLOBAL_WARM_EPF1_DEFAULT="$ROOT/profiles/qwen38_125b_blend50_coding_merged8k.epf1"

# Named runtime profiles (explicit CTX / PARALLEL / KV_TYPE / DRAFT_KV_TYPE / UBATCH / DRAFT_UBATCH / DRAFT_MAX / CACHE_RAM / NO_KV_UNIFIED / OMP_PROC_BIND / GLOBAL_WARM_MIB / STATIC_WARM_SPEC env vars override profile defaults)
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
PROF_GLOBAL_WARM_MIB=""
PROF_ADAPTIVE_DMAX=0
PROF_DMAX_MIN=2
PROF_DMAX_MAX=6
PROF_HYBRID_NGRAM=0
PROF_HYBRID_NGRAM_MIN=4
PROF_HYBRID_NGRAM_MAX=12
PROF_HYBRID_CHAIN=0
PROF_SPLIT_COLD=1
PROF_SPLIT_COLD_PCT=35
PROF_SPLIT_COLD_MIN=10
PROF_SPLIT_COLD_MAX_GPU=5
case "$PROFILE" in
  speed-64k)
    PROF_CTX=65536;  PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_CACHE_RAM=3072; PROF_GLOBAL_WARM_MIB=2740; PROF_DRAFT_MAX=6; PROF_ADAPTIVE_DMAX=1; PROF_DMAX_MIN=2; PROF_DMAX_MAX=6; PROF_HYBRID_NGRAM=1; PROF_HYBRID_NGRAM_MIN=4; PROF_HYBRID_NGRAM_MAX=12; PROF_HYBRID_CHAIN=1; PROF_DRAFT_LM_HEAD_Q4="q4_0" ;;
  ctx-96k)
    PROF_CTX=98304;  PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_CACHE_RAM=2048; PROF_GLOBAL_WARM_MIB=1830; PROF_DRAFT_MAX=4; PROF_DRAFT_LM_HEAD_Q4="q4_0" ;;
  ctx-128k)
    PROF_CTX=131072; PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_CACHE_RAM=2048; PROF_GLOBAL_WARM_MIB=1310; PROF_DRAFT_MAX=4; PROF_DRAFT_LM_HEAD_Q4="q4_0" ;;
  ctx-160k)
    PROF_CTX=163840; PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_KV_TYPE="q8_0"; PROF_DRAFT_KV_TYPE="q8_0"; PROF_UBATCH=1024; PROF_DRAFT_UBATCH=64; PROF_CACHE_RAM=0; PROF_GLOBAL_WARM_MIB=1280; PROF_DRAFT_MAX=6; PROF_ADAPTIVE_DMAX=1; PROF_DMAX_MIN=2; PROF_DMAX_MAX=6; PROF_HYBRID_NGRAM=1; PROF_HYBRID_NGRAM_MIN=4; PROF_HYBRID_NGRAM_MAX=12; PROF_HYBRID_CHAIN=1; PROF_DRAFT_LM_HEAD_Q4="q4_0" ;;
  ctx-256k)
    PROF_CTX=262144; PROF_PARALLEL=1; PROF_NO_KV_UNIFIED=0; PROF_KV_TYPE="q4_0"; PROF_DRAFT_KV_TYPE="q4_0"; PROF_UBATCH=1024; PROF_DRAFT_UBATCH=64; PROF_CACHE_RAM=0; PROF_GLOBAL_WARM_MIB=1410; PROF_DRAFT_MAX=6; PROF_ADAPTIVE_DMAX=1; PROF_DMAX_MIN=2; PROF_DMAX_MAX=6; PROF_HYBRID_NGRAM=1; PROF_HYBRID_NGRAM_MIN=4; PROF_HYBRID_NGRAM_MAX=12; PROF_HYBRID_CHAIN=1; PROF_DRAFT_LM_HEAD_Q4="q4_0" ;;
  dual-2x64k)
    PROF_CTX=131072; PROF_PARALLEL=2; PROF_NO_KV_UNIFIED=1; PROF_KV_TYPE="q8_0"; PROF_DRAFT_KV_TYPE="q8_0"; PROF_CACHE_RAM=2048; PROF_GLOBAL_WARM_MIB=1460; PROF_DRAFT_MAX=3; PROF_DRAFT_LM_HEAD_Q4=""; PROF_OMP_PROC_BIND="spread" ;;
  quad-4x32k)
    PROF_CTX=131072; PROF_PARALLEL=4; PROF_NO_KV_UNIFIED=1; PROF_KV_TYPE="q8_0"; PROF_DRAFT_KV_TYPE="q8_0"; PROF_CACHE_RAM=0; PROF_GLOBAL_WARM_MIB=1020; PROF_DRAFT_MAX=2; PROF_DRAFT_LM_HEAD_Q4="q4_0"; PROF_OMP_PROC_BIND="spread"; PROF_SPLIT_COLD_MAX_GPU=6 ;;
  dual-2x128k)
    PROF_CTX=262144; PROF_PARALLEL=2; PROF_NO_KV_UNIFIED=1; PROF_KV_TYPE="q4_0"; PROF_DRAFT_KV_TYPE="q4_0"; PROF_UBATCH=1024; PROF_DRAFT_UBATCH=64; PROF_CACHE_RAM=0; PROF_GLOBAL_WARM_MIB=1440; PROF_DRAFT_MAX=3; PROF_DRAFT_LM_HEAD_Q4="q4_0"; PROF_OMP_PROC_BIND="spread" ;;
  *)
    echo "ERROR: unknown PROFILE='$PROFILE' (expected speed-64k, ctx-96k, ctx-128k, ctx-160k, ctx-256k, dual-2x64k, quad-4x32k, or dual-2x128k)" >&2
    exit 1 ;;
esac

DUAL_BAND="${DUAL_BAND:-1}"
if [[ -n "${MODEL:-}" ]]; then
  if [[ ! -f "$MODEL" ]]; then
    echo "ERROR: explicit MODEL not found: $MODEL" >&2
    exit 1
  fi
elif [[ "$DUAL_BAND" == "1" ]]; then
  if [[ ! -f "$DEFAULT_DB_MODEL" ]]; then
    echo "ERROR: DUAL_BAND=1 target model not found: $DEFAULT_DB_MODEL (refusing silent fallback to IQ3_S)" >&2
    exit 1
  fi
  MODEL="$DEFAULT_DB_MODEL"
else
  if [[ ! -f "$DEFAULT_CACHE_MODEL" ]]; then
    echo "ERROR: DUAL_BAND=0 cache model not found: $DEFAULT_CACHE_MODEL" >&2
    exit 1
  fi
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
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-5000000}"
export GGML_SCHED_MAPPED_SPLIT="${GGML_SCHED_MAPPED_SPLIT:-1}"
export GGML_CUDA_FUSE_HC_PRE_WUP="${GGML_CUDA_FUSE_HC_PRE_WUP:-1}"
export LLAMA_MTP_VOCAB_SHORTLIST="${LLAMA_MTP_VOCAB_SHORTLIST:-98304}"
export LLAMA_MTP_GPU_ARGMAX="${LLAMA_MTP_GPU_ARGMAX:-1}"
export LLAMA_MTP_DRAFT_KV_WINDOW="${LLAMA_MTP_DRAFT_KV_WINDOW:-4096}"
export LLAMA_MTP_DRAFT_KV_SINKS="${LLAMA_MTP_DRAFT_KV_SINKS:-256}"
ADAPTIVE_DMAX="${ADAPTIVE_DMAX-${LLAMA_MTP_ADAPTIVE_DMAX-$PROF_ADAPTIVE_DMAX}}"
if [[ -n "$ADAPTIVE_DMAX" && "$ADAPTIVE_DMAX" != "0" ]]; then
  export LLAMA_MTP_ADAPTIVE_DMAX="$ADAPTIVE_DMAX"
  export LLAMA_MTP_DMAX_MIN="${DMAX_MIN:-${LLAMA_MTP_DMAX_MIN:-$PROF_DMAX_MIN}}"
  export LLAMA_MTP_DMAX_MAX="${DMAX_MAX:-${LLAMA_MTP_DMAX_MAX:-$PROF_DMAX_MAX}}"
else
  unset LLAMA_MTP_ADAPTIVE_DMAX LLAMA_MTP_DMAX_MIN LLAMA_MTP_DMAX_MAX
fi
HYBRID_NGRAM="${HYBRID_NGRAM-${LLAMA_MTP_HYBRID_NGRAM-$PROF_HYBRID_NGRAM}}"
if [[ -n "$HYBRID_NGRAM" && "$HYBRID_NGRAM" != "0" ]]; then
  export LLAMA_MTP_HYBRID_NGRAM="$HYBRID_NGRAM"
  export LLAMA_MTP_HYBRID_NGRAM_MIN="${HYBRID_NGRAM_MIN:-${LLAMA_MTP_HYBRID_NGRAM_MIN:-$PROF_HYBRID_NGRAM_MIN}}"
  export LLAMA_MTP_HYBRID_NGRAM_MAX="${HYBRID_NGRAM_MAX:-${LLAMA_MTP_HYBRID_NGRAM_MAX:-$PROF_HYBRID_NGRAM_MAX}}"
  HYBRID_CHAIN="${HYBRID_CHAIN-${LLAMA_MTP_HYBRID_CHAIN-$PROF_HYBRID_CHAIN}}"
  if [[ -n "$HYBRID_CHAIN" && "$HYBRID_CHAIN" != "0" ]]; then
    export LLAMA_MTP_HYBRID_CHAIN="$HYBRID_CHAIN"
  else
    unset LLAMA_MTP_HYBRID_CHAIN
  fi
else
  unset LLAMA_MTP_HYBRID_NGRAM LLAMA_MTP_HYBRID_NGRAM_MIN LLAMA_MTP_HYBRID_NGRAM_MAX LLAMA_MTP_HYBRID_CHAIN
fi
HYBRID_NGRAM_CORPUS="${HYBRID_NGRAM_CORPUS-${LLAMA_MTP_HYBRID_NGRAM_CORPUS-}}"
if [[ -n "$HYBRID_NGRAM_CORPUS" ]]; then
  export LLAMA_MTP_HYBRID_NGRAM_CORPUS="$HYBRID_NGRAM_CORPUS"
else
  unset LLAMA_MTP_HYBRID_NGRAM_CORPUS
fi
EARLY_STOP_MARGIN="${EARLY_STOP_MARGIN-${LLAMA_MTP_EARLY_STOP_MARGIN-}}"
if [[ -n "$EARLY_STOP_MARGIN" && "$EARLY_STOP_MARGIN" != "0" ]]; then
  export LLAMA_MTP_EARLY_STOP_MARGIN="$EARLY_STOP_MARGIN"
  if [[ -n "${EARLY_STOP_MIN_K:-${LLAMA_MTP_EARLY_STOP_MIN_K:-}}" ]]; then
    export LLAMA_MTP_EARLY_STOP_MIN_K="${EARLY_STOP_MIN_K:-${LLAMA_MTP_EARLY_STOP_MIN_K}}"
  fi
else
  unset LLAMA_MTP_EARLY_STOP_MARGIN LLAMA_MTP_EARLY_STOP_MIN_K
fi
DRAFT_LM_HEAD_Q4="${DRAFT_LM_HEAD_Q4-${LLAMA_MTP_DRAFT_LM_HEAD_Q4-$PROF_DRAFT_LM_HEAD_Q4}}"
if [[ -n "$DRAFT_LM_HEAD_Q4" && "$DRAFT_LM_HEAD_Q4" != "0" ]]; then
  export LLAMA_MTP_DRAFT_LM_HEAD_Q4="$DRAFT_LM_HEAD_Q4"
else
  unset LLAMA_MTP_DRAFT_LM_HEAD_Q4
fi
STATIC_WARM_SPEC="${STATIC_WARM_SPEC-${LLAMA_DUAL_BAND_STATIC_WARM_SPEC-$PROF_STATIC_WARM_SPEC}}"
GLOBAL_WARM_MIB="${GLOBAL_WARM_MIB-${LLAMA_DUAL_BAND_GLOBAL_WARM_MIB-$PROF_GLOBAL_WARM_MIB}}"
GLOBAL_WARM_EPF1_EXPLICIT=0
if [[ -n "${GLOBAL_WARM_EPF1:-}" || -n "${LLAMA_DUAL_BAND_GLOBAL_WARM_EPF1:-}" ]]; then
  GLOBAL_WARM_EPF1_EXPLICIT=1
fi
GLOBAL_WARM_EPF1="${GLOBAL_WARM_EPF1-${LLAMA_DUAL_BAND_GLOBAL_WARM_EPF1-$GLOBAL_WARM_EPF1_DEFAULT}}"
unset LLAMA_DUAL_BAND_STATIC_WARM_SPEC LLAMA_DUAL_BAND_GLOBAL_WARM_MIB LLAMA_DUAL_BAND_GLOBAL_WARM_EPF1
if [[ "$DUAL_BAND" == "1" && "$HYBRID_CACHE_MIB" == "0" ]]; then
  if [[ -n "$STATIC_WARM_SPEC" ]]; then
    export LLAMA_DUAL_BAND_STATIC_WARM_SPEC="$STATIC_WARM_SPEC"
  elif [[ -n "$GLOBAL_WARM_MIB" && "$GLOBAL_WARM_MIB" != "0" ]]; then
    export LLAMA_DUAL_BAND_GLOBAL_WARM_MIB="$GLOBAL_WARM_MIB"
    if [[ -n "$GLOBAL_WARM_EPF1" ]]; then
      if [[ ! -f "$GLOBAL_WARM_EPF1" ]]; then
        if [[ "$GLOBAL_WARM_EPF1_EXPLICIT" == "1" ]]; then
          echo "ERROR: requested GLOBAL_WARM_EPF1 not found: $GLOBAL_WARM_EPF1" >&2
          exit 1
        fi
      else
        export LLAMA_DUAL_BAND_GLOBAL_WARM_EPF1="$GLOBAL_WARM_EPF1"
      fi
    fi
  fi
  ADAPTIVE_WARM_EFF="${ADAPTIVE_WARM-${LLAMA_DUAL_BAND_ADAPTIVE_WARM-}}"
  if [[ -n "$ADAPTIVE_WARM_EFF" && "$ADAPTIVE_WARM_EFF" != "0" ]]; then
    export LLAMA_DUAL_BAND_ADAPTIVE_WARM="$ADAPTIVE_WARM_EFF"
  else
    unset LLAMA_DUAL_BAND_ADAPTIVE_WARM
  fi
  SPLIT_COLD_EFF="${SPLIT_COLD-${LLAMA_DUAL_BAND_SPLIT_COLD-$PROF_SPLIT_COLD}}"
  if [[ "$LOAD_MODE" == "none" && -n "$SPLIT_COLD_EFF" && "$SPLIT_COLD_EFF" != "0" ]]; then
    export LLAMA_DUAL_BAND_SPLIT_COLD="$SPLIT_COLD_EFF"
    export LLAMA_DUAL_BAND_SPLIT_COLD_PCT="${SPLIT_COLD_PCT:-${LLAMA_DUAL_BAND_SPLIT_COLD_PCT:-$PROF_SPLIT_COLD_PCT}}"
    export LLAMA_DUAL_BAND_SPLIT_COLD_MIN_EXPERTS="${SPLIT_COLD_MIN:-${LLAMA_DUAL_BAND_SPLIT_COLD_MIN_EXPERTS:-$PROF_SPLIT_COLD_MIN}}"
    export LLAMA_DUAL_BAND_SPLIT_COLD_MAX_GPU="${SPLIT_COLD_MAX_GPU:-${LLAMA_DUAL_BAND_SPLIT_COLD_MAX_GPU:-$PROF_SPLIT_COLD_MAX_GPU}}"
    if [[ -n "${SPLIT_COLD_MAX_BYPASS:-${LLAMA_DUAL_BAND_SPLIT_COLD_MAX_BYPASS:-}}" ]]; then
      export LLAMA_DUAL_BAND_SPLIT_COLD_MAX_BYPASS="${SPLIT_COLD_MAX_BYPASS:-${LLAMA_DUAL_BAND_SPLIT_COLD_MAX_BYPASS}}"
    fi
  else
    unset LLAMA_DUAL_BAND_SPLIT_COLD LLAMA_DUAL_BAND_SPLIT_COLD_PCT LLAMA_DUAL_BAND_SPLIT_COLD_MIN_EXPERTS LLAMA_DUAL_BAND_SPLIT_COLD_MAX_GPU LLAMA_DUAL_BAND_SPLIT_COLD_MAX_BYPASS
  fi
else
  unset LLAMA_DUAL_BAND_ADAPTIVE_WARM LLAMA_DUAL_BAND_SPLIT_COLD LLAMA_DUAL_BAND_SPLIT_COLD_PCT LLAMA_DUAL_BAND_SPLIT_COLD_MIN_EXPERTS LLAMA_DUAL_BAND_SPLIT_COLD_MAX_GPU LLAMA_DUAL_BAND_SPLIT_COLD_MAX_BYPASS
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
  EXTRA_ARGS+=(-md "$MTP" --spec-type "$SPEC_TYPE" --spec-draft-n-max "$DRAFT_MAX" --spec-draft-p-min "$DRAFT_P_MIN")
  if [[ "$SPEC_TYPE" == "draft-dflash" && "$DRAFT_UBATCH" -gt 64 ]]; then
    DRAFT_UBATCH=64
  fi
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

CMD=(
  "$LLAMA_SERVER_BIN"
  -m "$MODEL"
  --device ROCm0 --split-mode none
  -ngl 999
  "${MOE_ARGS[@]}"
  --fit off -fa on -ctk "$KV_TYPE" -ctv "$KV_TYPE"
  --parallel "$PARALLEL"
  -c "$CTX" -t "$THREADS" -b 2048 -ub "$UBATCH"
  --jinja --metrics
  --host "$HOST" --port "$PORT"
  "${EXTRA_ARGS[@]}"
  "${PASS_ARGS[@]}"
)

if [[ "$DRY_RUN" == "1" ]]; then
  printf "PROFILE=%s\n" "$PROFILE"
  printf "BINARY=%s\n" "$LLAMA_SERVER_BIN"
  printf "MODEL=%s\n" "$MODEL"
  printf "MTP=%s\n" "${MTP:-none}"
  printf "MTP_DISTILL=%s\n" "$MTP_DISTILL"
  printf "DUAL_BAND=%s\n" "$DUAL_BAND"
  printf "GLOBAL_WARM_MIB=%s\n" "${LLAMA_DUAL_BAND_GLOBAL_WARM_MIB:-}"
  printf "GLOBAL_WARM_EPF1=%s\n" "${LLAMA_DUAL_BAND_GLOBAL_WARM_EPF1:-}"
  printf "ADAPTIVE_DMAX=%s\n" "${LLAMA_MTP_ADAPTIVE_DMAX:-0}"
  printf "HYBRID_NGRAM=%s\n" "${LLAMA_MTP_HYBRID_NGRAM:-0}"
  printf "HYBRID_CHAIN=%s\n" "${LLAMA_MTP_HYBRID_CHAIN:-0}"
  printf "SPLIT_COLD=%s (pct=%s, min=%s, max_gpu=%s)\n" "${LLAMA_DUAL_BAND_SPLIT_COLD:-0}" "${LLAMA_DUAL_BAND_SPLIT_COLD_PCT:-}" "${LLAMA_DUAL_BAND_SPLIT_COLD_MIN_EXPERTS:-}" "${LLAMA_DUAL_BAND_SPLIT_COLD_MAX_GPU:-}"
  printf "GOMP_SPINCOUNT=%s\n" "${GOMP_SPINCOUNT:-}"
  printf "CMD=%q" "${CMD[0]}"
  for c in "${CMD[@]:1}"; do
    printf " %q" "$c"
  done
  printf "\n"
  exit 0
fi

if [[ ! -x "$LLAMA_SERVER_BIN" ]]; then
  echo "ERROR: llama-server binary not executable: $LLAMA_SERVER_BIN" >&2
  exit 1
fi

exec "${CMD[@]}"
