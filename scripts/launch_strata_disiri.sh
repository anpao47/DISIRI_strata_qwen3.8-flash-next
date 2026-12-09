#!/usr/bin/env bash
# Launch our model-independent Strata-like HIP engine on DISIRI (Radeon AI PRO R9700 + Ryzen 9 9950X)
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
VENV="$ROOT/.venv"
ROCM_DEVEL="$VENV/lib/python3.12/site-packages/_rocm_sdk_devel"
ROCM_CORE="$VENV/lib/python3.12/site-packages/_rocm_sdk_core"
ROCM_LIBS="$VENV/lib/python3.12/site-packages/_rocm_sdk_libraries_gfx120X_all"
export LD_LIBRARY_PATH="$ROCM_LIBS/lib:$ROCM_CORE/lib:$ROCM_DEVEL/lib:${LD_LIBRARY_PATH:-}"

DEFAULT_CACHE_MODEL="/home/asens/Models/qwen3.8-flash-next-iq3s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
DEFAULT_DB_MODEL="/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB35-Fused-00001-of-00002.gguf"
MTP="${MTP:-/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf}"
PROFILE="${LLAMA_MOE_CACHE_PROFILE:-$ROOT/profiles/qwen38_iq3s.epf1}"
# CACHE_MIB=22272       -> Decode-optimized dynamic cache (1-slot prefetch, DRAFT_MAX=3: ~75.4 t/s decode @ 7.7K, ~1,053 t/s prefill)
# CACHE_MIB=21504       -> Prefill-optimized dynamic cache (2-slot prefetch, DRAFT_MAX=3: ~1,291 t/s prefill @ 7.7K, ~72.1 t/s decode)
# DUAL_BAND=1           -> Mixed-Precision Fused Dual-Band GGUF mode (35% UD-IQ4_XS hot VRAM + 65% IQ3_S cold ROCm_Host slab,
#                          -74.9% KLD vs IQ3_S, 3-slot zero-copy prefill ~1,270 / 1,509 t/s, ~74.7 / 71.0 t/s decode @ n=3, ~32.6 GiB RSS;
#                          or pass MODEL=<IQ3_S DB45> DRAFT_MAX=4 for ~77.7-78.0 t/s decode @ 7.7K, ~1,549 t/s prefill, ~28.1 GiB RSS)
# DUAL_BAND=1 HYBRID_CACHE_MIB=1536 -> Opt-in Hybrid Dual-Band + mini dynamic warm cache over cold band (off-domain workloads)
DUAL_BAND="${DUAL_BAND:-0}"
if [[ -n "${MODEL:-}" ]]; then
  : # honor explicit MODEL override
elif [[ "$DUAL_BAND" == "1" && -f "$DEFAULT_DB_MODEL" ]]; then
  MODEL="$DEFAULT_DB_MODEL"
else
  MODEL="$DEFAULT_CACHE_MODEL"
fi
LOAD_MODE="${LOAD_MODE:-none}"
HYBRID_CACHE_MIB="${HYBRID_CACHE_MIB:-0}"
CACHE_MIB="${CACHE_MIB:-22272}"
CPU_SHARE="${CPU_SHARE:-0.95}"
CTX="${CTX:-16384}"
PARALLEL="${PARALLEL:-1}"
THREADS="${THREADS:-16}"
PORT="${PORT:-8080}"

export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"

MOE_ARGS=()
if [[ "$DUAL_BAND" == "1" ]]; then
  if [[ "$LOAD_MODE" == "none" ]]; then
    # Contiguous ROCm_Host (hipHostMalloc) cold slab + lazy mmap PLE: faster load, faster prefill, zero hipHostRegister overhead
    export LLAMA_PIN_COLD_EXPERTS="${LLAMA_PIN_COLD_EXPERTS:-0}"
    MOE_ARGS+=(-ot "_exps_cold=CPU,per_layer_token_embd=CPU" --load-mode none -lzm on)
  else
    export LLAMA_PIN_COLD_EXPERTS="${LLAMA_PIN_COLD_EXPERTS:-1}"
    MOE_ARGS+=(-ot "_exps_cold=CPU,per_layer_token_embd=CPU" --load-mode "$LOAD_MODE" -lzm on)
  fi
  if [[ "$HYBRID_CACHE_MIB" != "0" ]]; then
    export LLAMA_MOE_CACHE_DISJOINT="${LLAMA_MOE_CACHE_DISJOINT:-1}"
    MOE_ARGS+=(--moe-cache-mib "$HYBRID_CACHE_MIB" --moe-cache-cpu-share "$CPU_SHARE")
  fi
else
  export LLAMA_MOE_CACHE_DISJOINT="${LLAMA_MOE_CACHE_DISJOINT:-1}"
  if [[ -f "$PROFILE" ]]; then
    export LLAMA_MOE_CACHE_PROFILE="$PROFILE"
  fi
  MOE_ARGS+=(-cmoe --moe-cache-mib "$CACHE_MIB" --moe-cache-cpu-share "$CPU_SHARE" -ot "per_layer_token_embd=CPU")
fi

# Optimal MTP draft depth: n_max=3 wins on dynamic cache (+4.6%) and 35%-hot Mixed-Precision Dual-Band (74.7 t/s @ 962)
DRAFT_MAX="${DRAFT_MAX:-3}"
DRAFT_P_MIN="${DRAFT_P_MIN:-0.0}"

EXTRA_ARGS=()
if [[ -n "$MTP" && -f "$MTP" ]]; then
  EXTRA_ARGS+=(-md "$MTP" --spec-type draft-mtp --spec-draft-n-max "$DRAFT_MAX" --spec-draft-p-min "$DRAFT_P_MIN")
fi

exec "$ROOT/build-hip/bin/llama-server" \
  -m "$MODEL" \
  --device ROCm0 --split-mode none \
  -ngl 999 \
  "${MOE_ARGS[@]}" \
  --fit off -fa on -ctk q8_0 -ctv q8_0 \
  --parallel "$PARALLEL" \
  -c "$CTX" -t "$THREADS" -b 2048 -ub 2048 \
  --jinja --metrics \
  --host 127.0.0.1 --port "$PORT" \
  "${EXTRA_ARGS[@]}" \
  "$@"
