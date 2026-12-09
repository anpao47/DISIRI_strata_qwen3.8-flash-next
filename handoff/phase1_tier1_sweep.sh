#!/usr/bin/env bash
# Phase 1: Ordered Tier 1 Immediate Wins A/B Sweep on Qwen3.8-Flash-Next IQ3_S + Q4_K_M MTP.
# Usage:
#   ./phase1_tier1_sweep.sh --step all
#   ./phase1_tier1_sweep.sh --step 1a|1b|1c|1d|1e
set -euo pipefail

STEP="all"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --step) STEP="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

ROOT="/home/asens/Projects/STRATA"
PY="$ROOT/.venv/bin/python"
BENCH="$ROOT/tools/bench_server.py"
HIP_SRV="$ROOT/build-hip/bin/llama-server"
MMQ_SRV="$ROOT/build-hip-mmq/bin/llama-server"

S1="/home/asens/Models/qwen3.8-flash-next-iq3s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
S2="/home/asens/Models/qwen3.8-flash-next-iq3s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
MTP="/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf"
EPF="$ROOT/profiles/qwen38_iq3s.epf1"

OUT_DIR="$ROOT/handoff/results/phase1"
mkdir -p "$OUT_DIR"

# Override these env vars to chain winning settings from earlier steps into later steps:
BEST_CACHE_MIB="${BEST_CACHE_MIB:-22528}"
BEST_MTP_EXTRA="${BEST_MTP_EXTRA:-}"
BEST_NMAX="${BEST_NMAX:-4}"
BEST_PMIN="${BEST_PMIN:-0.5}"
BEST_THREADS="${BEST_THREADS:-16}"
BEST_SAMPLING="${BEST_SAMPLING:---backend-sampling --spec-draft-backend-sampling}"

run_case() {
  local label="$1"
  local srv="$2"
  shift 2
  echo ""
  echo "================================================================"
  echo "CASE: $label"
  echo "================================================================"
  "$PY" "$BENCH" \
    --label "$label" \
    --port 8094 \
    --warmup 1 \
    --prompt-tokens 512 4096 \
    --n-predict 512 \
    --log "$OUT_DIR/${label}.server.log" \
    --env "LLAMA_MOE_CACHE_PROFILE=$EPF" \
    --env "LLAMA_MOE_CACHE_DISJOINT=1" \
    -- "$srv" -lv 4 -m "$S1" -md "$MTP" \
       --spec-type draft-mtp \
       --device ROCm0 --split-mode none -ngl 999 -cmoe \
       -ot per_layer_token_embd=CPU \
       --fit off -fa on -ctk q8_0 -ctv q8_0 \
       -c 16384 -b 2048 -ub 2048 \
       --moe-cache-cpu-share 0.95 \
       "$@" | tee "$OUT_DIR/${label}.result.txt"
}

step_1a() {
  echo ">>> STEP 1A: Reclaim VRAM (--parallel 1, -cmoed, -otd) & Expand --moe-cache-mib <<<"
  run_case "1a_np1_cache22528" "$HIP_SRV" \
    --parallel 1 --moe-cache-mib 22528 -t 16 --spec-draft-n-max 4

  run_case "1a_np1_otd_embd_cache22528" "$HIP_SRV" \
    --parallel 1 --moe-cache-mib 22528 -t 16 --spec-draft-n-max 4 \
    -otd token_embd.weight=CPU

  run_case "1a_np1_cmoed_cache24064" "$HIP_SRV" \
    --parallel 1 --moe-cache-mib 24064 -t 16 --spec-draft-n-max 4 \
    -cmoed -otd token_embd.weight=CPU
}

step_1b() {
  echo ">>> STEP 1B: Backend Sampling + MTP Thresholds (n-max x p-min) <<<"
  # shellcheck disable=SC2086
  for NMAX in 3 4 5; do
    for PMIN in 0.0 0.5; do
      run_case "1b_bs_nmax${NMAX}_pmin${PMIN}" "$HIP_SRV" \
        --parallel 1 --moe-cache-mib "$BEST_CACHE_MIB" -t 16 \
        --backend-sampling --spec-draft-backend-sampling \
        --spec-draft-n-max "$NMAX" --spec-draft-p-min "$PMIN" \
        $BEST_MTP_EXTRA
    done
  done
}

step_1c() {
  echo ">>> STEP 1C: Ryzen 9 9950X Thread Count & CCD Affinity Sweep <<<"
  # shellcheck disable=SC2086
  for T in 8 12 14 16; do
    run_case "1c_threads${T}_default" "$HIP_SRV" \
      --parallel 1 --moe-cache-mib "$BEST_CACHE_MIB" -t "$T" \
      $BEST_SAMPLING --spec-draft-n-max "$BEST_NMAX" --spec-draft-p-min "$BEST_PMIN" \
      $BEST_MTP_EXTRA
  done
  for T in 8 12 16; do
    OMP_PROC_BIND=close OMP_PLACES=cores \
    run_case "1c_threads${T}_bindclose" "$HIP_SRV" \
      --parallel 1 --moe-cache-mib "$BEST_CACHE_MIB" -t "$T" \
      $BEST_SAMPLING --spec-draft-n-max "$BEST_NMAX" --spec-draft-p-min "$BEST_PMIN" \
      $BEST_MTP_EXTRA
  done
}

step_1d() {
  echo ">>> STEP 1D: Pre-Warm 26.82 GiB PLE Table into OS Page Cache (Prefill A/B) <<<"
  echo "Pre-reading PLE shard ($S2) sequentially into OS page cache..."
  dd if="$S2" of=/dev/null bs=16M status=progress
  # shellcheck disable=SC2086
  run_case "1d_ple_warm_disjoint" "$HIP_SRV" \
    --parallel 1 --moe-cache-mib "$BEST_CACHE_MIB" -t "$BEST_THREADS" \
    $BEST_SAMPLING --spec-draft-n-max "$BEST_NMAX" --spec-draft-p-min "$BEST_PMIN" \
    $BEST_MTP_EXTRA
}

step_1e() {
  echo ">>> STEP 1E: A/B Test GGML_CUDA_FORCE_MMQ=ON Build <<<"
  if [[ ! -x "$MMQ_SRV" ]]; then
    echo "ERROR: $MMQ_SRV not found. Build it first with:"
    echo "  /home/asens/Projects/STRATA/handoff/phase2_build.sh mmq"
    exit 1
  fi
  # shellcheck disable=SC2086
  run_case "1e_hip_mmq_on" "$MMQ_SRV" \
    --parallel 1 --moe-cache-mib "$BEST_CACHE_MIB" -t "$BEST_THREADS" \
    $BEST_SAMPLING --spec-draft-n-max "$BEST_NMAX" --spec-draft-p-min "$BEST_PMIN" \
    $BEST_MTP_EXTRA
}

case "$STEP" in
  1a) step_1a ;;
  1b) step_1b ;;
  1c) step_1c ;;
  1d) step_1d ;;
  1e) step_1e ;;
  all)
    step_1a
    step_1b
    step_1c
    step_1d
    if [[ -x "$MMQ_SRV" ]]; then
      step_1e
    else
      echo "[NOTE] Skipping 1e: build-hip-mmq not built yet. Run ./phase2_build.sh mmq then --step 1e."
    fi
    ;;
  *)
    echo "Invalid --step '$STEP'. Expected: 1a | 1b | 1c | 1d | 1e | all"
    exit 1
    ;;
esac

echo ""
echo "Phase 1 ($STEP) complete. Results saved in $OUT_DIR"
