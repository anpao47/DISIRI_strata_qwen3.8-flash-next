#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
PY="$ROOT/.venv/bin/python"
BENCH="$ROOT/tools/bench_server.py"
PROF="$ROOT/tools/profile_experts.py"
HIP_SRV="$ROOT/build-hip/bin/llama-server"

S1="/home/asens/Models/qwen3.8-flash-next-iq3s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
MTP="/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf"
TRACE="$ROOT/profiles/qwen38_iq3s_calib.mct1"
EPF="$ROOT/profiles/qwen38_iq3s.epf1"

echo "=== STEP 1: BUILD EPF1 PROFILE FROM CALIBRATION TRACE ==="
"$PY" "$PROF" "$TRACE" --out-profile "$EPF" --out-json "$ROOT/profiles/qwen38_iq3s_report.json" --vram-gib 16 20 21 22 24

COMMON_ARGS=(
  "$HIP_SRV" -lv 4 -m "$S1"
  -md "$MTP" --spec-type draft-mtp --spec-draft-n-max 4
  --device ROCm0 --split-mode none -ngl 999 -cmoe
  --moe-cache-mib 21504
  -ot per_layer_token_embd=CPU
  --fit off -fa on -ctk q8_0 -ctv q8_0
  -c 16384 -t 16 -b 1024 -ub 1024
)

echo "=== STEP 2: STOCK LLAMA.CPP HIP + MTP (cold start, cpu-share=0.0 pure PCIe) ==="
"$PY" "$BENCH" --label "q38_stock_cs00" --port 8093 --warmup 0 --prompt-tokens 256 2048 --n-predict 256 -- \
  "${COMMON_ARGS[@]}" --moe-cache-cpu-share 0.0

echo "=== STEP 3: STOCK LLAMA.CPP HIP + MTP (cold start, cpu-share=0.85) ==="
"$PY" "$BENCH" --label "q38_stock_cs85" --port 8093 --warmup 0 --prompt-tokens 256 2048 --n-predict 256 -- \
  "${COMMON_ARGS[@]}" --moe-cache-cpu-share 0.85

echo "=== STEP 4: STRATA-DISIRI (EPF1 Pre-Warm + Disjoint VRAM/RAM, cpu-share=0.50) ==="
"$PY" "$BENCH" --label "q38_disiri_disjoint_cs50" --port 8093 --warmup 0 --prompt-tokens 256 2048 --n-predict 256 \
  --env "LLAMA_MOE_CACHE_PROFILE=$EPF" --env "LLAMA_MOE_CACHE_DISJOINT=1" -- \
  "${COMMON_ARGS[@]}" --moe-cache-cpu-share 0.50

echo "=== STEP 5: STRATA-DISIRI (EPF1 Pre-Warm + Disjoint VRAM/RAM, cpu-share=0.85) ==="
"$PY" "$BENCH" --label "q38_disiri_disjoint_cs85" --port 8093 --warmup 0 --prompt-tokens 256 2048 --n-predict 256 \
  --env "LLAMA_MOE_CACHE_PROFILE=$EPF" --env "LLAMA_MOE_CACHE_DISJOINT=1" -- \
  "${COMMON_ARGS[@]}" --moe-cache-cpu-share 0.85

echo "=== STEP 6: STRATA-DISIRI (EPF1 Pre-Warm + Pinned DMA 46GiB, cpu-share=0.85) ==="
"$PY" "$BENCH" --label "q38_disiri_pinned_cs85" --port 8093 --warmup 0 --prompt-tokens 256 2048 --n-predict 256 \
  --env "LLAMA_MOE_CACHE_PROFILE=$EPF" --env "GGML_CUDA_REGISTER_HOST=1" --env "LLAMA_MOE_CACHE_PIN_MIB=48128" -- \
  "${COMMON_ARGS[@]}" --moe-cache-cpu-share 0.85
