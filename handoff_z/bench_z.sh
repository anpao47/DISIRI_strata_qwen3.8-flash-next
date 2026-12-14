#!/usr/bin/env bash
# Track Z benchmark wrapper around tools/bench_server.py for STRATA-DISIRI.
#
# Defaults to Track Y production baseline (strata-disiri-track-y @ 0ff9f9e):
# DB33-Blend50-Fused + MTP-shared-IQ4_NL-exps-Fused, ROCm0 exclusive,
# GOMP_SPINCOUNT=5000000, GGML_SCHED_MAPPED_SPLIT=1, GGML_CUDA_FUSE_HC_PRE_WUP=1,
# LLAMA_MTP_VOCAB_SHORTLIST=98304, LLAMA_MTP_GPU_ARGMAX=1, LLAMA_MTP_DEV_DRAFT_H=1,
# LLAMA_MTP_DRAFT_KV_WINDOW=4096, LLAMA_MTP_DRAFT_KV_SINKS=256,
# GGML_MMID_CCD_GROUPS=-1, --load-mode none -lzm on.
#
# Examples:
#   ./bench_z.sh --label z1_sc0 --global-warm-mib 2640 --global-warm-epf1 /home/asens/Projects/STRATA/profiles/qwen38_125b_blend50_coding_merged8k.epf1 --draft-max 4 --draft-lm-head-q4 q4_0 --hip-graph-debug
#   LLAMA_DUAL_BAND_SPLIT_COLD=1 LLAMA_DUAL_BAND_SPLIT_COLD_PCT=35 LLAMA_DUAL_BAND_SPLIT_COLD_MIN_EXPERTS=10 LLAMA_DUAL_BAND_SPLIT_COLD_MAX_GPU=5 ./bench_z.sh --label z1_sc1 --global-warm-mib 2640 --global-warm-epf1 /home/asens/Projects/STRATA/profiles/qwen38_125b_blend50_coding_merged8k.epf1 --draft-max 4 --draft-lm-head-q4 q4_0 --hip-graph-debug
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
OUT_DIR="$ROOT/handoff_z/results"
mkdir -p "$OUT_DIR"

export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-5000000}"

exec env OUT_DIR_OVERRIDE="$OUT_DIR" bash -c '
  SCRIPT=$(sed "s|OUT_DIR=\"\$ROOT/handoff_t/results\"|OUT_DIR=\"$OUT_DIR_OVERRIDE\"|" /home/asens/Projects/STRATA/handoff_t/bench_t.sh)
  bash -euo pipefail -c "$SCRIPT" -- "$@"
' _ "$@"
