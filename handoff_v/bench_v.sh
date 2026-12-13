#!/usr/bin/env bash
# Track V benchmark wrapper around tools/bench_server.py for STRATA-DISIRI.
#
# Defaults to Track U production baseline: DB33-Blend50-Fused + MTP-shared-IQ4_NL-exps-Fused,
# ROCm0 exclusive, GGML_SCHED_MAPPED_SPLIT=1, GGML_CUDA_FUSE_HC_PRE_WUP=1,
# LLAMA_MTP_VOCAB_SHORTLIST=98304, LLAMA_MTP_GPU_ARGMAX=1, LLAMA_MTP_DEV_DRAFT_H=1,
# LLAMA_MTP_DRAFT_KV_WINDOW=4096, LLAMA_MTP_DRAFT_KV_SINKS=256,
# GGML_MMID_CCD_GROUPS=-1, --load-mode none -lzm on.
#
# Examples:
#   ./bench_v.sh --label v1_mmvq_polish --global-warm-mib 2640 --global-warm-epf1 /home/asens/Projects/STRATA/profiles/qwen38_125b_blend50_coding_merged8k.epf1 --draft-max 4 --draft-lm-head-q4 q4_0 --hip-graph-debug
#   ./bench_v.sh --label v2_1_distill_s4 --mtp /home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS4.gguf --global-warm-mib 2640 --global-warm-epf1 /home/asens/Projects/STRATA/profiles/qwen38_125b_blend50_coding_merged8k.epf1 --draft-max 6 --adaptive-dmax 1 --draft-lm-head-q4 q4_0
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
OUT_DIR="$ROOT/handoff_v/results"
mkdir -p "$OUT_DIR"

exec env OUT_DIR_OVERRIDE="$OUT_DIR" bash -c '
  SCRIPT=$(sed "s|OUT_DIR=\"\$ROOT/handoff_t/results\"|OUT_DIR=\"$OUT_DIR_OVERRIDE\"|" /home/asens/Projects/STRATA/handoff_t/bench_t.sh)
  bash -euo pipefail -c "$SCRIPT" -- "$@"
' _ "$@"
