#!/usr/bin/env bash
# Track U benchmark wrapper around tools/bench_server.py for STRATA-DISIRI.
#
# Defaults to Track T production baseline: DB33-Blend50-Fused + MTP-shared-IQ4_NL-exps-Fused,
# ROCm0 exclusive, GGML_SCHED_MAPPED_SPLIT=1, GGML_CUDA_FUSE_HC_PRE_WUP=1,
# LLAMA_MTP_VOCAB_SHORTLIST=98304, LLAMA_MTP_GPU_ARGMAX=1, LLAMA_MTP_DEV_DRAFT_H=1,
# LLAMA_MTP_DRAFT_KV_WINDOW=4096, LLAMA_MTP_DRAFT_KV_SINKS=256,
# GGML_MMID_CCD_GROUPS=-1, --load-mode none -lzm on.
#
# Examples:
#   ./bench_u.sh --label u1_gemm_fix --global-warm-mib 2580 --global-warm-epf1 /home/asens/Projects/STRATA/profiles/qwen38_125b_blend50_coding_merged8k.epf1 --draft-max 4 --draft-lm-head-q4 q4_0 --hip-graph-debug
#   ./bench_u.sh --label u2_1_dflash --spec-type draft-dflash --mtp /home/asens/Models/qwen3.8-flash-next-iq3s/MTP/dflash-Qwen3.8-Flash-Next-5L-Q8_0.gguf --global-warm-mib 3500 --global-warm-epf1 /home/asens/Projects/STRATA/profiles/qwen38_125b_blend50_coding_merged8k.epf1 --draft-max 8 --hip-graph-debug
#   ./bench_u.sh --label u2_2_distill_s3 --mtp /home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS3.gguf --global-warm-mib 2580 --global-warm-epf1 /home/asens/Projects/STRATA/profiles/qwen38_125b_blend50_coding_merged8k.epf1 --draft-max 6 --adaptive-dmax 1 --draft-lm-head-q4 q4_0
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
OUT_DIR="$ROOT/handoff_u/results"
mkdir -p "$OUT_DIR"

# Delegate directly to bench_t.sh while redirecting output artifacts to handoff_u/results
# (bench_t.sh already supports --spec-type, --mtp, --global-warm-mib, --draft-max, --adaptive-dmax, etc.)
exec env OUT_DIR_OVERRIDE="$OUT_DIR" bash -c '
  SCRIPT=$(sed "s|OUT_DIR=\"\$ROOT/handoff_t/results\"|OUT_DIR=\"$OUT_DIR_OVERRIDE\"|" /home/asens/Projects/STRATA/handoff_t/bench_t.sh)
  bash -euo pipefail -c "$SCRIPT" -- "$@"
' _ "$@"
