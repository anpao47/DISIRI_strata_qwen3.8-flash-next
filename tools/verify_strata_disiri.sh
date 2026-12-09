#!/usr/bin/env bash
# One-command regression & rebase verification gate for STRATA-DISIRI (ROCm0 / R9700 + 9950X).
#
# Usage:
#   ./tools/verify_strata_disiri.sh          # Full gate: Control D + Control P + Option 5A Mixed-Precision Dual-Band (~3 min)
#   ./tools/verify_strata_disiri.sh --quick  # Fast gate: Option 5A Mixed-Precision Dual-Band only (~60 s)
#
# Checks exact greedy SHA-256 parity (temp=0), throughput floors, Host RSS <= 37 GiB, and zero-copy prefetch count.
set -euo pipefail

ROOT="/home/asens/Projects/STRATA"
PY="$ROOT/.venv/bin/python"
BENCH_SH="$ROOT/handoff_c/bench_c.sh"
OUT_DIR="$ROOT/handoff_c/results"
DB_MODEL="${DB_MODEL:-/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused-00001-of-00002.gguf}"

QUICK=0
for arg in "$@"; do
  case "$arg" in
    --quick) QUICK=1 ;;
    -h|--help)
      sed -n '2,9p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $arg" >&2; exit 2 ;;
  esac
done

check_gate() {
  local label="$1"
  local exp_sha962="$2"
  local exp_sha7722="$3"
  local min_pp7722="$4"
  local min_tg="$5"
  local tg_idx="$6"       # 0 = 962 ctx, 1 = 7722 ctx
  local req_zc="${7:-0}"  # expected zerocopy prefetches (0 = skip check)

  "$PY" - "$OUT_DIR/${label}.result.txt" "$OUT_DIR/${label}.server.log" \
    "$label" "$exp_sha962" "$exp_sha7722" "$min_pp7722" "$min_tg" "$tg_idx" "$req_zc" <<'PYEOF'
import json, re, sys
from pathlib import Path

rpath, lpath, label, sha0, sha1, min_pp, min_tg, tg_idx, req_zc = sys.argv[1:]
min_pp, min_tg, tg_idx, req_zc = float(min_pp), float(min_tg), int(tg_idx), int(req_zc)

raw_txt = Path(rpath).read_text(errors="replace")
start = raw_txt.find("{")
if start < 0:
    raise RuntimeError(f"No JSON object found in {rpath}")
data, _ = json.JSONDecoder().raw_decode(raw_txt, start)
r0, r1 = data["runs"][0], data["runs"][1]
errs = []

if sha0 != "-" and r0["output_sha256"] != sha0:
    errs.append(f"962 SHA-256 mismatch: got {r0['output_sha256']}, expected {sha0}")
if sha1 != "-" and r1["output_sha256"] != sha1:
    errs.append(f"7722 SHA-256 mismatch: got {r1['output_sha256']}, expected {sha1}")
if r1["prompt_tps"] < min_pp:
    errs.append(f"7722 prefill below floor: {r1['prompt_tps']:.2f} < {min_pp:.2f} t/s")
tg_val = data["runs"][tg_idx]["decode_tps"]
if tg_val < min_tg:
    errs.append(f"decode[{tg_idx}] below floor: {tg_val:.2f} < {min_tg:.2f} t/s")
max_rss_gib = max(r0["rss_mib"], r1["rss_mib"]) / 1024.0
if max_rss_gib > 37.0:
    errs.append(f"Host RSS exceeded 37.0 GiB guardrail: {max_rss_gib:.2f} GiB")

zc_val = None
if req_zc > 0:
    log_txt = Path(lpath).read_text(errors="replace")
    m = re.search(r"zerocopy\s*=\s*(\d+)", log_txt)
    zc_val = int(m.group(1)) if m else 0
    if zc_val < req_zc:
        errs.append(f"zero-copy prefetch count below floor: {zc_val} < {req_zc}")

status = "PASS" if not errs else "FAIL"
print(f"[{status}] {label}: pp={r0['prompt_tps']:.1f}/{r1['prompt_tps']:.1f} t/s | "
      f"tg={r0['decode_tps']:.2f}/{r1['decode_tps']:.2f} t/s | "
      f"RSS={max_rss_gib:.2f} GiB | sha={r0['output_sha256']}/{r1['output_sha256']}"
      + (f" | zc={zc_val}" if zc_val is not None else ""))
if errs:
    for e in errs:
        print(f"  ERROR: {e}", file=sys.stderr)
    sys.exit(1)
PYEOF
}

echo "=== STRATA-DISIRI Regression Gate (HEAD=$(git -C "$ROOT/llama.cpp" rev-parse --short HEAD)) ==="

if [[ "$QUICK" == "0" ]]; then
  echo "--- Gate 1/3: Control D (Dynamic Cache 22272 MiB, n_max=3) ---"
  "$BENCH_SH" --label reg_control_d_n3 --mode cache --cache-mib 22272 --draft-max 3 --draft-p-min 0.0
  # Golden n_max=3 SHAs verified in Track C (c0_mtp_d_n3_p00 & c4_final_verify_d_n3)
  check_gate reg_control_d_n3 8d317a45e9a3dc94 ee74d132da05bfc0 980.0 70.0 1 0

  echo "--- Gate 2/3: Control P (Dynamic Cache 21504 MiB, n_max=3) ---"
  "$BENCH_SH" --label reg_control_p_n3 --mode cache --cache-mib 21504 --draft-max 3 --draft-p-min 0.0
  # Golden n_max=3 SHAs verified in Track C (c0_mtp_p_n3_p00)
  check_gate reg_control_p_n3 4c7b066d18d2bcac f89727d27fbd9e72 1220.0 67.0 1 0
fi

if [[ -f "$DB_MODEL" ]]; then
  echo "--- Gate 3/3: Track E Mixed-Precision Dual-Band DB33-Blend50 (ROCm_Host, n_max=3) ---"
  LLAMA_PIN_COLD_EXPERTS=0 "$BENCH_SH" \
    --label reg_db33_blend50_rocm_host_n3 \
    --mode dualband \
    --model "$DB_MODEL" \
    --draft-max 3 --draft-p-min 0.0 \
    -- --load-mode none
  check_gate reg_db33_blend50_rocm_host_n3 96602c52ea0bdc2e ed16f9891ef8a678 1440.0 68.0 0 570
else
  echo "SKIP Gate 3/3: DB_MODEL not found at $DB_MODEL" >&2
  exit 1
fi

echo "=== ALL STRATA-DISIRI REGRESSION GATES PASSED ==="
