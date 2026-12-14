#!/usr/bin/env python3
"""Track V2.1: Controlled 4-Suite Live A/B (baseline vs DistillS1 vs DistillS2 vs DistillS3 vs DistillS4).

Saves:
  - /home/asens/Projects/STRATA/handoff_v/results/v2_1_distill_s4_ab.json
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path("/home/asens/Projects/STRATA")
sys.path.insert(0, str(ROOT / "handoff_u"))
sys.path.insert(0, str(ROOT / "handoff_s"))
import run_s3_matrix as s3  # noqa: E402
import bench_u2_ab as u2  # noqa: E402

OUT_JSON = ROOT / "handoff_v/results/v2_1_distill_s4_ab.json"
LOG_DIR = Path("/var/tmp/v2_ab_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
s3.LOG_DIR = LOG_DIR
u2.LOG_DIR = LOG_DIR

MTP_DIR = Path("/home/asens/Models/qwen3.8-flash-next-iq3s/MTP")


def main() -> None:
    variants = [
        ("baseline", str(MTP_DIR / "mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf"), {}, {}),
        ("DistillS1", str(MTP_DIR / "mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS1.gguf"), {}, {}),
        ("DistillS2", str(MTP_DIR / "mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS2.gguf"), {}, {}),
        ("DistillS3", str(MTP_DIR / "mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS3.gguf"), {}, {}),
        ("DistillS4", str(MTP_DIR / "mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS4.gguf"), {}, {}),
    ]

    results: Dict[str, Any] = {}
    for name, path, es, ec in variants:
        assert Path(path).exists(), f"Missing draft model: {path}"
        results[name] = u2.run_variant(name, path, es, ec)
        OUT_JSON.write_text(json.dumps(results, indent=2))

    b = results["baseline"]
    s4 = results["DistillS4"]

    def cmp(cand: dict) -> dict:
        return {
            "prod_avg_tps_pct": u2.pct(cand["suite1_prod"]["avg_tps"], b["suite1_prod"]["avg_tps"]),
            "raw_greedy_tps_pct": u2.pct(cand["suite2_raw_greedy"]["avg_tps"], b["suite2_raw_greedy"]["avg_tps"]),
            "raw_greedy_ml_delta": round(cand["suite2_raw_greedy"]["avg_mean_len"] - b["suite2_raw_greedy"]["avg_mean_len"], 3),
            "raw_t06_tps_pct": u2.pct(cand["suite2_raw_t06"]["avg_tps"], b["suite2_raw_t06"]["avg_tps"]),
            "raw_t06_ml_delta": round(cand["suite2_raw_t06"]["avg_mean_len"] - b["suite2_raw_t06"]["avg_mean_len"], 3),
            "edit_t1_tps_pct": u2.pct(cand["suite3_edit_multiturn"]["edit_t1_tps"], b["suite3_edit_multiturn"]["edit_t1_tps"]),
            "edit_t2_tps_pct": u2.pct(cand["suite3_edit_multiturn"]["edit_t2_tps"], b["suite3_edit_multiturn"]["edit_t2_tps"]),
            "repo53k_tps_pct": u2.pct(cand["suite4_ctx256k"]["repo53k_tg_tps"], b["suite4_ctx256k"]["repo53k_tg_tps"]),
            "repo53k_ml_delta": round(cand["suite4_ctx256k"]["repo53k_stats"]["mean_len"] - b["suite4_ctx256k"]["repo53k_stats"]["mean_len"], 3),
        }

    s4_cmp = cmp(s4)
    net_4suite_avg_pct = round(
        (s4_cmp["prod_avg_tps_pct"] + s4_cmp["raw_greedy_tps_pct"] + s4_cmp["raw_t06_tps_pct"] + s4_cmp["repo53k_tps_pct"]) / 4.0,
        2,
    )
    # Strict Track V Promotion Gate:
    # >= +3% net t/s across eval_prod_suite, raw_greedy, raw_t06, and 53K repo-edit
    # with ZERO regressions (>= 0.0% on every suite!), 6/6 prod PASS, 233K needle PASS, VRAM < 32300, 0 graph fails.
    promote_s4 = (
        s4["suite1_prod"]["pass"]
        and s4["suite4_ctx256k"]["needle233k_pass"]
        and s4["speed64k_health"]["peak_vram_mib"] < 32300.0
        and s4["suite4_ctx256k"]["peak_vram_mib"] < 32300.0
        and s4["speed64k_health"]["graph_fails"] == 0
        and s4["suite4_ctx256k"]["graph_fails"] == 0
        and net_4suite_avg_pct >= 3.0
        and s4_cmp["prod_avg_tps_pct"] >= 0.0
        and s4_cmp["raw_greedy_tps_pct"] >= 0.0
        and s4_cmp["raw_t06_tps_pct"] >= 0.0
        and s4_cmp["repo53k_tps_pct"] >= 0.0
    )

    results["_summary"] = {
        "DistillS3_vs_baseline": cmp(results["DistillS3"]),
        "DistillS4_vs_baseline": s4_cmp,
        "DistillS4_net_4suite_avg_pct": net_4suite_avg_pct,
        "promote_distillS4_to_default": promote_s4,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))
    shutil.rmtree(LOG_DIR, ignore_errors=True)
    print("\n=== V2.1 4-SUITE LIVE A/B SUMMARY ===")
    print(json.dumps(results["_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
