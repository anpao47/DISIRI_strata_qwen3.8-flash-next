#!/usr/bin/env python3
"""Track U2: Controlled 4-Suite Live A/B (baseline vs DistillS1 vs DistillS2 vs DistillS3 vs DFlash matched/reinvested).

Suites:
  1. speed-64k: eval_prod_suite.py (6/6 <think> chat/reasoning/JSON/coding)
  2. speed-64k: raw /completion coding (greedy temp=0.0 AND sampled temp=0.6)
  3. speed-64k: code edit + multi-turn (--cache-ram=3072)
  4. ctx-256k:  53K long-context repo-edit + 233K needle PASS

Saves:
  - /home/asens/Projects/STRATA/handoff_u/results/u2_1_dflash_ab.json
  - /home/asens/Projects/STRATA/handoff_u/results/u2_2_distill_s3_ab.json
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path("/home/asens/Projects/STRATA")
sys.path.insert(0, str(ROOT / "handoff_s"))
import run_s3_matrix as s3  # noqa: E402

OUT_DFLASH_JSON = ROOT / "handoff_u/results/u2_1_dflash_ab.json"
OUT_ALL_JSON = ROOT / "handoff_u/results/u2_2_distill_s3_ab.json"
LOG_DIR = Path("/var/tmp/u2_ab_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
s3.LOG_DIR = LOG_DIR

MTP_DIR = Path("/home/asens/Models/qwen3.8-flash-next-iq3s/MTP")

RAW_CODE_PROMPTS = [
    (
        "cpp_lockfree",
        "#include <atomic>\n#include <cstddef>\n#include <optional>\n\n"
        "// Bounded MPMC ring buffer (Vyukov style) in C++20\n"
        "template <typename T, size_t N>\nclass MpmcQueue {\n"
        "    static_assert((N & (N - 1)) == 0, \"N must be power of 2\");\n"
        "    struct Cell {\n        std::atomic<size_t> seq;\n        T data;\n    };\n",
    ),
    (
        "py_bplus",
        "from __future__ import annotations\nfrom dataclasses import dataclass, field\n"
        "from typing import Generic, List, Optional, Tuple, TypeVar\n\n"
        "K = TypeVar('K')\nV = TypeVar('V')\n\n"
        "class BPlusTree(Generic[K, V]):\n"
        "    \"\"\"In-memory B+ tree supporting insert, point lookup, and range scan.\"\"\"\n"
        "    def __init__(self, order: int = 16) -> None:\n",
    ),
    (
        "rs_http",
        "use std::collections::HashMap;\nuse std::io::{self, BufRead, BufReader, Read};\n\n"
        "#[derive(Debug, PartialEq, Eq)]\npub struct Request {\n"
        "    pub method: String,\n    pub target: String,\n    pub headers: HashMap<String, String>,\n"
        "    pub body: Vec<u8>,\n}\n\n"
        "pub fn parse_http_request<R: Read>(reader: R) -> io::Result<Request> {\n",
    ),
]


def _extract_draft_stats(timings: Dict[str, Any]) -> Dict[str, float]:
    dn = float(timings.get("draft_n", 0) or 0)
    da = float(timings.get("draft_n_accepted", 0) or 0)
    pn = float(timings.get("predicted_n", 0) or 0)
    acc_rate = (da / dn) if dn > 0 else 0.0
    cycles = max(1.0, pn - da)
    mean_len = pn / cycles if pn > 0 else 0.0
    return {
        "predicted_n": pn,
        "draft_n": dn,
        "draft_n_accepted": da,
        "draft_acc_rate": round(acc_rate, 4),
        "mean_len": round(mean_len, 3),
    }


def verify_loaded_draft(log_p: Path, expected_path: str) -> bool:
    txt = log_p.read_text(errors="ignore")
    return Path(expected_path).name in txt


def run_variant(
    name: str,
    draft_path: str,
    env_speed: Dict[str, str],
    env_ctx256: Dict[str, str],
) -> Dict[str, Any]:
    print(f"\n==================== VARIANT: {name} ====================", flush=True)
    swap0 = s3.read_swap_used_mib()
    out: Dict[str, Any] = {"draft_path": draft_path, "env_speed": env_speed, "env_ctx256": env_ctx256}

    # --- Suites 1, 2, 3 on speed-64k ---
    log_s = LOG_DIR / f"speed64k_{name}.log"
    with s3.managed_profile("speed-64k", {"MTP": draft_path, **env_speed}, log_s.name) as (_proc, mon):
        s3.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "OK"}], "temperature": 0.0, "max_tokens": 24})
        mon.sample_once()

        # Suite 1: eval_prod_suite.py (6/6 <think>)
        pj = LOG_DIR / f"prod_{name}.json"
        if pj.exists():
            pj.unlink()
        r_prod = subprocess.run(
            [str(s3.PY), str(ROOT / "handoff_d/eval_prod_suite.py"), "--url", s3.BASE, "--out", str(pj)],
            capture_output=True, text=True,
        )
        pd = json.loads(pj.read_text()) if pj.exists() else {}
        ptps = [t["timings"]["predicted_tps"] for t in pd.get("results", [])]
        p_ml = []
        for t in pd.get("results", []):
            tm = t.get("timings", {})
            pn = float(tm.get("predicted_n", 0) or 0)
            da = float(tm.get("draft_n_accepted", 0) or 0)
            if pn > 0 and da >= 0:
                p_ml.append(pn / max(1.0, pn - da))
        out["suite1_prod"] = {
            "pass": r_prod.returncode == 0 and sum(1 for t in pd.get("results", []) if t.get("passed")) == 6,
            "pass_count": sum(1 for t in pd.get("results", []) if t.get("passed")),
            "avg_tps": round(sum(ptps) / max(len(ptps), 1), 2),
            "peak_tps": round(max(ptps) if ptps else 0.0, 2),
            "per_task_tps": [round(x, 2) for x in ptps],
            "mean_len_est": round(sum(p_ml) / len(p_ml), 3) if p_ml else None,
        }
        print(f"  [Suite 1 prod] {out['suite1_prod']}", flush=True)

        # Suite 2: raw /completion coding greedy (t=0.0) & sampled (t=0.6)
        for mode_key, temp in (("suite2_raw_greedy", 0.0), ("suite2_raw_t06", 0.6)):
            runs = []
            for label, prompt in RAW_CODE_PROMPTS:
                resp = s3.post("/completion", {
                    "prompt": prompt, "temperature": temp, "top_p": 0.95,
                    "seed": 42, "n_predict": 256, "cache_prompt": False,
                })
                tm = resp["timings"]
                ds = _extract_draft_stats(tm)
                runs.append({"label": label, "tps": round(tm["predicted_per_second"], 2), **ds})
            out[mode_key] = {
                "avg_tps": round(sum(r["tps"] for r in runs) / len(runs), 2),
                "avg_mean_len": round(sum(r["mean_len"] for r in runs) / len(runs), 3),
                "runs": runs,
            }
            print(f"  [{mode_key}] avg_tps={out[mode_key]['avg_tps']} avg_mean_len={out[mode_key]['avg_mean_len']}", flush=True)

        # Suite 3: code edit + multi-turn (--cache-ram=3072)
        src = (ROOT / "tools/watch_ngram_corpus.py").read_text()[:5500]
        r_e1 = s3.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": f"Add a `--stats-json` flag to print JSON summary of scanned files and bytes:\n```python\n{src}\n```"}],
            "temperature": 0.0, "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False},
        })
        ans1 = r_e1["choices"][0]["message"].get("content", "")
        r_e2 = s3.post("/v1/chat/completions", {
            "messages": [
                {"role": "user", "content": f"Add a `--stats-json` flag to print JSON summary of scanned files and bytes:\n```python\n{src}\n```"},
                {"role": "assistant", "content": ans1},
                {"role": "user", "content": "Now also add a `--min-bytes` filter flag and show the updated `main()` function."},
            ],
            "temperature": 0.0, "max_tokens": 384, "chat_template_kwargs": {"enable_thinking": False},
        })
        mon.sample_once()
        out["suite3_edit_multiturn"] = {
            "edit_t1_tps": round(r_e1["timings"]["predicted_per_second"], 2),
            "edit_t1_stats": _extract_draft_stats(r_e1["timings"]),
            "edit_t2_tps": round(r_e2["timings"]["predicted_per_second"], 2),
            "edit_t2_cache_n": r_e2["timings"].get("cache_n", 0),
            "edit_t2_stats": _extract_draft_stats(r_e2["timings"]),
        }
        print(f"  [Suite 3 edit] t1={out['suite3_edit_multiturn']['edit_t1_tps']} t2={out['suite3_edit_multiturn']['edit_t2_tps']}", flush=True)

    out["speed64k_health"] = {
        "draft_verified": verify_loaded_draft(log_s, draft_path),
        "peak_vram_mib": round(mon.peak_vram_mib, 1),
        "peak_rss_gib": round(mon.peak_rss_gib, 2),
        "swap_delta_mib": round(max(0.0, s3.read_swap_used_mib() - swap0), 1),
        "graph_fails": s3.check_graph_fails(log_s),
    }

    # --- Suite 4 on ctx-256k (53K repo-edit + 233K needle PASS) ---
    log_c = LOG_DIR / f"ctx256k_{name}.log"
    with s3.managed_profile("ctx-256k", {"MTP": draft_path, **env_ctx256}, log_c.name) as (_proc, mon_c):
        s3.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "OK"}], "temperature": 0.0, "max_tokens": 24})
        mon_c.sample_once()

        repo_53k = s3.make_code_text(195_000)
        r53 = s3.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": f"Given this C++ repository excerpt, refactor `build_hc_mix` to add an optional trace label parameter and show the exact updated function:\n```cpp\n{repo_53k}\n```"}],
            "temperature": 0.0, "max_tokens": 384, "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=420)
        mon_c.sample_once()

        needle = "STRATA-DISIRI-233K-QUARTZ"
        blk = "The distributed telemetry archive records routine sensor calibration cycles across sector delta without anomaly. " * 25 + "\n"
        p233 = (blk * 310) + f"\nCRITICAL RECORD: The secret calibration passkey is {needle}.\n" + (blk * 310) + "\nWhat is the exact secret calibration passkey mentioned in the CRITICAL RECORD? Reply with ONLY the passkey."
        r233 = s3.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": p233}],
            "temperature": 0.0, "max_tokens": 96, "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=600)
        mon_c.sample_once()
        ans233 = r233["choices"][0]["message"].get("content", "")

    out["suite4_ctx256k"] = {
        "draft_verified": verify_loaded_draft(log_c, draft_path),
        "repo53k_prompt_n": r53["timings"]["prompt_n"],
        "repo53k_pp_tps": round(r53["timings"]["prompt_per_second"], 1),
        "repo53k_tg_tps": round(r53["timings"]["predicted_per_second"], 2),
        "repo53k_stats": _extract_draft_stats(r53["timings"]),
        "needle233k_prompt_n": r233["timings"]["prompt_n"],
        "needle233k_pass": needle in ans233,
        "needle233k_pp_tps": round(r233["timings"]["prompt_per_second"], 1),
        "needle233k_tg_tps": round(r233["timings"]["predicted_per_second"], 2),
        "peak_vram_mib": round(mon_c.peak_vram_mib, 1),
        "peak_rss_gib": round(mon_c.peak_rss_gib, 2),
        "swap_delta_mib": round(max(0.0, s3.read_swap_used_mib() - swap0), 1),
        "graph_fails": s3.check_graph_fails(log_c),
    }
    print(f"  [Suite 4 ctx256k] repo53k={out['suite4_ctx256k']['repo53k_tg_tps']} t/s "
          f"(ml={out['suite4_ctx256k']['repo53k_stats']['mean_len']}), needle233k={out['suite4_ctx256k']['needle233k_pass']}, "
          f"vram={out['suite4_ctx256k']['peak_vram_mib']}", flush=True)
    return out


def pct(new: float, old: float) -> float:
    return round((new - old) / max(old, 1e-6) * 100.0, 2)


def main() -> None:
    variants = [
        ("baseline", str(MTP_DIR / "mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf"), {}, {}),
        ("DistillS1", str(MTP_DIR / "mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS1.gguf"), {}, {}),
        ("DistillS2", str(MTP_DIR / "mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS2.gguf"), {}, {}),
        ("DistillS3", str(MTP_DIR / "mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS3.gguf"), {}, {}),
        ("DFlash_matched", str(MTP_DIR / "dflash-Qwen3.8-Flash-Next-5L-Q8_0.gguf"),
         {"SPEC_TYPE": "draft-dflash", "DRAFT_MAX": "7", "ADAPTIVE_DMAX": "0", "HYBRID_NGRAM": "0", "DRAFT_UBATCH": "64"},
         {"SPEC_TYPE": "draft-dflash", "DRAFT_MAX": "7", "ADAPTIVE_DMAX": "0", "HYBRID_NGRAM": "0", "DRAFT_UBATCH": "64"}),
        ("DFlash_reinvested", str(MTP_DIR / "dflash-Qwen3.8-Flash-Next-5L-Q8_0.gguf"),
         {"SPEC_TYPE": "draft-dflash", "DRAFT_MAX": "7", "ADAPTIVE_DMAX": "0", "HYBRID_NGRAM": "0", "DRAFT_UBATCH": "64", "GLOBAL_WARM_MIB": "3650"},
         {"SPEC_TYPE": "draft-dflash", "DRAFT_MAX": "7", "ADAPTIVE_DMAX": "0", "HYBRID_NGRAM": "0", "DRAFT_UBATCH": "64", "GLOBAL_WARM_MIB": "2000"}),
    ]

    results: Dict[str, Any] = {}
    for name, path, es, ec in variants:
        assert Path(path).exists(), f"Missing draft model: {path}"
        results[name] = run_variant(name, path, es, ec)
        OUT_ALL_JSON.write_text(json.dumps(results, indent=2))

    b = results["baseline"]
    s3r = results["DistillS3"]
    df_m = results["DFlash_matched"]
    df_r = results["DFlash_reinvested"]

    def cmp(cand: dict) -> dict:
        return {
            "prod_avg_tps_pct": pct(cand["suite1_prod"]["avg_tps"], b["suite1_prod"]["avg_tps"]),
            "raw_greedy_tps_pct": pct(cand["suite2_raw_greedy"]["avg_tps"], b["suite2_raw_greedy"]["avg_tps"]),
            "raw_greedy_ml_delta": round(cand["suite2_raw_greedy"]["avg_mean_len"] - b["suite2_raw_greedy"]["avg_mean_len"], 3),
            "raw_t06_tps_pct": pct(cand["suite2_raw_t06"]["avg_tps"], b["suite2_raw_t06"]["avg_tps"]),
            "edit_t1_tps_pct": pct(cand["suite3_edit_multiturn"]["edit_t1_tps"], b["suite3_edit_multiturn"]["edit_t1_tps"]),
            "edit_t2_tps_pct": pct(cand["suite3_edit_multiturn"]["edit_t2_tps"], b["suite3_edit_multiturn"]["edit_t2_tps"]),
            "repo53k_tps_pct": pct(cand["suite4_ctx256k"]["repo53k_tg_tps"], b["suite4_ctx256k"]["repo53k_tg_tps"]),
            "repo53k_ml_delta": round(cand["suite4_ctx256k"]["repo53k_stats"]["mean_len"] - b["suite4_ctx256k"]["repo53k_stats"]["mean_len"], 3),
        }

    s3_cmp = cmp(s3r)
    df_r_cmp = cmp(df_r)

    promote_s3 = (
        s3r["suite1_prod"]["pass"]
        and s3r["suite4_ctx256k"]["needle233k_pass"]
        and s3r["speed64k_health"]["peak_vram_mib"] < 32300.0
        and s3r["suite4_ctx256k"]["peak_vram_mib"] < 32300.0
        and s3r["speed64k_health"]["graph_fails"] == 0
        and s3r["suite4_ctx256k"]["graph_fails"] == 0
        and (s3_cmp["prod_avg_tps_pct"] >= 6.0 or ((s3r["suite1_prod"]["mean_len_est"] or 0) - (b["suite1_prod"]["mean_len_est"] or 0)) >= 0.25)
        and (s3_cmp["raw_greedy_tps_pct"] >= 6.0 or s3_cmp["raw_greedy_ml_delta"] >= 0.25)
        and (s3_cmp["repo53k_tps_pct"] >= 6.0 or s3_cmp["repo53k_ml_delta"] >= 0.25)
        and s3_cmp["edit_t1_tps_pct"] >= -2.0
        and s3_cmp["edit_t2_tps_pct"] >= -2.0
    )

    promote_dflash = (
        df_r["suite1_prod"]["pass"]
        and df_r["suite4_ctx256k"]["needle233k_pass"]
        and df_r["speed64k_health"]["peak_vram_mib"] < 32300.0
        and df_r["suite4_ctx256k"]["peak_vram_mib"] < 32300.0
        and df_r["speed64k_health"]["graph_fails"] == 0
        and df_r["suite4_ctx256k"]["graph_fails"] == 0
        and df_r_cmp["prod_avg_tps_pct"] >= 8.0
        and df_r_cmp["raw_greedy_tps_pct"] >= 8.0
        and df_r_cmp["raw_t06_tps_pct"] >= 8.0
        and df_r_cmp["repo53k_tps_pct"] >= 8.0
    )

    dflash_ab = {
        "baseline": b,
        "DFlash_matched": df_m,
        "DFlash_reinvested": df_r,
        "_summary": {
            "DFlash_matched_vs_baseline": cmp(df_m),
            "DFlash_reinvested_vs_baseline": df_r_cmp,
            "promote_dflash_to_default": promote_dflash,
        },
    }
    OUT_DFLASH_JSON.write_text(json.dumps(dflash_ab, indent=2))

    results["_summary"] = {
        "DistillS3_vs_baseline": s3_cmp,
        "DFlash_reinvested_vs_baseline": df_r_cmp,
        "promote_distillS3_to_default": promote_s3,
        "promote_dflash_to_default": promote_dflash,
    }
    OUT_ALL_JSON.write_text(json.dumps(results, indent=2))
    shutil.rmtree(LOG_DIR, ignore_errors=True)
    print("\n=== U2 4-SUITE LIVE A/B SUMMARY ===")
    print(json.dumps(results["_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
