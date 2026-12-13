#!/usr/bin/env python3
"""Track T Step T2.2: Controlled 4-Suite Live A/B (baseline vs DistillS1 vs DistillS2).

Suites:
  1. speed-64k: eval_prod_suite.py (6/6 <think> chat/reasoning/JSON/coding)
  2. speed-64k: raw /completion coding (greedy temp=0.0 AND sampled temp=0.6)
  3. speed-64k: code edit + multi-turn (--cache-ram=3072)
  4. ctx-256k:  53K long-context repo-edit + 233K needle PASS

Saves results to /home/asens/Projects/STRATA/handoff_t/results/t2_2_distill_s2_ab.json.
"""
from __future__ import annotations

import json
import sys
import subprocess
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path("/home/asens/Projects/STRATA")
sys.path.insert(0, str(ROOT / "handoff_s"))
import run_s3_matrix as s3  # noqa: E402

OUT_JSON = ROOT / "handoff_t/results/t2_2_distill_s2_ab.json"
LOG_DIR = ROOT / "handoff_t/results/t2_2_ab_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
s3.LOG_DIR = LOG_DIR

MTP_DIR = Path("/home/asens/Models/qwen3.8-flash-next-iq3s/MTP")
VARIANTS = [
    ("baseline", str(MTP_DIR / "mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf")),
    ("DistillS1", str(MTP_DIR / "mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS1.gguf")),
    ("DistillS2", str(MTP_DIR / "mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS2.gguf")),
]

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
    # Approximate mean_len per verification step:
    # Each rejected draft ends a step, or full acceptance ends a step; exact accepted_per_draft = da / dn
    acc_rate = (da / dn) if dn > 0 else 0.0
    # Wait: number of verify cycles ~= (pn - da) if every cycle emits 1 bonus + accepted tokens!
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


def run_variant(name: str, mtp_path: str) -> Dict[str, Any]:
    print(f"\n==================== VARIANT: {name} ====================", flush=True)
    swap0 = s3.read_swap_used_mib()
    out: Dict[str, Any] = {"mtp_path": mtp_path}

    # --- Suites 1, 2, 3 on speed-64k ---
    log_s = LOG_DIR / f"speed64k_{name}.log"
    with s3.managed_profile("speed-64k", {"MTP": mtp_path}, log_s.name) as (_proc, mon):
        # Warmup
        s3.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "OK"}], "temperature": 0.0, "max_tokens": 24})
        mon.sample_once()

        # Suite 1: eval_prod_suite.py (6/6 <think>)
        pj = LOG_DIR / f"prod_{name}.json"
        if pj.exists():
            pj.unlink()
        r_prod = subprocess.run(
            [str(s3.PY), str(ROOT / "handoff_d/eval_prod_suite.py"), "--url", s3.BASE, "--out", str(pj)],
            capture_output=True,
            text=True,
        )
        pd = json.loads(pj.read_text()) if pj.exists() else {}
        ptps = [t["timings"]["predicted_tps"] for t in pd.get("results", [])]
        p_ml = []
        for t in pd.get("results", []):
            tm = t.get("timings", {})
            pn = float(tm.get("predicted_n", 0) or 0)
            da = float(tm.get("draft_n_accepted", 0) or 0)
            if pn > 0 and da > 0:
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

        # Suite 2a: raw /completion coding greedy (temp=0.0) & Suite 2b: sampled (temp=0.6, seed=42)
        for mode_key, temp in (("suite2_raw_greedy", 0.0), ("suite2_raw_t06", 0.6)):
            runs = []
            for label, prompt in RAW_CODE_PROMPTS:
                resp = s3.post(
                    "/completion",
                    {
                        "prompt": prompt,
                        "temperature": temp,
                        "top_p": 0.95,
                        "seed": 42,
                        "n_predict": 256,
                        "cache_prompt": False,
                    },
                )
                tm = resp["timings"]
                ds = _extract_draft_stats(tm)
                runs.append({
                    "label": label,
                    "tps": round(tm["predicted_per_second"], 2),
                    **ds,
                })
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
        print(f"  [Suite 3 edit] t1={out['suite3_edit_multiturn']['edit_t1_tps']} t2={out['suite3_edit_multiturn']['edit_t2_tps']} (cache_n={out['suite3_edit_multiturn']['edit_t2_cache_n']})", flush=True)

    out["speed64k_health"] = {
        "draft_verified": verify_loaded_draft(log_s, mtp_path),
        "peak_vram_mib": round(mon.peak_vram_mib, 1),
        "peak_rss_gib": round(mon.peak_rss_gib, 2),
        "swap_delta_mib": round(max(0.0, s3.read_swap_used_mib() - swap0), 1),
        "graph_fails": s3.check_graph_fails(log_s),
    }

    # --- Suite 4 on ctx-256k (53K repo-edit + 233K needle PASS) ---
    log_c = LOG_DIR / f"ctx256k_{name}.log"
    with s3.managed_profile("ctx-256k", {"MTP": mtp_path}, log_c.name) as (_proc, mon_c):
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
        "draft_verified": verify_loaded_draft(log_c, mtp_path),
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
    print(f"  [Suite 4 ctx256k] repo53k={out['suite4_ctx256k']['repo53k_tg_tps']} t/s (ml={out['suite4_ctx256k']['repo53k_stats']['mean_len']}), needle233k={out['suite4_ctx256k']['needle233k_pass']}", flush=True)
    return out


def main() -> None:
    results: Dict[str, Any] = {}
    for name, path in VARIANTS:
        assert Path(path).exists(), f"Missing MTP draft: {path}"
        results[name] = run_variant(name, path)
        OUT_JSON.write_text(json.dumps(results, indent=2))

    # Evaluate strict promotion gate: DistillS2 vs baseline across ALL 3 pillars
    b = results["baseline"]
    s2 = results["DistillS2"]

    def pct(new: float, old: float) -> float:
        return round((new - old) / max(old, 1e-6) * 100.0, 2)

    p1_tps = pct(s2["suite1_prod"]["avg_tps"], b["suite1_prod"]["avg_tps"])
    p2_tps = pct(s2["suite2_raw_greedy"]["avg_tps"], b["suite2_raw_greedy"]["avg_tps"])
    p2_ml = round(s2["suite2_raw_greedy"]["avg_mean_len"] - b["suite2_raw_greedy"]["avg_mean_len"], 3)
    p4_tps = pct(s2["suite4_ctx256k"]["repo53k_tg_tps"], b["suite4_ctx256k"]["repo53k_tg_tps"])
    p4_ml = round(s2["suite4_ctx256k"]["repo53k_stats"]["mean_len"] - b["suite4_ctx256k"]["repo53k_stats"]["mean_len"], 3)

    promote = (
        s2["suite1_prod"]["pass"]
        and s2["suite4_ctx256k"]["needle233k_pass"]
        and s2["speed64k_health"]["peak_vram_mib"] < 32300.0
        and s2["suite4_ctx256k"]["peak_vram_mib"] < 32300.0
        and s2["speed64k_health"]["graph_fails"] == 0
        and s2["suite4_ctx256k"]["graph_fails"] == 0
        and (p1_tps >= 6.0 or ((s2["suite1_prod"]["mean_len_est"] or 0) - (b["suite1_prod"]["mean_len_est"] or 0)) >= 0.25)
        and (p2_tps >= 6.0 or p2_ml >= 0.25)
        and (p4_tps >= 6.0 or p4_ml >= 0.25)
        and s2["suite3_edit_multiturn"]["edit_t1_tps"] >= b["suite3_edit_multiturn"]["edit_t1_tps"] * 0.98
        and s2["suite3_edit_multiturn"]["edit_t2_tps"] >= b["suite3_edit_multiturn"]["edit_t2_tps"] * 0.98
    )

    results["_summary"] = {
        "distillS2_vs_baseline": {
            "prod_avg_tps_pct": p1_tps,
            "raw_greedy_tps_pct": p2_tps,
            "raw_greedy_mean_len_delta": p2_ml,
            "raw_t06_tps_pct": pct(s2["suite2_raw_t06"]["avg_tps"], b["suite2_raw_t06"]["avg_tps"]),
            "edit_t1_tps_pct": pct(s2["suite3_edit_multiturn"]["edit_t1_tps"], b["suite3_edit_multiturn"]["edit_t1_tps"]),
            "edit_t2_tps_pct": pct(s2["suite3_edit_multiturn"]["edit_t2_tps"], b["suite3_edit_multiturn"]["edit_t2_tps"]),
            "repo53k_tps_pct": p4_tps,
            "repo53k_mean_len_delta": p4_ml,
        },
        "promote_to_default": promote,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print("\n=== T2.2 A/B SUMMARY ===")
    print(json.dumps(results["_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
