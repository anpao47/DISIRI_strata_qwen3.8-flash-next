#!/usr/bin/env python3
"""Multi-domain MoE router calibration & held-out static hit-rate verifier for Track B2.

Generates diverse calibration prompts across 4 domains (systems/C++/Python code,
mathematics & algorithms, technical architecture prose, and structured reasoning/JSON),
runs llama-completion with LLAMA_MOE_CACHE_TRACE to capture high-coverage MCT1 traces,
builds an EPF1 profile via tools/profile_experts.py, and evaluates held-out static
top-K hot-band hit rate on an unseen validation trace.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/asens/Projects/STRATA")
COMPLETION_BIN = ROOT / "build-hip/bin/llama-completion"
PROFILE_SCRIPT = ROOT / "tools/profile_experts.py"
PY = ROOT / ".venv/bin/python"

CALIB_PROMPTS = [
    (
        "code_cpp",
        "<|im_start|>user\nImplement a lock-free single-producer single-consumer ring buffer in C++20 "
        "with cache-line alignment, memory_order_acquire/release semantics, batch push/pop, and unit tests. "
        "Then explain false sharing and NUMA pinning on dual-CCD AMD Zen 5 CPUs.<|im_end|>\n<|im_start|>assistant\n",
    ),
    (
        "code_python",
        "<|im_start|>user\nWrite a complete, production-ready async Python HTTP/2 reverse proxy with "
        "token-bucket rate limiting, circuit breaker state machine, Prometheus metrics export, and "
        "graceful drain on SIGTERM.<|im_end|>\n<|im_start|>assistant\n",
    ),
    (
        "math_algo",
        "<|im_start|>user\nDerive the KKT optimality conditions for water-filling bit allocation under "
        "Zipfian expert activation probabilities, prove convexity of the distortion objective, and "
        "write a dynamic programming algorithm for discrete quantization levels.<|im_end|>\n<|im_start|>assistant\n",
    ),
    (
        "systems_prose",
        "<|im_start|>user\nWrite a detailed systems architecture deep dive comparing PCIe 5.0 SDMA engines, "
        "ROCm KFD HMM page migration, Linux madvise(MADV_DONTNEED), NVMe O_DIRECT queues, and GPU FlashAttention "
        "SRAM tiling for 200B-parameter sparse Mixture-of-Experts models.<|im_end|>\n<|im_start|>assistant\n",
    ),
    (
        "structured_json",
        "<|im_start|>user\nDesign a complete OpenAPI 3.1 YAML schema and PostgreSQL 16 DDL migration "
        "(including partitioning, GIN indexes, and row-level security policies) for a multi-tenant "
        "distributed telemetry ingestion platform.<|im_end|>\n<|im_start|>assistant\n",
    ),
    (
        "narrative_analysis",
        "<|im_start|>user\nAnalyze the economic, historical, and engineering parallels between the "
        "nineteenth-century transcontinental telegraph/railroad networks and modern hyperscale AI "
        "datacenter interconnect buildouts, including capital depreciation and energy bottlenecks.<|im_end|>\n<|im_start|>assistant\n",
    ),
]

HELDOUT_PROMPT = (
    "<|im_start|>user\nExplain how Raft consensus handles log compaction, install-snapshot RPCs, "
    "and leadership transfer under asymmetric network partitions, then provide a clean Rust "
    "implementation of the Raft state machine and append-entries handler.<|im_end|>\n<|im_start|>assistant\n"
)


def run_trace(model: Path, ple: Path | None, trace_out: Path, prompt: str, cache_mib: int, n_predict: int) -> None:
    cmd = [
        str(COMPLETION_BIN),
        "-m", str(model),
        "--device", "ROCm0", "--split-mode", "none",
        "-ngl", "999", "-cmoe",
        "--moe-cache-mib", str(cache_mib),
        "-ot", "per_layer_token_embd=CPU",
        "--fit", "off", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-c", "4096", "-t", "16",
        "-n", str(n_predict), "--temp", "0",
        "--no-conversation", "--single-turn", "--no-display-prompt",
        "-p", prompt,
    ]
    if ple is not None:
        cmd.extend(["--ple", str(ple)])

    env = os.environ.copy()
    env["LLAMA_MOE_CACHE_TRACE"] = str(trace_out)
    env["LLAMA_MOE_CACHE_DISJOINT"] = "1"
    env["OMP_PROC_BIND"] = "close"
    env["OMP_PLACES"] = "cores"

    print(f"  [trace] {trace_out.name} (n_predict={n_predict})...", flush=True)
    subprocess.run(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        check=True,
    )


def eval_heldout_static_hit(epf_path: Path, heldout_mct1: Path, hot_fracs: list[float]) -> None:
    # Load EPF1 hottest-first per layer
    epf_data = epf_path.read_bytes()
    assert epf_data[:4] == b"EPF1"
    n_layer, n_expert, n_entries, _reserved = struct.unpack_from("<4I", epf_data, 4)
    per_layer_rank: dict[int, list[int]] = defaultdict(list)
    pos = 20
    for _ in range(n_entries):
        il, e, _seed = struct.unpack_from("<IIf", epf_data, pos)
        pos += 12
        per_layer_rank[il].append(e)

    # Read heldout MCT1 activations
    sys.path.insert(0, str(ROOT / "tools"))
    import profile_experts  # type: ignore

    _nl, _neu, _grps, counts, _lt, n_rec = profile_experts.read_mct1(heldout_mct1)
    total_act = sum(counts.values())
    print(f"\n=== Held-Out Unseen Validation ({n_rec:,} lookups, {total_act:,} expert activations) ===")
    for frac in hot_fracs:
        k = max(1, min(n_expert - 1, int(round(n_expert * frac))))
        hits = 0
        for (il, e), c in counts.items():
            hot_set = set(per_layer_rank[il][:k])
            if e in hot_set:
                hits += c
        print(f"  Static top-{100*frac:4.1f}% (K={k:3d}/{n_expert}) held-out hit rate: {100.0 * hits / max(1, total_act):6.2f}%")


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-domain EPF1 calibration & held-out verifier (Track B2)")
    ap.add_argument("--model", type=Path, required=True, help="Target MoE GGUF (shard 1)")
    ap.add_argument("--ple", type=Path, default=None, help="Optional separate PLE file (for Qwen4-35B-A3B)")
    ap.add_argument("--cache-mib", type=int, default=20480, help="VRAM cache MiB during trace collection")
    ap.add_argument("--n-predict", type=int, default=1024, help="Tokens per calibration domain prompt (default: 1024)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Directory for MCT1 traces and EPF1 output")
    ap.add_argument("--name", type=str, required=True, help="Output profile basename (e.g. qwen38_multidomain)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    trace_paths: list[Path] = []
    for tag, prompt in CALIB_PROMPTS:
        tp = args.out_dir / f"{args.name}_{tag}.mct1"
        run_trace(args.model, args.ple, tp, prompt, args.cache_mib, args.n_predict)
        trace_paths.append(tp)

    epf_out = args.out_dir / f"{args.name}.epf1"
    json_out = args.out_dir / f"{args.name}.json"
    prof_cmd = [
        str(PY), str(PROFILE_SCRIPT),
        *[str(p) for p in trace_paths],
        "--out-profile", str(epf_out),
        "--out-json", str(json_out),
        "--vram-gib", "8", "12", "16", "20", "22", "24",
    ]
    subprocess.run(prof_cmd, check=True)

    heldout_tp = args.out_dir / f"{args.name}_heldout.mct1"
    run_trace(args.model, args.ple, heldout_tp, HELDOUT_PROMPT, args.cache_mib, min(512, args.n_predict))
    eval_heldout_static_hit(epf_out, heldout_tp, [0.30, 0.35, 0.40, 0.45, 0.50])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
