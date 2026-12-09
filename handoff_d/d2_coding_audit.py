#!/usr/bin/env python3
"""Track D Step D2: Domain-Matched Coding & Agentic EPF1 Audit, Calibration & C3 vs C4 Hybrid Test.

Zero-download procedure:
  1. Capture MCT1 routing traces on local IQ3_S (--moe-cache-mib 22272) across 12 diverse
     coding & agentic prompts (9 train / 3 held-out eval, 640 decode tokens each).
  2. Export profiles/qwen38_125b_coding_agentic.epf1 from the 9-prompt training split.
  3. Compare held-out coding/agentic decode hit rates at K=179/512 (35%) and K=230/512 (45%)
     (per-layer top-K matching pack_dual_band.py, plus global top-K) across:
       - profiles/qwen38_125b_merged8k.epf1 (baked into Option 5A)
       - profiles/qwen38_125b_coding_agentic.epf1 (domain-matched)
       - 50/50 blended (merged8k + coding_agentic)
       - Oracle upper bound on held-out eval
  4. Benchmark Option 5A at D1 production settings (-c 40960, p=1, q8_0 KV) on the 3 held-out
     coding/agentic prompts under:
       - Pure C3 (HYBRID_CACHE_MIB=0, 3-slot zero-copy)
       - C4 Hybrid (HYBRID_CACHE_MIB=1024)
       - C4 Hybrid (HYBRID_CACHE_MIB=1536)
  5. Remove temporary .mct1 trace files and write results/d2_coding_audit.json.
"""

from __future__ import annotations

import json
import os
import re
import signal
import struct
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path("/home/asens/Projects/STRATA")
SRV = ROOT / "build-hip/bin/llama-server"
PY = ROOT / ".venv/bin/python"
PROFILE_EXPERTS = ROOT / "tools/profile_experts.py"

IQ3S_MODEL = Path("/home/asens/Models/qwen3.8-flash-next-iq3s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf")
OPT5A_MODEL = Path("/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB35-Fused-00001-of-00002.gguf")
MTP_MODEL = Path("/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf")

EPF_MERGED8K = ROOT / "profiles/qwen38_125b_merged8k.epf1"
EPF_CODING = ROOT / "profiles/qwen38_125b_coding_agentic.epf1"
EPF_IQ3S_BASE = ROOT / "profiles/qwen38_iq3s.epf1"

TRACE_TRAIN = ROOT / "handoff_d/tmp_trace_coding_train.mct1"
TRACE_EVAL = ROOT / "handoff_d/tmp_trace_coding_eval.mct1"
OUT_DIR = ROOT / "handoff_d/results"
OUT_JSON = OUT_DIR / "d2_coding_audit.json"

TRAIN_PROMPTS: List[Tuple[str, str]] = [
    (
        "rust_spsc",
        "Implement a bounded lock-free SPSC ring buffer in safe+minimal-unsafe Rust using AtomicUsize "
        "with Acquire/Release ordering, cache-line padding (#[repr(align(64))]), try_push/try_pop, "
        "Drop cleanup for remaining elements, and a multi-threaded unit test.",
    ),
    (
        "hip_softmax",
        "Write a HIP/ROCm C++ tiled online softmax kernel for float16 input / float32 accumulation "
        "targeting gfx1201 wave32. Include warp shuffle reductions, vectorized half2 loads, and "
        "explain shared memory bank-conflict avoidance.",
    ),
    (
        "python_dag",
        "Write a complete Python 3.12 asyncio DAG task executor supporting dependency resolution, "
        "cycle detection, bounded semaphore concurrency, exponential backoff retries, cancellation "
        "propagation, and structured timing telemetry dataclasses.",
    ),
    (
        "debug_asyncio",
        "Diagnose this production Python failure:\n"
        "Traceback: RuntimeError: Event loop is closed + OSError: [Errno 24] Too many open files "
        "after 4 hours of running an aiohttp worker pool that creates a new ClientSession per task "
        "and awaits tasks inside a threading.Lock. Explain the root causes, exact reproduction, "
        "and provide the minimal corrected patch.",
    ),
    (
        "systemd_bash",
        "Design a hardened Linux systemd --user service unit and companion bash watchdog script "
        "that manages a local GPU inference daemon with flock single-instance locking, health-check "
        "probes via curl, structured JSON logging, graceful SIGTERM shutdown, and zero secret leakage.",
    ),
    (
        "agentic_json_plan",
        "You are an autonomous coding agent refactoring a monolithic C++ scheduler into modular "
        "components. Output a 6-step agent execution plan where each step contains strict JSON tool "
        "call payloads for read_file, grep_search, edit_file, and run_tests with explicit verification "
        "assertions and rollback criteria.",
    ),
    (
        "postgres_tuning",
        "A PostgreSQL 16 query joining events(tenant_id, created_at, status) with 80M rows regressed "
        "from 12 ms to 4.8 s after adding OFFSET pagination and a JSONB filter. Show the likely "
        "EXPLAIN ANALYZE bottleneck, design the optimal composite partial + GIN index, and rewrite "
        "the query using keyset pagination.",
    ),
    (
        "pcie_roofline",
        "Derive a quantitative roofline performance model for a 125B MoE model split across 32 GiB "
        "GDDR6 (640 GB/s) and 64 GiB DDR5-6000 (75 GB/s) over PCIe 5.0 x16 (56 GB/s H2D DMA). "
        "Compute the exact breakeven hot-expert hit rate where 3-slot async prefetch hides DMA "
        "latency during prefill and where CPU AVX-512 cold execution beats H2D staging during decode.",
    ),
    (
        "go_security_review",
        "Review this Go reverse-proxy handler for SSRF, goroutine leaks, header smuggling, and "
        "unbounded body reads:\n"
        "```go\nfunc proxy(w http.ResponseWriter, r *http.Request) {\n"
        "  target := r.URL.Query().Get(\"url\")\n"
        "  resp, _ := http.Get(target)\n"
        "  io.Copy(w, resp.Body)\n}\n```\n"
        "List every vulnerability with severity and provide a production-safe rewritten Go implementation.",
    ),
]

EVAL_PROMPTS: List[Tuple[str, str]] = [
    (
        "eval_hip_uaf_debug",
        "A C++/HIP inference server intermittently crashes with SIGSEGV inside an async hipStreamCallback "
        "and occasionally throws hipErrorIllegalAddress when releasing temporary host staging buffers "
        "after a client disconnects mid-request. Diagnose the lifetime and stream-synchronization bugs, "
        "show how to catch them with AddressSanitizer + ROCm debug env vars, and write a leak-free "
        "C++20 RAII lifetime wrapper using std::shared_ptr and hipEvent_t.",
    ),
    (
        "eval_agentic_ci_tools",
        "You are an autonomous DevOps coding agent investigating a failing GitHub Actions matrix job "
        "(unit tests pass on Ubuntu 24.04 but fail with linker undefined reference to libggml-hip.so "
        "and a flaky timeout in pytest). Emit a structured multi-turn JSON tool-call trace using "
        "schemas for inspect_logs, run_command, edit_file, and verify_ci, including exact shell "
        "diagnostics and the final CMakeLists.txt + pytest fixture fix.",
    ),
    (
        "eval_lruk_bash_bench",
        "Implement an O(1)-amortized LRU-K (K=2) eviction cache in Python with frequency decay, "
        "pinning, and hit/miss statistics, followed by a companion bash benchmark harness that "
        "polls /proc/$PID/status VmRSS and /sys/class/drm VRAM usage, validates JSON output with jq, "
        "and enforces strict memory ceilings.",
    ),
]


def read_rss_mib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def read_vram_mib() -> float:
    best_total = 0
    best_used = 0.0
    for p in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")):
        try:
            total = int(p.read_text().strip())
            if total > best_total:
                best_total = total
                best_used = int((p.parent / "mem_info_vram_used").read_text().strip()) / (1024 * 1024)
        except OSError:
            pass
    return best_used


def wait_ready(port: int, proc: subprocess.Popen, timeout_s: float = 300.0) -> float:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200 and json.loads(r.read().decode()).get("status") == "ok":
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"Server did not become ready within {timeout_s}s")


def chat_completion(port: int, prompt: str, max_tokens: int = 640) -> Dict[str, Any]:
    payload = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "cache_prompt": False,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600.0) as r:
        return json.loads(r.read().decode("utf-8"))


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def capture_mct1_trace(
    label: str,
    prompts: List[Tuple[str, str]],
    trace_path: Path,
    log_path: Path,
    port: int = 8097,
    max_tokens: int = 640,
) -> Dict[str, Any]:
    if trace_path.exists():
        trace_path.unlink()
    env = os.environ.copy()
    env["OMP_PROC_BIND"] = "close"
    env["OMP_PLACES"] = "cores"
    env["LLAMA_MOE_CACHE_PROFILE"] = str(EPF_IQ3S_BASE)
    env["LLAMA_MOE_CACHE_DISJOINT"] = "1"
    env["LLAMA_MOE_CACHE_TRACE"] = str(trace_path)

    cmd = [
        str(SRV), "-lv", "4",
        "-m", str(IQ3S_MODEL),
        "-md", str(MTP_MODEL), "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.0",
        "--device", "ROCm0", "--split-mode", "none", "-ngl", "999",
        "-cmoe", "--moe-cache-mib", "22272", "--moe-cache-cpu-share", "0.95",
        "-ot", "per_layer_token_embd=CPU",
        "--fit", "off", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-c", "16384", "-b", "2048", "-ub", "2048", "--parallel", "1", "-t", "16",
        "--jinja", "--host", "127.0.0.1", "--port", str(port),
    ]
    print(f"\n=== Capturing MCT1 trace: {label} ({len(prompts)} prompts x {max_tokens} tok) ===", flush=True)
    log_f = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    runs = []
    try:
        load_s = wait_ready(port, proc)
        print(f"  Server ready in {load_s:.2f}s", flush=True)
        for idx, (name, text) in enumerate(prompts, 1):
            resp = chat_completion(port, text, max_tokens=max_tokens)
            t = resp.get("timings", {})
            rec = {
                "name": name,
                "prompt_n": t.get("prompt_n", 0),
                "prompt_tps": round(t.get("prompt_per_second", 0.0), 2),
                "predicted_n": t.get("predicted_n", 0),
                "decode_tps": round(t.get("predicted_per_second", 0.0), 2),
                "draft_n": t.get("draft_n", 0),
                "draft_accepted": t.get("draft_n_accepted", 0),
                "rss_mib": round(read_rss_mib(proc.pid), 1),
                "vram_mib": round(read_vram_mib(), 1),
            }
            runs.append(rec)
            print(
                f"  [{idx}/{len(prompts)}] {name:22s} | pp={rec['prompt_n']:4d} ({rec['prompt_tps']:6.1f} t/s) "
                f"| tg={rec['predicted_n']:4d} ({rec['decode_tps']:5.2f} t/s) | RSS={rec['rss_mib']/1024:.2f} GiB",
                flush=True,
            )
    finally:
        stop_server(proc)
        log_f.close()

    return {
        "label": label,
        "load_s": round(load_s, 2),
        "trace_bytes": trace_path.stat().st_size if trace_path.exists() else 0,
        "runs": runs,
    }


def read_mct1_counts(path: Path) -> Tuple[int, int, int, Dict[Tuple[int, int], int], int]:
    data = path.read_bytes()
    assert data[:4] == b"MCT1", f"Bad MCT1 magic in {path}"
    pos = 4

    def take(fmt: str):
        nonlocal pos
        vals = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return vals

    n_layer, n_expert_used, n_group = take("3I")
    n_expert = 0
    for _ in range(n_group):
        _dev, ne, nl = take("3I")
        n_expert = ne
        _layers = take(f"{nl}I")
        _s1, _s2 = take("2d")
        _hb, _dhb, _al = take("3Q")
        (nt,) = take("I")
        _nb2 = take(f"{nt}Q")

    counts: Dict[Tuple[int, int], int] = defaultdict(int)
    n_records = 0
    while pos + 12 <= len(data):
        il, n_used, n_ids = struct.unpack_from("<3i", data, pos)
        pos += 12
        end = pos + 4 * n_ids
        if end > len(data):
            break
        ids = struct.unpack_from(f"<{n_ids}i", data, pos)
        pos = end
        n_records += 1
        for e in ids:
            counts[(il, e)] += 1
    return n_layer, n_expert, n_expert_used, counts, n_records


def read_epf1(path: Path) -> Tuple[int, int, List[Tuple[int, int, float]]]:
    data = path.read_bytes()
    assert data[:4] == b"EPF1", f"Bad EPF1 magic in {path}"
    n_layer, n_expert, n_entries, _res = struct.unpack_from("<4I", data, 4)
    entries: List[Tuple[int, int, float]] = []
    pos = 20
    for _ in range(n_entries):
        il, e, score = struct.unpack_from("<IIf", data, pos)
        pos += 12
        entries.append((il, e, score))
    return n_layer, n_expert, entries


def eval_profile_hit_rates(
    eval_counts: Dict[Tuple[int, int], int],
    n_layer: int,
    n_expert: int,
    scores: Dict[Tuple[int, int], float],
    k_list: Tuple[int, ...] = (179, 230),
) -> Dict[str, Any]:
    total_act = sum(eval_counts.values())
    out: Dict[str, Any] = {}
    for k in k_list:
        pct = round(100.0 * k / n_expert, 1)
        # Per-layer top-K (matches pack_dual_band.py)
        per_layer_hits = 0
        for il in range(n_layer):
            ranked = sorted(range(n_expert), key=lambda e: (-scores.get((il, e), 0.0), e))
            hot = set(ranked[:k])
            for e in hot:
                per_layer_hits += eval_counts.get((il, e), 0)
        # Global top-(K * n_layer) (matches global VRAM cache)
        all_ranked = sorted(
            ((il, e) for il in range(n_layer) for e in range(n_expert)),
            key=lambda p: (-scores.get(p, 0.0), p[0], p[1]),
        )
        global_hot = set(all_ranked[: k * n_layer])
        global_hits = sum(eval_counts.get(p, 0) for p in global_hot)
        out[f"k{k}_{int(round(pct))}pct"] = {
            "k_per_layer": k,
            "pct_experts": pct,
            "per_layer_hit_pct": round(100.0 * per_layer_hits / max(1, total_act), 3),
            "global_hit_pct": round(100.0 * global_hits / max(1, total_act), 3),
        }
    return out


def bench_option5a_hybrid(
    label: str,
    hybrid_mib: int,
    prompts: List[Tuple[str, str]],
    port: int = 8098,
    max_tokens: int = 640,
) -> Dict[str, Any]:
    log_path = OUT_DIR / f"{label}.server.log"
    env = os.environ.copy()
    env["OMP_PROC_BIND"] = "close"
    env["OMP_PLACES"] = "cores"
    env["LLAMA_PIN_COLD_EXPERTS"] = "0"

    mode_args = ["-ot", "_exps_cold=CPU,per_layer_token_embd=CPU", "--load-mode", "none", "-lzm", "on"]
    if hybrid_mib > 0:
        env["LLAMA_MOE_CACHE_DISJOINT"] = "1"
        mode_args += ["--moe-cache-mib", str(hybrid_mib), "--moe-cache-cpu-share", "0.95"]

    cmd = [
        str(SRV), "-lv", "4",
        "-m", str(OPT5A_MODEL),
        "-md", str(MTP_MODEL), "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.0",
        "--device", "ROCm0", "--split-mode", "none", "-ngl", "999",
        *mode_args,
        "--fit", "off", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-c", "40960", "-b", "2048", "-ub", "2048", "--parallel", "1", "-t", "16",
        "--cache-ram", "0", "--ctx-checkpoints", "2", "--slot-prompt-similarity", "0.50",
        "--jinja", "--host", "127.0.0.1", "--port", str(port),
    ]
    print(f"\n=== Option 5A Held-Out Coding Bench: {label} (HYBRID_CACHE_MIB={hybrid_mib}) ===", flush=True)
    log_f = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    runs = []
    peak_rss_mib = 0.0
    peak_vram_mib = 0.0
    try:
        load_s = wait_ready(port, proc)
        # Short warmup so hip graphs & hybrid cache initialize cleanly
        chat_completion(port, "Write a 3-line Python hello world function.", max_tokens=64)
        for idx, (name, text) in enumerate(prompts, 1):
            resp = chat_completion(port, text, max_tokens=max_tokens)
            t = resp.get("timings", {})
            rss = read_rss_mib(proc.pid)
            vram = read_vram_mib()
            peak_rss_mib = max(peak_rss_mib, rss)
            peak_vram_mib = max(peak_vram_mib, vram)
            rec = {
                "name": name,
                "prompt_n": t.get("prompt_n", 0),
                "prompt_tps": round(t.get("prompt_per_second", 0.0), 2),
                "predicted_n": t.get("predicted_n", 0),
                "decode_tps": round(t.get("predicted_per_second", 0.0), 2),
                "draft_n": t.get("draft_n", 0),
                "draft_accepted": t.get("draft_n_accepted", 0),
                "rss_mib": round(rss, 1),
                "vram_mib": round(vram, 1),
            }
            runs.append(rec)
            acc = (100.0 * rec["draft_accepted"] / rec["draft_n"]) if rec["draft_n"] else 0.0
            print(
                f"  [{idx}/{len(prompts)}] {name:22s} | pp={rec['prompt_tps']:7.1f} t/s "
                f"| tg={rec['decode_tps']:6.2f} t/s | mtp={acc:5.1f}% | RSS={rss/1024:.2f} GiB | VRAM={vram:.0f} MiB",
                flush=True,
            )
    finally:
        stop_server(proc)
        log_f.close()

    log_txt = log_path.read_text(errors="replace")
    prefetch_init = ""
    prefetch_stats = ""
    cache_stats = ""
    for line in log_txt.splitlines():
        if "prefill async expert prefetch initialized" in line:
            prefetch_init = line.strip()
        elif "prefill async expert prefetch stats:" in line:
            prefetch_stats = line.strip()
        elif "llama_moe_cache: ubatch <= 8: hits =" in line:
            cache_stats = line.strip()

    avg_tg = round(sum(r["decode_tps"] for r in runs) / max(1, len(runs)), 2)
    avg_pp = round(sum(r["prompt_tps"] for r in runs) / max(1, len(runs)), 2)
    tot_draft = sum(r["draft_n"] for r in runs)
    tot_acc = sum(r["draft_accepted"] for r in runs)
    print(f"  -> AVG: pp={avg_pp:.1f} t/s | tg={avg_tg:.2f} t/s | Peak RSS={peak_rss_mib/1024:.2f} GiB | Peak VRAM={peak_vram_mib:.0f} MiB", flush=True)
    if prefetch_init:
        print(f"  -> {prefetch_init}", flush=True)
    if cache_stats:
        print(f"  -> {cache_stats}", flush=True)

    return {
        "label": label,
        "hybrid_mib": hybrid_mib,
        "load_s": round(load_s, 2),
        "avg_prompt_tps": avg_pp,
        "avg_decode_tps": avg_tg,
        "mtp_accept_pct": round(100.0 * tot_acc / max(1, tot_draft), 2),
        "peak_rss_gib": round(peak_rss_mib / 1024.0, 2),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "prefetch_init": prefetch_init,
        "prefetch_stats": prefetch_stats,
        "cache_stats": cache_stats,
        "runs": runs,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Capture train (9 prompts) and held-out eval (3 prompts) coding/agentic traces on IQ3_S
    train_meta = capture_mct1_trace("d2_trace_train", TRAIN_PROMPTS, TRACE_TRAIN, OUT_DIR / "d2_trace_train.server.log")
    eval_meta = capture_mct1_trace("d2_trace_eval", EVAL_PROMPTS, TRACE_EVAL, OUT_DIR / "d2_trace_eval.server.log")

    # 2. Export profiles/qwen38_125b_coding_agentic.epf1 via tools/profile_experts.py
    print("\n=== Exporting profiles/qwen38_125b_coding_agentic.epf1 ===", flush=True)
    prof_res = subprocess.run(
        [
            str(PY), str(PROFILE_EXPERTS), str(TRACE_TRAIN),
            "--out-profile", str(EPF_CODING),
            "--out-json", str(OUT_DIR / "d2_coding_agentic_profile_report.json"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print(prof_res.stdout, flush=True)

    # 3. Held-out coding/agentic hit rate comparison
    print("=== Held-Out Coding/Agentic Hit-Rate Comparison ===", flush=True)
    n_layer, n_expert, n_used, eval_counts, eval_records = read_mct1_counts(TRACE_EVAL)
    _, _, _, train_counts, train_records = read_mct1_counts(TRACE_TRAIN)

    nl_m, ne_m, ent_merged = read_epf1(EPF_MERGED8K)
    nl_c, ne_c, ent_coding = read_epf1(EPF_CODING)
    assert (nl_m, ne_m) == (n_layer, n_expert) == (nl_c, ne_c)

    scores_merged = {(il, e): s for il, e, s in ent_merged}
    scores_coding = {(il, e): s for il, e, s in ent_coding}

    # Normalize each profile's scores to [0, 1] for 50/50 blend
    max_m = max(scores_merged.values()) or 1.0
    max_c = max(scores_coding.values()) or 1.0
    scores_blend = {
        (il, e): 0.5 * (scores_merged.get((il, e), 0.0) / max_m) + 0.5 * (scores_coding.get((il, e), 0.0) / max_c)
        for il in range(n_layer)
        for e in range(n_expert)
    }
    scores_oracle = {(il, e): float(eval_counts.get((il, e), 0)) for il in range(n_layer) for e in range(n_expert)}

    hit_comparison = {
        "eval_total_activations": sum(eval_counts.values()),
        "eval_layer_records": eval_records,
        "train_total_activations": sum(train_counts.values()),
        "train_layer_records": train_records,
        "merged8k_epf1": eval_profile_hit_rates(eval_counts, n_layer, n_expert, scores_merged),
        "coding_agentic_epf1": eval_profile_hit_rates(eval_counts, n_layer, n_expert, scores_coding),
        "blend_50_50": eval_profile_hit_rates(eval_counts, n_layer, n_expert, scores_blend),
        "oracle_eval": eval_profile_hit_rates(eval_counts, n_layer, n_expert, scores_oracle),
    }

    # Compute exact overlap at K=179 (35%) per layer between merged8k and coding_agentic
    overlap_sum = 0
    for il in range(n_layer):
        m_top = set(sorted(range(n_expert), key=lambda e: (-scores_merged.get((il, e), 0.0), e))[:179])
        c_top = set(sorted(range(n_expert), key=lambda e: (-scores_coding.get((il, e), 0.0), e))[:179])
        overlap_sum += len(m_top & c_top)
    hit_comparison["top35_per_layer_overlap_pct"] = round(100.0 * overlap_sum / (n_layer * 179), 2)

    m35 = hit_comparison["merged8k_epf1"]["k179_35pct"]["per_layer_hit_pct"]
    c35 = hit_comparison["coding_agentic_epf1"]["k179_35pct"]["per_layer_hit_pct"]
    b35 = hit_comparison["blend_50_50"]["k179_35pct"]["per_layer_hit_pct"]
    o35 = hit_comparison["oracle_eval"]["k179_35pct"]["per_layer_hit_pct"]
    delta_pp = round(c35 - m35, 3)
    hit_comparison["coding_minus_merged8k_35pct_pp"] = delta_pp
    hit_comparison["repack_decision"] = (
        "NO_REPACK_NEEDED (delta < 3.0 pp; merged8k generalizes strongly)"
        if delta_pp < 3.0
        else f"OPTIONAL_REPACK_CANDIDATE (delta = +{delta_pp:.2f} pp >= 3.0 pp; requires user approval)"
    )

    print(f"  Per-layer K=179/512 (35% Option 5A) Held-Out Coding/Agentic Hit Rate:")
    print(f"    merged8k.epf1 (baked):    {m35:.3f}%")
    print(f"    coding_agentic.epf1:      {c35:.3f}% (delta = {delta_pp:+.3f} pp)")
    print(f"    50/50 blend:              {b35:.3f}% (delta = {b35 - m35:+.3f} pp)")
    print(f"    Oracle upper bound:       {o35:.3f}%")
    print(f"    Top-35% expert overlap:   {hit_comparison['top35_per_layer_overlap_pct']:.2f}%")
    print(f"    Decision Gate:            {hit_comparison['repack_decision']}", flush=True)

    # 4. Test A: Option 5A Pure C3 vs C4 Hybrid (1024 MiB, 1536 MiB) on held-out coding/agentic prompts
    hybrid_benchmarks = {
        "c3_pure_0mib": bench_option5a_hybrid("d2_opt5a_c3_pure", 0, EVAL_PROMPTS),
        "c4_hybrid_1024mib": bench_option5a_hybrid("d2_opt5a_c4_h1024", 1024, EVAL_PROMPTS),
        "c4_hybrid_1536mib": bench_option5a_hybrid("d2_opt5a_c4_h1536", 1536, EVAL_PROMPTS),
    }

    # 5. Cleanup temporary .mct1 files
    for p in (TRACE_TRAIN, TRACE_EVAL):
        if p.exists():
            p.unlink()
            print(f"Cleaned up temporary trace: {p}", flush=True)

    summary = {
        "train_capture": train_meta,
        "eval_capture": eval_meta,
        "hit_rate_comparison": hit_comparison,
        "hybrid_benchmarks": hybrid_benchmarks,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved D2 audit report -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
