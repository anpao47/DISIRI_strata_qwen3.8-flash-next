#!/usr/bin/env python3
"""Standardized benchmark runner for llama-server (HIP vs Vulkan, MoE cache tuning, MTP)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def build_prompt(approx_tokens: int) -> str:
    base = (
        "Analyze the tradeoffs between dynamic Mixture-of-Experts (MoE) VRAM caching, "
        "CPU AVX-512 in-place expert execution, PCIe 5.0 pinned DMA transfers, and "
        "multi-token prediction (MTP) speculative verification for 125B+ parameter models. "
        "Consider cache hit rates under Zipfian routing, page-cache pressure on 64 GiB DDR5, "
        "and how disjoint VRAM/RAM residency avoids O_DIRECT SSD stalls. "
    )
    # ~55 tokens per paragraph
    reps = max(1, approx_tokens // 55)
    body = "\n".join(f"[Section {i + 1}] {base}" for i in range(reps))
    return (
        "<|im_start|>user\n"
        + body
        + "\n\nNow write a clear, structured technical summary with concrete equations and a complete Python "
          "implementation of an adaptive frequency-decayed expert cache controller.<|im_end|>\n<|im_start|>assistant\n"
    )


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
                used_p = p.parent / "mem_info_vram_used"
                best_used = int(used_p.read_text().strip()) / (1024 * 1024)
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
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"llama-server did not become ready within {timeout_s}s")


def run_completion(port: int, prompt: str, n_predict: int) -> dict:
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "cache_prompt": False,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600.0) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--prompt-tokens", type=int, nargs="+", default=[256, 2048])
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=1, help="Number of warmup completions before measuring")
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL env overrides")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("Missing llama-server command after --")

    cmd = list(cmd) + ["--host", "127.0.0.1", "--port", str(args.port)]
    env = os.environ.copy()
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    log_path = args.log or Path(f"/tmp/bench_{args.label.replace(' ', '_')}.log")
    log_file = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
    try:
        load_s = wait_ready(args.port, proc)
        for _ in range(args.warmup):
            run_completion(args.port, build_prompt(128), 64)

        results = []
        for ptoks in args.prompt_tokens:
            resp = run_completion(args.port, build_prompt(ptoks), args.n_predict)
            timings = resp.get("timings", {})
            content = resp.get("content", "")
            results.append({
                "prompt_n": timings.get("prompt_n", 0),
                "prompt_tps": round(timings.get("prompt_per_second", 0.0), 2),
                "predicted_n": timings.get("predicted_n", 0),
                "decode_tps": round(timings.get("predicted_per_second", 0.0), 2),
                "draft_n": timings.get("draft_n", 0),
                "draft_accepted": timings.get("draft_n_accepted", 0),
                "rss_mib": round(read_rss_mib(proc.pid), 1),
                "vram_mib": round(read_vram_mib(), 1),
                "output_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
                "output_preview": content[:120].replace("\n", "\\n"),
            })

        out = {
            "label": args.label,
            "load_s": round(load_s, 2),
            "runs": results,
        }
        print(json.dumps(out, indent=2))
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        # Print MoE cache summary lines from server log if present
        for line in log_path.read_text(errors="replace").splitlines():
            if any(k in line for k in ("llama_moe_cache", "pinned", "pre-warm", "disjoint", "direct I/O")):
                print("  [log]", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
