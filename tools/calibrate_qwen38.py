#!/usr/bin/env python3
"""Run a diverse multi-domain calibration pass on llama-server to record an MCT1 routing trace."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

CALIB_PROMPTS = [
    "Write a production-quality C++20 lock-free ring buffer with atomic head/tail indices, cache-line padding, and a short correctness proof.",
    "Write a Python script using asyncio and aiohttp to crawl a list of URLs with bounded concurrency, exponential backoff retries, and structured JSON logging.",
    "Explain the mathematical derivation of FlashAttention-2's online softmax tiling algorithm and why it reduces HBM traffic from O(N^2) to O(N).",
    "You are debugging a Linux kernel amdgpu KFD page-fault hang during hipHostRegister on a 64 GB workstation. List the top 5 root causes, diagnostic commands, and mitigations.",
    "Design a PostgreSQL schema and SQL queries for a multi-tenant time-series metrics store with hourly rollups, retention policies, and partition pruning.",
    "Write a concise architectural comparison of Gated DeltaNet linear attention versus Multi-Head Latent Attention (MLA) and Qwen Sparse Attention (QSA) for 128K+ context windows.",
]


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
        time.sleep(0.5)
    raise TimeoutError("server timeout")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--n-predict", type=int, default=320)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    cmd = list(cmd) + ["--host", "127.0.0.1", "--port", str(args.port)]
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    if args.trace.exists():
        args.trace.unlink()

    env = os.environ.copy()
    env["LLAMA_MOE_CACHE_TRACE"] = str(args.trace)

    log_f = args.log.open("w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    try:
        load_s = wait_ready(args.port, proc)
        print(f"Server ready in {load_s:.2f}s. Running {len(CALIB_PROMPTS)} calibration prompts...")
        for i, prompt in enumerate(CALIB_PROMPTS, 1):
            payload = json.dumps({
                "prompt": prompt,
                "n_predict": args.n_predict,
                "temperature": 0.0,
                "cache_prompt": False,
                "stream": False,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{args.port}/completion",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600.0) as r:
                resp = json.loads(r.read().decode())
            t = resp.get("timings", {})
            print(
                f"  [{i}/{len(CALIB_PROMPTS)}] pp={t.get('prompt_n',0)} ({t.get('prompt_per_second',0):.1f} t/s) | "
                f"tg={t.get('predicted_n',0)} ({t.get('predicted_per_second',0):.2f} t/s) | "
                f"draft={t.get('draft_n_accepted',0)}/{t.get('draft_n',0)}"
            )
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_f.close()

    for line in args.log.read_text(errors="replace").splitlines():
        if any(k in line for k in ("MoE cache", "pre-warmed", "disjoint", "hits =", "direct I/O", "pinned")):
            print("  [log]", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
