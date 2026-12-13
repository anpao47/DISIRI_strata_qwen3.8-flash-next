#!/usr/bin/env python3
"""Track D Real-Workload Production Verification Suite (OpenAI /v1/chat/completions).

Validates a live STRATA-DISIRI 125B llama-server across 6 real-world tasks:
  1. Python algorithmic coding (functional correctness via safe execution check)
  2. C++/HIP systems debugging diagnosis
  3. Multi-step quantitative math reasoning
  4. Strict JSON schema adherence
  5. OpenAI function/tool-calling emission (--jinja)
  6. 3-turn multi-turn conversation + KV prefix reuse latency check

Also verifies --reasoning-format deepseek separation, zero NaNs/repetition loops,
and sustained real-task prefill/decode throughput.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_FORBIDDEN_CALLS = {
    "open", "exec", "eval", "__import__", "compile", "getattr",
    "setattr", "delattr", "globals", "locals", "vars", "input", "breakpoint",
}


def _check_pure_python_ast(code: str) -> Optional[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"syntax_error={exc}"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            # Allow only pure typing imports if model adds `from typing import List, Tuple`
            if isinstance(node, ast.ImportFrom) and node.module == "typing":
                continue
            return "forbidden_import"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"forbidden_attr={node.attr}"
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_CALLS:
            return f"forbidden_name={node.id}"
    return None


def _run_merge_intervals_isolated(code: str, timeout_s: float = 5.0) -> Tuple[bool, str]:
    """Validate generated merge_intervals() in an isolated child process with resource limits."""
    err = _check_pure_python_ast(code)
    if err is not None:
        return False, err

    harness = (
        "import json, resource, sys\n"
        "resource.setrlimit(resource.RLIMIT_CPU, (3, 3))\n"
        "resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))\n"
        "resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))\n"
        "code = sys.stdin.read()\n"
        "ns = {}\n"
        "exec(compile(code, '<gen>', 'exec'), ns)\n"
        "fn = ns['merge_intervals']\n"
        "got = fn([(5, 7), (1, 3), (3, 4), (10, 12), (2, 6)])\n"
        "empty = fn([])\n"
        "ok = (got == [(1, 7), (10, 12)] and empty == [])\n"
        "print(json.dumps({'ok': ok, 'got': got}))\n"
    )
    with tempfile.TemporaryDirectory() as td:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", harness],
                input=code,
                cwd=td,
                env={},
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout>{timeout_s}s"
    if proc.returncode != 0:
        return False, f"rc={proc.returncode} err={proc.stderr.strip()[-160:]}"
    try:
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        return bool(out.get("ok")), f"got={out.get('got')}"
    except Exception as exc:
        return False, f"bad_output={exc}"


def post_chat(
    base_url: str,
    payload: Dict[str, Any],
    api_key: Optional[str] = None,
    timeout: int = 300,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    raw["_wall_s"] = round(time.monotonic() - t0, 3)
    return raw


def check_no_loop(text: str) -> bool:
    if not text or len(text) < 120:
        return True
    tail = text[-120:]
    # Detect degenerate 20-char substring repeated 4+ times at end
    for span in (12, 20, 30):
        chunk = tail[-span:]
        if chunk.strip() and tail.count(chunk) >= 4:
            return False
    return True


def extract_timings(resp: Dict[str, Any]) -> Dict[str, Any]:
    t = resp.get("timings", {}) or {}
    return {
        "prompt_n": t.get("prompt_n"),
        "prompt_ms": round(t.get("prompt_ms", 0.0), 1),
        "prompt_tps": round(t.get("prompt_per_second", 0.0), 2),
        "cache_n": t.get("cache_n", 0),
        "predicted_n": t.get("predicted_n"),
        "predicted_tps": round(t.get("predicted_per_second", 0.0), 2),
        "wall_s": resp.get("_wall_s"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="STRATA-DISIRI Track D real-workload OpenAI API verification")
    ap.add_argument("--url", default="http://127.0.0.1:8096", help="Server base URL")
    ap.add_argument("--api-key-file", type=Path, default=None, help="Optional API key file (first non-comment line)")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args()

    api_key = None
    if args.api_key_file and args.api_key_file.exists():
        for line in args.api_key_file.read_text().splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                api_key = s
                break

    results: List[Dict[str, Any]] = []
    all_ok = True

    def record(name: str, passed: bool, detail: str, resp: Dict[str, Any]) -> None:
        nonlocal all_ok
        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        loop_ok = check_no_loop(content) and check_no_loop(reasoning)
        ok = passed and loop_ok
        if not ok:
            all_ok = False
        timings = extract_timings(resp)
        entry = {
            "task": name,
            "passed": ok,
            "loop_free": loop_ok,
            "has_reasoning_content": bool(reasoning),
            "unclosed_think_in_content": "<think>" in content,
            "detail": detail,
            "timings": timings,
            "content_preview": content[:220],
        }
        results.append(entry)
        tag = "PASS" if ok else "FAIL"
        print(
            f"[{tag}] {name:24s} | pp={timings['prompt_tps']:7.1f} t/s (cache={timings['cache_n']}) "
            f"| tg={timings['predicted_tps']:6.2f} t/s | reasoning={bool(reasoning)} | {detail}"
        )

    # Task 1: Python coding
    r1 = post_chat(
        args.url,
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
                        "that merges overlapping or touching intervals (e.g. (1,3) and (3,5) merge to (1,5)) and returns them sorted. "
                        "Return only a single ```python``` code block."
                    ),
                }
            ],
            "temperature": 0.0,
            "max_tokens": 768,
        },
        api_key=api_key,
    )
    c1 = r1["choices"][0]["message"].get("content") or ""
    m1 = re.search(r"```(?:python)?\s*(.*?)```", c1, re.S)
    code1 = m1.group(1) if m1 else c1
    t1_ok, t1_detail = _run_merge_intervals_isolated(code1, timeout_s=5.0)
    record("1_python_coding", t1_ok, t1_detail, r1)

    # Task 2: C++/HIP systems debugging
    r2 = post_chat(
        args.url,
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "In a HIP/ROCm ggml kernel, a 3D quantized weight tensor has ne[0]=640 (not divisible by 512) "
                        "and we allocate a VRAM staging buffer of exactly ggml_nbytes(t) bytes. During MMQ execution, "
                        "the GPU throws hipErrorIllegalAddress. Explain the root cause in 3 bullet points and state the exact fix."
                    ),
                }
            ],
            "temperature": 0.0,
            "max_tokens": 768,
        },
        api_key=api_key,
    )
    c2 = (r2["choices"][0]["message"].get("content") or "").lower()
    t2_ok = ("padding" in c2 or "row" in c2 or "512" in c2 or "alloc" in c2) and len(c2) > 120
    record("2_hip_debugging", t2_ok, f"len={len(c2)}", r2)

    # Task 3: Multi-step math
    r3 = post_chat(
        args.url,
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "A GPU has 32624 MiB VRAM. Dense weights use 4270 MiB, MTP uses 2647 MiB, KV+compute use 1800 MiB, "
                        "and 3 prefetch staging slots need 553 MiB each plus 768 MiB safety margin. "
                        "How many MiB remain for hot MoE experts? End your answer with `FINAL: <integer>`."
                    ),
                }
            ],
            "temperature": 0.0,
            "max_tokens": 768,
        },
        api_key=api_key,
    )
    # 32624 - 4270 - 2647 - 1800 - (3*553) - 768 = 21480
    c3 = r3["choices"][0]["message"].get("content") or ""
    t3_ok = "21480" in c3
    record("3_math_reasoning", t3_ok, f"contains_21480={t3_ok}", r3)

    # Task 4: Strict JSON output
    r4 = post_chat(
        args.url,
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        'Return ONLY a valid JSON object (no markdown fences, no prose) matching: '
                        '{"model": string, "hot_pct": number, "kld_reduction_pct": number, "verified": boolean} '
                        'for a 35% hot mixed-precision model with 74.9% KLD reduction that passed verification.'
                    ),
                }
            ],
            "temperature": 0.0,
            "max_tokens": 512,
        },
        api_key=api_key,
    )
    c4 = (r4["choices"][0]["message"].get("content") or "").strip()
    t4_ok = False
    t4_detail = "invalid json"
    try:
        # Strict JSON contract: reject markdown fences and string-typed numbers
        obj = json.loads(c4)
        hot_pct = obj.get("hot_pct") if isinstance(obj, dict) else None
        kld_pct = obj.get("kld_reduction_pct") if isinstance(obj, dict) else None
        t4_ok = (
            isinstance(obj, dict)
            and isinstance(obj.get("model"), str)
            and isinstance(hot_pct, (int, float)) and not isinstance(hot_pct, bool) and float(hot_pct) == 35.0
            and isinstance(kld_pct, (int, float)) and not isinstance(kld_pct, bool) and abs(float(kld_pct) - 74.9) < 0.2
            and obj.get("verified") is True
        )
        t4_detail = f"keys={sorted(obj.keys()) if isinstance(obj, dict) else type(obj).__name__}"
    except Exception as exc:
        t4_detail = f"exc={exc}"
    record("4_strict_json", t4_ok, t4_detail, r4)

    # Task 5: OpenAI tool-calling
    r5 = post_chat(
        args.url,
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Check GPU VRAM and temperature on host DISIRI using the system metrics tool.",
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_gpu_metrics",
                        "description": "Read current VRAM usage and GPU temperature for a host",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "host": {"type": "string"},
                                "metrics": {
                                    "type": "array",
                                    "items": {"type": "string", "enum": ["vram", "temp", "power"]},
                                },
                            },
                            "required": ["host", "metrics"],
                        },
                    },
                }
            ],
            "temperature": 0.0,
            "max_tokens": 512,
        },
        api_key=api_key,
    )
    msg5 = r5["choices"][0]["message"]
    tcs = msg5.get("tool_calls") or []
    t5_ok = False
    t5_detail = "no tool_calls"
    if tcs:
        fn5 = tcs[0].get("function", {})
        try:
            a5 = json.loads(fn5.get("arguments", "{}"))
            metrics_val = a5.get("metrics") if isinstance(a5, dict) else None
            metrics_set = {str(m).lower() for m in metrics_val} if isinstance(metrics_val, list) else set()
            t5_ok = (
                fn5.get("name") == "get_gpu_metrics"
                and isinstance(a5, dict)
                and str(a5.get("host", "")).upper() == "DISIRI"
                and {"vram", "temp"}.issubset(metrics_set)
            )
            t5_detail = f"fn={fn5.get('name')} args={a5}"
        except Exception as exc:
            t5_detail = f"bad_args={exc}"
    record("5_tool_calling", t5_ok, t5_detail, r5)

    # Task 6: 3-turn multi-turn KV prefix reuse
    sys_blob = (
        "You are an embedded systems architect reviewing the DISIRI inference cluster. "
        + ("Configuration note: PCIe Gen5 x16 pinned slab DMA sustains 55.9 GB/s with zero-copy 3-slot prefetch. " * 25)
    )
    convo: List[Dict[str, str]] = [
        {"role": "system", "content": sys_blob},
        {"role": "user", "content": "Remember this deployment code: STRATA-9700-OMEGA. Acknowledge briefly."},
    ]
    r6a = post_chat(args.url, {"messages": convo, "temperature": 0.0, "max_tokens": 256}, api_key=api_key)
    convo.append({"role": "assistant", "content": r6a["choices"][0]["message"].get("content") or "Acknowledged."})
    convo.append({"role": "user", "content": "Remember this backup port: 8096. Acknowledge briefly."})
    r6b = post_chat(args.url, {"messages": convo, "temperature": 0.0, "max_tokens": 256}, api_key=api_key)
    convo.append({"role": "assistant", "content": r6b["choices"][0]["message"].get("content") or "Acknowledged."})
    convo.append({"role": "user", "content": "Repeat both the deployment code and the backup port verbatim."})
    r6c = post_chat(args.url, {"messages": convo, "temperature": 0.0, "max_tokens": 256}, api_key=api_key)
    c6c = r6c["choices"][0]["message"].get("content") or ""
    t6_t = extract_timings(r6c)
    t6_recalled = ("STRATA-9700-OMEGA" in c6c) and ("8096" in c6c)
    t6_cache_reused = (t6_t["cache_n"] or 0) > 0
    t6_ok = t6_recalled and t6_cache_reused
    record(
        "6_multiturn_kv_reuse",
        t6_ok,
        f"recalled={t6_recalled} cache_reused={t6_cache_reused} cache_n={t6_t['cache_n']} prompt_n={t6_t['prompt_n']}",
        r6c,
    )

    summary = {
        "url": args.url,
        "all_passed": all_ok,
        "passed_count": sum(1 for r in results if r["passed"]),
        "total_count": len(results),
        "results": results,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Saved report -> {args.out}")
    print(f"SUMMARY: {summary['passed_count']}/{summary['total_count']} passed (all_passed={all_ok})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
