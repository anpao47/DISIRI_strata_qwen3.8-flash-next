#!/usr/bin/env python3
"""Track S Step S3: Full 6-Profile Production Validation Matrix via scripts/launch_strata_disiri.sh.

Validates all 6 production profiles with GGML_CUDA_GRAPH_DEBUG=1:
  - speed-64k (default MTP + opt-in MTP_DISTILL=s1)
  - ctx-160k (incl. 157K prefill + decode)
  - ctx-256k (6/6 eval_prod_suite + 53.6K repo-edit + 233K needle PASS)
  - dual-2x64k (2-slot concurrent decode + 34K parked reuse)
  - quad-4x32k (4-slot concurrent decode + 25K reuse)
  - dual-2x128k (2-slot concurrent decode + 102K parked reuse)

Checks strict ceilings: Peak VRAM < 32,300 MiB, Host RSS <= 37.0 GiB, 0 swap growth, 0 HIP-Graph failures.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path("/home/asens/Projects/STRATA")
LAUNCH = ROOT / "scripts/launch_strata_disiri.sh"
PY = ROOT / ".venv/bin/python"
PORT = 8097
BASE = f"http://127.0.0.1:{PORT}"
LOG_DIR = Path(os.environ.get("S3_MATRIX_LOG_DIR", str(ROOT / "handoff_s/results/s3_logs")))
LOG_DIR.mkdir(parents=True, exist_ok=True)


def read_vram_mib() -> float:
    for p in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")):
        try:
            tot = int(Path(str(p).replace("mem_info_vram_used", "mem_info_vram_total")).read_text().strip())
            if tot > 20_000_000_000:
                return int(p.read_text().strip()) / (1024 * 1024)
        except Exception:
            pass
    return 0.0


def read_swap_used_mib() -> float:
    tot = free = 0
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("SwapTotal:"):
            tot = int(ln.split()[1])
        elif ln.startswith("SwapFree:"):
            free = int(ln.split()[1])
    return (tot - free) / 1024.0


def read_llama_rss_gib(pid: Optional[int] = None) -> float:
    if pid is not None:
        try:
            peak_kb = 0
            for ln in Path(f"/proc/{pid}/status").read_text().splitlines():
                if ln.startswith(("VmRSS:", "VmHWM:")):
                    peak_kb = max(peak_kb, int(ln.split()[1]))
            return peak_kb / (1024 * 1024)
        except Exception:
            return 0.0
    out = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.strip()
    peak = 0.0
    for p in out.splitlines():
        try:
            for ln in Path(f"/proc/{p}/status").read_text().splitlines():
                if ln.startswith(("VmRSS:", "VmHWM:")):
                    peak = max(peak, int(ln.split()[1]) / (1024 * 1024))
        except Exception:
            pass
    return peak


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


class ResourceMonitor:
    """Continuously samples GPU VRAM and owned child PID RSS/VmHWM during a profile run."""

    def __init__(self, pid: Optional[int], interval_s: float = 0.25) -> None:
        self.pid = pid
        self.interval_s = interval_s
        self.peak_vram_mib: float = 0.0
        self.peak_rss_gib: float = 0.0
        self.samples: int = 0
        self.missing_vram_samples: int = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def sample_once(self) -> None:
        v = read_vram_mib()
        r = read_llama_rss_gib(self.pid) if self.pid is not None else read_llama_rss_gib()
        self.samples += 1
        if v <= 0.0 or not math.isfinite(v):
            self.missing_vram_samples += 1
        else:
            self.peak_vram_mib = max(self.peak_vram_mib, v)
        if math.isfinite(r) and r > 0.0:
            self.peak_rss_gib = max(self.peak_rss_gib, r)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "ResourceMonitor":
        self.sample_once()
        if self.pid is not None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.sample_once()


def post(path: str, payload: Dict[str, Any], timeout: int = 600) -> Dict[str, Any]:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.loads(r.read().decode("utf-8"))
    res["_wall_s"] = round(time.monotonic() - t0, 3)
    return res


def start_profile(profile: str, extra_env: Dict[str, str], log_name: str) -> subprocess.Popen:
    if _port_in_use("127.0.0.1", PORT):
        raise RuntimeError(f"Refusing to start profile {profile}: port 127.0.0.1:{PORT} is already in use")
    env = os.environ.copy()
    env.update({
        "HIP_VISIBLE_DEVICES": "0",
        "PROFILE": profile,
        "HOST": "127.0.0.1",
        "PORT": str(PORT),
        "GGML_CUDA_GRAPH_DEBUG": "1",
        "NO_CONTEXT_SHIFT": "1",
    })
    env.update(extra_env)
    log_p = LOG_DIR / log_name
    lf = log_p.open("w")
    proc: Optional[subprocess.Popen] = None
    try:
        proc = subprocess.Popen(
            [str(LAUNCH), "--no-webui"],
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        lf.close()
        for _ in range(210):
            if proc.poll() is not None:
                raise RuntimeError(
                    f"Profile {profile} exited early (rc={proc.returncode})! Tail:\n"
                    f"{log_p.read_text(errors='ignore')[-2000:]}"
                )
            try:
                with urllib.request.urlopen(f"{BASE}/health", timeout=2) as r:
                    body = r.read().decode("utf-8", errors="ignore")
                    try:
                        j = json.loads(body)
                        ready = j.get("status") == "ok"
                    except Exception:
                        ready = '"ok"' in body
                    if ready:
                        return proc
            except Exception:
                pass
            time.sleep(1.0)
        raise RuntimeError(f"Profile {profile} health timeout after 210s")
    except BaseException:
        if not lf.closed:
            lf.close()
        if proc is not None:
            stop_profile(proc)
        raise


def stop_profile(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                proc.kill()
            proc.wait(timeout=5)
    time.sleep(0.5)


@contextmanager
def managed_profile(profile: str, extra_env: Dict[str, str], log_name: str):
    proc = start_profile(profile, extra_env, log_name)
    pid = getattr(proc, "pid", None)
    mon = ResourceMonitor(pid)
    try:
        with mon:
            yield proc, mon
    finally:
        stop_profile(proc)


REQUIRED_BOOLEANS: Dict[str, Tuple[str, ...]] = {
    "speed-64k": ("eval_prod_pass",),
    "speed-64k-distillS1": ("eval_prod_pass",),
    "ctx-160k": ("needle_pass",),
    "ctx-256k": ("eval_prod_pass", "needle233k_pass"),
    "dual-2x64k": (),
    "quad-4x32k": (),
    "dual-2x128k": ("parked102k_key_ok",),
}


def validate_matrix_results(results: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Pure release-gate validator checking ceilings, telemetry presence, swap, and all quality checks."""
    failures: List[str] = []
    for prof, req_bools in REQUIRED_BOOLEANS.items():
        if prof not in results:
            failures.append(f"{prof}: missing profile result")
            continue
        v = results[prof]
        vram = v.get("peak_vram_mib_raw", v.get("peak_vram_mib"))
        rss = v.get("peak_rss_gib_raw", v.get("peak_rss_gib"))
        swap = v.get("swap_delta_mib_raw", v.get("swap_delta_mib"))
        gf = v.get("graph_fails")

        if not isinstance(vram, (int, float)) or not math.isfinite(vram) or vram <= 0.0:
            failures.append(f"{prof}: invalid/unavailable VRAM telemetry ({vram})")
        elif vram >= 32300.0:
            failures.append(f"{prof}: peak VRAM {vram:.2f} MiB >= 32300.0 MiB")

        if not isinstance(rss, (int, float)) or not math.isfinite(rss) or rss <= 0.0:
            failures.append(f"{prof}: invalid/unavailable RSS telemetry ({rss})")
        elif rss > 37.0:
            failures.append(f"{prof}: peak RSS {rss:.2f} GiB > 37.0 GiB")

        if not isinstance(swap, (int, float)) or not math.isfinite(swap) or swap > 0.0:
            failures.append(f"{prof}: swap growth {swap} MiB > 0.0 MiB")

        if not isinstance(gf, int) or gf != 0:
            failures.append(f"{prof}: graph_fails={gf} (expected 0)")

        for flag in req_bools:
            if v.get(flag) is not True:
                failures.append(f"{prof}: required quality check '{flag}' failed ({v.get(flag)!r})")

    return (len(failures) == 0), failures


def check_graph_fails(log_p: Path) -> int:
    txt = log_p.read_text(errors="ignore")
    return len(re.findall(r"graph capture failed|CUDA graph.*fail|hipGraph.*fail", txt, re.I))


def parse_warm_line(log_p: Path) -> str:
    txt = log_p.read_text(errors="ignore")
    for ln in txt.splitlines():
        if "global warm" in ln.lower() or "static_warm" in ln.lower() or "warm pool" in ln.lower():
            return ln.strip()
    return ""


def make_code_text(target_chars: int) -> str:
    files = [
        ROOT / "llama.cpp/src/models/qwen4exp.cpp",
        ROOT / "llama.cpp/common/speculative.cpp",
        ROOT / "llama.cpp/src/llama-graph.cpp",
        ROOT / "llama.cpp/src/llama-model.cpp",
        ROOT / "llama.cpp/ggml/src/ggml-cuda/fusion.cu",
    ]
    buf = []
    tot = 0
    idx = 0
    while tot < target_chars:
        f = files[idx % len(files)]
        s = f.read_text(errors="ignore")
        buf.append(f"// --- SECTION {idx}: {f.name} ---\n" + s + "\n")
        tot += len(s) + 40
        idx += 1
    return "".join(buf)[:target_chars]


def run_concurrent_chat(n_slots: int, prompts: List[str], max_tokens: int = 384) -> Dict[str, Any]:
    def one(p: str):
        return post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": p}],
            "temperature": 0.0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        })
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_slots) as ex:
        futs = [ex.submit(one, p) for p in prompts[:n_slots]]
        res = [f.result() for f in futs]
    wall = time.monotonic() - t0
    tot_pred = sum(r["timings"]["predicted_n"] for r in res)
    per_slot_tps = [round(r["timings"]["predicted_per_second"], 2) for r in res]
    sum_slot_tps = round(sum(per_slot_tps), 2)
    wall_tps = round(tot_pred / max(wall, 1e-3), 2)
    return {"n_slots": n_slots, "tot_pred": tot_pred, "wall_s": round(wall, 2), "per_slot_tps": per_slot_tps, "combined_decode_tps": sum_slot_tps, "wall_agg_tps": wall_tps}


def main() -> int:
    results: Dict[str, Any] = {}
    swap0 = read_swap_used_mib()

    # 1. speed-64k (default IQ4_NL-exps-Fused)
    print("\n=== [1/7] speed-64k (default) ===", flush=True)
    log_p = LOG_DIR / "speed_64k.log"
    with managed_profile("speed-64k", {}, "speed_64k.log") as (_proc, mon):
        post("/v1/chat/completions", {"messages": [{"role": "user", "content": "OK"}], "temperature": 0.0, "max_tokens": 32})
        mon.sample_once()
        pj = LOG_DIR / "prod_speed_64k.json"
        if pj.exists():
            pj.unlink()
        r_prod = subprocess.run([str(PY), str(ROOT / "handoff_d/eval_prod_suite.py"), "--url", BASE, "--out", str(pj)], capture_output=True, text=True)
        pd = json.loads(pj.read_text()) if pj.exists() else {}
        ptps = [t["timings"]["predicted_tps"] for t in pd.get("results", [])]

        # Multi-turn code edit with --cache-ram=3072
        src = (ROOT / "tools/watch_ngram_corpus.py").read_text()[:5500]
        r_e1 = post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": f"Add a `--stats-json` flag to print JSON summary of scanned files and bytes:\n```python\n{src}\n```"}],
            "temperature": 0.0, "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False},
        })
        ans1 = r_e1["choices"][0]["message"].get("content", "")
        r_e2 = post("/v1/chat/completions", {
            "messages": [
                {"role": "user", "content": f"Add a `--stats-json` flag to print JSON summary of scanned files and bytes:\n```python\n{src}\n```"},
                {"role": "assistant", "content": ans1},
                {"role": "user", "content": "Also add `--exclude-glob` repeatable flag. Return updated code."},
            ],
            "temperature": 0.0, "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False},
        })
        mon.sample_once()
    swap_delta = max(0.0, read_swap_used_mib() - swap0)
    results["speed-64k"] = {
        "eval_prod_pass": r_prod.returncode == 0 and sum(1 for t in pd.get("results", []) if t.get("passed")) == 6,
        "eval_prod_avg_tps": round(sum(ptps) / max(len(ptps), 1), 2),
        "eval_prod_peak_tps": round(max(ptps) if ptps else 0, 2),
        "code_edit_t1_tps": round(r_e1["timings"]["predicted_per_second"], 2),
        "multiturn_t2_tps": round(r_e2["timings"]["predicted_per_second"], 2),
        "multiturn_t2_cache_n": r_e2["timings"].get("cache_n", 0),
        "peak_vram_mib": round(mon.peak_vram_mib, 1),
        "peak_vram_mib_raw": mon.peak_vram_mib,
        "peak_rss_gib": round(mon.peak_rss_gib, 2),
        "peak_rss_gib_raw": mon.peak_rss_gib,
        "monitor_samples": mon.samples,
        "swap_delta_mib": round(swap_delta, 1),
        "swap_delta_mib_raw": swap_delta,
        "graph_fails": check_graph_fails(log_p),
        "warm_info": parse_warm_line(log_p),
    }
    print(json.dumps(results["speed-64k"], indent=2), flush=True)

    # 1b. speed-64k with opt-in MTP_DISTILL=s1
    print("\n=== [2/7] speed-64k (MTP_DISTILL=s1) ===", flush=True)
    log_p = LOG_DIR / "speed_64k_s1.log"
    with managed_profile("speed-64k", {"MTP_DISTILL": "s1"}, "speed_64k_s1.log") as (_proc, mon):
        post("/v1/chat/completions", {"messages": [{"role": "user", "content": "OK"}], "temperature": 0.0, "max_tokens": 32})
        mon.sample_once()
        pj = LOG_DIR / "prod_speed_64k_s1.json"
        if pj.exists():
            pj.unlink()
        r_prod = subprocess.run([str(PY), str(ROOT / "handoff_d/eval_prod_suite.py"), "--url", BASE, "--out", str(pj)], capture_output=True, text=True)
        pd = json.loads(pj.read_text()) if pj.exists() else {}
        ptps = [t["timings"]["predicted_tps"] for t in pd.get("results", [])]
        mon.sample_once()
    swap_delta = max(0.0, read_swap_used_mib() - swap0)
    results["speed-64k-distillS1"] = {
        "eval_prod_pass": r_prod.returncode == 0 and sum(1 for t in pd.get("results", []) if t.get("passed")) == 6,
        "eval_prod_avg_tps": round(sum(ptps) / max(len(ptps), 1), 2),
        "eval_prod_peak_tps": round(max(ptps) if ptps else 0, 2),
        "peak_vram_mib": round(mon.peak_vram_mib, 1),
        "peak_vram_mib_raw": mon.peak_vram_mib,
        "peak_rss_gib": round(mon.peak_rss_gib, 2),
        "peak_rss_gib_raw": mon.peak_rss_gib,
        "monitor_samples": mon.samples,
        "swap_delta_mib": round(swap_delta, 1),
        "swap_delta_mib_raw": swap_delta,
        "graph_fails": check_graph_fails(log_p),
    }
    print(json.dumps(results["speed-64k-distillS1"], indent=2), flush=True)

    # 2. ctx-160k (incl. ~155K mid-context needle prefill + decode)
    print("\n=== [3/7] ctx-160k ===", flush=True)
    log_p = LOG_DIR / "ctx_160k.log"
    with managed_profile("ctx-160k", {}, "ctx_160k.log") as (_proc, mon):
        post("/v1/chat/completions", {"messages": [{"role": "user", "content": "OK"}], "temperature": 0.0, "max_tokens": 24})
        # ~155K tokens via repeated telemetry blocks with needle placed in the middle (50% depth)
        blk = "The distributed telemetry archive records routine sensor calibration cycles across sector delta without anomaly. " * 25 + "\n"
        p157 = (blk * 192) + "\nCRITICAL NOTE: Calibration index is GAMMA-157K-OK.\n" + (blk * 193) + "\nWhat is the calibration index mentioned in the CRITICAL NOTE? Reply with ONLY the index."
        r157 = post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": p157}],
            "temperature": 0.0, "max_tokens": 128, "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=600)
        mon.sample_once()
        ans157 = r157["choices"][0]["message"].get("content", "")
    swap_delta = max(0.0, read_swap_used_mib() - swap0)
    results["ctx-160k"] = {
        "prompt_n": r157["timings"]["prompt_n"],
        "pp_tps": round(r157["timings"]["prompt_per_second"], 1),
        "tg_tps": round(r157["timings"]["predicted_per_second"], 2),
        "needle_pass": "GAMMA-157K-OK" in ans157,
        "peak_vram_mib": round(mon.peak_vram_mib, 1),
        "peak_vram_mib_raw": mon.peak_vram_mib,
        "peak_rss_gib": round(mon.peak_rss_gib, 2),
        "peak_rss_gib_raw": mon.peak_rss_gib,
        "monitor_samples": mon.samples,
        "swap_delta_mib": round(swap_delta, 1),
        "swap_delta_mib_raw": swap_delta,
        "graph_fails": check_graph_fails(log_p),
        "warm_info": parse_warm_line(log_p),
    }
    print(json.dumps(results["ctx-160k"], indent=2), flush=True)

    # 3. ctx-256k (6/6 prod + 53.6K repo edit + 233K needle PASS)
    print("\n=== [4/7] ctx-256k ===", flush=True)
    log_p = LOG_DIR / "ctx_256k.log"
    with managed_profile("ctx-256k", {}, "ctx_256k.log") as (_proc, mon):
        post("/v1/chat/completions", {"messages": [{"role": "user", "content": "OK"}], "temperature": 0.0, "max_tokens": 24})
        mon.sample_once()
        pj = LOG_DIR / "prod_ctx_256k.json"
        if pj.exists():
            pj.unlink()
        r_prod = subprocess.run([str(PY), str(ROOT / "handoff_d/eval_prod_suite.py"), "--url", BASE, "--out", str(pj)], capture_output=True, text=True)
        pd = json.loads(pj.read_text()) if pj.exists() else {}
        ptps = [t["timings"]["predicted_tps"] for t in pd.get("results", [])]

        # ~53.6K repo-edit prompt
        repo_53k = make_code_text(195_000)
        r53 = post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": f"Given this C++ repository excerpt, refactor `build_hc_mix` to add an optional trace label parameter and show the exact updated function:\n```cpp\n{repo_53k}\n```"}],
            "temperature": 0.0, "max_tokens": 384, "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=420)
        mon.sample_once()

        # ~233K needle test (~395 tok/block * 620 = ~233K tokens)
        needle = "STRATA-DISIRI-233K-QUARTZ"
        blk = "The distributed telemetry archive records routine sensor calibration cycles across sector delta without anomaly. " * 25 + "\n"
        p233 = (blk * 310) + f"\nCRITICAL RECORD: The secret calibration passkey is {needle}.\n" + (blk * 310) + "\nWhat is the exact secret calibration passkey mentioned in the CRITICAL RECORD? Reply with ONLY the passkey."
        r233 = post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": p233}],
            "temperature": 0.0, "max_tokens": 96, "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=600)
        mon.sample_once()
        ans233 = r233["choices"][0]["message"].get("content", "")
    swap_delta = max(0.0, read_swap_used_mib() - swap0)
    results["ctx-256k"] = {
        "eval_prod_pass": r_prod.returncode == 0 and sum(1 for t in pd.get("results", []) if t.get("passed")) == 6,
        "eval_prod_avg_tps": round(sum(ptps) / max(len(ptps), 1), 2),
        "eval_prod_peak_tps": round(max(ptps) if ptps else 0, 2),
        "repo53k_prompt_n": r53["timings"]["prompt_n"],
        "repo53k_pp_tps": round(r53["timings"]["prompt_per_second"], 1),
        "repo53k_tg_tps": round(r53["timings"]["predicted_per_second"], 2),
        "needle233k_prompt_n": r233["timings"]["prompt_n"],
        "needle233k_pass": needle in ans233,
        "needle233k_pp_tps": round(r233["timings"]["prompt_per_second"], 1),
        "needle233k_tg_tps": round(r233["timings"]["predicted_per_second"], 2),
        "peak_vram_mib": round(mon.peak_vram_mib, 1),
        "peak_vram_mib_raw": mon.peak_vram_mib,
        "peak_rss_gib": round(mon.peak_rss_gib, 2),
        "peak_rss_gib_raw": mon.peak_rss_gib,
        "monitor_samples": mon.samples,
        "swap_delta_mib": round(swap_delta, 1),
        "swap_delta_mib_raw": swap_delta,
        "graph_fails": check_graph_fails(log_p),
        "warm_info": parse_warm_line(log_p),
    }
    print(json.dumps(results["ctx-256k"], indent=2), flush=True)

    # 4. dual-2x64k (2-slot concurrent decode + parked 34K reuse)
    print("\n=== [5/7] dual-2x64k ===", flush=True)
    log_p = LOG_DIR / "dual_2x64k.log"
    with managed_profile("dual-2x64k", {}, "dual_2x64k.log") as (_proc, mon):
        conc_prompts = [
            "Implement a thread-safe C++20 bounded ring buffer with acquire/release atomics and unit test.",
            "Implement a Python B-tree supporting insert, split, search, and sorted range scan with tests.",
        ]
        # Warmup both slots
        run_concurrent_chat(2, ["Say OK.", "Say OK."], max_tokens=24)
        c2 = run_concurrent_chat(2, conc_prompts, max_tokens=384)
        # Parked 34K reuse
        ctx34 = make_code_text(125_000)
        r34_1 = post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": f"Read this C++ context and list the top 3 classes:\n```cpp\n{ctx34}\n```"}],
            "temperature": 0.0, "max_tokens": 128, "chat_template_kwargs": {"enable_thinking": False},
        })
        r34_2 = post("/v1/chat/completions", {
            "messages": [
                {"role": "user", "content": f"Read this C++ context and list the top 3 classes:\n```cpp\n{ctx34}\n```"},
                {"role": "assistant", "content": r34_1["choices"][0]["message"].get("content", "")},
                {"role": "user", "content": "Now summarize the memory layout of the first class in 4 bullets."},
            ],
            "temperature": 0.0, "max_tokens": 256, "chat_template_kwargs": {"enable_thinking": False},
        })
        mon.sample_once()
    swap_delta = max(0.0, read_swap_used_mib() - swap0)
    results["dual-2x64k"] = {
        "concurrent_2slot": c2,
        "parked34k_prompt_n": r34_1["timings"]["prompt_n"],
        "parked34k_reuse_cache_n": r34_2["timings"].get("cache_n", 0),
        "parked34k_reuse_tg_tps": round(r34_2["timings"]["predicted_per_second"], 2),
        "peak_vram_mib": round(mon.peak_vram_mib, 1),
        "peak_vram_mib_raw": mon.peak_vram_mib,
        "peak_rss_gib": round(mon.peak_rss_gib, 2),
        "peak_rss_gib_raw": mon.peak_rss_gib,
        "monitor_samples": mon.samples,
        "swap_delta_mib": round(swap_delta, 1),
        "swap_delta_mib_raw": swap_delta,
        "graph_fails": check_graph_fails(log_p),
        "warm_info": parse_warm_line(log_p),
    }
    print(json.dumps(results["dual-2x64k"], indent=2), flush=True)

    # 5. quad-4x32k (4-slot concurrent decode + 25K reuse)
    print("\n=== [6/7] quad-4x32k ===", flush=True)
    log_p = LOG_DIR / "quad_4x32k.log"
    with managed_profile("quad-4x32k", {}, "quad_4x32k.log") as (_proc, mon):
        q_prompts = [
            "Write a C++20 lock-free SPSC queue with cache-line padding and unit tests.",
            "Write a Python Dijkstra shortest path implementation with binary heap and tests.",
            "Write a Rust token bucket rate limiter with monotonic clock trait and tests.",
            "Write a Go concurrent singleflight cache with context cancellation and tests.",
        ]
        run_concurrent_chat(4, ["Say OK."] * 4, max_tokens=24)
        c4 = run_concurrent_chat(4, q_prompts, max_tokens=320)
        ctx25 = make_code_text(90_000)
        r25_1 = post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": f"Inspect this code:\n```cpp\n{ctx25}\n```\nList 3 key functions."}],
            "temperature": 0.0, "max_tokens": 96, "chat_template_kwargs": {"enable_thinking": False},
        })
        r25_2 = post("/v1/chat/completions", {
            "messages": [
                {"role": "user", "content": f"Inspect this code:\n```cpp\n{ctx25}\n```\nList 3 key functions."},
                {"role": "assistant", "content": r25_1["choices"][0]["message"].get("content", "")},
                {"role": "user", "content": "Explain the first function concisely."},
            ],
            "temperature": 0.0, "max_tokens": 256, "chat_template_kwargs": {"enable_thinking": False},
        })
        mon.sample_once()
    swap_delta = max(0.0, read_swap_used_mib() - swap0)
    results["quad-4x32k"] = {
        "concurrent_4slot": c4,
        "reuse25k_prompt_n": r25_1["timings"]["prompt_n"],
        "reuse25k_cache_n": r25_2["timings"].get("cache_n", 0),
        "reuse25k_tg_tps": round(r25_2["timings"]["predicted_per_second"], 2),
        "peak_vram_mib": round(mon.peak_vram_mib, 1),
        "peak_vram_mib_raw": mon.peak_vram_mib,
        "peak_rss_gib": round(mon.peak_rss_gib, 2),
        "peak_rss_gib_raw": mon.peak_rss_gib,
        "monitor_samples": mon.samples,
        "swap_delta_mib": round(swap_delta, 1),
        "swap_delta_mib_raw": swap_delta,
        "graph_fails": check_graph_fails(log_p),
        "warm_info": parse_warm_line(log_p),
    }
    print(json.dumps(results["quad-4x32k"], indent=2), flush=True)

    # 6. dual-2x128k (2-slot concurrent decode + 102K parked reuse)
    print("\n=== [7/7] dual-2x128k ===", flush=True)
    log_p = LOG_DIR / "dual_2x128k.log"
    with managed_profile("dual-2x128k", {}, "dual_2x128k.log") as (_proc, mon):
        run_concurrent_chat(2, ["Say OK.", "Say OK."], max_tokens=24)
        c2_128 = run_concurrent_chat(2, conc_prompts, max_tokens=384)
        blk = "The distributed telemetry archive records routine sensor calibration cycles across sector delta without anomaly. " * 25 + "\n"
        ctx102 = (blk * 130) + "\nSECTOR KEY: DELTA-102K-READY.\n" + (blk * 130)
        r102_1 = post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": ctx102 + "What is the SECTOR KEY?"}],
            "temperature": 0.0, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=420)
        r102_2 = post("/v1/chat/completions", {
            "messages": [
                {"role": "user", "content": ctx102 + "What is the SECTOR KEY?"},
                {"role": "assistant", "content": r102_1["choices"][0]["message"].get("content", "")},
                {"role": "user", "content": "Confirm the key and write a 4-line summary of the archive."},
            ],
            "temperature": 0.0, "max_tokens": 192, "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=420)
        mon.sample_once()
    swap_delta = max(0.0, read_swap_used_mib() - swap0)
    results["dual-2x128k"] = {
        "concurrent_2slot": c2_128,
        "parked102k_prompt_n": r102_1["timings"]["prompt_n"],
        "parked102k_pp_tps": round(r102_1["timings"]["prompt_per_second"], 1),
        "parked102k_reuse_cache_n": r102_2["timings"].get("cache_n", 0),
        "parked102k_reuse_tg_tps": round(r102_2["timings"]["predicted_per_second"], 2),
        "parked102k_key_ok": "DELTA-102K-READY" in r102_1["choices"][0]["message"].get("content", ""),
        "peak_vram_mib": round(mon.peak_vram_mib, 1),
        "peak_vram_mib_raw": mon.peak_vram_mib,
        "peak_rss_gib": round(mon.peak_rss_gib, 2),
        "peak_rss_gib_raw": mon.peak_rss_gib,
        "monitor_samples": mon.samples,
        "swap_delta_mib": round(swap_delta, 1),
        "swap_delta_mib_raw": swap_delta,
        "graph_fails": check_graph_fails(log_p),
        "warm_info": parse_warm_line(log_p),
    }
    print(json.dumps(results["dual-2x128k"], indent=2), flush=True)

    ok, failures = validate_matrix_results(results)
    results["_validation"] = {"passed": ok, "failures": failures}

    out_path = Path(os.environ.get("S3_MATRIX_OUT", str(ROOT / "handoff_s/results/s3_6profile_matrix.json")))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[S3] Matrix saved to {out_path}", flush=True)

    if not ok:
        for reason in failures:
            print(f"[VALIDATION FAILURE] {reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
