#!/usr/bin/env python3
"""Track J4 benchmark:
1) Needle-in-a-haystack recall check on long context (e.g. ctx-256k q4_0/q4_0 KV)
2) Agentic multi-repo --cache-ram prefix switching benchmark (TTFT, cache_n, RSS, SwapDelta)
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SRV = "/home/asens/Projects/STRATA/build-hip/bin/llama-server"
MODEL = "/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused-00001-of-00002.gguf"
MTP = "/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf"


def get_rss_mib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def get_swap_used_kib() -> int:
    tot = free = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("SwapTotal:"):
            tot = int(line.split()[1])
        elif line.startswith("SwapFree:"):
            free = int(line.split()[1])
    return max(0, tot - free)


def get_vram_mib() -> float:
    for card in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")):
        try:
            tot_p = card.parent / "mem_info_vram_total"
            if int(tot_p.read_text().strip()) > 30 * 1024**3:
                return int(card.read_text().strip()) / (1024 * 1024)
        except Exception:
            pass
    return 0.0


def wait_ready(port: int, timeout: float = 180.0) -> None:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Server on port {port} did not become ready within {timeout}s")


def post_completion(port: int, prompt: str, n_predict: int = 64) -> dict:
    body = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "cache_prompt": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    data["_wall_s"] = dt
    return data


def build_repo_filler(repo_tag: str, target_chars: int) -> str:
    chunk = (
        f"// [{repo_tag}] module_scheduler.cpp: Lock-free ring buffer & expert dispatch pipeline.\n"
        f"namespace strata_{repo_tag.lower()} {{\n"
        f"struct DispatchSlot {{ uint64_t epoch; uint32_t expert_id; uint32_t token_mask; float scale; }};\n"
        f"static inline uint32_t hash_route(uint32_t layer, uint32_t tok, uint32_t seed) {{\n"
        f"    return ((layer * 2654435761u) ^ (tok * 2246822519u) ^ seed) & 511u;\n"
        f"}}\n"
        f"}} // namespace strata_{repo_tag.lower()}\n\n"
    )
    reps = max(1, target_chars // len(chunk))
    lines = []
    for i in range(reps):
        lines.append(f"// block {i:05d} of {repo_tag}\n" + chunk)
    return "".join(lines)


def run_needle(args: argparse.Namespace) -> None:
    log_path = Path(args.out_dir) / f"{args.label}.server.log"
    cmd = [
        SRV, "-lv", "4", "-m", MODEL,
        "-md", MTP, "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.0",
        "--spec-draft-n-ubatch", str(args.draft_ubatch),
        "--device", "ROCm0", "--split-mode", "none", "-ngl", "999",
        "-ot", "_exps_cold=CPU,per_layer_token_embd=CPU", "--load-mode", "none", "-lzm", "on",
        "--fit", "off", "-fa", "on", "-ctk", args.kv_k, "-ctv", args.kv_v,
        "-ctkd", args.draft_kv, "-ctvd", args.draft_kv,
        "-c", str(args.ctx), "-b", "2048", "-ub", str(args.ubatch), "--parallel", "1", "-t", "16",
        "--cache-ram", "0", "--ctx-checkpoints", "2", "--slot-prompt-similarity", "0.50",
        "--port", str(args.port),
    ]
    env = os.environ.copy()
    env.update({
        "LLAMA_PIN_COLD_EXPERTS": "0",
        "OMP_PROC_BIND": "close",
        "OMP_PLACES": "cores",
        "LLAMA_MTP_VOCAB_SHORTLIST": str(args.shortlist),
    })
    swap0 = get_swap_used_kib()
    with log_path.open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    try:
        wait_ready(args.port)
        results = []
        for depth_k in args.needle_depths_k:
            secret = f"STRATA-NEEDLE-{depth_k}K-7391-OMEGA"
            # ~3.6 chars per token for C++ filler
            half_chars = int(depth_k * 1024 * 3.5 / 2)
            p1 = build_repo_filler(f"HAY_{depth_k}_A", half_chars)
            p2 = build_repo_filler(f"HAY_{depth_k}_B", half_chars)
            prompt = (
                "<|im_start|>system\nYou are a precise code analysis assistant. Answer directly without thinking.<|im_end|>\n"
                "<|im_start|>user\nRead the following codebase archive carefully.\n\n"
                + p1
                + f"\n// IMPORTANT AUDIT RECORD: The verified calibration token is {secret} .\n\n"
                + p2
                + "\nWhat is the exact verified calibration token stated in the IMPORTANT AUDIT RECORD above? Reply with ONLY the token.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n</think>\n"
            )
            res = post_completion(args.port, prompt, n_predict=48)
            content = res.get("content", "").strip()
            timings = res.get("timings", {})
            ok = secret in content
            rec = {
                "target_k": depth_k,
                "prompt_n": timings.get("prompt_n", 0),
                "prompt_tps": round(timings.get("prompt_per_second", 0.0), 2),
                "decode_tps": round(timings.get("predicted_per_second", 0.0), 2),
                "expected": secret,
                "response": content[:120],
                "pass": ok,
                "rss_mib": round(get_rss_mib(proc.pid), 1),
                "vram_mib": round(get_vram_mib(), 1),
            }
            results.append(rec)
            print(json.dumps(rec))
        swap1 = get_swap_used_kib()
        summary = {"label": args.label, "mode": "needle", "swap_delta_kib": swap1 - swap0, "results": results}
        out_json = Path(args.out_dir) / f"{args.label}.json"
        out_json.write_text(json.dumps(summary, indent=2))
        print("SUMMARY:", json.dumps(summary, indent=2))
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_cache_ram(args: argparse.Namespace) -> None:
    log_path = Path(args.out_dir) / f"{args.label}.server.log"
    cmd = [
        SRV, "-lv", "4", "-m", MODEL,
        "-md", MTP, "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.0",
        "--spec-draft-n-ubatch", "256",
        "--device", "ROCm0", "--split-mode", "none", "-ngl", "999",
        "-ot", "_exps_cold=CPU,per_layer_token_embd=CPU", "--load-mode", "none", "-lzm", "on",
        "--fit", "off", "-fa", "on", "-ctk", args.kv_k, "-ctv", args.kv_v,
        "-c", str(args.ctx), "-b", "2048", "-ub", "2048", "--parallel", str(args.parallel), "-t", "16",
        "--cache-ram", str(args.cache_ram), "--ctx-checkpoints", "4", "--slot-prompt-similarity", "0.50",
        "--port", str(args.port),
    ]
    env = os.environ.copy()
    env.update({
        "LLAMA_PIN_COLD_EXPERTS": "0",
        "OMP_PROC_BIND": "close",
        "OMP_PLACES": "cores",
        "LLAMA_MTP_VOCAB_SHORTLIST": str(args.shortlist),
    })
    swap0 = get_swap_used_kib()
    with log_path.open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    try:
        wait_ready(args.port)
        # 3 distinct ~24K-token repo prefixes (~85 KB each)
        repos = {
            name: (
                f"<|im_start|>system\nCodebase context for {name}.<|im_end|>\n<|im_start|>user\n"
                + build_repo_filler(name, 85000)
            )
            for name in ("REPO_ALPHA", "REPO_BETA", "REPO_GAMMA")
        }
        sequence = [
            ("REPO_ALPHA", "cold_1", "Summarize the struct DispatchSlot in one sentence."),
            ("REPO_BETA",  "cold_2", "Summarize the function hash_route in one sentence."),
            ("REPO_GAMMA", "cold_3", "List the namespace name in one sentence."),
            ("REPO_ALPHA", "warm_1", "What mask constant does hash_route use? Answer briefly."),
            ("REPO_BETA",  "warm_2", "What are the 4 fields of DispatchSlot? Answer briefly."),
            ("REPO_GAMMA", "warm_3", "What type is epoch in DispatchSlot? Answer briefly."),
        ]
        runs = []
        peak_rss = 0.0
        peak_vram = 0.0
        for rname, phase, q in sequence:
            prompt = repos[rname] + f"\nQuestion: {q}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
            res = post_completion(args.port, prompt, n_predict=64)
            t = res.get("timings", {})
            rss = get_rss_mib(proc.pid)
            vram = get_vram_mib()
            peak_rss = max(peak_rss, rss)
            peak_vram = max(peak_vram, vram)
            rec = {
                "repo": rname,
                "phase": phase,
                "cache_n": t.get("cache_n", 0),
                "prompt_n": t.get("prompt_n", 0),
                "prompt_ms": round(t.get("prompt_ms", 0.0), 1),
                "prompt_tps": round(t.get("prompt_per_second", 0.0), 1),
                "decode_tps": round(t.get("predicted_per_second", 0.0), 2),
                "wall_s": round(res["_wall_s"], 2),
                "rss_gib": round(rss / 1024.0, 2),
                "vram_mib": round(vram, 1),
            }
            runs.append(rec)
            print(json.dumps(rec))
        swap1 = get_swap_used_kib()
        summary = {
            "label": args.label,
            "mode": "cache-ram",
            "cache_ram_mib": args.cache_ram,
            "ctx": args.ctx,
            "parallel": args.parallel,
            "peak_rss_gib": round(peak_rss / 1024.0, 2),
            "peak_vram_mib": round(peak_vram, 1),
            "swap_delta_kib": swap1 - swap0,
            "runs": runs,
        }
        out_json = Path(args.out_dir) / f"{args.label}.json"
        out_json.write_text(json.dumps(summary, indent=2))
        print("SUMMARY:", json.dumps(summary, indent=2))
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["needle", "cache-ram"], required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--kv-k", default="q8_0")
    ap.add_argument("--kv-v", default="q8_0")
    ap.add_argument("--draft-kv", default="q8_0")
    ap.add_argument("--ubatch", type=int, default=1024)
    ap.add_argument("--draft-ubatch", type=int, default=64)
    ap.add_argument("--cache-ram", type=int, default=2048)
    ap.add_argument("--shortlist", type=int, default=98304)
    ap.add_argument("--needle-depths-k", type=int, nargs="+", default=[64, 180])
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--out-dir", default="/home/asens/Projects/STRATA/handoff_j/results")
    args = ap.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.mode == "needle":
        run_needle(args)
    else:
        run_cache_ram(args)


if __name__ == "__main__":
    main()
