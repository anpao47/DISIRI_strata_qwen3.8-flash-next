#!/usr/bin/env python3
"""Multi-slot (2-slot or 4-slot) concurrency & parked-session benchmark for STRATA-DISIRI Track O.

Runs against an already-started llama-server (with --parallel N --no-kv-unified):
  Phase 1 (Parked-session check, when --park-tokens > 0):
    - Populate Slot 0 with a long prompt (~park_tokens tokens, 64 tok decode) so Slot 0 holds a live KV+DeltaNet session.
    - Send a fresh coding prompt to Slot 1 and measure single-slot pp/tg latency.
    - Send a follow-up turn on Slot 0's prefix to verify Slot 0's KV prefix was NOT evicted (retention >= 99.9%).
  Phase 2 (True N-slot simultaneous decode):
    - Fire N distinct prompts concurrently via ThreadPoolExecutor(max_workers=N) and measure per-slot t/s,
      sum of slot decode t/s, and aggregate wall t/s.

Prints JSON summary and checks VRAM/RSS/Swap via sysfs + /proc if --pid is provided.
"""
import argparse
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path


def post_completion(base_url: str, prompt: str, n_predict: int, slot_id: int = -1, cache_prompt: bool = True):
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": cache_prompt,
    }
    if slot_id >= 0:
        payload["id_slot"] = slot_id
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/completion",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    wall = time.monotonic() - t0
    timings = body.get("timings", {})
    return {
        "slot_id": body.get("id_slot", slot_id),
        "prompt_n": timings.get("prompt_n", 0),
        "cache_n": timings.get("cache_n", 0),
        "predicted_n": timings.get("predicted_n", 0),
        "prompt_per_second": round(timings.get("prompt_per_second", 0.0), 2),
        "predicted_per_second": round(timings.get("predicted_per_second", 0.0), 2),
        "draft_n": timings.get("draft_n", 0),
        "draft_n_accepted": timings.get("draft_n_accepted", 0),
        "wall_s": round(wall, 3),
    }


def make_long_prompt(target_tokens: int, tag: str) -> str:
    chunk = (
        f"// Module {tag}: Ring buffer allocator and HIP stream synchronization notes.\n"
        "struct RingSlot { uint64_t offset; uint32_t expert_id; uint32_t epoch; };\n"
        "static inline uint32_t next_slot(uint32_t cur, uint32_t cap) { return (cur + 1u) % cap; }\n"
    )
    reps = max(1, target_tokens // 74)
    body = (
        (chunk * reps)
        + f"\nProvide a thorough, detailed systems engineering analysis of Module {tag}: "
        "cover memory layout, cache-line alignment, lock-free ring invariants, HIP event ordering, "
        "failure modes, and provide a complete C++20 implementation with inline comments."
    )
    return f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"


def read_gpu_vram_mib() -> float:
    for p in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")):
        try:
            tot = int((p.parent / "mem_info_vram_total").read_text().strip())
            if tot > 30 * 1024**3:
                return round(int(p.read_text().strip()) / (1024 * 1024), 1)
        except OSError:
            pass
    return -1.0


def read_rss_gib(pid: int) -> float:
    if pid <= 0:
        return -1.0
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / (1024 * 1024), 2)
    except OSError:
        pass
    return -1.0


def read_swap_used_mib() -> float:
    try:
        tot = free = 0
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("SwapTotal:"):
                tot = int(line.split()[1])
            elif line.startswith("SwapFree:"):
                free = int(line.split()[1])
        return round((tot - free) / 1024.0, 1)
    except OSError:
        return -1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8096")
    ap.add_argument("--slots", type=int, default=2, choices=[2, 4])
    ap.add_argument("--park-tokens", type=int, default=32768)
    ap.add_argument("--concurrent-tokens", type=int, default=4096)
    ap.add_argument("--n-predict", type=int, default=512)
    ap.add_argument("--park-predict", type=int, default=64)
    ap.add_argument("--reuse-predict", type=int, default=128)
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    swap_start = read_swap_used_mib()
    summary = {"slots": args.slots}

    if args.park_tokens > 0:
        p_slot0 = make_long_prompt(args.park_tokens, "ALPHA_PARKED")
        p_slot1 = make_long_prompt(args.concurrent_tokens, "BETA_FRESH")

        print(f"[Phase 1a] Populating Slot 0 (~{args.park_tokens} tok)...")
        r1a = post_completion(args.url, p_slot0, n_predict=args.park_predict, slot_id=0)
        print("  ->", r1a)

        print(f"[Phase 1b] Fresh request on Slot 1 (~{args.concurrent_tokens} tok, {args.n_predict} gen) while Slot 0 is parked...")
        r1b = post_completion(args.url, p_slot1, n_predict=args.n_predict, slot_id=1)
        print("  ->", r1b)

        print("[Phase 1c] Follow-up on Slot 0 prefix (verifying KV+DeltaNet cache retention)...")
        followup = p_slot0 + "Now list 3 edge cases with concrete fixes.<|im_end|>\n<|im_start|>assistant\n"
        r1c = post_completion(args.url, followup, n_predict=args.reuse_predict, slot_id=0)
        print("  ->", r1c)

        orig_toks = max(1, r1a["prompt_n"] + r1a["cache_n"])
        retention_pct = round(100.0 * r1c["cache_n"] / orig_toks, 2)
        summary["phase1_park_slot0"] = r1a
        summary["phase1_fresh_slot1"] = r1b
        summary["phase1_reuse_slot0"] = r1c
        summary["phase1_retention_pct"] = retention_pct

    tags = ["GAMMA_CONC_0", "DELTA_CONC_1", "EPSILON_CONC_2", "ZETA_CONC_3"][:args.slots]
    prompts = [make_long_prompt(args.concurrent_tokens, t) for t in tags]

    print(f"[Phase 2] Concurrent {args.slots}-slot decode ({args.n_predict} gen each on Slots 0..{args.slots - 1})...")
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.slots) as ex:
        futs = [ex.submit(post_completion, args.url, prompts[i], args.n_predict, i) for i in range(args.slots)]
        res_slots = [f.result() for f in futs]
    conc_wall = round(time.monotonic() - t0, 3)
    tot_pred = sum(r["predicted_n"] for r in res_slots)
    agg_tps = round(tot_pred / max(conc_wall, 1e-6), 2)
    sum_slot_tps = round(sum(r["predicted_per_second"] for r in res_slots), 2)

    for i, r in enumerate(res_slots):
        summary[f"phase2_concurrent_slot{i}"] = r
    summary["phase2_wall_s"] = conc_wall
    summary["phase2_aggregate_wall_tps"] = agg_tps
    summary["phase2_sum_slot_decode_tps"] = sum_slot_tps
    summary["vram_used_mib"] = read_gpu_vram_mib()
    summary["server_rss_gib"] = read_rss_gib(args.pid)
    summary["swap_start_mib"] = swap_start
    summary["swap_end_mib"] = read_swap_used_mib()

    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
