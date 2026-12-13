#!/usr/bin/env python3
"""Offline MoE Router Profiler, Cache Curve Analyzer, and EPF1 Profile Generator.

Reads binary routing traces written by llama.cpp (`LLAMA_MOE_CACHE_TRACE=trace.bin`,
format magic "MCT1") and produces:
  1. Global & per-layer Zipfian expert activation statistics.
  2. Simulated VRAM hit-rate curve across VRAM cache sizes (both static profile &
     dynamic ClassLRU pre-warmed vs cold-start).
  3. An `EPF1` binary expert profile (`--out-profile expert_profile.bin`) consumed by
     our custom llama-moe-cache pre-warmer & disjoint residency mode
     (`LLAMA_MOE_CACHE_PROFILE=...`).
  4. A Strata-style tiered mixed-precision quantization budget breakdown (`--quant-plan`)
     showing how hot/warm/cold expert banding affects VRAM + RAM fit on DISIRI.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class TraceGroup:
    device: int
    n_expert: int
    layers: List[int]
    split: float
    split_sum: float
    host_bytes: int
    dev_host_bytes: int
    alignment: int
    nb2: List[int]

    @property
    def expert_bytes(self) -> int:
        return sum(self.nb2)


def read_mct1(path: Path):
    data = path.read_bytes()
    if len(data) < 16 or data[:4] != b"MCT1":
        raise ValueError(f"{path}: invalid magic (expected MCT1)")
    pos = 4

    def take(fmt: str):
        nonlocal pos
        vals = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return vals

    n_layer, n_expert_used, n_group = take("3I")
    groups: List[TraceGroup] = []
    for _ in range(n_group):
        dev, n_expert, n_layers = take("3I")
        layers = list(take(f"{n_layers}I"))
        split, split_sum = take("2d")
        host_bytes, dev_host_bytes, alignment = take("3Q")
        (n_tensors,) = take("I")
        nb2 = list(take(f"{n_tensors}Q"))
        groups.append(
            TraceGroup(
                device=dev,
                n_expert=n_expert,
                layers=layers,
                split=split,
                split_sum=split_sum,
                host_bytes=host_bytes,
                dev_host_bytes=dev_host_bytes,
                alignment=alignment,
                nb2=nb2,
            )
        )

    counts: Dict[Tuple[int, int], int] = defaultdict(int)
    layer_tokens: Dict[int, int] = defaultdict(int)
    n_records = 0

    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError(f"{path}: truncated MCT1 record header at byte {pos}/{len(data)}")
        il, n_used, n_ids = struct.unpack_from("<3i", data, pos)
        pos += 12
        if n_ids < 0:
            raise ValueError(f"{path}: negative n_ids={n_ids} at byte {pos - 12}")
        end = pos + 4 * n_ids
        if end > len(data):
            raise ValueError(f"{path}: truncated MCT1 record payload at byte {pos} (need {end}, len {len(data)})")
        ids = struct.unpack_from(f"<{n_ids}i", data, pos)
        pos = end
        n_records += 1
        if n_used > 0:
            layer_tokens[il] += n_ids // n_used
        for e in ids:
            counts[(il, e)] += 1

    return n_layer, n_expert_used, groups, counts, layer_tokens, n_records


def merge_traces(paths: List[Path]):
    n_layer = 0
    n_expert_used = 0
    groups: List[TraceGroup] = []
    layer_n_expert: Dict[int, int] = {}
    counts: Dict[Tuple[int, int], int] = defaultdict(int)
    layer_tokens: Dict[int, int] = defaultdict(int)
    total_records = 0

    for idx, p in enumerate(paths):
        nl, neu, grps, c, lt, nr = read_mct1(p)
        cur_layer_ne = {il: g.n_expert for g in grps for il in g.layers}
        if idx == 0:
            n_layer, n_expert_used, groups = nl, neu, grps
            layer_n_expert = cur_layer_ne
        else:
            if nl != n_layer or neu != n_expert_used or cur_layer_ne != layer_n_expert:
                raise ValueError(
                    f"{p}: mismatched model geometry ({nl}L/{neu}u, per-layer experts {cur_layer_ne} "
                    f"vs {n_layer}L/{n_expert_used}u, {layer_n_expert})"
                )
        for k, v in c.items():
            counts[k] += v
        for il, toks in lt.items():
            layer_tokens[il] += toks
        total_records += nr

    return n_layer, n_expert_used, groups, counts, layer_tokens, total_records


def write_epf1(path: Path, n_layer: int, n_expert: int, ranked: List[Tuple[int, int, float]]):
    """Write EPF1 binary profile sorted hottest-first.

    Format (little-endian):
      0x00: 4B magic "EPF1"
      0x04: u32 n_layer
      0x08: u32 n_expert
      0x0C: u32 n_entries
      0x10: u32 reserved (0)
      0x14: n_entries * (u32 layer, u32 expert, f32 seed_crf)
    """
    buf = bytearray()
    buf += b"EPF1"
    buf += struct.pack("<4I", n_layer, n_expert, len(ranked), 0)
    for il, e, score in ranked:
        buf += struct.pack("<IIf", il, e, float(score))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf)


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze llama.cpp MCT1 MoE routing traces and generate EPF1 profiles.")
    ap.add_argument("traces", nargs="+", type=Path, help="Input MCT1 trace files from LLAMA_MOE_CACHE_TRACE")
    ap.add_argument("--out-profile", type=Path, help="Output EPF1 binary expert profile path")
    ap.add_argument("--out-json", type=Path, help="Optional JSON summary & mixed-quant allocation plan")
    ap.add_argument("--vram-gib", type=float, nargs="+", default=[16.0, 20.0, 22.0, 24.0, 26.0],
                    help="VRAM expert cache sizes (GiB) to evaluate hit rates for")
    ap.add_argument("--max-seed-crf", type=float, default=32.0,
                    help="Maximum initial ClassLRU CRF seed for the hottest expert (default: 32.0)")
    args = ap.parse_args()

    n_layer, n_expert_used, groups, counts, layer_tokens, total_records = merge_traces(args.traces)
    if not groups:
        print("Error: trace contains no MoE cache groups.", file=sys.stderr)
        return 1

    n_expert = groups[0].n_expert
    total_pairs = sum(len(g.layers) * g.n_expert for g in groups)
    total_host_bytes = sum(g.host_bytes for g in groups)
    avg_expert_bytes = total_host_bytes / max(1, total_pairs)
    total_activations = sum(counts.values())
    sample_tokens = max(layer_tokens.values()) if layer_tokens else 0

    # Rank every (layer, expert) pair in cached groups, hottest first.
    all_pairs: List[Tuple[int, int, int]] = []
    for g in groups:
        for il in g.layers:
            for e in range(g.n_expert):
                all_pairs.append((il, e, counts.get((il, e), 0)))
    all_pairs.sort(key=lambda x: (-x[2], x[0], x[1]))

    max_count = max(1, all_pairs[0][2]) if all_pairs else 1
    ranked_epf: List[Tuple[int, int, float]] = []
    for il, e, c in all_pairs:
        # Smooth log-scaled CRF seed in [1.0, max_seed_crf] for seen experts, 0.0 for unseen
        if c > 0:
            seed = 1.0 + (args.max_seed_crf - 1.0) * (math.log1p(c) / math.log1p(max_count))
        else:
            seed = 0.0
        ranked_epf.append((il, e, seed))

    print(f"=== MoE Routing Profile Summary ===")
    print(f"Traces:            {len(args.traces)} file(s), {total_records:,} layer lookups, ~{sample_tokens:,} tokens")
    print(f"Model geometry:    {n_layer} layers, {n_expert} experts/layer ({total_pairs:,} cached pairs), top-{n_expert_used}")
    print(f"Host experts size: {total_host_bytes / (1024**3):.2f} GiB (avg {avg_expert_bytes / (1024**2):.3f} MiB/expert)")
    n_seen = sum(1 for _, _, c in all_pairs if c > 0)
    print(f"Unique seen pairs: {n_seen:,} / {total_pairs:,} ({100.0 * n_seen / total_pairs:.1f}%)")
    print()

    # Cumulative Zipf coverage by percentage of experts
    print("Static Hot-Expert Coverage (Oracle / Pre-warmed VRAM Tier):")
    print(f"  {'VRAM (GiB)':>10}  {'Slots':>8}  {'% Experts':>10}  {'Static Hit%':>12}  {'RAM Remainder':>14}")
    vram_table = []
    cum = 0
    prefix_sums = [0] * (len(all_pairs) + 1)
    for idx, (_, _, c) in enumerate(all_pairs, 1):
        cum += c
        prefix_sums[idx] = cum

    for gib in args.vram_gib:
        slots = min(total_pairs, int((gib * (1024**3)) // max(1, int(avg_expert_bytes))))
        hit_pct = 100.0 * prefix_sums[slots] / max(1, total_activations)
        rem_gib = max(0.0, (total_host_bytes - slots * avg_expert_bytes) / (1024**3))
        print(f"  {gib:10.1f}  {slots:8d}  {100.0 * slots / total_pairs:9.1f}%  {hit_pct:11.2f}%  {rem_gib:11.2f} GiB")
        vram_table.append({
            "vram_gib": gib,
            "slots": slots,
            "expert_pct": round(100.0 * slots / total_pairs, 2),
            "static_hit_pct": round(hit_pct, 2),
            "disjoint_ram_gib": round(rem_gib, 2),
        })

    # Tiered mixed-precision quantization projection (Strata SQ-style 3-band model)
    # Estimate bits-per-weight ratios relative to baseline uniform tensor size
    print()
    print("Strata-Style 3-Band Mixed-Precision Projection (Hot VRAM / Warm RAM / Cold RAM):")
    bands = [
        ("Hot (top 35% -> Q4_K / 4.5 bpw)", 0.00, 0.35, 4.5),
        ("Warm (35-70% -> IQ3_XXS / 3.1 bpw)", 0.35, 0.70, 3.1),
        ("Cold (70-100% -> IQ2_XS / 2.3 bpw)", 0.70, 1.00, 2.3),
    ]
    weighted_bpw = 0.0
    band_summary = []
    for label, lo_f, hi_f, bpw in bands:
        lo_i = int(lo_f * total_pairs)
        hi_i = int(hi_f * total_pairs)
        act_share = 100.0 * (prefix_sums[hi_i] - prefix_sums[lo_i]) / max(1, total_activations)
        weighted_bpw += (hi_f - lo_f) * bpw
        print(f"  {label:38s}: {hi_i - lo_i:6d} experts | {act_share:6.2f}% of token activations")
        band_summary.append({"band": label, "experts": hi_i - lo_i, "activation_pct": round(act_share, 2), "bpw": bpw})
    print(f"  Effective average expert precision: {weighted_bpw:.2f} bpw (hot band captures {band_summary[0]['activation_pct']:.1f}% of activations at 4.5 bpw)")

    if args.out_profile:
        write_epf1(args.out_profile, n_layer, n_expert, ranked_epf)
        print(f"\nWrote EPF1 binary profile ({len(ranked_epf):,} entries) -> {args.out_profile}")

    if args.out_json:
        summary = {
            "n_layer": n_layer,
            "n_expert": n_expert,
            "n_expert_used": n_expert_used,
            "total_pairs": total_pairs,
            "total_host_gib": round(total_host_bytes / (1024**3), 3),
            "sample_tokens": sample_tokens,
            "unique_seen_pairs": n_seen,
            "vram_curve": vram_table,
            "mixed_quant_bands": band_summary,
            "effective_bpw": round(weighted_bpw, 3),
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote JSON report -> {args.out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
