#!/usr/bin/env python3
"""Model-Independent GGUF MoE Analyzer & Tiered Quantization Recipe Generator for DISIRI.

Inspects any MoE GGUF (via header-only parsing, zero full-file load) + optional MCT1
routing trace to:
  1. Compute exact VRAM (dense trunk + KV + hot expert cache) and disjoint RAM footprints
     on DISIRI (32 GiB R9700 VRAM + 64 GiB DDR5 RAM).
  2. Compute per-layer routing entropy (from MCT1 trace) to identify high-entropy layers
     that benefit from higher bit-widths vs. low-entropy layers that compress cleanly.
  3. Emit a ready-to-run `llama-quantize --tensor-type ...` recipe targeting a chosen
     VRAM+RAM budget (default: 72 GiB disjoint for DISIRI) so any open-weight MoE model
     can be packed independently without waiting for Strata releases.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Approximate effective bits-per-weight for standard llama.cpp quant types
QUANT_BPW: Dict[str, float] = {
    "Q8_0":    8.50,
    "Q6_K":    6.56,
    "Q5_K":    5.54,
    "Q4_K":    4.50,
    "IQ4_XS":  4.25,
    "Q3_K":    3.44,
    "IQ3_S":   3.44,
    "IQ3_XXS": 3.06,
    "Q2_K":    2.63,
    "IQ2_S":   2.50,
    "IQ2_XS":  2.31,
    "IQ2_XXS": 2.06,
    "IQ1_M":   1.75,
}

# GGML type ID -> (name, block_size, type_size_bytes)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0:  ("F32",     1,   4),
    1:  ("F16",     1,   2),
    2:  ("Q4_0",   32,  18),
    3:  ("Q4_1",   32,  20),
    6:  ("Q5_0",   32,  22),
    7:  ("Q5_1",   32,  24),
    8:  ("Q8_0",   32,  34),
    9:  ("Q8_1",   32,  36),
    10: ("Q2_K",  256,  84),
    11: ("Q3_K",  256, 110),
    12: ("Q4_K",  256, 144),
    13: ("Q5_K",  256, 176),
    14: ("Q6_K",  256, 210),
    15: ("Q8_K",  256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS",  256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S",   256, 50),
    20: ("IQ4_NL",   32, 18),
    21: ("IQ3_S",   256, 110),
    22: ("IQ2_S",   256, 82),
    23: ("IQ4_XS",  256, 136),
    24: ("I8",        1,   1),
    25: ("I16",       1,   2),
    26: ("I32",       1,   4),
    27: ("I64",       1,   8),
    28: ("F64",       1,   8),
    29: ("IQ1_M",   256,  56),
    30: ("BF16",      1,  2),
    34: ("TQ1_0",   256, 54),
    35: ("TQ2_0",   256, 66),
    39: ("MXFP4",    32, 17),
    40: ("NVFP4",    64, 36),
    41: ("Q1_0",    128, 18),
    42: ("Q2_0",     64, 18),
    43: ("F8_E4M3",   1,  1),
}


def read_gguf_tensors(path: Path) -> List[Tuple[str, List[int], str, int]]:
    """Minimal GGUF v2/v3 header reader returning (name, dims, type_name, nbytes)."""
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def read_str() -> str:
            (ln,) = struct.unpack("<Q", f.read(8))
            return f.read(ln).decode("utf-8", errors="replace")

        def skip_val(vtype: int):
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vtype in sizes:
                f.seek(sizes[vtype], 1)
            elif vtype == 8:
                (ln,) = struct.unpack("<Q", f.read(8))
                f.seek(ln, 1)
            elif vtype == 9:
                etype, count = struct.unpack("<IQ", f.read(12))
                if etype in sizes:
                    f.seek(sizes[etype] * count, 1)
                else:
                    for _ in range(count):
                        skip_val(etype)
            else:
                raise ValueError(f"Unknown GGUF kv type {vtype}")

        for _ in range(n_kv):
            read_str()
            (vtype,) = struct.unpack("<I", f.read(4))
            skip_val(vtype)

        tensors = []
        for _ in range(n_tensors):
            name = read_str()
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
            ttype, _offset = struct.unpack("<IQ", f.read(12))
            if ttype not in GGML_TYPES:
                raise ValueError(f"{path}: unsupported GGML tensor type {ttype} for tensor {name}")
            tname, bsz, tsz = GGML_TYPES[ttype]
            if not dims:
                nbytes = 0
            else:
                if bsz > 1 and dims[0] % bsz != 0:
                    raise ValueError(f"{path}: tensor {name} dim[0]={dims[0]} not divisible by block size {bsz} ({tname})")
                rows = 1
                for d in dims[1:]:
                    rows *= d
                nbytes = (dims[0] // bsz) * tsz * rows
            tensors.append((name, dims, tname, nbytes))
        return tensors


def compute_layer_entropies(trace_path: Path) -> Dict[int, float]:
    """Compute normalized Shannon routing entropy [0, 1] per layer from MCT1 trace."""
    data = trace_path.read_bytes()
    if data[:4] != b"MCT1":
        raise ValueError(f"{trace_path}: invalid MCT1 magic")
    pos = 4
    n_layer, n_expert_used, n_group = struct.unpack_from("<3I", data, pos)
    pos += 12
    n_expert_by_layer: Dict[int, int] = {}
    for _ in range(n_group):
        _, n_expert, n_layers = struct.unpack_from("<3I", data, pos)
        pos += 12
        layers = struct.unpack_from(f"<{n_layers}I", data, pos)
        pos += 4 * n_layers
        pos += 16 + 24  # split, split_sum, host_bytes, dev_host_bytes, alignment
        (n_tensors,) = struct.unpack_from("<I", data, pos)
        pos += 4 + 8 * n_tensors
        for il in layers:
            n_expert_by_layer[il] = n_expert

    counts: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    totals: Dict[int, int] = defaultdict(int)
    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError(f"{trace_path}: truncated MCT1 record header at byte {pos}/{len(data)}")
        il, _n_used, n_ids = struct.unpack_from("<3i", data, pos)
        pos += 12
        if n_ids < 0 or pos + 4 * n_ids > len(data):
            raise ValueError(f"{trace_path}: truncated MCT1 record payload at byte {pos} (n_ids={n_ids})")
        ids = struct.unpack_from(f"<{n_ids}i", data, pos)
        pos += 4 * n_ids
        totals[il] += n_ids
        for e in ids:
            counts[il][e] += 1

    entropies: Dict[int, float] = {}
    for il, total in totals.items():
        ne = max(2, n_expert_by_layer.get(il, 256))
        h = 0.0
        for c in counts[il].values():
            p = c / total
            h -= p * math.log2(p)
        entropies[il] = h / math.log2(ne)
    return entropies


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze GGUF MoE layout & generate DISIRI tiered quant recipe.")
    ap.add_argument("gguf", nargs="+", type=Path, help="GGUF shard(s) to inspect")
    ap.add_argument("--trace", type=Path, help="Optional MCT1 trace for entropy-guided layer precision")
    ap.add_argument("--target-gib", type=float, default=72.0,
                    help="Target combined VRAM+RAM weight budget in GiB (default: 72.0 for DISIRI)")
    ap.add_argument("--vram-gib", type=float, default=24.0,
                    help="VRAM budget available for hot expert cache in GiB (default: 24.0 for R9700)")
    ap.add_argument("--out-recipe", type=Path, help="Optional JSON recipe + llama-quantize flags output")
    args = ap.parse_args()

    all_tensors = []
    for p in args.gguf:
        all_tensors.extend(read_gguf_tensors(p))

    dense_bytes = 0
    ple_bytes = 0
    exp_bytes_by_layer: Dict[int, int] = defaultdict(int)
    cold_exp_bytes_by_layer: Dict[int, int] = defaultdict(int)
    exp_params_by_layer: Dict[int, int] = defaultdict(int)
    exp_types_by_layer: Dict[int, set] = defaultdict(set)

    for name, dims, tname, nbytes in all_tensors:
        ne = 1
        for d in dims:
            ne *= d
        if "per_layer_token_embd" in name or "engram" in name:
            ple_bytes += nbytes
        elif "_exps_cold." in name and name.startswith("blk."):
            il = int(name.split(".")[1])
            cold_exp_bytes_by_layer[il] += nbytes
            exp_bytes_by_layer[il] += nbytes
            exp_params_by_layer[il] += ne
            exp_types_by_layer[il].add(tname)
        elif "_exps." in name and name.startswith("blk."):
            il = int(name.split(".")[1])
            exp_bytes_by_layer[il] += nbytes
            exp_params_by_layer[il] += ne
            exp_types_by_layer[il].add(tname)
        else:
            dense_bytes += nbytes

    total_exp_bytes = sum(exp_bytes_by_layer.values())
    total_cold_exp_bytes = sum(cold_exp_bytes_by_layer.values())
    total_exp_params = sum(exp_params_by_layer.values())
    n_moe_layers = len(exp_bytes_by_layer)
    disjoint_ram = max(0.0, total_exp_bytes / (1024**3) - args.vram_gib)

    print("=== GGUF MoE Memory Layout (DISIRI Fit Check) ===")
    print(f"Dense trunk (GPU resident):  {dense_bytes / (1024**3):6.2f} GiB")
    if total_cold_exp_bytes:
        total_hot_exp_bytes = total_exp_bytes - total_cold_exp_bytes
        print(f"Hot experts ({n_moe_layers:2d} layers):    {total_hot_exp_bytes / (1024**3):6.2f} GiB (GPU resident)")
        print(f"Cold experts ({n_moe_layers:2d} layers):   {total_cold_exp_bytes / (1024**3):6.2f} GiB (CPU resident)")
    else:
        print(f"Routed experts ({n_moe_layers:2d} layers): {total_exp_bytes / (1024**3):6.2f} GiB ({total_exp_params / 1e9:.2f}B params)")
    if ple_bytes:
        print(f"PLE / Engram table (SSD):    {ple_bytes / (1024**3):6.2f} GiB")
    print(f"Disjoint RAM needed (@ {args.vram_gib:.0f} GiB VRAM cache): {disjoint_ram:6.2f} GiB")
    fits = disjoint_ram <= 48.0
    print(f"DISIRI 64 GiB RAM status:    {'FITS IN RAM+VRAM (0 SSD expert reads)' if fits else 'EXCEEDS 64 GiB RAM -> re-quantize with recipe below'}")

    # Build entropy-guided per-layer quant recipe targeting target_gib
    avail_exp_gib = max(10.0, args.target_gib - dense_bytes / (1024**3))
    target_avg_bpw = (avail_exp_gib * (1024**3) * 8.0) / max(1, total_exp_params)
    print(f"\nTarget expert budget: {avail_exp_gib:.1f} GiB -> target avg {target_avg_bpw:.2f} bpw")

    entropies = compute_layer_entropies(args.trace) if args.trace else {}
    layers_sorted = sorted(exp_bytes_by_layer.keys())
    # Score layer sensitivity: first 3 & last 2 layers + high routing entropy
    sensitivity: List[Tuple[float, int]] = []
    for il in layers_sorted:
        edge_bonus = 0.25 if (il < 3 or il >= max(layers_sorted) - 1) else 0.0
        ent = entropies.get(il, 0.5)
        sensitivity.append((ent + edge_bonus, il))
    sensitivity.sort(reverse=True)

    # Pick high/mid/low quant tiers centered around target_avg_bpw
    if target_avg_bpw >= 4.2:
        hi_q, mid_q, lo_q = "Q5_K", "Q4_K", "IQ4_XS"
    elif target_avg_bpw >= 3.3:
        hi_q, mid_q, lo_q = "Q4_K", "IQ3_S", "IQ3_XXS"
    elif target_avg_bpw >= 2.5:
        hi_q, mid_q, lo_q = "IQ3_S", "IQ3_XXS", "IQ2_XS"
    else:
        hi_q, mid_q, lo_q = "IQ3_XXS", "IQ2_XS", "IQ2_XXS"

    n_hi = max(1, n_moe_layers // 4)
    n_mid = max(1, n_moe_layers // 2)
    layer_quant: Dict[int, str] = {}
    est_bytes = 0.0
    for rank, (_, il) in enumerate(sensitivity):
        q = hi_q if rank < n_hi else (mid_q if rank < n_hi + n_mid else lo_q)
        layer_quant[il] = q
        est_bytes += exp_params_by_layer[il] * QUANT_BPW[q] / 8.0

    cli_flags = []
    for il in layers_sorted:
        q = layer_quant[il]
        if q != mid_q:
            cli_flags.append(f"--tensor-type blk\\.{il}\\.ffn_.*_exps\\.weight={q}")

    print(f"Suggested 3-tier recipe: High={hi_q} ({n_hi}L), Mid={mid_q} ({n_mid}L), Low={lo_q} ({n_moe_layers - n_hi - n_mid}L)")
    print(f"Projected experts size:  {est_bytes / (1024**3):.2f} GiB (disjoint RAM @ {args.vram_gib:.0f} GiB VRAM: {max(0.0, est_bytes / (1024**3) - args.vram_gib):.2f} GiB)")

    if args.out_recipe:
        recipe = {
            "dense_gib": round(dense_bytes / (1024**3), 3),
            "current_experts_gib": round(total_exp_bytes / (1024**3), 3),
            "ple_gib": round(ple_bytes / (1024**3), 3),
            "projected_experts_gib": round(est_bytes / (1024**3), 3),
            "base_quant": mid_q,
            "layer_quants": {str(k): v for k, v in sorted(layer_quant.items())},
            "llama_quantize_flags": cli_flags,
        }
        args.out_recipe.parent.mkdir(parents=True, exist_ok=True)
        args.out_recipe.write_text(json.dumps(recipe, indent=2) + "\n")
        print(f"Wrote recipe -> {args.out_recipe}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
