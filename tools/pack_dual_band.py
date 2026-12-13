#!/usr/bin/env python3
"""Offline Dual-Band Per-Expert Mixed-Precision GGUF Packer (STRATA-DISIRI Phase 2D).

Reads an EPF1 router-frequency profile and splits each MoE layer's 3D expert tensors
(`blk.<i>.ffn_{gate,up,down}_exps.weight`) into two pure-GGUF bands:
  - Hot band  (`blk.<i>.ffn_{gate,up,down}_exps.weight`,      ne[2] = K):
      Top-K hottest experts per layer, taken from `--hot-gguf` (e.g. Q4_K / Q5_K / Q8_0),
      intended for permanent GPU VRAM residency (zero dynamic cache sync/eviction).
  - Cold band (`blk.<i>.ffn_{gate,up,down}_exps_cold.weight`, ne[2] = N - K):
      Bottom-(N-K) cold experts per layer, taken from `--cold-gguf` (e.g. IQ2_XS / IQ3_S)
      or from `--hot-gguf` for downstream `llama-quantize --tensor-type '.*_exps_cold\\.weight=IQ2_XS'`,
      intended for CPU RAM execution (`-ot _cold=CPU`).
  - Index maps per split layer:
      * `blk.<i>.ffn_exp_perm`     (I32[N]):    original router ID -> permuted [0..N-1]
      * `blk.<i>.ffn_exp_map_hot`  (I32[1, N]): original router ID -> [0..K-1] or -1
      * `blk.<i>.ffn_exp_map_cold` (I32[1, N]): original router ID -> [0..N-K-1] or -1

Streams raw quantized expert slices directly from mmap/file descriptors with lossless
GGUF v3 KV metadata preservation (patching `split.tensors.count` when present).
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
import re
import struct
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"
GGML_TYPE_I32 = 26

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
    30: ("BF16",      1,   2),
    34: ("TQ1_0",   256,  54),
    35: ("TQ2_0",   256,  66),
    39: ("MXFP4",    32,  17),
    40: ("NVFP4",    64,  36),
    41: ("Q1_0",    128,  18),
    42: ("Q2_0",     64,  18),
    43: ("F8_E4M3",   1,   1),
}

# Fixed-size GGUF metadata value types
_FIX_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

_MOE_TENSOR_RE = re.compile(r"^blk\.(\d+)\.(ffn_(?:gate|up|down)_exps)\.weight$")


@dataclass
class TensorInfo:
    name: str
    dims: List[int]  # GGML order: ne[0], ne[1], ne[2], ...
    ggml_type: int
    rel_offset: int
    abs_offset: int
    nbytes: int
    path: Path


@dataclass
class GGUFMeta:
    path: Path
    version: int
    n_tensors: int
    n_kv: int
    alignment: int
    kv_bytes: bytearray
    kv_split_count_off: Optional[int]
    kv_split_count_type: Optional[int]
    kv_split_count_val: Optional[int]
    kv_split_tensors_off: Optional[int]
    kv_split_tensors_type: Optional[int]
    kv_split_tensors_val: Optional[int]
    n_layer_trunk: int
    n_expert: int
    tensors: List[TensorInfo]
    tensor_map: Dict[str, TensorInfo]


def _skip_kv_val(buf: bytes, pos: int, vtype: int) -> int:
    if vtype in _FIX_SIZES:
        return pos + _FIX_SIZES[vtype]
    if vtype == 8:  # string
        slen = struct.unpack_from("<Q", buf, pos)[0]
        return pos + 8 + slen
    if vtype == 9:  # array
        et, count = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        if et in _FIX_SIZES:
            return pos + count * _FIX_SIZES[et]
        for _ in range(count):
            pos = _skip_kv_val(buf, pos, et)
        return pos
    raise ValueError(f"Unsupported GGUF KV value type: {vtype}")


def parse_gguf_header(path: Path) -> GGUFMeta:
    file_size = path.stat().st_size
    # Read generous initial header chunk (grow if needed for huge vocab/metadata)
    head_len = min(file_size, 64 * 1024 * 1024)
    with path.open("rb") as f:
        buf = f.read(head_len)

    if buf[:4] != GGUF_MAGIC:
        raise ValueError(f"{path}: invalid GGUF magic")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    if version not in (2, 3):
        raise ValueError(f"{path}: unsupported GGUF version {version}")

    pos = 24
    kv_start = pos
    alignment = 32
    split_count_off = None
    split_count_type = None
    split_count_val = None
    split_tensors_off = None
    split_tensors_type = None
    split_tensors_val = None
    block_count = 0
    nextn_layers = 0
    expert_count = 0

    for _ in range(n_kv):
        klen = struct.unpack_from("<Q", buf, pos)[0]
        key = buf[pos + 8 : pos + 8 + klen].decode("utf-8")
        vtype = struct.unpack_from("<I", buf, pos + 8 + klen)[0]
        vpos = pos + 12 + klen

        if key == "general.alignment" and vtype == 4:
            alignment = struct.unpack_from("<I", buf, vpos)[0]
        elif key == "split.count":
            split_count_off = vpos - kv_start
            split_count_type = vtype
            split_count_val = struct.unpack_from("<H" if vtype == 2 else ("<Q" if vtype == 10 else "<I"), buf, vpos)[0]
        elif key == "split.tensors.count":
            split_tensors_off = vpos - kv_start
            split_tensors_type = vtype
            split_tensors_val = struct.unpack_from("<Q" if vtype == 10 else "<I", buf, vpos)[0]
        elif key.endswith(".block_count") and vtype == 4:
            block_count = struct.unpack_from("<I", buf, vpos)[0]
        elif key.endswith(".nextn_predict_layers") and vtype == 4:
            nextn_layers = struct.unpack_from("<I", buf, vpos)[0]
        elif key.endswith(".expert_count") and vtype == 4:
            expert_count = struct.unpack_from("<I", buf, vpos)[0]

        pos = _skip_kv_val(buf, vpos, vtype)

    kv_bytes = bytearray(buf[kv_start:pos])

    raw_tensors: List[Tuple[str, List[int], int, int]] = []
    for _ in range(n_tensors):
        nlen = struct.unpack_from("<Q", buf, pos)[0]
        name = buf[pos + 8 : pos + 8 + nlen].decode("utf-8")
        pos += 8 + nlen
        ndims = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        dims = list(struct.unpack_from(f"<{ndims}Q", buf, pos))
        pos += 8 * ndims
        gtype, rel_off = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        raw_tensors.append((name, dims, gtype, rel_off))

    data_start = pos + ((-pos) % alignment)

    # Compute exact byte sizes from consecutive tensor offsets (works for every GGML quant type!)
    order = sorted(range(len(raw_tensors)), key=lambda i: raw_tensors[i][3])
    nbytes_by_idx: Dict[int, int] = {}
    for oi, tidx in enumerate(order):
        cur_off = raw_tensors[tidx][3]
        if oi + 1 < len(order):
            next_off = raw_tensors[order[oi + 1]][3]
            nbytes_by_idx[tidx] = next_off - cur_off
        else:
            nbytes_by_idx[tidx] = file_size - (data_start + cur_off)

    tensors: List[TensorInfo] = []
    tmap: Dict[str, TensorInfo] = {}
    for idx, (name, dims, gtype, rel_off) in enumerate(raw_tensors):
        ti = TensorInfo(
            name=name,
            dims=dims,
            ggml_type=gtype,
            rel_offset=rel_off,
            abs_offset=data_start + rel_off,
            nbytes=nbytes_by_idx[idx],
            path=path,
        )
        tensors.append(ti)
        tmap[name] = ti

    n_layer_trunk = max(0, block_count - nextn_layers)
    return GGUFMeta(
        path=path,
        version=version,
        n_tensors=n_tensors,
        n_kv=n_kv,
        alignment=alignment,
        kv_bytes=kv_bytes,
        kv_split_count_off=split_count_off,
        kv_split_count_type=split_count_type,
        kv_split_count_val=split_count_val,
        kv_split_tensors_off=split_tensors_off,
        kv_split_tensors_type=split_tensors_type,
        kv_split_tensors_val=split_tensors_val,
        n_layer_trunk=n_layer_trunk,
        n_expert=expert_count,
        tensors=tensors,
        tensor_map=tmap,
    )


def parse_gguf_shards(paths: List[Path]) -> GGUFMeta:
    """Parse one or more GGUF shards, taking KV metadata from shard 0 and aggregating tensors."""
    base = parse_gguf_header(paths[0])
    if len(paths) == 1:
        return base
    tensors = list(base.tensors)
    tmap = dict(base.tensor_map)
    for p in paths[1:]:
        m = parse_gguf_header(p)
        for ti in m.tensors:
            if ti.name in tmap:
                raise ValueError(f"Duplicate tensor {ti.name} across shards {tmap[ti.name].path} and {p}")
            tensors.append(ti)
            tmap[ti.name] = ti
    base.tensors = tensors
    base.tensor_map = tmap
    base.n_tensors = len(tensors)
    return base


def read_epf1(path: Path) -> Tuple[int, int, Dict[int, List[int]]]:
    """Read EPF1 binary profile -> (n_layer, n_expert, per_layer_hottest_first_ids)."""
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"EPF1":
        raise ValueError(f"{path}: invalid EPF1 magic")
    n_layer, n_expert, n_entries, _reserved = struct.unpack_from("<4I", data, 4)
    expected_len = 20 + 12 * n_entries
    if len(data) != expected_len:
        raise ValueError(f"{path}: EPF1 length mismatch (got {len(data)}, expected {expected_len} for {n_entries} entries)")
    pos = 20
    per_layer_ranked: Dict[int, List[Tuple[float, int]]] = defaultdict(list)
    seen_pairs: set[Tuple[int, int]] = set()
    for _ in range(n_entries):
        il, e, seed = struct.unpack_from("<IIf", data, pos)
        pos += 12
        if il >= n_layer:
            raise ValueError(f"{path}: EPF1 layer index {il} out of range [0, {n_layer})")
        if e >= n_expert:
            raise ValueError(f"{path}: EPF1 expert index {e} out of range [0, {n_expert})")
        if (il, e) in seen_pairs:
            raise ValueError(f"{path}: duplicate EPF1 entry for (layer={il}, expert={e})")
        seen_pairs.add((il, e))
        per_layer_ranked[il].append((seed, e))

    order_by_layer: Dict[int, List[int]] = {}
    for il in range(n_layer):
        ordered = [e for _seed, e in sorted(per_layer_ranked.get(il, []), key=lambda x: (-x[0], x[1]))]
        if len(ordered) != n_expert or set(ordered) != set(range(n_expert)):
            raise ValueError(
                f"{path}: layer {il} does not contain a complete permutation of [0, {n_expert}) "
                f"(got {len(ordered)} entries)"
            )
        order_by_layer[il] = ordered
    return n_layer, n_expert, order_by_layer


def copy_range(src_f, dst_f, offset: int, nbytes: int, chunk: int = 32 * 1024 * 1024) -> int:
    src_f.seek(offset)
    rem = nbytes
    written = 0
    while rem > 0:
        buf = src_f.read(min(chunk, rem))
        if not buf:
            raise EOFError(f"Unexpected EOF at offset {offset}, remaining {rem}")
        dst_f.write(buf)
        written += len(buf)
        rem -= len(buf)
    return written


def compute_exact_tensor_nbytes(ti: TensorInfo, n_expert: int, alignment: int = 32) -> Tuple[int, int]:
    """Return (expert_nbytes, total_exact_nbytes) derived from GGML block layout and dimensions."""
    if len(ti.dims) < 3 or ti.dims[2] != n_expert:
        raise ValueError(f"{ti.name}: expected 3D expert tensor with dims[2]=={n_expert}, got {ti.dims}")
    if ti.ggml_type not in GGML_TYPES:
        raise ValueError(f"{ti.name}: unsupported GGML type {ti.ggml_type}")
    tname, bsz, tsz = GGML_TYPES[ti.ggml_type]
    ne0, ne1 = ti.dims[0], ti.dims[1]
    if bsz > 1 and ne0 % bsz != 0:
        raise ValueError(f"{ti.name}: ne[0]={ne0} is not divisible by block size {bsz} ({tname})")
    extra = 1
    for d in ti.dims[3:]:
        extra *= d
    expert_nbytes = (ne0 // bsz) * tsz * ne1 * extra
    total_exact = expert_nbytes * n_expert
    if total_exact > ti.nbytes:
        raise ValueError(f"{ti.name}: computed payload {total_exact}B exceeds offset span {ti.nbytes}B")
    pad = ti.nbytes - total_exact
    if pad >= max(alignment, 32):
        raise ValueError(f"{ti.name}: unexpected trailing padding {pad}B (span={ti.nbytes}B, exact={total_exact}B)")
    return expert_nbytes, total_exact


def _paths_alias(out_path: Path, input_paths: List[Path]) -> Optional[Path]:
    out_resolved = out_path.resolve(strict=False)
    for inp in input_paths:
        inp_resolved = inp.resolve(strict=False)
        if out_resolved == inp_resolved:
            return inp
        if out_path.exists() and inp.exists():
            try:
                if os.path.samefile(out_path, inp):
                    return inp
            except OSError:
                pass
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack a Dual-Band Per-Expert Mixed-Precision GGUF (Phase 2D)")
    ap.add_argument("--hot-gguf", type=Path, nargs="+", required=True, help="High-precision source GGUF shard(s) (hot experts + dense trunk; shard 0 supplies KV metadata)")
    ap.add_argument("--cold-gguf", type=Path, nargs="+", default=None, help="Low-precision source GGUF shard(s) for cold experts (default: same as --hot-gguf)")
    ap.add_argument("--profile", type=Path, required=True, help="EPF1 router-frequency profile")
    ap.add_argument("--hot-frac", type=float, default=0.40, help="Fraction of experts per layer kept in hot VRAM band (default: 0.40)")
    ap.add_argument("--per-layer-hot", type=Path, default=None, help="Optional JSON file mapping layer index (str) -> integer hot expert count (overrides --hot-frac for listed layers)")
    ap.add_argument("--out", type=Path, required=True, help="Output dual-band GGUF path")
    ap.add_argument("--max-layer", type=int, default=None, help="Exclusive upper layer index to split (default: trunk layers only, excludes MTP)")
    ap.add_argument("--fuse-gate-up", action="store_true", help="Interleave matching ffn_gate_exps + ffn_up_exps per expert into ffn_gate_up_exps[_cold].weight")
    ap.add_argument("--out-split-count", type=int, default=None, help="Override split.count KV in output GGUF (e.g. 2 when collapsing multi-shard hot source into shard 1 of 2)")
    ap.add_argument("--out-extra-tensors", type=int, default=None, help="Number of tensors in remaining external shard(s) when overriding split.tensors.count (e.g. 1 for external PLE shard)")
    args = ap.parse_args()

    if not (0.0 < args.hot_frac < 1.0):
        ap.error("--hot-frac must be strictly between 0 and 1")

    hot_paths: List[Path] = list(args.hot_gguf)
    cold_paths: List[Path] = list(args.cold_gguf) if args.cold_gguf else hot_paths
    aliased = _paths_alias(args.out, hot_paths + cold_paths + [args.profile])
    if aliased is not None:
        raise ValueError(f"Refusing to overwrite input path {aliased} via --out {args.out}")

    hot_meta = parse_gguf_shards(hot_paths)
    cold_meta = hot_meta if cold_paths == hot_paths else parse_gguf_shards(cold_paths)

    epf_layers, epf_experts, epf_order = read_epf1(args.profile)
    n_expert = hot_meta.n_expert or epf_experts
    if hot_meta.n_expert and epf_experts != hot_meta.n_expert:
        raise ValueError(
            f"EPF1 expert count mismatch: profile {args.profile} has {epf_experts} experts, "
            f"but GGUF {hot_paths[0]} has {hot_meta.n_expert}"
        )
    if cold_meta.n_expert and cold_meta.n_expert != n_expert:
        raise ValueError(
            f"Cold GGUF expert count mismatch: {cold_meta.n_expert} vs hot {n_expert}"
        )
    max_layer = args.max_layer if args.max_layer is not None else hot_meta.n_layer_trunk
    n_hot_default = max(1, min(n_expert - 1, int(round(n_expert * args.hot_frac))))
    per_layer_hot_overrides: Dict[int, int] = {}
    if args.per_layer_hot is not None:
        raw_map = json.loads(args.per_layer_hot.read_text())
        for k_str, v in raw_map.items():
            per_layer_hot_overrides[int(k_str)] = max(1, min(n_expert - 1, int(v)))

    n_hot_by_layer: Dict[int, int] = {
        il: per_layer_hot_overrides.get(il, n_hot_default) for il in range(max_layer)
    }

    # Verify every split MoE layer present in the GGUF is covered by EPF1
    moe_layers_present = {
        int(m.group(1))
        for ti in hot_meta.tensors
        if (m := _MOE_TENSOR_RE.match(ti.name)) and int(m.group(1)) < max_layer
    }
    missing_epf_layers = sorted(il for il in moe_layers_present if il not in epf_order)
    if missing_epf_layers:
        raise ValueError(
            f"EPF1 profile {args.profile} ({epf_layers} layers) missing required MoE layers: {missing_epf_layers}"
        )

    print(f"=== Dual-Band Per-Expert GGUF Packer ===")
    print(f"Hot source : {', '.join(p.name for p in hot_paths)} ({hot_meta.n_tensors} tensors)")
    print(f"Cold source: {', '.join(p.name for p in cold_paths)} ({cold_meta.n_tensors} tensors)")
    print(f"EPF1 profile: {args.profile.name} ({epf_layers} layers, {epf_experts} experts)")
    if per_layer_hot_overrides:
        vals = list(n_hot_by_layer.values())
        print(f"Split plan : layers [0..{max_layer - 1}] -> adaptive K_hot in [{min(vals)}..{max(vals)}] (mean {sum(vals)/len(vals):.1f}, {len(per_layer_hot_overrides)} overrides)")
    else:
        print(f"Split plan : layers [0..{max_layer - 1}] -> K={n_hot_default} hot ({100.0*n_hot_default/n_expert:.1f}%) + {n_expert - n_hot_default} cold ({100.0*(n_expert - n_hot_default)/n_expert:.1f}%)")

    # Build per-layer permutation & hot/cold index maps
    layer_hot_order: Dict[int, List[int]] = {}
    layer_cold_order: Dict[int, List[int]] = {}
    layer_maps: Dict[int, Tuple[bytes, bytes, bytes]] = {}
    for il in sorted(moe_layers_present):
        k_hot = n_hot_by_layer[il]
        order = epf_order[il]
        if len(order) != n_expert:
            raise ValueError(f"Layer {il}: EPF1 order length {len(order)} != {n_expert}")
        hot_ids = order[:k_hot]
        cold_ids = order[k_hot:]
        if len(hot_ids) != k_hot or len(cold_ids) != (n_expert - k_hot) or set(hot_ids) & set(cold_ids):
            raise ValueError(f"Layer {il}: invalid hot/cold split ({len(hot_ids)}/{len(cold_ids)} for {n_expert})")
        layer_hot_order[il] = hot_ids
        layer_cold_order[il] = cold_ids

        perm = [0] * n_expert
        map_hot = [-1] * n_expert
        map_cold = [-1] * n_expert
        for idx, orig_e in enumerate(hot_ids):
            perm[orig_e] = idx
            map_hot[orig_e] = idx
        for idx, orig_e in enumerate(cold_ids):
            perm[orig_e] = k_hot + idx
            map_cold[orig_e] = idx

        layer_maps[il] = (
            struct.pack(f"<{n_expert}i", *perm),
            struct.pack(f"<{n_expert}i", *map_hot),
            struct.pack(f"<{n_expert}i", *map_cold),
        )

    # Plan output tensor list: (name, dims, ggml_type, exact_nbytes, write_spec)
    out_plan: List[Tuple[str, List[int], int, int, tuple]] = []
    emitted_maps = set()

    hot_exp_bytes_total = 0
    cold_exp_bytes_total = 0
    dense_bytes_total = 0

    fused_hot_layers = set()
    fused_cold_layers = set()
    if args.fuse_gate_up:
        for il in range(max_layer):
            g_name = f"blk.{il}.ffn_gate_exps.weight"
            u_name = f"blk.{il}.ffn_up_exps.weight"
            if g_name in hot_meta.tensor_map and u_name in hot_meta.tensor_map:
                hg, hu = hot_meta.tensor_map[g_name], hot_meta.tensor_map[u_name]
                if hg.ggml_type == hu.ggml_type and hg.dims == hu.dims and hg.dims[2] == n_expert:
                    fused_hot_layers.add(il)
            if g_name in cold_meta.tensor_map and u_name in cold_meta.tensor_map:
                cg, cu = cold_meta.tensor_map[g_name], cold_meta.tensor_map[u_name]
                if cg.ggml_type == cu.ggml_type and cg.dims == cu.dims and cg.dims[2] == n_expert:
                    fused_cold_layers.add(il)
        print(f"Gate+Up fusion: {len(fused_hot_layers)}/{max_layer} hot layers, {len(fused_cold_layers)}/{max_layer} cold layers")

    for ti in hot_meta.tensors:
        m = _MOE_TENSOR_RE.match(ti.name)
        if m and int(m.group(1)) < max_layer:
            il = int(m.group(1))
            base = m.group(2)  # ffn_gate_exps / ffn_up_exps / ffn_down_exps
            n_hot = n_hot_by_layer[il]
            n_cold = n_expert - n_hot
            cold_ti = cold_meta.tensor_map[ti.name]
            if ti.dims != cold_ti.dims or len(ti.dims) < 3 or ti.dims[2] != n_expert:
                raise ValueError(f"Shape mismatch on {ti.name}: {ti.dims} vs {cold_ti.dims} (n_expert={n_expert})")

            # Hot band (fused gate_up or separate)
            if base == "ffn_gate_exps" and il in fused_hot_layers:
                up_ti = hot_meta.tensor_map[f"blk.{il}.ffn_up_exps.weight"]
                g_eb, _ = compute_exact_tensor_nbytes(ti, n_expert, hot_meta.alignment)
                u_eb, _ = compute_exact_tensor_nbytes(up_ti, n_expert, hot_meta.alignment)
                hot_dims = [ti.dims[0], ti.dims[1] * 2, n_hot]
                hot_nb = (g_eb + u_eb) * n_hot
                out_plan.append((f"blk.{il}.ffn_gate_up_exps.weight", hot_dims, ti.ggml_type, hot_nb,
                                 ("fuse_hot", ti, g_eb, up_ti, u_eb, layer_hot_order[il])))
                hot_exp_bytes_total += hot_nb
            elif base == "ffn_up_exps" and il in fused_hot_layers:
                pass  # already emitted as ffn_gate_up_exps.weight
            else:
                hot_eb, _ = compute_exact_tensor_nbytes(ti, n_expert, hot_meta.alignment)
                hot_dims = [ti.dims[0], ti.dims[1], n_hot]
                hot_nb = hot_eb * n_hot
                out_plan.append((ti.name, hot_dims, ti.ggml_type, hot_nb, ("slice_hot", ti, hot_eb, layer_hot_order[il])))
                hot_exp_bytes_total += hot_nb

            # Cold band (fused gate_up or separate)
            if base == "ffn_gate_exps" and il in fused_cold_layers:
                cold_up_ti = cold_meta.tensor_map[f"blk.{il}.ffn_up_exps.weight"]
                cg_eb, _ = compute_exact_tensor_nbytes(cold_ti, n_expert, cold_meta.alignment)
                cu_eb, _ = compute_exact_tensor_nbytes(cold_up_ti, n_expert, cold_meta.alignment)
                cold_dims = [cold_ti.dims[0], cold_ti.dims[1] * 2, n_cold]
                cold_nb = (cg_eb + cu_eb) * n_cold
                out_plan.append((f"blk.{il}.ffn_gate_up_exps_cold.weight", cold_dims, cold_ti.ggml_type, cold_nb,
                                 ("fuse_cold", cold_ti, cg_eb, cold_up_ti, cu_eb, layer_cold_order[il])))
                cold_exp_bytes_total += cold_nb
            elif base == "ffn_up_exps" and il in fused_cold_layers:
                pass  # already emitted as ffn_gate_up_exps_cold.weight
            else:
                cold_eb, _ = compute_exact_tensor_nbytes(cold_ti, n_expert, cold_meta.alignment)
                cold_dims = [cold_ti.dims[0], cold_ti.dims[1], n_cold]
                cold_nb = cold_eb * n_cold
                out_plan.append((f"blk.{il}.{base}_cold.weight", cold_dims, cold_ti.ggml_type, cold_nb, ("slice_cold", cold_ti, cold_eb, layer_cold_order[il])))
                cold_exp_bytes_total += cold_nb

            if il not in emitted_maps:
                emitted_maps.add(il)
                b_perm, b_hot, b_cold = layer_maps[il]
                out_plan.append((f"blk.{il}.ffn_exp_perm", [n_expert], GGML_TYPE_I32, len(b_perm), ("bytes", b_perm)))
                out_plan.append((f"blk.{il}.ffn_exp_map_hot", [1, n_expert], GGML_TYPE_I32, len(b_hot), ("bytes", b_hot)))
                out_plan.append((f"blk.{il}.ffn_exp_map_cold", [1, n_expert], GGML_TYPE_I32, len(b_cold), ("bytes", b_cold)))
        else:
            out_plan.append((ti.name, ti.dims, ti.ggml_type, ti.nbytes, ("copy_hot", ti)))
            dense_bytes_total += ti.nbytes

    # Order tensors into two contiguous file sections so llama_model_loader's unmap_fragment(0, mmap_used.first)
    # automatically munmap()s 100% of GPU-resident hot experts and dense weights after VRAM upload,
    # keeping Host VmRSS strictly disjoint (~cold experts only, <= 30 GiB on 125B) with zero madvise fragmentation:
    #   Section 0 (head): GPU-resident tensors (dense trunk, hot experts, index maps, MTP)
    #   Section 1 (tail): CPU-resident tensors (token_embd.weight, *_exps_cold.weight)
    def _is_cpu_tail(name: str) -> bool:
        return name.endswith("_exps_cold.weight") or name == "token_embd.weight"

    out_plan.sort(key=lambda item: 1 if _is_cpu_tail(item[0]) else 0)

    delta_tensors = len(out_plan) - hot_meta.n_tensors
    kv_bytes = bytearray(hot_meta.kv_bytes)
    if args.out_split_count is not None and hot_meta.kv_split_count_off is not None:
        fmt = "<H" if hot_meta.kv_split_count_type == 2 else ("<Q" if hot_meta.kv_split_count_type == 10 else "<I")
        struct.pack_into(fmt, kv_bytes, hot_meta.kv_split_count_off, args.out_split_count)
        print(f"Patched split.count: {hot_meta.kv_split_count_val} -> {args.out_split_count}")
    if hot_meta.kv_split_tensors_off is not None and hot_meta.kv_split_tensors_val is not None:
        if args.out_extra_tensors is not None:
            new_total = len(out_plan) + args.out_extra_tensors
        else:
            new_total = hot_meta.kv_split_tensors_val + delta_tensors
        fmt = "<Q" if hot_meta.kv_split_tensors_type == 10 else "<I"
        struct.pack_into(fmt, kv_bytes, hot_meta.kv_split_tensors_off, new_total)
        print(f"Patched split.tensors.count: {hot_meta.kv_split_tensors_val} -> {new_total}")

    align = hot_meta.alignment
    rel_off = 0
    ti_chunks: List[bytes] = []
    padded_plan: List[Tuple[int, tuple]] = []
    for name, dims, gtype, nbytes, spec in out_plan:
        nb = name.encode("utf-8")
        ti_chunks.append(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", gtype, rel_off))
        padded_plan.append((nbytes, spec))
        pad = (-nbytes) % align
        rel_off += nbytes + pad

    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing {len(out_plan)} tensors -> {args.out}")
    print(f"  Hot VRAM experts : {hot_exp_bytes_total / (1024**3):.2f} GiB")
    print(f"  Cold CPU experts : {cold_exp_bytes_total / (1024**3):.2f} GiB")
    print(f"  Dense + MTP      : {dense_bytes_total / (1024**3):.2f} GiB")
    print(f"  Total payload    : {rel_off / (1024**3):.2f} GiB")

    tmp_out = args.out.with_name(f".{args.out.name}.tmp.{os.getpid()}")
    try:
        with ExitStack() as stack:
            src_handles = {p: stack.enter_context(p.open("rb")) for p in dict.fromkeys(hot_paths + cold_paths)}
            f_out = stack.enter_context(tmp_out.open("wb"))
            f_out.write(GGUF_MAGIC)
            f_out.write(struct.pack("<IQQ", hot_meta.version, len(out_plan), hot_meta.n_kv))
            f_out.write(kv_bytes)
            for ch in ti_chunks:
                f_out.write(ch)
            cur_pos = f_out.tell()
            hdr_pad = (-cur_pos) % align
            if hdr_pad:
                f_out.write(b"\x00" * hdr_pad)
            data_start = f_out.tell()

            for idx, (nbytes, spec) in enumerate(padded_plan):
                t_start = f_out.tell()
                kind = spec[0]
                if kind == "copy_hot":
                    ti = spec[1]
                    copy_range(src_handles[ti.path], f_out, ti.abs_offset, nbytes)
                elif kind == "bytes":
                    f_out.write(spec[1])
                elif kind == "slice_hot":
                    ti, eb, order = spec[1], spec[2], spec[3]
                    f_src = src_handles[ti.path]
                    for orig_e in order:
                        copy_range(f_src, f_out, ti.abs_offset + orig_e * eb, eb)
                elif kind == "slice_cold":
                    ti, eb, order = spec[1], spec[2], spec[3]
                    f_src = src_handles[ti.path]
                    for orig_e in order:
                        copy_range(f_src, f_out, ti.abs_offset + orig_e * eb, eb)
                elif kind == "fuse_hot":
                    g_ti, g_eb, u_ti, u_eb, order = spec[1], spec[2], spec[3], spec[4], spec[5]
                    fg, fu = src_handles[g_ti.path], src_handles[u_ti.path]
                    for orig_e in order:
                        copy_range(fg, f_out, g_ti.abs_offset + orig_e * g_eb, g_eb)
                        copy_range(fu, f_out, u_ti.abs_offset + orig_e * u_eb, u_eb)
                elif kind == "fuse_cold":
                    g_ti, g_eb, u_ti, u_eb, order = spec[1], spec[2], spec[3], spec[4], spec[5]
                    fg, fu = src_handles[g_ti.path], src_handles[u_ti.path]
                    for orig_e in order:
                        copy_range(fg, f_out, g_ti.abs_offset + orig_e * g_eb, g_eb)
                        copy_range(fu, f_out, u_ti.abs_offset + orig_e * u_eb, u_eb)
                else:
                    raise ValueError(f"Unknown spec kind: {kind}")

                written = f_out.tell() - t_start
                if written != nbytes:
                    raise IOError(f"Tensor {out_plan[idx][0]}: wrote {written}B, planned {nbytes}B")

                pad = (-nbytes) % align
                if pad:
                    f_out.write(b"\x00" * pad)

                if (idx + 1) % 200 == 0 or idx + 1 == len(padded_plan):
                    print(f"  packed {idx + 1}/{len(padded_plan)} tensors ({f_out.tell() / (1024**3):.2f} GiB)", flush=True)

            expected_end = data_start + rel_off
            if f_out.tell() != expected_end:
                raise IOError(f"Final file size mismatch: wrote {f_out.tell()}B, planned {expected_end}B")
            f_out.flush()
            os.fsync(f_out.fileno())

        verify_meta = parse_gguf_header(tmp_out)
        if verify_meta.n_tensors != len(out_plan):
            raise IOError(f"Reopen verification failed: {verify_meta.n_tensors} tensors vs planned {len(out_plan)}")
        os.replace(tmp_out, args.out)
    except BaseException:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        raise

    print(f"Done! Wrote {args.out} ({args.out.stat().st_size / (1024**3):.2f} GiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
