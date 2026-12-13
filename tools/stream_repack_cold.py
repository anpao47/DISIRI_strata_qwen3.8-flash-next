#!/usr/bin/env python3
"""Disk-Safe Shard-Streaming Cold-Band Repacker (STRATA-DISIRI Track O3).

Streams clean Q8_0 expert slices directly from HuggingFace GGUF shards via HTTP Range
requests (ZERO full-shard temp files on disk, < 1.5 GiB peak RAM, enforcing >= 25 GiB
free space on target filesystem at all times) and quantizes ONLY targeted cold-band
`blk.<i>.ffn_gate_up_exps_cold.weight` tensors directly from clean Q8_0 -> F32 ->
imatrix-guided Q2_K (via compiled libggml-base.so `ggml_quantize_chunk`).

All dense/attention/router tensors, hot GPU experts, `ffn_down_exps_cold`, index maps,
and non-targeted layers are copied verbatim from `--base-gguf`, which is opened strictly
read-only and NEVER modified.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import io
import os
import shutil
import struct
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_dual_band as pdb

GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23

TYPE_BY_NAME = {
    "Q2_K": GGML_TYPE_Q2_K,
    "IQ2_S": GGML_TYPE_IQ2_S,
    "IQ3_XXS": GGML_TYPE_IQ3_XXS,
    "IQ3_S": GGML_TYPE_IQ3_S,
    "IQ4_XS": GGML_TYPE_IQ4_XS,
}
NAME_BY_TYPE = {v: k for k, v in TYPE_BY_NAME.items()}

QK8_0 = 32
Q8_0_BLOCK_BYTES = 34  # 2B f16 scale + 32B int8 qs
QK_K = 256
Q2_K_BLOCK_BYTES = 84  # sizeof(block_q2_K)

DEFAULT_HF_BASE = "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/Q8_0"
DEFAULT_Q8_SHARDS = [
    "Qwen3.8-Flash-Next-Q8_0-00004-of-00006.gguf",
    "Qwen3.8-Flash-Next-Q8_0-00005-of-00006.gguf",
    "Qwen3.8-Flash-Next-Q8_0-00006-of-00006.gguf",
]


def check_free_gib(path: Path, min_free_gib: float, label: str) -> float:
    check_path = path if path.exists() else path.parent
    free_gib = shutil.disk_usage(check_path).free / (1024**3)
    if free_gib < min_free_gib:
        raise RuntimeError(
            f"Disk safety guard tripped ({label}): {free_gib:.2f} GiB free < {min_free_gib:.2f} GiB required"
        )
    return free_gib


def http_range_get(url: str, start: int, end_inclusive: int, retries: int = 5, timeout: int = 60) -> bytes:
    expected = end_inclusive - start + 1
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "STRATA-O3-StreamRepack", "Range": f"bytes={start}-{end_inclusive}"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", resp.getcode())
                if status != 206:
                    raise IOError(f"Expected HTTP 206 Partial Content, got {status}")
                cr = resp.headers.get("Content-Range", "")
                expected_prefix = f"bytes {start}-{end_inclusive}/"
                if not cr.startswith(expected_prefix):
                    raise IOError(f"Unexpected Content-Range '{cr}', expected prefix '{expected_prefix}'")
                data = resp.read(expected + 1)
            if len(data) != expected:
                raise IOError(f"Range length mismatch: got {len(data)} bytes, expected {expected}")
            return data
        except Exception as e:
            last_err = e
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"HTTP range fetch failed after {retries} retries ({url} [{start}-{end_inclusive}]): {last_err}")


def parse_remote_gguf_header(url: str, probe_bytes: int = 524288) -> Dict[str, Tuple[str, List[int], int, int]]:
    """Parse a remote GGUF header via a single HTTP Range request (<= 512 KiB).

    Returns {tensor_name: (url, dims, ggml_type, abs_data_offset)}.
    """
    hdr = http_range_get(url, 0, probe_bytes - 1)
    bio = io.BytesIO(hdr)
    magic = bio.read(4)
    if magic != b"GGUF":
        raise ValueError(f"Not a GGUF file at {url}: magic={magic!r}")
    version = struct.unpack("<I", bio.read(4))[0]
    n_tensors, n_kv = struct.unpack("<QQ", bio.read(16))

    alignment = 32

    def read_str() -> str:
        n = struct.unpack("<Q", bio.read(8))[0]
        return bio.read(n).decode("utf-8")

    def skip_val(vtype: int) -> object:
        if vtype == 8:
            return read_str()
        if vtype == 9:
            et, cnt = struct.unpack("<IQ", bio.read(12))
            for _ in range(cnt):
                skip_val(et)
            return None
        sz = pdb._FIX_SIZES[vtype]
        raw = bio.read(sz)
        if vtype == 4:
            return struct.unpack("<I", raw)[0]
        return None

    for _ in range(n_kv):
        k = read_str()
        vt = struct.unpack("<I", bio.read(4))[0]
        v = skip_val(vt)
        if k == "general.alignment" and isinstance(v, int):
            alignment = v

    entries = []
    for _ in range(n_tensors):
        name = read_str()
        nd = struct.unpack("<I", bio.read(4))[0]
        dims = list(struct.unpack(f"<{nd}Q", bio.read(8 * nd)))
        gtype, rel_off = struct.unpack("<IQ", bio.read(12))
        entries.append((name, dims, gtype, rel_off))

    pos = bio.tell()
    data_start = ((pos + alignment - 1) // alignment) * alignment
    return {name: (url, dims, gtype, data_start + rel_off) for name, dims, gtype, rel_off in entries}


def dequantize_q8_0_to_f32(raw_bytes: bytes, n_rows: int, n_cols: int) -> np.ndarray:
    """Exact vectorized Q8_0 -> F32 dequantization (matches ggml dequantize_row_q8_0)."""
    assert n_cols % QK8_0 == 0
    n_blocks = n_rows * (n_cols // QK8_0)
    expected = n_blocks * Q8_0_BLOCK_BYTES
    if len(raw_bytes) != expected:
        raise ValueError(f"Q8_0 byte mismatch: got {len(raw_bytes)}, expected {expected}")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, Q8_0_BLOCK_BYTES)
    scales = arr[:, :2].view(np.float16).astype(np.float32)  # [n_blocks, 1]
    qs = arr[:, 2:].view(np.int8).astype(np.float32)         # [n_blocks, 32]
    return (qs * scales).reshape(n_rows, n_cols)


class GGMLQuantizer:
    def __init__(self, lib_path: Path):
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        self.lib.ggml_quantize_init.restype = None
        self.lib.ggml_quantize_chunk.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.lib.ggml_quantize_init(GGML_TYPE_Q2_K)

    def quantize_q2_k(self, f32_2d: np.ndarray, imatrix_1d: Optional[np.ndarray]) -> bytes:
        assert f32_2d.dtype == np.float32 and f32_2d.flags["C_CONTIGUOUS"]
        nrows, ncols = f32_2d.shape
        assert ncols % QK_K == 0
        out_bytes = nrows * (ncols // QK_K) * Q2_K_BLOCK_BYTES
        dst = np.empty(out_bytes, dtype=np.uint8)
        src_ptr = f32_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        dst_ptr = dst.ctypes.data_as(ctypes.c_void_p)
        if imatrix_1d is not None:
            assert imatrix_1d.dtype == np.float32 and imatrix_1d.shape == (ncols,)
            im_ptr = imatrix_1d.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            im_ptr = ctypes.POINTER(ctypes.c_float)()
        written = self.lib.ggml_quantize_chunk(GGML_TYPE_Q2_K, src_ptr, dst_ptr, 0, nrows, ncols, im_ptr)
        if written != out_bytes:
            raise RuntimeError(f"ggml_quantize_chunk returned {written}, expected {out_bytes}")
        return dst.tobytes()


def load_layer_imatrix(im_path: Path, im_tmap: Dict[str, pdb.TensorInfo], layer_idx: int, n_cold: int, n_cols: int) -> np.ndarray:
    """Return [n_cold, n_cols] float32 normalized importance matrix for blk.{layer}.ffn_gate_up_exps_cold.weight."""
    prefix = f"blk.{layer_idx}.ffn_gate_up_exps_cold.weight"
    t_sum2 = im_tmap.get(prefix + ".in_sum2")
    t_cnt = im_tmap.get(prefix + ".counts")
    if t_sum2 is None or t_cnt is None:
        return np.ones((n_cold, n_cols), dtype=np.float32)

    with open(im_path, "rb") as f:
        f.seek(t_sum2.abs_offset)
        sum2 = np.frombuffer(f.read(n_cold * n_cols * 4), dtype=np.float32).reshape(n_cold, n_cols).copy()
        f.seek(t_cnt.abs_offset)
        cnts = np.frombuffer(f.read(n_cold * 4), dtype=np.float32).reshape(n_cold).copy()

    valid = cnts > 0.5
    out = np.empty_like(sum2)
    if np.any(valid):
        out[valid] = sum2[valid] / cnts[valid, None]
        layer_mean = np.mean(out[valid], axis=0)
        layer_mean = np.maximum(layer_mean, 1e-12).astype(np.float32)
        out[~valid] = layer_mean[None, :]
    else:
        out[:] = 1.0
    return np.ascontiguousarray(np.maximum(out, 1e-12), dtype=np.float32)


def fetch_and_quantize_layer(
    layer_idx: int,
    cold_orig_ids: List[int],
    gate_info: Tuple[str, List[int], int, int],
    up_info: Tuple[str, List[int], int, int],
    imatrix_2d: np.ndarray,
    quantizer: GGMLQuantizer,
    fetch_workers: int,
    quant_workers: int,
) -> Tuple[bytes, dict]:
    """Stream ONLY the 341 cold experts of layer_idx from remote Q8_0 and quantize to imatrix Q2_K."""
    g_url, g_dims, g_type, g_off = gate_info
    u_url, u_dims, u_type, u_off = up_info
    assert g_type == GGML_TYPE_Q8_0 and u_type == GGML_TYPE_Q8_0
    assert g_dims == u_dims and len(g_dims) == 3
    n_cols, n_ff, _n_exp = g_dims
    exp_q8_bytes = n_ff * (n_cols // QK8_0) * Q8_0_BLOCK_BYTES
    n_cold = len(cold_orig_ids)

    # Coalesce contiguous runs of orig_ids to cut HTTP request count while keeping zero wasted bytes
    def fetch_expert_map(url: str, base_off: int) -> Dict[int, bytes]:
        sorted_ids = sorted(cold_orig_ids)
        # Merge runs with gap <= 2 experts (saves ~3x HTTP round-trips at tiny overhead)
        runs: List[Tuple[int, int]] = []
        r0 = r1 = sorted_ids[0]
        for eid in sorted_ids[1:]:
            if eid <= r1 + 2 and (eid - r0 + 1) <= 32:
                r1 = eid
            else:
                runs.append((r0, r1))
                r0 = r1 = eid
        runs.append((r0, r1))

        out_map: Dict[int, bytes] = {}
        wanted = set(cold_orig_ids)

        def _fetch_run(run: Tuple[int, int]) -> Tuple[int, int, bytes]:
            a, b = run
            s = base_off + a * exp_q8_bytes
            e = base_off + (b + 1) * exp_q8_bytes - 1
            return a, b, http_range_get(url, s, e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=fetch_workers) as ex:
            for a, b, buf in ex.map(_fetch_run, runs):
                for eid in range(a, b + 1):
                    if eid in wanted:
                        off = (eid - a) * exp_q8_bytes
                        out_map[eid] = buf[off : off + exp_q8_bytes]
        return out_map

    t0 = time.perf_counter()
    gate_raw = fetch_expert_map(g_url, g_off)
    up_raw = fetch_expert_map(u_url, u_off)
    t_fetch = time.perf_counter() - t0

    t1 = time.perf_counter()

    def _quant_one(c_idx: int) -> bytes:
        eid = cold_orig_ids[c_idx]
        f32_gate = dequantize_q8_0_to_f32(gate_raw[eid], n_ff, n_cols)
        f32_up = dequantize_q8_0_to_f32(up_raw[eid], n_ff, n_cols)
        f32_gu = np.ascontiguousarray(np.vstack([f32_gate, f32_up]), dtype=np.float32)
        return quantizer.quantize_q2_k(f32_gu, imatrix_2d[c_idx])

    with concurrent.futures.ThreadPoolExecutor(max_workers=quant_workers) as ex:
        q_chunks = list(ex.map(_quant_one, range(n_cold)))
    t_quant = time.perf_counter() - t1

    layer_bytes = b"".join(q_chunks)
    stats = {
        "layer": layer_idx,
        "n_cold": n_cold,
        "fetch_s": round(t_fetch, 2),
        "quant_s": round(t_quant, 2),
        "out_mib": round(len(layer_bytes) / (1024**2), 2),
    }
    return layer_bytes, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Disk-safe HTTP-range cold-band imatrix Q2_K repacker")
    ap.add_argument("--base-gguf", type=Path, required=True, help="Read-only base DB33-Blend50-Fused shard-1 GGUF")
    ap.add_argument("--imatrix", type=Path, required=True, help="Calibration .imatrix GGUF")
    ap.add_argument("--libggml", type=Path, default=Path("/home/asens/Projects/STRATA/build-hip/bin/libggml-base.so"))
    ap.add_argument("--hf-base", default=DEFAULT_HF_BASE)
    ap.add_argument("--target-types", default="IQ2_S,IQ3_XXS", help="Comma-separated cold gate_up types to repack (or ALL)")
    ap.add_argument("--out-gguf", type=Path, default=None, help="Output shard-1 GGUF path (required unless --dry-run-layer)")
    ap.add_argument("--symlink-shard2", type=Path, default=None, help="Optional shard-2 target to symlink next to --out-gguf")
    ap.add_argument("--dry-run-layer", type=int, default=None, help="Unit-test 1 layer without writing output GGUF")
    ap.add_argument("--min-free-gib", type=float, default=25.0)
    ap.add_argument("--fetch-workers", type=int, default=8)
    ap.add_argument("--quant-workers", type=int, default=16)
    args = ap.parse_args()

    print(f"[O3] Parsing base GGUF header (read-only): {args.base_gguf}", flush=True)
    base_meta = pdb.parse_gguf_header(args.base_gguf)
    base_tmap = {t.name: t for t in base_meta.tensors}

    print(f"[O3] Parsing imatrix GGUF header: {args.imatrix}", flush=True)
    im_meta = pdb.parse_gguf_header(args.imatrix)
    im_tmap = {t.name: t for t in im_meta.tensors}

    print(f"[O3] Parsing remote Q8_0 GGUF headers from {args.hf_base}...", flush=True)
    remote_map: Dict[str, Tuple[str, List[int], int, int]] = {}
    for sh in DEFAULT_Q8_SHARDS:
        url = f"{args.hf_base}/{sh}"
        rm = parse_remote_gguf_header(url)
        remote_map.update(rm)
        print(f"  {sh}: {len(rm)} tensors indexed", flush=True)

    quantizer = GGMLQuantizer(args.libggml)

    def read_cold_orig_ids(layer_idx: int) -> List[int]:
        ti = base_tmap[f"blk.{layer_idx}.ffn_exp_map_cold"]
        exact_nbytes = 4
        for d in ti.dims:
            exact_nbytes *= d
        with open(args.base_gguf, "rb") as f:
            f.seek(ti.abs_offset)
            raw = f.read(exact_nbytes)
        if len(raw) != exact_nbytes:
            raise EOFError(f"Short read on {ti.name}: got {len(raw)}B, expected {exact_nbytes}B")
        arr = np.frombuffer(raw, dtype=np.int32)
        pairs = sorted((int(slot), orig) for orig, slot in enumerate(arr) if slot >= 0)
        return [orig for _, orig in pairs]

    # Dry-run 1-layer unit test
    if args.dry_run_layer is not None:
        il = args.dry_run_layer
        check_free_gib(args.base_gguf, args.min_free_gib, f"dry-run layer {il}")
        cold_ids = read_cold_orig_ids(il)
        t_cur = base_tmap[f"blk.{il}.ffn_gate_up_exps_cold.weight"]
        n_cols, n_rows, n_cold = t_cur.dims
        assert n_cold == len(cold_ids)
        im_2d = load_layer_imatrix(args.imatrix, im_tmap, il, n_cold, n_cols)
        q_bytes, st = fetch_and_quantize_layer(
            il,
            cold_ids,
            remote_map[f"blk.{il}.ffn_gate_exps.weight"],
            remote_map[f"blk.{il}.ffn_up_exps.weight"],
            im_2d,
            quantizer,
            args.fetch_workers,
            args.quant_workers,
        )
        expected_bytes = n_cold * n_rows * (n_cols // QK_K) * Q2_K_BLOCK_BYTES
        assert len(q_bytes) == expected_bytes, f"Size mismatch: {len(q_bytes)} vs {expected_bytes}"
        print(
            f"[O3 DRY-RUN PASS] layer={il} orig_type={NAME_BY_TYPE.get(t_cur.ggml_type, t_cur.ggml_type)} "
            f"-> Q2_K: {st['out_mib']} MiB (was {t_cur.nbytes/1024**2:.2f} MiB), "
            f"fetch={st['fetch_s']}s, quant={st['quant_s']}s, free={check_free_gib(args.base_gguf, args.min_free_gib, 'post-dry-run'):.2f} GiB",
            flush=True,
        )
        return 0

    if args.out_gguf is None:
        raise ValueError("--out-gguf is required unless --dry-run-layer is specified")
    aliased = pdb._paths_alias(args.out_gguf, [args.base_gguf, args.imatrix])
    if aliased is not None:
        raise ValueError(f"Refusing to overwrite input path {aliased} via --out-gguf {args.out_gguf}")

    target_set = (
        set(TYPE_BY_NAME.values())
        if args.target_types.strip().upper() == "ALL"
        else {TYPE_BY_NAME[x.strip().upper()] for x in args.target_types.split(",") if x.strip()}
    )

    repack_layers: Dict[int, pdb.TensorInfo] = {}
    for t in base_meta.tensors:
        if t.name.endswith(".ffn_gate_up_exps_cold.weight") and t.ggml_type in target_set:
            il = int(t.name.split(".")[1])
            repack_layers[il] = t

    print(
        f"[O3] Selected {len(repack_layers)} layers for clean Q8_0 -> imatrix Q2_K repack: {sorted(repack_layers)}",
        flush=True,
    )

    # Plan output GGUF layout (header + exact aligned offsets)
    alignment = base_meta.alignment
    out_tensors: List[Tuple[str, List[int], int, int, Optional[int], Optional[pdb.TensorInfo]]] = []
    cur_rel = 0
    for t in base_meta.tensors:
        if t.name.endswith(".ffn_gate_up_exps_cold.weight"):
            il = int(t.name.split(".")[1])
            if il in repack_layers:
                n_cols, n_rows, n_cold = t.dims
                nb = n_cold * n_rows * (n_cols // QK_K) * Q2_K_BLOCK_BYTES
                out_tensors.append((t.name, t.dims, GGML_TYPE_Q2_K, cur_rel, il, t))
                cur_rel = ((cur_rel + nb + alignment - 1) // alignment) * alignment
                continue
        out_tensors.append((t.name, t.dims, t.ggml_type, cur_rel, None, t))
        cur_rel = ((cur_rel + t.nbytes + alignment - 1) // alignment) * alignment

    # Build GGUF v3 header using verbatim KV bytes from base_meta
    hdr_buf = bytearray()
    hdr_buf += b"GGUF"
    hdr_buf += struct.pack("<I", base_meta.version)
    hdr_buf += struct.pack("<QQ", len(out_tensors), base_meta.n_kv)
    hdr_buf += base_meta.kv_bytes
    for name, dims, gtype, rel_off, _il, _src_t in out_tensors:
        nb_name = name.encode("utf-8")
        hdr_buf += struct.pack("<Q", len(nb_name)) + nb_name
        hdr_buf += struct.pack("<I", len(dims))
        for d in dims:
            hdr_buf += struct.pack("<Q", d)
        hdr_buf += struct.pack("<IQ", gtype, rel_off)
    pad = (-len(hdr_buf)) % alignment
    hdr_buf += b"\x00" * pad
    data_start = len(hdr_buf)
    est_total_gib = (data_start + cur_rel) / (1024**3)
    free_now = check_free_gib(args.out_gguf.parent, args.min_free_gib + est_total_gib, "pre-write estimate")
    print(
        f"[O3] Estimated output size: {est_total_gib:.2f} GiB | Free before write: {free_now:.2f} GiB | "
        f"Projected free after write: {free_now - est_total_gib:.2f} GiB (>= {args.min_free_gib:.1f} GiB)",
        flush=True,
    )

    args.out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out_gguf.with_name(f".{args.out_gguf.name}.tmp.{os.getpid()}")
    t_start = time.perf_counter()
    done_repack = 0
    try:
        with open(args.base_gguf, "rb") as f_in, open(tmp_out, "wb") as f_out:
            f_out.write(hdr_buf)
            for name, dims, gtype, rel_off, il, src_t in out_tensors:
                target_off = data_start + rel_off
                cur_pos = f_out.tell()
                if cur_pos < target_off:
                    f_out.write(b"\x00" * (target_off - cur_pos))
                if f_out.tell() != target_off:
                    raise IOError(f"{name}: offset mismatch {f_out.tell()} != {target_off}")

                if il is not None:
                    check_free_gib(tmp_out, args.min_free_gib, f"layer {il}")
                    cold_ids = read_cold_orig_ids(il)
                    n_cols, _n_rows, n_cold = dims
                    im_2d = load_layer_imatrix(args.imatrix, im_tmap, il, n_cold, n_cols)
                    q_bytes, st = fetch_and_quantize_layer(
                        il,
                        cold_ids,
                        remote_map[f"blk.{il}.ffn_gate_exps.weight"],
                        remote_map[f"blk.{il}.ffn_up_exps.weight"],
                        im_2d,
                        quantizer,
                        args.fetch_workers,
                        args.quant_workers,
                    )
                    f_out.write(q_bytes)
                    done_repack += 1
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"  [{done_repack:2d}/{len(repack_layers)}] blk.{il:2d} -> Q2_K ({st['out_mib']} MiB) "
                        f"fetch={st['fetch_s']}s quant={st['quant_s']}s elapsed={elapsed/60:.1f}m",
                        flush=True,
                    )
                else:
                    if src_t is None:
                        raise ValueError(f"Missing source tensor metadata for {name}")
                    f_in.seek(src_t.abs_offset)
                    rem = src_t.nbytes
                    while rem > 0:
                        chunk = f_in.read(min(rem, 16 * 1024 * 1024))
                        if not chunk:
                            raise IOError(f"Unexpected EOF copying {name}")
                        f_out.write(chunk)
                        rem -= len(chunk)

            f_out.flush()
            os.fsync(f_out.fileno())

        verify_meta = pdb.parse_gguf_header(tmp_out)
        if verify_meta.n_tensors != len(out_tensors):
            raise IOError(f"Reopen check failed: {verify_meta.n_tensors} != {len(out_tensors)}")
        os.replace(tmp_out, args.out_gguf)
    except BaseException:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        raise

    if args.symlink_shard2 is not None:
        s2_link = args.out_gguf.with_name(args.out_gguf.name.replace("00001-of-00002", "00002-of-00002"))
        if s2_link != args.out_gguf:
            if s2_link.is_symlink():
                s2_link.unlink()
            elif s2_link.exists():
                raise FileExistsError(f"Refusing to replace existing non-symlink file {s2_link} with symlink")
            s2_link.symlink_to(args.symlink_shard2)
            print(f"[O3] Symlinked {s2_link} -> {args.symlink_shard2}", flush=True)

    free_after = check_free_gib(args.out_gguf, args.min_free_gib, "post-write")
    print(
        f"[O3 COMPLETE] Wrote {args.out_gguf} ({args.out_gguf.stat().st_size/1024**3:.2f} GiB) in "
        f"{(time.perf_counter() - t_start)/60:.1f} min | Free disk: {free_after:.2f} GiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
