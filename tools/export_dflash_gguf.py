#!/usr/bin/env python3
"""Self-contained Qwen4Exp / Qwen3.8 DFlash PyTorch / Safetensors -> GGUF exporter & quantizer.

Converts any pretrained or cloud-trained Qwen4ExpDFlash checkpoint (.pt/.pth/.bin or .safetensors)
into a llama.cpp-compatible `dflash` GGUF (`Q8_0`, `F16`, or `F32`) using `libggml-base.so`'s native
`ggml_quantize_chunk`, with full shape/dtype/NaN/Inf validation, configurable `n_layer` (4..8),
`block_size` (8..16), `target_layers`, SWA metadata, and atomic file replacement.

Usage examples:
  # Convert a HuggingFace / PyTorch checkpoint using tokenizer metadata from an existing MTP/target GGUF:
  python3 tools/export_dflash_gguf.py \\
      --input /path/to/dflash_ckpt.safetensors \\
      --output /home/asens/Models/qwen3.8-flash-next-iq3s/MTP/dflash-custom-5L-Q8_0.gguf \\
      --tokenizer-gguf /home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf \\
      --n-layer 5 --block-size 8 --target-layers 4,14,24,34,44 --swa 4096 --quant q8_0

  # Validate an existing DFlash GGUF against the llama.cpp `dflash.cpp` contract:
  python3 tools/export_dflash_gguf.py --validate-gguf /home/asens/Models/qwen3.8-flash-next-iq3s/MTP/dflash-Qwen3.8-Flash-Next-5L-Q8_0.gguf
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8

QUANT_MAP = {
    "f32": (GGML_TYPE_F32, 0),
    "f16": (GGML_TYPE_F16, 1),
    "q8_0": (GGML_TYPE_Q8_0, 7),
}

DEFAULT_LIBGGML = Path("/home/asens/Projects/STRATA/build-hip/bin/libggml-base.so")


def _load_ggml_quantizer(lib_path: Path) -> ctypes.CDLL:
    if not lib_path.exists():
        raise FileNotFoundError(f"libggml-base.so not found at {lib_path}; pass --libggml")
    lib = ctypes.CDLL(str(lib_path))
    lib.ggml_quantize_init.argtypes = [ctypes.c_int]
    lib.ggml_quantize_init.restype = None
    lib.ggml_quantize_chunk.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ggml_row_size.restype = ctypes.c_size_t
    return lib


def quantize_tensor_ggml(arr: np.ndarray, ggml_type: int, lib: Optional[ctypes.CDLL]) -> bytes:
    """Quantize a contiguous float32 array [rows, cols] (GGUF dims=[cols, rows]) via libggml-base.so."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(f32)):
        raise ValueError("Non-finite values (NaN/Inf) encountered during tensor quantization")
    if ggml_type == GGML_TYPE_F32:
        return f32.tobytes()
    if ggml_type == GGML_TYPE_F16:
        return np.ascontiguousarray(f32, dtype=np.float16).tobytes()
    if lib is None:
        raise RuntimeError("libggml-base.so is required for quantized export")
    if f32.ndim != 2:
        raise ValueError(f"Quantized tensor must be 2D, got shape {f32.shape}")
    nrows, ncols = f32.shape
    if ncols % 32 != 0:
        raise ValueError(f"Inner dim {ncols} must be divisible by 32 for Q8_0 quantization")
    lib.ggml_quantize_init(ggml_type)
    row_bytes = int(lib.ggml_row_size(ggml_type, ncols))
    out_buf = np.empty(nrows * row_bytes, dtype=np.uint8)
    written = int(
        lib.ggml_quantize_chunk(
            ggml_type,
            f32.ctypes.data,
            out_buf.ctypes.data,
            0,
            nrows,
            ncols,
            None,
        )
    )
    if written != nrows * row_bytes:
        raise RuntimeError(f"ggml_quantize_chunk wrote {written} bytes, expected {nrows * row_bytes}")
    return out_buf.tobytes()


# --- Minimal GGUF reader (for tokenizer KV copying & validation) ---

def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="strict")


def _read_val(f, vt: int) -> Any:
    if vt == GGUF_TYPE_UINT8:
        return struct.unpack("<B", f.read(1))[0]
    if vt == GGUF_TYPE_INT8:
        return struct.unpack("<b", f.read(1))[0]
    if vt == GGUF_TYPE_UINT16:
        return struct.unpack("<H", f.read(2))[0]
    if vt == GGUF_TYPE_INT16:
        return struct.unpack("<h", f.read(2))[0]
    if vt == GGUF_TYPE_UINT32:
        return struct.unpack("<I", f.read(4))[0]
    if vt == GGUF_TYPE_INT32:
        return struct.unpack("<i", f.read(4))[0]
    if vt == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", f.read(4))[0]
    if vt == GGUF_TYPE_BOOL:
        return bool(struct.unpack("<B", f.read(1))[0])
    if vt == GGUF_TYPE_STRING:
        return _read_str(f)
    if vt == GGUF_TYPE_ARRAY:
        et, cnt = struct.unpack("<IQ", f.read(12))
        return (et, [_read_val(f, et) for _ in range(cnt)])
    if vt == GGUF_TYPE_UINT64:
        return struct.unpack("<Q", f.read(8))[0]
    if vt == GGUF_TYPE_INT64:
        return struct.unpack("<q", f.read(8))[0]
    if vt == GGUF_TYPE_FLOAT64:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unsupported GGUF metadata type {vt}")


def read_gguf_header(path: Path) -> Tuple[List[Tuple[str, int, Any]], List[Tuple[str, List[int], int, int]]]:
    kvs: List[Tuple[str, int, Any]] = []
    tensors: List[Tuple[str, List[int], int, int]] = []
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: invalid GGUF magic {magic!r}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver < 2 or ver > 3:
            raise ValueError(f"{path}: unsupported GGUF version {ver}")
        for _ in range(n_kv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            v = _read_val(f, vt)
            kvs.append((k, vt, v))
        for _ in range(n_tensors):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, ttype, off))
    return kvs, tensors


# --- GGUF writer ---

def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_val(vt: int, val: Any) -> bytes:
    if vt == GGUF_TYPE_UINT8:
        return struct.pack("<B", int(val))
    if vt == GGUF_TYPE_INT8:
        return struct.pack("<b", int(val))
    if vt == GGUF_TYPE_UINT16:
        return struct.pack("<H", int(val))
    if vt == GGUF_TYPE_INT16:
        return struct.pack("<h", int(val))
    if vt == GGUF_TYPE_UINT32:
        return struct.pack("<I", int(val))
    if vt == GGUF_TYPE_INT32:
        return struct.pack("<i", int(val))
    if vt == GGUF_TYPE_FLOAT32:
        return struct.pack("<f", float(val))
    if vt == GGUF_TYPE_BOOL:
        return struct.pack("<B", 1 if val else 0)
    if vt == GGUF_TYPE_STRING:
        return _pack_str(str(val))
    if vt == GGUF_TYPE_ARRAY:
        et, items = val
        out = [struct.pack("<IQ", et, len(items))]
        for it in items:
            out.append(_pack_val(et, it))
        return b"".join(out)
    if vt == GGUF_TYPE_UINT64:
        return struct.pack("<Q", int(val))
    if vt == GGUF_TYPE_INT64:
        return struct.pack("<q", int(val))
    if vt == GGUF_TYPE_FLOAT64:
        return struct.pack("<d", float(val))
    raise ValueError(f"Unsupported GGUF metadata type {vt}")


def write_gguf_atomic(
    out_path: Path,
    kvs: List[Tuple[str, int, Any]],
    tensors: List[Tuple[str, List[int], int, bytes]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
    for k, vt, v in kvs:
        header += _pack_str(k)
        header += struct.pack("<I", vt)
        header += _pack_val(vt, v)

    cur_off = 0
    offsets: List[int] = []
    for name, dims, ttype, blob in tensors:
        pad = (GGUF_ALIGN - (cur_off % GGUF_ALIGN)) % GGUF_ALIGN
        cur_off += pad
        offsets.append(cur_off)
        cur_off += len(blob)

    for (name, dims, ttype, _), off in zip(tensors, offsets):
        header += _pack_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", int(ttype), int(off))

    hdr_pad = (GGUF_ALIGN - (len(header) % GGUF_ALIGN)) % GGUF_ALIGN
    header += b"\x00" * hdr_pad

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header)
            pos = 0
            for (_, _, _, blob), off in zip(tensors, offsets):
                if off > pos:
                    f.write(b"\x00" * (off - pos))
                    pos = off
                f.write(blob)
                pos += len(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


# --- Checkpoint loading & name normalization ---

def _to_numpy_f32(t: Any) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return np.ascontiguousarray(t, dtype=np.float32)
    # PyTorch Tensor
    if hasattr(t, "detach"):
        return np.ascontiguousarray(t.detach().to("cpu").float().numpy(), dtype=np.float32)
    raise TypeError(f"Unsupported tensor object: {type(t)}")


def load_checkpoint_tensors(input_path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Load state_dict from .safetensors (file or directory) or PyTorch .pt/.pth/.bin."""
    cfg: Dict[str, Any] = {}
    if input_path.is_dir():
        cfg_p = input_path / "config.json"
        if cfg_p.exists():
            cfg = json.loads(cfg_p.read_text())
        st_files = sorted(input_path.glob("*.safetensors"))
        if st_files:
            from safetensors import safe_open  # type: ignore

            raw: Dict[str, np.ndarray] = {}
            for sf in st_files:
                with safe_open(str(sf), framework="numpy") as f:
                    for k in f.keys():
                        raw[k] = np.ascontiguousarray(f.get_tensor(k), dtype=np.float32)
            return raw, cfg
        pt_files = sorted(list(input_path.glob("*.pt")) + list(input_path.glob("*.bin")) + list(input_path.glob("*.pth")))
        if not pt_files:
            raise FileNotFoundError(f"No .safetensors or .pt/.bin files found in {input_path}")
        input_path = pt_files[0]

    cfg_p = input_path.parent / "config.json"
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text())

    if input_path.suffix == ".safetensors":
        from safetensors import safe_open  # type: ignore

        raw = {}
        with safe_open(str(input_path), framework="numpy") as f:
            for k in f.keys():
                raw[k] = np.ascontiguousarray(f.get_tensor(k), dtype=np.float32)
        return raw, cfg

    import torch  # type: ignore

    ckpt = torch.load(str(input_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        if "config" in ckpt and isinstance(ckpt["config"], dict):
            cfg.update(ckpt["config"])
        for key in ("state_dict", "model_state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    return {k: _to_numpy_f32(v) for k, v in ckpt.items() if hasattr(v, "shape")}, cfg


def canonicalize_key(k: str) -> str:
    """Map PyTorch/HF DFlash parameter names -> llama.cpp dflash.cpp canonical GGUF names."""
    for pfx in ("module.", "model.", "dflash.", "draft_model."):
        if k.startswith(pfx):
            k = k[len(pfx):]
    direct = {
        "fc.weight": "fc.weight",
        "hidden_norm.weight": "enc.output_norm.weight",
        "enc_output_norm.weight": "enc.output_norm.weight",
        "enc.output_norm.weight": "enc.output_norm.weight",
        "norm.weight": "output_norm.weight",
        "output_norm.weight": "output_norm.weight",
        "final_norm.weight": "output_norm.weight",
    }
    if k in direct:
        return direct[k]

    # Already canonical blk.N.*
    if k.startswith("blk."):
        return k

    # layers.N.<subkey>
    if k.startswith("layers."):
        parts = k.split(".", 2)
        if len(parts) == 3:
            idx, rest = parts[1], parts[2]
            submap = {
                "input_layernorm.weight": "attn_norm.weight",
                "attn_norm.weight": "attn_norm.weight",
                "self_attn.q_proj.weight": "attn_q.weight",
                "self_attn.k_proj.weight": "attn_k.weight",
                "self_attn.v_proj.weight": "attn_v.weight",
                "self_attn.o_proj.weight": "attn_output.weight",
                "self_attn.q_norm.weight": "attn_q_norm.weight",
                "self_attn.k_norm.weight": "attn_k_norm.weight",
                "attn.q_proj.weight": "attn_q.weight",
                "attn.k_proj.weight": "attn_k.weight",
                "attn.v_proj.weight": "attn_v.weight",
                "attn.o_proj.weight": "attn_output.weight",
                "attn.q_norm.weight": "attn_q_norm.weight",
                "attn.k_norm.weight": "attn_k_norm.weight",
                "post_attention_layernorm.weight": "ffn_norm.weight",
                "ffn_norm.weight": "ffn_norm.weight",
                "mlp.gate_proj.weight": "ffn_gate.weight",
                "mlp.up_proj.weight": "ffn_up.weight",
                "mlp.down_proj.weight": "ffn_down.weight",
            }
            if rest in submap:
                return f"blk.{idx}.{submap[rest]}"
    return k


def expected_dflash_schema(
    n_layer: int,
    n_embd: int,
    n_head: int,
    n_head_kv: int,
    head_dim: int,
    n_ff: int,
    n_target_layers: int,
) -> List[Tuple[str, Tuple[int, ...], bool]]:
    """Returns ordered list of (gguf_name, numpy_shape (out, in), is_quantizable_2d)."""
    q_dim = n_head * head_dim
    kv_dim = n_head_kv * head_dim
    schema: List[Tuple[str, Tuple[int, ...], bool]] = [
        ("fc.weight", (n_embd, n_embd * n_target_layers), True),
        ("enc.output_norm.weight", (n_embd,), False),
        ("output_norm.weight", (n_embd,), False),
    ]
    for i in range(n_layer):
        schema.extend([
            (f"blk.{i}.attn_norm.weight", (n_embd,), False),
            (f"blk.{i}.attn_q.weight", (q_dim, n_embd), True),
            (f"blk.{i}.attn_k.weight", (kv_dim, n_embd), True),
            (f"blk.{i}.attn_v.weight", (kv_dim, n_embd), True),
            (f"blk.{i}.attn_output.weight", (n_embd, q_dim), True),
            (f"blk.{i}.attn_q_norm.weight", (head_dim,), False),
            (f"blk.{i}.attn_k_norm.weight", (head_dim,), False),
            (f"blk.{i}.ffn_norm.weight", (n_embd,), False),
            (f"blk.{i}.ffn_gate.weight", (n_ff, n_embd), True),
            (f"blk.{i}.ffn_up.weight", (n_ff, n_embd), True),
            (f"blk.{i}.ffn_down.weight", (n_embd, n_ff), True),
        ])
    return schema


def validate_dflash_gguf(gguf_path: Path) -> Dict[str, Any]:
    kvs, tensors = read_gguf_header(gguf_path)
    kv_dict = {k: v for k, _, v in kvs}
    arch = kv_dict.get("general.architecture")
    if arch != "dflash":
        raise ValueError(f"Expected general.architecture='dflash', got {arch!r}")

    n_layer = int(kv_dict["dflash.block_count"])
    n_embd = int(kv_dict["dflash.embedding_length"])
    n_ff = int(kv_dict["dflash.feed_forward_length"])
    n_head = int(kv_dict["dflash.attention.head_count"])
    n_head_kv = int(kv_dict["dflash.attention.head_count_kv"])
    head_dim = int(kv_dict["dflash.attention.key_length"])
    block_size = int(kv_dict["dflash.block_size"])
    target_layers = kv_dict["dflash.target_layers"][1]
    swa = int(kv_dict.get("dflash.attention.sliding_window", 0))

    if not (1 <= n_layer <= 16):
        raise ValueError(f"Invalid dflash.block_count={n_layer}")
    if not (2 <= block_size <= 32):
        raise ValueError(f"Invalid dflash.block_size={block_size}")
    if len(target_layers) < 1:
        raise ValueError("dflash.target_layers must be non-empty")

    exp = expected_dflash_schema(n_layer, n_embd, n_head, n_head_kv, head_dim, n_ff, len(target_layers))
    got = {name: (dims, ttype) for name, dims, ttype, _ in tensors}
    missing = []
    mismatched = []
    for name, np_shape, is_2d in exp:
        if name not in got:
            missing.append(name)
            continue
        dims, ttype = got[name]
        exp_gguf_dims = list(reversed(np_shape))
        if dims != exp_gguf_dims:
            mismatched.append(f"{name}: got dims={dims}, expected {exp_gguf_dims}")
        if not is_2d and ttype != GGML_TYPE_F32:
            mismatched.append(f"{name}: 1D norm must be F32 (0), got type={ttype}")
    if missing or mismatched:
        raise ValueError(f"Schema validation failed! missing={missing[:5]} mismatched={mismatched[:5]}")

    return {
        "path": str(gguf_path),
        "size_mib": round(gguf_path.stat().st_size / (1024 * 1024), 2),
        "n_layer": n_layer,
        "n_embd": n_embd,
        "n_ff": n_ff,
        "n_head": n_head,
        "n_head_kv": n_head_kv,
        "head_dim": head_dim,
        "block_size": block_size,
        "target_layers": target_layers,
        "sliding_window": swa,
        "n_tensors": len(tensors),
        "valid": True,
    }


def export_dflash(args: argparse.Namespace) -> Dict[str, Any]:
    raw_tensors, cfg = load_checkpoint_tensors(Path(args.input))
    canon: Dict[str, np.ndarray] = {}
    for k, v in raw_tensors.items():
        ck = canonicalize_key(k)
        canon[ck] = v

    n_layer = args.n_layer or int(cfg.get("num_hidden_layers", 5))
    n_embd = args.n_embd or int(cfg.get("hidden_size", 2560))
    n_ff = args.n_ff or int(cfg.get("intermediate_size", 5120))
    n_head = args.n_head or int(cfg.get("num_attention_heads", 20))
    n_head_kv = args.n_head_kv or int(cfg.get("num_key_value_heads", 4))
    head_dim = args.head_dim or int(cfg.get("head_dim", n_embd // n_head))
    block_size = args.block_size or int(cfg.get("block_size", 8))
    context_length = args.context_length or int(cfg.get("max_position_embeddings", 262144))
    rms_eps = args.rms_eps or float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = args.rope_theta or float(cfg.get("rope_theta", 10000000.0))
    if args.target_layers:
        target_layers = [int(x.strip()) for x in args.target_layers.split(",") if x.strip()]
    elif "target_layer_ids" in cfg:
        target_layers = [int(x) for x in cfg["target_layer_ids"]]
    elif "dflash_config" in cfg and "target_layer_ids" in cfg["dflash_config"]:
        target_layers = [int(x) for x in cfg["dflash_config"]["target_layer_ids"]]
    else:
        target_layers = [4, 14, 24, 34, 44]

    if not (4 <= n_layer <= 8):
        print(f"WARNING: n_layer={n_layer} outside standard 4..8 range", file=sys.stderr)
    if not (8 <= block_size <= 16):
        print(f"WARNING: block_size={block_size} outside standard 8..16 range", file=sys.stderr)

    q_ggml_type, file_type = QUANT_MAP[args.quant.lower()]
    lib = _load_ggml_quantizer(Path(args.libggml)) if q_ggml_type == GGML_TYPE_Q8_0 else None

    schema = expected_dflash_schema(n_layer, n_embd, n_head, n_head_kv, head_dim, n_ff, len(target_layers))
    out_tensors: List[Tuple[str, List[int], int, bytes]] = []
    for name, exp_shape, is_2d in schema:
        if name not in canon:
            raise KeyError(f"Missing required tensor '{name}' in checkpoint (available sample: {sorted(canon.keys())[:10]})")
        arr = canon[name]
        if tuple(arr.shape) != exp_shape:
            raise ValueError(f"Shape mismatch for '{name}': got {tuple(arr.shape)}, expected {exp_shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in tensor '{name}'")
        ttype = q_ggml_type if is_2d else GGML_TYPE_F32
        blob = quantize_tensor_ggml(arr, ttype, lib)
        gguf_dims = list(reversed(exp_shape))
        out_tensors.append((name, gguf_dims, ttype, blob))

    # Build metadata KV list
    model_name = args.name or f"Qwen3.8-Flash-Next-DFlash-{n_layer}L-{args.quant.upper()}"
    kvs: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, "dflash"),
        ("general.name", GGUF_TYPE_STRING, model_name),
        ("general.file_type", GGUF_TYPE_UINT32, file_type),
        ("dflash.block_count", GGUF_TYPE_UINT32, n_layer),
        ("dflash.context_length", GGUF_TYPE_UINT32, context_length),
        ("dflash.embedding_length", GGUF_TYPE_UINT32, n_embd),
        ("dflash.feed_forward_length", GGUF_TYPE_UINT32, n_ff),
        ("dflash.attention.head_count", GGUF_TYPE_UINT32, n_head),
        ("dflash.attention.head_count_kv", GGUF_TYPE_UINT32, n_head_kv),
        ("dflash.attention.key_length", GGUF_TYPE_UINT32, head_dim),
        ("dflash.attention.value_length", GGUF_TYPE_UINT32, head_dim),
        ("dflash.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, rms_eps),
        ("dflash.rope.dimension_count", GGUF_TYPE_UINT32, head_dim),
        ("dflash.rope.freq_base", GGUF_TYPE_FLOAT32, rope_theta),
        ("dflash.block_size", GGUF_TYPE_UINT32, block_size),
        ("dflash.target_layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, target_layers)),
    ]
    if args.swa > 0:
        kvs.append(("dflash.attention.sliding_window", GGUF_TYPE_UINT32, args.swa))
        kvs.append(("dflash.attention.sliding_window_pattern", GGUF_TYPE_ARRAY, (GGUF_TYPE_BOOL, [True] * n_layer)))

    # Copy tokenizer.* metadata from reference GGUF
    ref_kvs, _ = read_gguf_header(Path(args.tokenizer_gguf))
    tok_count = 0
    for k, vt, v in ref_kvs:
        if k.startswith("tokenizer."):
            kvs.append((k, vt, v))
            tok_count += 1
    if tok_count == 0:
        raise ValueError(f"No tokenizer.* metadata found in --tokenizer-gguf {args.tokenizer_gguf}")

    out_path = Path(args.output)
    write_gguf_atomic(out_path, kvs, out_tensors)
    return validate_dflash_gguf(out_path)


def run_self_test(libggml: Path, tokenizer_gguf: Path) -> Dict[str, Any]:
    """Synthetic tiny-model roundtrip self-test for Q8_0 quantization & GGUF schema."""
    lib = _load_ggml_quantizer(libggml)
    rng = np.random.default_rng(42)
    n_layer, n_embd, n_head, n_head_kv, head_dim, n_ff = 4, 64, 4, 2, 16, 128
    target_layers = [4, 14, 24, 34]
    schema = expected_dflash_schema(n_layer, n_embd, n_head, n_head_kv, head_dim, n_ff, len(target_layers))
    out_tensors = []
    for name, shape, is_2d in schema:
        arr = rng.standard_normal(shape).astype(np.float32) * 0.02
        ttype = GGML_TYPE_Q8_0 if is_2d else GGML_TYPE_F32
        blob = quantize_tensor_ggml(arr, ttype, lib)
        out_tensors.append((name, list(reversed(shape)), ttype, blob))

    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "dflash"),
        ("general.name", GGUF_TYPE_STRING, "DFlash-SelfTest-4L-Q8_0"),
        ("general.file_type", GGUF_TYPE_UINT32, 7),
        ("dflash.block_count", GGUF_TYPE_UINT32, n_layer),
        ("dflash.context_length", GGUF_TYPE_UINT32, 65536),
        ("dflash.embedding_length", GGUF_TYPE_UINT32, n_embd),
        ("dflash.feed_forward_length", GGUF_TYPE_UINT32, n_ff),
        ("dflash.attention.head_count", GGUF_TYPE_UINT32, n_head),
        ("dflash.attention.head_count_kv", GGUF_TYPE_UINT32, n_head_kv),
        ("dflash.attention.key_length", GGUF_TYPE_UINT32, head_dim),
        ("dflash.attention.value_length", GGUF_TYPE_UINT32, head_dim),
        ("dflash.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
        ("dflash.rope.dimension_count", GGUF_TYPE_UINT32, head_dim),
        ("dflash.rope.freq_base", GGUF_TYPE_FLOAT32, 10000000.0),
        ("dflash.block_size", GGUF_TYPE_UINT32, 16),
        ("dflash.target_layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, target_layers)),
        ("dflash.attention.sliding_window", GGUF_TYPE_UINT32, 4096),
        ("dflash.attention.sliding_window_pattern", GGUF_TYPE_ARRAY, (GGUF_TYPE_BOOL, [True] * n_layer)),
    ]
    if tokenizer_gguf.exists():
        ref_kvs, _ = read_gguf_header(tokenizer_gguf)
        for k, vt, v in ref_kvs:
            if k.startswith("tokenizer.") and not k.startswith("tokenizer.ggml.tokens") and not k.startswith("tokenizer.ggml.merges"):
                kvs.append((k, vt, v))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "selftest_dflash.gguf"
        write_gguf_atomic(p, kvs, out_tensors)
        return validate_dflash_gguf(p)


def main() -> int:
    ap = argparse.ArgumentParser(description="Export pretrained/cloud Qwen4ExpDFlash checkpoint to llama.cpp GGUF.")
    ap.add_argument("--input", type=str, help="Input PyTorch (.pt/.pth/.bin), .safetensors file, or checkpoint directory")
    ap.add_argument("--output", type=str, help="Output .gguf path (written atomically)")
    ap.add_argument("--tokenizer-gguf", type=str, default="/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf")
    ap.add_argument("--libggml", type=str, default=str(DEFAULT_LIBGGML))
    ap.add_argument("--quant", type=str, default="q8_0", choices=["q8_0", "f16", "f32"])
    ap.add_argument("--name", type=str, default="")
    ap.add_argument("--n-layer", type=int, default=0, help="Number of DFlash layers (4..8; default from config or 5)")
    ap.add_argument("--n-embd", type=int, default=0, help="Embedding dimension (default 2560)")
    ap.add_argument("--n-ff", type=int, default=0, help="MLP intermediate dimension (default 5120)")
    ap.add_argument("--n-head", type=int, default=0, help="Query head count (default 20)")
    ap.add_argument("--n-head-kv", type=int, default=0, help="KV head count (default 4)")
    ap.add_argument("--head-dim", type=int, default=0, help="Attention head dim (default 128)")
    ap.add_argument("--block-size", type=int, default=0, help="Diffusion block size (8..16; default 8)")
    ap.add_argument("--target-layers", type=str, default="", help="Comma-separated target layer IDs (e.g. 4,14,24,34,44)")
    ap.add_argument("--swa", type=int, default=4096, help="Sliding window size (0 to disable SWA)")
    ap.add_argument("--context-length", type=int, default=262144)
    ap.add_argument("--rms-eps", type=float, default=1e-6)
    ap.add_argument("--rope-theta", type=float, default=10000000.0)
    ap.add_argument("--validate-gguf", type=str, default="", help="Validate an existing DFlash GGUF and exit")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic Q8_0 GGUF roundtrip self-test")
    args = ap.parse_args()

    if args.validate_gguf:
        info = validate_dflash_gguf(Path(args.validate_gguf))
        print(json.dumps(info, indent=2))
        return 0
    if args.self_test:
        info = run_self_test(Path(args.libggml), Path(args.tokenizer_gguf))
        print(json.dumps({"self_test": "PASS", **info}, indent=2))
        return 0
    if not args.input or not args.output:
        ap.error("--input and --output are required unless --validate-gguf or --self-test is specified")

    info = export_dflash(args)
    print(json.dumps({"exported": True, **info}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
