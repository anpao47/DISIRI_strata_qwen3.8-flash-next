#!/usr/bin/env python3
"""Extract output.weight from a target GGUF, re-quantize it via llama-quantize (or slice a shortlist),
and embed it into an MTP GGUF without modifying any other MTP tensor."""
import argparse
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/home/asens/Projects/STRATA/tools")
from pack_dual_band import GGUF_MAGIC, compute_exact_tensor_nbytes, copy_range, parse_gguf_header


def write_single_tensor_gguf(src_gguf: Path, tensor_name: str, kv_src_gguf: Path, dst_gguf: Path) -> None:
    """Create a minimal 1-tensor GGUF using KV header from kv_src_gguf and tensor bytes from src_gguf."""
    src_meta = parse_gguf_header(src_gguf)
    kv_meta = parse_gguf_header(kv_src_gguf)
    assert tensor_name in src_meta.tensor_map, f"{tensor_name} not found in {src_gguf}"
    ti = src_meta.tensor_map[tensor_name]
    _, nbytes = compute_exact_tensor_nbytes(ti, 1)

    align = kv_meta.alignment
    name_b = ti.name.encode("utf-8")
    ti_chunk = (
        struct.pack("<Q", len(name_b))
        + name_b
        + struct.pack("<I", len(ti.dims))
        + struct.pack(f"<{len(ti.dims)}Q", *ti.dims)
        + struct.pack("<IQ", ti.ggml_type, 0)
    )

    with src_gguf.open("rb") as f_in, dst_gguf.open("wb") as f_out:
        f_out.write(GGUF_MAGIC)
        f_out.write(struct.pack("<IQQ", kv_meta.version, 1, kv_meta.n_kv))
        f_out.write(kv_meta.kv_bytes)
        f_out.write(ti_chunk)
        hdr_pad = (-f_out.tell()) % align
        if hdr_pad:
            f_out.write(b"\x00" * hdr_pad)
        copy_range(f_in, f_out, ti.abs_offset, nbytes)
        pad = (-nbytes) % align
        if pad:
            f_out.write(b"\x00" * pad)


def splice_tensors_into_mtp(
    mtp_src: Path,
    extra_tensors: list[tuple[str, list[int], int, bytes | tuple[Path, int, int]]],
    dst: Path,
) -> None:
    """Copy all tensors from mtp_src (replacing any with matching name) and append extra_tensors."""
    meta = parse_gguf_header(mtp_src)
    replace_names = {name for name, _, _, _ in extra_tensors}

    out_plan = []
    for ti in meta.tensors:
        if ti.name in replace_names:
            continue
        _, nb = compute_exact_tensor_nbytes(ti, 1)
        out_plan.append((ti.name, ti.dims, ti.ggml_type, nb, ("copy", mtp_src, ti.abs_offset, nb)))

    for name, dims, gtype, payload in extra_tensors:
        if isinstance(payload, bytes):
            out_plan.append((name, dims, gtype, len(payload), ("bytes", payload)))
        else:
            p_path, p_off, p_nb = payload
            out_plan.append((name, dims, gtype, p_nb, ("copy", p_path, p_off, p_nb)))

    align = meta.alignment
    rel_off = 0
    ti_chunks = []
    for name, dims, gtype, nbytes, _ in out_plan:
        nb = name.encode("utf-8")
        ti_chunks.append(
            struct.pack("<Q", len(nb))
            + nb
            + struct.pack("<I", len(dims))
            + struct.pack(f"<{len(dims)}Q", *dims)
            + struct.pack("<IQ", gtype, rel_off)
        )
        rel_off += nbytes + ((-nbytes) % align)

    with dst.open("wb") as f_out:
        f_out.write(GGUF_MAGIC)
        f_out.write(struct.pack("<IQQ", meta.version, len(out_plan), meta.n_kv))
        f_out.write(meta.kv_bytes)
        for ch in ti_chunks:
            f_out.write(ch)
        hdr_pad = (-f_out.tell()) % align
        if hdr_pad:
            f_out.write(b"\x00" * hdr_pad)
        for name, dims, gtype, nbytes, spec in out_plan:
            if spec[0] == "bytes":
                f_out.write(spec[1])
            else:
                _, p_path, p_off, p_nb = spec
                with p_path.open("rb") as f_in:
                    copy_range(f_in, f_out, p_off, p_nb)
            pad = (-nbytes) % align
            if pad:
                f_out.write(b"\x00" * pad)

    print(f"Wrote {dst} ({len(out_plan)} tensors, {dst.stat().st_size / (1024*1024):.2f} MiB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, type=Path, help="Target GGUF containing output.weight")
    ap.add_argument("--mtp", required=True, type=Path, help="Base MTP GGUF")
    ap.add_argument("--out", required=True, type=Path, help="Output MTP GGUF")
    ap.add_argument("--quant", required=True, help="Target quant type for output.weight (e.g. IQ4_XS, IQ4_NL, Q3_K, IQ3_XS, Q6_K)")
    ap.add_argument("--quantize-bin", type=Path, default=Path("/home/asens/Projects/STRATA/build-hip/bin/llama-quantize"))
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="mtp_out_") as td:
        td_path = Path(td)
        if args.quant.upper() == "Q6_K":
            t_meta = parse_gguf_header(args.target)
            ti = t_meta.tensor_map["output.weight"]
            _, nb = compute_exact_tensor_nbytes(ti, 1)
            splice_tensors_into_mtp(
                args.mtp,
                [("output.weight", ti.dims, ti.ggml_type, (args.target, ti.abs_offset, nb))],
                args.out,
            )
            return

        single_src = td_path / "output_src.gguf"
        single_dst = td_path / "output_quant.gguf"
        write_single_tensor_gguf(args.target, "output.weight", args.mtp, single_src)

        cmd = [
            str(args.quantize_bin),
            "--allow-requantize",
            "--pure",
            "--output-tensor-type",
            args.quant,
            str(single_src),
            str(single_dst),
            args.quant,
            str(args.threads),
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)

        q_meta = parse_gguf_header(single_dst)
        ti = q_meta.tensor_map["output.weight"]
        _, nb = compute_exact_tensor_nbytes(ti, 1)
        print(f"Quantized output.weight: dims={ti.dims}, ggml_type={ti.ggml_type}, size={nb / (1024*1024):.2f} MiB")

        splice_tensors_into_mtp(
            args.mtp,
            [("output.weight", ti.dims, ti.ggml_type, (single_dst, ti.abs_offset, nb))],
            args.out,
        )


if __name__ == "__main__":
    main()
