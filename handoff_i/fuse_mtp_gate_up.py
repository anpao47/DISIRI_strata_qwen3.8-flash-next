#!/usr/bin/env python3
"""Fuse blk.48.ffn_gate_exps.weight + blk.48.ffn_up_exps.weight -> blk.48.ffn_gate_up_exps.weight in an MTP GGUF."""
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/home/asens/Projects/STRATA/tools")
from pack_dual_band import GGUF_MAGIC, compute_exact_tensor_nbytes, copy_range, parse_gguf_header


def fuse_mtp(src: Path, dst: Path) -> None:
    meta = parse_gguf_header(src)
    g_name = "blk.48.ffn_gate_exps.weight"
    u_name = "blk.48.ffn_up_exps.weight"
    assert g_name in meta.tensor_map and u_name in meta.tensor_map
    g_ti = meta.tensor_map[g_name]
    u_ti = meta.tensor_map[u_name]
    assert g_ti.dims == u_ti.dims and g_ti.ggml_type == u_ti.ggml_type
    n_expert = g_ti.dims[2]
    g_eb, g_nb = compute_exact_tensor_nbytes(g_ti, n_expert)
    u_eb, u_nb = compute_exact_tensor_nbytes(u_ti, n_expert)

    out_plan = []
    for ti in meta.tensors:
        if ti.name == g_name:
            dims = [g_ti.dims[0], g_ti.dims[1] * 2, n_expert]
            out_plan.append(("blk.48.ffn_gate_up_exps.weight", dims, g_ti.ggml_type, g_nb + u_nb, ("fuse", g_ti, g_eb, u_ti, u_eb, n_expert)))
        elif ti.name == u_name:
            continue
        else:
            _, nb = compute_exact_tensor_nbytes(ti, 1)
            out_plan.append((ti.name, ti.dims, ti.ggml_type, nb, ("copy", ti)))

    align = meta.alignment
    rel_off = 0
    ti_chunks = []
    for name, dims, gtype, nbytes, _ in out_plan:
        nb = name.encode("utf-8")
        ti_chunks.append(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", gtype, rel_off))
        rel_off += nbytes + ((-nbytes) % align)

    with src.open("rb") as f_in, dst.open("wb") as f_out:
        f_out.write(GGUF_MAGIC)
        f_out.write(struct.pack("<IQQ", meta.version, len(out_plan), meta.n_kv))
        f_out.write(meta.kv_bytes)
        for ch in ti_chunks:
            f_out.write(ch)
        hdr_pad = (-f_out.tell()) % align
        if hdr_pad:
            f_out.write(b"\x00" * hdr_pad)
        for name, dims, gtype, nbytes, spec in out_plan:
            if spec[0] == "copy":
                ti = spec[1]
                copy_range(f_in, f_out, ti.abs_offset, nbytes)
            else:
                _, gt, geb, ut, ueb, ne = spec
                for e in range(ne):
                    copy_range(f_in, f_out, gt.abs_offset + e * geb, geb)
                    copy_range(f_in, f_out, ut.abs_offset + e * ueb, ueb)
            pad = (-nbytes) % align
            if pad:
                f_out.write(b"\x00" * pad)
    print(f"Fused {src.name} -> {dst.name} ({len(out_plan)} tensors, {dst.stat().st_size / (1024*1024):.2f} MiB)")


if __name__ == "__main__":
    fuse_mtp(Path(sys.argv[1]), Path(sys.argv[2]))
