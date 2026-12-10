# STRATA-DISIRI Track M Final Report

**Date:** 2026-12-10  
**Host:** DISIRI (`AMD Ryzen 9 9950X` 16c/32t dual-CCD `2×32 MiB` L3 + `AMD Radeon AI PRO R9700` `gfx1201` 32 GiB GDDR6 + 64 GiB DDR5 EXPO I + PCIe 5.0 x16)  
**Engine:** `llama.cpp` branch `strata-disiri` at commit `c3db533` (tag `strata-disiri-track-m`, 34 patches over upstream `5e01c72` / `b13119`, 4 new atomic Track M patches `0031–0034`)  
**Model:** `Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused` (125B MoE Dual-Band) + `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused`

---

## 1. Executive Summary & Track L → Track M Headline Gains

Track M paired fresh post-Track-L `rocprofv3` kernel-trace profiling across all 4 workloads (`speed-64k`, `dual-2x64k` `dmax=3/4`, `ctx-160k` @ `157K`) with four surgical HIP/llama engine commits—shattering long-context QSA decode records by **`+59.7%` at `157K` (`42.34 → 67.61 t/s`)**, **`+44.4%` at `216K` (`26.93 → 38.90 t/s`)**, **`+38.8%` at `233K` needle (`29.17 → 40.50 t/s`, PASS)**, and **`+19.5%` at `47K` (`67.02 → 80.12 t/s` `512g`, `88.07 t/s` `256g`)**, eliminating the `58.9 ms/cycle` `n=10` `hipBLAS` cliff on `dual-2x64k` (`dmax=4` `+116%`: `47.08 → 101.84 / 106.14 t/s`), lifting production `dual-2x64k` combined 2-slot decode to **`112.12 / 111.21 t/s`** (`77.4–78.1 t/s` parked 33K reuse), lifting `speed-64k` coding peak to **`96.91 t/s`** (`84.64` avg) and `eval_prod_suite.py` (6/6) to **`79.19 t/s`** (`81.46` peak), while preserving **100% bit-exact golden SHA-256 parity across all 3 regression gates** and strictly honoring `< 32,300 MiB` VRAM, `<= 37.0 GiB` Host RSS, and `0` swap across every production profile.

| Production Profile | Metric | Track L Baseline | Track M Final | Delta |
| :--- | :--- | ---: | ---: | ---: |
| **`speed-64k`** (`1×64K`, 3-slot ZC) | `eval_prod_suite` (6/6 avg / peak) | `78.13 / 80.23 t/s` | **`79.19 / 81.46 t/s`** | **`+1.06 / +1.23 t/s`** |
| **`speed-64k`** | 3-prompt raw coding avg / peak | `83.25 / 95.38 t/s` | **`84.64 / 96.91 t/s`** | **`+1.39 / +1.53 t/s`** |
| **`speed-64k`** (`512g` synth) | `962 / 7722 / 46757` decode | `87.91 / 84.41 / 67.02 t/s` | **`89.84 / 85.79 / 80.12 t/s`** | **`+1.93 / +1.38 / +13.10 t/s` (+19.5% @ 47K)** |
| **`speed-64k`** (`256g` synth) | `962 / 7722 / 46757` decode | `89.52 / 84.89 / 73.13 t/s` | **`91.45 / 86.49 / 88.07 t/s`** | **`+1.93 / +1.60 / +14.94 t/s` (+20.4% @ 47K)** |
| **`speed-64k`** (`--cache-ram 3072`) | Peak RSS / Peak VRAM / Warm TTFT | `32.72 GiB` / `32,163 MiB` / `1.79–1.87s` | **`35.36 GiB` / `32,158 MiB` / `1.75–2.34s`** | **`10–13.5×` TTFT, `0` swap** |
| **`dual-2x64k`** (`2×64K`, 3-slot ZC) | Combined 2-slot decode (`512g` / `256g`) | `109.81 / 107.66 t/s` | **`112.12 / 111.21 t/s`** | **`+2.31 / +3.55 t/s`** |
| **`dual-2x64k`** | `dmax=4` (`n=10`) combined (`512g` / `256g`) | `47.08 t/s` *(cliff)* | **`101.84 / 106.14 t/s`** | **`+54.76 t/s` (+116%)** |
| **`dual-2x64k`** | Parked 33K reuse / VRAM / RSS | `70.66 t/s` / `32,204 MiB` / `33.44 GiB` | **`77.36–78.13 t/s`** / **`32,227 MiB`** / **`33.44 GiB`** | **`+7.5 t/s` (+11%), `99.99%` ret.** |
| **`ctx-160k`** (`q8_0/q8_0`, 3-slot ZC) | `962 / 7722 / 47K / 157K` decode | `92.15 / 83.46 / 70.48 / 42.34 t/s` | **`94.11 / 85.20 / 78.45 / 67.61 t/s`** | **`+1.96 / +1.74 / +7.97 / +25.27 t/s` (+59.7% @ 157K)** |
| **`ctx-160k`** | `157K` prefill / Peak VRAM / RSS | `812.0 t/s` / `31,526 MiB` / `34.14 GiB` | **`824.2 t/s`** / **`31,525 MiB`** / **`33.34 GiB`** | **`+12.2 t/s` pp, `0` graph fails** |
| **`ctx-256k`** (`q4_0/q4_0`, 3-slot ZC) | `216K` decode / prefill / VRAM | `26.93 t/s` / `699.6 t/s` / `31,928 MiB` | **`38.90 t/s`** / **`707.5 t/s`** / **`31,928 MiB`** | **`+11.97 t/s` (+44.4%), `0 MiB` delta** |
| **`ctx-256k`** | `233K` needle recall / `eval_prod` (6/6) | PASS `29.17 t/s` (`31,994 MiB`) / `68.02 t/s` | **PASS `40.50 t/s` (`31,998 MiB`)** / **`69.03 t/s`** | **`+11.33 t/s` (+38.8%), `0` swap** |

---

## 2. Atomic Track M Engine Commits (`llama.cpp` branch `strata-disiri`, Patches `0031–0034`)

| Patch | Commit | Summary & Verified Impact |
| :--- | :--- | :--- |
| `0031` | `360e317` | **`hip: unlock RDNA4 n=9..10 MMVF/MMVQ and n<=16 mul_mat_vec_q_moe`** — Extends RDNA 4 `F32` `MMVF` to `n=9..10` (eliminating the `58.9 ms/cycle` `hipBLAS` SGEMM cliff), extends `mul_mat_vec_q_moe` up to `n<=16` via a `wide_batch` template that preserves exact `n<=8` launch bounds and assembly, and unlocks `Q8_0`/`Q6_K` `MMVQ` for `n=9..10` (preserving `q8_1_cache` hits). `test-backend-ops -b ROCm0 -o MUL_MAT,MUL_MAT_ID` **`4401/4401` PASS**; lifted `dual-2x64k` `dmax=4` from `47.08 → 101.84 / 106.14 t/s` (`+116%`, `0` HIP-Graph failures). |
| `0032` | `8f32731` | **`hip: fuse multi-token mmvq GLU, unary_bcast0_mul in-place, post-MoE add+reduce+shexp, and sibling F32 mmvf pairs`** — Four bit-exact RDNA 4 fusions cutting ~232 kernel launches/cycle: (1) fixes `unary_bcast0_mul` matching for in-place `other->data == mul->data` (`-52` launches/cycle), (2) enables multi-token `mmvq` `gate+up+swiglu` fusion for RDNA 4 `n in {4,5,8,10}` when `!use_mmq_few` (`-48` net launches/cycle), (3) extends `moe_weighted_reduction_f32` to absorb leading `ADD(hot_out, cold_out)` and trailing `ADD(moe_out, shexp_out)` in exact FP32 order (`-96` launches/cycle), and (4) adds `ggml_cuda_mul_mat_vec_f_pair` fusing sibling F32 `MUL_MAT`s sharing `src1` (GDN `ssm_beta` + `ssm_alpha`, `-36` launches/cycle, `96` blocks saturating 64 CUs). `test-backend-ops -b ROCm0 -o ADD,MUL,UNARY,GLU` **`329/329` PASS**; 100% bit-exact Gate 3 (`+1.1 t/s`). |
| `0033` | `73e8be0` | **`llama/hip: opt-in GPU in-graph greedy argmax for MTP draft (LLAMA_MTP_GPU_ARGMAX=1)`** — Fixes deterministic lowest-index tie-breaking in `argmax_f32` (`test-backend-ops -b ROCm0 -o ARGMAX` **`10/10` PASS**), appends `ggml_argmax` directly inside `graph_mtp` (`build_nextn`) when `LLAMA_MTP_GPU_ARGMAX=1` so only 4 B/row token IDs cross PCIe D2H instead of 394 KB of F32 logits + CPU top-k, and remaps shortlist IDs in `synchronize()`. Cut MTP `dur(g)` `-235 µs/cycle` (`2320.4 → 2208.9 ms`), lifted `speed-64k` to `89.46 / 85.73 t/s` with 100% bit-identical output SHAs (`f911f28a77bed22f / 562cf9cd56b61926`) and `0` HIP-Graph failures. Promoted to Track M production default. |
| `0034` | `c3db533` | **`hip: enable RDNA sparse FlashAttention tile and Q4_0 row-sparse dequant`** — Unlocks `flash_attn_tile` `use_sparse` device code on RDNA (`DKQ/DV in {128, 256}`, `fattn-tile.cuh`), enables RDNA sparse tile dispatch in `ggml_cuda_flash_attn_ext_tile_shall_use_sparse` + `ggml_cuda_get_best_fattn_kernel` for decode batches (`Q->ne[1] <= 16, n_kv >= 16384, n_kv_max <= n_kv/4`, no logit softcap, keeping prefill on WMMA `MMA_F16` and short contexts `<16K` bit-exact untouched), and adds `dequantize_block_q4_0_f16_rows_cuda` to `ggml_get_to_fp16_rows_cuda` (`convert.cu`) so BOTH `Q8_0` (`ctx-160k`/`speed-64k`) and `Q4_0` (`ctx-256k`) KV caches dequantize only the selected sparse rows. Eliminated the `30.5 ms/cycle` dense attention + dequant bottleneck at `157K` (`+59.7%` @ `157K`, `+44.4%` @ `216K`, `+38.8%` @ `233K`, `+19.5%` @ `47K`, `0 MiB` extra VRAM, `0` HIP-Graph failures, **`4489/4489` `FLASH_ATTN_EXT` PASS**). |

---

## 3. Step-by-Step Profiling, Ablations & Negative Results

### M0 — Post-Track-L `rocprofv3` Traces (`handoff_m/results/m0_rocprof_summary.txt`)
- **`speed-64k` (`29375f2`, `dmax=4+q4_0`):** `38.67 ms/cycle` (`25.84 ms` GPU active, `9.54 ms` inter-kernel gaps, `3.29 ms` sync/stall, `2,879` dispatches/cycle).
- **`dual-2x64k` `dmax=3` (`n=8`):** `53.26 ms/cycle` (`26.90 ms` GPU active, `10.17 ms` gaps, `16.19 ms` CPU cold-band stall).
- **`dual-2x64k` `dmax=4` (`n=10`):** **`130.00 ms/cycle`** — root-caused immediately to **`58.9 ms/cycle` of `hipBLAS` Tensile SGEMM** (F32 falling off `MMVF_MAX_BATCH_SIZE=8`) + `~15 ms/cycle` from `Q8_0`/`MUL_MAT_ID` falling off `MMVQ`/`mul_mat_vec_q_moe` to general `MMQ`.
- **`ctx-160k` @ `157K` (`q8_0/q8_0`, `dmax=4+q4_0`):** **`83.61 ms/cycle`** — smoking gun: `flash_attn_ext_f16<256,256,8,4,...,use_sparse=false>` took **`21.39 ms/cycle`** (`12 × 1.78 ms`) + `dequantize_block_q8_0_f16<false,false>` took **`9.15 ms/cycle`** (`24 × 381 µs`) = **`30.54 ms/cycle` (36.5% of total cycle time!)** scanning all `156,762` KV rows instead of the `2,048` QSA-selected rows because `ggml_cuda_flash_attn_ext_tile_shall_use_sparse` only checked `GGML_CUDA_CC_IS_GCN(cc)` (false on RDNA 4) and `fattn-tile.cuh` gated `use_sparse` under `#ifndef GCN`.

### M1 — `n=9..10` RDNA 4 Fast-Path Unlock
- Eliminated `~70 ms/cycle` on `dual-2x64k` `dmax=4` (`130.0 → ~60.6 ms/cycle`, `47.08 → 101.84 / 106.14 t/s`, `+116%`, `0` HIP-Graph failures).
- **Production default decision:** On `DB33-Blend50`, `dmax=3` (`n=8`, **`112.12 / 111.21 t/s`**) still beats `dmax=4` (`n=10`, `101.84 / 106.14 t/s`) on `dual-2x64k` because CPU DDR5 cold-expert bandwidth scales `+25%` (`10/8`) while speculative `mean_len` rises only `+5.8%` (`2.90 → 3.07`). `dual-2x64k` keeps `DRAFT_MAX=3` as default, while `n=10` is now cliff-free for users opting into `DRAFT_MAX=4` on 2-slot workloads.

### M2 — Deep HIP Fusions + GPU MTP Argmax
- All 4 fusions (`8f32731`) + `LLAMA_MTP_GPU_ARGMAX=1` (`73e8be0`) stacked cleanly with `0` HIP-Graph failures and 100% bit-exact output SHAs across `speed-64k`, `dual-2x64k`, and all 3 regression gates.

### M3 — Offline Non-Uniform `DB33-v2` Repack & Cold-Tail Quantization (Evaluated & Rejected)
- **M3.1 (`DB33-v2` per-layer hot trim):** Using `profiles/qwen38_125b_blend50_coding_merged8k.epf1` and M0 per-layer stall rankings, created `handoff_m/db33_v2_per_layer_hot.json` trimming 18 lowest-stall layers from `171 → 112..128` hot experts (reclaiming `2,041.7 MiB` VRAM to enable `7` full-GPU layers on `speed-64k` or `5` full-GPU layers on `dual-2x64k`) and packed `DB33-v2` via `pack_dual_band.py --per-layer-hot`.
  - **Result:** Regressed on BOTH profiles: `speed-64k` (`7` full layers) dropped to `88.22 / 84.31 / 63.36 t/s` (`pp=1111.7/1487.5/1249.0`) vs `DB33-Blend50` `89.46 / 85.73 / 67.91 t/s`; `dual-2x64k` (`5` full layers + `22:100`) dropped on `512g` to `105.99 t/s` vs `DB33-Blend50` `109.81 t/s` (`112.12 t/s` post-M2+M4).
  - **Root cause:** Marginal EPF1 routing mass in ranks `112..170` (`0.277%/expert`) is `1.68×` denser than ranks `171..511` (`0.165%/expert`), so trimming 18 layers increased net cold DDR5 traffic more than promoting 3 additional full layers saved, while shrinking the ZC prefill staging ring from 3 slots to 2 slots (`-195 t/s` prefill).
- **M3.2 (`IQ2_XS` cold-tail compression):** Zen 5 CPU `MUL_MAT_ID` microbenchmarks at `n=8` measured `IQ2_XS` (`326 µs`, `617 GFLOPS`) as `57%` slower than `Q4_0` (`210 µs`, `958 GFLOPS`) and `2.43×` slower than `Q2_K` (`134 µs`, `1.50 TFLOPS`); requantizing `IQ2_S/IQ3_XXS → Q2_K` without an imatrix risks violating the `+0.008` KLD ceiling.
- **Cleanup:** Deleted the experimental `DB33-v2` GGUF and symlink immediately; original `DB33-Blend50` untouched and `/` restored to `90 GiB` free.

### M4 — Long-Context `160K–256K` Sparse FlashAttention Acceleration
- Enabling RDNA sparse `flash_attn_tile` + `Q8_0`/`Q4_0` row-sparse FP16 dequantization (`c3db533`) delivered the single largest end-to-end speedup of Track M with **0 MiB VRAM overhead** and **0 HIP-Graph failures**:
  - `ctx-160k` (`156,762` tok): `42.34 → 67.61 t/s` (**`+59.7%`**), `31,525 MiB` VRAM.
  - `ctx-256k` (`216,016` tok, `q4_0/q4_0`): `26.93 → 38.90 t/s` (**`+44.4%`**), `31,928 MiB` VRAM (identical to Track L!).
  - `ctx-256k` (`233,337`-tok needle recall): **PASS (`STRATA-NEEDLE-152K-7391-OMEGA`)** at `40.50 t/s` (**`+38.8%`**), `671.49 pp`, `31,997.8 MiB` VRAM, `33.34 GiB` RSS, `0` swap.
  - `speed-64k` (`46,757` tok): `67.02 → 80.12 t/s` `512g` (**`+19.5%`**) and `73.13 → 88.07 t/s` `256g` (**`+20.4%`**)!
  - `dual-2x64k` (`33,645`-tok parked slot reuse): `70.66 → 77.36–78.13 t/s` (**`+11%`**)!

---

## 4. Full Verification & Deployment Audit (Step M5)

- **Unit Tests:**
  - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops`: **`14/14` PASS** (`0` failed).
  - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops test -b ROCm0 -o MUL_MAT,MUL_MAT_ID,ADD,MUL,UNARY,GLU,ARGMAX,FLASH_ATTN_EXT`: **`9229/9229` PASS**.
  - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops test -b CPU -o MUL_MAT_ID,ARGMAX`: **`1536/1536` PASS**.
- **HIP Graph Stability (`GGML_CUDA_GRAPH_DEBUG=1`):** **`0` graph failures** across `speed-64k` (`461+` reused), `ctx-160k` (`303` reused), `ctx-256k` (`116` reused), and `dual-2x64k` (`612` reused).
- **Full 3-Gate `./tools/verify_strata_disiri.sh` (`HEAD=c3db533`):**
  - Gate 1 (`Control D`): **`8d317a45e9a3dc94 / ee74d132da05bfc0` PASS** (`pp = 820.0 / 1232.6 t/s`, `tg = 72.32 / 79.57 t/s`, `RSS = 33.58 GiB` — `+4.46 / +4.32 t/s` over Track L!).
  - Gate 2 (`Control P`): **`4c7b066d18d2bcac / f89727d27fbd9e72` PASS** (`pp = 819.9 / 1386.7 t/s`, `tg = 74.21 / 77.31 t/s`, `RSS = 34.93 GiB` — `+3.64 / +4.08 t/s` over Track L!).
  - Gate 3 (`DB33-Blend50`): **`96602c52ea0bdc2e / ed16f9891ef8a678` PASS** (`pp = 1305.1 / 1585.4 t/s`, `tg = 79.37 / 76.63 t/s`, `RSS = 33.24 GiB`, `zc = 570`).
- **Live Authenticated Systemd Smoke Test (`strata-disiri-llama.service`):**
  - Deployed `LLAMA_MTP_GPU_ARGMAX=1` across `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service`, `/home/asens/.config/systemd/user/strata-disiri-llama.service`, and `scripts/switch_disiri_model.sh`.
  - `/health` → `{"status":"ok"}` (`27.9s`), authenticated `/v1/chat/completions` → `'TRACK_M_SMOKE_OK'` (`71.36 t/s`), live `VRAM = 31,977.9 MiB` (`< 32,300 MiB`), live `RSS = 30.52 GiB` (`<= 37.0 GiB`), stopped cleanly (`inactive`); `disiri-llama-server.service` untouched (`inactive`).
- **Patches & Reproducibility:** Exported all **34** patches (`0001..0034`) via `./scripts/sync_patches.sh` from `5e01c72..c3db533` and updated `scripts/setup_llama_cpp.sh`.
