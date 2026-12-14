# STRATA-DISIRI Track Y Final Report: Bit-Exact RDNA 4 GDN / QSA / MoE Mega-Fusions (`-304.0` Dispatches/Cycle, `-19.8%` Inter-Kernel Gap, `-33..139 MiB` VRAM, 100% Bit-Exact Golden SHAs)

**Date:** 2026-12-14  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD `2×32 MiB` L3, DDR5-6000 EXPO I `74.66 GB/s` CPU / `80.81 GB/s` dual-bus IMC) · AMD Radeon AI PRO R9700 (`gfx1201`, `32,624 MiB` GDDR6 `640 GB/s`, `64 MiB` Infinity Cache, PCIe 5.0 x16 `55.26 GB/s`) · `64 GiB` DDR5 (`59.2 GiB` usable)  
**Engine Tag:** `strata-disiri-track-y` (`llama.cpp` branch `strata-disiri` @ `0ff9f9e`, **70 commits** over upstream `5e01c72` / `b13119`, exported in `patches/llama.cpp/`)  
**Project Tag:** `track-y-gdn-qsa-megafusion` (on `main`)

---

## Executive Summary

Track Y targeted the largest remaining non-cold-tail bottleneck identified in Track X's `rocprofv3` attribution — `B_kernel_launch_intergap` (`5.043–5.080 ms/c`, `15.1%` of cycle wall time across `1,725.5–1,731.7` dispatches/cycle) — through **100% bit-exact RDNA 4 GDN/QSA/MoE kernel fusions** (`0 MiB` extra VRAM — in fact saving **`33–139 MiB`** peak VRAM across all 6 profiles — `0` HIP-Graph failures, `0.0000` target weight KLD, `0.0 MiB` swap delta, Peak VRAM `< 32,300 MiB`, Host RSS `<= 37.0 GiB`, and **100% bit-exact Gate 1–3 golden SHA-256 parity**):

| Phase / Patch | Kernel Fusion / Engineering Deliverable | Dispatches Eliminated (`s64_sc1`) | Empirical Result & Verdict |
| :--- | :--- | ---: | :--- |
| **Y0** (`y0_layer_kernel_audit.txt`) | Per-kernel `rocprofv3` dispatch + `<5 µs` gap audit on Track X (`15d1474`) | Baseline `1,725.5–1,731.7/c` | Ranked 5 fusion targets totaling `-304.0` bit-exact dispatches/c |
| **Y1.1** (`80e78f7`, Patch `0068`) | `mul_mat_vec_q_moe_glu_q8_1<T>` (`16` warps/block × `2` rows/warp, 3D grid, single K-pass) fusing merged `gate_up` `MUL_MAT_ID -> VIEW -> VIEW -> SWIGLU_SPLIT` + direct `q8_1_cache` seeding (`n=2..8`) | **`-108.0/c`** (`unary_gated_op_kernel`) | **KEPT & PROMOTED** (halves `src1_q8_1` loads & F32 writes; 100% bit-exact) |
| **Y1.2** (`80e78f7` + `0ff9f9e`, Patches `0068`, `0070`) | `mul_mat_vec_q_glu_q8_1<T, nwarps_k>` dense fused `gate+up+SWIGLU` + direct `q8_1_cache` seeding on `ffn_shexp` with exact `nwarps_k=1` (`n=2..4`) / `nwarps_k=2` (`n=5..8`) K-reduction parity & `n <= 8` (`MMVQ_MAX_BATCH_SIZE`) cap | **`-48.0/c`** (`quantize_q8_1`) | **KEPT & PROMOTED** (`0 ULP` parity across `n=2..8`, preserves `n>=9` weight reuse) |
| **Y1.3** (`80e78f7`, Patch `0068`) | Hoisted `hc_inject = build_lora_mm(w_inject, xn)` in `qwen4exp.cpp` + `dsv4_hc_post_rms_norm_mul_inject_f32<1024, do_hc_post>` executing the **exact `K_SPLITS=16 × BLOCK_SIZE=64` reduction tree** directly from LDS `s_r` (both `do_hc_post=true` with race-free `prev_inject` aliasing check and `do_hc_post=false` fallback; `mmvf_splitk_cnt` `8 → 16`) | **`-96.0/c`** (100% of `mul_mat_vec_f_splitk_f32_kernel`) | **KEPT & PROMOTED** (`96/96` layers fused, `0 ULP` drift, saves `33–139 MiB` VRAM) |
| **Y2.1b** (`e3db559`, Patch `0069`) | `set_rows_concat_zero_q8_0_kernel` fusing QSA indexer `FILL(0.0f) -> CONCAT -> [RESHAPE/VIEW] -> SET_ROWS(Q8_0)` *(Y2.1a `index_k/q` `mmvf_pair` skipped cleanly after confirming both weights are `BF16` running WMMA `mul_mat_f`)* | **`-24.0/c`** (100% of QSA `fill + concat`) | **KEPT & PROMOTED** (`12/c` fused kernel replaces `36/c`, `0 ULP` drift) |
| **Y2.2a** (`e3db559`, Patch `0069`) | `fwht_cuda_sigmoid_mul_q8_1<N>` (chunked `head_dim % N == 0`, `N=64, head_dim=256`, `RESHAPE`-unwrapped) fusing QSA `attn_out` `FWHT -> SIGMOID(gate) -> MUL` + `q8_1_cache` seed | **`-12.0/c`** | **KEPT & PROMOTED** (`12/c`, `0 ULP` drift) |
| **Y2.2b & Y2.2c** (`e3db559`, Patch `0069`) | `rms_norm_mul_rope_fwht_f32<BS, N, FWHT_N, has_ff, do_set_rows>` fusing QSA `Q` (`RMS_NORM -> MUL -> ROPE -> FWHT`) and `K` (`RMS_NORM -> MUL -> ROPE -> FWHT -> SET_ROWS(Q8_0)`) with exact `BS=256/64` selection | **`-24.0/c`** (`-12` Q, `-12` K) | **KEPT & PROMOTED** (`24/c` in `0.089 ms/c`, `0 ULP` drift) |

**Combined Track Y Dispatch & Timing Impact (`speed-64k SC=1` under `rocprofv3`):**
- **Dispatches / cycle:** `1,731.7 → 1,427.7 / c` (**`-304.0 / c`, `-17.6%`**)
- **`B_kernel_launch_intergap`:** `5.043 → 4.044 ms/c` (**`-1.000 ms/c`, `-19.8%`**)
- **Non-cold-tail host bubble:** `6.985 → 5.953 ms/c` (**`-1.032 ms/c`, `-14.8%`**)
- **Wall time / cycle:** `40.289 → 38.240 ms/c` (**`-2.049 ms/c`, `-5.09%`**)
- **Decode throughput (under `rocprofv3`):** `77.02 → 81.40 t/s` (**`+4.38 t/s`, `+5.69%`**)
- **Every single profile in the 7-run 6-profile hardened matrix beat Track X** while dropping Peak VRAM by **`33–139 MiB`** (`32,024–32,125 MiB`, all `< 32,300 MiB`).

---

## 1. Steady-State `rocprofv3` Attribution (`y0`, `y1`, `y2`)

Measured over 30 steady-state cycles with `rocprofv3 --hip-runtime-trace --kernel-trace` (raw CSVs deleted immediately after aggregation):

### `speed-64k SC=1` (`n=5`)

| Metric | Track X (`15d1474`) | Post-Y1 (`80e78f7`) | Post-Y2 (`e3db559`) | Total Delta (Y2 vs X) |
| :--- | ---: | ---: | ---: | ---: |
| Decode `t/s` (under `rocprofv3`) | `77.02 t/s` | `80.20 t/s` | **`81.40 t/s`** | **`+4.38 t/s (+5.69%)`** |
| Wall time / cycle | `40.289 ms/c` | `38.685 ms/c` | **`38.240 ms/c`** | **`-2.049 ms/c (-5.09%)`** |
| GPU busy / cycle | `27.001 ms/c` | `26.803 ms/c` | **`26.617 ms/c`** | **`-0.384 ms/c (-1.42%)`** |
| GPU duty | `67.02%` | `69.29%` | **`69.60%`** | **`+2.58 pp`** |
| `B_kernel_launch_intergap` (`<5 µs`) | `5.043 ms/c` | `4.275 ms/c` | **`4.044 ms/c`** | **`-1.000 ms/c (-19.8%)`** |
| Non-cold-tail host bubble | `6.985 ms/c` | `6.233 ms/c` | **`5.953 ms/c`** | **`-1.032 ms/c (-14.8%)`** |
| Dispatches / cycle | `1,731.7 / c` | `1,487.7 / c` | **`1,427.7 / c`** | **`-304.0 / c (-17.6%)`** |
| HIP-Graph reallocs (`changed`) | `0` | `0` | **`0`** (`149` reused) | **`0`** |

### `quad-4x32k SC=1` (`n=12`)

| Metric | Track X (`15d1474`) | Post-Y1 (`80e78f7`) | Post-Y2 (`e3db559`) | Total Delta (Y2 vs X) |
| :--- | ---: | ---: | ---: | ---: |
| Decode `t/s` (under `rocprofv3`) | `160.01 t/s` | `163.49 t/s` | **`163.40 t/s`** | **`+3.39 t/s (+2.12%)`** |
| `B_kernel_launch_intergap` | `4.983 ms/c` | `4.786 ms/c` | **`4.602 ms/c`** | **`-0.381 ms/c (-7.6%)`** |
| Non-cold-tail host bubble | `7.319 ms/c` | `7.471 ms/c` | **`6.327 ms/c`** | **`-0.992 ms/c (-13.6%)`** |
| Dispatches / cycle | `1,689.9 / c` | `1,635.2 / c` | **`1,524.2 / c`** | **`-165.7 / c (-9.8%)`** |
| HIP-Graph reallocs (`changed`) | `0` | `0` | **`0`** (`119` reused) | **`0`** |

---

## 2. Key Architectural Findings & Bit-Exact Invariants

1. **16-Warp Single-K-Pass 3D Grid for RDNA 4 (`64` CUs):** The initial 1-warp 32-row serial design for Y1.1/Y1.2 starved RDNA 4's 64 CUs (`88.79 t/s` on Gate 3). Switching `mul_mat_vec_q_moe_glu_q8_1` and `mul_mat_vec_q_glu_q8_1` to `block(32, 16)` (16 warps × 2 rows/warp sharing uniform expert ID and `src1_q8_1` in L0 across a single K-pass over a 3D grid `(n_ff/32, nchannels_dst, ncols_dst)`) lifted Gate 3 directly to `96.03 t/s` (`+7.24 t/s`).
2. **Exact K-Reduction `nwarps` Parity Across All Batch Sizes (`0ff9f9e`, Patch `0070`):** Unfused RDNA 4 `mul_mat_vec_q` uses `nwarps=8` at `n=1`, `nwarps=1` at `n=2..4`, and `nwarps=2` at `n=5..8`. Gating Y1.1/Y1.2 to `2 <= n <= 8` (`MMVQ_MAX_BATCH_SIZE`) and adding `mul_mat_vec_q_glu_q8_1<T, 2>` for `n=5..8` eliminated 1-ULP tie-break token flips in `code_edit_t1` / `eval_prod_suite` (instantly jumping `code_edit_t1` `118.16 → 127.29 t/s` and `eval_prod_avg` `94.21 → 96.65 t/s`) while preserving intra-block weight reuse at `n >= 9`.
3. **Race-Free `prev_inject` In-Place Aliasing & `do_hc_post=false` Fallback (Y1.3):** `ggml_gallocr` aliases `inj->data == prev_inject->data` on 94/96 layers; explicitly validating exact same-layout in-place aliasing on `prev_inject` (race-free because `inject_dst` is written only by the `is_last` block after all 4 blocks of token `it` finish reading `post`) plus adding `do_hc_post=false` fallback (`ggml_cuda_op_rms_norm_mul_inject`) for the 18 layers with shifted `mul_node`/`res_t` overlap achieved **`96/96 = 100%` fusion** and reduced Peak VRAM by `33–139 MiB` across all 6 profiles.
4. **Chunked `FWHT_N = 64` + `RESHAPE` Unwrapping (Y2.2a/b/c):** `Qwen3.8-Flash` applies 64-element Hadamard blocks (`4` blocks per `256`-element head) wrapped in `ggml_reshape_2d` inside `llama_mul_mat_hadamard`. Unwrapping `RESHAPE`, computing 2D strides, and chunking `FWHT_N` across `head_dim` unlocked all `36/c` QSA Q/K/attn_out fusions with `0 ULP` drift.

---

## 3. Y3 Hardened 6-Profile Matrix (`handoff_y/results/y3_6profile_matrix.json`, `0ff9f9e`)

All **7 runs passed** with **`0` HIP-Graph failures**, **`0.0 MiB` swap delta**, **Peak VRAM `< 32,300 MiB`** (`-33` to `-139 MiB` lower than Track X on every profile), **Host RSS `<= 37.0 GiB`**, and **100% quality booleans PASS**:

| Profile | Key Metric (Track X `15d1474` → **Track Y `0ff9f9e`**) | Quality / Extra Metrics | Peak VRAM (`< 32,300`) | Peak RSS (`<= 37.0`) | Swap Δ / Graph Fails |
| :--- | :--- | :--- | ---: | ---: | :---: |
| **`speed-64k`** *(default)* | `95.64 / 106.70` → **`96.65 avg / 107.85 peak`** (`+1.01 / +1.15`) | **6/6 PASS**, **`127.29`** edit (`+1.07`), **`143.08`** multi-turn (`+0.81`, `cache_n=2043`) | **`32,072.3 MiB`** (`-139.1`) | `35.37 GiB` | `0.0 MiB` / `0` |
| **`speed-64k`** *(`MTP_DISTILL=s1`)* | `95.87 / 100.17` → **`96.88 avg / 102.55 peak`** (`+1.01 / +2.38`) | **6/6 PASS** | **`32,024.0 MiB`** (`-131.9`) | `35.26 GiB` | `0.0 MiB` / `0` |
| **`ctx-160k`** | `1,259.4 / 46.52` → **`1,266.7 pp / 47.07 tg`** (`+7.3 / +0.55`, `144.8K`) | **145K Needle PASS** | **`32,103.0 MiB`** (`-35.1`) | `32.55 GiB` | `0.0 MiB` / `0` |
| **`ctx-256k`** | `84.65 / 92.97` → **`85.22 avg / 93.29 peak`** (`+0.57 / +0.32`) | **6/6 PASS**, `91.52` 57K edit (`1,273.3 pp`), **233K Needle PASS** (`1,257.2 pp / 50.61 tg`, `+35.8 / +0.72`) | **`32,124.5 MiB`** (`-34.3`) | `33.88 GiB` | `0.0 MiB` / `0` |
| **`dual-2x64k`** | `152.69` → **`153.96 combined`** (`74.11 / 79.85`, `+1.27`) | **`137.46`** wall agg (`5.59s`), **`74.93 t/s`** parked `37.8K` reuse (`+5.07`) | **`32,095.2 MiB`** (`-71.8`) | `34.12 GiB` | `0.0 MiB` / `0` |
| **`quad-4x32k`** | `179.06` → **`179.17 combined`** (`43.25/45.69/46.29/43.94`, `+0.11`) | `157.57` wall agg (`8.12s`), `85.38 t/s` `28.4K` reuse | **`32,059.2 MiB`** (`-62.7`) | `33.59 GiB` | `0.0 MiB` / `0` |
| **`dual-2x128k`** | `150.09 / 133.71` → **`150.59 comb / 134.82 wall`** (`+0.50 / +1.11`, `5.70s`) | **97.8K Key PASS** (**`1,335.4 pp`** `+51.2` / **`78.27 tg`** `+0.04`) | **`32,074.6 MiB`** (`-33.1`) | `32.73 GiB` | `0.0 MiB` / `0` |

---

## 4. Verification Gates & Deployment Summary

1. **Authenticated `systemd --user` Smoke Test (`strata-disiri-llama.service`):** Deployed updated Track Y unit & scripts, reloaded daemon, authenticated `POST /v1/chat/completions` returned exact **`TRACK_Y_SMOKE_OK`** (`31,883.7 MiB` VRAM, `32.29 GiB` RSS), then cleanly stopped (`strata-disiri-llama.service = inactive`, `disiri-llama-server.service = inactive`).
2. **Gate 1 — Offline Audit + C++ Sampler Gate (`run_offline.py gate`):** **13/13 Python + 4,096 C++ argmax cases PASS**.
3. **Gate 2 — HIP MoE Cache Unit Tests (`test-moe-cache-ops` on `ROCm0`):** **14/14 PASS**.
4. **Gate 3 — Backend Op Parity (`test-backend-ops`):** **100% PASS** on `CPU` (`MUL_MAT_ID`, `ARGMAX`, `SWIGLU`) and `ROCm0` (`TOP_K`, `MUL_MAT`, `MUL_MAT_ID`, `SSM_CONV`, `GET_ROWS`, `SET_ROWS`, `ROPE`, `ARGMAX`, `FLASH_ATTN_EXT` `4,516/4,516`).
5. **Gate 4 — Full 3-Gate Bit-Exact Regression (`./tools/verify_strata_disiri.sh`, `HEAD=0ff9f9e`):**
   - **Gate 1 (`reg_control_d_n3`):** `pp=834.4/1329.2 t/s | tg=83.03/91.55 t/s (+1.31/+2.84 vs X) | RSS=33.72 GiB | sha=8d317a45e9a3dc94/ee74d132da05bfc0` (**EXACT**)
   - **Gate 2 (`reg_control_p_n3`):** `pp=859.5/1441.1 t/s | tg=80.89/89.10 t/s | RSS=35.06 GiB | sha=4c7b066d18d2bcac/f89727d27fbd9e72` (**EXACT**)
   - **Gate 3 (`reg_db33_blend50_rocm_host_n3`):** `pp=1343.1/1651.2 t/s | tg=95.85/94.04 t/s (+0.76/+1.24 vs X) | RSS=33.34 GiB | sha=96602c52ea0bdc2e/ed16f9891ef8a678 | zc=570` (**EXACT**)

---

## 5. Artifacts Index

- `handoff_y/results/y0_layer_kernel_audit.txt` — Track X baseline `rocprofv3` per-kernel dispatch & `<5 µs` gap audit and ranked fusion plan
- `handoff_y/results/y1_rocprof_summary.txt` — Post-Y1 `rocprofv3` attribution (`-244.0` dispatches/c, `-1.604 ms/c` wall)
- `handoff_y/results/y2_rocprof_summary.txt` — Post-Y2 `rocprofv3` attribution (`-304.0` dispatches/c, `-2.049 ms/c` wall, `-19.8%` intergap, `77.02 → 81.40 t/s`)
- `handoff_y/results/y3_6profile_matrix.json` — Authoritative 7-run hardened 6-profile verification matrix on `0ff9f9e`
- `patches/llama.cpp/` — **70 exported patches** (`5e01c72..0ff9f9e`, engine tag `strata-disiri-track-y`; Track Y adds `0068`, `0069`, `0070`)
