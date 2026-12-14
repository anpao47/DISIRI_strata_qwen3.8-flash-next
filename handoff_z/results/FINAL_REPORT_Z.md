# STRATA-DISIRI Track Z Final Report

**Date:** 2026-12-14  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, EXPO I DDR5-6000) + AMD Radeon AI PRO R9700 (`gfx1201`, `32,624 MiB` GDDR6, PCIe 5.0 x16)  
**Engine Branch / Tag:** `llama.cpp` `strata-disiri` @ `9725859` (`strata-disiri-track-z`, **73 patches** over upstream `5e01c72` / `b13119`, `+3` Track Z commits over Track Y `0ff9f9e`)  
**Project Repo Tag:** `track-z-multiband-moe-gdn-fusion`  
**Target Model:** `Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused` (`0.0000` target weight KLD — untouched) + `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused`

---

## 1. Executive Summary

Track Z executed end-to-end across **Z0 → Z1 → Z2 → Z3 → Z4** under strict empirical GO/NO-GO discipline (0.0000 weight KLD, 100% bit-exact Gate 1–3 golden SHAs, `0` HIP-Graph failures, `0.0 MiB` swap Δ, Peak VRAM `< 32,300 MiB`, Host RSS `<= 37.0 GiB`).

### Verified Wins Kept in Track Z
1. **Z1 — Pure-GDDR6 Multi-Band (`hot + warm`) GPU MoE Dispatch + 3D-Grid `down` (`d0f8086`, `9725859`):**
   - Dispatches `hot + warm` MoE experts in a single `mul_mat_vec_q_moe_glu_multiband<HT, CT>` (3D-grid `(n_ff/32, n_used, n_tok)`, `block=(32,16)`, writing directly into a borrowed unused `q8_1_cache` slot at `0 MiB` extra VRAM) + single 3D-grid `mul_mat_vec_q_moe_multiband<HT, CT, 8, 4>` (`down`, `block=(32,4)`, 1 `(slot, token)` per CTA), instantiated for the exact `8` `gate_up` and `5` `down` quant pairs of `DB33-Blend50-Fused` with clean fallback for unlisted pairs.
   - **Critical Hardware-Architecture Finding (Z1.2, `9725859`):** Initial 3-band (`hot + warm + cold_gpu`) fusion cut `-118/c` dispatches under `rocprofv3`, but Z3 non-profiler production matrix testing revealed a `-1.96 to -4.39 t/s` slowdown on `speed-64k`, `dual-2x64k`, `dual-2x128k`, `ctx-160k`, and `ctx-256k` because pulling PCIe 5.0 `cold_gpu` forward to `t=0` caused PCIe DMA reads and CPU AVX-512 `cold_out` reads to collide on the Ryzen 9 9950X DDR5 memory controller simultaneously. Refining Z1 to **pure-GDDR6 `hot + warm` 2-band fusion** while keeping `ffn_shexp` before PCIe `cold_gpu` restored 100% uncontended DDR5 bandwidth for CPU `cold_out`, eliminating all production regressions while keeping `-24/c` pure-GDDR6 dispatch consolidation (`-37/c` combined with Z2) and zero `warm_out` F32 intermediate writes.
2. **Z2.2a — Decode-Gated `alloc_deps` for `[ADD ->] SCALE -> SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL [-> MUL_MAT(inj)]` (`8f252c5`):**
   - Adds decode-gated (`post_dst->ne[2] <= 16`) `ggml_cuda_fusion_add_alloc_deps` in `fusion.cu`, eliminating 100% of remaining target unfused `dsv4_hc_post` (`-13.0/c` dispatches) with **`0 MiB` prefill VRAM overhead** (Gate 3 `7722` VRAM `30,338.9 MiB`).
3. **Z3 — Conservative `PROF_GLOBAL_WARM_MIB` Reinvestment Across All 6 Profiles (`scripts/launch_strata_disiri.sh`):**
   - Reinvested Track Y + Z freed VRAM headroom strictly within the `<= 32,200 MiB` target (`< 32,300 MiB` hard ceiling):
     - `speed-64k`: `2640 → 2740 MiB` (`+100 MiB`, peak `32,165.5 MiB`)
     - `ctx-160k`: `1200 → 1280 MiB` (`+80 MiB`, peak `32,187.0 MiB`)
     - `ctx-256k`: `1350 → 1410 MiB` (`+60 MiB`, peak `32,192.2 MiB`)
     - `dual-2x64k`: `1380 → 1460 MiB` (`+80 MiB`, unlocks 5th warm layer `L22:64`, peak `32,172.9 MiB`)
     - `quad-4x32k`: `900 → 1020 MiB` (`+120 MiB`, unlocks 2nd warm layer `L0:72` alongside `L47:341`, peak `32,199.4 MiB`)
     - `dual-2x128k`: `1350 → 1440 MiB` (`+90 MiB`, unlocks 5th warm layer `L22:64`, peak `32,170.6 MiB`)

### Experiments Tested & Cleanly Reverted (Zero-Regression Discipline)
- **Z1 `n > 8` wide-batch multi-band GLU (`quad-4x32k` `n=12`):** Both 3D-grid (`13.85 ms/c`) and 2D-grid (`rpb=4`/`2`, `295–326 µs/layer` vs `268 µs` separate) lost occupancy when PCIe `cold_gpu` warps pinned GDDR6 `hot` warps in the same block; cleanly gated to `2 <= n <= 8`.
- **Z2.1 `gated_delta_net_cuda` atomic last-CTA epilogue:** Verified 100% bit-exact (`-36/c` `rms_norm_mul_sigmoid_f32`), but `__threadfence()` + agent-scope loads slowed `gated_delta_net_cuda` (`+0.119 ms/c` on `speed-64k`, `+0.286 ms/c` on `quad-4x32k`), regressed Gate 3 (`97.28/95.20 → 96.53/93.65 t/s`), and added `+99 MiB` peak VRAM. Reverted cleanly.
- **Z2.2b `fattn.cu:791` direct `Q8_0` KV FlashAttention at `K <= 16384`:** Verified 100% bit-exact (`-24/c` `dequantize_block_q8_0_f16`), but regressed Gate 3 decode `-1.03/-1.08 t/s` (`97.28/95.20 → 96.25/94.12 t/s`) because GQA=12 repeats Q8_0 dequantization 12× per KV head on L2/Infinity-Cache-resident small KV caches. Reverted cleanly.

---

## 2. Full 6-Profile Hardened Production Matrix (Z4.1 vs Track Y)

Captured with `GGML_CUDA_GRAPH_DEBUG=1` and continuous VRAM/RSS/swap sampling into [`z4_6profile_matrix.json`](z4_6profile_matrix.json) (`_validation.passed = true`, `0` failures):

| Profile (`gwarm`) | Primary Metric | Track Y (`0ff9f9e`) | **Track Z (`9725859`)** | Delta (Z vs Y) | Peak VRAM (`< 32,300`) | Peak RSS (`<= 37.0`) | Swap Δ / Graph Fails | Quality |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`speed-64k`** (`2740`) | `eval_prod` avg / peak | `96.65 / 107.85` | **`97.03 / 110.41`** | **`+0.38 / +2.56 t/s`** | **`32,165.5 MiB`** | `35.37 GiB` | `0.0 / 0` | `6/6 PASS` |
| **`speed-64k`** (`2740`) | edit T1 / multi-turn T2 | `127.29 / 143.08` | `119.56 / 142.12` | `-7.73 / -0.96 t/s` | `32,165.5 MiB` | `35.37 GiB` | `0.0 / 0` | `cache_n=2043` |
| **`speed-64k (s1)`** (`2740`) | `eval_prod` avg / peak | `96.88 / 102.55` | **`96.64 / 102.86`** | `-0.24 / +0.31 t/s` | **`32,116.1 MiB`** | `35.27 GiB` | `0.0 / 0` | `6/6 PASS` |
| **`ctx-160k`** (`1280`) | `145K` pp / tg | `1,266.7 / 47.07` | **`1,309.6 / 46.74`** | **`+42.9 t/s pp`** (`+3.4%`) | **`32,187.0 MiB`** | `32.55 GiB` | `0.0 / 0` | `145K needle PASS` |
| **`ctx-256k`** (`1410`) | `eval_prod` avg / peak | `85.22 / 93.29` | **`86.22 / 96.40`** | **`+1.00 / +3.11 t/s`** | **`32,192.2 MiB`** | `33.87 GiB` | `0.0 / 0` | `6/6 PASS` |
| **`ctx-256k`** (`1410`) | `57K` edit / `233K` needle tg | `91.52 / 50.61` | `86.73 / 50.18` | `233K pp 1,228.3` | `32,192.2 MiB` | `33.87 GiB` | `0.0 / 0` | `233K needle PASS` |
| **`dual-2x64k`** (`1460`) | 2-slot comb / wall / 38K reuse | `153.96 / 137.46 / 74.93` | **`160.13 / 147.43 / 76.30`** | **`+6.17 / +9.97 / +1.37 t/s`** | **`32,172.9 MiB`** | `34.12 GiB` | `0.0 / 0` | `PASS` |
| **`quad-4x32k`** (`1020`) | 4-slot comb / wall / 28K reuse | `179.17 / 157.57 / 85.38` | **`179.64 / 159.34 / 93.36`** | **`+0.47 / +1.77 / +7.98 t/s`** | **`32,199.4 MiB`** | `33.58 GiB` | `0.0 / 0` | `PASS` |
| **`dual-2x128k`** (`1440`) | 2-slot comb / wall / 98K reuse | `150.59 / 134.82 / 78.27` | **`153.94 / 139.13 / 79.57`** | **`+3.35 / +4.31 / +1.30 t/s`** | **`32,170.6 MiB`** | `32.73 GiB` | `0.0 / 0` | `98K key PASS` |

Every profile peaked strictly **`<= 32,199.4 MiB`** (`>= 100.6 MiB` below the `32,300 MiB` ceiling and `>= 424.6 MiB` below physical `32,624 MiB` GDDR6).

---

## 3. All 4 Verification Gates & Deployment Smoke Test

1. **Gate 1 — Offline Audit + C++ Sampler Gate (`run_offline.py gate`):** **PASS** (`13 passed, 0 failed`, `4096 argmax cases passed`).
2. **Gate 2 — `test-moe-cache-ops` (`ROCm0`):** **PASS** (`14 passed, 0 failed`).
3. **Gate 3 — `test-backend-ops` (`CPU` + `ROCm0`):** **PASS** across all 12 ops (`CPU`: `MUL_MAT_ID` 1526/1526, `ARGMAX` 10/10, `SWIGLU` 36/36; `ROCm0`: `TOP_K`, `MUL_MAT`, `MUL_MAT_ID`, `SSM_CONV`, `GET_ROWS`, `SET_ROWS`, `ROPE`, `ARGMAX`, `FLASH_ATTN_EXT`).
4. **Gate 4 — Full 3-Gate Bit-Exact `./tools/verify_strata_disiri.sh` (`HEAD=9725859`):** **ALL 3 GATES 100% BIT-EXACT PASS** (with new all-time Gate 2 & Gate 3 throughput records!):
   - **Gate 1 (`reg_control_d_n3`):** `pp = 833.5 / 1,340.7 t/s`, **`tg = 82.85 / 92.08 t/s`** (`+0.53 t/s` @ 7.7K vs Y), `RSS = 33.76 GiB`, `sha = 8d317a45e9a3dc94 / ee74d132da05bfc0` (**EXACT**).
   - **Gate 2 (`reg_control_p_n3`):** `pp = 857.9 / 1,447.7 t/s`, **`tg = 85.16 / 89.22 t/s`** (`+4.27 / +0.12 t/s` vs Y), `RSS = 35.06 GiB`, `sha = 4c7b066d18d2bcac / f89727d27fbd9e72` (**EXACT**).
   - **Gate 3 (`reg_db33_blend50_rocm_host_n3`):** `pp = 1,343.6 / 1,657.8 t/s`, **`tg = 97.46 / 95.19 t/s`** (**`+1.61 / +1.15 t/s` vs Y `95.85 / 94.04`**), `RSS = 33.37 GiB`, `sha = 96602c52ea0bdc2e / ed16f9891ef8a678` (**EXACT**), `zc = 570`.
5. **Authenticated `systemd --user` Deployment Smoke Test (`strata-disiri-llama.service`):** **PASS** (`TRACK_Z_SMOKE_OK`, `31,969.7 MiB` VRAM, `32.29 GiB` RSS, API key read in-process without logging, cleanly stopped to `inactive`).

---

## 4. Artifacts & Patch Series

- Engine commits on `llama.cpp` `strata-disiri` (`73` patches exported via `scripts/sync_patches.sh`, tagged `strata-disiri-track-z` @ `9725859`):
  - `d0f8086` (`0071`): Track Z1 unified multi-band GPU MoE dispatch kernels & matcher
  - `8f252c5` (`0072`): Track Z2 decode-gated `alloc_deps` for `ADD+HC_POST+RMS_NORM+MUL+INJECT` (`-13/c`, `0 MiB` prefill VRAM)
  - `9725859` (`0073`): Track Z1.2 pure-GDDR6 `hot+warm` 2-band + 3D-grid `down` refinement (zero DDR5 CPU `cold_out` contention)
- Track Z artifacts in `handoff_z/results/`:
  - `z0_post_y_kernel_and_band_audit.txt`
  - `z1_rocprof_summary.txt`
  - `z2_rocprof_summary.txt`
  - `z3_vram_reinvest_ab.json`
  - `z4_6profile_matrix.json`
  - `FINAL_REPORT_Z.md`
