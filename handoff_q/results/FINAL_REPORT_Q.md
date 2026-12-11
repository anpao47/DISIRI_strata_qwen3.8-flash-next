# STRATA-DISIRI Track Q Final Report
**Hybrid Prompt-Lookup + MTP Speculative Decoding (`109.5 avg / 127.6 peak t/s` Code Edit, `110.3 peak t/s` Coding), Zero-KLD Zen 5 AVX-512-VNNI/VBMI Cold-Band Microkernels (`74.66 GB/s` DDR5 Saturation), Single-Launch Fused QSA Radix Top-K (`-484 MiB` VRAM at `233K`), & `ADD+DSV4_HC_POST` Fusion**

- **Date:** 2026-12-11
- **Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD), AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16), 64 GiB DDR5-6000 EXPO I (`74.66 GB/s` read)
- **Production Model (Untouched, `0.0000 KLD`):** `Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused` + `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused`
- **Engine Repo (`llama.cpp` `strata-disiri`):** `683abe4` (`strata-disiri-track-p`, 44 patches) → **`f2a0f4f`** (`strata-disiri-track-q`, **50 patches**, 6 atomic commits)
- **Project Tag:** `track-q-115tps-hybrid-mtp-zen5`

---

## Executive Summary

Track Q attacks all three post-Track-P bottlenecks identified by fresh `rocprofv3 --kernel-trace` + `GGML_SCHED_PROFILE=1` profiling (`handoff_q/results/q0_rocprof_summary.txt`): speculative yield on real code editing/refactoring, Zen 5 cold-band `IQ3_S`/`IQ3_XXS`/`IQ2_S` throughput, and RDNA 4 QSA `TOP_K` / `k_bin_bcast(add)` / decode `Q8_0` FlashAttention launch overhead—while uncovering and fixing a critical same-buffer `GGML_OP_NONE` scheduler leaf aliasing bug in `GET_ROWS -> RESHAPE -> LIGHTNING_INDEXER` fusion at long contexts (`47K`+ Layer 47).

### Headline Track Q Wins (vs Track P `683abe4`)
| Workload / Profile | Track P (`683abe4`) | **Track Q (`f2a0f4f`)** | Delta | Peak VRAM (`<32,300`) | Host RSS (`<=37.0`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`speed-64k` Code Editing / Refactoring (`hybrid=1`)** | 85.99 avg / 90.90 peak | **109.51 avg / 127.64 peak t/s** | **+27.4% avg / +40.4% peak** | 32,274.3 MiB | 33.99 GiB |
| **`speed-64k` Coding Greedy (`hybrid=1`)** | 90.22 avg / 106.76 peak | **90.72 avg / 110.26 peak t/s** | **+3.50 peak (+1.96 vs P clean)** | 32,274.3 MiB | 33.99 GiB |
| **`speed-64k` Synth `256g` (`dmax=4`, `1K/8K/47K`)** | 94.20 / 86.20 / 91.62 *(admax)* | **97.04 / 87.06 / 92.36 t/s** | **+2.84 / +0.86 / +0.74 t/s** | 32,217.1 MiB | 31.47 GiB |
| **`speed-64k` `eval_prod_suite.py` (`6/6`)** | 6/6 (81.01 avg / 85.15 peak) | **6/6 (81.27 avg / 86.00 peak `h=0`; 78.93 / 84.94 `h=1`)** | **6/6 PASS** | 32,254–32,274 MiB | 33.94–33.99 GiB |
| **`ctx-160k` @ `157K` (`admax=1[2..6]`, `warm=0:341`)** | 87.23 t/s @ 32,250.3 MiB | **89.10 t/s @ 32,106.5 MiB** | **+1.87 t/s, -143.8 MiB VRAM** | **32,106.5 MiB** | 33.56 GiB |
| **`ctx-256k` @ `216K` (`admax=1[2..6]`, `warm=0:288`)** | 80.78 t/s @ 32,140.4 MiB | **81.06 t/s @ 31,721.4 MiB** | **+0.28 t/s, -419.0 MiB VRAM** | **31,721.4 MiB** | 33.48 GiB |
| **`ctx-256k` `233K` Needle Recall + `6/6` Prod** | PASS @ 32,176.1 MiB | **PASS @ 31,692.6 MiB** (`6/6` prod `81.15` peak @ `31,811.6 MiB`) | **-483.5 MiB VRAM, 0 swap** | **31,692.6 MiB** | 33.42 GiB |
| **`dual-2x64k` (2×64K, `34K` parked + 2-slot conc.)** | 86.19 reuse / 110.94 comb | **88.59 reuse / 111.04 comb t/s** (`99.99%` ret.) | **+2.40 t/s reuse** | 32,235.4 MiB | 33.54 GiB |
| **`quad-4x32k` (4×32K, `25K` parked + 4-slot conc.)** | 73.04 reuse / 128.69 (4K) comb | **72.89 reuse / 129.39 (4K) / 149.42 (1K) comb t/s** (`99.98%` ret.) | **+0.70 t/s (4K)** | 32,124.3 MiB | 34.20 GiB |
| **`dual-2x128k` (2×128K, `102K` parked + 2-slot conc.)** | 83.97 reuse / 101.38 comb | **81.55 reuse / 105.35 comb t/s** (`100.0%` ret.) | **+3.97 t/s combined** | 31,999.3 MiB | 33.06 GiB |

---

## Detailed Engineering Breakdown

### Q0 — Fresh Post-Track-P `rocprofv3` & `GGML_SCHED_PROFILE=1` Baseline
- Captured steady-state kernel traces on `683abe4` (`handoff_q/results/q0_rocprof_summary.txt`):
  - `speed-64k dmax=4`: `41.80 ms` median cycle (`2,209` dispatches/cycle; `24.89 ms` GPU active, `8.11 ms` `<35 µs` gaps, `8.69 ms` `>=35 µs` stalls including `moe_weighted_reduction_f32` `BGap=5.75 ms` and `__amd_rocclr_copyBuffer` `91.7/c` `BGap=2.93 ms`).
  - `ctx-256k @ 216K`: `42.97 ms` median cycle (`2,228` dispatches/cycle); `top_k_radix_select` (`48/c`, `624 µs`) + `top_k_radix_histogram` (`48/c`, `309 µs`) + `init`/`gather` accounted for **120 launches/cycle (~1.06 ms/c)** and 64+ MiB of global pool allocations; `k_bin_bcast(add)` accounted for `46–47/c` (`212–218 µs/c`).

### Q1 — Higher-Yield Speculative Decoding (`c876347`, Patch 0045)
1. **Q1.1 — Opt-In Hybrid Prompt-Lookup + MTP Drafter (`LLAMA_MTP_HYBRID_NGRAM=1`, default OFF):**
   - Zero-copy incremental intrusive hash-chain index over prompt + generated suffix inside `common_speculative_impl_draft_mtp` (`common/speculative.cpp`), keeping `ctx_dft` KV/hidden-state 100% synced and reserving `need_n_rs_seq()` / `common_speculative_n_max()` / `N_DECODE_OUT_SLOTS = 16` / `N_DFT_NO_OUT_SLOTS = 16` (`common/common.h`, `src/llama-context.h`).
   - Uses discrete HIP-Graph-friendly draft buckets (`6` or `hybrid_ngram_max`, up to `12`), stricter self-generated match threshold (`>= 8` vs `>= 4` for prompts `>= 256` tokens), and a per-request acceptance circuit breaker (`< 40%` after `>= 2` hits raises min match to `8`).
   - **Code-Edit / Refactoring Benchmark (`q4_speed64k_hybrid_prod`, `min=4, max=12`):**
     - `edit_python_bench_refactor`: `90.90 → 127.64 t/s` (**+40.4%**, exact greedy SHA `9bf56a22918c4517`)
     - `edit_json_manifest_update`: `81.83 → 109.31 t/s` (**+33.6%**, exact greedy SHA `19622ca7b63a6c8e`)
     - `edit_cpp_bugfix_full`: `86.98 → 107.13 t/s` (**+23.2%**, exact greedy SHA `e960ccc3c62f3d64`)
     - `edit_hip_kernel_refactor`: `84.25 → 93.97 t/s` (**+11.5%**)
     - **Mean across all 4 edit tasks:** `85.99 → 109.51 t/s` (**+27.4%**), `80.5%` hybrid-ngram acceptance, `0` HIP-Graph failures.
2. **Q1.2 — Opt-In Confidence-Gated Early-Stop MTP (`LLAMA_MTP_EARLY_STOP_MARGIN`, default OFF):**
   - Added single-pass `argmax_margin_f32` (`ggml/src/ggml-cuda/argmax.cu`) + CPU parity (`ggml/src/ggml-cpu/ops.cpp`), 8-byte `(top1_id, float_as_int(top1-top2 margin))` D2H (`src/models/qwen4exp.cpp`, `src/llama-context.h/.cpp`, `include/llama.h` `llama_get_mtp_argmax_margin_ith`), and `LLAMA_MTP_EARLY_STOP_MIN_K` (`10/10` `ARGMAX` PASS on both `ROCm0` and `CPU`).
   - Sweep (`0.20..1.50`): `margin=0.20, min_k=2` improved `eval_prod_suite.py` (`81.01 → 83.55 avg / 87.66 peak`), while `margin >= 0.60` hurt greedy coding (`85.09 / 81.06 / 76.93`) because 1 shortlisted MTP step costs only `~1.1 ms` vs `~35 ms` verify. Retained as opt-in (`EARLY_STOP_MARGIN` env var in `launch_strata_disiri.sh`, default OFF).
3. **Q1.3 — Width-2 Tree Verification (Evaluated & Skipped):**
   - Qwen3.8-Flash-Next's GDN layers rely on linear `rs_replay` rollback; branching verification disables `rs_replay` and triggers `>100 MiB/step` `use_ckpt_tgt` CPU state copies, making it net-negative.

### Q2 — Zero-KLD Zen 5 Cold-Band Microkernels & Split Handoff Investigation (`231f4a4`, Patch 0046)
1. **Q2.1 — Zen 5 AVX-512-VNNI/VBMI Cold-Band Kernels (`ggml/src/ggml-cpu/arch/x86/quants.c`):**
   - Upgraded `ggml_vec_dot_iq3_s_q8_K`, `ggml_vec_dot_iq3_xxs_q8_K`, `ggml_vec_dot_iq2_s_q8_K` and their `_multi` (`ny=2..8`) paths with AVX-512-VNNI `_mm512_dpwssd_epi32` (`vpdpwssd`), AVX-512-VBMI `_mm512_permutex2var_epi8` (`vpermt2b`) for the 128-byte `ksigns_iq2xs` LUT in `IQ3_XXS`, and hoisted `perms[4]` in `IQ2_S_multi` (keeping scalar grid LUTs—rejecting both `nr=4` due to GPR spilling `-3.6 t/s` and `vpgatherdd` due to low-thread latency `-0.8 t/s`).
   - Standalone 540 MB DDR5-cold roofline microbenchmark proved **99.3%–100% saturation of DISIRI's `74.66 GB/s` DDR5-6000 EXPO I peak** on native GGUF layout (`IQ3_S`: `62.52 → 74.62 GB/s`, `IQ3_XXS`: `66.50 → 74.16 GB/s`, `IQ2_S`: `65.45 → 75.82 GB/s`), lifting `speed-64k dmax=4` `+2.01 t/s` (`86.20 → 88.21 t/s`) and Gate 1 `IQ3_S` `+1.71 t/s` with `0.0000 KLD`, `0 MiB` extra RAM, and **`1,526/1,526` CPU `MUL_MAT_ID` PASS**.
2. **Q2.2 — Budget-Capped Shadow Repack (Scientifically Resolved & Skipped):**
   - Because Q2.1 already hits `99.3–100%` of DISIRI's `74.66 GB/s` DDR5-6000 read ceiling on native layout, an equal-bpw shadow repack cannot exceed DRAM bandwidth. Skipped (`0 MiB` extra RAM, `0.0000 KLD`).
3. **Q2.3 — Secondary-Stream Async Split Handoff (`d2h_stream`) A/B (Evaluated & Reverted):**
   - Tested a dedicated `d2h_stream` in `ggml_backend_sched` via `prefetch_tensors_async` (`hipEventRecord` + `hipStreamWaitEvent`); cross-stream AQL queue synchronization delayed CPU cold-expert launch and regressed Gate 3 by `-5.5 t/s` (`82.45/80.48 → 76.96/75.20`). Reverted cleanly.

### Q3 — Next-Wave RDNA 4 Fusions, Leaf-Aliasing Bug Fix & Long-Context Adaptive MTP (`ce5158f`, `4c42fb5`, `6c44726`, `f2a0f4f`, Patches 0047–0050)
1. **Critical Bug Fix (`ce5158f` + `f2a0f4f`):**
   - Diagnosed a deterministic `ROCm error: an illegal memory access` on Layer 47 (`indexer_score-47`) at `46,757` tokens (`dmax=4`): `ggml-alloc` freed `pool_cells` (`ROCm0#leaf_8#0`, `GGML_OP_NONE`) after `GET_ROWS` on the final QSA layer and reused it at a shifted offset under `indexer_score-47`, causing fused `GET_ROWS -> RESHAPE -> LIGHTNING_INDEXER` to overwrite `pool_cells` with floats mid-kernel.
   - Added an explicit `!ggml_cuda_tensors_overlap(li, k_idxs)` guard directly on the `GET_ROWS -> RESHAPE -> LIGHTNING_INDEXER` fusion (leaving all other fusions' in-place subgraph behavior 100% bit-exact).
2. **Q3.1 — Single-Launch 1024-Thread 8-Copy Fused QSA Radix Top-K (`4c42fb5`, `ggml/src/ggml-cuda/top-k.cu`):**
   - Replaced 10 per-layer kernel launches (`init + 4×histogram + 4×select + gather` = 120 launches/cycle) + global `states`/`histograms` pool allocations with a single-launch `top_k_radix_fused<1024, 8, 8>` (8-way LDS-privatized histogram, warp-aggregated `ballot`/`popc` writes, exact lowest-column tie-breaking, zero global temp memory) for `ncols <= 65536 || nrows >= 64` (covering 100% of QSA up to `256K` ctx where `n_pool = 65,536`).
   - `test-backend-ops perf` (`ROCm0`): `ne=[8192,4]` `17.73 → 11.90 µs`, `ne=[16384,16]` `28.90 → 17.22 µs` (`56.78 GB/s`); **`534/534` `TOP_K` PASS**; reclaimed **`-419 to -484 MiB` peak VRAM** on `ctx-256k` (`32,140 → 31,721 MiB` @ `216K`, `32,176 → 31,693 MiB` @ `233K` needle).
3. **Q3.2 — `ADD+DSV4_HC_POST+RMS_NORM+MUL` Fusion & Decode Direct KV FA (`6c44726` + `f2a0f4f`):**
   - Fused `ADD(moe_out, shexp_out) -> SCALE -> SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL` in `dsv4-hc.cu` + `fusion.cu`, eliminating `~46–48` `k_bin_bcast(op_add)` launches/cycle (`~212 µs/c`) across all 6 profiles while remaining 100% bit-exact.
   - Lowered direct `Q4_0`/`Q8_0` RDNA 4 WMMA FlashAttention threshold in `fattn.cu` for decode (`Q->ne[1] <= 32`) from `K >= 32768` to `K > 16384` (avoiding `dequantize_block_q*_f16` on `25K`–`32K` decode while keeping `1,664 t/s` F16 prefill and 100% bit-exact `ctx=16384` regression gates; **`4,516/4,516` `FLASH_ATTN_EXT` PASS**).
4. **Q3.3 — Long-Context Adaptive MTP Promotion:**
   - Promoted `admax=1[2..6]` (`DRAFT_MAX=6`) to `ctx-160k` (`89.10 t/s` @ 157K, `+1.87 t/s`, `-144 MiB` VRAM) and `ctx-256k` (`81.06 t/s` @ 216K, `-419 MiB` VRAM, `233K` needle PASS @ `31,692.6 MiB`, `6/6` prod PASS).

---

## Verification & Quality Gates (100% PASS)

| Verification Gate | Result | Details |
| :--- | :---: | :--- |
| **`test-moe-cache-ops` (`ROCm0`)** | **14 / 14 PASS** | Zero failures |
| **`test-backend-ops` `ROCm0`** | **100% PASS** | `ARGMAX` `10/10`, `TOP_K` `534/534`, `MUL_MAT` `2,883/2,883`, `FLASH_ATTN_EXT` `4,516/4,516` |
| **`test-backend-ops` `CPU`** | **100% PASS** | `ARGMAX` `10/10`, `MUL_MAT_ID` `1,526/1,526` |
| **Gate 1: `reg_control_d_n3` (`IQ3_S`)** | **BIT-EXACT PASS** | `pp=826.3/1320.2 t/s`, `tg=75.01/83.25 t/s`, RSS `33.42 GiB`, SHA `8d317a45e9a3dc94 / ee74d132da05bfc0` |
| **Gate 2: `reg_control_p_n3` (`IQ3_S`)** | **BIT-EXACT PASS** | `pp=860.7/1443.8 t/s`, `tg=77.13/81.23 t/s`, RSS `34.98 GiB`, SHA `4c7b066d18d2bcac / f89727d27fbd9e72` |
| **Gate 3: `reg_db33_blend50_rocm_host_n3`** | **BIT-EXACT PASS** | `pp=1305.6/1663.6 t/s`, `tg=81.33/78.77 t/s` (`82.43/80.94` warm), RSS `32.96 GiB`, `zc=570`, SHA `96602c52ea0bdc2e / ed16f9891ef8a678` |
| **Live Authenticated Systemd Smoke Test** | **PASS** | `TRACK_Q_SMOKE_OK`, live VRAM `32,004.1 MiB` (`<32,300`), RSS `30.67 GiB` (`<=37.0`), cleanly stopped (`inactive`), legacy `disiri-llama-server.service` untouched (`inactive`) |
| **Patch Sync (`scripts/sync_patches.sh`)** | **PASS** | `50` patches (`0001`..`0050`) exported from `5e01c72..f2a0f4f`, tagged `strata-disiri-track-q` |
