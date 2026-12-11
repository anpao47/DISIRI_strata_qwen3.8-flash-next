# STRATA-DISIRI Track R Final Report
**Zero-Copy Mapped PCIe 5.0 Dual-Band Splits (`-2.02 ms/c`), Reinvested `ctx-256k` Static Warm (`warm=0:341,2:128`), Flat Open-Addressed Long-Ctx/Prefix-Cache Hybrid N-Gram (`+17.6%` @ 53.6K Edit, `+47.8%` Multi-Turn Cache-RAM), Zero-KLD Self-Distilled MTP (`DistillR1`, `+8.8%` Greedy Coding / `92.5 t/s` Prod Peak), & Fused `scale_silu+w_up(Q8_0)+dsv4_hc_pre_gated` RDNA 4 Kernel (`-262` Dispatches/c, `-3.14 ms/c`)**

- **Date:** 2026-12-11
- **Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD), AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16), 64 GiB DDR5-6000 EXPO I (`74.66 GB/s` read)
- **Production Model (Untouched, `0.0000 KLD`):** `Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused` + `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused` (plus new versioned opt-in `MTP_DISTILL=1` `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillR1.gguf`, `1,457.48 MiB`)
- **Engine Repo (`llama.cpp` `strata-disiri`):** `f2a0f4f` (`strata-disiri-track-q`, 50 patches) → **`a7e6c71`** (`strata-disiri-track-r`, **53 patches**, 3 atomic commits: `608671e`, `17df4f3`, `a7e6c71`)
- **Project Tag:** `track-r-mapped-split-distill-mtp-fusions`

---

## Executive Summary

Track R systematically eliminates all three post-Track-Q ceilings measured by fresh `rocprofv3 --kernel-trace` + `GGML_SCHED_PROFILE=1` traces (`handoff_r/results/r0_rocprof_summary.txt`):
1. **R1 — Breaking the Dual-Band Split Wall & Reinvesting `ctx-256k` VRAM Headroom (`608671e`, Patch 0051):** Replaced all 44/c Dual-Band split `__amd_rocclr_copyBuffer` blits and `hipEventRecord/Synchronize` fences with zero-copy coherent PCIe 5.0 mapped `hipHostMallocMapped` pointers (`GGML_SCHED_MAPPED_SPLIT=1`, default ON), cutting steady-state cycle time **`41.54 → 39.52 ms/c` (`-2.02 ms/c`)** with `0` host-read syncs (`mapped_h2d=4,180 / mapped_d2h=4,180`), and reinvested Track Q's `-484 MiB` `ctx-256k` VRAM savings into **`LLAMA_DUAL_BAND_STATIC_WARM_SPEC="0:341,2:128"`** (`+21.3%` 216K prefill `1,021 → 1,238 t/s`, `37.75 ms/c`, `< 32,100 MiB` VRAM across `216K`, `233K` needle, and `6/6` prod).
2. **R2 — Speculative Yield Multiplier (`17df4f3`, Patch 0052 + `DistillR1.gguf`):**
   - **R2.1 & R2.2:** Replaced `std::unordered_map` in `common_speculative_impl_draft_mtp` with a zero-malloc open-addressed `hybrid_flat_table` (`<= 8 MiB`), frequency-capped probe depth, trivial-suffix skip, incremental prefix-aware `begin()`, `SERVER_TASK_TYPE_SLOT_RESTORE` re-indexing across `--cache-ram`, and opt-in RAM-capped (`<= 10 MiB`) `LLAMA_MTP_HYBRID_NGRAM_CORPUS` with separate circuit breaker — lifting **`ctx-256k` 53.6K repo refactoring `+17.6%` (`76.37 → 89.79 t/s`)** and **`speed-64k` multi-turn `--cache-ram=3072` `+24.2% / +47.8%` (`99.31 / 121.29 t/s`, `87.1%` acceptance)**.
   - **R2.3:** Self-distilled all 25 dense `blk.48` tensors (`88.93M` params) of the 1-layer MTP head on 260 on-policy + code trajectories with frozen `IQ4_NL` MoE experts (QAT alignment) using vectorized EAGLE-3 multi-step rollout (`k=1..5`) + Top-16 Forward KL (`kl_k1 -44.8%`, `kl_k3 -52.1%`). Live `llama-server` A/B gained **`+8.76%` greedy coding (`77.59 → 84.39 t/s`)** and **`+7.66%` warmed `eval_prod_suite.py` (`81.42 → 87.66 t/s`, post-R3 `84.14 avg / 92.45 peak t/s`)** with `0.0000` target KLD and `0` regressions on `ctx-256k`. Because `+7.66%` was 0.34% shy of the strict `>= +8%` on BOTH gate, `DistillR1.gguf` is exposed cleanly via opt-in `MTP_DISTILL=1` while preserving `IQ4_NL-exps-Fused` as default.
3. **R3 — Second-Wave RDNA 4 Kernel Fusion (`a7e6c71`, Patch 0053):** Implemented bit-exact fused `dsv4_hc_pre_w_up_q8_0_f32<T>` (`T=1..16`, `blockDim=(32,16,1)`, 4 lanes/row, streaming exact 8-block butterfly matching `mmvq.cu` via `dsv4_exact_mul` `asm("" : "+v"(r))` barrier, seeding `q8_1_cache` incl. `cross_split` and mirroring `mapped_dst` for R1.1) for `SCALE -> UNARY(SILU) -> MUL_MAT(w_up Q8_0) -> [RESHAPE] -> DSV4_HC_PRE_GATED` plus `q8_1_cache` `T<=16` support (`GGML_CUDA_FUSE_HC_PRE_WUP=1`, default ON). Eliminated **100% of `scale_silu_f32_kernel` (`110/c → 0`) and `dsv4_hc_pre` (`109/c → 0`)**, cutting total dispatches **`2,104.3 → 1,842.3/c` (`-262.0/c`, `-12.5%`)** and steady-state cycle wall time **`41.54 → 38.40 ms/c` (`-3.14 ms/c`, `-7.6%`)** while maintaining **100% bit-exact golden SHAs across all 3 regression gates**!

### Headline Track R Wins (vs Track Q `f2a0f4f`)
| Workload / Profile | Track Q (`f2a0f4f`) | **Track R (`a7e6c71`)** | Delta | Peak VRAM (`<32,300`) | Host RSS (`<=37.0`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Gate 3 `reg_db33_blend50_n3` (100% Bit-Exact)** | `81.33 / 78.77 t/s` | **`89.26 / 87.47 t/s`** | **`+7.93 / +8.70 t/s` (`+9.8% / +11.0%`)** | — | `33.36 GiB` |
| **`speed-64k` Synth `256g` (`dmax=4`, `1K/8K/47K`, Bit-Exact)** | `97.04 / 87.06 / 92.36` | **`104.95 / 94.54 / 99.05 t/s`** | **`+7.91 / +7.48 / +6.69 t/s` (`+7.2–8.6%`)** | `32,161.9 MiB` | `31.47 GiB` |
| **`speed-64k` `eval_prod_suite.py` (`6/6`, `h=1`, Default MTP)** | `78.93 avg / 84.94 peak` | **`82.08 avg / 86.30 peak t/s`** | **`+3.15 avg / +1.36 peak`** | `32,230.6 MiB` | `34.23 GiB` |
| **`speed-64k` `eval_prod_suite.py` (`6/6`, `h=1`, `MTP_DISTILL=1`)** | `78.93 avg / 84.94 peak` | **`84.14 avg / 92.45 peak t/s`** | **`+5.21 avg / +7.51 peak`** | `32,117.6 MiB` | `33.62 GiB` |
| **`speed-64k` Multi-Turn `--cache-ram=3072` (`h=0 → h=1`)** | `79.98 / 82.07` *(h=0)* | **`99.31 / 121.29 t/s`** *(87.1% acc)* | **`+24.2% / +47.8%`** | `32,230.6 MiB` | `34.23 GiB` |
| **`ctx-160k` (`warm=0:341`, `h=0`, `1K/8K/47K/157K`, Bit-Exact)** | `90.56 / 85.80 / 87.11 / 89.10` | **`97.99 / 93.42 / 94.10 / 96.72 t/s`** | **`+7.43 / +7.62 / +6.99 / +7.62 t/s` (`+8.6%` @ 157K)** | `32,086.8 MiB` | `32.78 GiB` |
| **`ctx-256k` `eval_prod_suite.py` (`6/6`, `warm=0:341,2:128`, `h=1`)** | `6/6 (81.15 peak)` | **`6/6 (84.45 avg / 98.54 peak t/s)`** | **`+17.39 peak t/s`** | `31,904.3 MiB` | `33.78 GiB` |
| **`ctx-256k` `233K` Needle Recall (`233,274` tok, `h=1`)** | `PASS @ 31,692.6 MiB` | **`PASS (81.30 t/s tg, 941.2 pp)`** | **`0` swap, `427 MiB` VRAM margin** | `31,873.2 MiB` | `32.80 GiB` |
| **`ctx-256k` 53.6K Long-Ctx Repo Refactor (`h=0 → h=1`)** | `76.37 t/s` *(h=0)* | **`89.79 t/s`** *(warm=0:341,2:128)* | **`+13.42 t/s` (`+17.6%`)** | `32,048.3 MiB` | `32.85 GiB` |
| **`dual-2x128k` (`102K` parked + 2-slot conc.)** | `81.55 reuse / 105.35 comb` | **`87.44 reuse / 112.67 comb t/s`** (`100.0%` ret.) | **`+5.89 reuse / +7.32 comb`** | `31,988.5 MiB` | `33.07 GiB` |
| **`dual-2x64k` (`34K` parked + 2-slot conc.)** | `88.59 reuse / 111.04 comb` | **`94.06 reuse / 120.78 comb t/s`** (`99.99%` ret.) | **`+5.47 reuse / +9.74 comb`** | `32,223.5 MiB` | `33.55 GiB` |
| **`quad-4x32k` (`25K` parked + 4-slot conc.)** | `72.89 reuse / 129.39 (4K) / 149.42 (1K)` | **`81.74 reuse / 133.57 (4K) / 161.77 (1K) t/s`** (`99.98%` ret.) | **`+8.85 reuse / +4.18 (4K) / +12.35 (1K)`** | `32,112.5 MiB` | `34.21 GiB` |

*All 6 profiles ran with `GGML_CUDA_GRAPH_DEBUG=1` and logged **`0` HIP-Graph failures** and **`0.0 MiB` swap growth**.*

---

## Detailed Engineering Breakdown

### R0 — Clean Host & Post-Track-Q `rocprofv3` Baseline (`handoff_r/results/r0_rocprof_summary.txt`)
- Confirmed clean host (`pgrep -a llama` empty, both services `inactive`, `85+ GiB` free on `/`) and Gate 3 bit-exact pass on `f2a0f4f` (`82.07 / 80.55 t/s`, SHA `96602c52ea0bdc2e / ed16f9891ef8a678`).
- `speed-64k dmax=4` steady-state cycle on `f2a0f4f`: **`41.54 ms/c`** median (`2,104.3` dispatches/cycle; `25.00 ms` GPU active, `7.55 ms` `<35 µs` gaps, `8.99 ms` `>=35 µs` stalls — dominated by `moe_weighted_reduction_f32` `BGap` and 92/c `__amd_rocclr_copyBuffer`, plus `scale_silu_f32_kernel` `110/c` and `dsv4_hc_pre` `109/c`).

### R1 — Zero-Copy Mapped PCIe 5.0 Split Handoff & `ctx-256k` VRAM Reinvestment (`608671e`, Patch 0051)
1. **R1.1 (`GGML_SCHED_MAPPED_SPLIT=1`, default ON):**
   - Verified coherent `hipHostMallocMapped` PCIe 5.0 transfers on `gfx1201` (zero extra streams, no AQL cross-queue stalls).
   - Eliminated all 44/c Dual-Band split `__amd_rocclr_copyBuffer` blits and `hipEventRecord/Synchronize` fences by mapping `cold_out` directly for GPU-side read inside `moe_weighted_reduction_f32` and writing `cold_ids` + tiny `cold_in` + atomic completion flag directly over mapped PCIe 5.0 memory (`host_read_sync=0 (0.0ms)`, `mapped_h2d=4,180 / mapped_d2h=4,180` = `100%` of splits).
   - `rocprofv3` (`handoff_r/results/r1_rocprof_summary.txt`): cycle wall time **`41.54 → 39.52 ms/c` (`-2.02 ms/c`)**, dispatches **`2,104.3 → 2,060.3/c`**, `speed-64k dmax=4` `+5.02 / +4.83 / +4.25 t/s`, `ctx-256k @ 216K` (`warm=0:288`) `81.06 → 85.75 t/s` (`+4.69 t/s`).
2. **R1.2 (Reinvesting `ctx-256k` & `ctx-160k` VRAM Headroom):**
   - Swept expanded `LLAMA_DUAL_BAND_STATIC_WARM_SPEC` on `ctx-256k` (`0:341,2:128` vs `0:341,1:200` vs `0:341,47:120` vs `0:341,2:180`) and `ctx-160k` (`0:341` vs `0:341,1:96`).
   - Selected **`ctx-256k` `0:341,2:128`** (`+21.3%` 216K prefill `1,020.7 → 1,238.2 t/s`, `37.75 ms/c`, peak VRAM `31,873–32,095 MiB` across `216K`, `233K` needle, and `6/6` prod) and confirmed **`ctx-160k` `0:341`** (`32,087 MiB` peak VRAM @ `157K`).

### R2 — Long-Context/Prefix-Cache Hybrid N-Gram & Self-Distilled MTP (`17df4f3`, Patch 0052 + `DistillR1.gguf`)
1. **R2.1 & R2.2 (`17df4f3` — `common/speculative.cpp`, `tools/server/server-context.cpp`):**
   - Replaced `std::unordered_map` with zero-malloc open-addressed `hybrid_flat_table` (`MAX_CAP = 1<<19`, `<= 8 MiB`), frequency-capped probe depth, trivial-suffix skip, incremental prefix-aware `begin()`, `SERVER_TASK_TYPE_SLOT_RESTORE` re-indexing across `--cache-ram`, and opt-in RAM-capped (`<= 10 MiB`) `LLAMA_MTP_HYBRID_NGRAM_CORPUS` with separate corpus circuit breaker (`req_corp_hits/draft/acc`).
   - Verified (`handoff_r/results/r2_1_2_hybrid_bench.json` & `r4_6profile_matrix.json`):
     - `ctx-256k` 53.6K repo refactor: `76.37 → 89.79 t/s` (**`+17.6%`**), `32,048.3 MiB` VRAM, `0` graph fails.
     - `speed-64k` multi-turn `--cache-ram=3072`: `T2=79.98 → 99.31 t/s (+24.2%)`, `fresh=82.07 → 121.29 t/s (+47.8%)`, `87.1%` acceptance; cache-ram eviction + restore verified 100% identical greedy SHA (`8b0d7817a7e5a6c9`) and draft stats (`329/534` accepted).
2. **R2.3 (Self-Distilled 1-Layer MTP Head — `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillR1.gguf`):**
   - Trained in isolated `/tmp/mtp_train_venv` (PyTorch 2.9.1 ROCm 7.13, deleted immediately after export; `.venv` untouched; original MTP GGUFs untouched).
   - Collected 260 sequences (`60` pure on-policy `DB33-Blend50-Fused` rollouts + `200` diverse code chunks; `246` train / `14` val, zero eval leakage) via custom C++ extractor dumping `(tokens, h_trunk BF16, full-vocab logsumexp, top-16 ids/logits)`.
   - Verified PyTorch `Qwen4ExpMTP` forward-pass parity vs `llama.cpp` before step 0 (`97.64%` top-1 agreement over 248,320 tokens, `0.99583` `h_nextn` cosine similarity).
   - Trained all 25 dense `blk.48` tensors (`88.93M` params, FP32 master weights, BF16 autocast) with frozen `IQ4_NL` MoE experts (QAT alignment) + frozen target `tok_embd`/`output.weight` using vectorized parallel EAGLE-3 multi-step rollout (`k=1..5`) + full-vocab Top-16 Forward KL + `0.05` `h_nextn` alignment:
     - Held-out val: `kl_k1: 0.4724 → 0.2610 (-44.8%)`, `kl_k3: 4.8860 → 2.3410 (-52.1%)`, `k=1..6` cumulative acceptance `[81.6, 61.6, 48.1, 38.9, 31.6, 25.4]% → [86.0, 66.9, 53.2, 43.7, 36.7, 30.5]%`, `mean_len_d6: 3.873 → 4.170 (+0.297)`.
     - Live `llama-server` A/B (`r23_ab_summary.json`, `r23_warmed_*`, `r4_6profile_matrix.json`): greedy coding `+8.76%` (`77.59 → 84.39 t/s`), `temp=0.6` coding `+5.86%` (`72.99 → 77.27 t/s`), warmed `eval_prod_suite.py` `+7.66%` (`81.42 → 87.66 t/s`, post-R3 `84.14 avg / 92.45 peak t/s` with `h=1`), `ctx-256k` `40K` long `+6.1%` (`66.63 → 70.68 t/s`), `0` regressions, `0.0000` target KLD.
     - Promoted as clean opt-in **`MTP_DISTILL=1`** in `scripts/launch_strata_disiri.sh` (`DistillR1.gguf`), keeping `IQ4_NL-exps-Fused` as conservative default per Go/No-Go gate.

### R3 — Second-Wave RDNA 4 Kernel Fusion (`a7e6c71`, Patch 0053)
- Implemented `dsv4_hc_pre_w_up_q8_0_f32<ncols_dst>` (`ggml/src/ggml-cuda/dsv4-hc.cu/.cuh`, `fusion.cu`, `common.cuh`) fusing `SCALE -> UNARY(SILU) -> MUL_MAT(w_up Q8_0) -> [RESHAPE] -> DSV4_HC_PRE_GATED` for `T = 1..16` (default ON via `GGML_CUDA_FUSE_HC_PRE_WUP=1`), plus bumping `q8_1_cache_prepare_producers` `ncols_dst` cap `10 → 16` (covering hybrid n-gram `T=13`):
  - **100% SIMD utilization & 0 row loop on R9700 (`64` CUs):** `gridDim=(n_embd/32, 1, 1)`, `blockDim=(32, 16, 1)` (4 lanes/row, 1,280 waves = 20 waves/CU), streaming exact 8-block butterfly matching `mmvq.cu` bit-for-bit via zero-cost `dsv4_exact_mul` `asm("" : "+v"(r))` barrier against HIP `-ffp-contract=fast`, seeding `q8_1_cache` (incl. `cross_split`), mirroring `mapped_dst` for R1.1, and guarded with full `ggml_can_fuse_subgraph_ext`, `ggml_cuda_check_fusion_memory_ranges`, and `!ggml_cuda_tensors_overlap` leaf-aliasing checks.
  - **Final `rocprofv3` Progression (`r0 → r1 → r3_rocprof_summary.txt`, Bit-Exact SHA `36e078281bb5e310`):**
    - Full cycle wall time: **`41.54 ms (R0) → 39.52 ms (R1.1) → 38.40 ms (R3)` (`-3.14 ms/c`, `-7.6%`)**
    - Dispatches/cycle: **`2,104.3 → 2,060.3 → 1,842.3/c` (`-262.0/c`, `-12.5%`)**
    - `scale_silu_f32_kernel`: **`110.0/c → 0/c` (100% eliminated)**
    - `dsv4_hc_pre<true, float>`: **`109.0/c → 0/c` (100% eliminated)**
    - `dsv4_hc_pre_w_up_q8_0_f32<5>`: `97.0/c` (`12.42 µs` avg); `<1>`: `12.0/c` (`7.26 µs` avg, MTP `w_up` 2.4× faster).

---

## Verification & Quality Gates (100% PASS)

| Verification Gate | Result | Details |
| :--- | :---: | :--- |
| **`test-moe-cache-ops` (`ROCm0`)** | **14 / 14 PASS** | Zero failures |
| **`test-backend-ops` `CPU`** | **100% PASS** | `MUL_MAT_ID` `1,526/1,526`, `ARGMAX` `10/10` |
| **`test-backend-ops` `ROCm0`** | **100% PASS** | `TOP_K` `534/534`, `MUL_MAT` `2,883/2,883`, `SSM_CONV` `75/75`, `GET_ROWS` `242/242`, `ROPE` `714/714`, `ARGMAX` `10/10`, `FLASH_ATTN_EXT` `4,516/4,516` |
| **Gate 1: `reg_control_d_n3` (`IQ3_S`)** | **BIT-EXACT PASS** | `pp=753.9/1293.6 t/s`, `tg=75.34/83.81 t/s`, RSS `33.45 GiB`, SHA `8d317a45e9a3dc94 / ee74d132da05bfc0` |
| **Gate 2: `reg_control_p_n3` (`IQ3_S`)** | **BIT-EXACT PASS** | `pp=861.4/1445.5 t/s`, `tg=79.16/83.64 t/s`, RSS `35.07 GiB`, SHA `4c7b066d18d2bcac / f89727d27fbd9e72` |
| **Gate 3: `reg_db33_blend50_rocm_host_n3`** | **BIT-EXACT PASS** | `pp=1352.5/1668.7 t/s`, **`tg=89.26/87.47 t/s`** (`+7.93/+8.70` vs Track Q!), RSS `33.36 GiB`, `zc=570`, SHA `96602c52ea0bdc2e / ed16f9891ef8a678` |
| **Live Authenticated Systemd Smoke Test** | **PASS** | `TRACK_R_SMOKE_OK`, live VRAM `32,005.9 MiB` (`<32,300`), RSS `30.67 GiB` (`<=37.0`), cleanly stopped (`inactive`), legacy `disiri-llama-server.service` untouched (`inactive`) |
| **Patch Sync (`scripts/sync_patches.sh`)** | **PASS** | `53` patches (`0001`..`0053`) exported from `5e01c72..a7e6c71`, tagged `strata-disiri-track-r` |
| **Disk, Process & Secret Hygiene** | **PASS** | `0` running `llama-*` processes, `~85 GiB` free on `/` (`>= 25 GiB`), raw trace CSVs & `/tmp/mtp_train_venv` deleted, zero secrets or binaries staged |
