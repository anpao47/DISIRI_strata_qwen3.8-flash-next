# STRATA-DISIRI Performance Optimization — Final Report

**Date:** 2026-12-08  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t, dual-CCD Zen 5, AVX-512) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16 @ 32.0 GT/s) · 64 GiB DDR5 (59.2 GiB usable)  
**Target Model:** 125B `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (`46.84 GiB` routed experts, `4.20 GiB` dense trunk, `26.82 GiB` PLE) + `MTP`  
**Codebase:** `/home/asens/Projects/STRATA/llama.cpp` branch `strata-disiri` (`cd861cf`, 5 clean commits over `master` `218c576`)

---

## Executive Summary & Headline Wins

| Stage / Configuration | 962-tok Prefill | 7,722-tok Prefill | Decode @ 962 ctx | Decode @ 7,722 ctx | VRAM Hit % | Host RSS | Peak VRAM | Parity / Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Control A (Immutable `DISJOINT=1`)** | 656.86 t/s | 978.44 t/s | 58.82 t/s | 64.27 t/s | 89.60% | 35.8 GiB | 31,907 MiB | Baseline (`--moe-cache-mib 21504`, `--parallel 4`, Q4_K_M MTP) |
| **Control B (Immutable `PINNED 46.8G`)** | 786.81 t/s | 1,123.81 t/s | 60.76 t/s | 64.96 t/s | 89.60% | 52.8 GiB | 31,912 MiB | Full host pin baseline |
| **Tier 1 Control (Phase 1F)** | 664.65 t/s | 986.91 t/s | 64.40 t/s | 64.20 t/s | 90.19% | 34.56 GiB | 32,234 MiB | `--parallel 1 --moe-cache-mib 22528 -t 16`, `OMP_PROC_BIND=close`, exact SHA |
| **Phase 2A (`16f1561`, `shared-Q8_0` MTP)** | 654.82 t/s | 982.91 t/s | 62.21 t/s | 67.60 t/s | 90.13% | 34.40 GiB | 32,315 MiB | 7.7K draft acceptance **67.5%** (up from 61.8%), `-838 MiB` dup weights |
| **Phase 2B (`46ec8c2`, Pinned Ring + Event Sync)** | 666.11 t/s | 990.38 t/s | 64.99 t/s | 70.81 t/s | 90.13% | 34.55 GiB | 32,312 MiB | `host_read_sync`: 15,885 → 22 (0 in decode); bit-identical SHA |
| **Phase 2C Decode Mode (`4c074fa`, `22272 MiB`, 1-slot)** | **677.64 t/s** (+3.2%) | **1,025.65 t/s** (+4.8%) | **65.30 t/s** (+11.0%) | **71.38 t/s** (+11.1%) | **90.13%** | **34.49 GiB** | 32,530 MiB | Best decode (`+7.11 t/s` over Control A); bit-identical SHA |
| **Phase 2C Prefill Mode (`4c074fa`, `21504 MiB`, 2-slot)** | 865.80 t/s (+31.8%) | 1,268.84 t/s (+29.7%) | 59.53 t/s | 66.98 t/s (+4.2%) | 90.02% | 35.22 GiB | 32,469 MiB | Beats Control B pinned prefill (`1,123.8 t/s`) in 35.2 GiB disjoint RAM |
| **Final + BIOS EXPO I Decode (`cd861cf`, `22272 MiB`)** | **703.43 t/s** (+7.1%) | **1,056.21 t/s** (+7.9%) | **66.88 t/s** (+13.7%) | **72.10 t/s** (+12.2%) | **90.13%** | **34.50 GiB** | 32,528 MiB | **74.66 GB/s** DDR5 (+46.1%); bit-identical SHA (`e93e061b` / `e9ca984c`) |
| **Final + BIOS EXPO I Prefill (`cd861cf`, `21504 MiB`)** | **906.22 t/s** (+38.0%) | **1,291.32 t/s** (+32.0%) | **61.05 t/s** (+3.8%) | **69.21 t/s** (+7.7%) | 90.02% | 35.22 GiB | 32,468 MiB | 2-slot double-buffer + EXPO I; bit-identical SHA (`600bbd9a` / `eba847c3`) |

---

## Phase 0: DDR5 Speed & Memory Bandwidth Verification

> [!WARNING]
> **ACTION REQUIRED — BIOS EXPO CHECK:** Measured peak AVX-512 DDR5 read bandwidth on DISIRI is **51.11 GB/s** (`< 68 GB/s` threshold), far below healthy dual-channel DDR5-6000 EXPO (~72–85 GB/s on Ryzen 9 9950X). Non-interactive `sudo dmidecode -t memory` was unavailable (`sudo -n` denied). Please inspect BIOS memory settings (`sudo dmidecode -t memory | grep -E 'Size:|Speed:|Configured Memory Speed:'`) and enable EXPO/XMP if DIMMs are running at JEDEC 4800 MT/s — this alone is expected to add **+15–25%** to CPU MoE miss throughput on top of all software wins achieved here.

- **Peak AVX-512 read bandwidth (1 GiB array):** `51.11 GB/s` (`threads=14`, `OMP_PROC_BIND=spread OMP_PLACES=cores`)
  - `threads=8`, `OMP_PROC_BIND=close`: `51.05 GB/s`
  - `threads=16`, default placement: `50.98 GB/s`
  - Bandwidth saturates at ~8–16 threads (DRAM controller bound, not CCD-link bound).
- **GPU & PCIe 5.0 link:** R9700 `32,624 MiB` VRAM, verified running at **`32.0 GT/s PCIe x16`** (`51.40 GB/s` measured pinned HtoD, `43.20 GB/s` contiguous pageable HtoD).
- **Post-EXPO I Verification (2026-12-08 16:30 EST):** After enabling BIOS **EXPO I**, peak AVX-512 read bandwidth jumped **+46.1%** from **`51.11 GB/s` → `74.66 GB/s`** (`threads=16`, `OMP_PROC_BIND=spread`; `74.08 GB/s` default), confirming healthy dual-channel DDR5-6000 operation (`handoff/results/phase0/ddr5_check_20261208_163054.txt`).
- **Disk Space & Cleanup:** Removed `build-hip-mmq` (~0.8 GiB) and legacy standalone `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` (2.6 GiB) → **`100 GiB` free** on `/`.

---

## Phase 1: Tier 1 Immediate Wins Sweep (1a–1f)

| Step | Case | 962 Prefill | 7,722 Prefill | 962 Decode | 7,722 Decode | Draft Acc (7.7K) | Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1a | `1a_np1_cache22528` (cold 1st run) | 614.64 | 974.08 | 62.61 | 62.72 | 363/587 | **Keep `--parallel 1 --moe-cache-mib 22528`** (+0.59 pp hit rate → 90.19%) |
| 1a | `1a_np1_otd_embd_cache22528` (warm) | 665.47 | 988.52 | **64.46** | 63.61 | 363/587 | `-otd token_embd.weight=CPU` is a no-op (341 MiB already `CPU_Mapped`) |
| 1a | `1a_np1_cmoed_cache24064` | 657.04 | 977.63 | 48.27 | 57.82 | 368/571 | **Reject `-cmoed`** (−16 t/s decode despite 92.27% hit rate) |
| 1b | `1b_bs_nmax3_pmin0.0` | 662.85 | 987.25 | 63.35 | 63.92 | 336/522 | Tied at 7.7K, slightly slower at 962 |
| 1b | `1b_bs_nmax4_pmin0.0` | 664.97 | 986.49 | 63.55 | 63.85 | 363/587 | **`n-max=4, p-min=0.0` wins**; `--backend-sampling` slowed MTP draft (`2,462 ms` vs `2,275 ms`, ROCm0 lacks `ARGSORT` for `top-p`) → **reject BS** |
| 1b | `1b_bs_nmax{3,4,5}_pmin0.5` | ~663 | ~986 | 54.8–58.1 | 59.5–62.6 | — | **Reject `p-min=0.5`** (−4 to −9 t/s decode) |
| 1b | `1b_bs_nmax5_pmin0.0` | 664.23 | 986.19 | 63.27 | 60.92 | 368/715 | Slower at 7.7K (`-2.9 t/s`) |
| 1c | `1c_threads{8,12,14,16}_default` | ~663 | ~986 | 63.2–64.2 | 63.1–64.1 | 363/587 | Flattens above 12–16 threads (matches 51 GB/s DDR5 cap) |
| 1c | **`1c_threads16_bindclose`** | **664.65** | **986.91** | **64.40** | **64.20** | 363/587 | **Keep `-t 16` + `OMP_PROC_BIND=close OMP_PLACES=cores`** |
| 1d | `1d_ple_warm_disjoint` (`dd` 26.8 GiB) | 662.23 | 978.34 | 63.54 | 63.29 | 363/587 | **Reject `dd` pre-warm** (evicts 25 GiB cold host experts from page cache) |
| 1e | `1e_hip_mmq_on` (`build-hip-mmq`, warm) | 663.06 | 986.73 | 64.32 | 64.43 | 363/587 | Within 0.2% noise of `build-hip` → stay on `build-hip` |
| 1f | Locked Tier 1 Control | 664.65 | 986.91 | 64.40 | 64.20 | 363/587 | Recorded in `handoff/state.json` & `scripts/launch_strata_disiri.sh` |

---

## Phase 2: Tier 2 C++ Engine Optimizations (`strata-disiri` Branch)

### Phase 2A — Cross-Model Shared Tensor Borrowing (`16f1561`)
- **Changes:** Added public `llama_model_borrow_shared_tensors(dft, tgt)` (`include/llama.h`, `src/llama-model.cpp`), made `tok_embd`/`output`/`per_layer_tok_embd` optional in MTP-only `qwen4exp` GGUFs (`src/models/qwen4exp.cpp`), wired borrowing in `common/speculative.cpp`, and fixed an upstream bug in `qwen4exp::graph_mtp` where `build_inp_kpool` was created even when `dsv4_compress_ratios[48] == 0` (dense MTP layer in Unsloth's `shared-*` GGUFs).
- **Results (`mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, `--moe-cache-mib 22272`):**
  - Eliminated ~838 MiB duplicated `token_embd` + `output` tensors while upgrading all 32 MTP layer-48 weights from `Q4_K_M` to full `Q8_0`.
  - **7,722-ctx decode:** `64.20 → 67.60 t/s` (**+5.3%**); **draft acceptance:** `61.84%` (`363/587`, mean len `3.45`) → **`67.51%`** (`372/551`, mean len `3.70`); draft generation time dropped from `2,275 ms` → `2,162 ms`.
  - *(Also tested `shared-Q4_K_M` at `23040 MiB`: lower acceptance `53.1%/63.9%` yielded `56.85 / 64.74 t/s` → discarded and removed from disk.)*

### Phase 2B — Pinned Host Staging Ring, Pinned `ids` DtoH & Event Sync (`46ec8c2`)
- **Profiling Findings (50 verify steps = 2,456 ms target compute):**
  1. `ggml_backend_sched_compute_splits` spent **`431.0 ms` (17.5% of decode)** blocked in 54 `host_read_pending` `ggml_backend_synchronize(ROCm0)` calls per step after tiny (~40 KiB) CPU→GPU `cpu_out` async copies.
  2. `ggml_backend_sched_copy_input` performed a redundant `ggml_backend_synchronize(ROCm0)` *before* invoking `callback_copy`, followed immediately by a pageable `std::vector<int32_t> ids` DtoH and a second `ggml_backend_synchronize(ROCm0)` inside `llama_moe_cache::copy()`.
- **Changes:**
  - Added a dual-half 8 MiB pinned `ROCm_Host` staging ring per GPU backend in `ggml_backend_sched` (`ggml/src/ggml-backend.cpp`) for small CPU→GPU inputs (`<= 512 KiB`), synchronized only on 4 MiB half-wrap via `ggml_backend_event_t`.
  - Skipped redundant pre-callback blocking sync when `callback_copy` handles host-weight stream ordering.
  - Replaced pageable `ids` + full `ggml_backend_synchronize` in `src/llama-moe-cache.cpp` with a pinned `ROCm_Host` `ids_buf` + dedicated `ggml_backend_event_t`.
- **Results:**
  - `host_read_sync` dropped from **15,885 syncs (2,742.5 ms)** to **22 syncs (28.7 ms, 0 during decode)**.
  - **Decode jumped to `64.99 t/s` (962 ctx, +4.5%) and `70.81 t/s` (7,722 ctx, +4.8%)**, validated across 2,048 generated tokens (`70.85 t/s`, 0 races, bit-identical greedy SHA-256 `e93e061b8b56d038` / `e9ca984c07b3c09d`).

### Phase 2C — Double-Buffered Async Expert Prefill Prefetch (`4c074fa`)
- **Profiling Findings (7,722-tok prefill):**
  - `sched_copy_experts` spent `3,088 ms` waiting on `ids` sync (GPU compute) + `4,429 ms` issuing **93,309** tiny (~771 KiB) pageable HtoD calls interleaved with **95,481** DtoD calls (`15.6 GiB/s` effective, fully serialized with compute).
  - Microbenchmarking R9700 PCIe 5.0 showed separating DtoD and HtoD onto two non-blocking streams reduces copy time from `11.55 ms` → `8.89 ms/tensor` (pageable) / `5.83 ms/tensor` (pinned).
- **Changes:**
  - Added `llama_moe_cache::copy_all_experts_separated()` (`src/llama-moe-cache.{h,cpp}`) and a background-threaded, 2-slot VRAM double-buffered prefetcher (`prefill_prefetch_state` in `src/llama-context.{h,cpp}`) using two dedicated non-blocking HIP copy streams (`dtod_be` + `copy_be`) with GPU-side `ggml_backend_event_t` synchronization and automatic VRAM-headroom fallback (2 slots when free VRAM > `2 × max_tensor + 448 MiB`, else 1 slot).
  - Skipped blocking router-`ids` DtoH sync when `n_tokens * n_expert_used >= 4 * n_expert`.
- **Results:**
  - **2-slot double-buffer (`--moe-cache-mib 21504`):** **865.80 t/s** (962 tok, **+31.8%**) and **1,268.84 t/s** (7,722 tok, **+29.7%** over Control A, beating Control B pinned `1,123.8 t/s` while staying in `35.2 GiB` disjoint RAM!). Long-context `-c 32768` sustained **1,241.8 t/s** @ 7.7K and **1,173.2 t/s** @ 23.3K.
  - **1-slot decode-focused (`--moe-cache-mib 22272`):** **71.38 t/s** decode @ 7,722 ctx (**+11.1%**) and **1,025.65 t/s** prefill @ 7,722 tok with bit-identical greedy parity.
  - *Note on remaining gap vs. Strata's 2,045–2,506 t/s prefill:* Worker copy time in disjoint pageable mode hits `8.73 ms/tensor` (matching our microbenchmark's `8.89 ms/tensor` pageable scattered-span ceiling). Reaching `2,000+ t/s` requires contiguous host-resident cold-expert packing (which Phase 2D unlocks!).

### Phase 2D — Dual-Band Per-Expert Mixed-Precision GGUF Prototype (`cd861cf`)
- **Changes:**
  - Added pure-GGUF dual-band tensor types (`ffn_{gate,up,down}_exps_cold.weight`, `ffn_exp_perm`, `ffn_exp_map_{hot,cold}`) in `src/llama-arch.{h,cpp}`, `src/llama-model.h`, `src/models/qwen4exp.cpp`, zero-sync permanent-VRAM + CPU split dispatch in `src/llama-graph.cpp:build_moe_ffn`, and MoE-cache bypass in `src/llama-moe-cache.cpp`.
  - Created streaming binary GGUF v3 packer [`tools/pack_dual_band.py`](../../tools/pack_dual_band.py) supporting both hot+cold GGUF splicing and single-source splitting.
- **Validation on `Qwen4-35B-A3B` (Unseen 2K Multi-Domain Corpus, `40%` `UD-Q4_K_XL` VRAM + `60%` `GSQ-RCO-IQ3_S` CPU via `-ot _cold=CPU`):**
  - Packed `18.39 GiB` dual-band GGUF (`7.94 GiB` permanent hot VRAM + `7.35 GiB` cold CPU RAM + `3.09 GiB` dense/MTP) in <10s using `profiles/qwen4_35b.epf1`.
  - **Mean KL Divergence vs. `UD-Q4_K_XL`:** **`0.0560 ± 0.0029`** vs. **`0.0847 ± 0.0043`** for uniform `GSQ-RCO-IQ3_S` (**−33.9% KLD reduction!**).
  - **Median KLD:** **`0.0320`** vs. **`0.0474`** (**−32.4%**); **RMS Δp:** **`5.961%`** vs. **`6.828%`**; **PPL:** **`6.0254`** vs. **`6.0369`** (reference `5.9697`).
  - **Speed vs. equal-VRAM (`8 GiB`) dynamic MoE cache:** `1,973.24 t/s` prefill (+2.7%, `-595 MiB` VRAM); static 512-tok profile decode was `43.57 t/s` (no MTP) vs. `54.36 t/s` for adaptive 89.2%-hit dynamic LRU — highlighting that production 122B–230B dual-band builds should calibrate `EPF1` on 50K–100K multi-domain tokens so static hot-band hit rate exceeds 85%.

---

## Git Commits on `strata-disiri`

```
cd861cf moe: add dual-band per-expert mixed-precision GGUF loading and zero-sync GPU/CPU graph dispatch
4c074fa moe-cache & ctx: add double-buffered async expert prefill prefetch on secondary streams
46ec8c2 moe-cache & sched: add pinned host staging ring, pinned ids DtoH, and event sync
16f1561 mtp: support cross-model shared token_embd/output borrowing and guard dense-MTP kpool
6c1bcfc moe-cache: add EPF1 profile pre-warm, disjoint VRAM/RAM MADV_DONTNEED, and pin budget override
218c576 (master) model : fix fused QKV support in qwen4exp (#33853)
```

---

## Operational Status & Guardrails Verified
- **Device:** All runs targeted `--device ROCm0` (R9700) exclusively.
- **Processes & Service:** Zero lingering `llama-server` processes; `disiri-llama-server.service` remains `inactive` (never restarted).
- **Disk Space:** **`97 GiB` free** on `/` (well above the 25 GiB minimum guardrail; temporary 18.4 GiB Phase 2D test GGUF, `.kld` dump, and rejected `shared-Q4_K_M` MTP were removed).
- **Updated Deliverables:**
  - [`scripts/launch_strata_disiri.sh`](../../scripts/launch_strata_disiri.sh)
  - [`handoff/state.json`](../state.json)
  - [`README.md`](../../README.md)
  - [`tools/pack_dual_band.py`](../../tools/pack_dual_band.py)
  - [`handoff/results/FINAL_REPORT.md`](FINAL_REPORT.md)
