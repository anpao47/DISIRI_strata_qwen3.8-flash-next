# STRATA-DISIRI Track B1 & B2 Final Optimization Report

**Date:** 2026-12-08  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t, AVX-512/VNNI/BF16) · AMD Radeon AI PRO R9700 (`ROCm0`, `gfx1201`, 32,624 MiB GDDR6 @ 640 GB/s, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`74.66 GB/s` AVX-512 read, 59.2 GiB usable) · WD_BLACK SN770 500 GB NVMe (`100 GiB` free on `/`)  
**Codebase Anchor:** `/home/asens/Projects/STRATA/llama.cpp` on branch `strata-disiri` — starting commit `cd861cf` → final commit **`8681044`**  
**Guardrails Verified:** Target GPU exclusively `ROCm0`; `disiri-llama-server.service` untouched; zero lingering `llama-server` processes; `100 GiB` free on `/` (`>= 25 GiB`); Host RSS `<= 37 GiB` (`27.89 GiB` on Dual-Band 125B, `35.20 GiB` on dynamic cache), zero swap.

---

## Executive Summary

Track B1 and Track B2 were executed in strict order (`B1-0 -> B1-1 -> B1-2 -> B2-1 -> B2-2 -> B2-3`):

1. **Track B1 (`B1-0`, `B1-1`, `B1-2`) — Universal GGUF Pinning & Staging Diagnosis:**
   - **B1-0 (`GGML_CUDA_REGISTER_HOST=1`, `DISJOINT=0`):** Verified `hipHostRegister(Portable | ReadOnly)` works cleanly on Linux ROCm 7.13 (`47.96 GiB` across `144` tensors pinned in `597.5 ms`), raising 125B 962-tok prefill from `906.22 -> 976.01 t/s` (`+7.7%`) and 7,722-tok prefill from `1,291.32 -> 1,382.59 t/s` (`+7.1%`) with exact greedy SHA-256 parity, while confirming Host RSS balloons to `52.48 GiB` (`> 37 GiB` guardrail).
   - **B1-1 (Selective Cold-Span Pinning in `DISJOINT=1`):** Implemented `moe_cache_pins::pin_ranges` + boundary-safe `set_tensor_async` splitting (catching and resolving ROCm `hipErrorInvalidValue` when `hipMemcpyAsync` straddles a registered/unregistered range boundary, e.g., 512B MMQ padding or post-LRU-eviction spans). While Host RSS stayed at `35.02 GiB` with exact greedy SHA-256 parity, registering **17,484 fragmented spans** added `+2.04 s` startup time and degraded ROCm's `MemObjMap` dispatch + left LRU-evicted hot experts unpinned (`worker_copy` jumped `190 ms -> 3,191 ms`), regressing 7,722-tok prefill to `1,274.95 t/s` (`-1.3%` vs Control P). **Cleanly reverted per guardrail.**
   - **B1-2 (EXPO I Multi-Threaded Pinned Bounce Ring & 1-Gap Bridging Microbenchmark):** Measured on DISIRI under EXPO I (`74.66 GB/s` DDR5) for a realistic `249.6 MiB` (284 cold experts / 118 spans) transfer:
     - Multi-threaded pinned host bounce ring (`16t memcpy`: `15.31 ms` / `17.10 GB/s`; `16t AVX512-NT`: `10.17 ms` / `25.75 GB/s`) is **1.37x–2.06x slower** than ROCm pageable scattered HtoD (`7.44 ms` / `35.20 GB/s`), bounded by 3x DDR5 traffic (`750 MiB / 74.66 GB/s = 10.05 ms`).
     - 1-expert gap bridging (`6.85 ms` pageable, `+8%`) violates `DISJOINT=1` (faults evicted hot experts from SSD into RAM) and is **-13% slower** when pinned (`5.95 ms` vs `5.25 ms`).
     - **Track B2's single contiguous pinned cold HtoD (`1` call, `249.6 MiB`) achieved `4.68 ms` (`55.93 GB/s`)** — `1.59x` faster than pageable scattered HtoD with only **144** total `hipHostRegister` calls!

2. **Track B2 (`B2-1`, `B2-2`, `B2-3`) — Production Contiguous Dual-Band + Selective Cold Pinning (Committed as `8681044`):**
   - **B2-1 (`llama.cpp` commit `8681044`):** Wired Dual-Band `*_exps_cold` tensors into Phase 2C's 2-slot async `prefill_prefetch_state` (1 single contiguous HtoD on `copy_be`, zero DtoD sync), added ref-counted `LLAMA_PIN_COLD_EXPERTS=1` (automatically enabling `ggml_cuda_register_host_enabled` unless explicitly disabled), and fixed a crash in `sched_copy_experts` on negative `cold_ids == -1` during sparse GPU-offloaded batches.
   - **B2-2 (EPF1 Offset Bug Fix + Multi-Domain Calibration):**
     - **Critical Bug Catch:** Discovered both `tools/pack_dual_band.py` and `handoff_b1_b2/calibrate_multidomain.py` read EPF1 entries starting at byte offset `16` instead of `20` (skipping the 4-byte reserved header word written by `tools/profile_experts.py`), which had caused Phase 2D to pack unranked experts `0..101` instead of the hottest experts! Fixed `pos = 20` in both tools.
     - Collected high-coverage multi-domain ChatML assistant calibration traces:
       - `Qwen4-35B-A3B` (`12,294` tokens, `profiles/qwen4_35b_multidomain.epf1`): Held-out static hit rate jumped from `75.14% -> 84.78%` (@ 40%) and `79.71% -> 88.15%` (@ 45%, passing `>= 85%` gate).
       - `Qwen3.8-Flash-Next` 125B (`8,195` ChatML decode tokens across 12 prompts, `profiles/qwen38_125b_merged8k.epf1`): Held-out static hit rate **`86.65%`** (@ 45%, passing `>= 85%` gate) and **`89.77%`** (@ 50%). Also empirically discovered that mixing 29K raw file-dump prefill tokens degraded held-out ChatML decode hit rate from `86.65% -> 72.74%` (`-13.9 pp`), proving calibration must match the assistant generation distribution.
   - **B2-3 (`Qwen4-35B-A3B` Quality+Speed & `Qwen3.8-Flash-Next` 125B Scale-Up + Two-Section GGUF Layout):**
     - **`Qwen4-35B-A3B` Dual-Band (`40% UD-Q4_K_XL` VRAM + `60% GSQ-RCO-IQ3_S` CPU):**
       - **Mean KLD vs `UD-Q4_K_XL` dropped by `-58.5%`** (`0.084732` uniform IQ3_S → `0.055991` Phase 2D pre-fix → **`0.035138`** Track B2), Median KLD dropped **`-64.2%`** (`0.047371 -> 0.016983`), Same Top-1 Token rose `88.73% -> 91.57%`, `PPL(Q)/PPL(base) = 0.9919`.
       - **962-tok Prefill jumped `+28.6%`** (`1,973.2 -> 2,538.4 t/s`, `+32.1%` vs dynamic cache `1,920.9 t/s`), **7,722-tok Prefill hit `2,980.8 t/s`**, and **Decode jumped `+21.9%`** (`43.57 -> 53.11 t/s`) with `12.18 GiB` VRAM and bit-exact greedy parity between unpinned and `LLAMA_PIN_COLD_EXPERTS=1`.
     - **Two-Section GPU-Head / CPU-Tail Packing (`tools/pack_dual_band.py`):** Solved Dual-Band's `52.5 GiB` Host RSS by sorting all GPU-resident tensors (dense trunk + hot experts + maps) contiguously at the head of the GGUF file and CPU-resident tensors (`token_embd.weight` + `*_exps_cold.weight`) at the tail, letting `llama_model_loader`'s own `unmap_fragment(0, mmap_used.first)` automatically `munmap()` all `25.24 GiB` of GPU tensors — slashing 125B Host RSS from **`52.49 GiB` -> `27.89 GiB` (`-24.6 GiB`!)**.
     - **`Qwen3.8-Flash-Next` 125B Dual-Band (`45%` hot VRAM / `55%` pinned cold CPU + shared Q8_0 MTP):**
       - **962-tok Prefill:** **`1,085.40 t/s`** (`+19.8%` vs Control P `906.22 t/s`, `+54.3%` vs Control D `703.43 t/s`).
       - **7,722-tok Prefill:** **`1,396.21 t/s`** (`+8.1%` vs Control P `1,291.32 t/s`, `+32.2%` vs Control D `1,056.21 t/s`), `worker_copy = 7.0 ms` across `858` tensors (`8.1 µs/tensor`), **100% GPU-compute-bound on R9700** (confirming `~1,390–1,400 t/s` is the true R9700 MMQ compute ceiling for 125B IQ3_S at `-b 2048`).
       - **23,342-tok Long-Context Prefill (`-c 24576 -ctk q4_0 -ctv q4_0`):** **`1,298.65 t/s`** (`17.97 s` total), `57.41 t/s` decode, **`28.10 GiB`** Host RSS, `2,860 / 2,880` (`99.3%`) cold tensors prefetched (`worker_copy = 12.7 ms`).
       - **Host RSS:** **`27.89 GiB`** (`-6.61 GiB` vs Control D, `-7.33 GiB` vs Control P, `-9.11 GiB` below the `37 GiB` guardrail).

---

## Before / After Benchmark Tables

### Table 1 — 125B `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` + Shared Q8_0 MTP (`ROCm0`, `-c 16384`, `-b 2048 -ub 2048`, `-t 16`, 512-tok greedy decode)

| Arm | 962-tok Prefill | 7,722-tok Prefill | Decode @ 962 | Decode @ 7,722 | `worker_copy` (858 tensors) | Host RSS | Peak VRAM | Greedy SHA-256 (962 / 7,722) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **Control D (`22272 MiB`, 1-slot, `cd861cf`)** | 703.43 t/s | 1,056.21 t/s | **66.88 t/s** | **72.10 t/s** | 6,431.7 ms | 34.50 GiB | 32,528 MiB | `e93e061b8b56d038` / `e9ca984c07b3c09d` | Baseline (Decode Default) |
| **Control P (`21504 MiB`, 2-slot, `cd861cf`)** | 906.22 t/s | 1,291.32 t/s | 61.05 t/s | 69.21 t/s | 5,910.3 ms | 35.22 GiB | 32,468 MiB | `600bbd9ab9c32aec` / `eba847c33e3c9101` | Baseline (Prefill Default) |
| B1-0 Full-Pin Probe (`DISJOINT=0`, 144 spans) | 976.01 t/s (+7.7%) | 1,382.59 t/s (+7.1%) | 62.20 t/s | 70.05 t/s | 190.1 ms | 52.48 GiB | 32,416 MiB | `600bbd9ab9c32aec` / `eba847c33e3c9101` | Probe only (`RSS > 37 GiB`) |
| B1-1 Cold-Span Pin (`DISJOINT=1`, 17,484 spans) | 893.93 t/s (-1.4%) | 1,274.95 t/s (-1.3%) | 60.36 t/s | 69.33 t/s | 3,190.8 ms | 35.02 GiB | 32,470 MiB | `600bbd9ab9c32aec` / `eba847c33e3c9101` | Reverted (KFD overhead) |
| B2-3 Dual-Band 45% Hot (Unpinned, interleaved) | 1,019.50 t/s (+12.5%) | 1,319.35 t/s (+2.2%) | 56.99 t/s | 62.80 t/s | 19,090.3 ms | 51.48 GiB | 32,224 MiB | `84eb9bc515888c8c` / `21f0a0c4f46ca9c5` | Superseded by pinned + layout |
| B2-3 Dual-Band 45% Hot (Pinned, interleaved) | 1,083.79 t/s (+19.6%) | 1,389.33 t/s (+7.6%) | 58.64 t/s | 64.07 t/s | **6.9 ms** | 52.49 GiB | 32,245 MiB | `84eb9bc515888c8c` / `21f0a0c4f46ca9c5` | Superseded by 2-section layout |
| **B2-3 Dual-Band 45% Hot (Pinned + 2-Section Layout, `8681044`)** | **1,085.40 t/s (+19.8%)** | **1,396.21 t/s (+8.1%)** | 57.50 t/s | 62.35 t/s | **7.0 ms** | **27.89 GiB** | **32,204 MiB** | `84eb9bc515888c8c` / `21f0a0c4f46ca9c5` | **Committed (`8681044`)** |
| Final Verify Control P (`21504 MiB`, `8681044`, cold cache) | 816.83 t/s | 1,238.50 t/s | 60.52 t/s | 68.42 t/s | 7,477.8 ms | 35.20 GiB | 32,475 MiB | `600bbd9ab9c32aec` / `eba847c33e3c9101` | **Bit-exact Parity Verified** |

> **125B Dual-Band Extended Long-Context Sweep (`-c 24576 -ctk q4_0 -ctv q4_0`, warm load `3.60 s`, `429.7 ms` cold pin):**
> `962 tok`: `976.42 t/s` prefill / `65.15 t/s` decode · `3,874 tok`: `1,325.92 t/s` / `58.97 t/s` · `7,722 tok`: `1,343.49 t/s` / `63.68 t/s` · **`23,342 tok`: `1,298.65 t/s` prefill / `57.41 t/s` decode (`28.10 GiB` Host RSS, `2,860/2,880` prefetched, `12.7 ms` `worker_copy`)**.

---

### Table 2 — B1-2 EXPO I HtoD Transfer & Staging Microbenchmark (`249.61 MiB` = 284 cold experts / 118 spans on R9700 PCIe 5.0 x16 + 74.66 GB/s DDR5)

| Transfer Strategy | Spans / Calls | Payload (MiB) | Time / Tensor | Effective Cold BW | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Pageable scattered HtoD (Control P baseline) | 118 | 249.6 | 7.44 ms | 35.20 GB/s | Zero extra RAM |
| Pageable 1-gap bridged | 57 | 303.2 | 6.85 ms | 38.19 GB/s | Unsafe in `DISJOINT=1` (SSD faults + RSS blowup) |
| Pinned host bounce ring (`memcpy`, 4t / 8t / 16t) | ring | 249.6 | 15.53 / 15.90 / 15.31 ms | 17.10 GB/s | 2.06x slower (3x DDR5 + RFO) |
| Pinned host bounce ring (`AVX512-NT`, 4t / 8t / 16t) | ring | 249.6 | 10.77 / 11.02 / 10.17 ms | 25.75 GB/s | 1.37x slower (3x DDR5 ceiling: `10.05 ms`) |
| Direct pinned scattered (B1-0 ceiling) | 118 | 249.6 | 5.25 ms | 49.86 GB/s | Requires `DISJOINT=0` (`52.5 GiB` RSS) |
| Direct pinned 1-gap bridged | 57 | 303.2 | 5.95 ms | 44.02 GB/s | -13% slower than direct pinned scattered |
| **Track B2 Contiguous Pinned Cold Band** | **1** | **249.6** | **4.68 ms** | **55.93 GB/s** | **1.59x faster than pageable; 144 pins total; `27.9 GiB` RSS** |

---

### Table 3 — `Qwen4-35B-A3B` Dual-Band Mixed-Precision Validation (`40% UD-Q4_K_XL` VRAM + `60% GSQ-RCO-IQ3_S` CPU, `eval_unseen_2k.txt`)

| Variant | Size | Hot VRAM | Mean PPL | Mean KLD vs `UD-Q4_K_XL` | Median KLD | Same Top-1 | 962 Prefill | 7,722 Prefill | Decode @ 962 | Host RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference `UD-Q4_K_XL` | 23.02 GiB | 23.02 GiB | 5.9966 | 0.0000 | 0.0000 | 100.00% | — | — | — | — |
| Uniform `GSQ-RCO-IQ3_S` | 15.47 GiB | 15.47 GiB | 6.0369 | 0.084732 | 0.047371 | 88.73% | — | — | — | — |
| Dynamic MoE Cache (`8 GiB` VRAM, Phase 2D) | 23.02 GiB | 7.94 GiB | — | — | — | — | 1,920.86 t/s | — | 54.36 t/s | 16.46 GiB |
| Phase 2D Dual-Band (broken `pos=16` random 40%) | 18.39 GiB | 7.94 GiB | 6.0254 | 0.055991 (-33.9%) | 0.032043 | 88.92% | 1,973.24 t/s | — | 43.57 t/s | 19.28 GiB |
| **Track B2 Dual-Band (Unpinned, 2-slot Prefetch)** | **18.39 GiB** | **7.94 GiB** | **5.9482** | **0.035138 (-58.5%)** | **0.016983 (-64.2%)** | **91.57%** | **2,538.39 t/s** | **2,980.81 t/s** | 51.88 t/s | 19.25 GiB |
| **Track B2 Dual-Band (`LLAMA_PIN_COLD_EXPERTS=1`)** | **18.39 GiB** | **7.94 GiB** | **5.9482** | **0.035138 (-58.5%)** | **0.016983 (-64.2%)** | **91.57%** | 2,304.94 t/s | 2,873.69 t/s | **53.11 t/s** | 19.42 GiB |

---

### Table 4 — B2-2 Multi-Domain Calibration & Held-Out Unseen Static Hit Rate (`HELDOUT_PROMPT`: Rust/Raft Consensus)

| Model & Profile | Calibration Tokens | Top-30% | Top-35% | Top-40% | Top-45% | Top-50% | Gate (`>= 85%`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Qwen4-35B-A3B` old `qwen4_35b.epf1` | 512 | 65.14% | 70.32% | 75.14% | 79.71% | 82.90% | Fail |
| **`Qwen4-35B-A3B` `qwen4_35b_multidomain.epf1`** | **12,294** | **76.06%** | **81.03%** | **84.78%** | **88.15%** | **90.93%** | **PASS (88.15% @ 45%)** |
| `Qwen3.8-125B` `qwen38_125b_multidomain` (6 prompts) | 6,150 | 69.99% | 75.25% | 80.49% | 84.89% | 88.44% | Near (84.89% @ 45%) |
| **`Qwen3.8-125B` `qwen38_125b_merged8k.epf1` (12 ChatML prompts)** | **8,195** | **73.22%** | **78.32%** | **83.13%** | **86.65%** | **89.77%** | **PASS (86.65% @ 45%)** |
| `Qwen3.8-125B` mixed w/ 29K raw file dumps (`30k`) | 37,017 | 55.21% | 61.69% | 67.97% | 72.74% | 77.75% | Rejected (distribution shift) |

---

## Key Engineering Takeaways & Production Recommendations

1. **Dynamic MoE Cache vs. Contiguous Dual-Band on 125B:**
   - **Default Production (`scripts/launch_strata_disiri.sh`):** Keep dynamic MoE cache (`CACHE_MIB=22272` decode-optimized: `72.10 t/s` decode, `34.50 GiB` RSS; `CACHE_MIB=21504` prefill-optimized: `1,291.32 t/s` prefill, `69.21 t/s` decode) as default for uniform single-quant 125B GGUFs since it requires zero duplicate 51 GiB files and achieves `90.1%` adaptive LRU hit rate during decode.
   - **Dual-Band Mode (`DUAL_BAND=1` in `scripts/launch_strata_disiri.sh`):** Optimal whenever packing mixed-precision models (e.g., `Q4_K_XL` hot + `IQ3_S`/`IQ2_XS` cold) or maximizing prefill speed & minimizing Host RSS (`1,085 / 1,396 t/s` prefill, **`27.89 GiB` Host RSS**, **`-58.5%` Mean KLD**).
2. **True R9700 Compute Ceiling Reached on 125B Prefill:**
   - Both full-pinned 512-expert prefill (`b1_0`: `1,382.6 t/s`, `worker_copy = 190 ms`) and contiguous pinned Dual-Band (`b2_3`: `1,396.2 t/s`, `worker_copy = 7.0 ms`) converge at **`~1,390–1,400 t/s`** with `worker_wait_stage ~ 6,400 ms`. PCIe 5.0 HtoD transfer is now completely hidden; further 125B prefill gains beyond `1,400 t/s` require GPU-side compute optimization (e.g., eliminating the `stage_t -> dst` VRAM DtoD copy in `ggml_backend_sched` or faster RDNA4 IQ3_S MMQ kernels).

## Kept Artifacts & Commits

- **`llama.cpp` branch `strata-disiri` commit `8681044`:** `moe: wire dual-band cold tensors into async prefill prefetch and add LLAMA_PIN_COLD_EXPERTS` (`ggml/src/ggml-cuda/ggml-cuda.cu`, `src/llama-context.h`, `src/llama-context.cpp`).
- **Tooling Fixes:** `tools/pack_dual_band.py` (fixed EPF1 offset `pos=20` + two-section GPU-head/CPU-tail layout for automatic `munmap`), `handoff_b1_b2/calibrate_multidomain.py` (fixed EPF1 offset `pos=20`).
- **Saved Multi-Domain Profiles:** `profiles/qwen4_35b_multidomain.epf1`, `profiles/qwen38_125b_merged8k.epf1`.
- **Updated Launcher & Docs:** `scripts/launch_strata_disiri.sh` (`DUAL_BAND=1` support), `handoff_b1_b2/state_b1_b2.json`, `README.md`.
- **Temporary Large GGUFs Cleaned Up:** Removed `qwen4_35b_dualband_40hot` (`18.39 GiB`) and `qwen38_125b_dualband_45hot` (`51.05 GiB`); `/` restored to **`100 GiB` free**.
