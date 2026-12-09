# STRATA-DISIRI Track C Final Optimization Report

**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`74.66 GB/s` read)  
**Branch:** `strata-disiri` (`llama.cpp` HEAD **`e3531f3`**, tagged `strata-disiri-track-c`, 4 clean Track C commits over Track B1/B2 anchor `8681044`)  
**Guardrails Verified:** `--device ROCm0` exclusively · `disiri-llama-server.service` untouched · zero lingering `llama-server` processes · Host RSS `<= 37 GiB` on all production configs · `92 GiB` free on `/` (`>= 25 GiB` maintained throughout, including persistent `54.30 GiB` Option 5A Mixed-Precision 125B GGUF) · exact greedy SHA-256 parity on all engine changes · `llama-perplexity --kl-divergence` verified on C2, C4, C5B & C5A (`-74.9%` KLD on 125B).

---

## Executive Summary

Track C resolved DISIRI's "split personality" between Dynamic MoE Cache (fast decode, slower prefill, high RSS) and Dual-Band (fast prefill, low RSS, slower decode). **Fused Dual-Band (`C1 + C2 + C3`) now simultaneously holds BOTH the fastest decode AND the fastest prefill on 125B `Qwen3.8-Flash-Next` at `6.4 GiB` lower Host RSS:**

| 125B `Qwen3.8-Flash-Next` Arm | 962 Prefill | 7,722 Prefill | Decode @ 962 | Decode @ 7,722 | Host RSS | Peak VRAM | Parity Gate (`temp=0`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Baseline Control D (`8681044`, `22272 MiB`, `n=4`)** | 703.43 t/s | 1,056.21 t/s | 66.88 t/s | 72.10 t/s | 34.50 GiB | 32,528 MiB | `e93e061b8b56d038` / `e9ca984c07b3c09d` |
| **Baseline Control P (`8681044`, `21504 MiB`, `n=4`)** | 906.22 t/s | 1,291.32 t/s | 61.05 t/s | 69.21 t/s | 35.22 GiB | 32,468 MiB | `600bbd9ab9c32aec` / `eba847c33e3c9101` |
| **Baseline Control DB (`8681044`, `45%` Dual-Band, `n=4`)** | 1,085.40 t/s | 1,396.21 t/s | 57.50 t/s | 62.35 t/s | 27.89 GiB | 32,204 MiB | `84eb9bc515888c8c` / `21f0a0c4f46ca9c5` |
| **C0 Dynamic Cache Decode (`22272 MiB`, `n=3`)** | 711.75 t/s | 1,053.38 t/s | 68.17 t/s | 75.44 t/s | 33.93 GiB | 32,519 MiB | `90.76%` hit (+0.63 pp), zero code |
| **C0 Dynamic Cache Prefill (`21504 MiB`, `n=3`)** | 861.09 t/s | 1,291.41 t/s | 69.40 t/s | 72.10 t/s | 35.20 GiB | 32,459 MiB | `+13.7%` 962 decode, zero code |
| **C3 Fused Dual-Band (`45%` hot, `n=4`, C1+C2+C3)** | **1,208.59 t/s** | **1,549.80 t/s** | **71.22 t/s** | **78.04 t/s** | **28.10 GiB** | 32,609 MiB | **EXACT** `84eb9bc515888c8c` / `21f0a0c4f46ca9c5` |
| **C3 Fused Dual-Band (`45%` hot, `n=3`, C1+C2+C3)** | 1,194.11 t/s | 1,526.69 t/s | **75.05 t/s** | 75.17 t/s | **28.08 GiB** | 32,584 MiB | `+30.5%` 962 decode vs Control DB |
| **C4 Fused Dual-Band (`40%` hot, 3-slot zero-copy, `-ub 2048`)** | **1,385.56 t/s** | **1,613.59 t/s** | 68.98 t/s | 75.16 t/s | 30.16 GiB | **30,966 MiB** | `570/570` zero-copy, 3 slots × 510 MiB |
| **C4 Fused Dual-Band (`40%` hot, 3-slot zero-copy, `-ub 4096` Q4-KV)** | 1,373.20 t/s | **1,648.93 t/s** | 69.88 t/s | 70.83 t/s | 30.68 GiB | 32,561 MiB | `+56.1%` prefill vs Control D |
| **C4 Hybrid Dual-Band (`40%` hot + `2048 MiB` warm cache, `n=4`)** | 1,185.67 t/s | 1,522.06 t/s | 66.70 t/s | 75.62 t/s | 30.31 GiB | 32,493 MiB | `34.25%` warm cold-hit (`~89.5%` total VRAM) |
| **C5A Mixed-Precision Dual-Band (`35% UD-IQ4_XS + 65% IQ3_S`, `ROCm_Host`, `n=3`)** | **1,269.65 t/s** | **1,508.73 t/s** | **74.67 t/s** | **71.03 t/s** | **32.58 GiB** | **31,761 MiB** | **`-74.9%` KLD vs `IQ3_S`**, `570/570` 3-slot zero-copy |
| **Final Regression Check (`e3531f3`, Control D `n=4`)** | 699.02 t/s | 1,058.50 t/s | 66.71 t/s | 72.93 t/s | 33.99 GiB | 32,536 MiB | **EXACT** `e93e061b8b56d038` / `e9ca984c07b3c09d` |
| **Final Regression Check (`e3531f3`, Control P `n=4`)** | 862.55 t/s | 1,299.57 t/s | 60.93 t/s | 68.31 t/s | 35.20 GiB | 32,479 MiB | **EXACT** `600bbd9ab9c32aec` / `eba847c33e3c9101` |

**Headline Gains vs Track B1/B2 Starting Baselines (`8681044`):**
- **125B Decode @ 7,722 ctx:** `62.35 → 78.04 t/s` (**`+25.2%`** vs Control DB; **`+8.2%`** over Control D `72.10 t/s`) at `28.10 GiB` RSS.
- **125B Decode @ 962 ctx:** `57.50 → 75.05 t/s` (**`+30.5%`** vs Control DB; **`+12.2%`** over Control D `66.88 t/s`).
- **125B Prefill @ 7,722 ctx:** `1,396.21 → 1,613.59 t/s` (`-ub 2048`, **`+15.6%`**) and **`1,648.93 t/s`** (`-ub 4096` Q4-KV, **`+18.1%`** vs Control DB, **`+56.1%`** vs Control D).
- **125B Mixed-Precision Option 5A (`35% UD-IQ4_XS` hot VRAM + `65% IQ3_S` cold `ROCm_Host`, `54.30 GiB`):** Cut KL divergence vs full `UD-IQ4_XS` by **`-74.9%`** (`0.090165 → 0.022655`, `Same top-1 = 94.22%`, `PPL = 5.5178` vs `UD-IQ4_XS` `5.5481` / `IQ3_S` `5.7967`), while running **3-slot zero-copy prefill** (`1,269.65 / 1,517.94 t/s`), **`74.67 / 71.03 t/s`** decode (`70.67%` MTP acceptance @ `n=3`), `32.58 GiB` Host RSS, and `29.84 s` load time.
- **35B Mixed-Precision Dual-Band (`40% UD-Q4_K_XL + 60% IQ3_S`):** Prefill `2,538 / 2,981 → 2,887 / 3,216 t/s`, decode `53.11 / 49.31 → 60.18 / 56.91 t/s` (`+13.3% / +15.4%`), with **`Mean KLD = 0.029303`** vs `UD-Q4_K_XL` (`-65.4%` vs uniform `IQ3_S`, `Same top-1 = 92.35%`).

---

## Step-by-Step Breakdown

### Step C0 — Zero-Code Parameter Sweeps

#### 1. MTP Draft Depth & Confidence Cutoff Sweep (Commit `8681044`)

| Label | Cache MiB | `n_max` | `p_min` | 962 Prefill | 7.7K Prefill | Decode @ 962 | Decode @ 7.7K | Draft Acc (7.7K) | Hit % | Host RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| `c0_mtp_d_n2_p00` | 22272 | 2 | 0.00 | 711.44 t/s | 1,060.53 t/s | 61.47 t/s | 64.62 t/s | 306/409 (74.8%) | 90.78% | 33.90 GiB |
| **`c0_mtp_d_n3_p00`** | **22272** | **3** | **0.00** | **711.75 t/s** | **1,053.38 t/s** | **68.17 t/s** | **75.44 t/s** | **349/484 (72.1%)** | **90.76%** | **33.93 GiB** |
| `c0_mtp_d_n4_p00` | 22272 | 4 | 0.00 | 711.63 t/s | 1,056.15 t/s | 67.35 t/s | 72.85 t/s | 372/551 (67.5%) | 90.13% | 34.45 GiB |
| `c0_mtp_d_n5_p00` | 22272 | 5 | 0.00 | 712.58 t/s | 1,058.15 t/s | 68.76 t/s | 68.60 t/s | 374/678 (55.2%) | 90.46% | 34.47 GiB |
| `c0_mtp_d_n6_p00` | 22272 | 6 | 0.00 | 704.06 t/s | 1,046.08 t/s | 58.99 t/s | 68.30 t/s | 383/760 (50.4%) | 90.37% | 34.70 GiB |
| `c0_mtp_d_n6_p05` | 22272 | 6 | 0.05 | 704.41 t/s | 1,042.66 t/s | 59.21 t/s | 68.46 t/s | 383/760 (50.4%) | 90.37% | 34.71 GiB |
| `c0_mtp_d_n6_p10` | 22272 | 6 | 0.10 | 708.37 t/s | 1,049.17 t/s | 59.41 t/s | 68.30 t/s | 383/760 (50.4%) | 90.37% | 34.71 GiB |
| `c0_mtp_d_n6_p50` | 22272 | 6 | 0.50 | 704.88 t/s | 1,052.12 t/s | 60.53 t/s | 70.45 t/s | 379/553 (68.5%) | 90.29% | 34.21 GiB |
| `c0_mtp_d_n8_p10` | 22272 | 8 | 0.10 | 705.90 t/s | 1,049.59 t/s | 49.94 t/s | 58.50 t/s | 400/887 (45.1%) | 90.00% | 35.15 GiB |
| **`c0_mtp_p_n3_p00`** | **21504** | **3** | **0.00** | **861.09 t/s** | **1,291.41 t/s** | **69.40 t/s** | **72.10 t/s** | **341/509 (67.0%)** | **89.72%** | **35.20 GiB** |
| `c0_mtp_p_n4_p00` | 21504 | 4 | 0.00 | 857.40 t/s | 1,293.63 t/s | 61.20 t/s | 69.31 t/s | 365/577 (63.3%) | 90.02% | 35.21 GiB |
| `c0_mtp_p_n5_p00` | 21504 | 5 | 0.00 | 858.03 t/s | 1,290.02 t/s | 66.32 t/s | 69.39 t/s | 377/667 (56.5%) | 90.02% | 35.73 GiB |

**Key Findings:**
- Counterintuitively, **`n_max=3` beat `n_max=4..8` on dynamic MoE cache**: each extra speculative token widens the verification microbatch (`ubatch = n_max + 1`), activating additional unique cold experts on CPU (`misses` rose from `44,498` @ `n=3` to `54,048` @ `n=6` and `58,709` @ `n=8`, where `ubatch=9 > 8` also exits the small-batch bucket).
- `p_min=0.05` and `0.10` had zero effect because `common_speculative_impl_draft_mtp` restricts draft sampling to `top_k=10` softmax, flooring top-1 probability at `0.10`; `p_min=0.50` did prune drafts (`760 → 553`) and recovered `+2.15 t/s` over `n=6, p=0` (`70.45 t/s`), though `n=3` remained faster (`75.44 t/s`).
- Note that after C3 hid CPU cold-expert latency behind GPU `hot_out`, `n_max=4` retook the crown on Dual-Band 7.7K decode (`78.04 t/s` vs `75.17 t/s`), so `scripts/launch_strata_disiri.sh` now defaults to `DRAFT_MAX=3` for dynamic cache and `DRAFT_MAX=4` for Dual-Band.

#### 2. Prefill Microbatch Sweep (`-b 4096 -ub 4096`)
- On dynamic cache at `21504 MiB`, `-ub 4096` OOM'd on the 7.7K prompt (`ROCm0` compute scratch grew from `953 MiB` to `1,875 MiB`). At `19456 MiB`, `-ub 4096` pushed 7.7K prefill to **`1,570.06 t/s`** (`+21.6%` vs `1,291 t/s`), but pushed dynamic-cache Host RSS to `39.14 GiB` (`> 37 GiB` guardrail).
- On Dual-Band (`40%` hot, `q4_0` KV cache in C4), `-b 4096 -ub 4096` fit cleanly inside `32,561 MiB` VRAM and **`30.68 GiB` Host RSS**, reaching **`1,648.93 t/s`** on 7.7K prefill!

---

### Step C1 — Zero-Copy `stage_buf` Pointer Aliasing (Commit `a9fc2e1`)

**Implementation:**
- Added `ggml_backend_sched_set_post_split_callback` in `ggml/include/ggml-backend.h` and `ggml/src/ggml-backend.cpp` (invoked unconditionally after each split graph enqueue, even on error return).
- In `src/llama-context.cpp` (`prefill_prefetch_state`):
  - Upgraded staging ring to **3 slots** when `free_vram > 768 MiB + 3 * max_bytes` (so split `k-1` reading `slot 0` and split `k` reading `slot 1` never block `worker` writing `slot 2`!), falling back cleanly to 2 slots or 1 slot.
  - Sized `stage_buf` using `ggml_backend_buft_get_alloc_size(dev_buft, t)` and asynchronously zero-filled trailing `MATRIX_ROW_PADDING` bytes on `copy_be` (critical fix for `ffn_down_exps` where `ne[0]=640`, `640 % 512 = 128`, preventing ROCm MMQ out-of-bounds reads).
  - Replaced blocking host `ggml_backend_event_synchronize(ev_stage_free)` with GPU-side `ggml_backend_event_wait(copy_be/dtod_be, ev_stage_free)` (subsequently moved to the main thread in `launch_next` in `873e2ba` to eliminate a HIP graph capture race under `llama-perplexity`).
  - Auto-gated zero-copy aliasing (`LLAMA_PREFILL_ZEROCOPY`, default `1`) to `n_slots >= 3 || !has_dtod` so 2-slot pageable dynamic cache (Control P) suffers zero regression while pinned Dual-Band and 3-slot rings get 100% zero-copy.

**Verified A/B Results:**
- **125B Dual-Band (`45%` hot, unfused):**
  - `LLAMA_PREFILL_ZEROCOPY=0`: `1,089.02 t/s` (962) / `1,442.10 t/s` (7.7K)
  - `LLAMA_PREFILL_ZEROCOPY=1` (`3 slots`, `858/858` zero-copy): **`1,178.54 t/s`** (`+8.6%` vs baseline) / **`1,520.60 t/s`** (`+8.9%` vs baseline), **exact SHA-256** (`84eb9bc515888c8c` / `21f0a0c4f46ca9c5`), `worker_copy = 7.6 ms`, `main_wait_worker = 5.8 ms`.
- **35B Dual-Band (`40% Q4_K_XL + 60% IQ3_S`):** `2,143 / 2,764 → 2,265 / 2,854 t/s` (`+5.7% / +3.3%`), exact SHA-256 (`5732247c99611192` / `592125e2b9bc4afb`).
- **Control P & Control D:** Exact SHA-256 parity preserved (`600bbd9ab9c32aec`/`eba847c33e3c9101` and `e93e061b8b56d038`/`e9ca984c07b3c09d`).

---

### Step C2 — Fused `ffn_gate_up_exps` (Hot + Cold) (Commit `873e2ba`)

**Implementation:**
- Added `LLM_TENSOR_FFN_GATE_UP_EXPS_COLD` (`"blk.%d.ffn_gate_up_exps_cold"`) in `src/llama-arch.{h,cpp}`, `layer.ffn_gate_up_exps_cold` in `src/llama-model.h`, optional loading in `src/models/qwen4exp.cpp`, graph dispatch in `src/llama-graph.cpp`, and pinning/prefetch registration in `src/llama-context.cpp`.
- Added `--fuse-gate-up` to `tools/pack_dual_band.py`: checks per-layer matching quant type & dims independently for hot and cold bands, interleaving `[expert_e_gate_bytes || expert_e_up_bytes]` into `ffn_gate_up_exps[_cold].weight`. Verified 100% byte-exact packing across all 40 layers (35B) and 48 layers (125B).

**Quality & Speed Validation:**
- **`Qwen4-35B-A3B` (`40% UD-Q4_K_XL + 60% IQ3_S`, `eval_unseen_2k.txt`, 4 chunks vs `UD-Q4_K_XL` reference `PPL = 5.9912`):**
  - Unfused Dual-Band: `PPL = 5.9247`, `Mean KLD = 0.029951`, `Median KLD = 0.016333`, `Same top-1 = 91.863%`.
  - **Fused Dual-Band:** `PPL = 5.9338`, **`Mean KLD = 0.029303`** (`-0.000648` better than unfused!), **`Median KLD = 0.015497`**, **`Same top-1 = 92.353%`** (zero NaNs).
  - Speed (pre-C3): `2,265 / 2,854 → 2,360 / 2,943 t/s` (`+4.2% / +3.1%`), cutting prefetches `696 → 462` (`-33%`).
- **`Qwen3.8-125B` (`45%` hot, `48/48` layers fused):**
  - Prefill climbed to **`1,191.36 / 1,549.80 t/s`** (`+11.0%` vs Control DB), cutting prefetches `858 → 570` and pinned tensors `144 → 96`, with **bit-exact greedy SHA-256 parity** (`84eb9bc515888c8c` / `21f0a0c4f46ca9c5`).

---

### Step C3 — Dual-Band Decode Fast Path (Commit `11c3f2f`)

**Root Cause & Implementation:**
- `GGML_SCHED_PROFILE` showed `prefetch=0/0` and `nonweight_copy=15,675 ms` on Dual-Band decode because `cur`, `cold_ids`, and `hot_out` lived in the **same** GPU split, preventing `ggml_backend_sched_prefetch_inputs()` from prefetching `cur` + `cold_ids` to CPU before `hot_out` ran.
- **Fix 1 (`ggml/src/ggml-cpu/ggml-cpu.c`):** Added all-negative-IDs early exit in `ggml_compute_forward_mul_mat_id` (parallel zero-fill of `dst` and immediate return, skipping `src1` quantization, row-count clears, and the 16-thread `ggml_barrier` when a layer hits 100% VRAM hot experts).
- **Fix 2 (`src/llama-graph.cpp` + `ggml/src/ggml-backend.cpp`):** Expanded `hot_ids` and `cold_ids` before `hot_out`, and added a pre-scan in `ggml_backend_sched_split_graph` (`LLAMA_DUALBAND_OVERLAP=1`, default on) that starts a fresh GPU split at a GPU `MUL_MAT_ID` whose `src[1]` base is shared with a CPU `MUL_MAT_ID` and was written in the current split. That lets `ggml_backend_sched_prefetch_inputs()` immediately stream `cur` + `cold_ids` to CPU before `hot_out` launches, running CPU `cold_out` **100% concurrently** with GPU `hot_out`.

**Verified A/B Results (`GGML_SCHED_PROFILE=1`):**
- `prefetch` calls jumped **`0/0` → `14,112 / 28,224`**, cutting `nonweight_copy` by **`-2,575 ms`** (`15,675 → 13,100 ms`).
- **125B Fused Dual-Band (`45%` hot, `n_max=4`):** Decode jumped `58.95 / 63.06 →` **`71.22 / 78.04 t/s`** (**`+20.8% / +23.8%`**, **`+25.2%`** over Control DB `62.35 t/s`!), **bit-exact SHA-256** (`84eb9bc515888c8c` / `21f0a0c4f46ca9c5`), `28.10 GiB` RSS.
- **125B Fused Dual-Band (`45%` hot, `n_max=3`):** Decode jumped to **`75.05 t/s`** @ 962 (**`+30.5%`** over Control DB!) and `75.17 t/s` @ 7.7K.
- **35B Fused Dual-Band:** Prefill jumped `2,360 / 2,943 →` **`2,887.30 / 3,215.51 t/s`**; decode jumped `51.23 / 49.15 →` **`60.18 / 56.91 t/s`** (`+17.5% / +15.8%`), exact SHA-256 (`b80a37e3236f5e36` / `ca7a8cfa072b2877`).

---

### Step C4 — Hybrid Dual-Band + Mini Dynamic Warm Cache (Commit `e3531f3`)

**Implementation:**
- Updated `llama_moe_cache_layer_experts` and `llama_moe_cache::impl` (`src/llama-moe-cache.cpp`) to wrap ONLY `*_exps_cold` tensors when `--moe-cache-mib > 0` on a Dual-Band model, mapping original router IDs (`0..N-1`) through `ffn_exp_map_cold` so hot experts stay permanently `-1` in `slot_map`/`cpu_map` while trending cold experts dynamically populate the `1–2 GiB` VRAM LRU bank.
- Added `prewarm_dual_band_cold()`: auto-populates 100% of warm slots at startup (~64–93 ms) from indices `0, 1, 2...` of `*_exps_cold` (already sorted hottest-first by `pack_dual_band.py`).
- Updated `src/llama-graph.cpp` (`hot_out + warm_out` on GPU overlapped with `cold_cpu_out` on CPU for `ubatch <= 32`) and `src/llama-context.cpp` (bypasses warm-cache scatter/gather during prefill so `*_exps_cold` retains single-DMA contiguous pinned zero-copy prefetch). Strictly opt-in (`--moe-cache-mib 0` leaves pure zero-sync Dual-Band completely untouched).

**Verified Results:**
- **Decode KLD Parity (`35B`, `-b 4 -ub 4`):** `PPL(Q)/PPL(base) = 0.9990`, `Median KLD = 0.0064`, `Same top-1 = 98.43%` (within CPU↔GPU FP32 rounding floor).
- **35B Hybrid (`40%` hot + `1536 MiB`):** Auto-prewarmed `1,180` slots in `64.7 ms`; **`64.88%` warm-cache hit rate** on cold traffic (`~94.7%` total VRAM hit rate); prefill stayed `462/462` zero-copy (`2,392 / 2,972 t/s`).
- **125B `40%` Hot Dual-Band + Hybrid:**
  - Pure `40%` hot unlocked **3-slot zero-copy prefetch** (`3 × 510 MiB` in `3,978 MiB` free VRAM), hitting **`1,385.56 / 1,613.59 t/s`** prefill (`-ub 2048`) and **`1,648.93 t/s`** (`-ub 4096` Q4-KV), `75.16 t/s` decode, `30.16 GiB` RSS.
  - Hybrid `40% + 2048 MiB` achieved **`34.25%` warm-cache hit rate** on cold experts (`~89.5%` total VRAM hit rate) and **`75.62 t/s`** decode (`+0.46 t/s` over pure 40%, `30.31 GiB` RSS).
  - Hybrid `40% + 1536 MiB` achieved `27.03%` warm-cache hit rate while retaining 3-slot zero-copy prefill (**`1,379.48 / 1,606.63 t/s`**).
  - **Architecture Insight:** Because C3's overlapped pure Dual-Band (`45%` hot) eliminates `llama_moe_cache::copy()`'s `~526 us/layer` DtoH sync and reaches **`78.04 t/s`**, pure C3 Dual-Band is fastest for in-distribution ChatML workloads, while opt-in C4 Hybrid shines on strongly off-distribution domains where static EPF1 hit rates drop.

---

## Step C5 (Option 5B Completed) — `CPU_REPACK` vs `ROCm_Host` vs Pinned-`mmap` & Cold-Quant Trade-Off

Executed **Option 5B** (zero downloads; `tmp_5b` cleaned after benchmarking, **`100 GiB` free on `/`**) on `Qwen4-35B-A3B` Fused Dual-Band (`40% UD-Q4_K_XL` hot VRAM untouched, `60% *_exps_cold.weight` selectively quantized via `llama-quantize --tensor-type-file` to `Q4_0` and `Q2_K`):

| Cold Quant | Loading Mode | Host Buffer | 962 Prefill | 7,722 Prefill | Decode @ 962 | Decode @ 7,722 | Host RSS | Mean KLD vs `Q4_K_XL` | Same Top-1 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q4_0` (`10.15 GiB`) | Pinned `mmap` (`-lzm on`, `PIN=1`) | `CPU_Mapped` (80 pins) | 2,232.21 t/s | 2,889.51 t/s | 58.99 t/s | 57.55 t/s | 21.64 GiB* | `0.026741` | `93.43%` |
| **`Q4_0` (`10.15 GiB`)** | **`--load-mode none` (Winner)** | **`ROCm_Host` (1 slab)** | **2,954.19 t/s** | **3,304.57 t/s** | **60.26 t/s** | **58.43 t/s** | **11.83 GiB** | **`0.026741`** (exact SHA) | **`93.43%`** |
| `Q4_0` (`10.15 GiB`) | `--load-mode none --no-host` | `CPU_REPACK` (`q4_0_8x8`) | 1,238.97 t/s | 1,076.92 t/s | 59.66 t/s | 57.84 t/s | 12.01 GiB | `0.026741` | `93.43%` |
| `Q2_K` (`5.92 GiB`) | Pinned `mmap` (`-lzm on`, `PIN=1`) | `CPU_Mapped` (80 pins) | 1,187.01 t/s | 1,454.95 t/s | 60.02 t/s | 57.19 t/s | 17.40 GiB* | `0.070211` | `89.12%` |
| **`Q2_K` (`5.92 GiB`)** | **`--load-mode none`** | **`ROCm_Host` (1 slab)** | **1,269.24 t/s** | **1,511.79 t/s** | **61.72 t/s** | **59.37 t/s** | **7.60 GiB** | **`0.070211`** (exact SHA) | **`89.12%`** |
| `Q2_K` (`5.92 GiB`) | `--load-mode none --no-host` | `CPU_REPACK` (`q2_K_8x8`) | 1,150.17 t/s | 992.73 t/s | 60.96 t/s | 58.67 t/s | 7.78 GiB | `0.070211` | `89.12%` |

*(Note: `*` `llama-quantize` rewrites tensors alphabetically rather than two-section GPU-head/CPU-tail, so `mmap` kept GPU pages mapped in RSS, whereas `--load-mode none` allocated only the cold band in RAM.)*

### Key Option 5B Conclusions
1. **Do NOT use `CPU_REPACK` (`--no-host`) on DISIRI Dual-Band:** `CPU_REPACK` layouts cannot run on `ROCm0`, forcing prefill onto CPU and collapsing 7.7K prefill by **`-67.4%`** on `Q4_0` (`3,304.57 → 1,076.92 t/s`) and **`-34.3%`** on `Q2_K` (`1,511.79 → 992.73 t/s`), while offering **zero decode advantage** over `ROCm_Host` (`59.66` vs `60.26 t/s` on `Q4_0`; `60.96` vs `61.72 t/s` on `Q2_K`) because C3 already hides CPU cold GEMV behind GPU `hot_out` and Zen 5 cold decode is DDR5-bandwidth-bound (~75 GB/s).
2. **`--load-mode none` (`ROCm_Host` Contiguous Pinned Slab) Beats `mmap` + `LLAMA_PIN_COLD_EXPERTS=1` Across the Board:** Loading `*_exps_cold` into one contiguous `hipHostMalloc` (`ROCm_Host`) slab pushed 35B `Q4_0` cold prefill to a new record of **`3,304.57 t/s`** (`+14.4%` @ 7.7K, `+32.3%` @ 962 vs 80-tensor `hipHostRegister` on `mmap`), lifted decode to **`60.26 / 58.43 t/s`**, kept Host RSS minimal (**`11.83 GiB`**), and preserved **bit-exact greedy SHA-256 parity** (`c909c9b71dbaf140` / `4264ca820a96f79e`).
3. **Avoid `Q2_K` Cold Bands on RDNA4 (`gfx1201`):** `Q2_K` hit a 2.2× slower ROCm0 MMQ prefill kernel (`1,512 t/s` vs `3,305 t/s` `Q4_0` and `3,216 t/s` `IQ3_S`) and degraded KLD (`0.0702` vs `IQ3_S` `0.0293` and `Q4_0` `0.0267`). Future large-model mixed-precision builds (Options 5A/5C, if approved later) should pair `Q4_K_M`/`UD-Q4_K_XL` hot VRAM with **`IQ3_S`/`IQ2_XS`/`Q4_0` cold in `ROCm_Host` (`--load-mode none`)**.

### Step C5 (Option 5A + 125B `ROCm_Host` A/B Completed) — True Mixed-Precision 125B Production Build

#### 1. 125B `IQ3_S` (`45%`-Hot Fused Dual-Band) Same-Session `ROCm_Host` vs Pinned-`mmap` A/B
Using `--load-mode none -lzm on` loads `*_exps_cold.weight` into a single contiguous `hipHostMalloc` (`ROCm_Host`, `26,739 MiB`) slab while `per_layer_token_embd.weight` (`27,466 MiB`) remains lazily `mmap`-paged (`CPU_Mapped`):

| 125B `IQ3_S` DB45 Mode | Load Time | 962 Prefill | 7,722 Prefill | Decode @ 962 | Decode @ 7,722 | Host RSS | Greedy SHA-256 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Pinned `mmap` (`-lzm on`, `PIN=1`, 96 pins) | 40.58 s | 1,191.51 t/s | 1,524.33 t/s | 70.63 t/s | 77.60 t/s | 27.59 GiB | `84eb9bc515888c8c` / `21f0a0c4f46ca9c5` |
| **`--load-mode none -lzm on` (`ROCm_Host` slab)** | **36.28 s** | **1,211.73 t/s** | **1,549.28 t/s** | **71.01 t/s** | **77.70 t/s** | **28.09 GiB** | **EXACT** `84eb9bc515888c8c` / `21f0a0c4f46ca9c5` |

#### 2. Option 5A — Mixed-Precision 125B `Qwen3.8-Flash-Next` (`35% UD-IQ4_XS` Hot VRAM + `65% IQ3_S` Cold `ROCm_Host`)
Added multi-shard input & split-count patching (`--hot-gguf <shards...> --out-split-count 2 --out-extra-tensors 1`) to `tools/pack_dual_band.py`, downloaded `unsloth/Qwen3.8-Flash-Next-GGUF` `UD-IQ4_XS` shards 1–3 (`60.42 GiB`, reusing local `26.82 GiB` PLE shard 2), packed the persistent **`54.30 GiB`** fused Dual-Band GGUF (`48/48` hot + `48/48` cold layers fused; `19.66 GiB` `UD-IQ4_XS` hot experts + `4.17 GiB` dense trunk in VRAM; `30.46 GiB` `IQ3_S` cold experts in `ROCm_Host`), and removed the temporary `UD-IQ4_XS` source shards (`92 GiB` free on `/`):

**Throughput, Memory & Determinism:**
| Option 5A Configuration (`35% UD-IQ4_XS + 65% IQ3_S`, `54.30 GiB`) | Load Time | 962 Prefill | 7,722 Prefill | Decode @ 962 | Decode @ 7,722 | Host RSS | Peak VRAM | MTP Acceptance (962 / 7.7K) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`ROCm_Host` (`--load-mode none -lzm on`, `n=3`, 3-slot zero-copy) — Default** | **29.84 s** | **1,269.65 t/s** | **1,508.73 t/s** | **74.67 t/s** | **71.03 t/s** | **32.58 GiB** | **31,761 MiB** | **70.67% / 69.28%** (`570/570` zc) |
| `ROCm_Host` (`--load-mode none -lzm on`, `n=4`, 3-slot zero-copy) | 37.76 s | 1,274.78 t/s | 1,517.94 t/s | 68.98 t/s | 68.18 t/s | 32.60 GiB | 31,776 MiB | 58.69% / 58.69% (exact SHA vs mmap) |
| Pinned `mmap` (`-lzm on`, `PIN=1`, `n=4`, 3-slot zero-copy) | 43.35 s | 1,267.04 t/s | 1,520.11 t/s | 70.48 t/s | 68.60 t/s | 32.09 GiB | 31,795 MiB | 58.69% / 58.69% (`9cfc0e66` / `b5cc6565`) |
| Hybrid C4 (`1536 MiB` warm cache, `ROCm_Host`, `n=3`, 2-slot) | 28.89 s | 1,079.65 t/s | 1,416.49 t/s | 64.28 t/s | 68.14 t/s | 32.61 GiB | 32,606 MiB | 55.11% / 66.21% (`25.99%` cold hit) |

**Exact 125B Quality Validation (`llama-perplexity --kl-divergence`, `eval_unseen_2k.txt`, 4 chunks vs full `UD-IQ4_XS`):**
| 125B `Qwen3.8-Flash-Next` Model | File Size (excl. PLE) | Mean PPL | Mean KLD vs `UD-IQ4_XS` | KLD Reduction | Median KLD | Cor(ln PPL) | Same Top-1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full `UD-IQ4_XS` (reference) | 60.42 GiB | `5.5481` | `0.000000` | — | `0.000000` | `100.00%` | `100.00%` |
| Local `GSQ-RCO-IQ3_S` | 51.05 GiB | `5.7967` | `0.090165` | baseline | `0.051588` | `97.46%` | `87.65%` |
| **Option 5A Mixed-Precision (`35% UD-IQ4_XS + 65% IQ3_S`)** | **54.30 GiB** | **`5.5178`** | **`0.022655`** | **`-74.9%`** | **`0.012628`** | **`99.39%`** | **`94.22%`** |

- **Persistent Production Artifact:** `/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB35-Fused-00001-of-00002.gguf` (wired as default for `DUAL_BAND=1` in `scripts/launch_strata_disiri.sh`).
- **Remaining Optional C5 Build (Gated on Download Approval):** Option **5C** (200B+ MoE feasibility build: `~22 GiB` hot VRAM + `~30 GiB` `IQ2_XS` cold `ROCm_Host`).

---

## Regression Gate & Release Hygiene

- **Git Tag:** Annotated tag `strata-disiri-track-c` created at `e3531f3` on `llama.cpp` branch `strata-disiri` (10 commits over `master` `218c576`).
- **Automated Regression Gate:** Added `tools/verify_strata_disiri.sh` (`--quick` for Option 5A Dual-Band gate in ~60 s; full mode for Control D + Control P + Option 5A Dual-Band exact SHA-256, throughput floors, `RSS <= 37 GiB`, and `zerocopy = 570`).

---

## Git Commits on `llama.cpp` (`strata-disiri`)

| Commit | Step | Summary |
| :--- | :---: | :--- |
| `a9fc2e1` | C1 | `moe-prefetch: add 3-slot zero-copy stage_buf aliasing and GPU-side event_wait` |
| `873e2ba` | C2 | `moe: add fused ffn_gate_up_exps_cold support and main-thread prefetch event_wait` |
| `11c3f2f` | C3 | `moe: add Dual-Band decode fast path (empty-ids CPU early exit + concurrent hot/cold split overlap)` |
| `e3531f3` | C4 | `moe: add Hybrid Dual-Band mini dynamic warm cache over *_exps_cold with contiguous prefill DMA bypass` |

All benchmark logs and JSON results are archived in `/home/asens/Projects/STRATA/handoff_c/results/`.
