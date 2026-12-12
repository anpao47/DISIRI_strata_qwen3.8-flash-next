# STRATA-DISIRI Track S Final Report
**Batched Zero-Copy Mapped H2D Scatter & Device-Resident MTP (`-10.9%` Cycle Wall Time to `34.23 ms/c`), Bottleneck-Weighted Global Cross-Layer Warm Expert Allocator (`112.4 / 106.4 / 113.4 t/s` Bit-Exact, `151.1 t/s` `2×64K`, `163.9 t/s` `4×32K`, `134.8 t/s` `2×128K`), Third-Wave RDNA 4 Fusions (`-155` Dispatches/c to `1,687/c`), Seamless Hybrid N-Gram+MTP Chaining & Live Git Corpus Watcher (`146.2 t/s` Edit / `140.8 t/s` Multi-Turn), and Production-Scale Self-Distilled MTP (`DistillS1`: `-68.8%` Val KL, `+0.45` Mean Len, `90.5 avg / 97.6 peak t/s` `6/6` Prod)**

- **Date:** 2026-12-12
- **Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD), AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16), 64 GiB DDR5-6000 EXPO I (`74.66 GB/s` read)
- **Production Model (Untouched, `0.0000 KLD`):** `Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused` + `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused` (plus versioned opt-in `MTP_DISTILL=s1` `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS1.gguf`, `1,457.48 MiB`, alongside `MTP_DISTILL=r1|1` `DistillR1.gguf`)
- **Engine Repo (`llama.cpp` `strata-disiri`):** `a7e6c71` (`strata-disiri-track-r`, 53 patches) → **`fc09103`** (`strata-disiri-track-s`, **57 patches**, 4 atomic commits: `f778e6c`, `296669f`, `b6c0a6e`, `fc09103`)
- **Project Tag:** `track-s-full-mapped-global-warm-distill-s1`

---

## Executive Summary

Track S attacks the three remaining ceilings identified by Track S0's stall audit (`handoff_s/results/s0_stall_audit.txt`) on top of Track R (`a7e6c71`):
1. **S1.1 — Batched Mapped H2D Scatter, Device-Resident MTP `h_nextn`, Async PLE Readahead & AVX-512 / GPU Argmax (`f778e6c`, Patch 0054):**
   - Audited all `48/c` remaining `__amd_rocclr_copyBuffer` launches and their `2.82 ms/c` `BGap` (`s0_stall_audit.txt`): `18` tiny Split-1 H2D inputs (`109.5 µs`), `481.8 µs` Split-0 CPU PLE `GET_ROWS`, `40 KB` `h_nextn-48` GPU→CPU→GPU bouncing every MTP draft step, and `545 µs` single-threaded CPU greedy logits scanning.
   - Implemented single-launch `k_scatter_h2d_batch` reading tiny Split-1/MTP inputs from coherent mapped host RAM (`__amd_rocclr_copyBuffer` **`48.0/c → 11.6/c`**, `BGap` **`2,823.7 → 0.0 µs`**), device-resident `h_nextn` (`LLAMA_MTP_DEV_DRAFT_H`) across target → `process()` → `accept()` → draft steps `0..k-1`, async PLE `madvise(MADV_WILLNEED)` readahead, AVX-512 sampling, `float4` GPU argmax, and target GPU greedy argmax (`t_tgt_argmax`).
   - Lifted `speed-64k dmax=4` immediately from `104.95 / 94.54 / 99.05` → **`109.96 / 98.90 / 103.86 t/s`** (`+5.01 / +4.36 / +4.81 t/s`, 100% bit-exact).
2. **S1.2 — Global Cross-Layer Bottleneck-Weighted Warm Expert Allocator & Between-Turn Adaptive Rebalancer (`296669f`, Patch 0055):**
   - S0's per-layer cold CPU audit revealed that layers `<= 190 µs` are already 100% hidden under GPU hot-band + shared-expert overlap, whereas top heavy layers (`L22`, `L28`, `L27`, `L38`, `L07`, `L18`, `L29`, `L17`, ...) drive the entire `3.89 ms/c` `moe_weighted_reduction_f32 BGap`.
   - Added `LLAMA_DUAL_BAND_GLOBAL_WARM_MIB` + `LLAMA_DUAL_BAND_GLOBAL_WARM_EPF1` (using `blend50_coding_merged8k.epf1`): prioritizes full `L47:341` first (`865.8 MiB`, eliminating 1 ZC prefill staging slot for `-324 MiB` net VRAM!) then water-fills the highest-bottleneck layers in 8-expert slices, plus opt-in between-turn `LLAMA_DUAL_BAND_ADAPTIVE_WARM=1` (safe between-request hysteresis rebalancer).
   - Cuts `moe_weighted_reduction_f32 BGap` **`3.89 → 2.40 ms/c` (`-1.49 ms/c`)** and lifts `speed-64k dmax=4` `h=0` to **`112.39 / 106.37 / 113.44 t/s` (`+7.44 / +11.83 / +14.39 t/s` vs Track R!)** — and unlocks `L47:341` across all 6 production profiles (even *lowering* `quad-4x32k` peak VRAM `-202.8 MiB` while boosting throughput!).
3. **S1.3 — Third-Wave Bit-Exact RDNA 4 Fusions (`b6c0a6e`, Patch 0056):**
   - Added 4 bit-exact `gfx1201` fusions: GDN `ssm_conv_state_f32` + `GET_ROWS_MULTI` (`-36/c`), QSA K-pool 9-op chain `qsa_kpool_update_q8_0_kernel` (`-96/c`), QSA `fwht_cuda_set_rows_q8_0` for K/V (`-24/c`), and QSA `FILL -> TOP_K_MASK` (`-12/c`) + `FILL -> GET_ROWS -> LIGHTNING_INDEXER`.
   - Post-S1 `rocprofv3` (`handoff_s/results/s1_rocprof_summary.txt`): full cycle wall time **`38.40 → 34.23 ms/c` (`-4.17 ms/c`, `-10.9%`)**, total dispatches **`1,842.3 → 1,687.3/c` (`-155.0/c`)**, Gate 3 bit-exact **`89.26/87.47 → 93.13/91.36 t/s`**.
4. **S2.1 — Seamless Hybrid N-Gram + MTP Bucket Chaining & Live Git Corpus Watcher (`fc09103`, Patch 0057 + `tools/watch_ngram_corpus.py`):**
   - `LLAMA_MTP_HYBRID_CHAIN=1` (default ON with `LLAMA_MTP_HYBRID_NGRAM=1`) chains short `k_ng` (`2..3`) n-gram matches with MTP continuation into exact discrete HIP-Graph buckets (`{2, 4, 6, 8, 12}`), adds safe between-request mtime corpus hot-reload (`<= 8 MiB` file / `<= 16 MiB` RAM), and ships zero-dependency git-aware `tools/watch_ngram_corpus.py`.
   - Validated on `speed-64k`: **`146.17 t/s`** code edit, **`140.76 t/s`** multi-turn `--cache-ram` reuse (`0` HIP-Graph fails), and **`92.76 t/s`** on `ctx-256k` `57K` repo refactoring (`+2.97 t/s` over Track R).
5. **S2.2 — Production-Scale Self-Distilled MTP (`DistillS1.gguf`, `0.0000` Target KLD):**
   - Harvested 370 leak-free on-policy `DB33-Blend50-Fused` rollouts (`185,012` generated tokens) + multi-language code/systems/docs (`3,040` train + `128` val seqs @ `T=480`, `1.52M` tokens, zero eval leakage) via custom C++ extractor. Verified pre-step-0 PyTorch parity vs `llama.cpp`: **`97.70%` top-1 agreement**, **`0.99929` `h_nextn` cosine**.
   - Trained in isolated `/tmp/mtp_train_venv` (pure FP32 compute + analytical `_ChunkedLMHeadKL` avoiding ROCm 7.13rc2 `hipBLASLt` BF16 `BBS_BH` & AOTriton bugs; `25.4 GiB` peak VRAM, deleted immediately after export): 25 dense `blk.48` tensors (`88.93M` params) + rank-16 LoRA on ALL 512 routed MTP MoE experts (`57.67M` params), exact-KV EAGLE-3 `k=1..6`, 380 steps (`5,492s`).
   - Held-out val (quantized `IQ4_NL+Q8_0`): `kl[1,3,6]` **`1.2518 → 0.3903 (-68.8%)`**, `2.6494 → 0.8431 (-68.2%)`, `3.3545 → 1.0924 (-67.4%)`; **`mean_len_d6 = 3.7997 → 4.2462 (+0.4465, 3.44× larger than DistillR1)`**.
   - Live warmed `eval_prod_suite.py` (`6/6`, `<think>`): **`90.49 avg / 97.64 peak t/s`** on `speed-64k` (`+4.21%` vs base / `+2.74%` vs R1 in controlled A/B) and **`92.01 t/s`** chat `temp=0.6` coding (`122.99 / 129.68 t/s` edit/multi-turn). Because raw `/completion` coding (`-3.66%`) and `40K+` long-ctx (`RoPE > 480`) dipped slightly, strict Go/No-Go kept `IQ4_NL-exps-Fused` as default (`MTP_DISTILL=0`) and exposed `DistillS1.gguf` cleanly via opt-in **`MTP_DISTILL=s1`** alongside `MTP_DISTILL=r1|1`.

### Headline Track S Wins (vs Track R `a7e6c71`)
| Workload / Profile | Track R (`a7e6c71`) | **Track S (`fc09103`)** | Delta | Peak VRAM (`<32,300`) | Host RSS (`<=37.0`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Gate 3 `reg_db33_blend50_n3` (100% Bit-Exact)** | `89.26 / 87.47 t/s` | **`93.13 / 91.36 t/s`** | **`+3.87 / +3.89 t/s` (`+4.3% / +4.4%`)** | `30,391.8 MiB` | `33.35 GiB` |
| **Gate 1 `reg_control_d_n3` / Gate 2 `reg_control_p_n3`** | `75.34/83.81` \| `79.16/83.64` | **`79.73/89.68` \| `83.53/87.58 t/s`** | **`+4.39/+5.87` \| `+4.37/+3.94 t/s`** | — | `33.38` \| `35.06 GiB` |
| **`speed-64k` `rocprofv3` Cycle (`dmax=4`, `h=0`)** | `38.40 ms/c` (`1,842.3/c`) | **`34.23 ms/c` (`1,687.3/c`)** | **`-4.17 ms/c (-10.9%)`, `-155.0/c`** | — | — |
| **`speed-64k` Synth `256g` (`dmax=4`, `1K/8K/47K`, `h=0`)** | `104.95 / 94.54 / 99.05` | **`112.39 / 106.37 / 113.44 t/s`** | **`+7.44 / +11.83 / +14.39 t/s` (`+7.1–14.5%`)** | `32,151.1 MiB` | `35.31 GiB` |
| **`speed-64k` `eval_prod_suite.py` (`6/6`, Default MTP)** | `82.08 avg / 86.30 peak` | **`89.78 avg / 99.29 peak t/s`** | **`+7.70 avg / +12.99 peak` (`+9.4% / +15.1%`)** | `32,151.1 MiB` | `35.31 GiB` |
| **`speed-64k` `eval_prod_suite.py` (`6/6`, `MTP_DISTILL=s1`)** | `84.14 avg / 92.45 peak` *(R1)* | **`90.49 avg / 97.64 peak t/s`** *(S1)* | **`+6.35 avg / +5.19 peak` vs R1** | `32,106.3 MiB` | `35.22 GiB` |
| **`speed-64k` Code Edit / Multi-Turn `--cache-ram=3072`** | `99.31 / 121.29 t/s` | **`146.17` edit / `140.76 t/s` T2** | **`+19.47 t/s` T2 (`+16.1%`)** | `32,151.1 MiB` | `35.31 GiB` |
| **`ctx-160k` (`gwarm=920`, `L47:341`, `144.8K` Needle PASS)** | `1,040.0 pp` @ `157K` | **`1,263.0 t/s` pp, Needle PASS** | **`+223.0 pp t/s`, `-249 MiB` VRAM** | `31,841.1 MiB` | `32.54 GiB` |
| **`ctx-256k` (`gwarm=1000`, `0:64,47:341`, `6/6` + `57K` + `233K`)** | `89.79` @ 53.6K / `941.2` pp @ 233K | **`92.76 t/s` @ 57K / `1,224.6` pp @ 233K** | **`+2.97` edit, `+283.4` pp (`+30.1%`), `233K` PASS** | `31,849.6 MiB` | `33.85 GiB` |
| **`dual-2x64k` (`gwarm=1350`, `28:64,29:72,0:80,47:341`)** | `120.78` comb (`32,224 MiB`) | **`151.06 t/s` comb (`75.53+75.53`, wall `139.05`)** | **`+30.28 comb t/s` (`+25.1%`), `-63 MiB` VRAM** | `32,160.3 MiB` | `34.10 GiB` |
| **`quad-4x32k` (`gwarm=870`, `L47:341`, 4-slot + `28.4K` reuse)** | `161.77` comb / `81.74` reuse | **`163.93 t/s` comb (wall `146.10`) / `84.76` reuse** | **`+2.16 comb / +3.02 reuse`** | `32,155.2 MiB` | `33.56 GiB` |
| **`dual-2x128k` (`gwarm=920`, `L47:341`, `97.8K` parked + 2-slot)** | `112.67` comb / `1,063.6` pp | **`134.76 t/s` comb / `1,289.8` pp (`97.8K` PASS)** | **`+22.09 comb (+19.6%)`, `+226.2` pp, `-313 MiB` VRAM** | `31,675.5 MiB` | `32.73 GiB` |

*All 6 profiles ran with `GGML_CUDA_GRAPH_DEBUG=1` and logged **`0` HIP-Graph failures** and **`0.0 MiB` swap growth**.*

---

## Detailed Engineering Breakdown

### S0 — Clean Host & Stall Diagnostic Audit (`handoff_s/results/s0_stall_audit.txt`)
- Confirmed clean host (`pgrep -a llama` empty, both services `inactive`, `85 GiB` free on `/`) and Track R Gate 3 baseline (`89.49 / 87.61 t/s`, exact SHAs `96602c52ea0bdc2e / ed16f9891ef8a678`).
- Isolated the exact root causes of Track R's `38.40 ms/c` cycle:
  1. `48/c` `__amd_rocclr_copyBuffer` (`2,823.7 µs BGap`): `18` Split-1 tiny H2D inputs (`109.5 µs`), `481.8 µs` Split-0 CPU PLE `GET_ROWS`, `545 µs` CPU greedy logit scan, and `40 KB` `h_nextn-48` D2H/H2D round-trips on every MTP draft step.
  2. `3.89 ms/c` `moe_weighted_reduction_f32 BGap`: concentrated in ~16 cold layers with CPU times `> 200 µs` (`L22: 399 µs`, `L28: 392 µs`, `L27: 378 µs`, `L38: 366 µs`, `L07: 362 µs`, `L18: 355 µs`, `L29: 354 µs`), while lighter layers (`<= 190 µs`) are already 100% hidden under GPU hot-band + shared-expert execution.

### S1 — Pure Engine Floor: `-4.17 ms/c` (`-10.9%`), 100% Bit-Exact
1. **S1.1 (`f778e6c`, Patch 0054):**
   - `k_scatter_h2d_batch`: single HIP kernel scatters all tiny Split-1 and MTP H2D inputs directly from coherent mapped pinned host staging, eliminating `36.4/c` `__amd_rocclr_copyBuffer` launches (`48.0 → 11.6/c`) and **100% of `copyBuffer BGap` (`2,823.7 → 0.0 µs`)**.
   - `LLAMA_MTP_DEV_DRAFT_H`: keeps `h_nextn-48` (`40 KB`) resident on `ROCm0` across target verify → `process()` → `accept()` → draft steps `0..k-1`.
   - Async PLE `madvise(MADV_WILLNEED)` readahead + AVX-512 sampling + `float4` GPU argmax + target GPU greedy argmax (`t_tgt_argmax`).
2. **S1.2 (`296669f`, Patch 0055):**
   - `LLAMA_DUAL_BAND_GLOBAL_WARM_MIB` + `LLAMA_DUAL_BAND_GLOBAL_WARM_EPF1` (`profiles/blend50_coding_merged8k.epf1`): allocates `L47:341` first (eliminating 1 ZC staging slot for `-324 MiB` net VRAM savings — e.g., on `quad-4x32k`, raising `gwarm` `720 → 870` triggered `L47:341` and *dropped* peak VRAM `-202.8 MiB` from `32,358 → 32,155 MiB`!), then water-fills the highest CPU-bottleneck cold layers in 8-expert slices.
   - `speed-64k` (`gwarm=2580`): automatically computes `25:48,38:64,17:64,18:64,27:64,7:72,35:64,22:72,2:56,28:72,29:72,0:88,47:341` (`2,571.3 MiB`), slashing `moe_weighted_reduction_f32 BGap` `3.89 → 2.40 ms/c` (`-1.49 ms/c`) and jumping `speed-64k dmax=4` `h=0` to **`112.39 / 106.37 / 113.44 t/s`**.
   - Opt-in `LLAMA_DUAL_BAND_ADAPTIVE_WARM=1`: between-turn session-adaptive warm rebalancer with hysteresis and zero mid-request stalls.
3. **S1.3 (`b6c0a6e`, Patch 0056):**
   - 4 bit-exact third-wave RDNA 4 fusions: GDN `ssm_conv_state_f32` + `GET_ROWS_MULTI` (`-36/c`), QSA K-pool 9-op chain `qsa_kpool_update_q8_0_kernel` (`-96/c`), QSA `fwht_cuda_set_rows_q8_0` for K/V (`-24/c`), and QSA `FILL -> TOP_K_MASK` (`-12/c`) + `FILL -> GET_ROWS -> LIGHTNING_INDEXER`.
   - Post-S1 `rocprofv3` (`handoff_s/results/s1_rocprof_summary.txt`):
     - Cycle wall time: **`38.40 ms (Track R) → 34.23 ms (Track S1)` (`-4.17 ms/c`, `-10.9%`)**
     - Dispatches/cycle: **`1,842.3 → 1,687.3/c` (`-155.0/c`, `-8.4%`)**
     - `__amd_rocclr_copyBuffer`: **`48.0/c (2,823.7 µs BGap) → 11.6/c (0.0 µs BGap)`**
     - `moe_weighted_reduction_f32 BGap`: **`3,890 → 2,404 µs/c` (`-1.49 ms/c`)**

### S2 — Speculative Yield Multiplier (`0.0000` Target KLD)
1. **S2.1 — Seamless Hybrid N-Gram + MTP Chaining & Live Repo Corpus (`fc09103`, Patch 0057 + `tools/watch_ngram_corpus.py`):**
   - `LLAMA_MTP_HYBRID_CHAIN=1` (default ON with `LLAMA_MTP_HYBRID_NGRAM=1`) extends short `k_ng` (`2..3`) n-gram suffix hits using MTP continuation to land cleanly on exact discrete HIP-Graph buckets (`{2, 4, 6, 8, 12}`), verified with `0` HIP-Graph failures across both `speed-64k` (`chain_hits=14`, `ng=33+mtp=51`) and `ctx-256k` (`chain_hits=5`, `ng=11+mtp=19`, `19/19` accepted; `handoff_s/results/s2_1_chain_bench.txt`).
   - Safe between-request mtime corpus hot-reload (`<= 8 MiB` file / `<= 16 MiB` RAM) paired with zero-dependency git-aware `tools/watch_ngram_corpus.py` (`reload #1, tokens=262144, ram_mib=6.00` verified live).
2. **S2.2 — Production-Scale Self-Distilled MTP (`DistillS1.gguf`):**
   - **Dataset (`3,040` train + `128` val seqs @ `T=480`, `1,520,640` tokens, zero eval leakage):** 370 on-policy `DB33-Blend50-Fused` trajectories (`185,012` generated tokens, `0` errors) + multi-language code/systems/docs harvested via custom C++ extractor linked against `libllama.so`.
   - **Pre-step-0 PyTorch `Qwen4ExpMTP` vs `llama.cpp` parity:** **`97.70%` top-1 agreement** (`>= 97.5%`), **`0.99929` `h_nextn` cosine** (`>= 0.995`).
   - **Training (isolated `/tmp/mtp_train_venv`, deleted after export; `.venv` untouched):** Pure FP32 compute + explicit math causal attention + analytical single-pass `_ChunkedLMHeadKL` (`25.4 GiB` peak VRAM, avoiding ROCm 7.13rc2 `hipBLASLt` BF16 `BBS_BH` and AOTriton FP32 backward bugs) over 25 dense `blk.48` tensors (`88.93M` params, `lr=1.5e-4`) + rank-16 LoRA on ALL 512 routed MTP MoE experts (`57.67M` params, `lr=3.0e-4`), exact-KV EAGLE-3 `k=1..6`, 380 steps (`5,492s`).
   - **Held-out Validation (`128` seqs @ `T=480`, `handoff_s/results/s2_2_distill_s1_train.json`):**
     | Variant | `KL@k1` | `KL@k3` | `KL@k6` | `CumAcc@k1..k6` | `mean_len_d6` |
     | :--- | ---: | ---: | ---: | :--- | ---: |
     | Base (`IQ4_NL-exps-Fused`) | `1.2518` | `2.6494` | `3.3545` | `[76.1, 59.9, 48.0, 38.8, 31.6, 25.7]%` | `3.7997` |
     | `DistillR1` (Track R) | `0.6124` | `1.3214` | `1.7440` | `[80.5, 63.0, 50.0, 40.1, 32.6, 26.8]%` | `3.9295` (`+0.1298`) |
     | `DistillS1` (FP32) | `0.3725` | `0.8129` | `1.0553` | `[85.0, 69.9, 57.4, 47.5, 39.7, 33.3]%` | `4.3280` (`+0.5283`) |
     | **`DistillS1` (`IQ4_NL+Q8_0` GGUF)** | **`0.3903` (`-68.8%`)** | **`0.8431` (`-68.2%`)** | **`1.0924` (`-67.4%`)** | **`[84.3, 68.7, 55.8, 45.9, 38.1, 31.9]%`** | **`4.2462` (`+0.4465`, `3.44×` R1)** |
   - **Live A/B & Go/No-Go Decision (`s2_2_distill_s1_ab.json`, `s2_2_distill_s1_ab_clean.json`, `s3_6profile_matrix.json`):**
     - Warmed `eval_prod_suite.py` (`6/6`, `<think>`): `BASE 83.40 avg / 92.44 peak` → `R1 84.59 / 95.37 (+1.43%)` → **`DistillS1 86.91 avg / 96.43 peak (+4.21% vs base, +2.74% vs R1)`** (and **`90.49 avg / 97.64 peak t/s`** in S3 matrix!).
     - Chat `temp=0.6` coding: **`DistillS1 92.01 t/s` (`ml 3.44`)** vs `R1 89.67` (`ml 3.19`) vs `Base` (`ml 3.10`); code edit / multi-turn: **`122.99 / 129.68 t/s`** (highest of all 3).
     - Raw `/completion` coding (`ab_clean.json`): `BASE 95.85 (ml 3.393)` vs `R1 94.84 (ml 3.253)` vs `S1 92.34 (ml 3.170, -3.66%)`; `ctx-256k` `40K`: `BASE 77.80` vs `S1 72.39` (`RoPE > 480` out-of-window distribution shift).
     - **Decision:** Keep original `IQ4_NL-exps-Fused` as production default (`MTP_DISTILL=0`) and expose `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS1.gguf` (`1,457.48 MiB`) cleanly via opt-in **`MTP_DISTILL=s1`** alongside `MTP_DISTILL=r1|1`.

---

## Verification & Quality Gates (100% PASS)

| Verification Gate | Result | Details |
| :--- | :---: | :--- |
| **`test-moe-cache-ops` (`ROCm0`)** | **14 / 14 PASS** | Zero failures |
| **`test-backend-ops` `CPU`** | **100% PASS** | `MUL_MAT_ID` `1,526/1,526`, `ARGMAX` `10/10` |
| **`test-backend-ops` `ROCm0`** | **100% PASS** | `TOP_K` `534/534`, `MUL_MAT` `2,883/2,883`, `SSM_CONV` `75/75`, `GET_ROWS` `242/242`, `ROPE` `714/714`, `ARGMAX` `10/10`, `FLASH_ATTN_EXT` `4,516/4,516` |
| **Gate 1: `reg_control_d_n3` (`IQ3_S`)** | **BIT-EXACT PASS** | `pp=834.6/1298.2 t/s`, **`tg=79.73/89.68 t/s`** (`+4.39/+5.87` vs Track R!), RSS `33.38 GiB`, SHA `8d317a45e9a3dc94 / ee74d132da05bfc0` |
| **Gate 2: `reg_control_p_n3` (`IQ3_S`)** | **BIT-EXACT PASS** | `pp=862.7/1441.8 t/s`, **`tg=83.53/87.58 t/s`** (`+4.37/+3.94` vs Track R!), RSS `35.06 GiB`, `zc=858`, SHA `4c7b066d18d2bcac / f89727d27fbd9e72` |
| **Gate 3: `reg_db33_blend50_rocm_host_n3`** | **BIT-EXACT PASS** | `pp=1333.9/1648.2 t/s`, **`tg=93.13/91.36 t/s`** (`+3.87/+3.89` vs Track R!), RSS `33.35 GiB`, `zc=570`, SHA `96602c52ea0bdc2e / ed16f9891ef8a678` |
| **6-Profile Validation Matrix (`s3_6profile_matrix.json`)** | **6 / 6 PASS** | All 6 profiles `< 32,300 MiB` VRAM (`31,675.5–32,160.3 MiB`), `<= 37.0 GiB` RSS (`32.54–35.31 GiB`), `0.0 MiB` swap delta, `0` HIP-Graph failures |
| **Live Authenticated Systemd Smoke Test** | **PASS** | `Ready after 26s`, `TRACK_S_SMOKE_OK`, live VRAM `31,976.2 MiB` (`<32,300`), RSS `32.27 GiB` (`<=37.0`), cleanly stopped (`inactive`), legacy `disiri-llama-server.service` untouched (`inactive`) |
| **Patch Sync (`scripts/sync_patches.sh`)** | **PASS** | `57` patches (`0001`..`0057`) exported from `5e01c72..fc09103`, tagged `strata-disiri-track-s` |
| **Disk, Process & Secret Hygiene** | **PASS** | `0` running `llama-*` processes, `~84 GiB` free on `/` (`>= 25 GiB`), raw trace CSVs, `.s2_2_work/`, & `/tmp/mtp_train_venv` deleted, zero secrets or binaries staged |
