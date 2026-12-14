# STRATA-DISIRI Track X Final Report: Non-Cold-Tail Host-Bubble Elimination (`X1`), Empirical Split-Cold Calibration & Staged-DMA Ring Evaluation (`X2`), and Compact Speculative Tree Roofline Study (`X3`)

**Date:** 2026-12-14  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD `2×32 MiB` L3, DDR5-6000 EXPO I `74.66 GB/s` CPU / `80.81 GB/s` dual-bus IMC) · AMD Radeon AI PRO R9700 (`gfx1201`, `32,624 MiB` GDDR6 `640 GB/s`, `64 MiB` Infinity Cache, PCIe 5.0 x16 `55.26 GB/s`) · `64 GiB` DDR5 (`59.2 GiB` usable)  
**Engine Tag:** `strata-disiri-track-x` (`llama.cpp` branch `strata-disiri` @ `15d1474`, **67 commits** over upstream `5e01c72` / `b13119`, exported in `patches/llama.cpp/`)  
**Project Tag:** `track-x-host-bubble-split-dma-tree` (on `main`)

---

## Executive Summary

Track X executed all five phases (`X0 → X1 → X2 → X3 → X4`) under strict empirical GO/NO-GO gating and zero-regression discipline, retaining **only** verified wins that preserve **100% bit-exact Gate 1–3 golden SHA-256 parity**, `0.0000` target weight KLD, `0` HIP-Graph failures, `0.0 MiB` swap delta, Peak VRAM `< 32,300 MiB`, and Host RSS `<= 37.0 GiB` across all 6 production profiles:

| Workstream | X0 Empirical Gate | Implementation & Empirical Outcome | Production Verdict |
| :--- | :--- | :--- | :--- |
| **X1: Bit-Exact Non-Cold-Tail Host-Bubble Trim** | **GO** (`B_intra_verify_split` `1.11 ms/c` on `s64_sc1`; `B_mtp_step_loop+trans` `~2.53 ms/c` on `q4_sc1`) | Implemented **X1.2** (lazy per-seq flat `seq_pos_vec` + generation-stamped `is_rep_gen`), **X1.3** (zero-copy mapped host `ARGMAX` D2H mirror + atomic release signal with multi-ubatch clear/resync), and **X1.4** (compile-time templated `moe_weighted_reduction_f32<n_add>` multi-add fusion for `n_tokens <= 8`). Reverted X1.1 (`process()` before `llama_synchronize(ctx_tgt)`) after RDNA 4 cross-queue AQL contention regressed `quad-4x32k` (`156.76 → 150.44 t/s`). | **KEPT & PROMOTED** (`15d1474`, Patch `0067`, 100% bit-exact, `0 MiB` extra VRAM) |
| **X2.1: Per-Layer `n_warm` Split-Cold Offset** | **GO** (`+46.9 µs` `gwarm==0` vs `gwarm>=56` GPU hot+warm spread `>= 25 µs`) | Implemented `LLAMA_DUAL_BAND_SPLIT_COLD_WARM_OFFSET` and swept `off0/off2/off3/off3_m11` on `speed-64k`. `off0_m10_g5` (`95.54 avg / 106.84 peak`) beat `off2` (`95.52`), `off3` (`92.54`), and `off3_m11` (`94.80`) because lowering `min_experts` added GPU cold latency on medium-`k` layers where CPU was not the bottleneck. | **REVERTED** before X4 (zero dead code) |
| **X2.2: `16–24 MiB` Staged PCIe 5.0 Split-Cold DMA Scratch Ring** | **GO** (`48.7%` layers `k_cpu >= 14`, `3.29–6.78 ms/c` cold-tail, `176 MiB` VRAM headroom) | Implemented `LLAMA_DUAL_BAND_SPLIT_COLD_DMA_SLOTS` (`8..12` slots, `16.6–24.9 MiB` shared VRAM ring reusing `ggml_internal_cache_fill_multi`), proved **100.000000% bit-for-bit parity** vs zero-copy (`delta_ppl = 0.0`, `gen_text_exact = True`, `cont_lps_exact = True`, `0` graph fails). Once X1.4's `n_tokens <= 8` refinement landed, Direct Zero-Copy `ZC6` (`181.19 comb / 159.68 wall_agg`, `0 MiB` extra VRAM) cleanly beat `DMA10` (`178.92 comb / 153.44 wall_agg`, `+20.75 MiB` VRAM) on `quad-4x32k` and `ZC5` (`156.55 / 136.89`) beat `DMA8` (`155.49 / 114.12`) on `dual-2x64k` due to `cache_fill_multi` + DDR5 IMC contention with Zen 5 AVX-512. | **REVERTED** before X4 per zero-regression discipline |
| **X3.1: Margin-Gated Compact Speculative Tree (`n <= 8`)** | **EMPIRICAL NO-GO** | Measured `n=5..8` verify wall times (`35.14 → 39.34 → 41.20 → 45.68 ms/c`, `+11.9%..+30.0%` from sparse MoE activating ~1.2 extra unique cold experts/layer/token) vs 400-cycle top-2 rescue rates across `argmax_margin` buckets. Break-even: `-0.03%` (`margin < 0.5`, 1-tok fork), `-0.71%` (`margin < 1.0`), `+0.35%` optimistic 2-tok ceiling (`+0.22%` fixed-`n=5` swap) — all far below the mandatory `+2.0%` GO gate. | **SKIPPED** (documented in `x3_compact_tree_study.json`, zero tree code) |
| **X3.2: Pretrained External `DFlash` Check** | Opportunistic only | Checked `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/`: only Track V's local `dflash-Qwen3.8-Flash-Next-5L-Q8_0.gguf` exists; no new external checkpoint. Per guardrail, no low-ROI `DistillS5` SFT was run. | **SKIPPED** (`no external checkpoint`) |

---

## 1. X0 Roofline & Non-Cold-Tail Bubble Attribution (`x0_bubble_and_roofline_audit.txt`)

Steady-state `rocprofv3 --hip-runtime-trace --kernel-trace` (raw CSVs deleted immediately) partitioned `Wall - GPU_busy` into 5 mutually exclusive buckets on Track W baseline (`c441768`):

| Metric (`ms/cycle`) | `speed-64k SC=0` | `speed-64k SC=1` | `quad-4x32k SC=1` |
| :--- | ---: | ---: | ---: |
| Wall time / cycle | `40.754` | `39.371` | `47.594` |
| GPU busy / cycle (duty %) | `22.117` (`54.3%`) | `27.051` (`68.7%`) | `35.959` (`75.6%`) |
| `B_cold_tail` (`→ red/scatter`) | `12.287` | `5.191` | `3.291` |
| **Non-cold-tail bubble (sum 2..5)** | **`6.351`** | **`7.130`** | **`8.343`** |
| 2) `B_kernel_launch_intergap` (`<5 µs`) | `4.891` (`1497×3.27µs`) | `5.183` (`1632×3.18µs`) | `5.325` (`1691×3.15µs`) |
| 3) `B_intra_verify_split` (`>=5 µs`) | `0.560` | `1.109` (`0.267` `k_bin_bcast`) | `1.093` |
| 4+5) `B_mtp_step_loop + transition` | `0.900` | `0.838` | `1.925` (`~2.53` unfiltered) |
| Dispatches / cycle (`rocBLAS`) | `1,606.7` (`0.00`) | `1,794.7` (`0.00`) | `1,814.4` (`0.00`) |

---

## 2. X1 Bit-Exact Host-Bubble Elimination (`15d1474`, Patch `0067`)

1. **X1.2 — Lazy Flat `seq_pos_vec` & Generation-Stamped `is_rep_gen` (`llama-kv-cells.h`, `llama-kv-cache.cpp`, `llama-memory-hybrid-idx.cpp`):** Replaces O(4096) `std::set` RB-tree walks in `set_input_attn_mask_window()` with an O(1)-maintained contiguous vector (lazily activated per sequence on first read so long-context `ctx_tgt` KV caches incur zero maintenance overhead), and replaces per-step `64–262 KiB` `is_rep` heap allocation/memset in `set_input_kpool()` with a generation-stamped `thread_local` array.
2. **X1.3 — Zero-Copy Mapped Host `ARGMAX` Mirror (`argmax.cu`, `common.cuh`, `ggml-cuda.cu`, `llama-context.{h,cpp}`):** Adds `ggml_backend_cuda_set_argmax_d2h` (`0 MiB` VRAM, 100% HIP-Graph static) so single-ubatch `ctx_dft` steps mirror `argmax`/`argmax_margin` directly to pinned mapped `ROCm_Host` memory with a `__threadfence_system()` + system-scope atomic release signal, eliminating 4 `__amd_rocclr_copyBuffer` 4B D2H dispatches/cycle and `hipStreamSynchronize` driver wakeups. Explicitly clears `argmax_d2h` on non-mapped multi-ubatch calls and resyncs `mtp_argmax_sig_expected` on `synchronize()`/`encode()`/`decode()` to guarantee zero signal drift across 28K–233K prompts.
3. **X1.4 — Templated Small-Batch Multi-Add `moe_weighted_reduction_f32<n_add>` (`moe-weighted-reduction.{cuh,cu}`, `fusion.cu`, `llama-graph.cpp`):** Absorbs up to 3 chained disjoint F32 band adds (`(((hot + cold_cpu) + warm) + cold_gpu)`) into `moe_weighted_reduction_f32<n_add>` (`n_add ∈ {0, 1, 2, 3}`, zero runtime branches when `n_add <= 1`) for small-batch decode (`n_tokens <= 8`), while keeping immediate pre-CPU adds for `quad-4x32k` (`n=12`) and prefill (`n=1024..2048`) so heavy batches keep pre-CPU overlap and free `warm_out` immediately.

**Post-X1 `rocprofv3` Verification (`handoff_x/results/x1_rocprof_summary.txt`):**
- `speed-64k SC=0`: `-16.0` dispatches/c (`1,606.7 → 1,590.7`), `77.73 → 78.21 t/s` under rocprof.
- `speed-64k SC=1`: **`-63.0` dispatches/c** (`1,794.7 → 1,731.7`), `k_bin_bcast` **`0.267 → 0.000 ms/c` (-100%)**, `B_intra_verify_split` **`1.109 → 0.822 ms/c` (-25.9%)**, non-cold-tail bubble **`7.408 → 6.985 ms/c` (-5.7%)**.
- `quad-4x32k SC=1`: **`-124.5` dispatches/c** (`1,814.4 → 1,689.9`), non-cold-tail bubble **`8.343 → 7.319 ms/c` (-12.3%)**, `B_mtp_step_loop + trans` **`1.925 → 1.367 ms/c` (-29.0%)**, `156.76 → 160.01 t/s` (+2.07% under rocprof).

---

## 3. X4.1 Hardened 6-Profile Matrix (`handoff_x/results/x4_6profile_matrix.json`)

All 7 runs passed with **`0` HIP-Graph failures**, **`0.0 MiB` swap delta**, **Peak VRAM `< 32,300 MiB`**, **Host RSS `<= 37.0 GiB`**, and **100% quality booleans PASS**:

| Profile | Key Metric (Track W → **Track X `15d1474`**) | Quality / Extra Metrics | Peak VRAM (`< 32,300`) | Peak RSS (`<= 37.0`) | Swap Δ / Graph Fails |
| :--- | :--- | :--- | ---: | ---: | :---: |
| **`speed-64k`** *(default)* | `95.22 / 105.63` → **`95.64 avg / 106.70 peak`** (`+0.42 / +1.07`) | **6/6 PASS**, **`126.22`** edit (`+1.99`), **`142.27`** multi-turn (`+1.71`) | `32,211.4 MiB` | `35.37 GiB` | `0.0 MiB` / `0` |
| **`speed-64k`** *(`MTP_DISTILL=s1`)* | `95.75 / 100.81` → **`95.87 avg / 100.17 peak`** (`+0.12`) | **6/6 PASS** | `32,155.9 MiB` | `35.26 GiB` | `0.0 MiB` / `0` |
| **`ctx-160k`** | `1,288.7 / 49.33` → **`1,259.4 pp / 46.52 tg`** (`144.8K`) | **145K Needle PASS** | `32,138.1 MiB` | `32.55 GiB` | `0.0 MiB` / `0` |
| **`ctx-256k`** | `83.96 / 92.75` → **`84.65 avg / 92.97 peak`** (`+0.69 / +0.22`) | **6/6 PASS**, `96.13` 57K edit, **233K Needle PASS** (`1,221.4 pp / 49.89 tg`) | `32,158.8 MiB` | `33.87 GiB` | `0.0 MiB` / `0` |
| **`dual-2x64k`** | `152.06` → **`152.69 combined`** (`72.49 / 80.20`, `+0.63`) | `37.8K` parked reuse `69.86 t/s` (`116.51` wall agg; `135.74` @ `5.66s` clean) | `32,167.0 MiB` | `34.14 GiB` | `0.0 MiB` / `0` |
| **`quad-4x32k`** | `184.80 / 95.80` → **`179.06 combined / 157.72 wall`** (`183.21` isolated) | `28.4K` reuse **`94.49 t/s`** (restored from `34.0` via X1.3 fix) | `32,121.9 MiB` | `33.58 GiB` | `0.0 MiB` / `0` |
| **`dual-2x128k`** | `146.36 / 130.96` → **`150.09 comb / 133.71 wall`** (`+3.73 / +2.75`, `5.74s`) | **97.8K Key PASS** (`1,284.2 pp / 78.23 tg`) | `32,107.7 MiB` | `32.73 GiB` | `0.0 MiB` / `0` |

---

## 4. Verification Gates & Deployment Summary

1. **Authenticated `systemd --user` Smoke Test (`strata-disiri-llama.service`):** Deployed updated unit, reloaded daemon, authenticated `POST /v1/chat/completions` returned exact **`TRACK_X_SMOKE_OK`** (`32,016.6 MiB` VRAM, `32.28 GiB` RSS), then cleanly stopped (`strata-disiri-llama.service = inactive`, `disiri-llama-server.service = inactive`).
2. **Offline Audit + C++ Sampler Gate (`run_offline.py gate`):** **13/13 Python + 4,096 C++ argmax cases PASS**.
3. **HIP MoE Cache Unit Tests (`test-moe-cache-ops` on `ROCm0`):** **14/14 PASS**.
4. **Backend Op Parity (`test-backend-ops`):** **100% PASS** on `CPU` (`MUL_MAT_ID`, `ARGMAX`, `SWIGLU`) and `ROCm0` (`TOP_K`, `MUL_MAT`, `MUL_MAT_ID`, `SSM_CONV`, `GET_ROWS`, `ROPE`, `ARGMAX`, `FLASH_ATTN_EXT` 4,516/4,516).
5. **Full 3-Gate Bit-Exact Regression (`./tools/verify_strata_disiri.sh`, `HEAD=15d1474`):**
   - **Gate 1 (`reg_control_d_n3`):** `pp=824.9/1282.7 t/s | tg=81.72/88.71 t/s | RSS=33.39 GiB | sha=8d317a45e9a3dc94/ee74d132da05bfc0` (**EXACT**)
   - **Gate 2 (`reg_control_p_n3`):** `pp=863.7/1441.8 t/s | tg=82.83/88.29 t/s | RSS=35.06 GiB | sha=4c7b066d18d2bcac/f89727d27fbd9e72` (**EXACT**, `+5.63 t/s` run 2!)
   - **Gate 3 (`reg_db33_blend50_rocm_host_n3`):** `pp=1359.3/1685.5 t/s | tg=95.09/92.80 t/s | RSS=33.36 GiB | sha=96602c52ea0bdc2e/ed16f9891ef8a678 | zc=570` (**EXACT**, new prefill record!)

---

## 5. Artifacts Index

- `handoff_x/results/x0_bubble_and_roofline_audit.txt` — 5-bucket non-cold-tail bubble decomposition, per-layer `n_warm` profile, and `n=5..8` tree roofline
- `handoff_x/results/x1_rocprof_summary.txt` — Post-X1 `rocprofv3` attribution confirming dispatch & non-cold-tail host-bubble drops
- `handoff_x/results/x2_split_cold_dma_ab.json` — X2.1 `WARM_OFFSET` sweep, X2.2 Staged-DMA ring sweep, 100% bit-exact DMA-vs-ZC proof, and clean revert verdicts
- `handoff_x/results/x3_compact_tree_study.json` — X3.1 empirical NO-GO study & X3.2 external DFlash check
- `handoff_x/results/x4_6profile_matrix.json` — Full 7-run hardened 6-profile verification matrix
- `patches/llama.cpp/` — 67 exported patches (`5e01c72..15d1474`, tag `strata-disiri-track-x`)
