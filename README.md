# STRATA-DISIRI: Model-Independent Dynamic MoE Inference Stack

A model-independent, Strata-inspired heterogeneous MoE inference stack built on top of `llama.cpp` + userspace **ROCm 7.13 HIP (`gfx1201`)** for **DISIRI** (AMD Radeon AI PRO R9700 32 GiB + Ryzen 9 9950X AVX-512 + 64 GiB DDR5 + PCIe 5.0 x16).

Unlike upstream Strata—which compiles bespoke per-model C++/CUDA/HIP "shape" engines—this stack works with **any** MoE architecture supported by GGUF (`qwen4exp`, `qwen35moe`, `deepseek`, `glm`, `minimax`, `ling`, `hy4`, etc.).

## Components

1. **Userspace ROCm 7.13 HIP SDK (`.venv/`)**
   - Installed from AMD TheRock `gfx120X-all` prerelease wheels (`rocm[libraries,devel]==7.13.0rc2`) with zero `sudo` or host OS ROCm packages.
   - Built `llama.cpp` (`build-hip/`) with `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_NATIVE=ON -DGGML_HIP_GRAPHS=ON`.

2. **Custom `strata-disiri` Engine Extensions (`llama.cpp` branch `strata-disiri`, HEAD `29375f2`, 30 commits over upstream `5e01c72` / `b13119`)**
   - **EPF1 Pre-Warm & Disjoint VRAM/RAM (`6c1bcfc`):** `LLAMA_MOE_CACHE_PROFILE=<path.epf1>` pre-warms hot experts at startup (~19 GiB/s) and seeds ClassLRU; `LLAMA_MOE_CACHE_DISJOINT=1` reclaims VRAM-resident pages from host page cache via strict interior-aligned `madvise(MADV_DONTNEED)`.
   - **Cross-Model Shared MTP Borrowing (`16f1561`):** `llama_model_borrow_shared_tensors(dft, tgt)` lets lightweight shared MTP drafts (`mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`) borrow `token_embd.weight` & `output.weight` from the target model (eliminating ~838 MiB duplicate weights, upgrading MTP to Q8_0, and guarding dense-MTP `kpool` allocation).
   - **Zero-Sync Decode Pipeline (`46ec8c2`):** Dual-half pinned `ROCm_Host` staging ring in `ggml_backend_sched` eliminates all per-layer `host_read_pending` sync stalls during decode (15,885 syncs → 22 total, 0 during decode), paired with pinned `ids` DtoH and `ggml_backend_event_t` sync in `llama_moe_cache::copy()`.
   - **Double-Buffered Async Prefill Prefetch (`4c074fa`):** Skips blocking router-`ids` sync on large prefill batches (`n_tokens * n_used >= 4 * n_expert`) and overlaps next-tensor VRAM DtoD + Host PCIe 5.0 HtoD DMA on dedicated non-blocking secondary HIP streams (`dtod_be` + `copy_be`) into a 1- or 2-slot VRAM staging buffer while `compute_be` executes MoE GEMMs.
   - **Dual-Band Per-Expert Mixed-Precision GGUF (`cd861cf`, `8681044`):** Pure-GGUF loader (`ffn_{gate,up,down}_exps_cold.weight`, `ffn_exp_perm`, `ffn_exp_map_{hot,cold}`), zero-sync GPU/CPU split dispatch in `build_moe_ffn`, async prefill prefetch on `copy_be` for contiguous `*_exps_cold` tensors, `LLAMA_PIN_COLD_EXPERTS=1` selective contiguous cold pinning, and two-section GPU-head/CPU-tail GGUF packing (`pack_dual_band.py`) for automatic `munmap()` of GPU-resident tensors (`~27.9 GiB` Host RSS on 125B).
   - **Track C Prefill & Decode Fast Paths (`a9fc2e1`, `873e2ba`, `11c3f2f`, `e3531f3`):**
     - **Zero-Copy 3-Slot Prefill Ring (`a9fc2e1`):** `ggml_backend_sched_set_post_split_callback` + `stage_buf` pointer aliasing (with `MATRIX_ROW_PADDING` tail-zeroing and main-thread GPU-side `event_wait`) eliminates redundant VRAM→VRAM `stage_t -> dst` DtoD copies during Dual-Band prefill.
     - **Fused `ffn_gate_up_exps` Hot + Cold (`873e2ba`):** `pack_dual_band.py --fuse-gate-up` interleaves matching `gate`/`up` experts into `ffn_gate_up_exps[_cold].weight`, cutting MoE `mul_mat_id` ops and prefill DMA launches by 33%.
     - **Dual-Band Concurrent Hot/Cold Overlap (`11c3f2f`):** CPU `mul_mat_id` negative-IDs early exit + GPU `hot_out` split isolation in `ggml_backend_sched` lets `ggml_backend_sched_prefetch_inputs()` run CPU `cold_out` concurrently with GPU `hot_out` (`+25.2%` 125B decode, `78.04 t/s` @ 7.7K).
     - **Hybrid Dual-Band + Mini Warm Cache (`e3531f3`):** Opt-in `--moe-cache-mib 1536..2048` wraps only `*_exps_cold` during decode (`ubatch <= 32`) with automatic hottest-first cold-band pre-warm while bypassing the cache for single-DMA contiguous pinned prefill.
     - **Track E Eager 3-Slot Prefill Ring Init (`1d4e44b`):** Allocates the 3-slot zero-copy staging ring on the first real prompt (`ubatch.n_tokens >= 4`, skipping pre-MTP empty warmups) *before* short-prompt decode HIP graph capture consumes `~519 MiB` VRAM — removing the need for an external startup warmup script.
     - **Track F ROCm HIP In-Graph MoE Cache & Hybrid Dual-Band (`8bc6a1b`):** Ports upstream `ade3100` (`ggml_internal_cache_{assign,fill,book}`) to ROCm HIP (`gfx1201`) with 16-block PCIe 5.0 `cache_fill` (`55.08 GB/s`), single-stream execution eliminating RDNA4 cross-queue AQL barrier overhead (`+55.3%` decode), negative-ID guards + `cold_ids`/`build_experts` wiring for Hybrid Dual-Band, and water-filling per-group slot floors (14/14 `test-moe-cache-ops` passing on `ROCm0`).
     - **Track G Shared-Expert Overlap & Fused Multi-Bank HIP Cache (`20a6a31`):** Schedules dense shared experts inside the GPU `hot_out` split during Dual-Band decode (`on_after_hot`, hiding `55 µs/layer` behind CPU `cold_out` with zero extra VRAM), pairs with `--spec-draft-n-ubatch 256` (`-877 MiB` peak VRAM at `64K`), parallelizes L2-hot `cache_book`, and fuses 1–3 bank copies into one 32-block (`55.26 GB/s`) `ggml_internal_cache_fill_multi` kernel (`78.79 t/s` `IQ3_S`, `73.71 t/s` `DB33` coding, `68.02 t/s` `eval_prod_suite`).
     - **Track H Zen 5 AVX-512 Cold-Band MoE Kernels & Selectable Long-Context / `2×64K` Profiles (`b60ffd9`, `0bdc3de`):** Adds bit-exact 512-bit AVX-512BW/VNNI/VBMI single-column and multi-column (`ny=2..4`) weight-reuse kernels for all five `DB33-Blend50` cold quant types (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ4_NL`, `Q2_0`, up to `3.26×` `n=4` speedup, `437/437` `test-backend-ops` PASS) plus decode `mul_mat_id` scheduling wins (`chunk_size=64` for `nr1<=4`, parallel `-1` zeroing, skip inactive `src1` quantization), bringing CPU `cold_out` down to `196 µs/layer` with bit-exact golden SHA-256 parity (`73.83 / 71.38 / 62.67 t/s` synth, `69.0–69.3 t/s` prod 6/6, `74.41 t/s` coding). Also adds opt-in `LLAMA_DUAL_BAND_STATIC_WARM_MIB` (default `0`, leaving full VRAM headroom for `PROFILE=ctx-96k`, `PROFILE=ctx-128k`, and `PROFILE=dual-2x64k`).
     - **Track I Fused `IQ4_NL` MTP Draft (`-1,206 MiB` VRAM) & RDNA 4 (`gfx1201`) Multi-Token `MMVQ` / `MMVQ_MOE` Tuning (`18708eb`):** Re-quantizes only the 3 MoE expert tensors of `MTP-shared-Q8_0` (96.3% of draft VRAM) to `IQ4_NL` and fuses `blk.48.ffn_gate_exps` + `blk.48.ffn_up_exps` → `blk.48.ffn_gate_up_exps` (`1,447.04 MiB`, keeping all 29 dense/attn/HC/indexer/norm tensors untouched, reclaiming `1,206 MiB` total VRAM), paired with bit-exact RDNA 4 `mmvq.cu` tuning (`rows_per_block=2` for `n=2..8`, `nwarps=2` for `n=5..8`, `get_mmvq_mmid_max_batch_rdna4=8`: `+22.3%` `Q6_K n=4`, `+18.2%` `Q8_0 n=4`, `+35.9%` `Q8_0 n=8`, `+59–86%` MoE `MUL_MAT_ID n=8`, `4,401/4,401` `test-backend-ops` PASS). Lifts `speed-64k` to **`75.67 / 72.73 / 64.12 t/s`** synth and **`70.12 t/s`** prod (6/6, peak `77.34 t/s`) at `29,798 MiB` VRAM, while unlocking **full 3-slot zero-copy prefill** on BOTH `1×128K` (`31,427 MiB`, `918 t/s` pp / `45.2 t/s` tg @ 125K) and `2×64K` (`31,408 MiB`, `69.79 t/s` prod, `95.5–108.3 t/s` combined 2-slot decode).
     - **Track J Breaking `80+ t/s` Decode, `113 t/s` `2×64K`, `160K–256K` Native Context & Agentic Prefix Caching (`fcca25a`, `7a675d9`, `f5307e6`, `5e179da`):**
       - **MTP Draft Acceleration (`fcca25a`):** 100% bit-exact KV-only `draft-mtp::process()` fast path (cutting `153 → 44` nodes, skipping dead `wq`/`FA`/`wo`/`MoE-FFN`/`lm_head`), 8 dedicated tiny no-output `ctx_dft` graph/scheduler slots eliminating `process()` ↔ `draft()` realloc ping-pong, and zero-VRAM, zero-quant-loss `Q6_K` vocab-shortlisted draft `lm_head` (`LLAMA_MTP_VOCAB_SHORTLIST=98304`, slicing `[0..98304)` + 288 special tokens directly via `ggml_view_2d` on borrowed `output.weight`: `draft-mtp` `5.33 → 3.83 ms/call`, `-84 MiB` VRAM).
       - **RDNA 4 HIP `IQ3`/`IQ2` Fast Sign Negation (`7a675d9`):** Replaces 16-op emulated `__vcmpne4`/`__vsub4` with exact 5-op two's-complement `ggml_hip_neg4_pos` for strictly-positive `IQ3_XXS`/`IQ3_S`/`IQ2_*` grids (`+23–30%` `MUL_MAT`/`MUL_MAT_ID` on `gfx1201`, `IQ3_XXS n=1` `43.3 → 33.8 µs`, now faster than `IQ4_NL`!).
       - **4-Slot HIP-Graph-Safe `src1_q8_1` Cache (`f5307e6`):** Reuses quantized `Q8_1` activation buffers across sibling `MUL_MAT`/`MUL_MAT_ID` nodes sharing unmodified `src1` (including contiguous reshaped views), strictly self-contained per HIP-Graph chunk (`+1.39 t/s` bit-exact gain even with `Q8_0` MTP).
       - **Zen 5 AVX-512 `ny=2..8` Cold-Band Kernels (`5e179da`):** Extends all 5 AVX-512 multi-column kernels (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ4_NL`, `Q2_0`) to `ny=2..8` (`120/120` CPU `MUL_MAT_ID` PASS), lifting `dual-2x64k` combined 2-slot decode to **`98.75 / 112.97 t/s`** (`512g` / `256g`).
       - **Extended Context & Multi-Repo `--cache-ram`:** Unlocks **`ctx-160k`** (`q8_0/q8_0`, 3-slot ZC, `835 t/s` pp / `40.3 t/s` tg @ `153K`), **`ctx-256k`** native (`q4_0/q4_0`, 3-slot ZC, `663 t/s` pp / `32.2 t/s` tg @ `211K`, `6/6` prod PASS, `96K` & `230K` needle recall PASS), and `--cache-ram 3072` (`10.3–13.8×` faster warm multi-repo TTFT, `24.7s → 1.81–2.40s`, `35.4 GiB` RSS, `0` swap).
     - **Track K `87.2 / 89.7 t/s` Single-User Decode, Full-Layer Zero-Split Static Warm, RDNA 4 `MMQ` Fast-Neg & Hardened `< 32,000 MiB` `233K` Long Context (`70d04f8`, `09bc460`, `3552eae`, `7304299`, `ceb3ff2`):**
       - **MTP `ctx_dft` KV-Only `pp` Reservation & Rotated-KV Fast Path (`70d04f8`, `ceb3ff2`):** Reserves `qwen4exp` MTP `pp` graphs using the KV-only path (`n_outputs = 0`) and adds `llama_mul_mat_hadamard` rotation inside `kv_only` so quantized draft KV (`q8_0`/`q4_0`) keeps the fast path active at `160K` and `256K` — cutting `ctx_dft` `ROCm0 compute buffer` **`557.13 → 10.63 MiB`** (`-546.5 MiB` at `256K`), cutting `160K` `ctx_dft` reallocs `822 → 9`, lifting `211K` prefill `+6.8%` (`663 → 708 t/s`), and pulling `233,337`-token needle recall Peak VRAM from `32,570 → 31,998 MiB` (`-572 MiB`, `626 MiB` free VRAM!).
       - **Selective Per-Layer & Full-Layer Zero-Split GPU Static Warm (`09bc460`):** Adds `LLAMA_DUAL_BAND_STATIC_WARM_LAYERS` and `LLAMA_DUAL_BAND_STATIC_WARM_SPEC` (`il:k` / `a-b:k`) driven by fresh `rocprofv3` per-layer stall profiles (`blk.00`, `blk.47`, `blk.02` top across both `1×64K` and `2×64K`). Full-layer promotion (`k = 341`) eliminates the CPU split, `cold_ids`, `cold_out`, and `ggml_add` completely (`splits = 146 → 137` on `speed-64k` with `0:341,47:341,2:341`, `146 → 143` on `dual-2x64k` with `0:341`), pushing `speed-64k` to **`87.18 / 89.72 t/s`** (`512g` / `256g`) and real coding peak to **`86.14 t/s`** (`78.51` avg) with full 3-slot zero-copy prefill at `31,885 MiB` VRAM.
       - **RDNA 4 `MMQ` Fast Sign Negation & `qwen4exp` Micro-Op Fusions (`3552eae`, `7304299`):** Ports 5-op `ggml_hip_neg4_pos` to all 5 `IQ2`/`IQ3` `MMQ` prefill tile loaders (`+2.7–5.8%` `n=512` `MMQ` TFLOPS), fuses `scale + silu` (`scale_silu_f32_kernel`) + 4-op `dsv4_hc_post` (`inject / hc` absorption) + dim-0 broadcast `sigmoid([1, nt]) * x([ne0, nt])` (`unary_bcast0_mul_kernel`), preserving **100% bit-exact `Q8_0` golden SHAs across all 3 regression gates** (`verify_strata_disiri.sh`: Gate 1 `78.52 t/s` / `1,285 t/s` pp, Gate 2 `75.74 t/s` / `1,399 t/s` pp, Gate 3 `75.96 t/s` / `1,533 t/s` pp).
     - **Track L `95.4 t/s` Coding Peak, `109.8 t/s` `2×64K`, Producer-Fused `Q8_1`, Direct-to-GPU Full Warm, `Q4_0` Draft `lm_head` & Dual-CCD `MUL_MAT_ID` (`60baa06`, `7e3a014`, `f2c98f1`, `a3d06b6`, `29375f2`):**
       - **Producer-Fused `Q8_1` Cache Seeding & Multi-`GET_ROWS` Fusion (`60baa06`, `7e3a014`):** Seeds an 8-slot HIP-Graph-safe `q8_1_cache` directly inside `rms_norm_f32`, `dsv4_hc_pre`, `scale_silu_f32_kernel`, and `unary_gated_op_kernel` (**`-428` `quantize_q8_1` launches/cycle, `-89%`**), fuses 2–3 consecutive `GET_ROWS` sharing a 1D `I32` index tensor (**`-120` launches/cycle** across dual-band IDs + GDN replay), and fixes the RDNA4 `Q6_K` `n=5` `mmq-few` cliff (`+14.4%`), cutting `speed-64k` cycle time `-3.31 ms/cycle` (`87.01 → 90.64 t/s` @ `dmax=3`, 100% bit-exact).
       - **Direct-to-GPU Full-Layer Static Warm & `Q4_0` Draft `lm_head` Shortlist (`f2c98f1`, `a3d06b6`):** Loads full-warm (`k >= n_cold`) cold tensors directly onto `ROCm0`—shrinking the 3-slot ZC prefill staging buffer `3×566 → 3×458 MiB` (`-374 MiB` VRAM, `-2.7 to -3.3 GiB` Host RSS), enabling 4 full GPU layers (`0:341,47:341,2:341,1:341`) on `speed-64k` and `0:341,47:341,22:100` on `dual-2x64k`. Pairs with `draft_max=4` + opt-in contiguous `Q4_0` draft shortlist `lm_head` (`135.4 MiB`, `0%` acceptance drop) to lift `speed-64k` to **`78.13 t/s` prod (6/6)**, **`83.25 t/s` coding avg / `95.38 t/s` peak**, and **`84.41 t/s` @ 7.7K**, and `ctx-160k` to **`92.15 / 83.46 / 70.48 / 42.34 t/s`**.
       - **Dual-CCD 9950X Expert-Contiguous `MUL_MAT_ID` (`29375f2`):** Deterministic LPT partitioning across CCD-local thread groups (`1526/1526` CPU `MUL_MAT_ID` PASS, 100% bit-exact) + `0:341,47:341,22:100` + `spread` lifts `dual-2x64k` to **`109.81 t/s` (`512g`) / `107.66 t/s` (`256g`)** combined 2-slot decode (`81.26–84.32 t/s` fresh 1-slot, `32,204 MiB` VRAM, `33.44 GiB` RSS), while preserving **100% bit-exact golden SHAs across all 3 regression gates**.

3. **Tooling (`tools/` & `scripts/`)**
   - `tools/profile_experts.py`: Parses `MCT1` traces, computes Zipfian VRAM hit-rate curves, and exports `EPF1` profiles.
   - `tools/pack_dual_band.py`: Streaming pure-GGUF v3 packer (supports multi-shard inputs, `--fuse-gate-up`, and `--per-layer-hot <json>`) splitting MoE experts hottest-first into permanent high-precision VRAM hot bands + low-precision CPU cold bands.
   - `tools/mixed_quant_packer.py`: Header-only GGUF analyzer + entropy-guided `llama-quantize --tensor-type` recipe generator.
   - `tools/bench_server.py`: Standardized prompt/decode/RSS/VRAM/greedy-SHA256 benchmark harness.
   - `tools/verify_strata_disiri.sh`: One-command regression & rebase verification gate (`--quick` or full 3-gate SHA-256 + throughput + RSS + zero-copy check).
   - `scripts/launch_strata_disiri.sh`: Production server launcher for DISIRI with selectable Track L named profiles (`PROFILE=speed-64k` default with `LLAMA_DUAL_BAND_STATIC_WARM_SPEC=0:341,47:341,2:341,1:341`, `DRAFT_MAX=4`, `LLAMA_MTP_DRAFT_LM_HEAD_Q4=q4_0`, `ctx-96k`, `ctx-128k`, `ctx-160k`, `ctx-256k`, `dual-2x64k` with `0:341,47:341,22:100` + `DRAFT_MAX=3` + `OMP_PROC_BIND=spread`) on `DB33-Blend50` + `IQ4_NL-exps-Fused` MTP (`DUAL_BAND=1`, `LLAMA_MTP_VOCAB_SHORTLIST=98304`, per-profile `--cache-ram`, `REASONING_FORMAT=deepseek`, `REASONING_BUDGET=512`).
   - `scripts/strata-disiri-llama.service` & `scripts/switch_disiri_model.sh`: Production `systemd --user` service (`Conflicts=disiri-llama-server.service`, `PROFILE=speed-64k` default with native eager 3-slot zero-copy, `32,158 MiB` peak VRAM, `32.7 GiB` RSS w/ 3G cache) and safe `125b [speed-64k|ctx-96k|ctx-128k|ctx-160k|ctx-256k|dual-2x64k] | 35b | status` CLI switcher.
   - `scripts/setup_llama_cpp.sh` & `scripts/sync_patches.sh`: Reproducible `llama.cpp` bootstrap/sync scripts applying the 30 tracked commits under `patches/llama.cpp/` on top of upstream base `5e01c72` (`b13119`).

## Measured Benchmarks on DISIRI (Radeon AI PRO R9700 + Ryzen 9 9950X + 64 GiB DDR5)

> **Hardware Note (Phase 0 + EXPO I):** Enabling BIOS **EXPO I** raised DISIRI's peak AVX-512 DDR5 read bandwidth from **51.11 GB/s → 74.66 GB/s (+46.1%)**.

### 1. 125B `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` + MTP (ChatML 962 & 7,722 ctx, 512-tok greedy decode)
| Configuration | 962 Prefill | 7,722 Prefill | Decode @ 962 | Decode @ 7,722 | Host RSS | VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control A (`DISJOINT=1`, `21504 MiB`, Q4_K_M MTP, pre-EXPO) | 656.9 t/s | 978.4 t/s | 58.82 t/s | 64.27 t/s | 35.8 GiB | 31,907 MiB |
| Control B (`PINNED 46.8G`, `21504 MiB`, Q4_K_M MTP, pre-EXPO) | 786.8 t/s | 1,123.8 t/s | 60.76 t/s | 64.96 t/s | 52.8 GiB | 31,912 MiB |
| Tier 1 Control (`--parallel 1`, `22528 MiB`, `bind=close`) | 664.7 t/s | 986.9 t/s | 64.40 t/s | 64.20 t/s | 34.6 GiB | 32,234 MiB |
| Phase 2A (`shared-Q8_0` MTP, `22272 MiB`) | 654.8 t/s | 982.9 t/s | 62.21 t/s | 67.60 t/s | 34.4 GiB | 32,315 MiB |
| Phase 2B (`+pinned ring & evsync`, `22272 MiB`) | 666.1 t/s | 990.4 t/s | 64.99 t/s | 70.81 t/s | 34.6 GiB | 32,312 MiB |
| Phase 2C Decode Mode (`22272 MiB`, pre-EXPO) | 677.6 t/s | 1,025.7 t/s | 65.30 t/s | 71.38 t/s | 34.5 GiB | 32,530 MiB |
| Phase 2C Prefill Mode (`21504 MiB`, pre-EXPO) | 865.8 t/s | 1,268.8 t/s | 59.53 t/s | 66.98 t/s | 35.2 GiB | 32,469 MiB |
| **Final + BIOS EXPO I Decode Mode (`22272 MiB`, 1-slot)** | **703.4 t/s** | **1,056.2 t/s** | **66.88 t/s** | **72.10 t/s** | **34.5 GiB** | **32,528 MiB** |
| **Final + BIOS EXPO I Prefill Mode (`21504 MiB`, 2-slot)** | **906.2 t/s** | **1,291.3 t/s** | **61.05 t/s** | **69.21 t/s** | **35.2 GiB** | **32,468 MiB** |
| **Track B2 Dual-Band (`45%` hot VRAM + `55%` pinned cold)** | 1,085.4 t/s | 1,396.2 t/s | 57.50 t/s | 62.35 t/s | **27.9 GiB** | **32,204 MiB** |
| **Track C0 Dynamic Cache Decode Mode (`22272 MiB`, `n_max=3`)** | 711.8 t/s | 1,053.4 t/s | 68.17 t/s | 75.44 t/s | 33.9 GiB | 32,519 MiB |
| **Track C3 Fused Dual-Band (`45%` hot, `n_max=4`, C1+C2+C3)** | **1,208.6 t/s** | **1,549.8 t/s** | **71.22 t/s** | **78.04 t/s** | **28.1 GiB** | **32,609 MiB** |
| **Track C3 Fused Dual-Band (`45%` hot, `n_max=3`, C1+C2+C3)** | 1,194.1 t/s | 1,526.7 t/s | **75.05 t/s** | 75.17 t/s | **28.1 GiB** | 32,584 MiB |
| **Track C4 Fused Dual-Band (`40%` hot, 3-slot zero-copy, `-ub 2048`)** | **1,385.6 t/s** | **1,613.6 t/s** | 68.98 t/s | 75.16 t/s | 30.2 GiB | **30,966 MiB** |
| **Track C4 Fused Dual-Band (`40%` hot, 3-slot zero-copy, `-ub 4096` Q4-KV)** | 1,373.2 t/s | **1,648.9 t/s** | 69.88 t/s | 70.83 t/s | 30.7 GiB | 32,561 MiB |
| **Track C4 Hybrid Dual-Band (`40%` hot + `2048 MiB` warm cache, `n_max=4`)** | 1,185.7 t/s | 1,522.1 t/s | 66.70 t/s | 75.62 t/s | 30.3 GiB | 32,493 MiB |
| **Track C5A Mixed-Precision Dual-Band (`35% UD-IQ4_XS + 65% IQ3_S`, `ROCm_Host`, `n_max=3`, `-74.9%` KLD)** | **1,269.7 t/s** | **1,508.7 t/s** | **74.67 t/s** | **71.03 t/s** | **32.6 GiB** | **31,761 MiB** |
| **Track D Production Default (`40K` ctx, `p=1`, `q8_0` KV, 3-slot ZC, `HYBRID=0`, `n_max=3`)** | **1,266.1 t/s** | **1,508.5 t/s** *(1,335 @ 31K)* | **74.96 t/s** | **71.58 t/s** *(63.7 @ 31K)* | **32.75 GiB** | **32,231 MiB** |
| **Track D 2-Slot Concurrent (`32K` ctx / `16K×2`, `p=2`, `q8_0` KV, 3-slot ZC, `n_max=3`)** | **1,273.3 t/s** | **1,511.1 t/s** | **76.03 t/s** | **69.54 t/s** | **32.73 GiB** | **32,189 MiB** |
| **Track E Production `DB33-Blend50` (`64K` ctx, `p=1`, `q8_0` KV, 3-slot ZC, `-72.3%` KLD, `+6.2%` real-task decode)** | **1,260.1 t/s** | **1,508.5 t/s** *(1,258 @ 47K)* | **70.39 t/s** *(65.7 real)* | **67.93 t/s** *(60.6 @ 47K)* | **33.63 GiB** | **31,861 MiB** |
| **Track E 2-Slot Concurrent `DB33-Blend50` (`64K` / `32K×2`, `p=2`, `q8_0` KV, 3-slot ZC)** | **1,266.1 t/s** | **1,515.6 t/s** *(1,346 @ 31K)* | **70.69 t/s** | **68.47 t/s** *(63.6 @ 31K)* | **33.74 GiB** | **31,952 MiB** |
| **Track F HIP In-Graph Pure `IQ3_S` (`21504 MiB`, `ROCm_Host`, `cpu-share=0`, `n_max=3`, exploratory)** | **965.5 t/s** | **1,378.7 t/s** | **75.24 t/s** | **76.38 t/s** | 49.16 GiB | 32,468 MiB |
| **Track F HIP In-Graph Hybrid `DB33-Blend50` (`1536 MiB`, `32K`, `cpu-share=0`, `n_max=3`, `+8.2%` long coding)** | 1,057.5 t/s | 1,417.1 t/s *(1,267 @ 31K)* | 64.20 t/s *(67.9 coding)* | 63.27 t/s *(58.1 @ 31K)* | **33.46 GiB** | **32,199 MiB** |
| **Track G Production Default `DB33-Blend50` (`64K`, `q8_0`, 3-slot ZC, G1 shexp overlap + `ubd=256`, `-72.3%` KLD)** | **1,237.5 t/s** | **1,478.5 t/s** *(1,242 @ 47K)* | **72.83 t/s** *(68.0 real / 73.7 coding)* | **70.43 t/s** *(62.3 @ 47K)* | **33.32 GiB** | **30,984 MiB** |
| **Track G HIP In-Graph Hybrid `DB33-Blend50` (`2048 MiB`, `32K`, `ubd=256`, fused 32-blk fill)** | 1,042.7 t/s | 1,362.2 t/s *(1,261 @ 31K)* | 66.06 t/s *(70.4 coding)* | 65.12 t/s *(59.9 @ 31K)* | **33.28 GiB** | **31,874 MiB** |
| **Track G HIP In-Graph Pure `IQ3_S` (`22272 MiB`, `ROCm_Host`, `ubd=256`, fused 32-blk fill, exploratory)** | **954.6 t/s** | **1,357.6 t/s** | **78.24 t/s** | **78.79 t/s** | 48.98 GiB | 32,413 MiB |
| **Track H Production Default `speed-64k` (`DB33-Blend50`, `1×64K`, 3-slot ZC, Zen 5 AVX-512 + multi-col, `-72.3%` KLD)** | **1,245.8 t/s** | **1,491.2 t/s** *(1,246 @ 47K)* | **73.83 t/s** *(69.0–69.3 prod / 74.4 coding)* | **71.38 t/s** *(62.7 @ 47K)* | **33.48 GiB** | **30,995 MiB** |
| **Track H Extended `ctx-96k` (`DB33-Blend50`, `1×96K`, 3-slot ZC, `q8_0` KV)** | **1,241.6 t/s** | **1,480.7 t/s** *(1,027 @ 94K)* | **73.63 t/s** | **71.32 t/s** *(47.9 @ 94K)* | **33.44 GiB** | **31,780 MiB** |
| **Track H Extended `ctx-128k` (`DB33-Blend50`, `1×128K`, 2-slot ZC, `q8_0` KV)** | 1,055.6 t/s | 1,397.9 t/s *(884 @ 125K)* | **73.26 t/s** | **71.28 t/s** *(44.4 @ 125K)* | **33.52 GiB** | **32,076 MiB** |
| **Track H Dual-Slot `dual-2x64k` (`DB33-Blend50`, `2×64K`, 2-slot ZC, `95.9 t/s` combined 2-slot decode)** | 1,055.4 t/s | 1,340.1 t/s *(1,189 @ 47K)* | **73.58 t/s** *(69.3 prod / 95.9 2-slot)* | **71.25 t/s** *(61.7 @ 47K)* | **33.67 GiB** | **32,052 MiB** |
| **Track I Production Default `speed-64k` (`DB33-Blend50`, `IQ4_NL-Fused` MTP, RDNA4 `mmvq`, `1×64K`, 3-slot ZC)** | **1,245.2 t/s** | **1,483.9 t/s** *(1,247 @ 47K)* | **75.67 t/s** *(70.1 prod / 74.2 coding)* | **72.73 t/s** *(64.1 @ 47K)* | **33.33 GiB** | **29,798 MiB** |
| **Track I Extended `ctx-128k` (`DB33-Blend50`, `IQ4_NL-Fused` MTP, `1×128K`, FULL 3-slot ZC!!)** | **1,246.4 t/s** | **1,492.1 t/s** *(918 @ 125K)* | **75.71 t/s** | **72.42 t/s** *(45.2 @ 125K)* | **33.52 GiB** | **31,427 MiB** |
| **Track I Dual-Slot `dual-2x64k` (`DB33-Blend50`, `IQ4_NL-Fused` MTP, `2×64K`, FULL 3-slot ZC!!)** | **1,250.3 t/s** | **1,493.3 t/s** *(1,250 @ 47K)* | **76.06 t/s** *(69.8 prod / 95.5–108.3 2-slot)* | **72.65 t/s** *(63.4 @ 47K)* | **33.67 GiB** | **31,408 MiB** |
| **Track J Production Default `speed-64k` (`DB33-Blend50`, KV-only MTP + `shortlist=98304` + HIP IQ3/IQ2 + `q8_1` cache, 3-slot ZC)** | **1,263.2 t/s** | **1,525.7 t/s** *(1,296 @ 47K)* | **79.82 t/s** *(72.7 prod / 80.1 peak / 78.6 coding / 82.3 peak)* | **75.92 t/s** *(64.7 @ 47K)* | **33.32–36.0 GiB** *(w/ 3G cache)* | **29,719 MiB** |
| **Track J Extended `ctx-160k` (`DB33-Blend50`, `1×160K`, `q8_0/q8_0`, FULL 3-slot ZC!!)** | **1,225.6 t/s** | **1,467.6 t/s** *(835 @ 153K)* | **78.40 t/s** | **72.03 t/s** *(40.3 @ 153K)* | **33.53 GiB** | **~31,950 MiB** *(`-ub 1024`)* |
| **Track J Native `ctx-256k` (`DB33-Blend50`, `1×256K`, `q4_0/q4_0`, FULL 3-slot ZC, `230K` needle PASS, `6/6` prod PASS)** | **1,224.6 t/s** | **1,250.2 t/s** *(663 @ 211K)* | **73.35 t/s** *(65.2 prod)* | **70.80 t/s** *(32.2 @ 211K)* | **33.52 GiB** | **32,144 MiB** *(`ubd=64`)* |
| **Track J Dual-Slot `dual-2x64k` (`DB33-Blend50`, Zen 5 `ny=2..8`, `2×64K`, FULL 3-slot ZC!!)** | **1,288.1 t/s** | **1,268.2 t/s** *(@ 42K)* | **76.30 t/s** *(98.75–112.97 combined 2-slot)* | **72.55 t/s** *(63.4 @ 42K)* | **33.68 GiB** | **31,422 MiB** |
| **Track K Production Default `speed-64k` (`DB33-Blend50`, full-layer warm `0:341,47:341,2:341`, `splits=137`, 3-slot ZC)** | **1,273.5 t/s** | **1,536.5 t/s** *(1,303 @ 47K)* | **87.18 t/s** *(89.72 @ 256g / 73.0 prod / 78.5 coding / 86.1 peak)* | **74.78 t/s** *(64.4 @ 47K)* | **36.02 GiB** *(w/ 3G cache)* | **31,885 MiB** |
| **Track K Dual-Slot `dual-2x64k` (`DB33-Blend50`, full-layer warm `0:341`, `splits=143`, 3-slot ZC)** | **1,295.0 t/s** *(@ 4K)* | **1,248.3 t/s** *(@ 43K)* | **79.74 t/s** *(99.82–104.08 combined 2-slot)* | *(99.99% 43K retention)* | **35.25 GiB** | **32,076 MiB** |
| **Track K Extended `ctx-160k` (`DB33-Blend50`, `1×160K`, `q8_0/q8_0`, rotated-KV `kv_only`, `-427 MiB` VRAM, 3-slot ZC)** | **1,271.0 t/s** | **1,303.3 t/s** *(821 @ 153K)* | **79.77 t/s** | **76.50 t/s** *(40.3 @ 153K)* | **33.35 GiB** | **31,341 MiB** |
| **Track K Native `ctx-256k` (`DB33-Blend50`, `1×256K`, `q4_0/q4_0`, rotated-KV `kv_only`, `233K` needle PASS, `-572 MiB` VRAM)** | **1,274.7 t/s** | **1,324.9 t/s** *(708 @ 211K / 644 @ 233K)* | **74.17 t/s** *(66.0 prod)* | **68.31 t/s** *(29.7 @ 211K / 28.9 @ 233K)* | **33.34 GiB** | **31,998 MiB** *(@ 233K)* |
| **Track L Production Default `speed-64k` (`DB33-Blend50`, `0:341,47:341,2:341,1:341`, `dmax=4+q4_0`, Q8_1+GET_ROWS fused, 3-slot ZC)** | **1,280.9 t/s** | **1,540.9 t/s** *(1,278 @ 47K)* | **87.91 t/s** *(90.64 @ d3 / 78.1 prod / 83.3 coding / **95.38 peak**)* | **84.41 t/s** *(67.0 / 73.1 @ 47K)* | **32.72 GiB** *(w/ 3G cache)* | **32,158 MiB** |
| **Track L Dual-Slot `dual-2x64k` (`DB33-Blend50`, `0:341,47:341,22:100`, `dmax=3`, dual-CCD `spread`, 3-slot ZC)** | **1,243.7 t/s** *(@ 4K)* | **1,256.3 t/s** *(@ 33K)* | **81.26 / 84.32 t/s** *(**109.81 / 107.66** combined 2-slot)* | *(99.94% 33K retention)* | **33.44 GiB** | **32,204 MiB** |
| **Track L Extended `ctx-160k` (`DB33-Blend50`, `1×160K`, `q8_0/q8_0`, `dmax=4+q4_0`, 3-slot ZC)** | **1,269.4 t/s** | **1,302.5 t/s** *(812 @ 157K)* | **92.15 t/s** | **83.46 t/s** *(70.5 @ 47K / 42.3 @ 157K)* | **34.14 GiB** | **31,526 MiB** |
| **Track L Native `ctx-256k` (`DB33-Blend50`, `1×256K`, `q4_0/q4_0`, `233K` needle PASS, `6/6` prod PASS, 3-slot ZC)** | — | **699.6 t/s** *(@ 216K)* / **663.4 t/s** *(@ 233K)* | **68.02 t/s** *(prod avg, 71.2 peak)* | **26.93 t/s** *(@ 216K)* / **29.17 t/s** *(@ 233K)* | **33.35 GiB** | **31,994 MiB** *(@ 233K)* |

### 2. Track B2 / Track C Dual-Band Per-Expert Mixed-Precision (`Qwen4-35B-A3B`, Unseen 2K Text)
| Variant | Size | Hot VRAM | PPL | Mean KLD vs Q4_K_XL | Median KLD | 962 / 7.7K Prefill | Decode @ 962 / 7.7K |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference `UD-Q4_K_XL` | 23.02 GiB | 23.02 GiB | 5.9912 | 0.0000 | 0.0000 | — | — |
| Uniform `GSQ-RCO-IQ3_S` | 15.47 GiB | 15.47 GiB | 6.0369 | 0.0847 | 0.0474 | — | — |
| Track B2 Dual-Band (`40% Q4_K_XL + 60% IQ3_S`, unfused) | 18.39 GiB | 7.94 GiB | 5.9247 | 0.0300 (-64.6%) | 0.0163 | 2,538.4 / 2,980.8 t/s | 53.11 / 49.31 t/s |
| **Track C Fused Dual-Band (`40% Q4_K_XL + 60% IQ3_S`, C1+C2+C3)** | **18.39 GiB** | **7.94 GiB** | **5.9338** | **0.0293 (-65.4%)** | **0.0155** | **2,887.3 / 3,215.5 t/s** | **60.18 / 56.91 t/s** |
| **Track C5B Fused Dual-Band (`40% Q4_K_XL + 60% Q4_0`, `--load-mode none` `ROCm_Host`)** | **21.18 GiB** | **7.94 GiB** | **5.9219** | **0.0267 (-68.4%)** | **0.0124** | **2,954.2 / 3,304.6 t/s** | **60.26 / 58.43 t/s** |

For complete reports, see [`handoff/results/FINAL_REPORT.md`](handoff/results/FINAL_REPORT.md), [`handoff_b1_b2/results/FINAL_REPORT_B1_B2.md`](handoff_b1_b2/results/FINAL_REPORT_B1_B2.md), [`handoff_c/results/FINAL_REPORT_C.md`](handoff_c/results/FINAL_REPORT_C.md), [`handoff_d/results/FINAL_REPORT_D.md`](handoff_d/results/FINAL_REPORT_D.md), [`handoff_e/results/FINAL_REPORT_E.md`](handoff_e/results/FINAL_REPORT_E.md), [`handoff_f/results/FINAL_REPORT_F.md`](handoff_f/results/FINAL_REPORT_F.md), [`handoff_g/results/FINAL_REPORT_G.md`](handoff_g/results/FINAL_REPORT_G.md), [`handoff_h/results/FINAL_REPORT_H.md`](handoff_h/results/FINAL_REPORT_H.md), [`handoff_i/results/FINAL_REPORT_I.md`](handoff_i/results/FINAL_REPORT_I.md), [`handoff_j/results/FINAL_REPORT_J.md`](handoff_j/results/FINAL_REPORT_J.md), [`handoff_k/results/FINAL_REPORT_K.md`](handoff_k/results/FINAL_REPORT_K.md), and [`handoff_l/results/FINAL_REPORT_L.md`](handoff_l/results/FINAL_REPORT_L.md).

## Quick Start

```bash
# Start/stop the authenticated Track L 125B production systemd service (port 8080, DB33-Blend50 + IQ4_NL-Fused MTP, PROFILE=speed-64k, warm=0:341,47:341,2:341,1:341, dmax=4+q4_0, cache-ram=3072, eager 3-slot ZC)
systemctl --user start strata-disiri-llama.service
# Or switch safely between 125B ROCm0 (with optional profile) and legacy 35B Vulkan services:
/home/asens/Projects/STRATA/scripts/switch_disiri_model.sh 125b              # default PROFILE=speed-64k (78.1 prod / 95.4 coding peak, 32,158 MiB VRAM)
/home/asens/Projects/STRATA/scripts/switch_disiri_model.sh 125b ctx-160k     # 1x160K q8_0/q8_0, dmax=4+q4_0, 3-slot ZC (92.2 / 42.3 t/s @ 157K, 31,526 MiB VRAM)
/home/asens/Projects/STRATA/scripts/switch_disiri_model.sh 125b ctx-256k     # 1x256K native q4_0/q4_0, 3-slot ZC (68.0 prod, 31,994 MiB @ 233K)
/home/asens/Projects/STRATA/scripts/switch_disiri_model.sh 125b dual-2x64k   # 2x64K dedicated slots, warm=0:341,47:341,22:100, dmax=3, spread (109.8 t/s combined)
/home/asens/Projects/STRATA/scripts/switch_disiri_model.sh status

# Run manually with selectable Track K runtime profiles on the same DB33-Blend50 + IQ4_NL-Fused MTP:
/home/asens/Projects/STRATA/scripts/launch_strata_disiri.sh                          # PROFILE=speed-64k (default: 1x64K, warm=0:341,47:341,2:341, 3-slot ZC, 31,885 MiB VRAM, 87+ t/s)
PROFILE=ctx-96k    /home/asens/Projects/STRATA/scripts/launch_strata_disiri.sh       # 1x96K, 3-slot ZC
PROFILE=ctx-128k   /home/asens/Projects/STRATA/scripts/launch_strata_disiri.sh       # 1x128K, 3-slot ZC
PROFILE=ctx-160k   /home/asens/Projects/STRATA/scripts/launch_strata_disiri.sh       # 1x160K, q8_0/q8_0, 3-slot ZC (821 t/s pp / 40.3 t/s tg @ 153K, 31,341 MiB)
PROFILE=ctx-256k   /home/asens/Projects/STRATA/scripts/launch_strata_disiri.sh       # 1x256K native, q4_0/q4_0, 3-slot ZC (708 t/s pp @ 211K, 31,998 MiB @ 233K)
PROFILE=dual-2x64k /home/asens/Projects/STRATA/scripts/launch_strata_disiri.sh       # 2x64K dedicated slots, warm=0:341, 3-slot ZC (99.8-104.1 t/s combined decode)

# Opt-in Track G HIP In-Graph Hybrid mode (DB33-Blend50, 2048 MiB warm cache, 70.36 t/s coding, 31,874 MiB VRAM)
HYBRID_CACHE_MIB=2048 HYBRID_CPU_SHARE=0 CTX=32768 /home/asens/Projects/STRATA/scripts/launch_strata_disiri.sh

# Opt-in Track G HIP In-Graph Pure Dynamic Cache mode (IQ3_S, ROCm_Host, 78.24 / 78.79 t/s decode, exploratory ~49.0 GiB RSS)
DUAL_BAND=0 CACHE_MIB=22272 CPU_SHARE=0 CTX=16384 /home/asens/Projects/STRATA/scripts/launch_strata_disiri.sh

# Legacy Dynamic Cache mode (IQ3_S, mmap disjoint, decode-optimized 22272 MiB or prefill-optimized 21504 MiB)
DUAL_BAND=0 CACHE_MIB=22272 CTX=16384 /home/asens/Projects/STRATA/scripts/launch_strata_disiri.sh

# Run regression verification gate (--quick for Option 5A Dual-Band only, or omit --quick for full 3-gate check)
/home/asens/Projects/STRATA/tools/verify_strata_disiri.sh --quick
```

To restore the previous Qwen4-35B-A3B Vulkan service:
```bash
/home/asens/Projects/STRATA/scripts/switch_disiri_model.sh 35b
# or: systemctl --user start disiri-llama-server.service
```
