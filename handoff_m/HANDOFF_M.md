# STRATA-DISIRI Track M Handoff: Breaking `125–145+ t/s` `2×64K` Multi-Agent, `95–102+ t/s` Sustained Single-User Decode, Deep HIP Fusions & GPU Draft Argmax, Offline `DB33-v2` Non-Uniform Repack, and `160K–256K` FlashAttention Acceleration

**Date:** 2026-12-10  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3: CCD0 cores `0–7`, CCD1 cores `8–15`) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `90 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` -> `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-l-95tps-q81-rebalance`, HEAD `491c87c`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `29375f2`, tag `strata-disiri-track-l`, 30 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_m/state_m.json`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_m/bench_m.sh`  
**Zero Downloads Required:** 100% local models & tools (`DB33-Blend50`, `IQ3_S`, `MTP-shared-IQ4_NL-exps-Fused`, `MTP-shared-Q8_0`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `tools/pack_dual_band.py`, `profiles/qwen38_125b_blend50_coding_merged8k.epf1`, `handoff_l/results/l0_rocprof_summary.txt`, `handoff_l/results/FINAL_REPORT_L.md`).

---

## Executive Context & Four Connected Workstreams (`M1`–`M4`)

Track L (`491c87c` / `29375f2`, 5 atomic commits `0026–0030`) delivered:
- **`60baa06` (Patch 0026):** Producer-fused `Q8_1` cache seeding across `rms_norm_f32`, `dsv4_hc_pre`, `scale_silu_f32_kernel`, and `unary_gated_op_kernel` (`8`-slot HIP-Graph-safe `q8_1_cache`), cutting `quantize_q8_1<float>` dispatches **`481.0 → 53.0`/cycle (`-89%`, `-428` launches/cycle)**.
- **`7e3a014` (Patch 0027):** Multi-`GET_ROWS` fusion for 2–3 consecutive gathers sharing a 1D `I32` index tensor (`-48` dual-band ID launches + `-72` GDN replay launches = `-120` launches/cycle) + RDNA 4 `Q6_K` `n=5` `mmq-few` fix (`+14.4%`, unlocking `draft_max = 4`).
- **`f2c98f1` (Patch 0028):** Direct-to-GPU full-layer static warm (`k >= n_cold` loads cold tensors directly on `ROCm0`, shrinking 3-slot ZC staging `3×566 → 3×458 MiB` when `blk.47` is promoted: `-374 MiB` Peak VRAM, `-2.7 to -3.3 GiB` Host RSS) + opt-in `LLAMA_DUAL_BAND_HOT_DEMOTE_SPEC`.
- **`a3d06b6` (Patch 0029):** Opt-in contiguous `Q4_0`/`IQ4_NL` draft shortlist `lm_head` (`LLAMA_MTP_DRAFT_LM_HEAD_Q4=q4_0`, `135.4 MiB`, 0% acceptance drop, `-120 µs/cycle` at `dmax=4`).
- **`29375f2` (Patch 0030):** Dual-CCD 9950X expert-contiguous LPT scheduling in CPU `MUL_MAT_ID` (`1526/1526` PASS, 100% bit-exact).

Measured Track L production baselines (`29375f2`, all 3-gate `verify_strata_disiri.sh` golden SHAs 100% bit-exact):
- **`speed-64k` (`0:341,47:341,2:341,1:341`, `dmax=4 + q4_0 lm_head`, `splits=90/134`, 3-slot ZC, `--cache-ram 3072`):**
  - `eval_prod_suite.py` (6/6 PASS): **`78.13 t/s` avg** (`80.23` peak); 3-prompt coding: **`83.25 t/s` avg / `95.38 t/s` peak**.
  - Synth (`962 / 7722 / 46757`): `512g = 87.91 / 84.41 / 67.02 t/s` (`90.64 t/s` @ `dmax=3`), `256g = 89.52 / 84.89 / 73.13 t/s`, `pp = 1,281 / 1,541 / 1,278 t/s`, **`32,158 MiB` Peak VRAM**, **`32.72 GiB` Peak RSS** (with 3G `--cache-ram`, `1.79–1.87 s` warm TTFT, `0` swap), `0` HIP-Graph failures (`461` reused).
- **`dual-2x64k` (`0:341,47:341,22:100`, `dmax=3`, `-ctkd q8_0 -ctvd q8_0`, `spread`, 3-slot ZC):**
  - Combined 2-slot decode: **`109.81 t/s` (`512g`, `64.24` agg wall) / `107.66 t/s` (`256g`)**, fresh 1-slot **`81.26 / 84.32 t/s`**, `33,645/33,664` (`99.94%`) parked retention, **`32,204–32,227 MiB` VRAM**, **`33.44 GiB` RSS**.
- **`ctx-160k` (`q8_0/q8_0`, `dmax=4 + q4_0`, 3-slot ZC, `31,526 MiB` VRAM, `34.14 GiB` RSS):** `pp = 1,269 / 1,303 / 1,161 / 812 t/s`, **`tg = 92.15 / 83.46 / 70.48 / 42.34 t/s`** @ `157K`.
- **`ctx-256k` (`q4_0/q4_0`, `dmax=3`, 3-slot ZC, `31,994 MiB` @ `233K`, `33.35 GiB` RSS):** `6/6` prod (`68.02 t/s`, `71.22` peak), `216K` `699.6 pp / 26.93 tg`, **`233,337`-tok needle PASS** (`663.4 pp / 29.17 tg`, `0` swap).

Track L's empirical results exposed **the exact four remaining performance walls** that Track M targets directly:
1. **`dual-2x64k` `n = 10` (`draft_max = 4`) MMVQ/MMQ Cliff (`109.8 → 120–128+ t/s` with zero extra VRAM):**
   - In Track L (`l4_b_w047_dmax4_q40`), enabling `dmax = 4` on `dual-2x64k` jumped fresh single-slot decode `+4.1 t/s` (`76.6 → 80.7 t/s`), **but crashed 2-slot concurrent decode to `47.08 t/s`** solely because `ubatch = 2 × 5 = 10 > MMVQ_MAX_BATCH_SIZE (8)`!
   - Meanwhile, `mmq_few_wmma` ALREADY supports `n = 6..16` for dense `Q6_K`/`Q8_0`, and `mul_mat_vec_q_moe` only needs `ncols_dst <= 10` on RDNA 4!
2. **Remaining `~2,450` HIP Dispatches/Cycle (`~7.4 ms` Launch Gaps) + MTP Draft `394 KB × 4` Logits D2H (`speed-64k` `88–95 → 95–102+ t/s`):**
   - `48×` dense shared experts (`ffn_gate_shexp` + `ffn_up_shexp` + `swiglu` = 3 kernels/layer because `mmvq.cu` `has_fusion` is restricted to `ncols_dst == 1`) + `52×` `shared_gate` (`sigmoid + bcast_mul`, where `unary_bcast0_mul` didn't match in `fusion.cu`).
   - `48×` post-MoE tail (`add(hot, cold)` + `moe_weighted_reduction_f32` + `add(shexp)` = 3 tiny 1.3–2.6 µs kernels on `[2560, 4..5]`) + `36×` back-to-back GDN `ssm_alpha` + `ssm_beta` `mul_mat_vec_f`.
   - `4×` MTP draft steps copying `98,592 × 4 B = 394 KB` logits D2H per step for greedy argmax (`~4.5 ms/cycle` draft wall time) + linear draft pos-3 acceptance dropping to `36.5%` (opportunity for depth-1 adaptive branching inside `n = 5`).
3. **DDR5 Cold-Expert Bandwidth Wall on `dual-2x64k` (`~1.84 GB/cycle` ÷ `~85 GB/s` ≈ `21.6 ms`, Target `130–150+ t/s`):**
   - Track L proved *runtime* `hot_demote` loses speed because it creates a second CPU `mul_mat_id` chain (`hot_tail_out`) with heavy `Q4_K` weights, while small HIP Hybrid mini-caches (`1280–1792 MiB`) thrash PCIe and exceed `32,300 MiB` VRAM.
   - An **offline non-uniform repack (`DB33-v2` via `tools/pack_dual_band.py --per-layer-hot <json>`)** has **zero** runtime `hot_tail` overhead: moving ~40 hot slots from the 12 lowest-stall middle layers cleanly into their existing `IQ2_S`/`IQ3_XXS` cold tensor permanently promotes 5–6 top-stalling layers (`blk.22, 38, 28, 02, 07, 47`) to 100% GPU (`0` CPU splits), and optional cold-tail `IQ2_XXS`/`IQ2_XS` compression cuts `2×64K` DDR5 traffic another `25–30%`!
4. **Long-Context (`160K–256K`) QSA Attention Overhead (`42.3 / 29.2 t/s` → `50+ / 36+ t/s`):**
   - Every QSA layer (`12` layers/cycle) currently launches `2×` separate `dequantize_block_q8_0_f16` kernels right before `flash_attn_tile` ([l0_rocprof_summary.txt](file:///home/asens/Projects/STRATA/handoff_l/results/l0_rocprof_summary.txt#L224-L225)), and `flash_attn_tile` split-K / tile parameters for `128K–256K` `Q8_0`/`Q4_0` KV have not been tuned for RDNA 4 (`gfx1201`).

Track M executes cleanly across `M0 → M1 → M2 → M3 → M4 → M5`, keeping **only** verified net wins that pass all unit, HIP-Graph, quality, and 3-gate bit-exact regression checks.

---

## Pre-Audited Files, Line Numbers & Technical Mechanics

### Environment & Build Reminders
- **CMake:** Always prefix `PATH="/home/asens/Projects/STRATA/.venv/bin:$PATH"` before `cmake --build /home/asens/Projects/STRATA/build-hip --target ... -j32`.
- **ROCm0 Exclusivity:** Always pass `HIP_VISIBLE_DEVICES=0` / `--device ROCm0` (never touch `ROCm1` gfx1036 iGPU).
- **Disk Budget Caution (`90 GiB` free on `/`):** `DB33-Blend50` is `~55 GiB`. Before running any offline `DB33-v2` repack in `M3`, verify free disk (`>= 85 GiB` so `90 - 55 = 35 GiB >= 25 GiB` ceiling!), NEVER delete the original `DB33-Blend50` (required for Gate 3 bit-exact golden SHAs!), and clean up rejected experimental GGUFs immediately.

---

### Workstream 1 (`M1`) — Unlocking `n = 9..10` (`draft_max = 4`) on `dual-2x64k` for RDNA 4 (`109.8 → 120–128+ t/s`)
- **Pre-audited code targets:**
  - `ggml/src/ggml-cuda/ggml-cuda.cu:2321, 2375` (`MMVQ_MAX_BATCH_SIZE` & `MMVF_MAX_BATCH_SIZE` gate `mul_mat_vec_q` / `mul_mat_vec_f` vs general `MMQ` / `cuBLAS`).
  - `ggml/src/ggml-cuda/mmq-few.cu:1396, 1593, 1682` (`mmq_few_wmma_ncols_range`: ALREADY supports `n = 6..16` for `Q6_K`, `Q8_0`, etc. on RDNA 4!).
  - `ggml/src/ggml-cuda/mmvq.cu:272-296, 1055-1246, 1338-1439` (`get_mmvq_mmid_max_batch_rdna4`, `mul_mat_vec_q_moe`, `mul_mat_vec_q_switch_ncols_dst`).
- **Root cause of the `n = 10` (`47.08 t/s`) cliff to verify via `rocprofv3` in `M0`:**
  1. Check which kernels fired at `n = 10` (`2 slots × 5 tokens`) in `l4_b_w047_dmax4_q40`:
     - **Dense `Q6_K`/`Q8_0`:** Did `mmq-few` catch `n = 10`, or did `ggml_cuda_should_use_mmvq` / `ne00 % QK_K != 0` / small `M` fall back to slow general `MMQ` or `hipBLAS`?
     - **MoE `MUL_MAT_ID` (`mul_mat_vec_q_moe`):** `get_mmvq_mmid_max_batch_rdna4` returns `MMVQ_MAX_BATCH_SIZE` (`8`), so at `n = 10` ALL 48 layers' hot MoE `IQ3_XXS`/`IQ4_XS`/`Q5_0`/`IQ4_NL` projections fell off `mul_mat_vec_q_moe` onto general `MMQ` (`+25 ms/cycle`!!)!
     - **`mul_mat_vec_f<float>` (`F32` router / GDN `alpha`/`beta` / `hc_up`):** `ne2 <= MMVF_MAX_BATCH_SIZE (8)` fell off `mmvf` onto `hipBLAS`!
     - **Check `mul_mat_vec_q_moe` kernel (`mmvq.cu:1060-1169`):** `token_idx = threadIdx.y` and `blockDim.y = ncols_dst`! Extending `mul_mat_vec_q_moe` to support `ncols_dst <= 16` (or `<= 10`, with `nwarps = ncols_dst` up to `10` = `320` threads/block on wave32 RDNA 4!) requires **zero** new template instantiations and keeps `n = 1..8` 100% bit-identical!
     - **Check `mmvf.cu` (`MMVF_MAX_BATCH_SIZE`) & `mmq-few.cu`:** Ensure dense `Q6_K`/`Q8_0` at `n = 9..10` stays on `mmq_few_wmma` (or `mmvq` for non-`QK_K`-aligned shapes) and `F32` stays on `mmvf` (or fast batched GEMV) with **zero HIP-Graph capture failures** (`GGML_CUDA_GRAPH_DEBUG=1`)!
- **Benchmark & Gate:**
  - Verify `test-backend-ops test -b ROCm0 -o MUL_MAT,MUL_MAT_ID` (including `n = 9, 10`) AND `test-backend-ops perf` at `n = 8` vs `n = 10`.
  - Benchmark `dual-2x64k` (`0:341,47:341,22:100`, `spread`, `-ctkd q8_0 -ctvd q8_0`) with `DRAFT_MAX=4` (`512g` & `256g`, `32,300 MiB` VRAM cap, `3-slot ZC`) vs Track L `109.81 / 107.66 t/s`!

---

### Workstream 2 (`M2`) — Deep HIP Kernel Fusions & GPU-Side MTP Draft Argmax (`speed-64k` `88–95 → 95–102+ t/s`)
- **Pre-audited code targets:**
  1. **M2.1 — Multi-Token `gate + up + swiglu` Fusion in `mmvq.cu` (`-96` launches/cycle) + Fix `unary_bcast0_mul` (`-52` launches/cycle):**
     - `ggml/src/ggml-cuda/mmvq.cu:1195-1207` (`GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1")`!) + `ggml/src/ggml-cuda/fusion.cu` (where `ggml_cuda_mm_fusion_args_device` is populated for `GGML_OP_SWIGLU` / `MUL_MAT` pairs).
     - Enable `has_fusion` in `mul_mat_vec_q` for `ncols_dst = 4, 5` (and `8`), eliminating 2 launches per layer across all 48 dense shared experts (`ffn_gate_shexp` + `ffn_up_shexp` + `swiglu` → 1 launch, sharing `Q8_1` input loads, and seeding `q8_1_cache` if `down_shexp` consumes it!).
     - Debug why `unary_bcast0_mul` (`fusion.cu`) failed to match `shared_gate` (`mul_mat_vec_f` → `sigmoid` → `bcast_mul`, `52` calls/cycle in [l0_rocprof_summary.txt](file:///home/asens/Projects/STRATA/handoff_l/results/l0_rocprof_summary.txt#L48-L49)) — likely an intervening view/reshape or `add_alloc_deps` check — and fix it (`-52` launches/cycle, `~0.25 ms/cycle`).
  2. **M2.2 — Fused Post-MoE Reduction (`hot + cold + weighted_reduction + shexp`, `-96` launches/cycle) & Sibling `F32` `ssm_alpha`/`ssm_beta` (`-36` launches/cycle):**
     - `ggml/src/ggml-cuda/fusion.cu:896-960, 2746, 3433` (`ggml_cuda_match_moe_weighted_reduction` & `ggml_cuda_op_moe_weighted_reduction`):
       - Currently every Dual-Band layer runs: `k_bin_bcast<add>(hot_out, cold_out)` → `moe_weighted_reduction_f32` → `k_bin_bcast<add>(moe_out, shexp_out)`.
       - Extend `moe_weighted_reduction_f32` to accept optional `hot_out` + `cold_out` (adding them in registers before multiplying by router weights!) and optional `shexp_out` (adding it before final store!) — eliminating **2 launches and 2 full `[2560, 10, 4..5]` / `[2560, 4..5]` VRAM round-trips per layer** (`-96` launches/cycle, `~0.6–0.8 ms/cycle`)!
       - **Strict parity check:** Keep exact FP32 summation order `(hot + cold) * w` then `+ shexp` so `verify_strata_disiri.sh` stays **100% bit-exact**!
     - Audit GDN's back-to-back `ssm_alpha` + `ssm_beta` `mul_mat_vec_f<float, 4>` (`36×2` launches in `src/models/qwen4exp.cpp`) for sibling fusion (`-36` launches/cycle).
  3. **M2.3 — GPU-Side In-Graph Greedy `argmax` for MTP `draft()` (~`0.4–0.6 ms/cycle`) + *(Stretch)* Adaptive Depth-1 Speculative Tree:**
     - `src/models/qwen4exp.cpp:780-810` + `common/speculative.cpp` (`draft-mtp` greedy sampling loop):
       - Today each of the 4 draft steps copies `98,592 × 4 B = 394 KB` logits D2H to CPU (`1.58 MB/cycle`) and runs a CPU argmax loop while `ROCm0` idles!
       - Add an opt-in fast path (`LLAMA_MTP_GPU_ARGMAX=1` or automatic when `temperature == 0 && p_min == 0`) appending `ggml_argmax(ctx0, cur)` inside `build_nextn` and transferring ONLY the 4-byte `int32_t` token ID D2H (mapping shortlisted index back via `shortlist_head` / `shortlist_tail_start`)!
     - *(Stretch if M1–M2.3 complete ahead of schedule)*: Prototype a depth-1 2-branch speculative tree inside the `n = 5` verify budget when pos-0/pos-1 draft probability `< 0.70`, targeting `mean acc len 3.35 → 3.7–3.9`!

---

### Workstream 3 (`M3`) — Offline Non-Uniform `DB33-v2` Repack & Optional Cold-Tail Compression (`dual-2x64k` `125 → 135–150+ t/s`, `speed-64k` `+2–3 t/s`)
- **Why offline `DB33-v2` succeeds where runtime `hot_demote` failed:**
  - In Track L, runtime `hot_demote` added a second CPU `mul_mat_id` chain (`hot_tail_out`) with heavy `Q4_K` weights, adding `+0.8–5.0 ms/cycle` of CPU overhead.
  - `tools/pack_dual_band.py` **ALREADY supports `--per-layer-hot <json>`** (`tools/pack_dual_band.py:286`)! An offline repack merges demoted experts cleanly into the existing cold tensor (`IQ2_S`/`IQ3_XXS`) — **zero** `hot_tail` ops, **zero** extra CPU splits, and exact same dual-band GGUF schema!
- **Design (`M3.1` — Stall-Guided Non-Uniform `DB33-v2`):**
  1. Using `M0`'s `rocprofv3` per-layer stall table (and Track L's `l0_rocprof_summary.txt`), design a per-layer hot JSON (`handoff_m/db33_v2_per_layer_hot.json`):
     - Trim `12–16` lowest-stall middle layers (`blk.08, 09, 15, 16, 20, 23, 31, 32, 36, 39, 40, 41, 43, 44, 45`) from `171 → 128–136` hot experts (`~40` experts × `14` layers × `2.1 MiB` ≈ `1.2 GiB` reclaimed VRAM; or `~1.8 GiB` if trimmed to `115`).
     - Re-allocate that VRAM directly into permanent **100% full-GPU (`512` hot / `0` cold!)** layers for the top stalling layers (`blk.00, 47, 02, 22, 38, 28`, and `blk.01`!), keeping total model VRAM **identical** to `DB33-Blend50` while eliminating `6–7` full CPU splits permanently on BOTH `speed-64k` AND `dual-2x64k`!
  2. **Strict Quality & Disk Gates:**
     - Confirm `>= 85 GiB` free on `/` before packing; keep original `DB33-Blend50` **100% untouched** (Gate 3 regression still verifies original `DB33-Blend50` bit-exact!).
     - Measure KLD / PPL on unseen validation text via `llama-perplexity` — promote `DB33-v2` **ONLY** if KLD delta `<= +0.005` vs `DB33-Blend50`, `eval_prod_suite.py` passes `6/6`, AND `speed-64k` + `dual-2x64k` show clear net `tg` wins!
- **Optional (`M3.2` — Cold-Tail `IQ2_XXS`/`IQ2_XS` Compression):**
  - Only if disk allows and `M3.1` is clean: evaluate compressing only the bottom 50% of cold experts (ranks `341..511`, least frequently routed) to `IQ2_XXS`/`IQ2_XS` (`2.1–2.3 bpw`) to cut `2×64K` DDR5 reads another `25–30%` and Host RSS `-5–7 GiB`. Keep ONLY if KLD stays within `+0.008` and `6/6` prod + `233K` needle PASS.

---

### Workstream 4 (`M4`) — Long-Context (`160K–256K`) FlashAttention Acceleration (`42.3 / 29.2 t/s` → `50+ / 36+ t/s`)
- **Pre-audited code targets:**
  - `ggml/src/ggml-cuda/fattn-tile.cuh:391, 708, 1109-1186` (`flash_attn_tile` on RDNA 4 `gfx1201`) + `src/models/qwen4exp.cpp` (QSA attention `dequantize_block_q8_0_f16` calls before `flash_attn_tile` seen in [l0_rocprof_summary.txt](file:///home/asens/Projects/STRATA/handoff_l/results/l0_rocprof_summary.txt#L224-L225)).
- **Optimization plan:**
  1. Capture a quick `rocprofv3` kernel trace at `47K` and `157K` (`ctx-160k`) to pinpoint exact time spent in `dequantize_block_q8_0_f16`, `lightning_indexer_kernel_vec`, `k_argsort_f32_i32`, `flash_attn_tile`, and `flash_attn_combine_results`.
  2. Eliminate unnecessary `Q8_0 → F16` KV pre-dequantization launches in QSA if `flash_attn_tile` can consume `Q8_0`/`Q4_0` KV directly (or fuse into the sparse top-k gather), and tune `flash_attn_tile` `nwarps` / split-K / `nbatch_fa` for RDNA 4 `gfx1201` (`64` CUs, wave32) at `DKQ = 256, DV = 256`!
  3. Verify `test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT`, `ctx-160k` (`157K`), `ctx-256k` (`216K` + `233K` needle recall PASS `< 32,300 MiB` VRAM, `0` swap), and `100%` 3-gate bit-exact SHAs.

---

## Strict Guardrails

1. **GPU Exclusivity:** Use `--device ROCm0` / `HIP_VISIBLE_DEVICES=0` exclusively (never touch `ROCm1` gfx1036 iGPU).
2. **Untouched Legacy Service:** **NEVER** modify, stop, disable, or restart `disiri-llama-server.service` (legacy 35B Vulkan).
3. **Zero Lingering Processes:** Stop every temporary `llama-*` process between steps and before finishing; stop `strata-disiri-llama.service` after live smoke tests.
4. **Production Ceilings:**
   - **Host RSS `<= 37.0 GiB`** (zero swap growth).
   - **Peak VRAM `< 32,300 MiB`** on ALL production profiles (`speed-64k`, `dual-2x64k`, `ctx-160k`, AND `ctx-256k` @ `233K` needle depth!).
   - **`>= 25 GiB` free on `/`** at all times (`90 GiB` free at start). Never delete `DB33-Blend50`.
5. **Zero Downloads:** Do **not** download any model files.
6. **Correctness & Parity Gate:**
   - Every C++ engine change MUST pass `test-backend-ops` (`ROCm0` + `CPU` for all touched ops), `HIP_VISIBLE_DEVICES=0 build-hip/bin/test-moe-cache-ops` (`14/14`), `GGML_CUDA_GRAPH_DEBUG=1` (`0` HIP-Graph failures), and **FULL 3-gate `tools/verify_strata_disiri.sh`** (**100% bit-exact `Q8_0` MTP golden SHAs**: Gate 1 `8d317a45e9a3dc94/ee74d132da05bfc0`, Gate 2 `4c7b066d18d2bcac/f89727d27fbd9e72`, Gate 3 `96602c52ea0bdc2e/ed16f9891ef8a678`!).
   - Every newly promoted runtime default MUST pass 6/6 `eval_prod_suite.py` (`--reasoning-budget 512`), 3-prompt raw coding eval, `bench_dual_slot.py` (`dual-2x64k`), and `233K` needle recall (`ctx-256k`).
7. **Git & Secret Hygiene:** Commit atomic C++ patches on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-m`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, verify zero secrets in `git diff --cached` (never print or commit `/home/asens/.config/disiri-llama/api.key`), and push `main` + tag `track-m-...` to `origin`.

---

## Ordered Execution Plan (`M0 -> M1 -> M2 -> M3 -> M4 -> M5`)

### Step M0 — Clean Host Sanity, Track L Baseline Confirmation & Fresh Post-Track-L `rocprofv3` Trace
1. Confirm clean host (`ps -ef | grep llama`, both services `inactive`, `>= 85 GiB` free on `/`), verify `verify_strata_disiri.sh --quick` passes on `29375f2`.
2. Capture a fresh **post-Track-L `rocprofv3 --kernel-trace`** on `29375f2` covering:
   - `speed-64k` (`0:341,47:341,2:341,1:341`, `dmax=4 + q4_0 lm_head`),
   - `dual-2x64k` (`0:341,47:341,22:100`, `dmax=3` AND a short `dmax=4` trace to expose exact `n = 10` fallback kernels!), and
   - `ctx-160k` at `47K`–`157K` (to isolate QSA `dequantize_block_q8_0_f16` + `flash_attn_tile` time).
3. Save summary to `handoff_m/results/m0_rocprof_summary.txt`.

---

### Step M1 — Unlocking `n = 9..10` (`draft_max = 4`) on `dual-2x64k` for RDNA 4
1. Driven by `m0_rocprof_summary.txt`, fix every `n = 9..10` fallback on RDNA 4 (`mmvq.cu` `mul_mat_vec_q_moe` `ncols_dst <= 10`, `mmq-few.cu` / `mmvq.cu` dense `Q6_K`/`Q8_0` `n = 9..10`, `mmvf.cu` `F32` `n = 9..10`, and `ggml-cuda.cu` dispatch thresholds).
2. Verify `test-backend-ops test -b ROCm0 -o MUL_MAT,MUL_MAT_ID`, `GGML_CUDA_GRAPH_DEBUG=1`, and `verify_strata_disiri.sh --quick` (100% bit-exact).
3. Benchmark `dual-2x64k` (`bench_dual_slot.py`, `512g` & `256g`, `dmax = 4` vs `dmax = 3`, `< 32,300 MiB` VRAM, 3-slot ZC). Keep ONLY verified net wins; commit atomic patch on `strata-disiri`.

---

### Step M2 — Deep HIP Kernel Fusions & GPU-Side MTP Draft Argmax (`speed-64k` → `95–102+ t/s`)
1. **M2.1:** Extend `mmvq.cu` `has_fusion` (`gate + up + swiglu`) to `ncols_dst = 4, 5` (and `8`) for the 48 dense shared experts (`-96` launches/cycle) + fix `unary_bcast0_mul` matching for `shared_gate` (`-52` launches/cycle).
2. **M2.2:** Fuse `hot_out + cold_out + moe_weighted_reduction_f32 + shexp_out` in `fusion.cu` (`-96` launches/cycle) + sibling `ssm_alpha`/`ssm_beta` `mmvf` fusion if clean (`-36` launches/cycle).
3. **M2.3:** Implement opt-in GPU-side in-graph greedy `argmax` (`LLAMA_MTP_GPU_ARGMAX=1`) inside `build_nextn` + `common/speculative.cpp` (eliminating `394 KB × 4` D2H logits copies/cycle). *(Stretch)*: evaluate depth-1 2-branch speculative tree inside `n = 5` verify budget.
4. Verify `test-backend-ops`, `GGML_CUDA_GRAPH_DEBUG=1`, `verify_strata_disiri.sh --quick` (100% bit-exact), `eval_prod_suite.py` (6/6), and 3-prompt coding eval. Commit atomic patch(es) on `strata-disiri`.

---

### Step M3 — Offline Non-Uniform `DB33-v2` Repack & Optional Cold-Tail Compression
1. Verify `>= 85 GiB` free on `/`. Generate stall-guided `handoff_m/db33_v2_per_layer_hot.json` from `m0_rocprof_summary.txt` and pack `DB33-v2` using `tools/pack_dual_band.py --per-layer-hot` (preserving original `DB33-Blend50` untouched!).
2. Measure `llama-perplexity` KLD vs `DB33-Blend50`, `eval_prod_suite.py` (6/6), `speed-64k`, and `dual-2x64k` (`bench_dual_slot.py`, `512g` & `256g`, `< 32,300 MiB` VRAM, 3-slot ZC).
3. *(Optional M3.2 if disk & KLD allow)*: Evaluate cold-tail `IQ2_XXS`/`IQ2_XS` compression on bottom 50% cold experts for `2×64K` DDR5 relief. Keep ONLY if KLD and 6/6 prod quality gates pass; remove rejected experimental GGUFs immediately to preserve `>= 25 GiB` free disk.

---

### Step M4 — Long-Context (`160K–256K`) FlashAttention Acceleration
1. Driven by `m0_rocprof_summary.txt`, eliminate redundant `dequantize_block_q8_0_f16` launches in QSA attention and tune RDNA 4 `flash_attn_tile` split-K / tile parameters for `128K–256K` (`q8_0` and `q4_0` KV).
2. Verify `test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT`, `verify_strata_disiri.sh --quick`, `ctx-160k` (`157K`), and `ctx-256k` (`216K` + `233K` needle recall PASS `< 32,300 MiB` VRAM, `0` swap). Commit atomic patch on `strata-disiri`.

---

### Step M5 — Full Validation Matrix, Deployment, Patch Sync, 3-Gate Verification, Report & GitHub Push
1. Run full end-to-end validation across all 4 production profiles:
   - **`speed-64k`:** `bench_m.sh` (`962 / 7722 / 46757`, `512g` & `256g`), `eval_prod_suite.py` (6/6 PASS), 3-prompt raw coding eval, `--cache-ram 3072` multi-repo warm TTFT (`<= 37.0 GiB` RSS, `0` swap), `GGML_CUDA_GRAPH_DEBUG=1` (`0` failures).
   - **`dual-2x64k`:** `handoff_h/bench_dual_slot.py` (`512g` & `256g`, `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0` swap, `>= 99.9%` parked retention).
   - **`ctx-160k` & `ctx-256k`:** `bench_m.sh` (`157K` / `216K`), `233K` needle recall (`--needle-depths-k 152`, `< 32,300 MiB` VRAM, `0` swap), `eval_prod_suite.py` (6/6 PASS).
2. Update `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service`, `/home/asens/.config/systemd/user/strata-disiri-llama.service` (`systemctl --user daemon-reload`), and `scripts/switch_disiri_model.sh`. Run live authenticated systemd smoke test (`TRACK_M_SMOKE_OK`, live VRAM `< 32,300 MiB` & RSS `<= 37.0 GiB`), then stop cleanly.
3. Tag `llama.cpp` `strata-disiri` as `strata-disiri-track-m`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, and pass:
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops` (`14/14`)
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops` (`ROCm0` + `CPU` for all touched ops)
   - **FULL 3-gate `./tools/verify_strata_disiri.sh`** (**100% bit-exact golden SHAs across ALL 3 GATES!**)
4. Write `/home/asens/Projects/STRATA/handoff_m/results/FINAL_REPORT_M.md`, update `handoff_m/state_m.json` and `README.md`.
5. Final audit: zero lingering `llama-*` processes, `disiri-llama-server.service` untouched (`inactive`), `strata-disiri-llama.service` `inactive`, `>= 25 GiB` free on `/`, zero secrets in `git diff --cached`; commit on `main`, create annotated tag `track-m-100tps-n10-fusions`, and run `git push origin main --follow-tags`.
