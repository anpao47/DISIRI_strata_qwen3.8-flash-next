# STRATA-DISIRI Track L Handoff: Pushing `92–96+ t/s` Single-User Decode, `125–140+ t/s` `2×64K` Multi-Agent, Producer-Fused `Q8_1` & Launch-Gap Elimination, Stall-Guided Hot/Warm Rebalancing, and Speculative Decoding v2

**Date:** 2026-12-10  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `91 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` -> `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-k-85tps-single-split-mtp`, HEAD `8817063`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `ceb3ff2`, tag `strata-disiri-track-k`, 25 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_l/state_l.json`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_l/bench_l.sh`  
**Zero Downloads Required:** 100% local models & tools (`DB33-Blend50`, `IQ3_S`, `MTP-shared-IQ4_NL-exps-Fused`, `MTP-shared-Q8_0`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `profiles/qwen38_125b_blend50_coding_merged8k.epf1`, `handoff_k/results/k0_rocprof_summary.txt`).

---

## Executive Context & Four Connected Workstreams (`L1`–`L4`)

Track K (`8817063` / `ceb3ff2`, 5 atomic C++/HIP commits over Track J) delivered:
- **`70d04f8` (Patch 0021):** MTP `ctx_dft` KV-only `pp` compute reservation (`n_outputs=0`), cutting `ctx_dft` GPU compute `94.51 → 42.51 MiB` at `64K` (`-426 MiB` in Gate 3 `16K`).
- **`09bc460` (Patch 0022):** Selective per-layer static warm (`LLAMA_DUAL_BAND_STATIC_WARM_LAYERS` / `LLAMA_DUAL_BAND_STATIC_WARM_SPEC`) + full-layer zero-split GPU promotion (`k == n_cold = 341` skips `cold_ids`, `cold_out`, and `ggml_add`, cutting `splits` `146 → 137` on `speed-64k` and `146 → 143` on `dual-2x64k`).
- **`3552eae` (Patch 0023):** RDNA 4 `ggml_hip_neg4_pos` hoisted to `common.cuh` and ported to all 5 `IQ2`/`IQ3` `MMQ` prefill tile loaders (`+2.7–5.8%` `n=512` `MMQ` TFLOPS).
- **`7304299` (Patch 0024):** K0-driven `qwen4exp` micro-op fusions (`scale_silu_f32_kernel`, 4-op `dsv4_hc_post` `inject/hc` absorption, and dim-0 broadcast `unary_bcast0_mul_kernel`) with 100% bit-exact golden SHAs across all 3 regression gates.
- **`ceb3ff2` (Patch 0025):** Hadamard-rotated KV support inside MTP `kv_only`, slashing `ctx_dft` GPU compute from **`557.13 → 10.63 MiB`** (`-546.5 MiB` at `256K`), cutting `160K` reallocs `822 → 9`, and pulling `233,337`-token needle recall Peak VRAM to **`31,998.3 MiB`** (`-571.7 MiB`, `626 MiB` free).

Measured Track K production baselines (`ceb3ff2`, all 3-gate `verify_strata_disiri.sh` golden SHAs 100% bit-exact):
- **`speed-64k` (`warm=0:341,47:341,2:341`, `splits=137`, 3-slot ZC, `shortlist=98304`, `--cache-ram 3072`):**
  - Synth (`962 / 7722 / 47K`): `pp = 1,273.5 / 1,536.5 / 1,302.8 t/s`, **`tg = 87.18` (`512g`) / `89.72` (`256g`)**, `74.78 / 64.44 t/s`, **`31,885 MiB` Peak VRAM**, `36.02 GiB` RSS.
  - `eval_prod_suite.py` (6/6 PASS): **`73.04 t/s` avg**; 3-prompt coding: **`78.51 t/s` avg / `86.14 t/s` peak**; warm multi-repo TTFT `1.80–2.38 s` (`0` swap).
- **`dual-2x64k` (`warm=0:341`, `splits=143`, 3-slot ZC, `32,076 MiB` VRAM, `35.25 GiB` RSS):**
  - Simultaneous 2-slot decode: **`99.82 t/s` (`512g`) / `104.08 t/s` (`256g`)**, `79.74 t/s` fresh 1-slot, `99.99%` 43K parked retention.
- **`ctx-160k` (`q8_0/q8_0`, 3-slot ZC, `31,341 MiB` VRAM, `33.35 GiB` RSS):** `pp = 1,271 / 1,303 / 1,161 / 820.6 t/s`, `tg = 79.77 / 76.50 / 63.92 / 40.33 t/s` @ `153K`.
- **`ctx-256k` (`q4_0/q4_0`, 3-slot ZC, `31,998 MiB` @ `233K`, `33.34 GiB` RSS):** `pp = 1,275 / 1,325 / 1,157 / 708.0 t/s` @ `211K`, `tg = 74.17 / 68.31 / 59.18 / 29.72 t/s`, `6/6` prod (`65.98 t/s`), **`233,337`-tok needle PASS** (`643.8` pp / `28.89` tg).

K0's `rocprofv3` breakdown (`handoff_k/results/k0_rocprof_summary.txt`) exposes **the exact four remaining walls**:
1. **Inter-kernel HIP launch gaps (`12.32 ms/cycle`, `30.1%`!) + Dense `Q6_K`/`Q8_0`/`F32` `mmvq<4>` (`12.64 ms/cycle`, `31%`):**
   - `quantize_q8_1<float>` fires **478 times/cycle** (`0.64 ms` active + **`1.63 ms` pure launch gap = `2.26 ms`**)!
   - `k_get_rows_float<float>` (`117` calls = `0.53 ms` in GDN) and `k_get_rows_float<int>` (`96` calls = `0.46 ms` for `hot_ids` + `cold_ids`) burn another `~1.0 ms` in launch gaps.
   - `mul_mat_vec_q<Q6_K, 4>` (`5.54 ms`), `mul_mat_vec_q<Q8_0, 4>` (`4.58 ms`), and `mul_mat_vec_f<f32, 4>` (`256` calls = `2.52 ms`) dominate active GPU time.
2. **Flat `33%` (`171/512`) Hot Band Across All 48 Layers:**
   - Low-stall middle layers (`blk.08, 09, 15, 20, 39, 40, 43`, etc. — **`0–10 µs` CPU stall**) tie up `171` hot VRAM experts each while top-stalling layers (`blk.00, 47, 02, 22, 28, 07, 38, 01, 18, 06, 29, 34, 27`) spill to CPU (`~1.6 ms` remaining on `1×64K`, **`11.57 ms` on `2×64K`**!).
   - Trimming flat middle layers at load time (`LLAMA_DUAL_BAND_HOT_DEMOTE_SPEC`, zero-repack / zero-disk / bit-exact precision!) reclaims `~1.5–2.5 GiB` VRAM to promote **6–8 full zero-split layers on `speed-64k`** (`splits = 146 → ~122`) and **3–4 full zero-split layers on `dual-2x64k`** (`splits = 146 → ~134`)!
3. **Speculative Decoding Ceiling (`draft_max = 3`, `5.48 ms/cycle`, `~2.92` mean accepted length):**
   - `draft_max = 4` regresses today ONLY because `n = 5` drops off the `ncols_dst = 4` MMVQ cliff (`77.0` vs `79.8 t/s`), while `draft()` still runs `Q6_K` `lm_head` (`165 µs × 3`) and has no N-gram / tree-branch assist for repetitive code or low-confidence step-1 tokens.
4. **`dual-2x64k` CPU `cold_out` Wall (`11.57 ms/cycle`, `26.3%` of wall time):**
   - At `n_tokens = 8` (`2 × 4`), unique cold experts/layer nearly double (`~25–35` vs `~14`), stressing cross-CCD L3/IF traffic on the dual-CCD 9950X (`2 × 32 MiB` L3) and making **rebalanced hot/warm layers + CCD-aware CPU scheduling + HIP in-graph mini-cache for `2×64K`** uniquely high-leverage!

Track L executes cleanly across `L0 → L1 → L2 → L3 → L4 → L5`, keeping **only** verified net wins that pass all unit, HIP-Graph, quality, and 3-gate bit-exact regression checks.

---

## Pre-Audited Files, Line Numbers & Technical Mechanics

### Environment & Build Reminders
- **CMake:** Always prefix `PATH="/home/asens/Projects/STRATA/.venv/bin:$PATH"` before `cmake --build /home/asens/Projects/STRATA/build-hip -j32`.
- **ROCm0 Exclusivity:** Always pass `HIP_VISIBLE_DEVICES=0` / `--device ROCm0` (never touch `ROCm1` gfx1036 iGPU).
- **DB33-Blend50 Layer Type Audit (Verified):**
  - `Hot` types across 48 layers: `28 × IQ3_XXS`, `17 × IQ4_XS`, `3 × IQ2_S` (`gate_up`), paired with `Q5_0` / `IQ4_NL` / `Q2_0` (`down`).
  - `Cold` types across 48 layers: `20 × IQ2_S`, `17 × IQ3_XXS`, `10 × IQ3_S`, `1 × IQ4_XS` (`gate_up`), paired with `IQ4_NL` / `Q2_0` (`down`).
  - Only `7/48` layers have identical `hot` & `cold` types for BOTH `gate_up` and `down` (`[7, 8, 9, 10, 14, 42, 43]`). This makes **runtime hot-band demotion (zero-repack, zero-precision-loss)** far cleaner than lossy re-quantization!

---

### Workstream 1 (`L1`) — Launch-Gap Elimination, Producer-Fused `Q8_1` & RDNA 4 Dense `mmvq<4>` Tuning
- **Pre-audited code targets:**
  1. **Producer-Fused `quantize_q8_1` → Direct `q8_1_cache` Seeding (~`1.5–1.8 ms/cycle` target, ~`300–350` fewer kernel launches!):**
     - `ggml/src/ggml-cuda/mmvq.cu:1696-1750` (`ctx.q8_1_cache[4]`, `Q8_1_CACHE_SLOT_BYTES = 1 MiB`) + `ggml/src/ggml-cuda/ggml-cuda.cu:3353-3527` (cache invalidation & HIP-Graph reset boundaries).
     - `ggml/src/ggml-cuda/norm.cu:127-629` (`rms_norm_f32`), `ggml/src/ggml-cuda/dsv4-hc.cu:105-147` (`dsv4_hc_pre`), `ggml/src/ggml-cuda/unary.cu` (`unary_gated_op_kernel<op_silu>` & `scale_silu_f32_kernel`).
     - **Design:** Add a small helper `ctx.q8_1_cache_alloc_for_producer(const ggml_tensor * dst)` that allocates a cache slot (only when `curr_stream_no == 0`, `dst->type == GGML_TYPE_F32`, `ne0 % 32 == 0`, `q8_1_bytes <= Q8_1_CACHE_SLOT_BYTES`, and a downstream consumer within the same graph chunk is a `MUL_MAT` / `MUL_MAT_ID` using `mmvq`!).
     - Inside `rms_norm_f32` (`114` calls/cycle), `dsv4_hc_pre` (`106` calls/cycle), `scale_silu_f32_kernel` (`48` calls/cycle), and `unary_gated_op_kernel<op_silu>` (`99` calls/cycle): compute the exact same 32-lane warp reduction (`max_abs`, `d = max_abs / 127`, `ds = {d, s}`, 32× `int8_t` quants — matching `quantize_q8_1` **bit-for-bit**!) in registers while writing `dst[i]`, and write `block_q8_1` directly into the `q8_1_cache` slot!
     - **Critical Correctness Rule:** Verify `quantize_q8_1` bit-exactness with `test-backend-ops` AND verify `q8_1_cache` invalidation whenever `dst` is overwritten (`ggml-cuda.cu:3489, 3516`) AND verify **zero HIP-Graph regressions** (`GGML_CUDA_GRAPH_DEBUG=1`) AND **100% bit-exact golden SHAs** on `verify_strata_disiri.sh`!
     - *(Note: Start with `rms_norm_f32` + `dsv4_hc_pre` first — together they eliminate `~220` `quantize_q8_1` launches/cycle — then add `unary_gated_op_kernel<op_silu>` and `scale_silu_f32_kernel` if clean and bit-exact!)*
  2. **Fused Dual-Band `hot_ids` + `cold_ids` Map Lookup (`96` launches = `0.46 ms`) & GDN `k_get_rows` (`117` launches = `0.53 ms`):**
     - `src/llama-graph.cpp:2620-2637`: currently issues 2 separate `ggml_get_rows` ops (`ffn_exp_map_hot` and `ffn_exp_map_cold`/`cold_tail`, or 3 with partial `warm_ids`!).
     - **Design:** Fuse dual-table `int32` gather (`hot_ids` + `cold_ids`, or integrate directly into a 2-output HIP fusion in `fusion.cu` matching `{ GGML_OP_GET_ROWS, GGML_OP_GET_ROWS }` sharing `src[1] == ids_flat` on `I32`!) — eliminates `45–48` launches/cycle (`~200 µs/cycle`) with zero graph topology change!
     - Also audit GDN's 3× consecutive `k_get_rows_float<float>` (`k0_rocprof_summary.txt:120-122`, `117` launches/cycle) in `src/models/qwen4exp.cpp` to see if they are contiguous slices/views that can be fused into a single kernel or avoided via `ggml_view`.
  3. **RDNA 4 Dense `mul_mat_vec_q<Q6_K/Q8_0, 4>` (`10.12 ms`) & `mul_mat_vec_f<f32, 4>` (`2.52 ms`) Optimization:**
     - `ggml/src/ggml-cuda/mmvq.cu:494-734` (`MMVQ_PARAMETERS_RDNA4` `calc_nwarps` & `calc_rows_per_block`):
       - Run `test-backend-ops perf -b ROCm0 -o MUL_MAT` specifically on `qwen4exp` dense shapes (`Q6_K`/`Q8_0`, `ncols_dst = 4` AND `ncols_dst = 5`, `K = 2560/4096/5120`, `N = 512/1280/2560/4096/10240`) to test `nwarps` (`2` vs `4`) and `rows_per_block` (`1` vs `2` vs `4`) for `Q6_K` & `Q8_0` on `gfx1201`!
     - Audit `mul_mat_vec_f<float, float, 4, 256>` (`256` calls/cycle = `2.52 ms`, lines 124–125 of K0 trace): check whether sibling `F32` projections sharing `src1` (e.g., GDN `a_proj` + `b_proj`, or small `hc` / `shexp_gate` weights) can be fused or vectorized (`float4` loads / `ncols_dst=4` tuning in `mmvf.cu`), keeping 100% bit-exact SHAs.

---

### Workstream 2 (`L2`) — Stall-Guided Non-Uniform Hot/Warm Rebalancing (`LLAMA_DUAL_BAND_HOT_DEMOTE_SPEC` + Optional `DB33-v2`)
- **Why this is huge:**
  - In Track K, `speed-64k` spent `2,214 MiB` VRAM promoting 3 full layers (`0:341, 47:341, 2:341`), hitting `31,885 MiB` VRAM (`~415 MiB` below ceiling) with `splits = 137`, while **~20 low-stall middle layers (`0–20 µs` CPU stall!) still hold `171` hot VRAM experts (`~350–470 MiB/layer`)**!
  - On `dual-2x64k`, only `1` layer (`0:341`) fit (`32,076 MiB` VRAM), leaving `blk.47` (`712 µs`), `blk.02` (`598 µs`), `blk.22` (`510 µs`), `blk.01` (`417 µs`), `blk.38`, `blk.18`, `blk.07` all stalling CPU `cold_out`!
- **Primary Design (`L2-A`: Zero-Repack, Zero-Disk, 100% Bit-Exact Runtime Hot-Band Trimming in `src/llama-model.cpp` & `src/llama-graph.cpp`):**
  - Add **`LLAMA_DUAL_BAND_HOT_DEMOTE_SPEC`** (e.g., `8:112,9:112,15:112,20:112,39:112,40:112,43:112,...` or range syntax `8-16:112,39-45:112`, where `k_keep < n_hot = 171`):
    - At model load (`src/llama-model.cpp` / `init_dual_band_static_warm` or right after weight load before `ROCm0` commit — OR even cleaner, intercept `ffn_{gate_up,down}_exps.weight` tensor allocation in `create_tensor` / `llama-model-loader` so `ROCm0` ONLY allocates `k_keep` slices and `ROCm_Host` receives `[k_keep..n_hot-1]` as `ffn_*_exps_hot_tail` + `ffn_exp_map_hot_keep` + `ffn_exp_map_hot_tail`!).
    - Wait — check memory layout! Because `ffn_{gate_up,down}_exps.weight` has shape `[ne0, ne1, n_hot=171]` where experts are contiguous along dim 2 (`expert 0..k_keep-1` first, then `expert k_keep..170` last!), loading `[0..k_keep-1]` to `ROCm0` and `[k_keep..170]` to `ROCm_Host` is a **pure linear split with ZERO expert permutation or re-quantization**!
    - During **prefill (`ubatch > 32`)**, prefill either runs the two small CPU tails via existing async prefill OR (for `7/48` `SAME`-type layers!) merges seamlessly; during **decode (`ubatch <= 32`)**, the demoted tail `hot_tail` runs on CPU right inside the `cold_out` split (hidden behind GPU `hot_out` on those `0–10 µs` low-stall middle layers!).
    - **Net VRAM math:** Trimming `55–65` hot experts from each of the 16–20 lowest-stall middle layers (`blk.03, 08, 09, 10, 11, 15, 16, 19, 20, 23, 24, 25, 31, 32, 39, 40, 41, 43, 44, 45` — ALL `< 18 µs` stall on `1×64K`!) reclaims **`~2.2–2.8 GiB` of GPU VRAM**!
    - Spending that reclaimed VRAM via `LLAMA_DUAL_BAND_STATIC_WARM_SPEC` promotes:
      - **`speed-64k`:** Top **6–7 full zero-split layers** (`0:341, 47:341, 2:341, 22:341, 28:341, 7:341, 38:341`, `splits = 146 → 125`!) strictly `< 32,100 MiB` Peak VRAM with full 3-slot ZC!
      - **`dual-2x64k`:** Top **3–4 full zero-split layers** (`0:341, 47:341, 2:341, 22:341`, `splits = 146 → 134`!) strictly `< 32,200 MiB` Peak VRAM with full 3-slot ZC — eliminating `~3.35 ms/cycle` (`30%`!) of `2×64K`'s CPU stall!
  - **Verification:** Default unset env -> 100% untouched `verify_strata_disiri.sh` golden SHAs! Even WITH `LLAMA_DUAL_BAND_HOT_DEMOTE_SPEC` active, every expert retains its **exact original `DB33-Blend50` weights** (zero KLD regression!). Confirm `eval_prod_suite.py` (6/6 PASS) + check whether prefill `pp` stays `>= 1,250 / 1,500 t/s`!
- **Alternative / Fallback (`L2-B`: Offline `DB33-v2` Non-Uniform Repack):**
  - Only pursue if `L2-A`'s `hot_tail` CPU split adds noticeable latency on prefill or decode. If explored, enforce `>= 25 GiB` free disk at all times (`91 GiB - 55 GiB = 36 GiB` free), keep original `DB33-Blend50` intact until verified, and gate on **zero KLD regression** (`<= DB33-Blend50` mean KLD) + 6/6 `eval_prod_suite.py` PASS.

---

### Workstream 3 (`L3`) — Speculative Decoding v2 (`n=5` MMVQ / `draft_max=4`, Draft `lm_head` Speedup & `MTP + N-gram` / Tree Assist)
- **Pre-audited code targets:**
  1. **Diagnose & Fix the `n = 5` MMVQ Cliff (`ggml/src/ggml-cuda/mmvq.cu:494-734`):**
     - In K1, `draft_max = 4` dropped `speed-64k` from `79.8 → 77.0 t/s` despite higher acceptance because `n_tokens = 5` switched `mul_mat_vec_q` from `ncols_dst = 4` to `ncols_dst = 5` (where `nwarps` halved to `2` in Track I!).
     - Benchmark `test-backend-ops perf -b ROCm0 -o MUL_MAT` for `ncols_dst = 4` vs `5` across `Q6_K`, `Q8_0`, `IQ3_XXS`, `IQ4_XS`, `IQ4_NL`, `Q5_0` on `gfx1201`. If tuning `MMVQ_PARAMETERS_RDNA4` for `ncols_dst = 5` closes the gap, re-sweep `draft_max = 4` (with `p_min = 0.0 / 0.05 / 0.10`) on `speed-64k`!
  2. **Slimming the `5.48 ms` MTP Draft Phase (`src/models/qwen4exp.cpp:771-805`):**
     - `mul_mat_vec_q<Q6_K, 1>` (`lm_head` shortlist `98304`) takes `165.4 µs × 3 = 0.50 ms` active + gaps (`6` calls/cycle including `out_tail`).
     - Sweep `LLAMA_MTP_VOCAB_SHORTLIST` (`32768`, `49152`, `65536`, `98304`) on BOTH `eval_prod_suite.py` (6/6) AND 3-prompt raw coding eval — verify exact acceptance rate vs `draft()` wall time!
     - Also test whether an opt-in **draft-only `IQ4_NL` / `Q4_K` quantized copy of the `65K` shortlisted `output.weight`** (only `~95 MiB` VRAM, zero target impact!) cuts `draft()` `lm_head` from `165 → ~75 µs` (`-270 µs/step`) without losing acceptance!
  3. **`MTP + N-gram` Hybrid / Confidence-Gated Speculation (`common/speculative.cpp:2001-3420`):**
     - `llama.cpp` ALREADY supports comma-separated `--spec-type` chains (e.g., `--spec-type ngram-mod,draft-mtp` or `--spec-type ngram-cache,draft-mtp` — check `common/speculative.cpp:3032-3410`!).
     - Benchmark **`--spec-type ngram-mod,draft-mtp`** and **`ngram-cache,draft-mtp`** on:
       - `eval_prod_suite.py` (6/6), 3-prompt raw coding eval, AND a realistic **code-editing / refactoring benchmark** (prompt contains a 2K–8K source file and asks to refactor/modify a section, where N-gram hits at `0.1 ms` instead of `5.5 ms` MTP!).
     - Check whether **zero-overhead N-gram-first fallback to MTP** speeds up real coding/agentic edits while staying neutral (not regressing!) on fresh non-repetitive prompts.
     - *(Stretch if L3.1–L3.3 complete early)*: Prototype a **depth-1 2-branch tree** inside the `n = 4` verify budget when step-1 draft probability `< τ` (`0.40–0.60`), keeping verify strictly inside `ncols_dst = 4`!

---

### Workstream 4 (`L4`) — Multi-Agent `2×64K` Acceleration (`104 → 125–140+ t/s` Combined)
- **Why `dual-2x64k` has the biggest untapped headroom (`11.57 ms/cycle` CPU `cold_out` stall!):**
  - On `2×64K`, `L1` (launch-gap / `Q8_1` fusion) + `L2` (`hot_demote` + promoting `blk.00, 47, 02, 22` to zero-split GPU) immediately shave `~5+ ms/cycle` off `59.6 ms`!
  - Beyond `L1 + L2`, attack the remaining `~7–8 ms` CPU `cold_out` stall directly:
    1. **Dual-CCD 9950X Expert Scheduling & Thread Affinity (`ggml/src/ggml-cpu/ggml-cpu.c:1812-2055`):**
       - Ryzen 9 9950X has **2 CCDs × 8 cores × 32 MiB L3** (`0–7` on CCD0, `8–15` on CCD1). Verify exact physical core→CCD mapping via `/sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list`!
       - Today `ggml_compute_forward_mul_mat_id` dynamically steals `(expert, row-chunk)` work across all 16 threads, causing BOTH CCDs to thrash the same cold experts across Infinity Fabric!
       - Test **expert-contiguous / CCD-partitioned work assignment** (partition active experts evenly across CCD0 vs CCD1, or sort experts by ID with contiguous chunk partitioning per CCD so each expert's rows stay in one 32 MiB L3!) + sweep `OMP_PROC_BIND=close` vs `spread` and `-t 16` vs `-t 14` vs `-t 12` on `bench_dual_slot.py` (`512g` & `256g`).
       - Verify 100% bit-exact CPU `MUL_MAT_ID` (`test-backend-ops test -b CPU -o MUL_MAT_ID`) and 3-gate golden SHAs!
    2. **Re-Evaluate HIP In-Graph Hybrid Mini-Cache Specifically for `2×64K` (Paired with `L2` Hot-Demote VRAM):**
       - In Track G, Hybrid mini-cache (`1536–2048 MiB` warm cache via `ggml_internal_cache_*`) didn't beat pure Dual-Band on `1×64K` because `1×64K` CPU stall was only `2.36 ms`.
       - On **`2×64K`**, CPU `cold_out` stall is **`11.57 ms`** (`5×` larger!) and the same cold experts repeat across consecutive multi-agent decode turns. With `L2` reclaiming `~2+ GiB` VRAM from flat middle layers, benchmark **Hybrid Dual-Band + `1536–2048 MiB` HIP In-Graph Cache (`HYBRID_CPU_SHARE=0` vs `0.25`)** vs **L2 Pure Static Full-Layer Warm (`0:341, 47:341, 2:341, 22:341`)** head-to-head on `handoff_h/bench_dual_slot.py` (`512g` & `256g`) and keep whichever wins decisively `< 32,200 MiB` VRAM!

---

## Strict Guardrails

1. **GPU Exclusivity:** Use `--device ROCm0` / `HIP_VISIBLE_DEVICES=0` exclusively (never touch `ROCm1` gfx1036 iGPU).
2. **Untouched Legacy Service:** **NEVER** modify, stop, disable, or restart `disiri-llama-server.service` (legacy 35B Vulkan).
3. **Zero Lingering Processes:** Stop every temporary `llama-*` process between steps and before finishing; stop `strata-disiri-llama.service` after live smoke tests.
4. **Production Ceilings:**
   - **Host RSS `<= 37.0 GiB`** (zero swap growth).
   - **Peak VRAM `< 32,300 MiB`** on ALL production profiles (`speed-64k`, `dual-2x64k`, `ctx-160k`, AND `ctx-256k` @ `233K` needle depth!).
   - **`>= 25 GiB` free on `/`** at all times (`91 GiB` free at start).
5. **Zero Downloads:** Do **not** download any model files.
6. **Correctness & Parity Gate:**
   - Every C++ engine change MUST pass `test-backend-ops` (`ROCm0` + `CPU`), `HIP_VISIBLE_DEVICES=0 build-hip/bin/test-moe-cache-ops` (`14/14`), `GGML_CUDA_GRAPH_DEBUG=1` (zero HIP-Graph failures/fallbacks), and **FULL 3-gate `tools/verify_strata_disiri.sh`** (**100% bit-exact `Q8_0` MTP golden SHAs** across Gate 1 `8d317a45e9a3dc94/ee74d132da05bfc0`, Gate 2 `4c7b066d18d2bcac/f89727d27fbd9e72`, and Gate 3 `96602c52ea0bdc2e/ed16f9891ef8a678`!).
   - Any newly promoted runtime default (`hot_demote`, `warm_spec`, `draft_max`/shortlist/`ngram`, CCD affinity, or Hybrid cache) MUST pass 6/6 `eval_prod_suite.py` + 3-prompt raw coding eval + `bench_dual_slot.py` (`dual-2x64k`) / `233K` needle recall (`ctx-256k`) with zero quality degradation.
7. **Git & Secret Hygiene:** Commit atomic C++ patches on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-l`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, verify zero secrets in `git diff --cached` (never print or commit `/home/asens/.config/disiri-llama/api.key`), and push `main` + tag `track-l-...` to `origin`.

---

## Ordered Execution Plan (`L0 -> L1 -> L2 -> L3 -> L4 -> L5`)

### Step L0 — Clean Host Sanity, Track K Baseline & Fresh Post-Track-K `rocprofv3` Trace
1. Confirm clean host state (`ps -ef | grep llama`, both services `inactive`, `>= 90 GiB` free on `/`), inspect 9950X CCD topology (`/sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list`), and run `./tools/verify_strata_disiri.sh --quick`.
2. Record Track K baseline `l0_baseline_speed64k` (with `warm=0:341,47:341,2:341`) and `l0_baseline_dual2x64k` (`bench_dual_slot.py`) on `ceb3ff2`.
3. Capture a fresh **post-Track-K `rocprofv3 --kernel-trace`** on `ceb3ff2` (`speed-64k` `1×64K` + `dual-2x64k` `2×64K`) to verify exact post-Track-K `quantize_q8_1`, `k_get_rows`, `mul_mat_vec_q<Q6_K/Q8_0, 4>`, `mul_mat_vec_f`, and per-layer CPU stall rankings. Save summary to `handoff_l/results/l0_rocprof_summary.txt`.

---

### Step L1 — Launch-Gap Elimination, Producer-Fused `Q8_1` & RDNA 4 Dense `mmvq<4>` Tuning
1. **Producer-Fused `quantize_q8_1` → Direct `q8_1_cache` Seeding:**
   - Extend `ggml_backend_cuda_context` (`q8_1_cache`) with a safe producer-write path for `rms_norm_f32` (`norm.cu`) and `dsv4_hc_pre` (`dsv4-hc.cu`), then `unary_gated_op_kernel<op_silu>` / `scale_silu_f32_kernel` (`unary.cu`) where downstream `mmvq` consumes the exact F32 output.
   - Verify bit-exact `Q8_1` parity (zero diff vs separate `quantize_row_q8_1_cuda`), `test-backend-ops`, `GGML_CUDA_GRAPH_DEBUG=1`, and full 3-gate `verify_strata_disiri.sh`!
   - Measure `quantize_q8_1` launch count reduction via `rocprofv3` and end-to-end `tg` gain on `speed-64k` (`l1_q81_fused_64k`).
2. **Fused Dual-Band `hot_ids` + `cold_ids` Gather & GDN `k_get_rows` Audit:**
   - Fuse adjacent `{ GGML_OP_GET_ROWS, GGML_OP_GET_ROWS }` sharing `ids_flat` (`I32`) into one HIP kernel in `fusion.cu` (`-45` launches/cycle), and audit/fuse GDN's 3× consecutive `k_get_rows_float` if clean and bit-exact.
3. **RDNA 4 `mmvq<Q6_K/Q8_0, 4>` & `mmvf<f32, 4>` Micro-Tuning:**
   - Benchmark `test-backend-ops perf -b ROCm0 -o MUL_MAT` on `qwen4exp` dense shapes (`ncols_dst = 4` and `5`) and sweep `nwarps` / `rows_per_block` in `MMVQ_PARAMETERS_RDNA4` (`mmvq.cu`), plus check `mmvf.cu` `float4` / sibling fusion for `mul_mat_vec_f<f32, 4>`.
   - Keep ONLY verified bit-exact net wins; commit atomic patch(es) on `strata-disiri`.

---

### Step L2 — Stall-Guided Non-Uniform Hot/Warm Rebalancing (`LLAMA_DUAL_BAND_HOT_DEMOTE_SPEC`)
1. Implement **zero-repack runtime hot-band demotion (`LLAMA_DUAL_BAND_HOT_DEMOTE_SPEC`)** in `src/llama-model.cpp` & `src/llama-graph.cpp`:
   - Allows specifying per-layer `il:k_keep` (or `a-b:k_keep`) to place `[0..k_keep-1]` on `ROCm0` and `[k_keep..n_hot-1]` on `ROCm_Host` (`hot_tail`), keeping 100% original `DB33-Blend50` mixed-precision weights with 0 GiB extra disk.
   - Ensure prefill (`ubatch > 32`) handles `hot_tail` cleanly (via async prefill or single small H2D without breaking 3-slot zero-copy prefill!).
2. Driven by `l0_rocprof_summary.txt`, sweep demote + full-layer zero-split warm recipes on:
   - **`speed-64k`:** Reclaim `~2.0–2.6 GiB` from the 16–20 lowest-stall middle layers (`< 18 µs` stall) and promote **6–7 top-stalling layers** (`0:341, 47:341, 2:341, 22:341, 28:341, 7:341[, 38:341]`, `splits = 146 → ~125`, `< 32,100 MiB` VRAM, 3-slot ZC!).
   - **`dual-2x64k`:** Reclaim `~1.8–2.4 GiB` from flat middle layers and promote **3–4 top-stalling layers** (`0:341, 47:341, 2:341[, 22:341]`, `splits = 146 → ~134`, `< 32,200 MiB` VRAM, 3-slot ZC!).
3. *(Optional L2-B only if L2-A's `hot_tail` adds noticeable overhead)*: Benchmark offline non-uniform repack (`DB33-v2`) on `SAME`-type layers or full `DB33-v2` while enforcing `>= 25 GiB` free disk and zero KLD regression.
4. Verify unset env passes full 3-gate `verify_strata_disiri.sh` bit-exact, and promoted L2 recipe passes 6/6 `eval_prod_suite.py`, 3-prompt coding eval, `GGML_CUDA_GRAPH_DEBUG=1`, and prefill `pp` parity (`>= 1,250 / 1,500 t/s`). Commit atomic patch on `strata-disiri`.

---

### Step L3 — Speculative Decoding v2 (`n=5` MMVQ / `draft_max=4`, Shortlist & `MTP + N-gram` Hybrid)
1. **Fix `n = 5` MMVQ Cliff & Re-Sweep `draft_max = 4`:**
   - Using L1's `test-backend-ops perf` data for `ncols_dst = 5`, tune `MMVQ_PARAMETERS_RDNA4` for `n = 5` if a clean win exists, then sweep `draft_max = 3` vs `4` (`p_min = 0.0 / 0.05 / 0.10`) on `speed-64k` (`bench_l.sh` + `eval_prod_suite.py` + 3-prompt coding).
2. **Draft `lm_head` Shortlist & Optional `IQ4_NL` Draft Copy:**
   - Sweep `LLAMA_MTP_VOCAB_SHORTLIST` (`32768 / 49152 / 65536 / 98304`) measuring acceptance rate, `draft()` latency, and end-to-end `tg` on `eval_prod_suite.py` + 3-prompt coding.
   - If `lm_head` remains `> 0.45 ms/cycle`, evaluate a draft-only `IQ4_NL` copy of the shortlisted `output.weight` (~`95 MiB` VRAM) — keep ONLY if net `tg` improves with zero acceptance regression.
3. **`MTP + N-gram` Hybrid (`--spec-type ngram-mod,draft-mtp` / `ngram-cache,draft-mtp`):**
   - Benchmark on `eval_prod_suite.py` (6/6), 3-prompt coding, AND a dedicated **code-refactoring/diff benchmark** (2K–8K file edit) + non-repetitive fresh prompt (verify zero regression on non-repetitive generation!).
   - *(Stretch)*: Prototype a depth-1 2-branch speculative tree inside `n = 4` verify if time permits and L3.1–L3.3 are clean.
4. Keep ONLY verified net wins; commit atomic patch(es) on `strata-disiri`.

---

### Step L4 — Multi-Agent `2×64K` Acceleration (`104 → 125–140+ t/s` Combined)
1. **Dual-CCD 9950X Expert Scheduling (`ggml/src/ggml-cpu/ggml-cpu.c:1812-2055`):**
   - Benchmark `OMP_PROC_BIND=close` vs `spread` and `-t 16 / 14 / 12` on `dual-2x64k` (`bench_dual_slot.py`, `512g` & `256g`).
   - Implement **expert-contiguous / CCD-partitioned work distribution** in `ggml_compute_forward_mul_mat_id` for `ny = 5..8` (`2×64K` decode) so CCD0 (`cores 0–7`) and CCD1 (`cores 8–15`) process disjoint subsets of cold experts instead of thrashing each other's 32 MiB L3 caches!
   - Verify `test-backend-ops test -b CPU -o MUL_MAT_ID` (100% PASS) + 3-gate bit-exact SHAs.
2. **Head-to-Head `2×64K`: L2 Pure Rebalanced Static Warm vs HIP In-Graph Hybrid Mini-Cache (`1536–2048 MiB`):**
   - With L2's reclaimed VRAM, benchmark both strategies on `handoff_h/bench_dual_slot.py` (`512g` & `256g`, 43K parked retention, `< 32,200 MiB` Peak VRAM, `<= 37.0 GiB` RSS, `0` swap, 3-slot ZC) and promote the clear winner as the Track L `dual-2x64k` default!
3. Commit atomic patch(es) on `strata-disiri`.

---

### Step L5 — Full Validation Matrix, Deployment, Patch Sync, 3-Gate Verification, Report & GitHub Push
1. Run full end-to-end validation of the final Track L stack across all 4 production profiles:
   - **`speed-64k`:** `bench_l.sh` synth (`962 / 7722 / 47K`, `512g` & `256g`), `eval_prod_suite.py` (`6/6` PASS), 3-prompt raw coding eval, `--cache-ram 3072` multi-repo warm TTFT (`<= 37.0 GiB` RSS, `0` swap), `GGML_CUDA_GRAPH_DEBUG=1` (zero failures).
   - **`dual-2x64k`:** `handoff_h/bench_dual_slot.py` (`512g` & `256g`, `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0` swap, `>= 99.9%` 43K retention).
   - **`ctx-160k` & `ctx-256k`:** `bench_l.sh` (`153K` / `211K`), `233K` needle recall (`< 32,300 MiB` Peak VRAM, `0` swap), `eval_prod_suite.py` (`6/6` PASS).
2. Update `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service`, `/home/asens/.config/systemd/user/strata-disiri-llama.service` (`daemon-reload`), and `scripts/switch_disiri_model.sh`. Run live authenticated systemd smoke test (`TRACK_L_SMOKE_OK`, checking live VRAM `< 32,300 MiB` & RSS `<= 37.0 GiB`) and stop cleanly.
3. Tag `llama.cpp` `strata-disiri` as `strata-disiri-track-l`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, and pass:
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops` (`14/14`)
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops` (`ROCm0` + `CPU` for all touched ops)
   - **FULL 3-gate `./tools/verify_strata_disiri.sh`** (**100% bit-exact golden SHAs across ALL 3 GATES!**)
4. Write `/home/asens/Projects/STRATA/handoff_l/results/FINAL_REPORT_L.md`, update `handoff_l/state_l.json` and `README.md`.
5. Final audit: zero lingering `llama-*` processes, `disiri-llama-server.service` untouched (`inactive`), `strata-disiri-llama.service` `inactive`, `>= 25 GiB` free on `/`, zero secrets in `git diff --cached`; commit on `main`, create annotated tag `track-l-95tps-q81-rebalance`, and run `git push origin main --follow-tags`.
