# STRATA-DISIRI Track N Handoff: Breaking `60+ t/s` at `256K` / `75+ t/s` at `160K`, `100+ t/s` Real Coding Peak (`speed-64k`), Deep GDN/HC/QSA Fusions, and Imatrix-Calibrated `Q2_K` Cold-Tail Exploration for `125–135+ t/s` `2×64K`

**Date:** 2026-12-10  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3: CCD0 cores `0–7`, CCD1 cores `8–15`) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `90 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` -> `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-m-100tps-n10-fusions`, HEAD `e8ad07a`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `c3db533`, tag `strata-disiri-track-m`, 34 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_n/state_n.json`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_n/bench_n.sh`  
**Zero Downloads Required:** 100% local models & tools (`DB33-Blend50`, `IQ3_S`, `MTP-shared-IQ4_NL-exps-Fused`, `MTP-shared-Q8_0`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `tools/pack_dual_band.py`, `profiles/qwen38_125b_blend50_coding_merged8k.epf1`, `handoff_m/results/m0_rocprof_summary.txt`, `handoff_m/results/FINAL_REPORT_M.md`, `llama.cpp/tools/imatrix`).

---

## Executive Context & Three Connected Workstreams (`N1`–`N3`)

Track M (`e8ad07a` / `c3db533`, 4 atomic commits `0031–0034`) delivered:
- **`360e317` (Patch 0031):** RDNA 4 `n=9..10` `MMVF`/`MMVQ` and `n<=16` `mul_mat_vec_q_moe` unlock (eliminated the `58.9 ms/cycle` `hipBLAS` SGEMM cliff; jumped `dual-2x64k` `dmax=4` `+116%`: `47.08 → 101.84 / 106.14 t/s`).
- **`8f32731` (Patch 0032):** Four bit-exact RDNA 4 fusions (`unary_bcast0_mul` in-place `-52`/c, multi-token `mmvq` `gate+up+swiglu` `-48`/c, post-MoE `ADD(hot,cold)+moe_weighted_reduction+ADD(shexp)` `-96`/c, sibling F32 `mmvf_pair` for GDN `ssm_beta/alpha` `-36`/c = `-232` launches/cycle).
- **`73e8be0` (Patch 0033):** Deterministic `argmax_f32` + opt-in in-graph GPU MTP argmax (`LLAMA_MTP_GPU_ARGMAX=1`, promoted to Track M production default; skips `394 KB × 4` D2H logits copies/cycle).
- **`c3db533` (Patch 0034):** RDNA sparse `flash_attn_tile` (`DKQ/DV in {128, 256}`, decode `Q->ne[1] <= 16, n_kv >= 16384, n_kv_max <= n_kv/4`) + `dequantize_block_q4_0_f16_rows_cuda` (eliminated `30.5 ms/cycle` of dense attention + full-KV dequant with `0 MiB` extra VRAM).

Measured Track M production baselines (`c3db533`, all 3-gate `verify_strata_disiri.sh` golden SHAs 100% bit-exact):
- **`speed-64k` (`0:341,47:341,2:341,1:341`, `dmax=4 + q4_0 lm_head`, `gargmax=1`, 3-slot ZC, `--cache-ram 3072`):**
  - `eval_prod_suite.py` (6/6 PASS): **`79.19 t/s` avg** (`81.46` peak); 3-prompt coding: **`84.64 t/s` avg / `96.91 t/s` peak**.
  - Synth (`962 / 7722 / 46757`): `512g = 89.84 / 85.79 / 80.12 t/s` (`+19.5%` @ 47K), `256g = 91.45 / 86.49 / 88.07 t/s`, `pp = 1,310 / 1,582 / 1,307 t/s`, **`32,158 MiB` Peak VRAM**, **`32.56–35.36 GiB` Peak RSS** (with 3G `--cache-ram`, `1.75–2.34 s` warm TTFT, `0` swap), `0` HIP-Graph failures.
- **`dual-2x64k` (`0:341,47:341,22:100`, `dmax=3`, `-ctkd q8_0 -ctvd q8_0`, `spread`, `gargmax=1`, 3-slot ZC):**
  - Combined 2-slot decode: **`112.12 t/s` (`512g`, `65.59` agg wall) / `111.21 t/s` (`256g`)**, fresh 1-slot **`82.74 / 87.09 t/s`**, `33,645/33,649` (`99.99%`) parked retention at **`77.36–78.13 t/s`** (`+11%`), **`32,206–32,227 MiB` VRAM**, **`33.44 GiB` RSS**.
- **`ctx-160k` (`q8_0/q8_0`, `dmax=4 + q4_0`, `gargmax=1`, 3-slot ZC, `31,525 MiB` VRAM, `33.34 GiB` RSS):** `pp = 1,298 / 1,338 / 1,185 / 824 t/s`, **`tg = 94.11 / 85.20 / 78.45 / 67.61 t/s`** @ `157K` (`+59.7%`).
- **`ctx-256k` (`q4_0/q4_0`, `dmax=3`, `gargmax=1`, 3-slot ZC, `31,998 MiB` @ `233K`, `33.35 GiB` RSS):** `6/6` prod (`69.03 t/s`, `72.25` peak), `216K` `707.5 pp / 38.90 tg` (`+44.4%`), **`233,337`-tok needle PASS** (`671.5 pp / 40.50 tg` `+38.8%`, `0` swap).

Track M's measurements exposed **the exact three remaining bottlenecks** that Track N targets directly:
1. **`ctx-256k` & `ctx-160k` MTP Draft Dense Attention Wall (`38.9–40.5 t/s` → `55–65+ t/s` @ `216K–233K`, `67.6` → `75–80+ t/s` @ `157K`):**
   - With M4 sparse FlashAttention, the 48-layer target model now scans only `2,048` QSA rows per layer. The **new dominant bottleneck at `160K–256K` is the 1-layer MTP draft model**, which took **`23.5 ms` per draft call** (`2.86 s` over `122` calls!) in `m4_ctx256k_216k` and `4.47 ms/cycle` in `m0_ctx160k`!
   - **Exact root cause:**
     1. MTP draft has **no QSA** (`n_kv_max == 0`), so `flash_attn_ext_vec<256, 1, Q4_0/Q8_0>` scans ALL `157K–233K` KV rows on every single draft step (`3–4×` per cycle!).
     2. Worse, `flash_attn_ext_vec<256, 1, ...>` (`fattn-vec.cuh:20`) uses `cols_per_block = 1` (no GQA head sharing!) with `__launch_bounds__(128, 1)` — so all `32` Q heads read the `4` KV heads **8× redundantly** (`~2.0 GB` read per draft step at `216K` = `~6 GB/cycle`!!).
     3. Additionally, `ctx-256k` still runs `F16` draft `lm_head` (`PROF_DRAFT_LM_HEAD_Q4=""`) even though Track K+M left **`626 MiB` of free VRAM** at `233K` (`31,998 / 32,624 MiB`), easily fitting `LLAMA_MTP_DRAFT_LM_HEAD_Q4=q4_0` (`135.4 MiB`, `32,133 MiB < 32,300 MiB`!).
   - **Why draft-only acceleration is 100% lossless:** MTP draft is purely a proposal model — the 48-layer target model verifies every drafted token identically, guaranteeing **exact target distribution and 100% bit-exact target quality / needle recall**!
2. **Breaking `100+ t/s` Coding Peak & `93–95+ t/s` Sustained `speed-64k` (`~8–9 ms/cycle` Launch Gaps Left):**
   - Even after M2 cut `~232` launches/cycle, `speed-64k` still executes `~2,500` HIP kernels/cycle (`~8 ms/cycle` in `<35 µs` inter-kernel gaps).
   - High-frequency unfused chains left in `qwen4exp`:
     - `dsv4_hc_pre` (`108×`/c) + `rms_norm_f32` (`117×`/c) → fuse RMS norm directly into `dsv4_hc_pre` (and preserve `q8_1_cache` producer seeding!) (**`-96` launches/cycle**).
     - `ssm_conv_state_f32` (`36×`/c) + `silu` + `gated_delta_net_cuda` (`36×`/c) → audit fusing conv+silu or eliminating intervening layout/copy ops (**`-36 to -72` launches/cycle**).
     - `rms_norm_mul_rope_f32` + `k_set_rows_quant` KV-cache write (`24–48×`/c) and/or batched `fwht_cuda<256>` / `fwht_cuda<64>` (`65×`/c across Q/K/V Hadamard rotations!) (**`-48 to -65` launches/cycle**).
     - `top_k_radix_histogram` + `top_k_radix_select` (`63×2`/c) and `dsv4_hc_post` (`104×`/c) audit from fresh post-Track-M `rocprofv3` trace.
3. **Breaking `125–135+ t/s` on `dual-2x64k` via Imatrix-Calibrated `Q2_K` Cold-Tail Repack (`N3` — Quality-Gated):**
   - Track M proved `dual-2x64k` (`112.1 t/s`) is now **DDR5 memory-bandwidth bound** (`~1.84 GB/cycle` cold reads at `~75–85 GB/s`), and that `IQ2_XS` is `2.43×` slower on Zen 5 CPU than `Q2_K` (`617 GFLOPS` vs **`1.50 TFLOPS`**!).
   - Unlike naive non-imatrix re-quantization (rejected in M3), `llama-imatrix` can calibrate true activation importance matrices directly on `Qwen3.8-125B` (`DB33-Blend50` or `IQ3_S`), allowing **imatrix-calibrated `Q2_K`** compression on ONLY the bottom 50% coldest experts (ranks `341..511`, least frequently routed) + checking Zen 5 AVX-512 `ggml_vec_dot_q2_K_q8_K` multi-column (`ny=2..8`) weight reuse in `ggml/src/ggml-cpu/arch/x86/quants.c:1766`!
   - Strictly gated on KLD (`<= +0.008` vs `DB33-Blend50`), `6/6` `eval_prod_suite.py`, `233K` needle recall, and `>= 25 GiB` free disk (never touching original `DB33-Blend50`!).

Track N executes cleanly across `N0 → N1 → N2 → N3 → N4`, keeping **only** verified net wins that pass all unit, HIP-Graph, quality, and 3-gate bit-exact regression checks.

---

## Pre-Audited Files, Line Numbers & Technical Mechanics

### Environment & Build Reminders
- **CMake:** Always prefix `PATH="/home/asens/Projects/STRATA/.venv/bin:$PATH"` before `cmake --build /home/asens/Projects/STRATA/build-hip --target ... -j32`.
- **ROCm0 Exclusivity:** Always pass `HIP_VISIBLE_DEVICES=0` / `--device ROCm0` (never touch `ROCm1` gfx1036 iGPU).
- **Disk Budget (`90 GiB` free on `/`):** Original `DB33-Blend50` (`55 GiB`) MUST NEVER be deleted (required for Gate 3 bit-exact golden SHAs!). Before any experimental GGUF repack in `N3`, verify `>= 85 GiB` free on `/` and delete rejected GGUFs immediately.
- **Safety for `pkill`:** Never run `pkill -f` matching the current bash command string; always use `pkill -x llama-server` or `grep -E "[l]lama-server"`.

---

### Workstream 1 (`N1`) — Accelerating `ctx-256k` (`38.9–40.5 → 55–65+ t/s`) & `ctx-160k` (`67.6 → 75–80+ t/s`) via MTP Draft Attention + `Q4_0` Draft `lm_head`
- **Pre-audited code targets:**
  - `src/models/qwen4exp.cpp:747` (`build_nextn` calls `build_layer_attn(inp_attn, mctx_hyb, inp_kpool, cur, inp_pos, il)` on the 1-layer MTP draft model).
  - `src/llama-kv-cache.cpp` / `src/llama-graph.cpp` (attention mask construction `kq_mask` for `ctx_dft`).
  - `ggml/src/ggml-cuda/fattn-vec.cuh:1-60, 571-620` (`flash_attn_ext_vec`, `cols_per_block = 1`, `__launch_bounds__(128, 1)`).
  - `ggml/src/ggml-cuda/fattn.cu:860-887` (`ggml_cuda_get_best_fattn_kernel`: RDNA `Q->ne[1] <= 2` routes quantized KV to dense `BEST_FATTN_KERNEL_VEC`!).
- **Three concrete sub-optimizations to implement & measure:**
  1. **N1.1 — Opt-in Draft-Only Attention Sink + Sliding Window (`LLAMA_MTP_DRAFT_KV_WINDOW`, e.g. `4096` or `8192` + `256` initial sink tokens):**
     - When `n_kv > window` on the MTP draft model (`build_nextn` only — NEVER target model!), set a sparse/windowed mask (keeping positions `[0..n_sink)` and `[pos - window..pos]`, with `n_kv_max = n_sink + window` or direct window-sliced `K`/`V` view / `n_kv_max` triggering M4's RDNA sparse `flash_attn_tile` + `to_fp16_rows`!).
     - **Wait — notice how cleanly this composes with Track M's M4 (`c3db533`)!!** If `build_nextn` sets a sink+recent mask with `n_kv_max = 256 + 4096 = 4352` (or `2048`), M4's RDNA sparse `flash_attn_tile<256, 256, 1, 8, ..., use_sparse=true>` + `dequantize_block_{q8_0,q4_0}_f16_rows_cuda` ALREADY EXISTS and supports `Q->ne[1] == 1` with **8× GQA head sharing**!!
     - **VRAM check for `ctx_dft` `f16_extra`:** IMPORTANT! Before routing `ctx_dft` (`Q->ne[1] == 1`) to `BEST_FATTN_KERNEL_TILE`, check `ctx_dft`'s `ROCm0 compute buffer size` (`10.63 MiB` today!). Remember `BEST_FATTN_KERNEL_TILE` allocates `f16_extra` of size `2 * n_kv * 1024 * 2 B` (`1,024 MiB` at `256K`, which WOULD blow the `32,300 MiB` VRAM ceiling on `ctx-256k`!!).
     - **ZERO-VRAM alternative (BEST DESIGN!):** Either:
       - **(a)** In `fattn-vec.cuh`, add a lightweight `use_window` or **sink+recent range loop** directly inside `flash_attn_ext_vec` (reads `Q4_0`/`Q8_0` KV **in-place with 0 MiB extra VRAM**!) that only loops over `[0..n_sink)` and `[max(n_sink, n_kv - window)..n_kv)` — OR even simpler: pass `k_start` / `mask` skipping in `flash_attn_ext_vec` (which ALREADY supports `scan_mask` / `KV_max` or can skip masked `-inf` tiles in 5 lines of code without allocating `f16_extra`!), **AND/OR**
       - **(b)** Add **GQA head-sharing** (`gqa_ratio = 8` -> load each `Q4_0`/`Q8_0` KV block once for all 8 Q heads!) or tune `fattn-vec.cuh` occupancy (`__launch_bounds__(128, 4)` on RDNA 4) for `Q4_0`/`Q8_0` in-place!
     - Measure exact draft acceptance rate (`mean acc len`) at `157K` (`ctx-160k`), `216K` (`ctx-256k`), and `233K` needle recall (`PASS` mandatory!) across window sizes (`2048`, `4096`, `8192`, full) to verify zero acceptance degradation!
  2. **N1.2 — Enable `LLAMA_MTP_DRAFT_LM_HEAD_Q4=q4_0` (+ `dmax=4` sweep) on `ctx-256k`:**
     - `ctx-256k` @ `233K` needle currently uses `31,997.8 MiB` VRAM (`626 MiB` free!). Adding `q4_0` draft `lm_head` (`+135.4 MiB`) lands at `~32,133 MiB` (`< 32,300 MiB` ceiling!) and cuts draft `lm_head` bandwidth `-31%` — also test `dmax=4` vs `dmax=3` on `ctx-256k` (`216K` + `233K` needle + `6/6` prod) once draft attention is fast!
  3. **Gate:** `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT`, `GGML_CUDA_GRAPH_DEBUG=1` (`0` failures), `ctx-160k` (`157K`), `ctx-256k` (`216K` + `233K` needle recall PASS `< 32,300 MiB` VRAM, `0` swap, `6/6` prod PASS), and 100% bit-exact `verify_strata_disiri.sh --quick`.

---

### Workstream 2 (`N2`) — Breaking `100+ t/s` Coding Peak & `93–95+ t/s` Sustained `speed-64k` via Next-Tier RDNA 4 Fusions
- **Pre-audited code targets:**
  - Driven by fresh **post-Track-M `rocprofv3` trace** in `N0` (`handoff_n/results/n0_rocprof_summary.txt`) on `c3db533`!
  - Candidate fusions to rank by actual `Act_us + SGap_us` in `n0_rocprof_summary.txt`:
    1. **`N2.1` — Fused `dsv4_hc_pre` + `rms_norm_f32` (+ `q8_1_cache` producer seeding):**
       - `src/models/qwen4exp.cpp:420` + `ggml/src/ggml-cuda/fusion.cu` (`ggml_cuda_op_dsv4_hc_pre` + `rms_norm_f32`).
       - Almost every `dsv4_hc_pre` output (`[2560, nt]`) is immediately consumed by `rms_norm_f32` (`attn_norm` or `ffn_norm`), which in turn seeds `q8_1_cache`! Fusing `dsv4_hc_pre` → `rms_norm` → `q8_1_cache` eliminates **`~96` launches/cycle** and one full `[2560, 5]` VRAM round-trip per layer!
    2. **`N2.2` — Batched `fwht_cuda` / GDN `ssm_conv_state + silu` / `rms_norm_mul_rope + k_set_rows_quant`:**
       - Inspect `n0_rocprof_summary.txt` top 30 kernels: fuse whichever of (a) `ssm_conv_state_f32` + `silu` (`-36` launches/c), (b) `fwht_cuda<256>` / `fwht_cuda<64>` batched across Q/K/V (`-32 to -48` launches/c), (c) `rms_norm_mul_rope_f32` + `k_set_rows_quant` KV-cache direct write (`-24 to -48` launches/c), or (d) `top_k_radix_histogram` + `top_k_radix_select` (`-63` launches/c) delivers the highest verified `ms/cycle` reduction with **100% bit-exact Gate 1–3 parity**!
    3. **`N2.3` — Target-side `lm_head` / `Q8_1` / `mul_mat_vec_q` micro-audit:**
       - Check if any remaining `quantize_q8_1<float>` calls (`~53/cycle` left after Track L!) can be eliminated by extending `q8_1_cache` producer seeding to `moe_weighted_reduction_f32` or `gated_delta_net_cuda`!
- **Gate:** `test-backend-ops` (`ROCm0` for all touched ops), `GGML_CUDA_GRAPH_DEBUG=1` (`0` failures), `verify_strata_disiri.sh --quick` (100% bit-exact), `speed-64k` (`512g`/`256g`, `eval_prod_suite.py` 6/6, 3-prompt raw coding eval targeting **`>= 100 t/s` peak**!).

---

### Workstream 3 (`N3`) — Imatrix-Calibrated `Q2_K` Cold-Tail Repack + Zen 5 AVX-512 `Q2_K` Multi-Col Kernel (`dual-2x64k` `112 → 125–135+ t/s`, Strictly Quality-Gated)
- **Why this differs fundamentally from rejected M3.2:**
  - M3 proved `IQ2_XS` is `2.43×` slower than `Q2_K` on Zen 5 (`326 µs` vs `134 µs` = **`1.50 TFLOPS`** at `n=8`!) and that blind (non-imatrix) re-quantization risks KLD degradation.
  - Meanwhile, `ggml/src/ggml-cpu/arch/x86/quants.c:1766` (`ggml_vec_dot_q2_K_q8_K`) does **not** yet have Zen 5 AVX-512 multi-column (`ny=2..8`) weight reuse like our Track H/J `IQ3_S`/`IQ2_S`/`IQ4_NL` kernels!
- **Two-part plan (strictly gated on KLD & disk):**
  1. **N3.1 — Build `llama-imatrix` & calibrate `qwen38_125b_db33.imatrix`:**
     - Build target `llama-imatrix` in `build-hip/`.
     - Run a compact local calibration pass (coding + technical prose corpus already in repo/evals, ~100–200 chunks of 512 tokens on `DB33-Blend50`, ~5–10 minutes on DISIRI) to generate `/home/asens/Projects/STRATA/profiles/qwen38_125b_db33.imatrix` (`~20 MiB`).
  2. **N3.2 — Selective Bottom-50% Cold-Tail `Q2_K` Repack + Zen 5 AVX-512 `Q2_K` `ny=2..8` Kernel:**
     - Check `>= 85 GiB` free on `/`. Pack an experimental GGUF keeping the top `171` hot experts (`UD-IQ4_XS` on GPU) AND the warmer `170` cold experts (ranks `171..340`) **100% untouched**, compressing ONLY the coldest `171` experts (ranks `341..511`, lowest EPF1 routing mass!) with imatrix-guided `Q2_K` (`~2.56–3.0 bpw`).
     - Add Zen 5 AVX-512 multi-column `ny=2..8` weight-reuse kernel for `Q2_K` (`test-backend-ops -b CPU -o MUL_MAT_ID` 100% PASS, bit-exact!).
     - **Strict Promotion Gates (ALL must pass to keep; otherwise delete experimental GGUF immediately and keep only the `Q2_K` CPU kernel if clean):**
       - Unseen `llama-perplexity` KLD delta `<= +0.008` vs `DB33-Blend50`.
       - `eval_prod_suite.py` **6/6 PASS** on BOTH `speed-64k` and `ctx-256k`.
       - `233K` needle recall **PASS** (`< 32,300 MiB` VRAM, `0` swap).
       - Clear net `dual-2x64k` gain (`>= +8 t/s`, target `120–135+ t/s`!) with zero regression on `speed-64k`.
       - **Original `DB33-Blend50` stays 100% untouched** (required for Gate 3 bit-exact golden SHAs!).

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
7. **Git & Secret Hygiene:** Commit atomic C++ patches on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-n`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, verify zero secrets in `git diff --cached` (never print or commit `/home/asens/.config/disiri-llama/api.key`), and push `main` + tag `track-n-...` to `origin`.

---

## Ordered Execution Plan (`N0 -> N1 -> N2 -> N3 -> N4`)

### Step N0 — Clean Host Sanity, Track M Quick Gate & Fresh Post-Track-M `rocprofv3` Traces
1. Confirm clean host (`ps -ef | grep -E "[l]lama-server|[r]ocprof"`, both systemd services `inactive`, `>= 85 GiB` free on `/`), verify `verify_strata_disiri.sh --quick` passes on `c3db533`.
2. Capture fresh **post-Track-M `rocprofv3 --kernel-trace`** on `c3db533` covering:
   - `speed-64k` (`0:341,47:341,2:341,1:341`, `dmax=4 + q4_0`, `gargmax=1`) — pinpoint exact remaining `<35 µs` launch gaps and top 35 kernels after M2+M4,
   - `ctx-256k` at `216K` (`q4_0/q4_0`, `dmax=3`, `gargmax=1`) — isolate exact MTP draft `flash_attn_ext_vec` vs target sparse `flash_attn_tile` time!
3. Save summary to `handoff_n/results/n0_rocprof_summary.txt`.

---

### Step N1 — `ctx-256k` (`38.9–40.5 → 55–65+ t/s`) & `ctx-160k` (`67.6 → 75–80+ t/s`) MTP Draft Attention + `Q4_0` Draft `lm_head`
1. Driven by `n0_rocprof_summary.txt`, implement zero-extra-VRAM MTP draft long-context acceleration:
   - Opt-in draft-only attention sink + sliding window (`LLAMA_MTP_DRAFT_KV_WINDOW`, e.g. `256` sinks + `4096`/`8192` recent tokens) inside `flash_attn_ext_vec` / `build_nextn` (NEVER modifying target model attention!) **and/or** GQA/occupancy tuning for `flash_attn_ext_vec` on RDNA 4.
   - Sweep `LLAMA_MTP_DRAFT_LM_HEAD_Q4=q4_0` + `dmax=3` vs `dmax=4` on `ctx-256k` (`< 32,300 MiB` VRAM at `233K`!).
2. Verify `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT`, `GGML_CUDA_GRAPH_DEBUG=1` (`0` failures), `verify_strata_disiri.sh --quick` (100% bit-exact), `ctx-160k` (`157K`), `ctx-256k` (`216K` + `233K` needle recall PASS `< 32,300 MiB` VRAM, `0` swap, `6/6` prod PASS). Commit atomic patch(es) on `strata-disiri`.

---

### Step N2 — Next-Tier RDNA 4 Fusions for `100+ t/s` Real Coding Peak & `93–95+ t/s` Sustained `speed-64k`
1. Driven by `n0_rocprof_summary.txt`, implement the top-ROI bit-exact RDNA 4 fusions (`dsv4_hc_pre + rms_norm` with `q8_1_cache` seeding, `ssm_conv_state + silu` / `gated_delta_net`, batched `fwht_cuda`, `rms_norm_mul_rope + k_set_rows_quant`, and remaining `quantize_q8_1` eliminations).
2. Verify `test-backend-ops` (`ROCm0` for all touched ops), `GGML_CUDA_GRAPH_DEBUG=1` (`0` failures), `verify_strata_disiri.sh --quick` (100% bit-exact), `speed-64k` (`512g`/`256g`), `eval_prod_suite.py` (6/6), and 3-prompt raw coding eval (targeting **`>= 100 t/s` peak**). Commit atomic patch(es) on `strata-disiri`.

---

### Step N3 — Imatrix-Calibrated `Q2_K` Cold-Tail Exploration + Zen 5 AVX-512 `Q2_K` Multi-Col Kernel (`dual-2x64k` → `125–135+ t/s`)
1. Implement Zen 5 AVX-512 multi-column (`ny=2..8`) `ggml_vec_dot_q2_K_q8_K` in `ggml/src/ggml-cpu/arch/x86/quants.c` (`test-backend-ops -b CPU -o MUL_MAT_ID` 100% PASS, bit-exact).
2. Build `llama-imatrix` and generate `/home/asens/Projects/STRATA/profiles/qwen38_125b_db33.imatrix`.
3. Verify `>= 85 GiB` free on `/` and pack experimental bottom-50% cold-tail `Q2_K` variant (keeping hot `171` + warm-cold `171..340` untouched, keeping original `DB33-Blend50` untouched!).
4. Evaluate strictly on `llama-perplexity` KLD (`<= +0.008`), `eval_prod_suite.py` (6/6), `233K` needle recall, `dual-2x64k` (`512g`/`256g`), and `speed-64k`. Keep ONLY if ALL quality & speed gates pass; otherwise delete the experimental GGUF immediately and document findings cleanly.

---

### Step N4 — Full Validation Matrix, Deployment, Patch Sync, 3-Gate Verification, Report & GitHub Push
1. Run full end-to-end validation across all 4 production profiles:
   - **`speed-64k`:** `bench_n.sh` (`962 / 7722 / 46757`, `512g` & `256g`, `GGML_CUDA_GRAPH_DEBUG=1`), `eval_prod_suite.py` (6/6 PASS), 3-prompt raw coding eval, `--cache-ram 3072` multi-repo warm TTFT (`<= 37.0 GiB` RSS, `0` swap).
   - **`dual-2x64k`:** `handoff_h/bench_dual_slot.py` (`512g` & `256g`, `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0` swap, `>= 99.9%` parked retention).
   - **`ctx-160k` & `ctx-256k`:** `bench_n.sh` (`157K` / `216K`), `233K` needle recall (`--needle-depths-k 152`, `< 32,300 MiB` VRAM, `0` swap), `ctx-256k` `eval_prod_suite.py` (6/6 PASS).
2. Update `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service`, `/home/asens/.config/systemd/user/strata-disiri-llama.service` (`systemctl --user daemon-reload`), and `scripts/switch_disiri_model.sh`. Run live authenticated systemd smoke test (`TRACK_N_SMOKE_OK`, live VRAM `< 32,300 MiB` & RSS `<= 37.0 GiB`), then stop cleanly.
3. Tag `llama.cpp` `strata-disiri` as `strata-disiri-track-n`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, and pass:
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops` (`14/14`)
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops` (`ROCm0` + `CPU` for all touched ops)
   - **FULL 3-gate `./tools/verify_strata_disiri.sh`** (**100% bit-exact golden SHAs across ALL 3 GATES!**)
4. Write `/home/asens/Projects/STRATA/handoff_n/results/FINAL_REPORT_N.md`, update `handoff_n/state_n.json` and `README.md`.
5. Final audit: zero lingering `llama-*` processes, `disiri-llama-server.service` untouched (`inactive`), `strata-disiri-llama.service` `inactive`, `>= 25 GiB` free on `/`, zero secrets in `git diff --cached`; commit on `main`, create annotated tag `track-n-100tps-256k-mtp`, and run `git push origin main --follow-tags`.
