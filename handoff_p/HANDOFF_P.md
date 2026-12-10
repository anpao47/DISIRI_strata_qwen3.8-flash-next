# STRATA-DISIRI Track P Handoff: Breaking `100+ t/s` Steady-State Decode (`speed-64k`), Direct `Q4_0`/`Q8_0` Sparse `flash_attn_tile` (`-1,024 MiB` VRAM, `80+ t/s` @ `216K`), & Zero-Realloc Adaptive MTP + Hybrid Cold-Tail Repack

**Date:** 2026-12-10  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3: CCD0 cores `0–7`, CCD1 cores `8–15`) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `88 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` -> `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-o-100tps-quad-256k`, HEAD `d681f46`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `76d7745`, tag `strata-disiri-track-o`, 42 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_p/state_p.json`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_p/bench_p.sh` (plus `/home/asens/Projects/STRATA/handoff_o/bench_multi_slot.py`)  
**Local Assets Ready:** `DB33-Blend50-Fused` (`55 GiB`), `IQ3_S` (`78 GiB`), `MTP-shared-IQ4_NL-exps-Fused` (`1.5 GiB`), `MTP-shared-Q8_0` (`2.6 GiB`), pre-calibrated Dual-Band imatrix `/home/asens/Projects/STRATA/profiles/qwen38_125b_db33.imatrix` (`627 MiB`, 90–99.4% cold-band coverage), `profiles/qwen38_125b_blend50_coding_merged8k.epf1`, `tools/stream_repack_cold.py`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `handoff_o/results/o0_rocprof_summary.txt`, `handoff_o/results/FINAL_REPORT_O.md`.

---

## Executive Context & Two Connected Pillars (`P1` + `P2`, plus Optional `P3`)

Track O (`d681f46` / `76d7745`, 4 atomic commits `0039–0042`) delivered:
- **`7418865` (Patch 0039):** Opt-in adaptive MTP `draft_max` (`LLAMA_MTP_ADAPTIVE_DMAX=1`, `{2, 4, 6}` discrete EMA hysteresis + multi-slot guard `n_active_gen >= 2`, default off for bit-exact gates) — lifting `speed-64k` real coding to **`90.62 t/s` avg / `105.23 t/s` peak** (greedy) and **`90.20 t/s` avg / `110.11 t/s` peak** (`temp=0.6`), with **`6/6` prod PASS (peak `86.90 t/s`)**.
- **`a276a41` (Patch 0040):** RDNA 4 `F32` `MMVF` & `MMVF_PAIR` up to `n <= 16` (eliminating the `50.99 ms/c` rocBLAS SGEMM cliff on `quad-4x32k`, jumping **`76.23 → 154.97 t/s`, 2.03×**), single-barrier `[ncols_dst * warp_size]` warp reduction (100% bit-exact, `+0.9–2.0 t/s` on `speed-64k`), and `MMVQ` `multi_token_fusion_ok` for `n = 3, 6, 7`.
- **`622da67` (Patch 0041):** Fused `GET_ROWS(kpool.pooled, pool_cells) -> RESHAPE -> LIGHTNING_INDEXER` directly on quantized `Q4_0`/`Q8_0` KV with multi-batch key sharing (`~35×` less HBM traffic, `-28 MiB` scratch), parallel `top_k_radix_select` reverse-prefix scan, and multi-query (`ncols1 = 2, 4`) RDNA sparse `flash_attn_tile` — cutting `ctx-256k @ 216K` cycle time **`44.51 → 38.75 ms/c` (`-13.0%`, `70.46 t/s`, `-136 MiB` VRAM)** and lifting `ctx-160k @ 157K` to **`81.58 t/s`** (`+5.85 t/s`).
- **`76d7745` (Patch 0042):** Multi-stream `LLAMA_MTP_DRAFT_KV_WINDOW` (`ubatch.n_seqs_unq == 1`) & per-stream sparse FA `to_fp16_rows` — unlocking **`dual-2x128k`** at **`105.43 t/s`** combined 2-slot decode (`73.38 t/s` @ `101K` parked reuse, `100.0%` retention, `31,605 MiB` VRAM) and **`dual-2x64k`** at **`117.33 t/s`** (`83.47 t/s` @ `33K` reuse).

Measured Track O production baselines (`76d7745`, all 3-gate `verify_strata_disiri.sh` golden SHAs 100% bit-exact):
- **`speed-64k` (`0:341,47:341,2:341,1:341`, `admax=1[2..6] + q4_0`, `dwin=4096`, `gargmax=1`, `--cache-ram 3072`):** `6/6` prod PASS (peak **`86.90 t/s`**), coding greedy **`90.62 avg / 105.23 peak`**, coding `temp=0.6` **`90.20 avg / 110.11 peak`**, synth `256g` **`93.93 / 86.62 / 87.60 t/s`**, static `d4` `512g` **`92.62 / 87.82 / 85.46 t/s`**, `32,167 MiB` VRAM, `33.68 GiB` RSS, `0` swap, `0` graph fails.
- **`dual-2x64k` (`0:341,47:341,22:100`, `dmax=3`, `spread`, `dwin=4096`):** **`117.33 t/s`** combined 2-slot decode, **`83.47 t/s`** 33K parked reuse (`99.99%` retention), `32,231 MiB` VRAM, `33.45 GiB` RSS.
- **`quad-4x32k` (`4×32K`, `q8_0/q8_0`, `dmax=2+q4_0`, `spread`, `dwin=4096`):** **`154.97 t/s`** (1K conc.) / **`129.86 t/s`** (4K conc., `37.5 t/s` steady/slot), `99.98%` 25K retention, `31,592 MiB` VRAM, `34.12 GiB` RSS.
- **`dual-2x128k` (`2×128K`, `q4_0/q4_0`, `dmax=3+q4_0`, `spread`, `dwin=4096`):** **`105.43 t/s`** combined 2-slot decode, **`73.38 t/s`** @ `101K` reuse (`100.0%` retention), `31,605 MiB` VRAM, `33.65 GiB` RSS.
- **`ctx-160k` (`1×160K`, `q8_0/q8_0`, `dmax=4+q4_0`, `dwin=4096`):** **`96.63 / 87.28 / 85.06 / 81.58 t/s`** @ `157K`, `31,526 MiB` VRAM, `33.35 GiB` RSS.
- **`ctx-256k` (`1×256K`, `q4_0/q4_0`, `dmax=3+q4_0`, `dwin=4096`):** **`70.46 t/s`** @ `216K` (`38.75 ms/c`), `6/6` prod PASS (peak `73.79 t/s`), **`233K` needle PASS** (`32,108 MiB` VRAM, `33.34 GiB` RSS, `0` swap).

Track O's profiling exposes **two massive remaining opportunities** for **Track P**:

1. **Workstream P1 — Breaking `100+ t/s` Steady-State Decode & Slashing the Remaining `~16 ms/c` Overhead (`speed-64k` synth `96–100+ t/s`, coding avg `95–102+ t/s`, coding peak `112–120+ t/s`, `eval_prod` `>= 88–92 t/s`):**
   - **P1.1 — Attacking `<35 µs` GPU Launch Gaps (`~7.9 ms/c`, ~2,100 launches/c):**
     - Fuse `hc_*_down` (`MMVQ Q8_0`) epilogue with `scale_silu` + `q8_1_cache` seeding (`-111` `scale_silu_f32_kernel` launches/c = `~0.52 ms/c`) — **critical:** keep `has_fusion=false` VGPR footprint clean (never spill `sumf` or bloat `tmp_gate` on non-GLU `MMVQ`!).
     - Attack `hc_*_inject` (`F32 [10240, 4]`, `96` launches/c = `0.91 ms/c`, currently launching only 4 blocks on 64 CUs = `6.25%` GPU utilization!) via multi-block split-K / wider reduction for `n >= 5` (leaving `n <= 4` untouched so Gates 1–3 stay 100% bit-exact!).
     - Audit and fuse remaining `qwen4exp` micro-ops: `dsv4_hc_pre` (`110`/c, `0.85 ms/c`), `rms_norm_mul_rope + k_set_rows_quant` (`36–48`/c where not yet fused by `fusion.cu:1150`), and `unary_gated_op_kernel` (`75`/c, `0.60 ms/c`).
   - **P1.2 — Attacking CPU `cold_out` + `__amd_rocclr_copyBuffer` Stalls (`~8.4 ms/c`, 21.2% of decode!):**
     - Audit `ggml/src/ggml-backend.cpp:2460–2595` (`prof_nonweight_copy_us` = `1,987.6 ms / 50 graphs`!) and `rocprofv3` `copyBuffer` `BGap_us` (`3.14 ms/c`): eliminate any synchronous wait or unnecessary copy serialization between `cold_in` D2H, GPU `shexp` / `hot_out`, and `cold_out` H2D.
     - Audit `sched_graph_realloc` during adaptive `dmax` transitions: currently every `d=4 <-> d=6` switch forces BOTH main-model (`nodes=9849`) and draft (`nodes=155`) HIP-Graph recapture (`~100 ms` stall!). Keeping **2 persistent scheduler/graph slots** (or a lightweight graph-bucket cache keyed by `n_tokens in {3, 5, 7}`) makes `dmax` switching **0 ms** (instant!), unlocking aggressive switching on every code/prose boundary!
   - **P1.3 — Confidence-Gated Early-Stop MTP (`LLAMA_MTP_GPU_ARGMAX=1` v2):**
     - Currently `argmax_f32` (`ggml/src/ggml-cuda/argmax.cu:8`) returns a 4-byte `int32_t` token ID. Optionally export an 8-byte `(int32_t argmax_id, float top1_margin_or_prob)` D2H so `common_speculative_impl_draft_mtp::draft()` can stop drafting mid-step on low-confidence tokens (`p1 < threshold` or `logit1 - logit2 < margin`) without waiting 10 steps for EMA hysteresis — while keeping zero-realloc bucketed verify sizes!

2. **Workstream P2 — True `80+ t/s` @ `216K` & Reclaiming `~1,024 MiB` `f16_extra` Scratch VRAM on `ctx-256k` / `ctx-160k` / `dual-2x128k`:**
   - **P2.1 — Direct `Q4_0` (and `Q8_0`) Tile Loading Inside `flash_attn_tile` (`use_sparse=true`, `-1,024 MiB` VRAM on `ctx-256k`!!):**
     - **Smoking gun discovered during Track P audit:** On `ctx-256k`, `ROCm0 compute buffer size = 1,783.03 MiB` because `ggml_cuda_flash_attn_ext_get_alloc_size` (`fattn.cu:1178`) allocates `f16_extra.K` (`512 MiB`) + `f16_extra.V` (`512 MiB`) = **`1,024 MiB` of FP16 scratch VRAM** for the entire `262,144`-token KV cache even though sparse decode only touches `~3,150` rows!
     - Adding `Q4_0` (and `Q8_0`) direct load specializations to `flash_attn_load_tile_impl` (`ggml/src/ggml-cuda/fattn-common.cuh:779`) + `fattn-tile.cu:62` (`ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>` for `use_sparse=true` at `DKQ=256, DV=256` & `128, 128`):
       1. Eliminates **`24` `dequantize_block_q4_0_f16_rows` launches/cycle** (`0.24 ms/c`) AND eliminates **`~1,024 MiB` of `f16_extra` VRAM** on `ctx-256k` (and `~1,024 MiB` on `dual-2x128k`, `~640 MiB` on `ctx-160k`!)!
       2. **HUGE SECOND-ORDER WIN:** Reclaiming `~1,024 MiB` VRAM on `ctx-256k` drops `216K`/`233K` VRAM from `32,108 MiB` down to **`~31,080 MiB`** — unlocking **1 FULL STATIC WARM LAYER (`0:341`, ~740 MiB, eliminating 1 CPU split + `cold_out` stall!) ON `ctx-256k`, `ctx-160k`, AND `dual-2x128k`** while staying comfortably `< 32,000 MiB` VRAM!!
       3. Combined with P1.1/P1.2 decode wins, pushes **`ctx-256k @ 216K` toward `76–82+ t/s`**, **`ctx-160k @ 157K` to `85–90+ t/s`**, and **`dual-2x128k` to `110–120+ t/s`**!
   - **P2.2 — Eliminate `213` Prefill `sched_graph_realloc`s on `ctx-256k` / `ctx-160k`:**
     - Audit `o2_1_ctx256k_216k.server.log` (`graph reallocs = 213 / 0 (same size) / (changed size)` during 216K prefill!). Every 1024-token prefill ubatch triggers `sched_graph_realloc` (`nodes = 9777, splits = 98, changed = 0`) because `n_kv` / `n_pool` tensor shape changes per chunk! Audit whether padding `n_pool` / `n_kv` to coarse buckets (or skipping redundant realloc when tensor bytes fit) cuts prefill host overhead and lifts `216K` prefill from `719 t/s` toward `800–900+ t/s`.

3. **Workstream P3 (Optional, Strictly Quality-Gated) — Cold-Tail-Only / `IQ2_S`-Only Clean `Q8_0` → Imatrix `Q2_K` Repack:**
   - Track O3 proved: (a) Zen 5 AVX-512-VNNI `Q2_K` delivers **`+9.34 t/s`** on `quad-4x32k` (`154.97 → 164.31 t/s`) and `-0.80 GiB` RSS, (b) repacking all 37 `IQ2_S`+`IQ3_XXS` layers failed KLD (`0.02564 > 0.008`) because GSQ-RCO `IQ3_XXS` (`3.06 bpw`) outperformed block-scalar `Q2_K` (`2.625 bpw`).
   - Test **two surgical variants** using existing `tools/stream_repack_cold.py` (strictly keeping `>= 25 GiB` free on `/`, `DB33-Blend50` untouched):
     - **Variant A (`--target-types IQ2_S` only, 20 layers, ~21 GiB stream ~15 min):** Upgrades `2.50 bpw IQ2_S` → `2.625 bpw` clean `Q8_0` imatrix `Q2_K` while leaving ALL `IQ3_XXS` / `IQ3_S` / `IQ4_XS` GSQ-RCO layers 100% untouched!
     - **Variant B (Coldest-tail experts only, ranks `341..511`):** Only ~15–20% of cold routing hits, so KLD impact drops ~4–5×!
   - Keep **ONLY** if ALL promotion gates pass (`Mean KLD <= +0.008`, `6/6` prod on `speed-64k` & `ctx-256k`, `233K` needle PASS, and `>= +5 t/s` multi-slot or `>= +2 t/s` `speed-64k` with zero regression); otherwise `rm` immediately and keep `DB33-Blend50` untouched.

---

## Pre-Audited Files, Line Numbers & Technical Mechanics

### Environment & Build Reminders
- **CMake:** Always prefix `PATH="/home/asens/Projects/STRATA/.venv/bin:$PATH"` before `cmake --build /home/asens/Projects/STRATA/build-hip --target ... -j32`.
- **ROCm0 Exclusivity:** Always pass `HIP_VISIBLE_DEVICES=0` / `--device ROCm0` (never touch `ROCm1` gfx1036 iGPU).
- **Disk Budget (`88 GiB` free on `/`):** Original `DB33-Blend50` (`55 GiB`) and `IQ3_S` (`78 GiB`) MUST NEVER be modified or deleted (required for Gate 1–3 bit-exact golden SHAs!). Always maintain `>= 25 GiB` free on `/`.
- **Safety for `pkill`:** Never run `pkill -f` matching the current bash command string; always use `pkill -x llama-server`.
- **Production `eval_prod_suite.py` Flags:** Always launch `llama-server` with `--jinja --reasoning-format deepseek --reasoning-budget 512` when running `handoff_d/eval_prod_suite.py` (matching `scripts/launch_strata_disiri.sh`!).

### Pre-Audited Code Anchors (`llama.cpp` HEAD `76d7745`)
- **P1.1 GPU Fusions & `MMVF` Small-Row Split-K:**
  - `ggml/src/ggml-cuda/unary.cu:817` (`scale_silu_f32_kernel`, `ggml_cuda_op_scale_silu`) + `ggml/src/ggml-cuda/fusion.cu:3669`
  - `ggml/src/ggml-cuda/mmvq.cu:771, 1213` (`mul_mat_vec_q` — **WARNING from Track O:** never put `float sumf[ncols_dst]` with dynamic `threadIdx.x` indexing or force non-GLU ops through `has_fusion=true` with `tmp_gate`; keep `has_fusion=false` register footprint lean!)
  - `ggml/src/ggml-cuda/mmvf.cu` (`mul_mat_vec_f` — `hc_*_inject` is `F32 [10240, 4]`, 96 launches/c; guard any split-K / wider reduction to `ncols_dst >= 5` so Gate 1–3 `n=4` stays 100% bit-exact!)
  - `ggml/src/ggml-cuda/fusion.cu:1149–1172, 2270–2381, 3451` (`rms_norm_mul_rope` + `set_rows`, `ssm_conv_state`)
- **P1.2 Scheduler Sync Audit & Zero-Realloc Adaptive Graph Buckets:**
  - `ggml/src/ggml-backend.cpp:2460–2595` (`prof_nonweight_copy_us`, `ggml_backend_sched_graph_compute_async`)
  - `src/llama-context.cpp:1364, 2523, 2547, 3937` (`sched_graph_realloc`, `sched_dft_no_out` multi-slot pool — extend pattern to cache 2–3 decode graph sizes `{n=3, 5, 7}` so `LLAMA_MTP_ADAPTIVE_DMAX` has **0 mid-decode reallocs**!)
  - `tools/server/server-context.cpp:644–760` (`adaptive_mtp_dmax_*`)
- **P1.3 Confidence-Gated Early-Stop MTP:**
  - `ggml/src/ggml-cuda/argmax.cu:8–93` (`argmax_f32`)
  - `common/speculative.cpp:1955` (`common_speculative_impl_draft_mtp::draft()`)
- **P2.1 Direct `Q4_0`/`Q8_0` Sparse `flash_attn_tile` (`-1,024 MiB` `f16_extra` VRAM!):**
  - `ggml/src/ggml-cuda/fattn.cu:1178–1220` (`ggml_cuda_flash_attn_ext_get_alloc_size` — skip `f16_extra` allocation when `flash_attn_tile` handles `Q4_0`/`Q8_0` natively!)
  - `ggml/src/ggml-cuda/fattn-common.cuh:78–110` (`ggml_cuda_flash_attn_ext_get_f16_extra_data`), `705–935` (`flash_attn_load_tile_impl` — add `block_q4_0` and `block_q8_0` -> `half2` tile loaders using `dequantize_V_q4_0<half, 4>` / `dequantize_V_q8_0<half, 4>`!), `1353–1470` (`launch_fattn` `need_f16_K/V` skip!)
  - `ggml/src/ggml-cuda/fattn-tile.cu:62–75` & `ggml/src/ggml-cuda/fattn-tile.cuh:409, 636, 1109–1140` (dispatch `<256, 256, Q4_0, Q4_0>` and `<256, 256, Q8_0, Q8_0>` on RDNA `use_sparse=true`!)
  - `ggml/src/ggml-cuda/CMakeLists.txt` / `template-instances/` (instantiate ONLY the sparse `DKQ=256, DV=256` & `DKQ=128, DV=128` `Q4_0`/`Q8_0` tile cases to keep compile time fast!)
- **P2.2 Prefill Realloc Audit:**
  - `src/llama-context.cpp:3937` (`sched_graph_realloc`) + `src/models/qwen4exp.cpp:1035–1075` (`build_qsa_sel`)

---

## Strict Guardrails

1. **GPU Exclusivity:** Use `--device ROCm0` / `HIP_VISIBLE_DEVICES=0` exclusively (never touch `ROCm1` gfx1036 iGPU).
2. **Untouched Legacy Service:** **NEVER** modify, stop, disable, or restart `disiri-llama-server.service` (legacy 35B Vulkan).
3. **Zero Lingering Processes:** Stop every temporary `llama-*` process between steps and before finishing; stop `strata-disiri-llama.service` after live smoke tests.
4. **Production Ceilings:**
   - **Host RSS `<= 37.0 GiB`** (zero swap growth).
   - **Peak VRAM `< 32,300 MiB`** on ALL production profiles (`speed-64k`, `dual-2x64k`, `quad-4x32k`, `dual-2x128k`, `ctx-160k`, AND `ctx-256k` @ `233K` needle depth!).
   - **`>= 25 GiB` free on `/`** at all times (`88 GiB` free at start). Never modify or delete `DB33-Blend50` or `IQ3_S`.
5. **Correctness & Parity Gate:**
   - Every C++ engine change MUST pass `test-backend-ops` (`ROCm0` + `CPU` for all touched ops, including `4,516/4,516` `FLASH_ATTN_EXT`!), `HIP_VISIBLE_DEVICES=0 build-hip/bin/test-moe-cache-ops` (`14/14`), `GGML_CUDA_GRAPH_DEBUG=1` (`0` HIP-Graph failures), and **FULL 3-gate `tools/verify_strata_disiri.sh`** (**100% bit-exact `Q8_0` MTP golden SHAs**: Gate 1 `8d317a45e9a3dc94/ee74d132da05bfc0`, Gate 2 `4c7b066d18d2bcac/f89727d27fbd9e72`, Gate 3 `96602c52ea0bdc2e/ed16f9891ef8a678`!).
   - Every newly promoted runtime default / profile MUST pass `6/6` `eval_prod_suite.py` (`--jinja --reasoning-format deepseek --reasoning-budget 512`), 3-prompt coding eval (greedy & `temp=0.6`), multi-slot concurrency harness (`dual-2x64k`, `quad-4x32k`, `dual-2x128k`), and `233K` needle recall (`ctx-256k`).
6. **Git & Secret Hygiene:** Commit atomic C++ patches on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-p`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, verify zero secrets and zero `.gguf`/`.imatrix`/`.bin` binaries in `git diff --cached` (never print or commit `/home/asens/.config/disiri-llama/api.key`), and push `main` + tag `track-p-...` to `origin`.

---

## Ordered Execution Plan (`P0 -> P1 -> P2 -> P3 -> P4`)

### Step P0 — Clean Host Sanity, Track O Quick Gate & Fresh Post-Track-O `rocprofv3` Traces
1. Confirm clean host (`pgrep -a llama` empty, both systemd services `inactive`, `>= 85 GiB` free on `/`), verify `verify_strata_disiri.sh --quick` passes on `76d7745`.
2. Capture fresh **post-Track-O `rocprofv3 --kernel-trace` + `GGML_SCHED_PROFILE=1`** on `76d7745` for:
   - `speed-64k` (`0:341,47:341,2:341,1:341`, `dmax=4` and `admax=1[2..6]`),
   - `ctx-256k @ 216K` (`q4_0/q4_0`, `dmax=3`, `dwin=4096`) — confirm exact post-O2.1 top-30 kernels (`dequantize_block_q4_0_f16_rows`, `flash_attn_tile`, `lightning_indexer_kernel_vec_mb`, `top_k_radix_select`, `copyBuffer`, `moe_weighted_reduction`).
3. Save summary to `handoff_p/results/p0_rocprof_summary.txt`.

### Step P1 — Break `100+ t/s` Steady-State Decode & Cut Remaining `~16 ms/c` Overhead (`speed-64k`)
1. **P1.1 (GPU Gaps & `MMVF`):**
   - Implement clean `hc_*_inject` (`F32 [10240, 4]`) split-K / wider reduction for `n >= 5` in `mmvf.cu` (preserving bit-exact `n <= 4`).
   - Fuse top remaining `<35 µs` micro-op gaps ranked by `p0_rocprof_summary.txt` (e.g., `hc_*_down` + `scale_silu` + `q8_1_cache` seed, `rms_norm_mul_rope + k_set_rows_quant`, `ssm_conv_state + silu`, `unary_gated_op`), keeping `has_fusion=false` VGPRs lean.
2. **P1.2 (Scheduler `copyBuffer` Audit & Zero-Realloc Adaptive MTP Graph Cache):**
   - Audit `prof_nonweight_copy_us` / `copyBuffer` `BGap_us` in `ggml-backend.cpp` to shave exposed CPU `cold_out` / D2H / H2D sync stalls.
   - Eliminate mid-decode `sched_graph_realloc` pauses when `LLAMA_MTP_ADAPTIVE_DMAX=1` switches between `{2, 4, 6}` (keep persistent graph/scheduler buckets or avoid full HIP-Graph teardown on discrete size switches), enabling snappier promotion on short code bursts!
3. **P1.3 (Optional Confidence-Gated Early-Stop MTP):**
   - Prototype 8-byte `(argmax_id, top1_margin)` D2H from `argmax_f32` (`LLAMA_MTP_EARLY_STOP_MARGIN`) to abort low-confidence draft chains early; keep only if net win on BOTH greedy & `temp=0.6` coding + 6/6 prod!
4. Verify `test-backend-ops`, `GGML_CUDA_GRAPH_DEBUG=1` (`0` fails), `verify_strata_disiri.sh --quick` (100% bit-exact), and `speed-64k` (target **`96–100+ t/s` synth / `95–102+ t/s` coding avg / `112–120+ t/s` peak / `>= 88–92 t/s` 6/6 prod**). Commit atomic patch(es) on `strata-disiri`.

### Step P2 — Direct `Q4_0`/`Q8_0` Sparse `flash_attn_tile` (`-1,024 MiB` VRAM!) & `80+ t/s` @ `216K`
1. **P2.1 (Direct `Q4_0`/`Q8_0` Tile Load in `flash_attn_tile`):**
   - Add `block_q4_0` and `block_q8_0` -> `half2` specializations to `flash_attn_load_tile_impl` (`fattn-common.cuh`) and instantiate sparse `flash_attn_tile` for `DKQ=256, DV=256` & `128, 128` (`Q4_0`/`Q8_0`) on RDNA.
   - Skip `f16_extra.K/V` allocation in `ggml_cuda_flash_attn_ext_get_alloc_size` (`fattn.cu:1178`) when native quantized sparse tile handles K/V — verify `ctx-256k` `ROCm0 compute buffer` drops **`~1,783 → ~760 MiB` (`-1,024 MiB` VRAM!!)**!
   - Verify `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT` (100% PASS!), `GGML_CUDA_GRAPH_DEBUG=1` (`0` fails), and `233K` needle recall **PASS**!
   - **Reinvest Reclaimed `~1,024 MiB` VRAM:** Benchmark `warm=0:341` (1 full GPU static warm layer, ~740 MiB!) on **`ctx-256k`**, **`ctx-160k`**, AND **`dual-2x128k`** (keeping peak VRAM strictly `< 32,200 MiB` with full 3-slot ZC!).
     - Target **`ctx-256k @ 216K` `>= 76–82+ t/s`** (`233K` needle PASS, `< 32,200 MiB` VRAM, `0` swap),
     - Target **`ctx-160k @ 157K` `>= 85–90+ t/s`** (`< 32,200 MiB` VRAM),
     - Target **`dual-2x128k` `>= 110–120+ t/s`** combined (`100%` 101K retention, `< 32,200 MiB` VRAM).
2. **P2.2 (Prefill Realloc Reduction):**
   - Eliminate unnecessary same-size `sched_graph_realloc`s during `ctx-256k` / `ctx-160k` chunked prefill; verify `216K` prefill throughput lift (`719 → 800+ t/s`).
3. Commit atomic patch(es) on `strata-disiri`.

### Step P3 (Optional, Quality-Gated) — Surgical `IQ2_S`-Only or Coldest-Tail-Only Clean `Q8_0` → Imatrix `Q2_K` Repack
1. Test `--target-types IQ2_S` (only the 20 `2.50 bpw` layers -> `2.625 bpw` clean `Q8_0` imatrix `Q2_K`, ~15 min via `tools/stream_repack_cold.py`, leaving all 28 `IQ3_XXS`/`IQ3_S`/`IQ4_XS` GSQ-RCO layers untouched!) and/or coldest-tail ranks `341..511` only.
2. Evaluate strictly against ALL promotion gates: unseen `llama-perplexity` KLD `<= +0.008` on `eval_kld_n3.txt`, `6/6` prod (`speed-64k` & `ctx-256k`), `233K` needle PASS, and clear speed gain (`>= +5 t/s` multi-slot or `>= +2 t/s` `speed-64k`). Delete experimental GGUF immediately if ANY gate fails; keep `DB33-Blend50` untouched.

### Step P4 — Full Validation Matrix, Deployment, Patch Sync, 3-Gate Verification, Report & GitHub Push
1. Run full validation matrix across ALL 6 profiles (`speed-64k`, `dual-2x64k`, `quad-4x32k`, `dual-2x128k`, `ctx-160k`, `ctx-256k` including `233K` needle + 6/6 prod).
2. Update `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service`, `/home/asens/.config/systemd/user/strata-disiri-llama.service` (`systemctl --user daemon-reload`), and `scripts/switch_disiri_model.sh`. Run live authenticated systemd smoke test (`TRACK_P_SMOKE_OK`, live VRAM `< 32,300 MiB`, RSS `<= 37.0 GiB`), then stop cleanly.
3. Tag `llama.cpp` `strata-disiri` as `strata-disiri-track-p`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, and pass:
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops` (`14/14`)
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops` (`ROCm0` + `CPU` for all touched ops)
   - **FULL 3-gate `./tools/verify_strata_disiri.sh`** (**100% bit-exact golden SHAs across ALL 3 GATES!**)
4. Write `/home/asens/Projects/STRATA/handoff_p/results/FINAL_REPORT_P.md`, update `handoff_p/state_p.json` and `README.md`.
5. Final audit: zero lingering `llama-*` processes, `disiri-llama-server.service` untouched (`inactive`), `strata-disiri-llama.service` `inactive`, `>= 25 GiB` free on `/`, zero secrets or model/imatrix binaries in `git diff --cached`; commit on `main`, create annotated tag `track-p-100tps-direct-q4-256k`, and run `git push origin main --follow-tags`.
