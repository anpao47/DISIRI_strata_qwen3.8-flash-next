# STRATA-DISIRI Track Q Handoff: `115–140+ t/s` Hybrid Prompt-Lookup + Confidence-Gated MTP, Zero-KLD Zen 5 Cold-Band Multi-Row Microkernels & Mapped Split Handoff, and Next-Wave RDNA 4 Fusions

**Date:** 2026-12-10  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3: CCD0 cores `0–7`, CCD1 cores `8–15`) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `88 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` -> `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-p-100tps-direct-q4-256k`, HEAD `d4d0093`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `683abe4`, tag `strata-disiri-track-p`, 44 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_q/state_q.json`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_q/bench_q.sh` (plus `/home/asens/Projects/STRATA/handoff_o/bench_multi_slot.py`)  
**Local Assets Ready:** `DB33-Blend50-Fused` (`55 GiB`), `IQ3_S` (`78 GiB`), `MTP-shared-IQ4_NL-exps-Fused` (`1.5 GiB`), `MTP-shared-Q8_0` (`2.6 GiB`), `profiles/qwen38_125b_db33.imatrix` (`627 MiB`), `profiles/qwen38_125b_blend50_coding_merged8k.epf1`, `tools/stream_repack_cold.py`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `handoff_p/results/p0_rocprof_summary.txt`, `handoff_p/results/FINAL_REPORT_P.md`.

---

## Executive Context & Three Connected Pillars (`Q1` + `Q2` + `Q3`)

Track P (`d4d0093` / `683abe4`, 2 atomic commits `0043–0044`) delivered:
- **`83d305e` (Patch 0043):** RDNA 4 deterministic single-launch Split-K `F32` `MMVF` (`hc_*_inject` `-224 µs/c`), `dsv4_hc_post` `cross_split <= 16`, zero-VRAM per-`n_tokens` decode output arenas (`gf_res_decode_out[8]`), direct greedy/min-heap Top-K sampling, and pure `draft-mtp` host prompt/sampler trim.
- **`683abe4` (Patch 0044):** Fixed `qwen4exp` `FILL(weights)` blocking O2.1's direct `Q4_0`/`Q8_0` `GET_ROWS -> RESHAPE -> LIGHTNING_INDEXER` fusion; added direct `block_q4_0`/`block_q8_0 -> half2` tile loaders to both `flash_attn_tile` and RDNA 4 WMMA `fattn-mma-f16` (**`-536.0 MiB`** `ROCm0 compute buffer` on `ctx-256k`: `1,783.03 -> 1,247.03 MiB`); unlocked **RDNA 4 sparse direct `Q4_0`/`Q8_0` WMMA prefill** (`+42.6%` to `+71.1%` long-context prefill); and expanded `GGML_SCHED_HOST_STAGE_HALF` to `24 MiB` for async `ub=1024/2048` staging.

Measured Track P production baselines (`683abe4`, all 3-gate `verify_strata_disiri.sh` golden SHAs 100% bit-exact, all 6 profiles `< 32,300 MiB` VRAM & `<= 37.0 GiB` RSS & `0` swap):
- **`speed-64k` (`warm=0,47,2,1`, `admax=1[2..6]+q4_0`, `cache-ram=3072`):** `94.20 / 86.20 / 91.62 t/s` (`256g`, `+4.02` @ 47K), **`91.31 avg / 108.30 peak`** greedy coding (`90.46 / 104.65` post-prod), `85.07 / 93.01` (`t=0.6`), `6/6` prod PASS (peak **`85.15 t/s`**), `32,175 MiB` VRAM, `30.74–33.75 GiB` RSS.
- **`ctx-160k` (`q8_0/q8_0`, `warm=0:341`, `dmax=4+q4_0`):** **`90.62 / 92.89 / 87.92 / 87.23 t/s`** (`+5.65` @ 157K), **`1,048.6 t/s`** 157K prefill (`+25.1%`), `32,250 MiB` VRAM, `32.75 GiB` RSS.
- **`ctx-256k` (`q4_0/q4_0`, `warm=0:288`, `dmax=4+q4_0`):** **`80.78 t/s`** @ 216K (`+14.6%`), **`1,025.3 t/s`** 216K pp (`+42.6%`), **`1,165.4 t/s`** 233K needle PASS (`+71.1%`), **`6/6` prod PASS (peak `88.47 t/s`)**, `32,140–32,176 MiB` VRAM, `33.43–33.47 GiB` RSS.
- **`dual-2x128k` (`q4_0/q4_0`, `warm=0:341`, `dmax=3+q4_0`):** **`83.97 t/s`** @ 103K reuse (`+14.4%`, `100.0%` ret.), **`1,281.4 t/s`** 103K pp (`+27.8%`), `101.38 t/s` combined, `31,999 MiB` VRAM, `33.07 GiB` RSS.
- **`dual-2x64k` (`q8_0/q8_0`, `warm=0,47,22:100`, `dmax=3`, `DRAFT_LM_HEAD_Q4=""`):** **`86.19 t/s`** @ 34K reuse (`+2.72`, `99.99%` ret.), `110.94 t/s` combined, `32,229 MiB` VRAM, `33.55 GiB` RSS.
- **`quad-4x32k` (`q8_0/q8_0`, `warm=0:256`, `dmax=2+q4_0`):** **`73.04 t/s`** @ 25K reuse (`+4.61`, `99.98%` ret.), `128.69 t/s` 4K combined, `32,124 MiB` VRAM, `34.19 GiB` RSS.

Post-Track-P profiling shows **three orthogonal levers** that together break **`115–140+ t/s`** on real coding/agentic tasks, lift **all 6 profiles** across single- and multi-slot workloads, and push `ctx-256k @ 216K` toward **`85–90 t/s`**:

1. **Workstream Q1 — Higher-Yield Speculative Decoding (Opt-In, Zero Extra VRAM, Default Off for Bit-Exact Gates):**
   - **Q1.1 — Hybrid Prompt-Lookup / N-Gram + MTP Speculation (`LLAMA_MTP_HYBRID_NGRAM=1`):**
     - `common/speculative.cpp` already implements `common_speculative_impl_ngram_simple` / `ngram_map_k` (zero VRAM, `< 50 µs` CPU lookup), and `common_speculative_impl_draft_mtp` achieves `~60–67%` acceptance on novel reasoning tokens.
     - Build a hybrid drafter (or fast prompt-lookup front-end inside `common_speculative_impl_draft_mtp::draft()`) that checks the prompt + recent generated suffix for a high-confidence n-gram match (`n >= 3..4`, exact suffix match yielding up to `dmax_hi = 8..12` tokens) **before** running the GPU `draft-mtp` loop — falling back seamlessly to `draft-mtp` whenever no prompt/suffix match exists (and keeping `ctx_dft` KV/hidden-state synchronized via `process()`!).
     - **Impact:** On code editing, refactoring, JSON/tool-calling, and RAG/long-context tasks (where verbatim identifiers, structs, and spans repeat), raises effective accepted length from `~3.2` → `5–8+` tokens/step, pushing coding/editing throughput toward **`115–140+ t/s`** with **0 MiB extra VRAM** and **0% quality loss** (exact target verification!).
     - *Note:* When `LLAMA_MTP_HYBRID_NGRAM=1` is enabled, ensure `common_speculative_needs_prompt()` returns `true` (or pass only a lightweight ring view of recent tokens without full-vector copies!).
   - **Q1.2 — Confidence-Gated Early-Stop MTP (`LLAMA_MTP_EARLY_STOP_MARGIN` / `LLAMA_MTP_EARLY_STOP_PROB`):**
     - Extend `argmax_f32` (`ggml/src/ggml-cuda/argmax.cu:8`) to optionally write an 8-byte `(int32_t top1_id, float top1_minus_top2_margin)` D2H (same single-pass reduction, `0` extra launches, `4` extra bytes D2H!).
     - Inside `common_speculative_impl_draft_mtp::draft()`, if `k >= 1` and `margin < tau`, stop drafting immediately (saving `1–4` wasted `draft-mtp` calls × `~1.0 ms` each whenever the draft is uncertain!).
     - Pairs cleanly with P1's `gf_res_decode_out[8]` per-`n_tokens` decode arenas (zero realloc on varying verify batch sizes `n in [2..7]`!).
   - **Q1.3 — Width-2 Tree Verification Prototype (Optional / Gated):**
     - Evaluate whether a tiny width-2 branch at step `k` (when `margin < tau_branch`, keeping total verify tokens `<= 8` so RDNA 4 `MMVQ`/`MMVF` stays on the fast path) raises net tokens/s over Q1.1 + Q1.2 on non-repetitive prose/reasoning (`eval_prod_suite.py` & `temp=0.6`). Keep **only** if it delivers a clear net win with `0` HIP-Graph failures and `0` VRAM bloat.

2. **Workstream Q2 — Zero-KLD Zen 5 Cold-Band Multi-Row Microkernels (`0.0000 KLD`) & Persistent Mapped/Doorbell Split Handoff (`-2 to -4 ms/c` Stall Cut):**
   - **CRITICAL ARCHITECTURE CONSTRAINT (Do NOT Break GPU Prefill DMA!):**
     - Dual-Band `*_exps_cold` tensors live in `ROCm_Host` pinned memory and are DMA'd **directly** to VRAM by `copy_be` during prefill, where HIP `MMQ` reads native GGUF `block_iq3_s` / `block_iq3_xxs` / `block_iq2_s` blocks!
     - Therefore, **NEVER overwrite `*_exps_cold` in place with a CPU-only layout** unless GPU prefill also supports it (which would duplicate `MMQ` kernels). Instead, use two **100% prefill-safe, zero-KLD (`0.0000 KLD`)** paths:
   - **Q2.1 — Zen 5 AVX-512 Multi-Row (`nr=2..4` × `ny=1..8`) Cold-Band Microkernels on Native Layout (`ggml/src/ggml-cpu/arch/x86/quants.c` + `ops.cpp`):**
     - Currently `ggml_vec_dot_iq3_s_q8_K_multi`, `ggml_vec_dot_iq3_xxs_q8_K_multi`, and `ggml_vec_dot_iq2_s_q8_K_multi` process **1 weight row** (`nr=1`) against `ny` activation columns per call, reloading `q8_K` activations `1024×` per expert and bottlenecking on serial LUT/bit-unpack dependency chains.
     - Add **2-row / 4-row simultaneous (`nr=2, 4`) AVX-512-VBMI/VNNI microkernels** for `IQ3_S`, `IQ3_XXS`, and `IQ2_S` (sharing `y` `q8_K` vector loads across 2–4 output rows, interleaving independent LUT/unpack instructions across rows to hide Zen 5 execution latency, and adding tuned `_mm_prefetch` lookahead for `74.7 GB/s` EXPO I DDR5).
     - **Target:** Cut CPU `cold_out` (`4.81 ms/c` on `speed-64k`, even larger on `dual-2x64k` / `quad-4x32k`) by **`15–25%`** (`-0.8 to -1.5 ms/c` on `speed-64k`, **`+8–15 t/s`** on `dual-2x64k` & `quad-4x32k`) with **100% bit-exact Gate 1–3 golden SHAs**!
   - **Q2.2 — Optional Budget-Capped Shadow Repack for Hottest Cold Experts (Strictly `<= 1.5 GiB` Extra RAM, `RSS <= 36.5 GiB`):**
     - Only if Q2.1 still leaves `cold_out` compute-bound (not DDR5 bandwidth-bound): benchmark a small load-time CPU-only shadow repack (`LLAMA_COLD_SHADOW_REPACK_MIB=1024`) for the top-`K` coldest-band experts (e.g. ranks `171..210`, covering ~25–30% of cold hits in ~1 GiB RAM) into an AVX-512-interleaved `IQ3_S`/`IQ3_XXS`/`IQ2_S` tile layout while leaving `ROCm_Host` untouched for GPU prefill. Keep **only** if it yields `>= +2 t/s` `speed-64k` or `>= +5 t/s` `quad-4x32k` with `0.0000 KLD` and `RSS <= 37.0 GiB`.
   - **Q2.3 — Persistent Mapped-Memory / Low-Overhead Split Handoff (`ggml/src/ggml-backend.cpp`):**
     - `p0_rocprof_summary.txt` exposed `~94` `__amd_rocclr_copyBuffer` ops/cycle totaling **`~3.4 ms/c`** (`2.28 ms` big gaps + `1.09 ms` small gaps) across the 44 non-warm Dual-Band splits (`cold_ids` / `cold_in` D2H and `cold_out` H2D).
     - Audit `ggml_backend_sched_compute_splits` (`ggml-backend.cpp:2449`) and `ggml-cuda.cu` tensor copy path:
       - Eliminate unnecessary stream/event stalls on tiny (`<= 64 KB`) `cold_ids` / `cold_in` / `cold_out` staging transfers by using zero-copy mapped pinned host pointers (`hipHostAllocMapped` / `hipHostGetDevicePointer`) or coalescing contiguous D2H/H2D split transfers where safe.
       - Verify zero regressions on `GGML_CUDA_GRAPH_DEBUG=1` (`0` fails) and `verify_strata_disiri.sh` (100% bit-exact!).

3. **Workstream Q3 — Next-Wave RDNA 4 Kernel Fusions (`-250 to -350` Dispatches/c) & `ctx-256k` → `85–90 t/s`:**
   - **Q3.1 — Single-Launch QSA `top_k_radix_histogram + top_k_radix_select` Fusion (`ggml/src/ggml-cuda/top-k.cu`):**
     - At `216K` context (`p0_rocprof_summary.txt`), `top_k_radix_histogram` (`48/c`, `263 µs` act+gap) + `top_k_radix_select` (`48/c`, `630 µs` act+gap) run `96` sequential launches/cycle (`~893 µs/c`!).
     - Fuse each radix pass (or small-`n` / single-block fast path) or fuse histogram+select via persistent shared-memory multi-pass radix select (`4` passes inside **1** kernel launch per row instead of `8` launches!) — cutting **`84` launches/cycle** and **`~500–650 µs/c`** on `ctx-256k` & `ctx-160k`!
   - **Q3.2 — GDN Pre-Step & Residual Micro-Op Fusions (`ggml/src/ggml-cuda/fusion.cu`, `ssm-conv.cu`, `gated_delta_net.cu`):**
     - Attack the top remaining `<35 µs` gap contributors from `p0_rocprof_summary.txt`:
       - GDN `36×/c` chain: `k_get_rows_multi_copy` (`175 µs`) + `ssm_conv_state_f32` (`263 µs`) + `rms_norm_mul_rope` (`207 µs`) + `rms_norm_mul_sigmoid` (`183 µs`). Fuse adjacent GDN elementwise ops (`rms_norm_mul_rope + l2_norm` or `ssm_conv_state` epilogue) without increasing VGPR pressure.
       - Remaining `quantize_q8_1` (`59×/c`, `275 µs`) and `k_bin_bcast(add)` (`46×/c`, `212 µs`): seed `q8_1_cache` in remaining producers and fold `ADD` into preceding kernels where safe (`-80 to -120` dispatches/c).
       - `dsv4_hc_pre` (`109×/c`, `566 µs`) + `scale_silu_f32` (`110×/c`, `494 µs`): audit fusion opportunities while strictly preserving clean `has_fusion=false` VGPR footprint in `mmvq.cu`!
   - **Q3.3 — Adaptive MTP (`admax=1[2..6]`) on `ctx-160k` & `ctx-256k`:**
     - With P1's `gf_res_decode_out[8]` zero-realloc decode arenas and P2's `-536 MiB` VRAM headroom + direct `Q4_0`/`Q8_0` sparse FA, benchmark `LLAMA_MTP_ADAPTIVE_DMAX=1` (`2..6`) on `ctx-160k` and `ctx-256k` (`< 32,300 MiB` VRAM, `233K` needle PASS, `6/6` prod PASS) to push long-context steady-state decode toward **`85–90+ t/s` @ `216K`** and **`90–95+ t/s` @ `157K`**!

---

## Pre-Audited Code Anchors (`llama.cpp` HEAD `683abe4`)

### Environment & Build Reminders
- **CMake:** Always prefix `PATH="/home/asens/Projects/STRATA/.venv/bin:$PATH"` before `cmake --build /home/asens/Projects/STRATA/build-hip --target ... -j32`.
- **ROCm0 Exclusivity:** Always pass `HIP_VISIBLE_DEVICES=0` / `--device ROCm0` (never touch `ROCm1` gfx1036 iGPU).
- **Disk Budget (`88 GiB` free on `/`):** Original `DB33-Blend50-Fused` (`55 GiB`) and `IQ3_S` (`78 GiB`) MUST NEVER be modified or deleted. Always maintain `>= 25 GiB` free on `/`.
- **Safety for `pkill`:** Always use `pkill -x llama-server` (never `pkill -f` matching the current shell).
- **Production `eval_prod_suite.py` Flags:** Always launch `llama-server` with `--jinja --reasoning-format deepseek --reasoning-budget 512`.

### Verified Line Anchors (`llama.cpp` `683abe4`)
- **Q1 (Hybrid Prompt-Lookup + Confidence Early-Stop / Tree-2 MTP):**
  - `common/speculative.cpp:1956, 2284` (`common_speculative_impl_draft_mtp`, `draft()`)
  - `common/speculative.cpp:2508–2600` (`common_speculative_impl_ngram_simple`, `common_speculative_impl_ngram_map_k`)
  - `ggml/src/ggml-cuda/argmax.cu:8–93` (`argmax_f32`) + `src/models/qwen4exp.cpp:838` (`LLAMA_MTP_GPU_ARGMAX`)
  - `tools/server/server-context.cpp:647–720, 4031, 4060, 5151` (`adaptive_mtp_dmax_*`, `common_speculative_needs_prompt`, `common_speculative_draft`)
- **Q2 (Zero-KLD Zen 5 Cold-Band Multi-Row Microkernels & Mapped Split Handoff):**
  - `ggml/src/ggml-cpu/arch/x86/quants.c:4494–4730` (`ggml_vec_dot_iq3_s_q8_K_multi`, `ggml_vec_dot_iq3_xxs_q8_K_multi`, `ggml_vec_dot_iq2_s_q8_K_multi`)
  - `ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_mul_mat_id` multi-row / multi-column dispatch)
  - `ggml/src/ggml-cpu/repack.cpp:3541–3980` (reference `repack_*` patterns if testing optional budget-capped shadow repack)
  - `ggml/src/ggml-backend.cpp:1298, 2305–2340, 2449–2595` (`GGML_SCHED_HOST_STAGE_HALF`, `ggml_backend_sched_compute_splits`, `prof_nonweight_copy_us`)
- **Q3 (Next-Wave RDNA 4 Fusions & `ctx-256k` Polish):**
  - `ggml/src/ggml-cuda/top-k.cu:107–325` (`top_k_radix_histogram`, `top_k_radix_select`)
  - `ggml/src/ggml-cuda/fusion.cu:359, 1149–1175, 2270–2450` (`rms_norm_mul_rope`, `ssm_conv_state`, `q8_1_cache` producers, `k_bin_bcast`)
  - `src/models/qwen4exp.cpp:992, 1207, 1344` (`build_qsa_sel`, GDN `ggml_ssm_conv` / `ggml_gated_delta_net`)

---

## Strict Guardrails

1. **GPU Exclusivity:** Use `--device ROCm0` / `HIP_VISIBLE_DEVICES=0` exclusively (never touch `ROCm1` gfx1036 iGPU).
2. **Untouched Legacy Service:** **NEVER** modify, stop, disable, or restart `disiri-llama-server.service` (legacy 35B Vulkan).
3. **Zero Lingering Processes:** Stop every temporary `llama-*` process between steps and before finishing; stop `strata-disiri-llama.service` after live smoke tests.
4. **Production Ceilings:**
   - **Host RSS `<= 37.0 GiB`** (zero swap growth).
   - **Peak VRAM `< 32,300 MiB`** on ALL 6 production profiles (`speed-64k`, `dual-2x64k`, `quad-4x32k`, `dual-2x128k`, `ctx-160k`, AND `ctx-256k` @ `233K` needle depth!).
   - **`>= 25 GiB` free on `/`** at all times (`88 GiB` free at start). Never modify or delete `DB33-Blend50-Fused` or `IQ3_S`.
   - **Zero Quality Regression (`0.0000 KLD`):** Do NOT degrade model quantization; every Q1 speculative change must preserve exact target-model distribution (`6/6` `eval_prod_suite.py` + `233K` needle PASS), and every Q2/Q3 kernel change must pass unit tests + bit-exact regression gates.
5. **Correctness & Parity Gate:**
   - Every C++ engine change MUST pass `test-backend-ops` (`ROCm0` + `CPU` for all touched ops, including `MUL_MAT_ID` CPU, `TOP_K`, `MUL_MAT`, and `4,516/4,516` `FLASH_ATTN_EXT`), `HIP_VISIBLE_DEVICES=0 build-hip/bin/test-moe-cache-ops` (`14/14`), `GGML_CUDA_GRAPH_DEBUG=1` (`0` HIP-Graph failures), and **FULL 3-gate `tools/verify_strata_disiri.sh`** (**100% bit-exact `Q8_0` MTP golden SHAs**: Gate 1 `8d317a45e9a3dc94/ee74d132da05bfc0`, Gate 2 `4c7b066d18d2bcac/f89727d27fbd9e72`, Gate 3 `96602c52ea0bdc2e/ed16f9891ef8a678`!).
6. **Git & Secret Hygiene:** Commit atomic C++ patches on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-q`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, verify zero secrets and zero `.gguf`/`.imatrix`/`.bin` binaries in `git diff --cached` (never print or commit `/home/asens/.config/disiri-llama/api.key`), and push `main` + tag `track-q-...` to `origin`.

---

## Ordered Execution Plan (`Q0 -> Q1 -> Q2 -> Q3 -> Q4`)

### Step Q0 — Clean Host Sanity, Track P Quick Gate & Fresh Post-Track-P `rocprofv3` Traces
1. Confirm clean host (`pgrep -a llama` empty, both systemd services `inactive`, `>= 85 GiB` free on `/`), verify `verify_strata_disiri.sh --quick` passes on `683abe4`.
2. Capture fresh **post-Track-P `rocprofv3 --kernel-trace` + `GGML_SCHED_PROFILE=1`** on `683abe4` for:
   - `speed-64k` (`warm=0,47,2,1`, `dmax=4` & `admax=1[2..6]`),
   - `ctx-256k @ 216K` (`warm=0:288`, `dmax=4`, `q4_0/q4_0`) — confirm post-P2 top-30 kernels (`top_k_radix_*`, `flash_attn_tile<Q4_0>`, `lightning_indexer_kernel_vec_mb`, `copyBuffer`, `moe_weighted_reduction`, GDN ops).
3. Save summary to `handoff_q/results/q0_rocprof_summary.txt`.

### Step Q1 — Higher-Yield Speculative Decoding (Hybrid Prompt-Lookup + Confidence-Early-Stop / Tree-2 MTP)
1. **Q1.1 (Hybrid Prompt-Lookup / Suffix-Tree + MTP):**
   - Implement opt-in `LLAMA_MTP_HYBRID_NGRAM=1` (with configurable min match `n=3..4` and max draft `8..12`) in `common/speculative.cpp` + `server-context.cpp` (zero full-prompt copies, `ctx_dft` KV/hidden-state kept 100% synced, default off for bit-exact gates).
   - Benchmark on real coding/editing/refactoring prompts, `eval_prod_suite.py` (`6/6`), `speed-64k`, and `ctx-256k` (`216K` + `233K` needle) — verify exact greedy output parity on non-sampling tasks and measure coding/editing speedup (target **`115–140+ t/s`** on code editing / refactoring and **`+10–25%`** on coding avg!).
2. **Q1.2 (Confidence-Gated Early-Stop MTP):**
   - Extend `argmax_f32` (`argmax.cu`) to optionally return 8-byte `(int32_t id, float margin)` D2H; wire `LLAMA_MTP_EARLY_STOP_MARGIN` into `common_speculative_impl_draft_mtp::draft()`.
   - Calibrate margin threshold on greedy + `temp=0.6` coding + `6/6` `eval_prod_suite.py`; keep enabled by default in `speed-64k` only if it improves BOTH coding & `eval_prod_suite.py` with `0` graph fails.
3. **Q1.3 (Optional Width-2 Tree Verification):**
   - Evaluate a lightweight 2-branch verify tree (`<= 8` nodes) on low-confidence draft steps; promote only if net win on `eval_prod_suite.py` & `temp=0.6` coding with zero VRAM / HIP-Graph regressions.
4. Verify `test-backend-ops`, `GGML_CUDA_GRAPH_DEBUG=1` (`0` fails), and `verify_strata_disiri.sh --quick` (100% bit-exact). Commit atomic patch on `strata-disiri`.

### Step Q2 — Zero-KLD Zen 5 Cold-Band Multi-Row Microkernels & Mapped Split Handoff
1. **Q2.1 (Zen 5 AVX-512 Multi-Row `nr=2..4` × `ny=1..8` Cold Microkernels — `0.0000 KLD`):**
   - Add 2-row/4-row simultaneous AVX-512-VBMI/VNNI microkernels for `IQ3_S`, `IQ3_XXS`, and `IQ2_S` in `ggml/src/ggml-cpu/arch/x86/quants.c` + dispatch in `ggml/src/ggml-cpu/ops.cpp`, keeping native GGUF layout 100% untouched (zero GPU prefill impact, zero extra RAM, `0.0000 KLD`).
   - Run `test-backend-ops -b CPU -o MUL_MAT_ID` (100% PASS) and microbenchmark `cold_out` (`GGML_SCHED_PROFILE=1` `cpu_compute` + `rocprofv3` `moe_weighted_reduction` `BGap_us`) on `speed-64k`, `dual-2x64k`, and `quad-4x32k`.
2. **Q2.2 (Optional Budget-Capped Shadow Repack `<= 1.5 GiB`):**
   - Only if Q2.1 remains compute-bound on Zen 5: evaluate a strictly RAM-capped (`<= 1.5 GiB`) shadow repack for top cold experts, promoting only if `>= +2 t/s` `speed-64k` or `>= +5 t/s` `quad-4x32k` with `RSS <= 37.0 GiB` and `0.0000 KLD`.
3. **Q2.3 (Mapped Pinned / Low-Overhead Split Handoff):**
   - Attack the `~3.4 ms/c` (`94/c`) `__amd_rocclr_copyBuffer` overhead in `ggml-backend.cpp` / `ggml-cuda.cu` via mapped pinned staging pointers or coalesced D2H/H2D split transfers, verifying `GGML_CUDA_GRAPH_DEBUG=1` (`0` fails) and `verify_strata_disiri.sh --quick` (100% bit-exact).
4. Commit atomic patch(es) on `strata-disiri`.

### Step Q3 — Next-Wave RDNA 4 Fusions & `ctx-256k` → `85–90 t/s`
1. **Q3.1 (Single-Launch QSA Radix Top-K Fusion):**
   - Fuse `top_k_radix_histogram + top_k_radix_select` (`top-k.cu`) into a single multi-pass shared-memory kernel per row (`-84` launches/c at `216K`!), verifying `test-backend-ops -b ROCm0 -o TOP_K` (100% PASS) and `233K` needle PASS.
2. **Q3.2 (GDN Pre-Step + Remaining `quantize_q8_1` / `k_bin_bcast(add)` Fusions):**
   - Fuse top remaining `<35 µs` gap kernels ranked by `q0_rocprof_summary.txt` (GDN chain, remaining `quantize_q8_1`, `k_bin_bcast(add)`), keeping `mmvq.cu` `has_fusion=false` VGPRs lean.
3. **Q3.3 (Long-Context Adaptive MTP Evaluation):**
   - Benchmark `admax=1[2..6]` on `ctx-160k` & `ctx-256k` (strictly `< 32,300 MiB` VRAM, `233K` needle PASS, `6/6` prod PASS); promote to `launch_strata_disiri.sh` if it strictly improves decode while maintaining all ceilings.
4. Commit atomic patch(es) on `strata-disiri`.

### Step Q4 — Full 6-Profile Validation Matrix, Deployment, Patch Sync, 3-Gate Verification, Report & GitHub Push
1. Run full validation matrix across ALL 6 profiles (`speed-64k`, `ctx-160k`, `ctx-256k` incl. `233K` needle + `6/6` prod, `dual-2x128k`, `dual-2x64k`, `quad-4x32k`), plus dedicated code-editing / refactoring hybrid-MTP benchmark.
2. Update `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service`, `/home/asens/.config/systemd/user/strata-disiri-llama.service` (`systemctl --user daemon-reload`), and `scripts/switch_disiri_model.sh`. Run live authenticated systemd smoke test (`TRACK_Q_SMOKE_OK`, live VRAM `< 32,300 MiB`, RSS `<= 37.0 GiB`), then stop cleanly.
3. Tag `llama.cpp` `strata-disiri` as `strata-disiri-track-q`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, and pass:
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops` (`14/14`)
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops` (`ROCm0` + `CPU` for all touched ops, including `MUL_MAT_ID` CPU, `TOP_K`, `MUL_MAT`, `4,516/4,516` `FLASH_ATTN_EXT`)
   - **FULL 3-gate `./tools/verify_strata_disiri.sh`** (**100% bit-exact golden SHAs across ALL 3 GATES!**)
4. Write `/home/asens/Projects/STRATA/handoff_q/results/FINAL_REPORT_Q.md`, update `handoff_q/state_q.json` and `README.md`.
5. Final audit: zero lingering `llama-*` processes, `disiri-llama-server.service` untouched (`inactive`), `strata-disiri-llama.service` `inactive`, `>= 25 GiB` free on `/`, zero secrets or `.gguf`/`.imatrix`/`.bin` binaries in `git diff --cached`; commit on `main`, create annotated tag `track-q-115tps-hybrid-mtp-zen5`, and run `git push origin main --follow-tags`.
