# STRATA-DISIRI Track O Handoff: Breaking `100+ t/s` Single-User Decode (`speed-64k`), `80+ t/s` at `216K` & `140–160+ t/s` Multi-Agent Concurrency (`quad-4x32k` / `dual-2x128k`), and Non-Double-Quantized Imatrix Cold-Band Repack

**Date:** 2026-12-10  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3: CCD0 cores `0–7`, CCD1 cores `8–15`) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `89 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` -> `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-n-100tps-256k-mtp`, HEAD `f743811`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `99c2fb6`, tag `strata-disiri-track-n`, 38 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_o/state_o.json`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_o/bench_o.sh`  
**Local Assets Ready:** `DB33-Blend50` (`55 GiB`), `IQ3_S` (`78 GiB`), `MTP-shared-IQ4_NL-exps-Fused` (`1.5 GiB`), `MTP-shared-Q8_0` (`2.6 GiB`), pre-calibrated Dual-Band imatrix `/home/asens/Projects/STRATA/profiles/qwen38_125b_db33.imatrix` (`627 MiB`, 90–99.4% cold-band expert coverage), `profiles/qwen38_125b_blend50_coding_merged8k.epf1`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `handoff_n/results/n0_rocprof_summary.txt`, `handoff_n/results/FINAL_REPORT_N.md`.  
**Storage / Network Note for Workstream O3:** Workstreams **O0, O1, O2, and O4 require zero downloads** (100% local). Workstream **O3** (clean non-double-quantized BF16/`Q8_0` → imatrix `Q2_K`/`IQ2_S` cold-band repack) requires streaming high-precision source shards (only `DB33-Blend50` and `IQ3_S` are currently on disk, with `89 GiB` free on `/`) — see `O3` for the strict shard-streaming (`< 12 GiB` peak temp) protocol and offline fallback.

---

## Executive Context & Three Connected Workstreams (`O1`–`O3`)

Track N (`f743811` / `99c2fb6`, 4 atomic commits `0035–0038`) delivered:
- **`a962ea2` (Patch 0035):** Opt-in zero-VRAM MTP draft KV sink+window attention (`LLAMA_MTP_DRAFT_KV_WINDOW=4096`, `LLAMA_MTP_DRAFT_KV_SINKS=256`, `build_nextn` only, `n_stream==1` guarded) + 2-pass multi-CU (`N_SPLITS=16`) `uint4` sparse mask compaction + RDNA `BEST_FATTN_KERNEL_VEC` unlock for `kv_rows` — cutting `ctx-256k @ 216K` MTP `dur(g)` **6.39×** (`2,864.7 → 448.2 ms`), jumping `216K` decode **`+71.8%` (`38.90 → 66.84 t/s`)** and `157K` decode **`+15.8%` (`67.61 → 78.30 t/s`)** with `0 MiB` extra VRAM.
- **`682bf6c` (Patch 0036):** 7 bit-exact RDNA 4 fusions (`dsv4_hc_post+rms_norm_mul` `-98`/c, GDN `rms_norm_mul_sigmoid` `-36`/c, `mmvq` `sigmoid_bcast0` epilogue `-53`/c, `topk_moe_cuda` Dual-Band `CONT+GET_ROWS` `-96`/c, cross-split `q8_1_cache` slot 7 `-44`/c, hoisted `shared_gate_pre` `mmvf_pair` `-48`/c, zero-copy strided QSA `gate` `-16`/c) — removing **`393.7` GPU dispatches/cycle (`2,514.6 → 2,120.9`, `-15.7%`)** and pulling median `speed-64k` cycle wall time below `40 ms` (`41.54 → 39.86 ms`).
- **`5dccd96` & `99c2fb6` (Patches 0037–0038):** Zen 5 AVX-512-VNNI multi-column `ggml_vec_dot_q2_K_q8_K_multi` (`ny=2..8`, **`2.00–3.76 TFLOPS`**, `2.22×–3.91×` faster than `IQ3_XXS`, `1526/1526` `MUL_MAT_ID` + `56/56` `MUL_MAT` PASS) + Dual-Band `-1` sentinel handling in `llama-imatrix`.

Measured Track N production baselines (`99c2fb6`, all 3-gate `verify_strata_disiri.sh` golden SHAs 100% bit-exact):
- **`speed-64k` (`0:341,47:341,2:341,1:341`, `dmax=4 + q4_0 lm_head`, `dwin=4096`, `gargmax=1`, 3-slot ZC, `--cache-ram 3072`):**
  - `eval_prod_suite.py` (6/6 PASS): **`80.91 t/s` avg / `83.58 t/s` peak**; 3-prompt raw coding: **`86.51 t/s` avg / `98.71 t/s` peak**.
  - Synth (`962 / 7722 / 46757`): `512g = 91.74 / 87.17 / 85.16 t/s` (peak `92.04`), `256g = 93.36 / 87.85 / 90.42 t/s`, `pp = 1,345 / 1,643 / 1,347 t/s`, **`32,163 MiB` Peak VRAM**, **`32.72 GiB` Peak RSS** (with 3G `--cache-ram`, `1.71–1.80 s` warm TTFT, `0` swap), `0` HIP-Graph failures.
- **`dual-2x64k` (`0:341,47:341,22:100`, `dmax=3`, `-ctkd q8_0 -ctvd q8_0`, `spread`, `gargmax=1`, 3-slot ZC):**
  - Combined 2-slot decode: **`114.63 t/s` (`512g`, `67.16` agg wall) / `113.72 t/s` (`256g`)**, fresh 1-slot **`84.75 / 89.28 t/s`**, `33,645/33,649` (`99.99%`) parked retention at **`79.40–80.26 t/s`**, **`32,228 MiB` VRAM**, **`33.45 GiB` RSS**.
- **`ctx-160k` (`q8_0/q8_0`, `dmax=4 + q4_0`, `dwin=4096`, `gargmax=1`, 3-slot ZC, `31,526 MiB` VRAM, `33.35 GiB` RSS):** `pp = 1,327 / 1,373 / 1,215 / 840 t/s`, **`tg = 96.40 / 86.58 / 84.58 / 78.30 t/s`** @ `157K`.
- **`ctx-256k` (`q4_0/q4_0`, `dmax=3 + q4_0`, `dwin=4096`, `gargmax=1`, 3-slot ZC, `32,066–32,106 MiB` VRAM, `33.37 GiB` RSS):** `6/6` prod (**`70.35 t/s` avg / `73.57` peak**), `216K` **`66.84 t/s`** (`dur(g)=448.2 ms`), **`233,337`-tok needle PASS** (`682.1 pp`, `32,106 MiB`, `0` swap).

Track N's post-N2 `rocprofv3` breakdown (`39.86 ms/cycle` on `speed-64k`, `~45 ms/cycle` on `ctx-256k @ 216K`) exposes **three clear high-ROI tracks** for Track O:
1. **Workstream O1 — Breaking `100+ t/s` Single-User `speed-64k` (Coding Peak `> 105 t/s`, Coding Avg `92–100+ t/s`, Synth `96–100+ t/s`):**
   - **O1.1 — Adaptive MTP `draft_max` (`0 MiB` VRAM, 100% lossless target distribution):** Static `dmax=4` leaves massive throughput on the table on high-confidence code/JSON/boilerplate (where coding prompt 3 already accepts `240/272 = 88.2%`, and `dmax=5..6` amortizes the `39.86 ms` target verify pass over `5–6` tokens!) while wasting draft steps on low-acceptance reasoning turns (`dmax=2..3`).
   - **O1.2 — RDNA 4 `gfx1201` `MMVQ` (`Q6_K`, `Q8_0`) / `MMVQ_MOE` Micro-Kernel Tuning & Sibling Projection Fusion:** `mul_mat_vec_q<Q6_K>` (`4.54 ms`), `mul_mat_vec_q<Q8_0>` (`3.37 ms`), and `mul_mat_vec_q_moe` (`~6.9 ms`) represent **`~15 ms` (~60% of GPU active time)**, alongside **`7.66 ms` of `<35 µs` launch gaps** (`2,121` dispatches/cycle: `286` `Q8_0` MMVQ + `192` `F32` MMVF + `109` `dsv4_hc_pre` + `110` `scale_silu` + `109` `unary_gated_op` + `36` `ssm_conv_state`).
   - **O1.3 — Shrinking the Remaining `~7.4 ms/cycle` CPU `cold_out` Stall:** Overlap router `ids` DtoH earlier in each MoE split, keep `dsv4_hc_post` / shared-expert work inside the CPU overlap window, and utilize the remaining **`~460 MiB` VRAM headroom** (`32,163 → ~32,260 MiB` ceiling) for fine-grained partial static warm on the next-hottest cold layers beyond `{0, 47, 2, 1}` (driven by fresh post-Track-N per-layer stall profile!).
2. **Workstream O2 — `80+ t/s` @ `216K` Long Context & `140–160+ t/s` Multi-Agent Concurrency (`quad-4x32k` + `dual-2x128k`):**
   - **O2.1 — Fused `Q4_0` Row-Sparse Dequant Inside `flash_attn_tile` & Indexer/Top-K Tuning:** Now that MTP draft attention is `6.39×` faster, the remaining `216K`-specific GPU hotspots in `n0_rocprof_summary.txt` are `k_get_rows<dequantize_q4_0>` (`1.33 ms/c`), `flash_attn_tile` (`1.08 ms/c`), `lightning_indexer_kernel_vec` (`0.85 ms/c`), and `top_k_radix_select` (`0.78 ms/c`) — **`4.04 ms/c` directly attackable** by fusing `Q4_0` row-sparse dequant into `flash_attn_tile` (cutting both latency and FP16 scratch VRAM!) and tuning `lightning_indexer` / `top_k_radix_select` for RDNA 4 wave32.
   - **O2.2 — Multi-Agent `quad-4x32k` (`140–160+ t/s` aggregate) & `dual-2x128k` (`2×128K` long-context concurrent) Profiles:** Track M unlocked RDNA 4 `n=9..16` `mul_mat_vec_q_moe` and Track J/N added Zen 5 AVX-512 `ny=2..8` cold-band kernels, but we have only tested up to `PARALLEL=2` (`114.6 t/s`). Adding validated `quad-4x32k` (`4×32K` dedicated slots, `q8_0/q8_0` or `q4_0/q4_0` KV) and `dual-2x128k` (`2×128K` dedicated slots, `q4_0/q4_0` KV, `dwin=4096` guard check for `n_stream==2`!) unlocks true parallel multi-agent serving on a single 32 GiB R9700.
3. **Workstream O3 — Quality-Preserving Non-Double-Quantized Cold-Band Repack (Clean `BF16` / `Q8_0` → Imatrix `Q2_K` / `IQ2_S`):**
   - Track N3 proved two crucial facts: (a) Zen 5 AVX-512-VNNI `Q2_K` runs at **`2.00–3.76 TFLOPS`** (`2.22×–3.91×` faster than `IQ3_XXS`), and (b) re-quantizing *already-quantized* `IQ3_XXS`/`IQ2_S` weights caused double-quantization loss (`Mean KLD = +0.02603 > +0.008`).
   - Using our **already-calibrated `/home/asens/Projects/STRATA/profiles/qwen38_125b_db33.imatrix`** (`627 MiB`), build a shard-streaming repack tool (`tools/stream_repack_cold.py`) that streams clean `BF16` or `Q8_0` source tensors one shard at a time (`< 12 GiB` peak temp disk, keeping `>= 25 GiB` free on `/`) to quantize cold-band experts directly from unquantized/high-precision weights (avoiding double quantization!), and optionally evaluates upgrading hot-band experts (`IQ4_XS → Q4_K_M`/`Q5_K_S`) or shrinking cold RAM (`-4 to -6 GiB` RSS). Strictly quality- and speed-gated; original `DB33-Blend50` stays 100% untouched.

Track O executes cleanly across `O0 → O1 → O2 → O3 → O4`, keeping **only** verified net wins that pass all unit, HIP-Graph, quality, and 3-gate bit-exact regression checks.

---

## Pre-Audited Files, Line Numbers & Technical Mechanics

### Environment & Build Reminders
- **CMake:** Always prefix `PATH="/home/asens/Projects/STRATA/.venv/bin:$PATH"` before `cmake --build /home/asens/Projects/STRATA/build-hip --target ... -j32`.
- **ROCm0 Exclusivity:** Always pass `HIP_VISIBLE_DEVICES=0` / `--device ROCm0` (never touch `ROCm1` gfx1036 iGPU).
- **Disk Budget (`89 GiB` free on `/`):** Original `DB33-Blend50` (`55 GiB`) and `IQ3_S` (`78 GiB`) MUST NEVER be deleted (required for Gate 1–3 bit-exact golden SHAs!). Never let `/` drop below `25 GiB` free; delete any rejected experimental GGUF immediately.
- **Safety for `pkill`:** Never run `pkill -f` matching the current bash command string; always use `pkill -x llama-server` or `grep -E "[l]lama-server"`.

---

### Workstream 1 (`O1`) — Breaking `100+ t/s` Single-User `speed-64k`

#### O1.1 — Adaptive MTP `draft_max` (0 MiB VRAM, 100% Lossless Target Distribution)
- **Pre-audited code targets:**
  - `common/speculative.cpp:1955` (`struct common_speculative_impl_draft_mtp`) — inspect `draft()`, `accept()`, and GPU argmax path (`LLAMA_MTP_GPU_ARGMAX=1`).
  - `tools/server/server-context.cpp:609, 3872-3910` (`slot.get_n_draft_max()`, `common_speculative_draft(...)`, slot-level accept/draft stats).
  - Reference prior art on this host (for ideas only, do NOT blindly copy Vulkan code): `/home/asens/Projects/Qwen4_35B_A3B Optimization/patches/0005-opt6-r9700-Phase-2-Qwen3.8-Adaptive-MTP-v4-DVM2-nest.patch`.
- **Design & key invariants:**
  - Add opt-in env vars (default `0` = off, so `verify_strata_disiri.sh` Gate 1–3 golden SHAs stay 100% bit-exact!):
    - `LLAMA_MTP_ADAPTIVE_DMAX=1` (default `0`)
    - `LLAMA_MTP_DMAX_MIN=2`, `LLAMA_MTP_DMAX_MAX=6` (clamped by `--spec-draft-n-max`, so pass `--spec-draft-n-max 6` when adaptive is enabled — **CRITICAL**: verify `n=7` (`1 + 6`) works cleanly with RDNA 4 `MMVQ`/`MMVF`/`MMVQ_MOE` AND Zen 5 `ny=2..8` AND HIP-Graph capture with **0 graph failures** and **0 VRAM regression**!).
  - **HIP-Graph hygiene warning:** Every distinct `n_tokens = 1 + cur_dmax` captures its own HIP Graph! Limit the adaptive discrete set to **2 or 3 discrete sizes** (e.g., `{2, 4, 6}` or `{3, 5}` with hysteresis/EMA on accepted ratio `ema_acc`, requiring `>= 3` consecutive steps before switching) so HIP-Graph pool stays tiny (`~2–3` graphs instead of `6`!) and VRAM stays strictly `< 32,300 MiB`!
  - **Optional early-stop confidence gate:** When `LLAMA_MTP_GPU_ARGMAX=1`, `argmax_f32` already computes the winning logit; optionally export `(argmax_id, top1_margin_or_prob)` in 8 bytes D2H to stop drafting early if confidence drops below threshold, OR keep purely EMA-based (`ema_acc >= 0.78 → dmax=6`, `0.45..0.78 → dmax=4`, `< 0.45 → dmax=2`) so `argmax_f32` stays 4 B D2H!
  - **Benchmark target:** Measure both greedy (`eval_prod_suite.py` 6/6, 3-prompt raw coding eval, `speed-64k` synth) AND non-greedy (`temp=0.6`, `top_p=0.95`) coding prompts to verify real-world win without hurting low-acceptance reasoning tasks!

#### O1.2 — RDNA 4 `gfx1201` `MMVQ` / `MMVQ_MOE` Tuning & Sibling Projection Fusions
- **Pre-audited code targets:**
  - `ggml/src/ggml-cuda/mmvq.cu:274, 565, 685, 768, 1023-1028` (`get_mmvq_mmid_max_batch_rdna4`, `calc_rows_per_block`, `mul_mat_vec_q_moe`, `mul_mat_vec_q_cuda`).
  - `ggml/src/ggml-cuda/mmvf.cu` (`mul_mat_vec_f_pair_kernel`, `mul_mat_vec_f`).
  - `src/models/qwen4exp.cpp:552-554, 1189, 1267, 1401-1450` (`build_layer_attn`, `build_layer_attn_linear`, `build_layer_ffn`).
  - `ggml/src/ggml-cuda/fusion.cu` & `ggml/src/ggml-cuda/ggml-cuda.cu`.
- **Concrete targets ranked by fresh post-Track-N `o0_rocprof_summary.txt`:**
  1. **`MMVQ` `Q6_K` (`119`/c, `4.54 ms`) & `Q8_0` (`286`/c, `3.37 ms`) + `MMVQ_MOE` (`~6.9 ms`) on `gfx1201`:**
     - Microbenchmark standalone `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`, `Q5_K` at exact `qwen4exp` decode shapes (`n = 4, 5, 7` and `n = 8, 10, 12` for `dual`/`quad`) with `test-backend-ops perf` / `rocprofv3`.
     - Audit `nwarps` (`1` vs `2` vs `4`), `rows_per_block` (`1` vs `2` vs `4`), `__launch_bounds__` occupancy on RDNA 4 wave32 (`64` CUs, `256` VGPRs/SIMD), and `v_dot4_i32_i8` / `Q8_1` reload pressure. Remember Track I's lesson: preserve **100% bit-exact K-reduction parity** (`verify_strata_disiri.sh` Gates 1–3)!
  2. **Sibling `Q8_0`/`Q6_K` `MMVQ` & `F32` `MMVF` pair fusions (cutting `286` `Q8_0` + `192` `F32` launches/cycle):**
     - Audit `qwen4exp.cpp` `build_layer_attn_linear` (36 GDN layers: `wqkv` / `wqkv_gate` / `ssm_alpha` / `ssm_beta` / `ssm_ba`) and `build_layer_attn` (12 QSA layers: `wq_a` + `wkv_a`, `wk` + `wv`, `wq_b` + `indexer`) for sibling projections sharing the exact same `src1` (and already-seeded `q8_1_cache`!).
     - Pairing sibling `Q8_0`/`Q6_K` `MMVQ` (or fusing `dsv4_hc_pre + rms_norm_mul` where not already covered by N2.1, `ssm_conv_state + silu`, `rms_norm_mul_rope + k_set_rows_quant`, `scale_silu` + `q8_1_cache`) attacks both `<35 µs` gaps and duplicate activation reads.

#### O1.3 — Shrinking Remaining `~7.4 ms/cycle` CPU `cold_out` Stall
- **Pre-audited code targets:**
  - `src/llama-graph.cpp` / `src/models/qwen4exp.cpp:1401-1455` (`build_moe_ffn` Dual-Band split isolation, `on_after_hot`).
  - `ggml/src/ggml-backend.cpp` (`ggml_backend_sched_prefetch_inputs`, `copyBuffer` / `moe_weighted_reduction` sync barriers).
- **Concrete checks:**
  1. Capture per-layer `GGML_SCHED_PROFILE=1` + `rocprofv3` `BGap_us` table on `99c2fb6` (`speed-64k` with `0:341,47:341,2:341,1:341`).
  2. Test adding partial static warm (`k` experts) on the top 1–2 remaining stalled cold layers inside the remaining `~460 MiB` VRAM budget (strictly `< 32,260 MiB` peak VRAM with 3-slot ZC + `--cache-ram 3072`!).
  3. Audit why `copyBuffer` still shows `2.37 ms` `BGap_us` in `n0_rocprof_summary.txt`: verify whether any residual D2H/H2D sync or split ordering forces GPU to wait unnecessarily before launching `hot_out` or `shexp`.

---

### Workstream 2 (`O2`) — `80+ t/s` @ `216K` Long Context & `140–160+ t/s` Multi-Agent Concurrency

#### O2.1 — Fused `Q4_0` Row-Sparse Dequant in `flash_attn_tile` + `lightning_indexer` / `top_k_radix_select` RDNA 4 Tuning
- **Pre-audited code targets:**
  - `ggml/src/ggml-cuda/fattn-tile.cuh:1114-1191` (`flash_attn_tile<DKQ, DV, ..., use_kv_rows, use_sparse>`)
  - `ggml/src/ggml-cuda/convert.cu:121, 359, 755` (`dequantize_block_q4_0_f16_rows_cuda`)
  - `ggml/src/ggml-cuda/fattn.cu:860-920` (`ggml_cuda_get_best_fattn_kernel`, `f16_extra` scratch allocation)
  - `ggml/src/ggml-cuda/lightning-indexer.cu:190, 489, 580` (`lightning_indexer_kernel_vec<8, 64, 128, 4, Q4_0/Q8_0>`)
  - `ggml/src/ggml-cuda/top-k.cu:143, 279` (`top_k_radix_select<256, 8>`)
- **Concrete targets:**
  1. **Direct `Q4_0` (and `Q8_0`) sparse-row load inside `flash_attn_tile`:** Currently `ctx-256k @ 216K` runs `k_get_rows<dequantize_q4_0>` (`1.33 ms/c`) to materialize sparse rows into FP16 scratch before `flash_attn_tile` (`1.08 ms/c`) reads them. Loading `Q4_0` blocks directly via `kv_rows` inside `flash_attn_tile` eliminates both the `24` dequant launches/cycle AND the sparse FP16 gather traffic (`~1.3–1.8 ms/c` saved + lower compute-buffer VRAM!).
  2. **RDNA 4 tuning of `lightning_indexer_kernel_vec` (`0.85 ms/c`) and `top_k_radix_select` (`0.78 ms/c`) at `216K`:** Inspect occupancy, vectorized 128-bit loads, and radix histogram/select block counts on `gfx1201` (`64` CUs).
  3. **Gate:** `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT` (`4489/4489` PASS), `GGML_CUDA_GRAPH_DEBUG=1` (`0` fails), `ctx-256k @ 216K` (target **`>= 72–80+ t/s`**), `233K` needle recall **PASS** (`< 32,300 MiB` VRAM, `0` swap), `ctx-160k @ 157K` (target **`>= 82–85+ t/s`**), and `verify_strata_disiri.sh --quick` 100% bit-exact.

#### O2.2 — New Production Concurrency Profiles: `quad-4x32k` (`140–160+ t/s`) & `dual-2x128k` (`2×128K`)
- **Pre-audited code targets:**
  - `src/models/qwen4exp.cpp:747-800` & `src/llama-kv-cache.cpp`: **IMPORTANT!** Track N's `LLAMA_MTP_DRAFT_KV_WINDOW` currently guards `mctx->get_n_stream() == 1` (single-stream only). For `dual-2x128k` (`--parallel 2 --no-kv-unified`, `n_stream == 2`), verify and extend per-stream `seq_pos_get()` window mask support safely to `n_stream >= 1` (each stream uses its own cell range / sequence position!) so BOTH slots get fast `dwin=4096` MTP drafting at `100K+` depth without cross-slot contamination!
  - `ggml/src/ggml-cuda/mmvq.cu` & `mmvf.cu`: For `quad-4x32k` (`PARALLEL=4`, `dmax=2` → `n_tokens = 4 × 3 = 12`, or `dmax=3` → `n_tokens = 4 × 4 = 16`):
    - **Check `n=11..16` cliffs!** Track M unlocked `MMVQ_MOE` up to `n=16`, while dense `MMVF`/`MMVQ` currently go up to `n=10` (above `n=10`, verify whether `MMQ` / `hipBLAS` is fast or hits a cliff at `n=12` / `n=16`!).
    - Check Zen 5 CPU `ggml_vec_dot_*_multi`: currently supports `ny=2..8` (above `ny=8`, it tiles cleanly as `8 + (ny-8)`, which is already fast!).
  - `handoff_o/bench_multi_slot.py` (extend `handoff_h/bench_dual_slot.py` to support `--slots 2` and `--slots 4`, verifying aggregate decode t/s, parked slot retention `>= 99.9%`, Peak VRAM `< 32,300 MiB`, Host RSS `<= 37.0 GiB`, `0` swap!).
- **Profile targets:**
  - **`quad-4x32k`:** `CTX=131072`, `PARALLEL=4`, `--no-kv-unified`, `q8_0/q8_0` (or `q4_0/q4_0`), `dmax=2` or `3`, `spread` — target **`140–160+ t/s` aggregate 4-slot decode**, `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0` swap.
  - **`dual-2x128k`:** `CTX=262144`, `PARALLEL=2`, `--no-kv-unified`, `q4_0/q4_0` KV + `q4_0/q4_0` draft KV, `dwin=4096`, `dmax=3`, `spread` — target **`80–100+ t/s` combined 2-slot decode** with `>= 96K` parked depth in each slot, `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0` swap.

---

### Workstream 3 (`O3`) — Quality-Preserving Non-Double-Quantized Cold-Band Repack (Clean `BF16` / `Q8_0` → Imatrix `Q2_K` / `IQ2_S`)

- **Why this matters & what Track N3 already proved:**
  - Zen 5 AVX-512-VNNI `ggml_vec_dot_q2_K_q8_K_multi` (`5dccd96`) is already built, tested, and verified at **`2.00–3.76 TFLOPS`** (`2.22×–3.91×` faster than `IQ3_XXS`, `1.66×–2.21×` faster than `IQ2_S`).
  - `/home/asens/Projects/STRATA/profiles/qwen38_125b_db33.imatrix` (`627 MiB`, 90–99.4% cold-band expert coverage) is already generated on disk!
  - Track N3's repack only failed KLD (`+0.02603` vs `<= +0.008`) because it re-quantized *already-quantized* `IQ3_XXS`/`IQ2_S` cold weights (double quantization!).
- **Disk-Safe Streaming Protocol (MANDATORY — `89 GiB` free on `/`):**
  1. **Source discovery & offline check:** Check whether a clean `BF16` or `Q8_0` source for `Qwen3.8-Flash-Next` is reachable on HuggingFace (e.g., official `BF16` safetensors or `unsloth/Qwen3.8-Flash-Next-GGUF` `Q8_0` shards) or mounted locally. **If offline / inaccessible or gated without token, STOP O3 cleanly (do not work around auth/network blocks!), keep the dry-run-tested streaming packer tool, and proceed to O4.**
  2. **Shard-by-shard streaming (`tools/stream_repack_cold.py`):**
     - NEVER download the full `BF16` (`~250 GiB`) or `Q8_0` (`~133 GiB`) repo!
     - Fetch **one shard at a time** (typically `~4–10 GiB`) into `/tmp/` or `handoff_o/tmp_stream/` (verify `df -h /` stays `>= 25 GiB` free before each shard!), extract & quantize ONLY the cold experts (`ranks 171..511` per `profiles/qwen38_125b_blend50_coding_merged8k.epf1`) directly from `BF16`/`Q8_0` → imatrix-guided `Q2_K` (and/or hybrid: warmer cold `171..340` → `IQ3_XXS`/`IQ3_S`, coldest tail `341..511` → imatrix `Q2_K`!), append quantized tensors to the output GGUF / temporary layer bank, and **immediately `rm` the downloaded source shard** before fetching the next!
     - Keep all `0..170` hot GPU experts (`UD-IQ4_XS` from `DB33-Blend50`, OR test upgrading hottest layers to `Q4_K_M` if VRAM permits), `ffn_down_exps_cold` (`IQ4_NL`), and all dense/attention/router tensors copied verbatim from `DB33-Blend50` (and symlink `00002-of-00002.gguf` just like `DB33-Blend50`, keeping the new shard-1 at `~48–52 GiB`!).
  3. **Strict Promotion Gates (ALL must pass to keep; otherwise `rm` the experimental GGUF immediately and keep `DB33-Blend50` as default!):**
     - **Unseen `llama-perplexity` KLD delta `<= +0.008`** vs `DB33-Blend50` on the same 20 disjoint held-out chunks.
     - **`eval_prod_suite.py` 6/6 PASS** on BOTH `speed-64k` and `ctx-256k`.
     - **`233K` needle recall PASS** (`< 32,300 MiB` VRAM, `0` swap).
     - **Material measurable win:** Either **`>= +6 t/s`** on `dual-2x64k` / `quad-4x32k` OR **`>= 4 GiB` Host RSS reduction** with **zero regression** on `speed-64k` (`<= -0.5 t/s`).
     - **Original `DB33-Blend50` MUST NEVER be modified or deleted** (required for Gate 3 bit-exact golden SHAs!).

---

## Strict Guardrails

1. **GPU Exclusivity:** Use `--device ROCm0` / `HIP_VISIBLE_DEVICES=0` exclusively (never touch `ROCm1` gfx1036 iGPU).
2. **Untouched Legacy Service:** **NEVER** modify, stop, disable, or restart `disiri-llama-server.service` (legacy 35B Vulkan).
3. **Zero Lingering Processes:** Stop every temporary `llama-*` process between steps and before finishing; stop `strata-disiri-llama.service` after live smoke tests.
4. **Production Ceilings:**
   - **Host RSS `<= 37.0 GiB`** (zero swap growth).
   - **Peak VRAM `< 32,300 MiB`** on ALL production profiles (`speed-64k`, `dual-2x64k`, `quad-4x32k`, `dual-2x128k`, `ctx-160k`, AND `ctx-256k` @ `233K` needle depth!).
   - **`>= 25 GiB` free on `/`** at all times (`89 GiB` free at start). Never delete `DB33-Blend50` or `IQ3_S`.
5. **Correctness & Parity Gate:**
   - Every C++ engine change MUST pass `test-backend-ops` (`ROCm0` + `CPU` for all touched ops), `HIP_VISIBLE_DEVICES=0 build-hip/bin/test-moe-cache-ops` (`14/14`), `GGML_CUDA_GRAPH_DEBUG=1` (`0` HIP-Graph failures), and **FULL 3-gate `tools/verify_strata_disiri.sh`** (**100% bit-exact `Q8_0` MTP golden SHAs**: Gate 1 `8d317a45e9a3dc94/ee74d132da05bfc0`, Gate 2 `4c7b066d18d2bcac/f89727d27fbd9e72`, Gate 3 `96602c52ea0bdc2e/ed16f9891ef8a678`!).
   - Every newly promoted runtime default / profile MUST pass 6/6 `eval_prod_suite.py` (`--reasoning-budget 512`), 3-prompt raw coding eval, multi-slot concurrency harness (`dual-2x64k`, `quad-4x32k`, `dual-2x128k`), and `233K` needle recall (`ctx-256k`).
6. **Git & Secret Hygiene:** Commit atomic C++ patches on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-o`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, verify zero secrets and zero `.gguf`/`.imatrix`/`.bin` binaries in `git diff --cached` (never print or commit `/home/asens/.config/disiri-llama/api.key`), and push `main` + tag `track-o-...` to `origin`.

---

## Ordered Execution Plan (`O0 -> O1 -> O2 -> O3 -> O4`)

### Step O0 — Clean Host Sanity, Track N Quick Gate & Fresh Post-Track-N `rocprofv3` Traces
1. Confirm clean host (`pgrep -a llama` empty, both systemd services `inactive`, `>= 85 GiB` free on `/`), verify `verify_strata_disiri.sh --quick` passes on `99c2fb6`.
2. Capture fresh **post-Track-N `rocprofv3 --kernel-trace`** on `99c2fb6` covering:
   - `speed-64k` (`0:341,47:341,2:341,1:341`, `dmax=4 + q4_0`, `dwin=4096`, `gargmax=1`) — exact post-N2 top-40 kernels, `MMVQ`/`MMVQ_MOE` breakdown, remaining `<35 µs` gaps, and per-layer CPU `cold_out` stall table (`GGML_SCHED_PROFILE=1`),
   - `ctx-256k` at `216K` (`q4_0/q4_0`, `dmax=3 + q4_0`, `dwin=4096`, `gargmax=1`) — exact post-N1 top-30 kernels (`k_get_rows<dequantize_q4_0>`, `flash_attn_tile`, `lightning_indexer`, `top_k_radix_select`),
   - `quad-4x32k` baseline (`PARALLEL=4`, `--no-kv-unified`, `dmax=2` vs `3`) — detect any `n=11..16` GEMM/MMVQ cliffs immediately!
3. Save summary to `handoff_o/results/o0_rocprof_summary.txt`.

---

### Step O1 — Break `100+ t/s` Single-User Decode (`speed-64k`)
1. **O1.1:** Implement opt-in `LLAMA_MTP_ADAPTIVE_DMAX=1` (`{2, 4, 6}` or `{3, 5}` discrete EMA hysteresis in `common/speculative.cpp` + `tools/server/server-context.cpp`, `0` HIP-Graph failures, `< 32,300 MiB` VRAM). Benchmark greedy (`eval_prod_suite.py` 6/6, 3-prompt coding, `speed-64k` synth) + non-greedy (`temp=0.6`) coding prompts.
2. **O1.2:** Driven by `o0_rocprof_summary.txt`, optimize RDNA 4 `gfx1201` `MMVQ` (`Q6_K`, `Q8_0`) & `MMVQ_MOE` occupancy/tiling + sibling `Q8_0`/`F32` projection pairs and top remaining micro-op fusions (`dsv4_hc_pre + rms_norm`, `ssm_conv_state + silu`, `rms_norm_mul_rope + k_set_rows_quant`).
3. **O1.3:** Optimize remaining `~7.4 ms/c` CPU `cold_out` stall (earlier router `ids` overlap / partial static warm in remaining `~460 MiB` VRAM headroom).
4. Verify `test-backend-ops` (`ROCm0`), `GGML_CUDA_GRAPH_DEBUG=1` (`0` failures), `verify_strata_disiri.sh --quick` (100% bit-exact), `speed-64k` targeting **`>= 96–100+ t/s` synth / `> 105 t/s` coding peak / `>= 85 t/s` 6/6 prod**. Commit atomic patch(es) on `strata-disiri`.

---

### Step O2 — `80+ t/s` @ `216K` Long Context & `140–160+ t/s` Multi-Agent Concurrency (`quad-4x32k` & `dual-2x128k`)
1. **O2.1:** Implement direct `Q4_0` (and `Q8_0`) sparse-row load inside `flash_attn_tile` (`fattn-tile.cuh` + `fattn.cu`, eliminating `k_get_rows<dequantize_q4_0>` + FP16 scratch) and tune `lightning_indexer_kernel_vec` + `top_k_radix_select` on `gfx1201`. Verify `FLASH_ATTN_EXT` (`4489/4489` PASS), `ctx-256k @ 216K` (target **`>= 72–80+ t/s`**), `233K` needle PASS (`< 32,300 MiB` VRAM, `0` swap), and `ctx-160k @ 157K` (target **`>= 82–85+ t/s`**).
2. **O2.2:** Extend `LLAMA_MTP_DRAFT_KV_WINDOW` safely to `n_stream >= 1` (`dual-2x128k`) and close any `n=11..16` dense `MMVQ`/`MMVF` cliffs found in `O0` (`quad-4x32k`). Build `handoff_o/bench_multi_slot.py` (`--slots 2|4`) and validate:
   - **`quad-4x32k`** (`4×32K`, target **`140–160+ t/s`** aggregate decode, `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0` swap),
   - **`dual-2x128k`** (`2×128K`, `q4_0/q4_0`, `dwin=4096`, target **`80–100+ t/s`** combined decode with `>= 96K` parked depth, `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0` swap).
3. Commit atomic patch(es) on `strata-disiri`.

---

### Step O3 — Non-Double-Quantized Imatrix Cold-Band Repack (Clean `BF16` / `Q8_0` Source)
1. Check source reachability & `>= 80 GiB` free on `/`. If source is unreachable/gated, skip cleanly after writing & unit-testing `tools/stream_repack_cold.py` on a 1-layer local dry-run, and proceed to O4.
2. Stream clean `BF16` or `Q8_0` shards one at a time (`< 12 GiB` peak temp, always `>= 25 GiB` free on `/`), quantize cold experts directly with `/home/asens/Projects/STRATA/profiles/qwen38_125b_db33.imatrix` (test both full cold `Q2_K` and hybrid warm-cold `IQ3_XXS` + coldest-tail `Q2_K`), keeping `DB33-Blend50` untouched.
3. Evaluate strictly against ALL promotion gates: unseen `llama-perplexity` KLD `<= +0.008` vs `DB33-Blend50`, `6/6` `eval_prod_suite.py` (`speed-64k` & `ctx-256k`), `233K` needle recall PASS, and clear net speed (`>= +6 t/s` multi-slot) or RSS (`>= 4 GiB` saved, zero speed regression) win. Keep ONLY if ALL gates pass; otherwise delete the experimental GGUF immediately and document the exact non-double-quantized Pareto curve in `FINAL_REPORT_O.md`.

---

### Step O4 — Full Validation Matrix, Deployment, Patch Sync, 3-Gate Verification, Report & GitHub Push
1. Run full end-to-end validation across all production profiles:
   - **`speed-64k`:** `bench_o.sh` (`962 / 7722 / 46757`, `512g` & `256g`, `GGML_CUDA_GRAPH_DEBUG=1`), `eval_prod_suite.py` (6/6 PASS), 3-prompt raw coding eval, `--cache-ram 3072` multi-repo warm TTFT (`<= 37.0 GiB` RSS, `0` swap).
   - **`dual-2x64k`, `quad-4x32k`, `dual-2x128k`:** `handoff_o/bench_multi_slot.py` (`< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0` swap, `>= 99.9%` parked retention).
   - **`ctx-160k` & `ctx-256k`:** `bench_o.sh` (`157K` / `216K`), `233K` needle recall (`--needle-depths-k 152`, `< 32,300 MiB` VRAM, `0` swap), `ctx-256k` `eval_prod_suite.py` (6/6 PASS).
2. Update `scripts/launch_strata_disiri.sh` (adding `quad-4x32k` and `dual-2x128k` profiles + promoted Track O defaults), `scripts/strata-disiri-llama.service`, `/home/asens/.config/systemd/user/strata-disiri-llama.service` (`systemctl --user daemon-reload`), and `scripts/switch_disiri_model.sh`. Run live authenticated systemd smoke test (`TRACK_O_SMOKE_OK`, live VRAM `< 32,300 MiB` & RSS `<= 37.0 GiB`), then stop cleanly.
3. Tag `llama.cpp` `strata-disiri` as `strata-disiri-track-o`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, and pass:
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops` (`14/14`)
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops` (`ROCm0` + `CPU` for all touched ops)
   - **FULL 3-gate `./tools/verify_strata_disiri.sh`** (**100% bit-exact golden SHAs across ALL 3 GATES!**)
4. Write `/home/asens/Projects/STRATA/handoff_o/results/FINAL_REPORT_O.md`, update `handoff_o/state_o.json` and `README.md`.
5. Final audit: zero lingering `llama-*` processes, `disiri-llama-server.service` untouched (`inactive`), `strata-disiri-llama.service` `inactive`, `>= 25 GiB` free on `/`, zero secrets or model/imatrix binaries in `git diff --cached`; commit on `main`, create annotated tag `track-o-100tps-quad-256k`, and run `git push origin main --follow-tags`.
