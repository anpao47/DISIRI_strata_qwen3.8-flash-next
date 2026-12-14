# STRATA-DISIRI Track Z Handoff: Unified Multi-Band GPU MoE Dispatch (`Z1`), Bit-Exact GDN Epilogue & QSA/Dense Fusions (`Z2`), and Track Y+Z VRAM Headroom Reinvestment (`Z3`)

**Date:** 2026-12-14  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3: CCD0 cores `0–7`, CCD1 cores `8–15`, dual-channel DDR5-6000 EXPO I `74.66 GB/s` CPU read / `80.81 GB/s` dual-bus IMC / `96.0 GB/s` theoretical IMC) · AMD Radeon AI PRO R9700 (`gfx1201`, `32,624 MiB` GDDR6 `640 GB/s`, `64 MiB` Infinity Cache, PCIe 5.0 x16 `55.26 GB/s` `cache_fill_multi`) · `64 GiB` DDR5 (`59.2 GiB` usable) · `73 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` → `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-y-gdn-qsa-megafusion`, HEAD `2d37295`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `0ff9f9e`, tag `strata-disiri-track-y`, **70 commits** over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_z/state_z.json`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_z/bench_z.sh` (plus `/home/asens/Projects/STRATA/handoff_s/run_s3_matrix.py` with `S3_MATRIX_OUT`/`S3_MATRIX_LOG_DIR`, `/home/asens/Projects/STRATA/handoff_d/eval_prod_suite.py`, `/home/asens/Projects/STRATA/handoff_d/d2_coding_audit.py`)  
**Local Assets Ready:** `DB33-Blend50-Fused` (`55 GiB`), `IQ3_S` (`78 GiB`), `MTP-shared-IQ4_NL-exps-Fused` (`1.46 GiB`, default `MTP_DISTILL=0`), `DistillR1`/`S1`/`S2`/`S3`/`S4` (`1.46 GiB` each), `dflash-Qwen3.8-Flash-Next-5L-Q8_0` (`323 MiB`), `MTP-shared-Q8_0` (`2.6 GiB`), `profiles/qwen38_125b_blend50_coding_merged8k.epf1`, `tools/export_dflash_gguf.py`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `handoff_y/results/{y0_layer_kernel_audit.txt,y1_rocprof_summary.txt,y2_rocprof_summary.txt,y3_6profile_matrix.json,FINAL_REPORT_Y.md}`.

---

## Executive Context: The Three Remaining Pure-Engine Levers After Track Y

Track Y (`2d37295` / `0ff9f9e`, **70 patches** over `5e01c72`) eliminated **`304.0` dispatches/cycle** (`1,731.7 → 1,427.7/c`, `-17.6%`) via 100% bit-exact RDNA 4 MoE/dense GLU+`q8_1`, `dsv4_hc_post+rms_norm_mul+hc_inject` (`96/96`), and QSA indexer/FWHT/RoPE fusions — cutting `B_kernel_launch_intergap` **`5.043 → 4.044 ms/c` (`-19.8%`)**, wall time **`40.289 → 38.240 ms/c` (`-5.09%`)**, lifting every single profile in the 7-run 6-profile hardened matrix, AND **freeing `33–139 MiB` of peak VRAM across all 6 profiles**.

**Verified Track Y Production Baselines (`0ff9f9e`, 100% Bit-Exact Gate 1–3 SHAs, `0` HIP-Graph Fails, `0.0 MiB` Swap Δ):**
- **Gate 1 / Gate 2 / Gate 3 (`verify_strata_disiri.sh`):**
  - Gate 1 (`reg_control_d_n3`): `pp=834.4 / 1,329.2 t/s | tg=83.03 / 91.55 t/s | RSS=33.72 GiB | sha=8d317a45e9a3dc94/ee74d132da05bfc0`
  - Gate 2 (`reg_control_p_n3`): `pp=859.5 / 1,441.1 t/s | tg=80.89 / 89.10 t/s | RSS=35.06 GiB | sha=4c7b066d18d2bcac/f89727d27fbd9e72`
  - Gate 3 (`reg_db33_blend50_rocm_host_n3`): `pp=1,343.1 / 1,651.2 t/s | tg=95.85 / 94.04 t/s | RSS=33.34 GiB | sha=96602c52ea0bdc2e/ed16f9891ef8a678 | zc=570`
- **`speed-64k` (`gwarm=2640`, `SPLIT_COLD=1 P=35 M=10 G=5`, `GOMP_SPINCOUNT=5M`):** `6/6` prod **`96.65 avg / 107.85 peak`** (`96.88 / 102.55` w/ `s1`), **`127.29`** edit, **`143.08`** multi-turn (`cache_n=2043`), `rocprof` (`n=5`): **`38.240 ms/c` wall** (`26.617 ms/c` GPU busy = `69.60%`, `4.044 ms/c` intergap, `5.953 ms/c` non-cold-tail bubble, `~5.67 ms/c` cold-tail, `1,427.7/c` dispatches, `81.40 t/s` under rocprof), **`32,072.3 MiB` VRAM** (`-139.1 MiB` vs X, **`227.7 MiB` below `32,300`**), `35.37 GiB` RSS.
- **`ctx-160k` (`gwarm=1200`):** `144.8K` pp **`1,266.7 t/s` / `47.07 t/s` tg** (needle PASS), **`32,103.0 MiB` VRAM** (`197.0 MiB` below ceiling), `32.55 GiB` RSS.
- **`ctx-256k` (`gwarm=1350`):** `6/6` prod **`85.22 avg / 93.29 peak`**, `57K` edit `91.52 t/s` (`1,273.3 pp`), `233K` needle PASS (**`1,257.2 pp / 50.61 tg`**), **`32,124.5 MiB` VRAM** (`175.5 MiB` below ceiling), `33.88 GiB` RSS.
- **`dual-2x64k` (`gwarm=1380`):** combined 2-slot **`153.96 t/s`** (wall **`137.46`**, `5.59s`), `37.8K` reuse **`74.93 t/s`**, **`32,095.2 MiB` VRAM** (`204.8 MiB` below ceiling), `34.12 GiB` RSS.
- **`quad-4x32k` (`gwarm=900`, `G=6`):** combined 4-slot **`179.17 t/s`** (wall `157.57`, `8.12s`), `28.4K` reuse `85.38 t/s`, `rocprof` (`n=12`): `163.40 t/s`, `1,524.2/c` dispatches, `4.602 ms/c` intergap, `6.327 ms/c` non-cold-tail bubble, **`32,059.2 MiB` VRAM** (`240.8 MiB` below ceiling), `33.59 GiB` RSS.
- **`dual-2x128k` (`gwarm=1350`):** combined 2-slot **`150.59 t/s`** (wall **`134.82`**, `5.70s`), `97.8K` pp **`1,335.4 t/s` / `78.27 t/s` tg** (key PASS), **`32,074.6 MiB` VRAM** (`225.4 MiB` below ceiling), `32.73 GiB` RSS.

### Why Track Z Targets Z1 + Z2 + Z3
With `MTP lm_head` at `97.7%` GDDR6 peak and Zen 5 cold AVX-512 at `99.3–100%` DDR5, **the three highest-ROI pure-engine levers remaining are:**
1. **`Z1` — Unified Multi-Band GPU MoE Dispatch (`hot + warm + cold_gpu` in 1 Launch, `-120..140` dispatches/cycle, 100% Bit-Exact):**
   - In `llama-graph.cpp:2962-3018`, a Dual-Band layer with `warm` + `cold_gpu` currently launches up to **6 separate GPU MoE kernels** (`3 × gate_up+swiglu` + `3 × down`), writing 3 separate intermediate output tensors (`hot_out`, `warm_out`, `cold_gpu_out`) and serializing three tiny wave tails (`hot` ~3 slots/tok → drain 64 CUs → `warm` ~1 slot/tok → drain → `cold_gpu` ~2 slots/tok over PCIe 5.0 → drain).
   - Because `hot_ids`, `warm_ids`, and `cold_gpu_ids` are **strictly mutually disjoint per `(slot, token)`**, a unified multi-band `mul_mat_vec_q_moe` kernel executes all active `hot`, `warm`, and `cold_gpu` blocks **concurrently in ONE wave across all 64 CUs**, hiding PCIe 5.0 `cold_gpu` stalls behind GDDR6 `hot + warm` warps, eliminating **`~120–140` dispatches/cycle**, removing `warm_out` & `cold_gpu_out` intermediate VRAM allocations, and simplifying `moe_weighted_reduction_f32` back to `n_add <= 1` (`gpu_out + cold_cpu_out`) — with **100% bit-exact arithmetic per `(slot, token)`**!
2. **`Z2` — Bit-Exact GDN Epilogue & Remaining QSA/Dense Fusions (`-84..120` dispatches/cycle, `0 MiB` Extra VRAM):**
   - Fuse `rms_norm_mul_sigmoid_f32` (+ `q8_1_cache` seed) as the epilogue of `gated_delta_net_cuda` (`-36.0/c`, removes 36 F32 write/read round-trips across all 36 GDN layers).
   - Capture the remaining QSA/GDN micro-op dispatches surfaced in Z0 (remaining `fwht_cuda*` on QSA `V` `SET_ROWS`, unmerged sibling dense `mul_mat_vec_q` pairs, and an empirical bit-exactness check on short-context `K <= 16384` direct `Q8_0` FlashAttention at `fattn.cu:791` for `-24/c` `dequantize_block_q8_0_f16` — keeping **only** if 100% bit-exact!).
3. **`Z3` — Safe Reinvestment of Track Y + Z Freed VRAM (`175–276 MiB` Headroom Below `32,300 MiB`):**
   - Track Y already lowered peak VRAM by **`33–139 MiB`** across all 6 profiles (and Z1 removes separate `warm_out`/`cold_gpu_out` tensors!). Reinvesting safe conservative increments into `PROF_GLOBAL_WARM_MIB` (keeping peak VRAM strictly `<= 32,180–32,200 MiB`, i.e., `>= 100 MiB` below the `32,300 MiB` hard ceiling) directly trims the remaining `~5.67 ms/c` `B_cold_tail` across all 6 profiles at `0.0000` weight KLD.

Track Z executes in five disciplined phases: **`Z0` (Post-Y `rocprofv3` Kernel, MoE Band-Fragmentation & VRAM-Headroom Audit) → `Z1` (Unified Multi-Band GPU MoE Kernel) → `Z2` (GDN Epilogue + Remaining QSA/Dense Fusions) → `Z3` (Safe `PROF_GLOBAL_WARM_MIB` Reinvestment Sweep) → `Z4` (6-Profile Hardened Matrix, Deployment, Verification, Report & Push)**.

---

## Step Z0 — Clean Host Check + Post-Y `rocprofv3` Kernel & Band-Fragmentation Audit (MANDATORY GO/NO-GO)

1. Verify clean host state:
   - `ROCm0` exclusive (`HIP_VISIBLE_DEVICES=0`), `0` running `llama-*` processes, both `strata-disiri-llama.service` and `disiri-llama-server.service` `inactive`, `>= 25 GiB` free on `/`.
2. **Z0.1 — Post-Y Steady-State `rocprofv3` Dispatch Table:**
   - Capture 30 steady-state cycles with `rocprofv3 --hip-runtime-trace --kernel-trace` (delete all raw CSVs immediately!) on `speed-64k SC=1` (`n=5`) and `quad-4x32k SC=1` (`n=12`) on Track Y baseline (`0ff9f9e`).
   - Emit the full ranked top-25 kernel table (`Cnt/c`, `Dur ms/c`, `Avg µs`, `<5 µs Gap`, `AllGap`) for the remaining `1,427.7/c` (`speed-64k`) and `1,524.2/c` (`quad-4x32k`) dispatches.
3. **Z0.2 — MoE Band Fragmentation & `(hot_type, cold_type)` Pair Audit:**
   - Inspect `DB33-Blend50-Fused` GGUF header (read-only Python snippet) to list the exact set of distinct `(hot_type, cold_type)` pairs across all 48 layers (`ffn_gate_up_exps` / `ffn_down_exps` vs `*_cold`), so Z1 only instantiates the minimal pair set (zero compile-time / binary-size blowup!).
   - Partition `mul_mat_vec_q_moe_glu_q8_1` (`108.0/c`) and `mul_mat_vec_q_moe` (`108.0/c`) into `hot` (`48/c`), `warm` (`13/c` on `speed-64k`), `cold_gpu` (`47/c`), and `MTP` (`4/c`), reporting per-band count, avg duration, and `<5 µs` gap.
4. **Z0.3 — GDN, QSA & Dense `mul_mat_vec_q` Remainder Audit:**
   - Identify every remaining dispatch in:
     - `gated_delta_net_cuda` (`36/c`) + `rms_norm_mul_sigmoid_f32` (`36/c`)
     - Remaining `fwht_cuda` / `fwht_cuda_set_rows_q8_0` (check whether QSA `V` or `ctx_dft` owns them)
     - `dequantize_block_q8_0_f16` (`24/c`) — verify exact `K->ne[1]` and `Q->ne[1]`
     - Top contributors to the remaining `~242/c` `mul_mat_vec_q` calls (e.g., GDN `wqkv_z`/`ssm_out`, `ffn_down_shexp`, `wo`, `dsv4_hc_down`, `ctx_dft`) to see if any clean sibling pairs remain.
5. Save complete Z0 audit to **`handoff_z/results/z0_post_y_kernel_and_band_audit.txt`**.
6. **Z0 Empirical Decision Gates:**
   - **Z1 GO Gate:** Proceed with Unified Multi-Band GPU MoE if `warm + cold_gpu` accounts for `>= 80` GPU MoE dispatches/cycle (`>= 0.30 ms/c` intergap + wave-tail savings) on `speed-64k SC=1`.
   - **Z2.1 GO Gate:** Proceed with `gated_delta_net_cuda` + `rms_norm_mul_sigmoid_f32` epilogue fusion if `rms_norm_mul_sigmoid_f32` accounts for `36/c` (`>= 0.15 ms/c` dur+gap).
   - **Z2.2 GO Gate:** Proceed with each secondary QSA/dense fusion ONLY if it eliminates `>= 12/c` AND preserves **100% bit-exact Gate 1–3 golden SHAs** (specifically test `fattn.cu:791` direct `Q8_0` at `K <= 16384` against Gate 3 SHAs before keeping!).
   - **Z3 GO Gate:** Proceed with `PROF_GLOBAL_WARM_MIB` reinvestment on any profile whose post-Z2 Peak VRAM is `< 32,140 MiB` (`>= 160 MiB` below `32,300 MiB` ceiling).

---

## Pillar 1 — Workstream Z1: Unified Multi-Band GPU MoE Dispatch (`hot + warm + cold_gpu`, `-120..140/c`, 100% Bit-Exact)

**Non-Negotiable Bit-Exactness & Graph Invariants:**
- Every Z1 kernel MUST preserve **100% bit-exact Gate 1–3 golden SHAs** (`verify_strata_disiri.sh`, `SPLIT_COLD=0`) AND **exact per-`(slot, token)` numerical identity** under `SPLIT_COLD=1`.
- **`0` HIP-Graph failures (`GGML_CUDA_GRAPH_DEBUG=1`)**, **`0 MiB` extra VRAM** (net VRAM savings from dropping separate `warm_out` & `cold_gpu_out` intermediate tensors!), and **zero regression on `quad-4x32k` (`n=12`) or prefill (`n >= 32`)**.

### Z1 Design (`llama-graph.cpp:2962-3018`, `ggml/src/ggml-cuda/mmvq.{cuh,cu}`, `ggml/src/ggml-cuda/fusion.cu`)
1. **Why Multi-Band Dispatch Fits `fusion.cu` Cleanly (Zero Core GGML ABI Breaks):**
   - Look at `llama-graph.cpp:2962-3018`:
     - When `is_dual_band && cache.slots == nullptr && n_tokens <= 16`:
       - `hot` (`w_hot_gate_up` / `w_hot_down`, `hot_ids`)
       - `warm` (`w_warm_gate_up` / `w_warm_down`, `warm_ids`, optional `use_static_warm`)
       - `cold_gpu` (`w_cold_gate_up` / `w_cold_down`, `cold_gpu_ids`, optional `split_cold_gpu`, **same `ggml_type` as `warm`!**)
   - **Critical Scheduling Rule (Preserve Track G Shared-Expert Overlap):**
     - `on_after_hot()` (`ffn_shexp`) MUST remain inside the GPU split overlapping CPU `cold_out`! Moving `on_after_hot()` immediately BEFORE (or immediately AFTER) the unified GPU MoE block (`hot + warm + cold_gpu`) places `hot_out`, `warm_out`, and `cold_gpu_out` consecutively in the graph so `fusion.cu` can match and dispatch them as a single multi-band op — while keeping `cold_out` on CPU overlapping with ALL of GPU `{shexp, hot, warm, cold_gpu}`!
     - Verify `ggml_backend_sched` split count stays identical (`splits` does NOT increase!) and `cold_out` still overlaps with GPU work!
2. **Staged Implementation (Recommended: Start with Stage A, Then Stage B):**
   - **Stage A — 2-Band Same-Type Union (`warm + cold_gpu`) OR 3-Band Union (`hot + warm + cold_gpu`) for `mul_mat_vec_q_moe_glu_q8_1` (`n = 2..8`) & `mul_mat_vec_q_moe` (`n = 1..16`):**
     - **3-Band Unified `mul_mat_vec_q_moe_glu_multiband` (`2 <= n <= 8`):**
       - Grid: `(n_ff/32, n_used, n_tokens)`, Block: `(32, 16)` (identical to Track Y1.1!).
       - Each block reads `id0 = ids0[slot, tok]` (`hot`), `id1 = ids1 ? ids1[slot, tok] : -1` (`warm`), `id2 = ids2 ? ids2[slot, tok] : -1` (`cold_gpu`).
       - Exactly 0 or 1 of `(id0, id1, id2)` is `>= 0`!
         - If all `< 0` (CPU-owned slot): write `0.0f` to F32 dst & `q8_1_cache` (or zero-block) and return immediately!
         - If `id0 >= 0`: run exact `hot_type` K-pass on `vx0 + id0 * stride0`.
         - Else if `id1 >= 0`: run exact `cold_type` K-pass on `vx1 + id1 * stride1` (GDDR6 `ROCm0`).
         - Else (`id2 >= 0`): run exact `cold_type` K-pass on `vx2 + id2 * stride2` (zero-copy `ROCm_Host`).
       - Writes BOTH `dst` (F32, single shared buffer!) AND seeds `q8_1_cache` for that single unified buffer!
     - **3-Band Unified `mul_mat_vec_q_moe_multiband` (`down` projection, `1 <= n <= 16`):**
       - Reads the single unified `q8_1_cache` entry from `glu_multiband`!
       - Same disjoint `(id0, id1, id2)` selector; preserves exact `rpb=4/8` (`wide_batch` for `n > 8`) arithmetic per band type so every `(slot, token)` is 100% bit-exact!
       - **Note on `n=1` (token 0 & MTP) and `n > 8` (`quad-4x32k` `n=12`):**
         - At `n = 1`: unfused `mul_mat_vec_q_moe` still runs `down` & `gate_up`; keep `glu_multiband` gated to `2 <= n <= 8` (just like Y1.1) and test `mul_mat_vec_q_moe_multiband` for both `n <= 8` AND `n <= 16` (`quad-4x32k`!).
     - **Downstream Simplification (`moe_weighted_reduction_f32`):**
       - Since `hot + warm + cold_gpu` already land in ONE `gpu_moe_out` tensor (with `0.0f` on CPU-owned slots), the graph only needs `ADD(gpu_moe_out, cold_cpu_out)` → `moe_weighted_reduction_f32<1>` (saving 2 F32 buffer reads per layer in `moe_weighted_reduction_f32` AND freeing `warm_out` + `cold_gpu_out` VRAM buffers!).
     - **Template Instantiation Discipline:**
       - Use the exact Z0.2 `(hot_type, cold_type)` pair table (plus a clean fallback to separate kernels for any unlisted quant pair so arbitrary GGUFs work cleanly and compile time stays `< 15s`!).
3. **Z1 Verification & Empirical Gate:**
   - Run `test-backend-ops` (`MUL_MAT_ID`) + `./tools/verify_strata_disiri.sh --quick` (MUST match exact Gate 3 SHAs `96602c52ea0bdc2e/ed16f9891ef8a678`).
   - Run `rocprofv3` on `speed-64k SC=1` and `quad-4x32k SC=1`; save to **`handoff_z/results/z1_rocprof_summary.txt`** (delete raw CSVs immediately!).
   - Verify net wall-time reduction AND zero `quad-4x32k` regression; if a sub-case (e.g. `n > 8` on `quad-4x32k`) underperforms, gate cleanly to the winning `n` range!

---

## Pillar 2 — Workstream Z2: Bit-Exact GDN Epilogue & Remaining QSA/Dense Fusions (`0.0000` KLD, 100% Bit-Exact)

**Non-Negotiable Bit-Exactness Rule:**
Every Z2 fusion MUST preserve **100% bit-exact Gate 1–3 golden SHAs** and **`0` HIP-Graph failures**. Revert immediately if any fusion shows 1-ULP SHA drift or negative wall-time delta.

1. **Z2.1 — `gated_delta_net_cuda` + `rms_norm_mul_sigmoid_f32` (+ `q8_1_cache` Seed) Fusion (`gated_delta_net.{cuh,cu}`, `fusion.cu`, `-36.0/c`):**
   - Audit `qwen4exp.cpp` GDN block output: `gated_delta_net` (`[head_v_dim=128, n_v_heads, n_tokens]`) → `RMS_NORM(eps)` → `MUL(ssm_norm)` → `MUL(SILU(z))` (currently fused into `rms_norm_mul_sigmoid_f32` at `fusion.cu:4319`, `36.0/c`, `0.078 ms/c` dur + `0.111 ms/c` gap = `0.189 ms/c`, plus F32 write/read traffic).
   - Check how `gated_delta_net_cuda<128, ...>` (`gated_delta_net.cu:45, 348`) tiles `S_v = 128`: each CTA owns `cols_per_warp * num_warps` columns of `S_v` (`gdn_cols_per_warp = 4`).
   - **Important Implementation Detail:** Since `RMS_NORM` reduces `sum(x^2)` across all `S_v = 128` elements of a head, check `grid_dims.z = S_v / (cols_per_warp * num_warps)` in `launch_gated_delta_net` (`gated_delta_net.cu:338`):
     - If `grid_dims.z == 1` (single CTA covers full `S_v = 128`, e.g., `num_warps = 4, cols_per_warp = 32` or `8` warps × `16` cols — verify exact `gdn_cols_per_warp` and occupancy in `gated_delta_net.cu`!), a single `__syncthreads()` LDS sum-of-squares reduction inside `gated_delta_net_cuda` computes the **exact IEEE-754 `rms_norm_mul_sigmoid`** + writes F32 AND seeds `q8_1_cache` (for `ssm_out`) in registers/LDS!
     - If `grid_dims.z > 1` (multiple CTAs split `S_v=128` for CU occupancy on small `H`), do **NOT** hurt `gated_delta_net_cuda` occupancy — evaluate whether a full-head CTA hurts `gated_delta_net_cuda` latency (`0.600 ms/c`), and ONLY keep if net `(gdn + norm_mul_sig + gap)` drops AND Gate 1–3 SHAs remain **100% bit-exact**!
2. **Z2.2 — Remaining QSA & Dense Micro-Op Fusions (Driven Strictly by Z0.3 Audit):**
   - **QSA `V` `FWHT + SET_ROWS(Q8_0)`** (if Z0.3 confirms `12/c` unfused `fwht_cuda` + `set_rows` or `fwht_cuda_set_rows_q8_0` fusion opportunities on `V`).
   - **Sibling Dense `MMVQ` Pairs:** Check Z0.3 for any remaining sibling `Q6_K`/`Q8_0` `mul_mat_vec_q` pairs sharing `src1` (e.g., inside `qwen4exp` GDN or `nextn` MTP block) that can be fused into `mul_mat_vec_q_multi` without altering K-reduction order.
   - **Short-Context `Q8_0` Direct KV FlashAttention Check (`fattn.cu:791`):**
     - Currently `fattn.cu:791` disables `direct_kv` for `K->ne[1] <= 16384` (triggering `24.0/c` `dequantize_block_q8_0_f16` on short-prompt `speed-64k`, `0.111 ms/c` dur+gap).
     - Test enabling `direct_kv` ONLY for `GGML_TYPE_Q8_0` at `K->ne[1] <= 16384` (`Q->ne[1] <= 32`) against `./tools/verify_strata_disiri.sh` Gate 1–3:
       - If **100% bit-exact** across all 3 gates AND faster (zero prefill/decode regression): **KEEP**.
       - If even 1-ULP SHA divergence on any gate: **SKIP / REVERT cleanly** (do NOT weaken bit-exactness!).
3. **Z2 Verification:**
   - Run `rocprofv3` on `speed-64k SC=1` and `quad-4x32k SC=1`; save to **`handoff_z/results/z2_rocprof_summary.txt`** (delete raw CSVs immediately!).
   - Verify `./tools/verify_strata_disiri.sh --quick` matches exact Gate 3 SHAs (`96602c52ea0bdc2e/ed16f9891ef8a678`) with `0` HIP-Graph failures.

---

## Pillar 3 — Workstream Z3: Safe `PROF_GLOBAL_WARM_MIB` Reinvestment of Track Y + Z Freed VRAM (`0.0000` Weight KLD)

1. **Measure Post-Z2 Peak VRAM Baseline** across all 6 profiles (especially noting extra VRAM freed by Z1 dropping separate `warm_out` & `cold_gpu_out` intermediate tensors on top of Track Y's `-33..139 MiB` savings!).
2. **Conservative Reinvestment Targets (Hard Rule: Peak VRAM MUST remain `<= 32,200 MiB`, i.e., `>= 100 MiB` below the `32,300 MiB` ceiling and `>= 424 MiB` below `32,624 MiB` physical GDDR6!):**
   - `speed-64k`: Track Y `gwarm=2640` peaked at `32,072.3 MiB` (`228 MiB` headroom) → test `2740` / `2780` (check both default and `MTP_DISTILL=s1`).
   - `dual-2x64k`: Track Y `gwarm=1380` peaked at `32,095.2 MiB` (`205 MiB` headroom) → test `1460` / `1500`.
   - `quad-4x32k`: Track Y `gwarm=900` peaked at `32,059.2 MiB` (`241 MiB` headroom) → test `980` / `1020` (note: check whether adding ~`120 MiB` unlocks a warm slice on `L0` or `L29` on top of `L47:341`!).
   - `dual-2x128k`: Track Y `gwarm=1350` peaked at `32,074.6 MiB` (`225 MiB` headroom) → test `1440` / `1480`.
   - `ctx-160k`: Track Y `gwarm=1200` peaked at `32,103.0 MiB` (`197 MiB` headroom) → test `1280` / `1320`.
   - `ctx-256k`: Track Y `gwarm=1350` peaked at `32,124.5 MiB` (`175 MiB` headroom) → test `1410` / `1440` (MUST re-verify `233K` needle peak VRAM `< 32,220 MiB` and `0.0 MiB` swap Δ!).
3. **Verification:**
   - Only promote per-profile `PROF_GLOBAL_WARM_MIB` bumps that improve throughput (or hold parity with more warm coverage) while staying strictly `< 32,220 MiB` peak VRAM (`< 32,300` hard cap), `<= 37.0 GiB` RSS, `0.0 MiB` swap Δ, and `0` HIP-Graph failures.
   - Save sweep results to **`handoff_z/results/z3_vram_reinvest_ab.json`**.

---

## Step Z4 — Full 6-Profile Hardened Matrix, Deployment, Patch Sync, Full Verification, Report & Push

1. **Full 6-Profile Hardened Matrix (`handoff_s/run_s3_matrix.py` via `S3_MATRIX_OUT=handoff_z/results/z4_6profile_matrix.json S3_MATRIX_LOG_DIR=/var/tmp/z4_logs` — NEVER overwrite `s3`, `u3`, `v3`, `w3`, `x4`, or `y3` matrices!):**
   - Validate all 7 runs (`speed-64k`, `speed-64k s1`, `ctx-160k`, `ctx-256k`, `dual-2x64k`, `quad-4x32k`, `dual-2x128k`) with `GGML_CUDA_GRAPH_DEBUG=1`.
   - Strict ceilings: Peak VRAM `< 32,300 MiB`, Host RSS `<= 37.0 GiB`, `0.0 MiB` swap delta, `0` HIP-Graph failures, all quality booleans PASS (`6/6` prod, `145K` needle, `233K` needle, `98K` key), zero regressions vs Track Y. Delete `/var/tmp/z4_logs` immediately after.
2. **Deployment & Authenticated `systemd --user` Smoke Test:**
   - Update `scripts/launch_strata_disiri.sh` (new Track Z header + verified `PROF_GLOBAL_WARM_MIB` values), `scripts/strata-disiri-llama.service`, copy to `/home/asens/.config/systemd/user/strata-disiri-llama.service`, update `scripts/switch_disiri_model.sh`, `systemctl --user daemon-reload`.
   - Start `strata-disiri-llama.service`, run authenticated `POST /v1/chat/completions` (`TRACK_Z_SMOKE_OK` with `chat_template_kwargs: {"enable_thinking": false}`, **NEVER print `/home/asens/.config/disiri-llama/api.key`!**), confirm VRAM `< 32,300 MiB` & RSS `<= 37.0 GiB`, then stop cleanly (`inactive`).
3. **Engine Commits, Tag & Patch Sync:**
   - Commit verified wins cleanly on `llama.cpp` `strata-disiri` (separate Z1 multi-band MoE vs Z2 GDN/QSA commits), tag HEAD as `strata-disiri-track-z`.
   - Run `./scripts/sync_patches.sh`, update patch count in `scripts/setup_llama_cpp.sh`, and rebuild `build-hip` (`llama-server`, `test-backend-ops`, `test-moe-cache-ops`).
4. **All 4 Verification Gates:**
   - Gate 1 — Offline audit + C++ sampler gate: `python3 /home/asens/Projects/astra_qwen3.8_flash/handoff_tuv/run_offline.py gate --repo /home/asens/Projects/STRATA --engine /home/asens/Projects/STRATA/llama.cpp`
   - Gate 2 — `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops` (`14/14` PASS)
   - Gate 3 — `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops` (`CPU`: `MUL_MAT_ID`, `ARGMAX`, `SWIGLU`; `ROCm0`: `TOP_K`, `MUL_MAT`, `MUL_MAT_ID`, `SSM_CONV`, `GET_ROWS`, `SET_ROWS`, `ROPE`, `ARGMAX`, `FLASH_ATTN_EXT`)
   - Gate 4 — **Full 3-gate bit-exact `./tools/verify_strata_disiri.sh`** (exact golden SHAs across Gates 1, 2, 3: `8d317a45e9a3dc94/ee74d132da05bfc0`, `4c7b066d18d2bcac/f89727d27fbd9e72`, `96602c52ea0bdc2e/ed16f9891ef8a678`, `zc=570`).
5. **Documentation, Hygiene & Push:**
   - Write `/home/asens/Projects/STRATA/handoff_z/results/FINAL_REPORT_Z.md`, update `handoff_z/state_z.json` and `README.md`.
   - Verify: `0` running `llama-*` processes, both systemd services `inactive`, `>= 25 GiB` free on `/`, `/var/tmp/z4_logs` and all raw CSVs/logs deleted, zero secrets or `.gguf`/`.imatrix`/`.bin`/`.csv`/`.pt`/`.server.log` staged in `git diff --cached`.
   - Commit on `main`, create annotated tag `track-z-multiband-moe-gdn-fusion`, and run `git push origin main --follow-tags`.

---

## Non-Negotiable Safety & Hygiene Rules

1. **GPU Exclusivity:** Always `--device ROCm0` / `HIP_VISIBLE_DEVICES=0`; never touch `ROCm1`.
2. **Services & Process Safety:** Never modify, disable, or start `disiri-llama-server.service`. Leave both services `inactive` and `0` `llama-*` processes running when done. Never use `pkill -f` or `pkill -x llama-server`.
3. **Immutability:** Never modify or delete `DB33-Blend50-Fused`, `IQ3_S`, or any existing `base`/`R1`/`S1`/`S2`/`S3`/`S4`/`Q8`/`DFlash` draft GGUFs. Never modify `.venv`.
4. **Disk & Memory Ceilings:** Keep `>= 25 GiB` free on `/` at all times (never write temp builds/logs to `/tmp`). Continuous peak VRAM `< 32,300 MiB`, Host RSS `<= 37.0 GiB`, `0.0 MiB` swap growth, `0` HIP-Graph failures.
5. **Secrets & Repo Hygiene:** Never print or commit `/home/asens/.config/disiri-llama/api.key`. Never commit `.gguf`, `.imatrix`, `.bin`, `.csv`, `.pt`, or raw `.server.log` files.
6. **Zero-Regression Discipline:** Keep only verified wins that preserve `0.0000` target weight KLD and 100% bit-exact Gate 1–3 golden SHAs; cleanly revert any negative, flat, or 1-ULP-diverging experiment before Z4.
