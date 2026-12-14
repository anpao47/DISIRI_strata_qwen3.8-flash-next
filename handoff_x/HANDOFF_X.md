# STRATA-DISIRI Track X Handoff: Non-Cold-Tail Host-Bubble Elimination (`X1`), Per-Layer `n_warm` Split-Cold & Staged-DMA Multi-Slot Ring (`X2`), and Margin-Gated Compact Speculative Tree (`X3`)

**Date:** 2026-12-13  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3: CCD0 cores `0–7`, CCD1 cores `8–15`, dual-channel DDR5-6000 EXPO I `74.66 GB/s` CPU read / `80.81 GB/s` dual-bus IMC / `96.0 GB/s` theoretical IMC) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6 `640 GB/s`, 64 MiB Infinity Cache, PCIe 5.0 x16 `55.26 GB/s` `cache_fill_multi`) · 64 GiB DDR5 (`59.2 GiB` usable) · `73 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` → `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-w-dual-bus-split-cold`, HEAD `0576485`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `c441768`, tag `strata-disiri-track-w`, **66 commits** over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_x/state_x.json`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_x/bench_x.sh` (plus `/home/asens/Projects/STRATA/handoff_s/run_s3_matrix.py` with `S3_MATRIX_OUT`/`S3_MATRIX_LOG_DIR`, `/home/asens/Projects/STRATA/handoff_d/eval_prod_suite.py`, `/home/asens/Projects/STRATA/handoff_d/d2_coding_audit.py`)  
**Local Assets Ready:** `DB33-Blend50-Fused` (`55 GiB`), `IQ3_S` (`78 GiB`), `MTP-shared-IQ4_NL-exps-Fused` (`1.46 GiB`, default `MTP_DISTILL=0`), `DistillR1`/`S1`/`S2`/`S3`/`S4` (`1.46 GiB` each), `dflash-Qwen3.8-Flash-Next-5L-Q8_0` (`323 MiB`), `MTP-shared-Q8_0` (`2.6 GiB`), `profiles/qwen38_125b_blend50_coding_merged8k.epf1`, `tools/export_dflash_gguf.py`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `handoff_w/results/{w0_dual_bus_imc_audit.txt,w1_rocprof_summary.txt,w2_split_cold_ab.json,w2_adaptive_synergy.json,w3_6profile_matrix.json,FINAL_REPORT_W.md}`.

---

## Executive Context: The Three Remaining Structural Levers After Track W

Track W (`0576485` / `c441768`, 66 patches over `5e01c72`) broke past Zen 5's `74.66 GB/s` GMI3 CPU ceiling to **`80.81 GB/s` simultaneous dual-bus IMC** via Direct Zero-Copy `ROCm_Host` Split-Cold (`0 MiB` extra VRAM, `-57.8%` `quad-4x32k` cold-tail wait) and eliminated `GGML_MMID_CCD_GROUPS=-1` straggler cliffs + OpenMP wakeup overhead (`-11.6%` bit-exact host bubble on `speed-64k`).

**Verified Track W Production Baselines (`c441768`, 100% Bit-Exact Gate 1–3 SHAs, `0` HIP-Graph Fails, `0.0 MiB` Swap Δ):**
- **Gate 1 / Gate 2 / Gate 3 (`verify_strata_disiri.sh`):** Gate 1 `81.89 / 88.05 t/s` (`8d317a45e9a3dc94/ee74d132da05bfc0`), Gate 2 `80.92 / 82.66 t/s` (`4c7b066d18d2bcac/f89727d27fbd9e72`), Gate 3 **`95.87 / 94.21 t/s`** (`pp=1,354.6 / 1,666.9`, `33.29 GiB` RSS, `96602c52ea0bdc2e/ed16f9891ef8a678`, `zc=570`).
- **`speed-64k` (`gwarm=2640`, `SPLIT_COLD=1 P=35 M=10 G=5`, `GOMP_SPINCOUNT=5M`):** `6/6` prod **`95.22 avg / 105.63 peak`** (`95.75 / 100.81` w/ `s1`), `124.23 / 140.56 t/s` edit/multi-turn (`114.53` 20-turn w/ `ADAPTIVE_WARM=1`), `rocprof` bit-exact (`SC=0`) **`30.53 ms/c` wall (`22.69 ms/c` GPU busy = `74.3%`, `7.84 ms/c` host bubble = `2.44 ms/c` cold-tail + `5.40 ms/c` non-cold-tail!)**, `32,191.0 MiB` VRAM, `35.36 GiB` RSS.
- **`ctx-160k` (`gwarm=1200`):** `144.8K` pp **`1,288.7 t/s` / `49.33 t/s` tg** (needle PASS), `32,137.4 MiB` VRAM, `32.54 GiB` RSS.
- **`ctx-256k` (`gwarm=1350`):** `6/6` prod **`83.96 avg / 92.75 peak`**, `57K` repo-edit **`97.58 t/s`**, `233K` needle PASS (**`1,248.5 pp / 54.21 tg`**), `32,149.6 MiB` VRAM, `33.87 GiB` RSS.
- **`dual-2x64k` (`gwarm=1380`):** combined 2-slot **`152.06 t/s`** (wall **`135.18`**), `37.8K` reuse `76.56 t/s`, `32,162.7 MiB` VRAM, `34.12 GiB` RSS.
- **`quad-4x32k` (`gwarm=900`, `G=6`):** combined 4-slot **`184.80 t/s`** (wall **`162.50`**), `28.4K` reuse **`95.80 t/s`**, `rocprof` **`46.81 ms/c` wall (`32.90 ms/c` GPU busy = `70.3%`, `13.91 ms/c` host bubble = `6.78 ms/c` cold-tail + `7.13 ms/c` non-cold-tail!)**, `32,124.0 MiB` VRAM, `33.58 GiB` RSS.
- **`dual-2x128k` (`gwarm=1350`):** combined 2-slot `146.36 t/s` (wall **`130.96`**), `97.8K` pp **`1,314.7 t/s` / `83.18 t/s` tg** (key PASS), `32,106.7 MiB` VRAM, `32.73 GiB` RSS.

### Why Track X Targets X1 + X2 + X3 (and NOT More Single-Kernel Micro-Tuning)
With `MTP lm_head` at `97.7%` GDDR6 peak, `MTP gate_up` at `90.6%`, `0.00/c` rocBLAS, and Zen 5 cold AVX-512 at `99–100%` DDR5, **the three remaining double-digit-millisecond / double-digit-percent levers are architectural**:
1. **`X1` — The `5.40–7.13 ms/c` Non-Cold-Tail Host Bubble (`17.7%` of `speed-64k`, `15.2%` of `quad-4x32k`, 100% Bit-Exact):** Once Track W cut CPU cold-tail down to `2.44 ms/c` on `speed-64k`, **more than two-thirds (`68.9%`) of the remaining GPU idle time is NOT CPU MoE cold-wait** — it is host↔GPU orchestration, `draft-mtp` step-by-step host round-trips, split-to-split scheduler/AQL gaps, and server/sampler host overhead!
2. **`X2` — Per-Layer `n_warm` Split-Cold Calibration & `quad-4x32k` `16–24 MiB` Sequential DMA Scratch Ring (`0.0000` Weight KLD):**
   - Today `topk_moe_cuda` (`ggml/src/ggml-cuda/fusion.cu:3528-3555`, `topk-moe.cu:415-455`) applies one global `MIN_EXPERTS=10` to all 47 layers, ignoring that some layers have `gwarm=80..88` (long GPU hot+warm phase) while others have `gwarm=0` (short GPU hot phase, idle sooner!).
   - On `quad-4x32k`, `k_cold_unique` averages **`20.13`** (`k >= 16` on `60.8%` of layers), yet Direct Zero-Copy must cap `k_gpu <= 6` to avoid Infinity Cache thrashing (`18–27 GB/s` at `k >= 8`). W0.1 proved a **`16–24 MiB` sequential DMA scratch ring (`cache_fill_multi` at `55.2 GB/s`)** holds **`47–49 GB/s`** with zero PCIe read amplification at `k_gpu = 8..10`, unlocking `quad-4x32k` toward **`195–205+ t/s`**!
3. **`X3` — Margin-Gated Compact Speculative Tree (`n <= 8`) & Pretrained `DFlash` Readiness (`0.0000` Target KLD):**
   - Track T2.1's naive 2-branch `n=10` beam regressed `-20..29%` because `n=5 → 10` hit the verify cost cliff. With Track Q1's `argmax_margin_f32` (`common/speculative.cpp:3435-3502`), Track T1.3's `MMVQ n<=12`, and Track W's Split-Cold, a **compact margin-gated 1–2 fork tree strictly capped at `total_verify_tokens <= 8`** can boost `mean_len` on uncertain tokens while staying inside the fast `n <= 8` verify regime — strictly governed by an empirical GO/NO-GO gate!

Track X executes in five disciplined phases: **`X0` (Non-Cold-Tail Bubble, Per-Layer `n_warm`, & Compact-Tree Roofline Attribution) → `X1` (Bit-Exact Host-Bubble Elimination) → `X2` (Per-Layer Split-Cold & `quad-4x32k` Staged-DMA Ring) → `X3` (Margin-Gated Compact Tree `n <= 8` Study + `DFlash` Readiness) → `X4` (6-Profile Hardened Matrix, Deployment, Verification & Push)**.

---

## Step X0 — Clean Host Check + Fine-Grained Bubble, Per-Layer `n_warm`, & `n=5..8` Tree Roofline Audit (MANDATORY GO/NO-GO)

1. Verify clean host state:
   - `ROCm0` exclusive, `0` running `llama-*` processes, both `strata-disiri-llama.service` and `disiri-llama-server.service` `inactive`, `>= 25 GiB` free on `/`.
2. **X0.1 — Exact Decomposition of the `5.40 ms/c` (`speed-64k`) & `7.13 ms/c` (`quad-4x32k`) Non-Cold-Tail Host Bubble:**
   - Capture steady-state `rocprofv3 --hip-trace --kernel-trace` (delete all raw CSVs immediately!) on `speed-64k` (`dmax=4`, `SPLIT_COLD=1` AND `SPLIT_COLD=0`) and `quad-4x32k` (`SPLIT_COLD=1`), plus `GGML_SCHED_PROFILE=1` / lightweight C++ cycle-phase wall timers (revert temporary probe before committing!).
   - Partition every microsecond of `Wall - GPU_busy` into **5 mutually exclusive buckets**:
     - `B_cold_tail`: GPU waiting on CPU `cold_out` (`-> moe_weighted_reduction_f32` / `k_scatter_h2d_batch`).
     - `B_intra_verify_split`: GPU idle gaps *between* consecutive target verify graph splits / HIP-Graph chunk launches (NOT cold-tail), including `hipGraphLaunch` submission latency and `mapped_d2h` signal/poll overhead.
     - `B_mtp_step_loop`: GPU idle gaps *between* `draft-mtp` token steps (`draft[0] -> draft[1] -> ... -> draft[k-1]`: `llama_decode(ctx_dft)` batch setup, `ggml_backend_sched_graph_compute_async`, `argmax` 4B D2H sync, KV cell updates).
     - `B_verify_to_draft_transition`: GPU idle gap between target verify `lm_head/argmax` completion → `draft-mtp::process()` → `draft[0]`, and between `draft[k-1]` → next target verify launch (server task loop, `llama_decode` prep, sampler overhead, hybrid n-gram probe).
     - `B_kernel_launch_intergap`: Sum of sub-`5 µs` inter-kernel launch bubbles inside captured HIP-Graph chunks.
3. **X0.2 — Per-Layer `n_warm` vs `cold_tail` & `k_cold_unique` Profile:**
   - Measure per-layer `(n_warm, avg_k_cold, gpu_hot_warm_us, cpu_cold_us, gpu_cold_us)` across `speed-64k`, `ctx-256k @ 57K`, and `quad-4x32k` to compute exact per-layer optimal `min_experts(il)` and quantify the exact `k_gpu = 7..10` headroom for `quad-4x32k` Staged-DMA (`X2.2`).
4. **X0.3 — Compact Tree (`n = 5, 6, 7, 8`) Verify Cost vs Acceptance Ceiling Check:**
   - Measure exact target verify cycle wall time at `n_tokens = 5, 6, 7, 8` (`speed-64k`, `SPLIT_COLD=1`) AND measure top-2 rescue rate vs `argmax_margin` percentiles (`margin < 0.2, 0.5, 1.0, 1.5`) on `eval_prod_suite` + `d2_coding_audit` to compute the theoretical break-even `Δmean_len / Δverify_ms` BEFORE writing any tree-verify code!
   - Save complete X0 audit to **`handoff_x/results/x0_bubble_and_roofline_audit.txt`** (delete all raw CSVs and temp logs immediately!).
5. **X0 Empirical Decision Gates:**
   - **X1 GO Gate:** Proceed with whichever of `B_mtp_step_loop`, `B_verify_to_draft_transition`, or `B_intra_verify_split` accounts for `>= 1.0 ms/c` on `speed-64k` or `>= 1.5 ms/c` on `quad-4x32k`.
   - **X2.1 GO Gate:** Proceed with per-layer `n_warm` Split-Cold calibration if per-layer `gpu_hot_warm_us` spread exceeds `>= 25 µs` across layers with `gwarm=0` vs `gwarm>=64`.
   - **X2.2 GO Gate:** Proceed with `quad-4x32k` `16–24 MiB` Staged-DMA scratch ring ONLY if `k_cold_unique >= 14` layers still show `>= 3.0 ms/c` remaining `B_cold_tail` under `MAX_GPU=6` AND `>= 32 MiB` VRAM headroom exists on `quad-4x32k` (`peak 32,124 MiB < 32,300 MiB` → `176 MiB` free!).
   - **X3.1 GO Gate:** Proceed with Margin-Gated Compact Tree (`n <= 8`) ONLY if `X0.3` confirms `(measured top-2 rescue gain) > (measured n=5→7/8 verify cost penalty) + 2%` margin; otherwise record clean empirical NO-GO and skip tree complexity!

---

## Pillar 1 — Workstream X1: Non-Cold-Tail Host-Bubble Elimination (`0.0000` KLD, 100% Bit-Exact)

**Non-Negotiable Bit-Exactness Rule:**
Every X1 optimization MUST be **100% bit-exact** (preserving exact Gate 1–3 golden SHAs unconditionally without opt-in flags).

Target the top X0.1 measured buckets cleanly (only implement levers verified >= +0.5 ms/c in X0.1):
1. **X1.1 — `draft-mtp` Multi-Step Host Round-Trip & Batch/Graph Overhead Trim (`common/speculative.cpp`, `src/llama-context.cpp`, `ggml/src/ggml-backend.cpp`):**
   - Audit the `k = 0..dmax-1` draft loop inside `common_speculative_impl_draft_mtp::draft()` (`common/speculative.cpp:3350-3520`):
     - Eliminate redundant per-step `ggml_backend_sched_reset` / graph-build / `llama_batch` heap allocations or `ctx_dft` memory-manager bookkeeping when `n_tokens == 1` across consecutive draft steps.
     - Verify whether `argmax` 4B D2H sync can read directly from pinned mapped `ROCm_Host` memory (zero `hipMemcpyDtoHAsync` + `hipStreamSynchronize` driver round-trip, analogous to Track R1's `mapped_d2h`!).
     - Investigate whether `ctx_dft` single-token draft graph capture can reuse the cached HIP-Graph + static node pointers directly across steps `k=0..dmax-1` with minimal host patch (`pos`, `kv_cell`, `token_id`).
2. **X1.2 — Target Verify ↔ Draft Transition & Intra-Verify Split Submission Trim (`ggml/src/ggml-backend.cpp`, `tools/server/server-context.cpp`):**
   - Audit `ggml_backend_sched_graph_compute_async` split loop: eliminate redundant per-split `ggml_backend_event_record` / `hipStreamQuery` / `k_scatter_h2d_batch` host prep work when a split has `0` CPU outputs (e.g., full-warm layers `L47:341` or `SPLIT_COLD` zero-work bypasses!).
   - Audit `server-context.cpp` between `llama_decode` verify completion and `common_speculative_draft()` start (token detokenization, prompt-cache bookkeeping, slot-state checks, redundant sampler allocations on the critical decode path).
3. **X1.3 — Post-X1 `rocprofv3` & Bit-Exact Verification:**
   - Save post-X1 trace summary to **`handoff_x/results/x1_rocprof_summary.txt`** (delete raw CSVs immediately!) proving exact ms/c drop in non-cold-tail host bubble (`5.40 ms/c` baseline on `speed-64k`, `7.13 ms/c` on `quad-4x32k`).
   - Verify `./tools/verify_strata_disiri.sh --quick` matches exact Gate 3 golden SHAs (`96602c52ea0bdc2e/ed16f9891ef8a678`) with `0` HIP-Graph failures.

---

## Pillar 2 — Workstream X2: Per-Layer `n_warm` Split-Cold Calibration & `quad-4x32k` Sequential DMA Scratch Ring (`0.0000` Weight KLD)

**Governance Rule (Preserving Track W Bit-Exact Contract):**
- Keep `LLAMA_DUAL_BAND_SPLIT_COLD=0` as the bare `llama-server` default so `verify_strata_disiri.sh` Gate 1–3 stays **100% bit-exact**.
- Any X2 improvement is gated behind `LLAMA_DUAL_BAND_SPLIT_COLD=1` (and `LLAMA_DUAL_BAND_SPLIT_COLD_DMA_MIB` for X2.2), promoted in `scripts/launch_strata_disiri.sh` ONLY if it clears strict throughput + `<= 0.0000` weight KLD / non-degrading unseen PPL + VRAM `< 32,300 MiB` + `0` HIP-Graph failures gates!

### X2.1 — Per-Layer `n_warm`-Aware Staggered Overlap Calibration (`src/llama-graph.cpp`, `ggml/src/ggml-cuda/fusion.cu`, `topk-moe.cuh`, `topk-moe.cu`)
- Currently `fusion.cu:3544` reads one static global `LLAMA_DUAL_BAND_SPLIT_COLD_MIN_EXPERTS=10` for every layer.
- In `build_moe_ffn` (`src/llama-graph.cpp:2727`), we already know each layer's exact `n_warm` (from `layer.ffn_gate_up_exps_warm->ne[2]`, `0` vs `56..88`) and `n_hot`!
- Pass a compact per-layer calibrated `split_min_experts` (or `warm_offset` derived cleanly from `n_warm`, e.g., `gwarm == 0` → lower floor `MIN_BASE` like `7..8`; `gwarm >= 56` → higher floor `10..11`, configurable via `LLAMA_DUAL_BAND_SPLIT_COLD_WARM_OFFSET`) into `topk_moe_cuda` (via tensor `op_params` or buffer metadata — zero extra VRAM, zero extra kernel launches, 100% HIP-Graph static!).
- Sweep on `speed-64k`, `ctx-256k` (`57K` edit + `233K` needle), `dual-2x64k`, `dual-2x128k`, and `quad-4x32k`.

### X2.2 — `16–24 MiB` Sequential PCIe 5.0 DMA Scratch Ring for Heavy Multi-Slot Batches (`quad-4x32k` `k_gpu = 7..10`)
*Conditional on X0.2 GO Gate!*
- **Physics (Verified in W0.1):** Direct Zero-Copy `ROCm_Host` excels for `k_gpu <= 6` (`<= 12.5 MiB`, fits inside R9700's 64 MiB Infinity Cache) with `0 MiB` VRAM, but suffers L2/Infinity-Cache thrashing (`18–27 GB/s`) at `k_gpu >= 8` under multi-token reuse. Meanwhile, our 32-block `ggml_internal_cache_fill_multi` sequential PCIe 5.0 gather hits **`55.16 GB/s`** with **zero PCIe read amplification** regardless of `n_tokens` (`48.6 GB/s` end-to-end at `k=16..24`!).
- **Design (`LLAMA_DUAL_BAND_SPLIT_COLD_DMA_SLOTS=10`, default `0`):**
  1. Allocate ONE shared fixed-size VRAM scratch slab (~`21 MiB` for `10` slots of `gate_up + down`, reused across all 47 layers sequentially — **total cost ~`21 MiB` VRAM**, fitting easily inside `quad-4x32k`'s `176 MiB` free VRAM headroom `32,124 → ~32,145 MiB < 32,300 MiB`!).
  2. Activate ONLY when `n_tokens >= 8` (multi-slot decode like `quad-4x32k` `n=12`) AND `k_gpu > 6` (or uniformly when `DMA_SLOTS > 0` for `n_tokens >= 8`).
  3. Inside `topk_moe_cuda`, emit:
     - `cold_gpu_src_ids[DMA_SLOTS]` (deduplicated list of `k_gpu` unique cold expert IDs to fetch, `-1` padded), and
     - `cold_gpu_local_ids[n_used, n_tokens]` (remapped into `[0..k_gpu)` scratch indices, `-1` for CPU/unused slots!).
  4. Launch a single 32-block sequential gather kernel (reusing `ggml_internal_cache_fill_multi` logic!) copying those `k_gpu` unique experts from `ROCm_Host` into the `21 MiB` VRAM scratch buffer, followed immediately by full `640 GB/s` VRAM `mul_mat_vec_q_moe` over `[0..k_gpu)`!
  5. Verify `0` HIP-Graph failures, `test-backend-ops` / `test-moe-cache-ops` parity, `0.0000` weight KLD / non-degrading unseen PPL, and `< 32,300 MiB` peak VRAM on `quad-4x32k`.
- Save X2 A/B & PPL parity results to **`handoff_x/results/x2_split_cold_dma_ab.json`**.

---

## Pillar 3 — Workstream X3: Margin-Gated Compact Speculative Tree (`n <= 8`) & Pretrained `DFlash` Readiness (`0.0000` Target KLD)

*Strictly conditional on X0.3 GO Gate!*

### X3.1 — Margin-Gated Compact Speculative Tree (`LLAMA_MTP_COMPACT_TREE=0|1`, default `0`)
- **Why Track T2.1 Failed & How X3.1 Differs:**
  - Track T2.1 ran an unconditional 2-branch `n=10` beam (`dmax=4` × 2 branches = 10 verify tokens), hitting `+38–40%` verify overhead and graph reallocs (`-20%` to `-29%` net `t/s`).
  - X3.1 stays strictly within **`total_verify_tokens <= 8`** (inside RDNA 4 `MMVQ` fast path + Dual-Bus Split-Cold!) and branches **ONLY when `argmax_margin < tau` (`argmax_margin_f32` already exists!)** at a single early low-confidence position `j ∈ {0, 1, 2}`:
    - Example compact shapes (fixed discrete HIP-Graph-friendly token counts `n ∈ {5, 6, 7, 8}`):
      - High confidence (`all margins >= tau`): linear `dmax=4..6` (`n = 5..7`, zero overhead!).
      - Low confidence at position `j` (`margin < tau`): top-1 path of length `4` + **1–2 alternative tokens** at position `j` (verified via tree attention mask + lossless GDN/QSA state snapshot/rollback, `n <= 8` total!).
  - **Verification & Strict Promotion Gate:**
    - Must preserve exact greedy/sampling mathematical equivalence (`0.0000` target KLD, exact greedy SHA-256 on deterministic prompts!).
    - Must achieve `0` HIP-Graph failures (`GGML_CUDA_GRAPH_DEBUG=1`), `< 32,300 MiB` VRAM, and **`>= +2.0%` net `t/s` gain** on BOTH `eval_prod_suite` (6/6) AND `raw_greedy` / `raw_t06` (`d2_coding_audit.py`) on `speed-64k`!
    - If flat/negative (like T2.1), document exact `mean_len` vs `verify_ms` findings in **`handoff_x/results/x3_compact_tree_study.json`** and **cleanly revert all experimental tree code** before X4!

### X3.2 — Pretrained `DFlash` Check (Opportunistic Only — NO Low-ROI `DistillS5`!)
- **Explicit Guardrail:** Do **NOT** spend GPU hours running another plain 1-layer MTP SFT (`DistillS5`) on single-GPU rollouts (Track V's 2.2M-token `DistillS4` already hit single-layer MTP diminishing returns).
- Only if a pretrained external `DFlash` checkpoint for `Qwen3.8-Flash-Next` is provided locally, import via `tools/export_dflash_gguf.py`, validate `6/6` prod + `233K` needle + `gwarm=3650` VRAM reinvestment, and benchmark against Track W `speed-64k`. Otherwise mark X3.2 `skipped (no external checkpoint)` cleanly.

---

## Step X4 — Full 6-Profile Hardened Matrix, Deployment, Patch Sync, Full Verification, Report & Push

1. **Full 6-Profile Hardened Matrix (`handoff_s/run_s3_matrix.py` via `S3_MATRIX_OUT=handoff_x/results/x4_6profile_matrix.json S3_MATRIX_LOG_DIR=/var/tmp/x4_logs` — NEVER overwrite `s3`, `u3`, `v3`, or `w3` matrices!):**
   - Validate all 7 runs (`speed-64k`, `speed-64k s1`, `ctx-160k`, `ctx-256k`, `dual-2x64k`, `quad-4x32k`, `dual-2x128k`) with `GGML_CUDA_GRAPH_DEBUG=1`.
   - Strict ceilings: Peak VRAM `< 32,300 MiB`, Host RSS `<= 37.0 GiB`, `0.0 MiB` swap delta, `0` HIP-Graph failures, all quality booleans PASS (`6/6` prod, `145K` needle, `233K` needle, `98K` key), zero regressions vs Track W. Delete `/var/tmp/x4_logs` immediately after.
2. **Deployment & Authenticated `systemd --user` Smoke Test:**
   - Update `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service`, copy to `/home/asens/.config/systemd/user/strata-disiri-llama.service`, update `scripts/switch_disiri_model.sh`, `systemctl --user daemon-reload`.
   - Start `strata-disiri-llama.service`, run authenticated `POST /v1/chat/completions` (`TRACK_X_SMOKE_OK` with `chat_template_kwargs: {"enable_thinking": false}`, **NEVER print `/home/asens/.config/disiri-llama/api.key`!**), confirm VRAM `< 32,300 MiB` & RSS `<= 37.0 GiB`, then stop cleanly (`inactive`).
3. **Engine Commits, Tag & Patch Sync:**
   - Commit verified wins cleanly on `llama.cpp` `strata-disiri` (separate bit-exact X1 vs X2/X3 commits), tag HEAD as `strata-disiri-track-x`.
   - Run `./scripts/sync_patches.sh`, update patch count in `scripts/setup_llama_cpp.sh`, and rebuild `build-hip` (`llama-server`, `test-backend-ops`, `test-moe-cache-ops`).
4. **All 4 Verification Gates:**
   - Offline audit + C++ sampler gate: `python3 /home/asens/Projects/astra_qwen3.8_flash/handoff_tuv/run_offline.py gate --repo /home/asens/Projects/STRATA --engine /home/asens/Projects/STRATA/llama.cpp`
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops` (`14/14` PASS)
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops` (`CPU`: `MUL_MAT_ID`, `ARGMAX`, `SWIGLU`; `ROCm0`: `TOP_K`, `MUL_MAT`, `MUL_MAT_ID`, `SSM_CONV`, `GET_ROWS`, `ROPE`, `ARGMAX`, `FLASH_ATTN_EXT`)
   - **Full 3-gate bit-exact `./tools/verify_strata_disiri.sh`** (exact golden SHAs across Gates 1, 2, 3: `8d317a45e9a3dc94/ee74d132da05bfc0`, `4c7b066d18d2bcac/f89727d27fbd9e72`, `96602c52ea0bdc2e/ed16f9891ef8a678`, `zc=570`).
5. **Documentation, Hygiene & Push:**
   - Write `/home/asens/Projects/STRATA/handoff_x/results/FINAL_REPORT_X.md`, update `handoff_x/state_x.json` and `README.md`.
   - Verify: `0` running `llama-*` processes, both systemd services `inactive`, `>= 25 GiB` free on `/`, `/var/tmp/x4_logs` and all raw CSVs/logs deleted, zero secrets or `.gguf`/`.imatrix`/`.bin`/`.csv`/`.pt`/`.server.log` staged in `git diff --cached`.
   - Commit on `main`, create annotated tag `track-x-host-bubble-split-dma-tree`, and run `git push origin main --follow-tags`.

---

## Non-Negotiable Safety & Hygiene Rules

1. **GPU Exclusivity:** Always `--device ROCm0` / `HIP_VISIBLE_DEVICES=0`; never touch `ROCm1`.
2. **Services & Process Safety:** Never modify, disable, or start `disiri-llama-server.service`. Leave both services `inactive` and `0` `llama-*` processes running when done. Never use `pkill -f` or `pkill -x llama-server`.
3. **Immutability:** Never modify or delete `DB33-Blend50-Fused`, `IQ3_S`, or any existing `base`/`R1`/`S1`/`S2`/`S3`/`S4`/`Q8`/`DFlash` draft GGUFs. Never modify `.venv`.
4. **Disk & Memory Ceilings:** Keep `>= 25 GiB` free on `/` at all times (never write temp builds/logs to `/tmp`). Continuous peak VRAM `< 32,300 MiB`, Host RSS `<= 37.0 GiB`, `0.0 MiB` swap growth, `0` HIP-Graph failures.
5. **Secrets & Repo Hygiene:** Never print or commit `/home/asens/.config/disiri-llama/api.key`. Never commit `.gguf`, `.imatrix`, `.bin`, `.csv`, `.pt`, or raw `.server.log` files.
6. **Zero-Regression Discipline:** Keep only verified wins that preserve `0.0000` target weight KLD and 100% bit-exact Gate 1–3 golden SHAs; cleanly revert any negative or flat experiment (especially X2.2 or X3.1 if they miss their empirical GO gates!).
