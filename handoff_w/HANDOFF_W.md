# STRATA-DISIRI Track W Handoff: Dual-Bus `DDR5 + PCIe 5.0` Split-Cold MoE Execution & Host-Wait Elimination

**Date:** 2026-12-13  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3: CCD0 cores `0–7`, CCD1 cores `8–15`, dual-channel DDR5-6000 EXPO I `74.66 GB/s` CPU read / `96.0 GB/s` theoretical IMC) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6 `640 GB/s`, PCIe 5.0 x16 `~55.3 GB/s` DMA) · 64 GiB DDR5 (`59.2 GiB` usable) · `73 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` → `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-v-engine-polish-distill-s4`, HEAD `b436200`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `2a0f58b`, tag `strata-disiri-track-v`, **64 commits** over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_w/state_w.json`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_w/bench_w.sh` (plus `/home/asens/Projects/STRATA/handoff_s/run_s3_matrix.py` with `S3_MATRIX_OUT`/`S3_MATRIX_LOG_DIR`, `/home/asens/Projects/STRATA/handoff_d/eval_prod_suite.py`, `/home/asens/Projects/STRATA/handoff_d/d2_coding_audit.py`)  
**Local Assets Ready:** `DB33-Blend50-Fused` (`55 GiB`), `IQ3_S` (`78 GiB`), `MTP-shared-IQ4_NL-exps-Fused` (`1.46 GiB`, default `MTP_DISTILL=0`), `DistillR1`/`S1`/`S2`/`S3`/`S4` (`1.46 GiB` each), `dflash-Qwen3.8-Flash-Next-5L-Q8_0` (`323 MiB`), `MTP-shared-Q8_0` (`2.6 GiB`), `profiles/qwen38_125b_blend50_coding_merged8k.epf1`, `tools/export_dflash_gguf.py`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `handoff_v/results/v0_roofline_bubble_audit.txt`, `handoff_v/results/v1_rocprof_summary.txt`, `handoff_v/results/FINAL_REPORT_V.md`.

---

## Executive Context: Why Dual-Bus Split-Cold Is the #1 Remaining Lever

Track V (`b436200` / `2a0f58b`, 64 patches over `5e01c72`) pushed single-bus RDNA 4 kernels and 1-layer MTP distillation to their practical hardware floors:
- **R9700 GDDR6 (`640 GB/s`):** `MTP draft lm_head (Q4_0)` sits at **`97.7%` peak** (`625.4 GB/s`, `227.0 µs/call`), `MTP blk.48 gate_up` at **`90.6%`** (`579.6 GB/s`), `0.00/c` rocBLAS, `1.00/c` `mul_mat_q` (`0.034 ms/c`), total GPU busy **`23.09 ms/c`**.
- **Zen 5 DDR5 (`74.66 GB/s` EXPO I):** AVX-512-VNNI/VBMI cold-band kernels already saturate **`99.3–100%`** of CPU read bandwidth.
- **#1 Remaining Wall-Time Bottleneck:** The **`8.87 ms/c` host/CPU-cold-wait gap** on `speed-64k` (`27.8%` of total `31.95 ms/c` wall time) and **`6.90 ms/c` CPU `cold_out` wait** on `ctx-256k @ 220K` (`2.2×` larger than all attention, indexer, and top-k kernels combined!).

**Verified Track V Production Baselines (`2a0f58b`, 100% Bit-Exact Gate 1–3 SHAs, `0` HIP-Graph Fails, `0.0 MiB` Swap Δ):**
- **Gate 1 / Gate 2 / Gate 3 (`verify_strata_disiri.sh`):** Gate 1 `81.44 / 90.00 t/s` (`8d317a45e9a3dc94/ee74d132da05bfc0`), Gate 2 `81.42 / 88.46 t/s` (`4c7b066d18d2bcac/f89727d27fbd9e72`), Gate 3 **`96.30 / 94.13 t/s`** (`pp=1,080.6 / 1,604.8`, `33.36 GiB` RSS, `96602c52ea0bdc2e/ed16f9891ef8a678`, `zc=570`).
- **`speed-64k` (default, `gwarm=2640`):** `6/6` prod **`92.69 avg / 103.47 peak`** (`94.59 / 103.12` w/ `s1`), `125.80 / 134.87 t/s` edit/multi-turn, `100.40 t/s` `rocprof` pure decode (`31.95 ms/c` wall, `23.09 ms/c` GPU busy, `8.87 ms/c` host/cold gap), `32,193.7 MiB` VRAM, `35.34 GiB` RSS.
- **`ctx-160k` (`gwarm=1200`):** `144.8K` pp `1,258.9 t/s` / `46.80 t/s` tg (needle PASS), `32,139.5 MiB` VRAM, `32.54 GiB` RSS.
- **`ctx-256k` (`gwarm=1350`):** `6/6` prod **`81.17 avg / 85.96 peak`**, `57K` repo-edit **`92.78 t/s`** (`93.50` w/ `s4`), `233K` needle PASS (`1,221.3 pp / 50.81 tg`), `32,151.7 MiB` VRAM, `33.85 GiB` RSS.
- **`dual-2x64k` (`gwarm=1380`):** combined 2-slot **`145.48 t/s`**, `37.8K` reuse **`78.15 t/s`**, `32,163.7 MiB` VRAM, `34.09 GiB` RSS.
- **`quad-4x32k` (`gwarm=900`):** combined 4-slot **`177.66 t/s`** (wall **`156.33`**), `28.4K` reuse **`94.45 t/s`**, `32,124.6 MiB` VRAM, `33.56 GiB` RSS.
- **`dual-2x128k` (`gwarm=1350`):** combined 2-slot **`147.33 t/s`**, `97.8K` pp `1,284.5 t/s` / **`75.78 t/s`** tg (key PASS), `32,110.4 MiB` VRAM, `32.73 GiB` RSS.

### The Core Hardware Physics Insight (Zen 5 cIOD + PCIe 5.0 + `ROCm_Host`)
With `--load-mode none` (production default), **every `layer.ffn_gate_up_exps_cold` and `layer.ffn_down_exps_cold` tensor is ALREADY resident in contiguous pinned `ROCm_Host` (`hipHostMalloc`) memory**, making it directly accessible to `ROCm0` over PCIe 5.0 x16 (`~55.3 GB/s`) with **zero extra VRAM**.

Today (`llama.cpp/src/llama-graph.cpp:2915-2938`), on each of the 47 split MoE layers:
1. GPU computes `hot_out + warm_out + on_after_hot()` (dense shared expert) and then **sits idle for `150–250 µs`** waiting for the CPU split to finish `cold_out`.
2. Even when a layer hits only **`1–3` cold experts** (common on partially warmed layers!), it still triggers a full CPU split (`mapped_d2h` → OpenMP wakeup/barrier across 16 cores → AVX-512 dequant/GEMV → `mapped_h2d` → GPU resume).
3. On Ryzen 9 9950X, CPU DDR5 reads traverse 2× GMI3 Infinity Fabric links (`~74.66 GB/s` cap), whereas PCIe 5.0 x16 enters the **cIOD memory controller directly** (toward the `96.0 GB/s` dual-channel DDR5-6000 theoretical ceiling), AND the GPU executes `IQ3_S`/`IQ3_XXS`/`IQ2_S` dequantization at `> 500 GB/s` compute rate with zero CPU-side unpack overhead or CCD straggler tail.

**Crucial Systems Discipline:** Both CPU and PCIe 5.0 ultimately share the physical DDR5 IMC! Therefore, **Step W0 MUST first measure the exact simultaneous `CPU DDR5 + GPU PCIe 5.0` aggregate IMC bandwidth and per-expert latency on DISIRI** before writing any scheduler/graph code, and branch cleanly based on measured physics.

Track W executes in four phases: **`W0` (Hardware IMC & Cold-Wait Attribution) → `W1` (Dual-Bus Split-Cold & Host-Bubble Engine) → `W2` (6-Profile Live A/B, KLD Parity & `ADAPTIVE_WARM` Synergy) → `W3` (Hardened Matrix, Deployment, Verification & Push)**.

---

## Step W0 — Clean Host Check + Dual-Bus IMC Microbenchmark & Cold-Wait Audit (MANDATORY GO/NO-GO)

1. Verify clean host state:
   - `ROCm0` exclusive, `0` running `llama-*` processes, both `strata-disiri-llama.service` and `disiri-llama-server.service` `inactive`, `>= 25 GiB` free on `/`.
2. **W0.1 — Standalone Dual-Bus IMC & PCIe 5.0 Cold-Expert Microbenchmark (`/var/tmp/w0_bench/dual_bus_imc_bench`, delete `/var/tmp/w0_bench` after W0!):**
   - Allocate a `~2 GiB` contiguous `hipHostMalloc` (`ROCm_Host`) slab populated with real `IQ3_S`/`IQ3_XXS`/`IQ2_S` expert-sized blocks (`~1.0–1.5 MiB` per expert: `gate_up [2560, 1280]` + `down [640, 2560]`).
   - Measure **4 exact operating points** across `n_tokens in {1, 5, 8, 12}` and `k_cold_unique in {1, 2, 4, 8, 12, 16, 24}`:
     1. **CPU-only baseline:** 16-thread Zen 5 AVX-512 reading `k` experts from `ROCm_Host` (`GB/s` and `µs/layer`).
     2. **GPU-only direct zero-copy (`ROCm_Host` mapped pointer):** R9700 `mul_mat_vec_q_moe`-equivalent kernel reading `k` experts directly over PCIe 5.0 (`GB/s` and `µs/layer`, watching for PCIe read amplification when `n=5..12`!).
     3. **GPU-only sequential DMA stage → VRAM compute (`16–32 MiB` VRAM scratch ring):** `hipMemcpyAsync` / 32-block `cache_fill` (`~55 GB/s` sequential read of each unique cold expert ONCE) + VRAM GEMV (`~640 GB/s`) — compare directly against (2) for `n=1, 5, 8, 12`!
     4. **Simultaneous Dual-Bus (`CPU (1-α)k + GPU αk`):** Sweep `α ∈ {0.10, 0.20, 0.30, 0.40, 0.50}` (both direct zero-copy AND staged DMA) to measure:
        - **Aggregate DDR5 IMC bandwidth (`GB/s` vs `74.66 GB/s` CPU-only baseline)**,
        - **Wall-clock speedup (`%`) per layer vs CPU-only**, and
        - **Low-miss break-even `K_gpu_only`:** maximum `k_cold_unique` where GPU-only beats CPU-only + split overhead!
3. **W0.2 — Live Cold-Wait & `k_cold_unique` Distribution Audit:**
   - Capture per-layer `k_cold_unique` histogram + exact `B2` (CPU `cold_out` compute time) vs `B3` (OpenMP wakeup / `mapped_d2h` spin / HIP-Graph chunk dispatch overhead) across `speed-64k dmax=4`, `ctx-256k @ 57K`, and `quad-4x32k`.
   - Save complete W0 audit to **`handoff_w/results/w0_dual_bus_imc_audit.txt`** (delete raw CSVs and `/var/tmp/w0_bench` immediately!).
4. **W0 Empirical Decision Matrix:**
   - **Branch A (Dual-Bus IMC Scaling `>= +8%` aggregate BW OR GPU beats CPU for `k <= K`):** Implement full **W1.1** (Dual-Bus Split-Cold with dynamic `topk_moe_cuda` partitioner + low-miss CPU-split bypass, using whichever GPU read path — direct zero-copy vs `16–32 MiB` sequential DMA staging — won in `W0.1`!) + **W1.2** (bit-exact host-bubble trim).
   - **Branch B (Strict IMC Contention — CPU+GPU aggregate `<= 77 GB/s` on heavy layers, no simultaneous BW gain):** Do NOT ship a net-negative concurrent split on heavy layers; focus **W1.1** strictly on **Low-Miss Zero-Split GPU Cold Bypass** (`k_cold_unique <= K_gpu_only`, eliminating CPU wakeup/split overhead on light layers) + **W1.2** (bit-exact host-bubble/OpenMP/spin trim) + **W1.3** (compact `256–512 MiB` PCIe 5.0 in-graph LRU cold-miss cache on top of global warm allocator if VRAM permits).

---

## Pillar 1 — Workstream W1: Dual-Bus Split-Cold & Host-Bubble Engine (`0.0000` Target KLD)

**Non-Negotiable Bit-Exactness & Governance Rule:**
- Moving a cold expert from CPU AVX-512 (`quants.c`) to GPU HIP (`mmvq.cu`) uses the exact same dequantized weights (**`0.0000` target KLD**), but CPU vs GPU FP32 reduction order can differ by 1 ULP on tied logits.
- Therefore:
  - **Every bit-exact host/scheduler win (`W1.2`)** MUST preserve **100% bit-exact Gate 1–3 golden SHAs** unconditionally.
  - **GPU Split-Cold (`W1.1`)** MUST be cleanly gated behind **`LLAMA_DUAL_BAND_SPLIT_COLD`** (default `0` in bare `llama-server` / `verify_strata_disiri.sh`, so Gate 1–3 golden SHAs remain **100% bit-exact**), with explicit CLI/env promotion in `scripts/launch_strata_disiri.sh` ONLY if it clears W2's strict throughput + KLD parity (`<= 0.0005` mean KLD) + VRAM + `0` HIP-Graph-failure gates!

### W1.1 — Dual-Bus Split-Cold Engine (`src/llama-graph.cpp`, `ggml/src/ggml-cuda/topk-moe.cu`, `ggml/src/ggml-cuda/mmvq.cu`, `ggml/src/ggml-backend.cpp`)
Design cleanly around the winning transport measured in `W0.1`:
1. **Transport Path (Select Winner from `W0.1`):**
   - **Option 1 (Direct Zero-Copy `ROCm_Host` `MUL_MAT_ID` — `0 MiB` extra VRAM):** Expose GPU-mapped device pointers for `ROCm_Host` `ffn_gate_up_exps_cold` / `ffn_down_exps_cold` to `ROCm0` `mul_mat_vec_q_moe` (only for decode `n_tokens <= 16`, preserving contiguous prefill untouched).
   - **Option 2 (Sequential DMA Scratch Ring `16–32 MiB` VRAM — avoids PCIe read amplification at `n=5..12`):** Single 32-block sequential PCIe 5.0 gather kernel (`~55 GB/s`, modeled directly on `ggml_internal_cache_fill_multi`) copies only the `k_gpu` unique cold experts assigned to GPU into a tiny fixed `16–32 MiB` VRAM scratch buffer, then runs standard `640 GB/s` VRAM `mul_mat_vec_q_moe` over the compact `[0..k_gpu)` slots!
2. **Dynamic Per-Layer Partitioner inside `topk_moe_cuda` (Zero Extra Launch, HIP-Graph Safe):**
   - Inside `topk_moe_cuda` (which already maps `hot_ids`, `warm_ids`, `cold_ids` in `Patch 0036`), partition the non-`-1` entries of `cold_ids` into two fixed-shape `[n_expert_used, n_tokens]` outputs:
     - `cold_gpu_ids` (assigned to `ROCm0` — executed right after `hot_out + warm_out + shexp` inside the GPU split, overlapping with CPU `cold_out`!), and
     - `cold_cpu_ids` (assigned to CPU — mirrored via existing `mapped_d2h`!).
   - Deduplicate by expert ID inside shared memory (`<= 40` entries for `n_tokens=5, n_used=8`) so the same cold expert is NEVER split across both CPU and GPU (strict disjointness + zero redundant PCIe/DDR5 reads!).
   - Controllable env knobs:
     - `LLAMA_DUAL_BAND_SPLIT_COLD=0|1` (master enable, default `0` in `llama-server`)
     - `LLAMA_DUAL_BAND_SPLIT_COLD_PCT=25` (target fraction of unique cold experts routed to GPU, tuned per `W0.1`)
     - `LLAMA_DUAL_BAND_SPLIT_COLD_MAX_BYPASS=2` (if `k_cold_unique <= K`, route **100%** to GPU and fill `cold_cpu_ids` with `-1` so CPU takes the `0`-work early-exit!)
     - `LLAMA_DUAL_BAND_SPLIT_COLD_MIN_EXPERTS=0` (optional floor/ceiling per layer)
3. **Graph Wiring (`src/llama-graph.cpp:2915-2938`):**
   - Execute `hot_out` → `warm_out` → `on_after_hot()` (shared expert) → **`cold_gpu_out`** on `ROCm0` while CPU concurrently executes `cold_cpu_out` on `cold_cpu_ids`, then fuse/accumulate `hot_out + cold_gpu_out + cold_cpu_out` inside the existing `moe_weighted_reduction` path (keeping total HIP-Graph capture 100% static and `0` graph fails!).
4. **Unit & Parity Gate:**
   - Add targeted unit test / `test-backend-ops` validation for any modified `topk_moe_cuda` / `mmvq` / DMA-gather kernel.
   - Verify `0` HIP-Graph failures (`GGML_CUDA_GRAPH_DEBUG=1`) across `n_tokens = 1..12`.
   - Verify `llama-perplexity` / logit KLD vs `LLAMA_DUAL_BAND_SPLIT_COLD=0` is **`<= 0.0005`** (`0.0000` target KLD) and `6/6` `eval_prod_suite` + `233K` needle PASS!

### W1.2 — Bit-Exact Host-Side Split-Bubble & OpenMP Wakeup Trim (`ggml-backend.cpp`, `ggml-cpu.c`, `quants.c`)
Attack every microsecond of non-bandwidth host bubble exposed in `W0.2` while preserving **100% bit-exact Gate 1–3 golden SHAs**:
1. **Zero-Work CPU Split Fast-Path (`all cold_cpu_ids == -1`):** Verify whether the CPU split currently wakes all 16 OpenMP/ggml threads before discovering all IDs are `-1`! If so, check the tiny `[n_used, n_tokens]` `cold_ids` buffer (40–96 int32s = `160–384 B`, already in L1/ROCm_Host!) on the main thread *before* dispatching the 16-thread barrier, short-circuiting straight to zeroing/skipping in `< 0.5 µs`!
2. **Threadpool / Spin-Wait & `mapped_d2h` Poll Latency:** Benchmark `OMP_WAIT_POLICY=ACTIVE` / `ggml_threadpool` spin threshold vs default across `speed-64k`, `dual-2x64k`, and `quad-4x32k` (watching CPU power/thermals and verifying zero regression on multi-slot profiles!).
3. **Small-`k` (`1..4` Cold Experts) CCD Scheduling:** Audit `GGML_MMID_CCD_GROUPS` behavior when a layer has only `1–4` unique cold experts (avoid cross-CCD wakeups or under-partitioned rows across 16 cores when `k_cold < 8`).
4. **Post-W1 `rocprofv3` Summary:** Save to **`handoff_w/results/w1_rocprof_summary.txt`** (delete all raw CSVs immediately!) proving exact reduction in `host/bubble gap` (`8.87 ms/c` baseline on `speed-64k` and `6.90 ms/c` CPU cold wait on `ctx-256k @ 220K`).

---

## Pillar 2 — Workstream W2: Controlled Multi-Profile A/B, KLD Audit & `ADAPTIVE_WARM=1` Synergy

1. **W2.1 — Controlled A/B Across Cold-Heavy & Speed Profiles (`handoff_w/results/w2_split_cold_ab.json`):**
   - Sweep `SPLIT_COLD_PCT` / `MAX_BYPASS` (using W0.1's sweet spot) across:
     - `speed-64k` (`eval_prod_suite` 6/6, `raw_greedy`, `raw_t06`, `code_edit`, `bench_w.sh` 3-prompt)
     - `ctx-256k` (`6/6` prod, `57K` repo-edit, `233K` needle PASS)
     - `quad-4x32k` (`4`-slot combined decode + `28.4K` reuse)
     - `dual-2x128k` (`2`-slot combined decode + `97.8K` parked reuse)
   - Run **exact target KLD / perplexity check** (`LLAMA_DUAL_BAND_SPLIT_COLD=0` vs `1` on unseen text, must be **`<= 0.0005` mean KLD / identical PPL within `1e-4`**).
2. **W2.2 — `ADAPTIVE_WARM=1` + `Split-Cold` Synergy & Persistent EPF1 Check:**
   - Measure 20-turn `speed-64k` coding and 4-turn `ctx-256k` `57K` repo-edit combining `ADAPTIVE_WARM=1` + `Split-Cold` (`handoff_w/results/w2_adaptive_synergy.json`).
   - Confirm `0.0 MiB` VRAM creep, `< 20 ms` rebalance latency, and `0` HIP-Graph failures.
3. **Strict Track W Promotion Gate:**
   - **Bit-exact wins (`W1.2`):** Always enabled by default (100% Gate 1–3 golden SHA parity).
   - **Dual-Bus Split-Cold (`W1.1`):**
     - Promote to default in `scripts/launch_strata_disiri.sh` (per-profile tuned `PROF_SPLIT_COLD*`, while keeping `llama-server` bare default `=0` so `verify_strata_disiri.sh` Gate 1–3 stays 100% bit-exact!) ONLY if it delivers **`>= +3.0%` verified speedup on `ctx-256k` / `quad-4x32k` / `dual-2x128k` OR `>= +2.0%` on `speed-64k`**, with **zero regressions on any of the 6 profiles**, **`<= 0.0005` KLD**, **`< 32,300 MiB` VRAM**, **`<= 37.0 GiB` RSS**, **`0.0 MiB` swap Δ**, and **`0` HIP-Graph failures**.
     - Otherwise expose cleanly as opt-in `SPLIT_COLD=1` in `scripts/launch_strata_disiri.sh` (or revert cleanly if flat/negative!).

---

## Step W3 — Full 6-Profile Hardened Matrix, Deployment, Patch Sync, Full Verification, Report & Push

1. **Full 6-Profile Hardened Matrix (`handoff_s/run_s3_matrix.py` via `S3_MATRIX_OUT=handoff_w/results/w3_6profile_matrix.json S3_MATRIX_LOG_DIR=/var/tmp/w3_logs` — NEVER overwrite `s3`, `u3`, or `v3` matrices!):**
   - Validate all 7 runs (`speed-64k`, `speed-64k s1`, `ctx-160k`, `ctx-256k`, `dual-2x64k`, `quad-4x32k`, `dual-2x128k`) with `GGML_CUDA_GRAPH_DEBUG=1`.
   - Strict ceilings: Peak VRAM `< 32,300 MiB`, Host RSS `<= 37.0 GiB`, `0.0 MiB` swap delta, `0` HIP-Graph failures, all quality booleans PASS (`6/6` prod, `145K` needle, `233K` needle, `98K` key). Delete `/var/tmp/w3_logs` immediately after.
2. **Deployment & Authenticated `systemd --user` Smoke Test:**
   - Update `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service`, copy to `/home/asens/.config/systemd/user/strata-disiri-llama.service`, update `scripts/switch_disiri_model.sh`, `systemctl --user daemon-reload`.
   - Start `strata-disiri-llama.service`, run authenticated `POST /v1/chat/completions` (`TRACK_W_SMOKE_OK`, **NEVER print `/home/asens/.config/disiri-llama/api.key`!**), confirm VRAM `< 32,300 MiB` & RSS `<= 37.0 GiB`, then stop cleanly (`inactive`).
3. **Engine Tag & Patch Sync:**
   - Tag `llama.cpp` `strata-disiri` HEAD as `strata-disiri-track-w`.
   - Run `./scripts/sync_patches.sh` and update patch count in `scripts/setup_llama_cpp.sh`.
4. **All 4 Verification Gates:**
   - Offline audit + C++ sampler gate: `python3 /home/asens/Projects/astra_qwen3.8_flash/handoff_tuv/run_offline.py gate --repo /home/asens/Projects/STRATA --engine /home/asens/Projects/STRATA/llama.cpp`
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops` (`14/14` PASS)
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops` (`CPU`: `MUL_MAT_ID`, `ARGMAX`; `ROCm0`: `TOP_K`, `MUL_MAT`, `MUL_MAT_ID`, `SSM_CONV`, `GET_ROWS`, `ROPE`, `ARGMAX`, `FLASH_ATTN_EXT`)
   - **Full 3-gate bit-exact `./tools/verify_strata_disiri.sh`** (exact golden SHAs across Gates 1, 2, 3: `8d317a45e9a3dc94/ee74d132da05bfc0`, `4c7b066d18d2bcac/f89727d27fbd9e72`, `96602c52ea0bdc2e/ed16f9891ef8a678`, `zc=570`).
5. **Documentation, Hygiene & Push:**
   - Write `/home/asens/Projects/STRATA/handoff_w/results/FINAL_REPORT_W.md`, update `handoff_w/state_w.json` and `README.md`.
   - Verify: `0` running `llama-*` processes, both systemd services `inactive`, `>= 25 GiB` free on `/`, `/var/tmp/w0_bench`, `/var/tmp/w3_logs`, and all raw CSVs/logs deleted, zero secrets or `.gguf`/`.imatrix`/`.bin`/`.csv`/`.pt`/`.server.log` staged in `git diff --cached`.
   - Commit on `main`, create annotated tag `track-w-dual-bus-split-cold`, and run `git push origin main --follow-tags`.

---

## Non-Negotiable Safety & Hygiene Rules

1. **GPU Exclusivity:** Always `--device ROCm0` / `HIP_VISIBLE_DEVICES=0`; never touch `ROCm1`.
2. **Services & Process Safety:** Never modify, disable, or start `disiri-llama-server.service`. Leave both services `inactive` and `0` `llama-*` processes running when done. Never use `pkill -f` or `pkill -x llama-server`.
3. **Immutability:** Never modify or delete `DB33-Blend50-Fused`, `IQ3_S`, or any existing `base`/`R1`/`S1`/`S2`/`S3`/`S4`/`Q8`/`DFlash` draft GGUFs. Never modify `.venv`.
4. **Disk & Memory Ceilings:** Keep `>= 25 GiB` free on `/` at all times (never write temp builds/logs to `/tmp`). Continuous peak VRAM `< 32,300 MiB`, Host RSS `<= 37.0 GiB`, `0.0 MiB` swap growth, `0` HIP-Graph failures.
5. **Secrets & Repo Hygiene:** Never print or commit `/home/asens/.config/disiri-llama/api.key`. Never commit `.gguf`, `.imatrix`, `.bin`, `.csv`, `.pt`, or raw `.server.log` files.
6. **Zero-Regression Discipline:** Keep only verified wins that preserve `0.0000` target KLD and 100% bit-exact Gate 1–3 golden SHAs; cleanly revert any negative or flat experiment.
