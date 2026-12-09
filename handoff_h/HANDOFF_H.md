# STRATA-DISIRI Track H Handoff: CPU Cold-Band Optimization, Zero-Repack Static Warm VRAM & Long-Context / `2×64K` Dual-Slot

**Date:** 2026-12-09  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `92 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` -> `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-g-perf`, HEAD `4e2a52b`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `20a6a31`, tag `strata-disiri-track-g`, 13 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_h/state_h.json`  
**Zero Downloads Required:** 100% local models & code (`DB33-Blend50`, `IQ3_S`, `MTP-shared-Q8_0`).

---

## Executive Context & Two High-Value Objectives

Track G (`4e2a52b` / `20a6a31`) pushed our flagship production default (`DB33-Blend50` Pure C3, `64K q8_0`, 3-slot ZC, `-72.3%` KLD vs `IQ3_S`) to **`72.83 / 70.43 / 62.33 t/s`** synthetic decode, **`68.02 t/s`** on `eval_prod_suite.py` (6/6 PASS), and **`73.71 t/s`** on 3 held-out coding prompts — while reclaiming **`877 MiB` of VRAM** via `--spec-draft-n-ubatch 256`, leaving **`1,640 MiB` of unused VRAM headroom** (`30,984 MiB` peak out of `32,624 MiB`, `3,842 MiB` free post-init before 3-slot ZC prefill prefetch).

Track H combines two directly connected breakthroughs built on Track G's profiling & VRAM headroom:

1. **Part 1 — Break the Remaining `~163 µs/layer` CPU Cold-Band Bottleneck (`H0 -> H1 -> H2`):**
   - `rocprofv3` in Track G proved that during `DB33-Blend50` decode, GPU `hot_out` (`155 µs`) + overlapped Shared Expert (`55 µs`) takes `210 µs/layer`, while CPU `cold_out` takes `~373 µs/layer` — leaving **`~163 µs/layer` (`~7.8 ms` per MTP verification step, ~30% of decode wall time)** of pure GPU stall waiting for the Ryzen 9 9950X.
   - **Pre-audit discovery #1 (Zero-VRAM win that helps ALL modes):** `ggml_vec_dot_iq3_s_q8_K` in `ggml/src/ggml-cpu/arch/x86/quants.c:3513-3715` is **AVX2-only** (`#if defined(__AVX2__)`) and hardcodes **`assert(nrc == 1)`** (`GGML_TYPE_IQ3_S.nrows = 1` in `ggml/src/ggml-cpu/ggml-cpu.c:365-370`). It completely ignores Zen 5's native 512-bit **AVX-512-VNNI / VBMI** units AND reloads cold `IQ3_S` weight rows up to 4× during `n_tokens = 4` MTP verification!
   - **Pre-audit discovery #2 (Zero-repack Static Warm-in-VRAM Slice):** `tools/pack_dual_band.py:318-332` **already stored `DB33-Blend50`'s `341` cold experts/layer in hottest-first EPF1 order**! Copying the first `K_warm` cold experts (`[0..K_warm-1]`, `~1.97 MiB/expert/layer`) into static `ROCm0` VRAM at startup (`LLAMA_DUAL_BAND_STATIC_WARM_MIB`) moves another `~750–1,325 MiB` of the steepest Zipf-tail experts from DDR5 (`74.7 GB/s`) onto GDDR6 (`640 GB/s`) with **zero GGUF repacking, zero disk usage, zero KLD loss, zero dynamic-cache overhead, and untouched 3-slot ZC prefill**!

2. **Part 2 — Extended Context (`1×96K`, `1×128K`) & Dual-Slot Concurrency (`2×64K`) (`H3 -> H4`):**
   - Because `LLAMA_DUAL_BAND_STATIC_WARM_MIB` is a runtime knob, the **exact same `DB33-Blend50` GGUF** can either spend the `1,640 MiB` headroom on single-user speed (`1×64K` + static warm slice) **OR** spend it on **`1×96K` / `1×128K` single-slot** or **`2×64K` dual-slot** concurrency!

---

## Exact Measured VRAM Budget (`DB33-Blend50`, `ubd=256`) & `2×64K` Viability Math

From `handoff_g/results/g5_pure_c3_64k_ubd256.server.log` (measured `1×64K`, `q8_0` target KV, `f16` draft KV, `DRAFT_UBATCH=256`):

| Buffer (`ROCm0`) | `1×64K` Measured | `1×96K` Projected | `1×128K` Projected | `2×64K` (`-c 131072 -np 2`) Projected |
| :--- | ---: | ---: | ---: | ---: |
| Target model (`DB33` hot + dense) | `23,180.6 MiB` | `23,180.6 MiB` | `23,180.6 MiB` | `23,180.6 MiB` |
| Target KV (`q8_0`, `15.9375 MiB/1K`) | `1,020.0 MiB` | `1,530.0 MiB` | `2,040.0 MiB` | `2,040.0 MiB` |
| Target Recurrent State (DeltaNet, `122.9 MiB/slot`) | `122.9 MiB` | `122.9 MiB` | `122.9 MiB` | `245.8 MiB` |
| Target rotation + compute (`-ub 2048`) | `1,176.2 MiB` | `~1,195 MiB` | `~1,215 MiB` | `~1,225 MiB` |
| Draft model (`MTP-shared-Q8_0`) | `2,647.0 MiB` | `2,647.0 MiB` | `2,647.0 MiB` | `2,647.0 MiB` |
| Draft KV (`f16`, `2.50 MiB/1K`) | `160.0 MiB` | `240.0 MiB` | `320.0 MiB` | `320.0 MiB` |
| Draft compute (`ubd=256`) + `h_nextn` (`+0.04 MiB/slot`) | `180.8 MiB` | `~182 MiB` | `~184 MiB` | `~185 MiB` |
| **Post-init `free_vram` (before prefill prefetch)** | **`3,842.0 MiB`** | **`~3,230 MiB`** | **`~2,620 MiB`** | **`~2,485–2,500 MiB`** |
| **Prefill Async Prefetch (ZC threshold: 3-slot `>2,466.3`, 2-slot `>1,900.2`)** | **3 slots (`1,698 MiB`)** | **3 slots (`1,698 MiB`)** | **3 slots (`1,698 MiB`)** | **Edge of 3-slot (`2,466 MiB`) / Safe 2-slot (`1,132 MiB`)** |
| **Projected Peak VRAM (ceiling `< 32,300 MiB`)** | **`30,984 MiB`** | **`~31,595 MiB`** | **`~32,205 MiB`** | **`~32,320 MiB` (3-slot) / `~31,770 MiB` (2-slot)** |

### Key `2×64K` Conclusions
- **`2×64K` (`-c 131072 -np 2`, `NO_KV_UNIFIED=1`) IS VIABLE on DISIRI's 32 GiB R9700!**
- `h_nextn_dev` (`src/llama-context.cpp:2184`) is `[n_embd_out, n_batch + n_seq_max]`, adding only `+0.04 MiB` for `-np 2`. The only true `-np 2` overhead over `1×128K` is `+122.9 MiB` for the second DeltaNet recurrent state slot (plus `~246 MiB` host RAM per `--ctx-checkpoints 2` slot, trivial on `59.2 GiB` usable RAM).
- With default `q8_0` target KV + `f16` draft KV, `2×64K` lands right on the `2,466.3 MiB` 3-slot zero-copy boundary:
  - If it selects **2-slot ZC** (`1,132 MiB`), Peak VRAM sits comfortably at **`~31,770 MiB`** (`~850 MiB` free headroom, `~1,360–1,415 t/s` prefill).
  - If you want **3-slot ZC** (`~1,480 t/s` prefill) under `< 32,300 MiB` Peak VRAM, test `-ctkd q8_0 -ctvd q8_0` (`-160 MiB` draft KV at `128K`) OR `-ctk q8_0 -ctv q4_0` (`-408 MiB` target V cache, verify KLD parity!).
- **Trade-off to keep explicit:** `2×64K` (`~1,350 MiB`) and Static Warm VRAM (`768–1,280 MiB`) draw from the **same `1,640 MiB` headroom pool** — so Track H produces **selectable runtime profiles** on the same `DB33-Blend50` GGUF (`speed-64k`, `ctx-128k`, `dual-2x64k`) rather than forcing a single compromise.

---

## Pre-Audited C++ & System Targets

1. **CPU `IQ3_S` Vec-Dot & Multi-Row Reuse (`ggml/src/ggml-cpu/arch/x86/quants.c:3513-3715` & `ggml/src/ggml-cpu/ggml-cpu.c:365-370, 1566-1915`):**
   - `build-hip/CMakeCache.txt` has `GGML_NATIVE=ON` (verify in H0 that `quants.c` compiles with `-march=native` defining `__AVX512F__`, `__AVX512BW__`, `__AVX512VNNI__`, `__AVX512VBMI__`).
   - Currently `ggml_vec_dot_iq3_s_q8_K` only compiles an `#if defined(__AVX2__)` path and asserts `nrc == 1` (`.nrows = 1`).
   - Target optimizations:
     1. Add an `#if defined(__AVX512VNNI__) && defined(__AVX512BW__)` kernel in `ggml_vec_dot_iq3_s_q8_K` using 512-bit vector loads/unpacks and `_mm512_dpbusd_epi32`.
     2. Support `nrc == 2` (or `nrc <= 4`, `.nrows = 2` / `4` in `ggml-cpu.c:369`, matching `ggml_compute_forward_mul_mat_id_one_chunk` conventions — audit how `GGML_TYPE_Q4_K` / `GGML_TYPE_Q3_K` or `ggml_compute_forward_mul_mat_id` uses `nrows` / `nc` / `tiled`!) so that when 2–4 tokens in an MTP verify batch (`n_tokens = 4`) route to the same cold expert, its `IQ3_S` weights are unpacked and read from DDR5 **once** instead of `2–4×`!
     3. Benchmark thread count (`-t 8 / 12 / 16 / 20 / 24`) and affinity (`OMP_PROC_BIND=close` vs `spread`, `OMP_WAIT_POLICY=ACTIVE`) on the dual-CCD Ryzen 9 9950X to minimize cross-CCD barrier latency on small `n_tokens = 4` MoE cold ops.

2. **Zero-Repack Runtime Static Warm-in-VRAM Slice (`src/llama-model.cpp`, `src/llama-model.h`, `src/llama-graph.cpp:2601-2827`):**
   - In `DB33-Blend50`, `blk.<i>.ffn_{gate_up,down}_exps_cold.weight` (`ne[2] = 341`) is **already sorted hottest-first** (`tools/pack_dual_band.py:318-332`).
   - Controlled by env var `LLAMA_DUAL_BAND_STATIC_WARM_MIB` (default `0`, safe opt-in until validated):
     - Compute `k_warm` experts/layer fitting inside the requested MiB budget across all 48 layers (`~1.97 MiB / expert / layer` → `k_warm = 8..14` for `757..1,325 MiB`).
     - At load time (or context init on `ROCm0`), copy `[0..k_warm-1]` slices of `ffn_gate_up_exps_cold` and `ffn_down_exps_cold` into a single contiguous static `ROCm0` buffer (`ffn_gate_up_exps_warm`, `ffn_down_exps_warm`), leaving `*_exps_cold` in `ROCm_Host` untouched for 3-slot zero-copy prefill!
     - Precompute two tiny `I32[512]` static maps per layer from `ffn_exp_map_cold`:
       - `ffn_exp_map_warm`: `c >= 0 && c < k_warm ? c : -1`
       - `ffn_exp_map_cold_tail`: `c >= k_warm ? c : -1`
     - In `llm_graph_context::build_moe_ffn()` (`src/llama-graph.cpp:2814-2827`), when `n_tokens <= 32 && cache.slots == nullptr && layer.ffn_down_exps_warm != nullptr`:
       - Compute `hot_out` (GPU), then `warm_out` (GPU, using `ffn_*_exps_warm` + `warm_ids`), then `on_after_hot()` (GPU Shared Expert) — **ALL inside the GPU split overlapping CPU `cold_tail_out` (`ffn_*_exps_cold` + `cold_tail_ids`)**!
       - Merge `experts = ggml_add(ctx0, ggml_add(ctx0, hot_out, warm_out), cold_tail_out)`.
       - Guard `n_tokens > 32` (prefill) to use the existing `hot_out` + full `cold_out` path so 3-slot zero-copy prefill is 100% untouched!

---

## Strict Guardrails

1. **GPU Exclusivity:** Use `--device ROCm0` exclusively.
2. **Untouched Legacy Service:** **NEVER** modify, stop, disable, or restart `disiri-llama-server.service` (`qwen4-opt18-rc1` Vulkan).
3. **Zero Lingering Processes:** Stop every temporary `llama-server` / `llama-perplexity` / `llama-bench` process between steps and before finishing; stop `strata-disiri-llama.service` after any smoke test.
4. **Production Ceilings:**
   - **Host RSS `<= 37.0 GiB`** (zero swap growth).
   - **Peak VRAM `< 32,300 MiB`** (and explicitly record 3-slot vs 2-slot ZC).
   - **`>= 25 GiB` free on `/`** at all times (`92 GiB` free at start).
5. **Zero Downloads:** Do **not** download any model files.
6. **Correctness & Determinism Gate:**
   - H2 (Static Warm Slice) MUST preserve **exact SHA-256 parity** (`96602c52ea0bdc2e` / `ed16f9891ef8a678` / `d383e6a4f092f2d0`) or `<= 1e-5` fp parity with KLD `<= 0.001` vs Track G Pure C3.
   - H1 (AVX-512 `IQ3_S` kernel) MUST pass `test-backend-ops` (`MUL_MAT` / `MUL_MAT_ID` for `IQ3_S`) AND exact SHA-256 or KLD parity (`<= 0.001`) on `verify_strata_disiri.sh`.
7. **Git & Secret Hygiene:** Commit clean atomic C++ patches on `llama.cpp` branch `strata-disiri`, run `./scripts/sync_patches.sh`, verify zero secrets in `git diff --cached`, and push `main` + tag `track-h-cpu-ctx` to `origin`.

---

## Ordered Execution Plan (`H0 -> H1 -> H2 -> H3 -> H4 -> H5`)

### Step H0 — Baseline Sanity, Build Flag Audit & CPU Cold-Band Profiling

1. Confirm clean host state (`pgrep -af 'llama-'`, both services inactive, `>= 90 GiB` free on `/`) and run `/home/asens/Projects/STRATA/tools/verify_strata_disiri.sh --quick`.
2. Verify exact compiler flags used for `ggml/src/ggml-cpu/arch/x86/quants.c` in `/home/asens/Projects/STRATA/build-hip` (`-march=native`, `__AVX512VNNI__`, `__AVX512VBMI__`).
3. Run a fast **CPU Threading & Affinity Sweep** on `DB33-Blend50` Pure C3 `64K` (`bench_h.sh`) with zero code edits:
   - `-t 8` (single CCD!) vs `-t 12` vs `-t 16` (current default) vs `-t 24` vs `-t 32`
   - `OMP_PROC_BIND=close` vs `spread`
   - Capture per-op CPU vs GPU wall time (`rocprofv3` or lightweight timing log on `cold_out` `MUL_MAT_ID`) so we know the exact split between:
     - `IQ3_S` `vec_dot` compute vs DDR5 bandwidth
     - thread-pool barrier / cross-CCD wakeups
     - CPU `gate_up` vs `swiglu` vs `down`

---

### Step H1 — Zen 5 AVX-512-VNNI + Multi-Row `IQ3_S` CPU Cold-Band Kernel

1. Inspect `ggml/src/ggml-cpu/arch/x86/quants.c:3513-3715` (`ggml_vec_dot_iq3_s_q8_K`) and `ggml/src/ggml-cpu/ggml-cpu.c:1566-1915` (`ggml_compute_forward_mul_mat_id`).
2. Implement an `#if defined(__AVX512VNNI__) && defined(__AVX512BW__)` path for `ggml_vec_dot_iq3_s_q8_K` (plus evaluate multi-row `nrc = 2 / 4` weight reuse in `mul_mat_id` when multiple MTP tokens hit the same cold expert).
3. Rebuild `llama-server`, `llama-perplexity`, `test-backend-ops`, `test-moe-cache-ops`:
   ```bash
   PATH="/home/asens/Projects/STRATA/.venv/bin:$PATH" cmake --build /home/asens/Projects/STRATA/build-hip \
     --target llama-server llama-perplexity test-backend-ops test-moe-cache-ops -j 16
   ```
4. Validate numerical correctness on CPU (`test-backend-ops -b CPU -o MUL_MAT_ID` + `MUL_MAT` for `IQ3_S`) and run `bench_h.sh` on `DB33-Blend50` Pure C3 `64K` (`--prompts "512 4096 24576"`) with optimal H0 thread count.
   - **Keep H1** only if it passes `test-backend-ops` AND delivers measurable decode gain (or strictly reduces CPU `cold_out` µs/layer) with exact parity / zero KLD regression.

---

### Step H2 — Zero-Repack Static Warm-in-VRAM Slice (`LLAMA_DUAL_BAND_STATIC_WARM_MIB`)

1. Wire `LLAMA_DUAL_BAND_STATIC_WARM_MIB` in `llama-model.h`, `llama-model.cpp`, and `llama-graph.cpp:2814-2827`:
   - Slice the first `k_warm` hottest experts from `blk.<i>.ffn_{gate_up,down}_exps_cold.weight` into static `ROCm0` VRAM (`ffn_*_exps_warm`) and build `ffn_exp_map_warm` + `ffn_exp_map_cold_tail`.
   - During decode (`n_tokens <= 32`, `cache.slots == nullptr`), run `hot_out` + `warm_out` + `on_after_hot()` (Shared Expert) on GPU overlapping CPU `cold_tail_out`.
   - Keep prefill (`n_tokens > 32`) 100% untouched on `hot_out` + full `cold_out` (`3-slot ZC` preserved!).
   - Also check `llama-context.cpp` prefill prefetch `free_vram` calculation so `3-slot ZC` stays intact (`free_vram > 2,466.3 MiB` after static warm allocation → max static warm with 3-slot ZC at `64K` is `3,842 - 2,466 = ~1,375 MiB`, i.e., `k_warm <= 14`!).
2. Sweep `LLAMA_DUAL_BAND_STATIC_WARM_MIB` at `1×64K` (`bench_h.sh --prompts "512 4096 24576"`):
   - `0 MiB` (H1 control)
   - `768 MiB` (`k_warm ≈ 8`, `~31,750 MiB` peak, 3-slot ZC)
   - `1024 MiB` (`k_warm ≈ 10`, `~32,000 MiB` peak, 3-slot ZC)
   - `1280 MiB` (`k_warm ≈ 13`, `~32,250 MiB` peak, verify `< 32,300 MiB` and 3-slot ZC!)
3. Verify **exact greedy SHA-256 parity** (`96602c52ea0bdc2e` / `ed16f9891ef8a678` / `d383e6a4f092f2d0`) across all warm-slice sizes!

---

### Step H3 — Long-Context (`1×96K`, `1×128K`) & Dual-Slot (`2×64K`) Matrix

With `LLAMA_DUAL_BAND_STATIC_WARM_MIB=0` (keeping H1 CPU speedup active!), run the Part 2 context/concurrency matrix via `bench_h.sh` and `bench_dual_slot.py`:

1. **`1×96K` (`-c 98304 -np 1`, `q8_0`, `ubd=256`):**
   ```bash
   /home/asens/Projects/STRATA/handoff_h/bench_h.sh \
     --label h3_db33_1x96k_q8 --ctx 98304 --parallel 1 --prompts "512 4096 24576 49152"
   ```
2. **`1×128K` (`-c 131072 -np 1`, `q8_0`, `ubd=256`):**
   ```bash
   /home/asens/Projects/STRATA/handoff_h/bench_h.sh \
     --label h3_db33_1x128k_q8 --ctx 131072 --parallel 1 --prompts "512 4096 24576 65536"
   ```
   *(Check exact Peak VRAM vs `32,300 MiB`, 3-slot ZC status, prefill speed at `65K+` tokens, and decode speed at `65K+` tokens!)*
3. **`2×64K` (`-c 131072 -np 2`, `NO_KV_UNIFIED=1`, `64K` dedicated per slot):**
   - **Config A (`q8_0` target KV, `f16` draft KV):**
     ```bash
     /home/asens/Projects/STRATA/handoff_h/bench_h.sh \
       --label h3_db33_2x64k_q8_f16d --ctx 131072 --parallel 2 --no-kv-unified \
       --prompts "512 4096 24576"
     ```
   - **Config B (`q8_0` target KV, `q8_0` draft KV — saves `160 MiB` to guarantee 3-slot ZC if Config A dropped to 2-slot):**
     ```bash
     /home/asens/Projects/STRATA/handoff_h/bench_h.sh \
       --label h3_db33_2x64k_q8_q8d --ctx 131072 --parallel 2 --no-kv-unified \
       --ctkd q8_0 --ctvd q8_0 --prompts "512 4096 24576"
     ```
   - **Config C (Optional, if headroom still tight): `q8_0` K / `q4_0` V (`-ctk q8_0 -ctv q4_0`)** — ONLY consider if KLD check confirms negligible degradation.
4. **Real Dual-Slot Concurrency & Parked-Session Stress (`handoff_h/bench_dual_slot.py`):**
   - Start `DB33-Blend50` in the winning `2×64K` config and test:
     1. **Parked-session latency:** Fill Slot 0 with ~32K–48K tokens, keep it parked, then run a fresh prompt on Slot 1 (verify zero eviction of Slot 0, full single-slot decode speed, Peak VRAM `< 32,300 MiB`, RSS `<= 37.0 GiB`).
     2. **True 2-slot simultaneous decode:** Fire two concurrent 512-token streaming completions on Slot 0 and Slot 1 at the same time — record per-slot t/s, **aggregate t/s**, MTP acceptance under `-np 2`, Peak VRAM, Peak RSS, SwapDelta.

---

### Step H4 — Real-Workload Validation (`eval_prod_suite.py` + 3-Prompt Coding Eval)

1. Run `handoff_d/eval_prod_suite.py` (6/6 PASS) + 3 held-out 640-token coding prompts on:
   - **Candidate 1 (`speed-64k`):** `DB33-Blend50` `1×64K` + H1 CPU opt + H2 optimal `LLAMA_DUAL_BAND_STATIC_WARM_MIB`.
   - **Candidate 2 (`dual-2x64k` / `ctx-128k`):** Winning `2×64K` (or `1×128K`) configuration.
2. **Promotion Decision Gates:**
   - **Promote H1 + H2 (`speed-64k`) as default** if it beats Track G (`68.02 t/s` `eval_prod`, `73.71 t/s` coding, `72.83 / 70.43 / 62.33 t/s` synth) while maintaining 6/6 PASS, 3-slot ZC, Peak VRAM `< 32,300 MiB`, Host RSS `<= 37.0 GiB`, and exact parity.
   - **Expose clean named profiles** in `scripts/launch_strata_disiri.sh` (`PROFILE=speed-64k`, `PROFILE=ctx-128k`, `PROFILE=dual-2x64k`) so switching between max single-user speed, `128K` single-slot, and `2×64K` dual-slot is a 1-env-var change on the same `DB33-Blend50` GGUF!

---

### Step H5 — Service Update, Patch Sync, Full Regression, Report & GitHub Push

1. Update `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service`, and `/home/asens/.config/systemd/user/strata-disiri-llama.service` (`daemon-reload`), run a live authenticated smoke test on `strata-disiri-llama.service`, and stop it cleanly.
2. Commit C++ patches on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-h`, run `/home/asens/Projects/STRATA/scripts/sync_patches.sh`, and update `scripts/setup_llama_cpp.sh` patch count if new patches were added.
3. Run `/home/asens/Projects/STRATA/tools/verify_strata_disiri.sh` (full 3-gate regression) and `HIP_VISIBLE_DEVICES=0 /home/asens/Projects/STRATA/build-hip/bin/test-moe-cache-ops` (14/14 PASS).
4. Write `/home/asens/Projects/STRATA/handoff_h/results/FINAL_REPORT_H.md`, update `handoff_h/state_h.json` and `README.md`.
5. Final audit: zero lingering `llama-*` processes, `disiri-llama-server.service` untouched (`inactive`), `strata-disiri-llama.service` inactive, `>= 25 GiB` free on `/`, zero secrets in `git diff --cached`; commit on `main`, create annotated tag `track-h-cpu-ctx`, and push `git push origin main --follow-tags` to `https://github.com/anpao47/DISIRI_strata_qwen3.8-flash-next`.
