# STRATA-DISIRI Track F Handoff: Upstream In-Graph MoE Cache (`ade3100`) Integration & Hybrid Dual-Band Decode Breakthrough

**Date:** 2026-12-09  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `93 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` -> `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `rebase-b13119`, HEAD `75d76d5`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `1d4e44b`, tag `strata-disiri-b13119`, 11 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_f/state_f.json`  
**Zero Downloads Required:** 100% local models & code (`DB33-Blend50`, `IQ3_S`, `MTP-shared-Q8_0`).

---

## Executive Context & Breakthrough Opportunity

Our recent rebase onto upstream `llama.cpp` `5e01c72` (`b13119`) pulled in **`ade3100` (`moe-cache : look up and fill the cache within the graph`, `#33963`)**:
- When host experts reside in pinned device-host memory (`--load-mode none` → `ROCm_Host`) **and** `--moe-cache-cpu-share 0` (no CPU miss split), `llama_moe_cache` runs **cache lookup (`cache_assign`), LRU bookkeeping (`cache_book`), and async PCIe miss copy (`cache_fill`) entirely on the GPU inside the HIP graph** for `ubatch <= 8` — eliminating the per-layer GPU→CPU `dtoh+sync` round-trip (`~500 µs/layer`) and unlocking **full HIP Graph capture** across dynamic cache decode!
- It also uses a **two-pass GPU execution** (`cache.slots` for in-cache hits overlapped with async PCIe 5.0 `55.9 GB/s` miss copy, followed by `cache.slots_miss` for the freshly copied misses).

### Why This Re-Opens Hybrid Dual-Band & Pure Dynamic Cache on DISIRI
1. **In Track D2**, Hybrid Dual-Band (`--moe-cache-mib 1024/1536 --moe-cache-cpu-share 0.95`) lost to Pure C3 by `-1.8 to -2.0 t/s` **solely** because `--moe-cache-cpu-share 0.95` forced host-side `copy()` with a `500 µs/layer` `dtoh+sync` stall (`17.2 s` wasted over 3 prompts).
2. **Our current flagship `DB33-Blend50`** (`33.4%` `UD-IQ4_XS` hot VRAM + `66.6%` `IQ3_S` cold `ROCm_Host`, `-72.3%` KLD vs `IQ3_S`):
   - **Already** stores its `66.6%` cold experts in contiguous pinned `ROCm_Host` (`--load-mode none`), satisfying `supports_in_graph(g)` out of the box!
   - **Already** has **`~763 MiB` spare VRAM** at `64K q8_0` (`31,861 MiB` peak, `3,136 MiB` free post-init) and **`~1,690 MiB` spare VRAM** at `16K–32K q8_0` (`30,933 MiB` peak, `4,066 MiB` free post-init)!
   - By wiring `ade3100`'s in-graph GPU cache over `*_exps_cold` (`--moe-cache-cpu-share 0`), **every decode step runs 100% on GPU inside HIP Graphs** (`hot_out` + `warm_hits` + overlapped PCIe 5.0 `warm_misses`) with **zero CPU sync stalls**, potentially pushing real coding & synthetic decode from **`65.7–70.7 t/s` → `78–95+ t/s`** while keeping `DB33-Blend50`'s `-72.3%` KLD quality and `3-slot zero-copy` prefill!
3. **Pure `IQ3_S` Dynamic Cache (`--load-mode none --moe-cache-cpu-share 0`)** can also be benchmarked immediately with **zero C++ edits** to establish the upstream `ade3100` in-graph ceiling on R9700 + PCIe 5.0 x16!

### Starting Baselines (`HEAD=1d4e44b` on `5e01c72` / `b13119`)
- **`DB33-Blend50` Pure C3 (`16K p=1 q8_0`, `n_max=3`):** `1,260.7 / 1,508.7 t/s` pp | `70.67 / 68.50 t/s` tg | `33.18 GiB` RSS | `30,933 MiB` VRAM | `570/570` ZC | SHA `96602c52ea0bdc2e` / `ed16f9891ef8a678`.
- **`DB33-Blend50` Pure C3 (`64K p=1 q8_0`, `n_max=3`, Prod Default):** `1,260.1 / 1,508.5 / 1,257.5 t/s` pp (`962 / 7.7K / 46.8K`) | `70.39 / 67.93 / 60.58 t/s` tg | `65.66 t/s` avg on 6/6 `eval_prod_suite.py` | `33.63 GiB` RSS | `31,861 MiB` VRAM (`763 MiB` headroom).
- **`Control D` Dynamic Cache (`22272 MiB`, `mmap`, `cpu-share 0.95`, `n_max=3`):** `701.5 / 1,064.0 t/s` pp | `67.84 / 74.41 t/s` tg | `33.74 GiB` RSS | `32,523 MiB` VRAM.

---

## Pre-Audited C++ Findings (Exact Lines to Modify in F2)

A pre-handoff code audit of `ade3100` revealed **3 exact integration points** required for **In-Graph Hybrid Dual-Band** (skipping any one of them will either fail silently or cause `hipErrorIllegalAddress`):

1. **Negative-ID Guard in `ggml/src/ggml-cuda/internal-ops.cu` (`cache_assign`, lines `248–336`):**
   - In Dual-Band, `cold_ids` maps original router IDs `[0..511]` to `[0..340]` for cold experts and **`-1` for the 171 hot VRAM experts**.
   - Upstream `cache_assign` currently assumes `ids[i] >= 0` on lines `251` (`s_slot[e] = map[e]`), `260` (`if (s_first[e] == 0)`), and `331` (`s_slot[e]`).
   - **Exact Fix (3 guards in `cache_assign`):**
     - Line `251`: `if (e >= 0) { s_slot[e] = map[e]; }`
     - Line `260`: `if (e >= 0 && s_first[e] == 0) { ... }`
     - Line `330`: `if (e < 0) { dst[i] = -1; dst[2*n_ids + i] = -1; dst[3*n_ids + i] = -1; continue; }`
   - *(Verified: `cache_book` only iterates `s_uniq` entries which are all `>= 0`, and `cache_fill` only copies where `dst[n_ids + i] >= 0`.)*

2. **Pass `cold_ids` & Delegate to `moe_cache->build_experts(...)` in `src/llama-graph.cpp` (lines `2606–2610` and `2778–2801`):**
   - Currently line `2609` passes raw `selected_experts` (`[0..511]`) into `moe_cache->build_lookup(..., { ffn_*_exps_cold }, selected_experts)` — which is out of bounds for `g.dev.map` (`ne[0] = 341`)!
   - Currently lines `2786–2800` manually evaluate only `cache.slots` and `cache.cpu_ids`, **ignoring `cache.slots_miss`** (the second pass of `ade3100`'s in-graph fill!).
   - **Exact Fix:**
     - Compute `ids_flat` and `cold_ids` (`ggml_get_rows(ctx0, layer.ffn_exp_map_cold, ids_flat)`) **before** `moe_cache->build_lookup(...)` when `is_dual_band` is true, and pass **`cold_ids`** to `moe_cache->build_lookup(...)`!
     - In `if (cache.slots != nullptr)` under `if (is_dual_band)`: compute `hot_out` from `hot_ids`, then compute `cold_out` by calling **`moe_cache->build_experts(*this, cache, cur, selected_experts, cold_builder, &cold_builder)`** (exact same pattern as lines `2815–2818`, using `layer.ffn_*_exps_cold` inside `cold_builder`)! That automatically handles **in-graph two-pass (`slots` + `slots_miss`)**, host-side single-pass (`slots`), AND CPU-share (`slots` + `cpu_ids`)!
     - **Important check:** verify `llama-moe-cache.cpp` host-side `copy()` / `plan()` (when `in_graph == false`, e.g. `--moe-cache-cpu-share 0.95` or `ubatch` 9..32) also handles `cold_ids` (`-1` for hot experts, `[0..340]` for cold experts) cleanly without double-mapping via `ffn_exp_map_cold`! Inspect `copy()` in `llama-moe-cache.cpp` before editing so both `in_graph=true` and `in_graph=false` stay 100% consistent.

3. **Verify Pre-Warm Sync (`g.dev.host_newer`) & `n_slots` Floor in `src/llama-moe-cache.cpp`:**
   - Check that after startup pre-warming (`prewarm_from_profile` or hottest-first cold pre-warm in Hybrid Dual-Band), `g.dev.host_newer = true` is set so `upload(g)` mirrors the pre-warmed slots into `g.dev.{map,lru,crf,last_use}` before the first in-graph step!
   - Also check `LLAMA_MOE_CACHE_IN_GRAPH` log line (`ubatches of up to 8 tokens look up and fill the cache within the graph`) and whether `ggml-cuda/internal-ops.cu` runs cleanly on ROCm `gfx1201` (`wave32` — note `WARP_SIZE` / `__ballot_sync(0xffffffff, ...)` / `__shfl_xor_sync` in `internal-ops.cu`!). Verify no HIP warp-mask or `pdl_sync` issues on `gfx1201`!

---

## Strict Guardrails

1. **GPU Exclusivity:** Use `--device ROCm0` exclusively.
2. **Untouched Legacy Service:** **NEVER** modify, stop, disable, or restart `disiri-llama-server.service` (`qwen4-opt18-rc1` Vulkan).
3. **Zero Lingering Processes:** Stop every temporary `llama-server` / `llama-perplexity` / `llama-bench` process between steps and before finishing.
4. **Memory, VRAM & Disk Ceilings:**
   - **Host RSS `<= 37.0 GiB`** (zero swap growth) for any production-candidate Dual-Band config! *(Note: in F1, the exploratory pure-`IQ3_S` `--load-mode none` test allocates `46.8 GiB` in `ROCm_Host` — verify available RAM `>= 52 GiB` before running it and keep it exploratory-only, NEVER exceeding swap or OOMing!)*
   - **Peak VRAM `< 32,300 MiB`** for production-candidate configs.
   - **`>= 25 GiB` free on `/`** at all times (`93 GiB` free at start).
5. **Zero Downloads:** Do **not** download any model files.
6. **Keep `llama.cpp` Patches & GitHub Synced:** Commit clean, atomic C++ changes on `llama.cpp` branch `strata-disiri`, run `./scripts/sync_patches.sh` before committing `/home/asens/Projects/STRATA`, verify zero secrets, and push `main` + tag to `origin`.

---

## Ordered Execution Plan (`F0 -> F1 -> F2 -> F3 -> F4 -> F5`)

### Step F0 — Baseline Verification & `internal-ops.cu` HIP Verification

1. Confirm clean system state (`pgrep -af 'llama-'`, `disiri-llama-server.service` inactive, `strata-disiri-llama.service` inactive, `93 GiB` free on `/`).
2. Run `/home/asens/Projects/STRATA/tools/verify_strata_disiri.sh --quick` to confirm clean starting baseline on `HEAD=1d4e44b`.
3. Inspect `llama-moe-cache.cpp` (`copy()`, `build_lookup()`, `prewarm_*`, `upload()`, `supports_in_graph()`) and `ggml/src/ggml-cuda/internal-ops.cu` to verify `gfx1201` HIP compatibility (`WARP_SIZE`, `__ballot_sync`, `hipMemcpyAsync` / host-pointer reads in `cache_fill`).

---

### Step F1 — Zero-Edit Benchmark of Upstream `ade3100` In-Graph MoE Cache on `IQ3_S`

**Why Before Editing C++:** Immediately verifies whether upstream `ade3100` (`#33963`) works out-of-the-box on **ROCm 7.13 HIP (`gfx1201`)** on DISIRI — proving HIP kernel correctness, exact parity, and measuring the raw in-graph GPU cache speed on PCIe 5.0 x16 before touching a single line of C++!

**Commands (via `handoff_f/bench_f.sh`):**
1. **In-Graph GPU Cache on `IQ3_S` (`21504 MiB`, `--load-mode none`, `--moe-cache-cpu-share 0`, `n_max=3`):**
   ```bash
   /home/asens/Projects/STRATA/handoff_f/bench_f.sh \
     --label f1_iq3s_ingraph_21504_n3 --mode iq3s-ingraph --cache-mib 21504 --ctx 16384 --draft-max 3
   ```
   *(Verify log prints `ubatches of up to 8 tokens look up and fill the cache within the graph`! Check exact greedy output quality, `decode_tps`, `prompt_tps`, `RSS`, `VRAM`, and compare against Control D `74.4 t/s` and Control P `72.1 t/s`!)*
2. **A/B Off Switch (`LLAMA_MOE_CACHE_IN_GRAPH=0`, same flags):**
   ```bash
   LLAMA_MOE_CACHE_IN_GRAPH=0 /home/asens/Projects/STRATA/handoff_f/bench_f.sh \
     --label f1_iq3s_hostgraph_21504_n3 --mode iq3s-ingraph --cache-mib 21504 --ctx 16384 --draft-max 3
   ```
3. If `f1_iq3s_ingraph` works and is fast, also test **`n_max=4`** (`f1_iq3s_ingraph_21504_n4`) since zero `dtoh+sync` + full HIP Graphs may shift optimal MTP depth!

*(Note: Watch RSS on `IQ3_S --load-mode none` — all 46.8 GiB of experts allocate in `ROCm_Host` so RSS will be `~47–50 GiB`, which fits inside `59.2 GiB` usable RAM for this 60-second exploratory benchmark, while staying strictly exploratory and never replacing `DB33-Blend50`'s `33.6 GiB` RSS production model!)*

---

### Step F2 — Wire In-Graph MoE Cache (`ade3100`) into Hybrid Dual-Band (`DB33-Blend50`)

**Goal:** Enable `DB33-Blend50` (`33.4% UD-IQ4_XS` permanent VRAM + `66.6% IQ3_S` contiguous `ROCm_Host`) to run an in-graph GPU warm cache (`--moe-cache-mib 512..1536 --moe-cache-cpu-share 0`) over `*_exps_cold` with **zero host sync per layer** and **full HIP Graph capture**.

**C++ Changes (in `/home/asens/Projects/STRATA/llama.cpp` on `strata-disiri`):**
1. **`ggml/src/ggml-cuda/internal-ops.cu`:** Add negative-ID (`e < 0`) guards in `cache_assign` (lines `248–336`), so hot VRAM experts (`cold_ids[i] == -1`) produce `-1` in `dst[0..3*n_ids]` and skip cache lookup, eviction, and copy cleanly.
2. **`src/llama-graph.cpp`:**
   - For `is_dual_band`, compute `ids_flat` and `cold_ids` before `moe_cache->build_lookup(...)` and pass `cold_ids` as the lookup `ids`.
   - When `cache.slots != nullptr` in `is_dual_band`, compute `hot_out` from `hot_ids` and delegate cold evaluation to `moe_cache->build_experts(*this, cache, cur, selected_experts, ...)` so `cache.slots` + `cache.slots_miss` (two-pass in-graph) AND `cache.cpu_ids` (host-side fallback) all work cleanly.
   - Check `mul_mat_id` on GPU when `cold_ids` / `cache.slots` / `cache.slots_miss` are all `-1` (all tokens hit permanent hot VRAM!) — ensure zero NaNs and fast empty-ID handling!
3. **`src/llama-moe-cache.cpp`:**
   - Ensure host-side `copy()` / `plan()` (when `in_graph == false`) handles `e < 0` in `cold_ids` without double-mapping `ffn_exp_map_cold`.
   - Ensure `prewarm_cold_hottest_first` sets `g.dev.host_newer = true` so `upload(g)` syncs pre-warmed cold slots to `g.dev` on the first in-graph step!
   - Also check `prefill_prefetch` interaction: remember `DB33-Blend50` keeps **3-slot zero-copy prefill** when `free_vram > 768 + 3 * 566.11 = 2,466.3 MiB`. Verify exact `free_vram` with `--moe-cache-mib 512`, `768`, `1024`, `1536`!
4. **Rebuild & Unit Sanity:**
   - `PATH="/home/asens/Projects/STRATA/.venv/bin:$PATH" cmake --build /home/asens/Projects/STRATA/build-hip --target llama-server llama-perplexity test-moe-cache-ops -j 16`
   - Run `/home/asens/Projects/STRATA/build-hip/bin/test-moe-cache-ops` to verify upstream's own MoE cache unit tests pass 100%!
   - Run `/home/asens/Projects/STRATA/tools/verify_strata_disiri.sh` (all 3 gates must stay green with exact SHA-256 parity!).

---

### Step F3 — Sweep `DB33-Blend50` In-Graph Hybrid (`512 / 768 / 1024 / 1536 MiB`, `n_max = 3 / 4`, `16K / 40K / 64K`)

**Sweep Matrix (via `handoff_f/bench_f.sh`):**
1. **Control (Pure C3 `DB33-Blend50` at `64K p=1 q8_0`):**
   ```bash
   /home/asens/Projects/STRATA/handoff_f/bench_f.sh \
     --label f3_db33_pure_64k_n3 --mode db33-pure --ctx 65536 --draft-max 3 --prompts "512 4096 24576"
   ```
2. **In-Graph Hybrid at `64K p=1 q8_0` (`512 MiB` and `768 MiB`, keeping 3-slot zero-copy!):**
   *(At `64K`, `free_vram = 3,136 MiB` → `3,136 - 512 = 2,624 MiB > 2,466 MiB` → **3-slot ZC STILL FITS WITH `512 MiB` IN-GRAPH COLD CACHE AT `64K`!!**)*
   ```bash
   /home/asens/Projects/STRATA/handoff_f/bench_f.sh \
     --label f3_db33_ingraph_512_64k_n3 --mode db33-hybrid-ingraph --hybrid-mib 512 --ctx 65536 --draft-max 3 --prompts "512 4096 24576"
   /home/asens/Projects/STRATA/handoff_f/bench_f.sh \
     --label f3_db33_ingraph_768_64k_n3 --mode db33-hybrid-ingraph --hybrid-mib 768 --ctx 65536 --draft-max 3 --prompts "512 4096 24576"
   ```
3. **In-Graph Hybrid at `32K / 40K p=1 q8_0` (`1024 MiB` and `1536 MiB`, 3-slot ZC!):**
   ```bash
   /home/asens/Projects/STRATA/handoff_f/bench_f.sh \
     --label f3_db33_ingraph_1024_40k_n3 --mode db33-hybrid-ingraph --hybrid-mib 1024 --ctx 40960 --draft-max 3 --prompts "512 4096 16384"
   /home/asens/Projects/STRATA/handoff_f/bench_f.sh \
     --label f3_db33_ingraph_1536_32k_n3 --mode db33-hybrid-ingraph --hybrid-mib 1536 --ctx 32768 --draft-max 3 --prompts "512 4096 16384"
   ```
4. **MTP Depth Check (`n_max=4` vs `n_max=3`)** on the fastest F3 winner, PLUS check **exact greedy output parity / sanity** (zero NaNs, coherent output, zero degradation on `llama-perplexity` KLD!).

---

### Step F4 — Real-Workload & Held-Out Coding Verification (`eval_prod_suite.py` + 3-Prompt Coding Eval)

Compare the **F3 In-Graph Hybrid winner** head-to-head against Track E's **`DB33-Blend50` Pure C3 baseline** (`65.66 t/s` avg on 6/6 `eval_prod_suite.py`; `62.73 t/s` on 3 held-out coding prompts):
1. Run `handoff_d/eval_prod_suite.py` (6/6 tasks must pass, `0` loops, `0` unclosed `<think>`, `RSS <= 37.0 GiB`, `Peak VRAM < 32,300 MiB`, `SwapDelta <= 0`).
2. Run the 3 held-out coding/agentic prompts (`eval_hip_uaf_debug`, `eval_agentic_ci_tools`, `eval_lruk_bash_bench`, 640 tokens each) and compare directly against `62.73 t/s`.
3. **Decision Gate for Production Promotion:**
   - **Promote In-Graph Hybrid as new `strata-disiri-llama.service` default** ONLY IF it:
     - Beats Pure C3 on **both** synthetic (`962 / 7.7K / long`) AND real-workload (`eval_prod_suite.py` > `65.66 t/s`) decode,
     - Preserves **3-slot zero-copy prefill** (`>= 1,450 t/s` @ 7.7K),
     - Keeps **`Peak VRAM < 32,300 MiB`** and **`Host RSS <= 37.0 GiB`** (zero swap),
     - Passes **6/6** `eval_prod_suite.py` and preserves `DB33-Blend50` KLD (`~0.025`).
   - Otherwise, keep **Pure C3 (`HYBRID_CACHE_MIB=0`, `CTX=65536`)** as production default and expose `HYBRID_CPU_SHARE=0` as an opt-in fast mode in `scripts/launch_strata_disiri.sh`!

---

### Step F5 — Service Update (If Promoted), Patch Sync, Final Report & GitHub Push

1. If F4 cleared the promotion gate, update `scripts/launch_strata_disiri.sh` (`HYBRID_CACHE_MIB`, `CPU_SHARE`), `scripts/strata-disiri-llama.service` + `/home/asens/.config/systemd/user/strata-disiri-llama.service`, run a live authenticated smoke test on `strata-disiri-llama.service`, and stop it cleanly.
2. Commit C++ patch(es) on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-f`, and run `/home/asens/Projects/STRATA/scripts/sync_patches.sh`.
3. Run `/home/asens/Projects/STRATA/tools/verify_strata_disiri.sh` (full 3-gate regression).
4. Save complete Track F report to `/home/asens/Projects/STRATA/handoff_f/results/FINAL_REPORT_F.md` and update `handoff_f/state_f.json` and `README.md`.
5. Audit zero lingering `llama-*` processes, `disiri-llama-server.service` untouched, `>= 25 GiB` free on `/`, and zero secrets in `git diff --cached`; commit on `main`, create annotated tag `track-f-ingraph`, and push `git push origin main --follow-tags` to `https://github.com/anpao47/DISIRI_strata_qwen3.8-flash-next`.
