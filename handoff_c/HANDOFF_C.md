# STRATA-DISIRI Next-Stage Optimization Handoff Package (Track C)

**Target Machine:** DISIRI — AMD Ryzen 9 9950X (16c/32t, dual-CCD Zen 5, AVX-512/VNNI/BF16) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6 @ 640 GB/s, PCIe 5.0 x16 @ 32.0 GT/s) · 64 GiB DDR5-6000 **EXPO I** (`74.66 GB/s` AVX-512 read, 59.2 GiB usable) · WD_BLACK SN770 500 GB NVMe (`100 GiB` free on `/`)  
**Codebase Anchor:** `/home/asens/Projects/STRATA/llama.cpp` on branch `strata-disiri` (commit `8681044`, 6 clean commits over `master` `218c576`)  
**Userspace ROCm SDK:** `/home/asens/Projects/STRATA/.venv` (`rocm[libraries,devel]==7.13.0rc2`, `gfx120X-all`, no system ROCm required)  
**Build Helper:** `/home/asens/Projects/STRATA/handoff/phase2_build.sh incremental`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_c/bench_c.sh`

---

## Immutable Starting Baselines (Post-Track B1/B2, Commit `8681044`)

Measured on ChatML unseen prompts (`tools/bench_server.py`, `ROCm0`, `-c 16384`, `-b 2048 -ub 2048`, `--parallel 1`, `-t 16`, `OMP_PROC_BIND=close OMP_PLACES=cores`, shared Q8_0 MTP `--spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.0`):

| Control Arm | 962-tok Prefill | 7,722-tok Prefill | Decode @ 962 ctx | Decode @ 7,722 ctx | Hit % | Host RSS | Peak VRAM | Greedy SHA-256 (962 / 7,722) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Control D (`22272 MiB`, 1-slot dynamic cache)** | 703.43 t/s | 1,056.21 t/s | **66.88 t/s** | **72.10 t/s** | 90.13% | 34.50 GiB | 32,528 MiB | `e93e061b8b56d038` / `e9ca984c07b3c09d` |
| **Control P (`21504 MiB`, 2-slot dynamic cache)** | 906.22 t/s | 1,291.32 t/s | 61.05 t/s | 69.21 t/s | 90.02% | 35.22 GiB | 32,468 MiB | `600bbd9ab9c32aec` / `eba847c33e3c9101` |
| **Control DB (`45%` Dual-Band + `LLAMA_PIN_COLD_EXPERTS=1`, 2-section GGUF)** | **1,085.40 t/s** | **1,396.21 t/s** | 57.50 t/s | 62.35 t/s | 86.65% | **27.89 GiB** | **32,204 MiB** | `84eb9bc515888c8c` / `21f0a0c4f46ca9c5` |

**`Qwen4-35B-A3B` Mixed-Precision Reference (`40% UD-Q4_K_XL` VRAM + `60% GSQ-RCO-IQ3_S` CPU, `eval_unseen_2k.txt`):**
- Mean PPL: `5.9482` vs `UD-Q4_K_XL` `5.9966` (`PPL(Q)/PPL(base) = 0.9919`)
- Mean KLD vs `UD-Q4_K_XL`: **`0.035138`** (**`-58.5%`** vs uniform `IQ3_S` `0.084732`), Median KLD **`0.016983`** (`-64.2%`), Same Top-1 **`91.57%`**
- Speed: **`2,538.4 t/s`** (962 tok) / **`2,980.8 t/s`** (7,722 tok) prefill · **`53.11 t/s`** decode · `12.18 GiB` VRAM · `19.42 GiB` Host RSS

**What Track B1/B2 Already Proved (Do Not Re-Litigate):**
1. PCIe 5.0 HtoD is **no longer the prefill bottleneck** on Dual-Band (`worker_copy = 7.0 ms` across 858 tensors; single contiguous pinned 250 MiB upload hits `55.93 GB/s` / `4.68 ms`).
2. `~1,390–1,400 t/s` on 125B prefill is the current `compute_be` ceiling **including** the redundant `stage_t -> dst` VRAM DtoD copy (`286 GiB` GDDR6 traffic on Dual-Band, `518 GiB` on dynamic cache per 7.7K prompt).
3. Scattered `hipHostRegister` (`>17K` spans) hurts ROCm KFD dispatch, and CPU pinned bounce staging is DDR5-bound (`10.17 ms` AVX512-NT vs `7.44 ms` pageable). Keep contiguous Dual-Band cold pinning (`144` tensors).
4. Calibration traces for Dual-Band **must** match the assistant ChatML generation distribution (`profiles/qwen38_125b_merged8k.epf1` = `86.65%` @ 45%, `89.77%` @ 50%; `profiles/qwen4_35b_multidomain.epf1` = `84.78%` @ 40%, `88.15%` @ 45%). Do not pollute with raw unformatted file dumps.

---

## Execution Order

Execute strictly in order of risk-adjusted ROI:

**C0 (Zero-Code Sweeps) → C1 (Zero-Copy `stage_buf` Aliasing) → C2 (Fused `gate_up` Dual-Band Packing) → C3 (Dual-Band Decode Fast Path) → C4 (Hybrid Dual-Band + Mini Warm Cache) → C5 (True Mixed-Precision 125B / 200B+ Build)**

---

### Step C0 — Zero-Code Parameter Sweeps (10–15 min, Zero C++ Edits)

**Why First:** Immediate free gains on the existing binary (`8681044`) and establishes whether speculative draft depth or batch size shifts our optimal defaults before touching C++.

1. **MTP Speculative Draft Depth & Confidence Cutoff Sweep (Control D `22272 MiB` & Control P `21504 MiB`):**
   - **Evidence:** At `--spec-draft-n-max 4 --spec-draft-p-min 0.0`, position 4 still had **`48.3%` acceptance** (`acc per pos = (0.841, 0.641, 0.552, 0.483)`), meaning profitable draft chains are cut off early.
   - **Test Matrix** (via `handoff_c/bench_c.sh --mode cache --cache-mib 22272`):
     - `n_max=5, p_min=0.0`
     - `n_max=6, p_min=0.0`
     - `n_max=6, p_min=0.05`
     - `n_max=6, p_min=0.10`
     - `n_max=8, p_min=0.10`
   - **Parity Gate:** Speculative verification with `temperature=0` must preserve **exact greedy SHA-256** (`e93e061b8b56d038` / `e9ca984c07b3c09d` on Control D; `600bbd9ab9c32aec` / `eba847c33e3c9101` on Control P).
   - **Target:** Push 125B decode @ 7.7K from **`72.10 t/s` → `76–80+ t/s`**. Update `scripts/launch_strata_disiri.sh` defaults immediately if a clean winner emerges.

2. **Prefill Microbatch Sweep (`-b 4096 -ub 4096` vs `-b 2048 -ub 2048`):**
   - Test on Control P (`21504 MiB`) and (when packed in C2/C5) Dual-Band (`-ctk q4_0 -ctv q4_0` if VRAM-tight at 4096).
   - Check whether 2× tokens/expert per weight upload improves RDNA4 MMQ tile utilization enough to beat `-ub 2048` without hurting `free_vram` or dropping 2-slot prefetch down to 1-slot.

---

### Step C1 — Zero-Copy `stage_buf` Pointer Aliasing in `prefill_prefetch_state` *(Highest-Impact Prefill C++ Win)*

**Problem Diagnosed:**
In `src/llama-context.cpp:1027` (`prefill_prefetch_state::consume_if_ready`), after `copy_be` / `dtod_be` finishes populating `stage_buf[slot]`, `compute_be` executes:
```cpp
ggml_backend_tensor_copy_async(compute_be, compute_be, stage_t, dst);
ggml_backend_event_record(ev_stage_free[slot].get(), compute_be);
```
Every prefetched tensor (`248 MiB` Dual-Band or `450 MiB` dynamic cache) is copied **a second time inside VRAM** on `compute_be` — wasting **286 GiB** (Dual-Band) to **518 GiB** (dynamic cache) of GDDR6 bandwidth per 7.7K prompt (~500–900 ms) **and** requiring `ggml_backend_sched` to hold an extra `250–450 MiB` `dst` staging allocation in `ROCm0` compute buffer!

**Implementation Anchors (on Commit `8681044`):**
1. **`ggml/include/ggml-backend.h` & `ggml/src/ggml-backend.cpp:1246, 2424–2430, 2726`:**
   - Add an optional lightweight post-split callback: `ggml_backend_sched_set_post_split_callback(sched, cb, user_data)` (called immediately after `ggml_backend_graph_compute_async(split_backend, &split->graph)` returns at `ggml-backend.cpp:2428`).
2. **`src/llama-context.cpp:761–1050` (`prefill_prefetch_state`):**
   - In `consume_if_ready(compute_be, src, dst)`:
     - Wait on `ev_htod_ready[slot]` (and `ev_dtod_ready[slot]` if `has_dtod`) on `compute_be` as today.
     - Instead of `ggml_backend_tensor_copy_async(compute_be, compute_be, stage_t, dst)`, save `{ dst, orig_data = dst->data, orig_buffer = dst->buffer, slot }` into `active_alias`, and **directly alias**:
       ```cpp
       dst->data   = ggml_backend_buffer_get_base(stage_buf[slot].get());
       dst->buffer = stage_buf[slot].get();
       ```
     - **Important Safety Check:** Verify `dst` is not referenced by any *other* split in the graph (`dst` is a per-split `tensor_copy` created by `ggml_backend_sched_copy_input`) and that `ggml_nbytes(dst) <= stage_cap` and `dst->view_src == nullptr`. Fall back to `ggml_backend_tensor_copy_async` if any precondition fails.
   - In the new post-split callback (`sched_post_split` in `llama-context.cpp`):
     - If `pf && pf->has_active_alias()`:
       1. Record `ggml_backend_event_record(ev_stage_free[slot].get(), compute_be)` **after** the split's `mul_mat_id` has been enqueued on `compute_be` (guaranteeing `worker_loop` will not overwrite `stage_buf[slot]` until `mul_mat_id` finishes reading it!).
       2. Restore `dst->data = orig_data; dst->buffer = orig_buffer;` immediately so graph reuse across batches never sees stale pointers.
   - Add opt-out toggle `LLAMA_PREFILL_ZEROCOPY=0` (default `1`) for clean A/B comparison.
3. **Validation & Parity Gate:**
   - A/B test on **Control P (`21504 MiB`)**, **Control D (`22272 MiB`)**, and **Dual-Band** (`LLAMA_PREFILL_ZEROCOPY=0` vs `1`).
   - **Must preserve exact greedy SHA-256 parity** (`600bbd9ab9c32aec` / `eba847c33e3c9101` on Control P).
   - **Target:** `+10–15%` 7.7K prefill (`1,291 → ~1,400–1,450 t/s` Control P; `1,396 → ~1,550–1,650 t/s` Dual-Band). Commit only if verified!

---

### Step C2 — Fused `ffn_gate_up_exps` (Hot + Cold) for Dual-Band Models

**Problem Diagnosed:**
`Qwen3.8-Flash-Next` and `Qwen4-35B-A3B` store `ffn_gate_exps` and `ffn_up_exps` as separate tensors, so Dual-Band currently runs **6** `mul_mat_id` ops per layer (`hot_gate`, `hot_up`, `hot_down`, `cold_gate`, `cold_up`, `cold_down`), duplicating activation Q8_1 quantization (`quantize_mmq_q8_1`) and routing scatter/gather for every band.

**Implementation Anchors:**
1. **`src/llama-arch.h`, `src/llama-arch.cpp`, `src/llama-model.h`, `src/models/qwen4exp.cpp:319–327`:**
   - Add `LLM_TENSOR_FFN_GATE_UP_EXPS_COLD` (`"blk.%d.ffn_gate_up_exps_cold"`) and `layer.ffn_gate_up_exps_cold`.
   - In `qwen4exp.cpp`, detect optional `ffn_gate_up_exps_cold.weight` (shape `{ n_embd, 2 * n_ff_exp, n_cold }`) alongside existing `create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_hot, flags)` (which **already** supports merged `ffn_gate_up_exps.weight` for the hot band!).
2. **`src/llama-graph.cpp:2784` & `src/llama-context.cpp` (`cold_expert_pins_state` & `prefill_prefetch_state`):**
   - Pass `layer.ffn_gate_up_exps_cold` into `build_experts_with(..., layer.ffn_gate_up_exps_cold, ...)` (line 2622 already handles `if (w_gate_up)` and splits `gate`/`up` views!).
   - Include `l.ffn_gate_up_exps_cold` in both `cold_expert_pins_state::init` and `prefill_prefetch_state::init` (note: check `max_bytes` for `stage_buf` — merging `gate+up` doubles one cold tensor from `~141 MiB` to `~282 MiB` on 125B, still close to `down`'s `248 MiB`, so 2-slot prefetch needs `2 × 282 = 564 MiB` VRAM, still easily fitting in `1,698 MiB` free VRAM!).
3. **`tools/pack_dual_band.py`:**
   - Add `--fuse-gate-up` flag: when both `ffn_gate_exps` and `ffn_up_exps` share the same quant type and row dimensions, interleave per-expert rows (`[expert_e_gate_bytes || expert_e_up_bytes]` for each expert `e`) into `ffn_gate_up_exps.weight` (hot) and `ffn_gate_up_exps_cold.weight` (cold).
   - Verify exact row layout matches `src/llama-graph.cpp:2624–2636` (`gate` = first `n_ff` rows, `up` = second `n_ff` rows -> `ggml_view_3d(..., nb1 * n_ff)`).
4. **Validation & Parity Gate:**
   - Test first on `Qwen4-35B-A3B` (`40% UD-Q4_K_XL + 60% IQ3_S`): verify **exact PPL & KLD parity** vs unfused Dual-Band (`Mean KLD = 0.0351`, `ΔKLD < 0.0002`, zero NaNs!) and measure prefill + decode speedup before scaling to 125B.

---

### Step C3 — Dual-Band Decode Fast Path (Empty `cold_out` Early-Exit + Reduced GPU↔CPU Sync)

**Problem Diagnosed (from Track B2 `GGML_SCHED_PROFILE`):**
During 125B Dual-Band decode (50 MTP graphs):
- `nonweight_copy` (GPU-wait + GPU↔CPU handoff): **`1,735.8 ms` (`34.7 ms/step`)**
- Actual `cpu_compute`: **`378.3 ms` (`7.6 ms/step`)**
- At `86.7%` hot hit rate, ~25–35% of layers during `tg=1` select **zero** cold experts (`all cold_ids == -1`), yet `ggml_backend_sched` still pays the full GPU→CPU copy, CPU split dispatch (`mul_mat_id` + `swiglu` + `mul_mat_id`), CPU→GPU copy of zeros, and `ggml_add(hot_out, cold_out)`!

**Implementation Anchors:**
1. **`ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_mul_mat_id`) & `src/llama-graph.cpp:2773–2786`:**
   - First check if `ggml-cpu`'s `mul_mat_id` already fast-paths `all ids < 0` with zero threadpool wakeups; if not, early-return zeroed dst on thread 0 without launching 16-thread OpenMP barriers!
   - Even bigger win: inspect why `nonweight_copy` was `34.7 ms/step` in `ggml/src/ggml-backend.cpp:2400–2410`:
     - In `src/llama-graph.cpp:2781–2785`, `hot_out` is expanded *before* `cold_out`, so `ggml_backend_sched` computes `hot_out` on GPU, then copies `cur` + `cold_ids` to CPU, then waits for GPU `hot_out` **before** CPU starts `cold_out`!
     - Check whether placing `cold_ids` (`ggml_get_rows` on `ffn_exp_map_cold`) and marking `cur` + `cold_ids` copy **before** `hot_out` lets CPU compute `cold_out` **in parallel** while `ROCm0` computes `hot_out` (just like `llama_moe_cache::build_experts` does via `ggml_build_forward_expand(gf, cur)` + `slots`!) — cutting decode step latency dramatically!
2. **Validation & Parity Gate:**
   - Benchmark on `Qwen4-35B-A3B` Dual-Band and 125B Dual-Band; verify **exact greedy SHA-256 parity** and `>= 68–72 t/s` decode on 125B.

---

### Step C4 — Hybrid Dual-Band + Mini Dynamic Warm Cache (`1–2 GiB` VRAM LRU over Cold Band)

**Motivation:**
Right now DISIRI has a split personality on 125B:
- **Dynamic Cache (`Control D`):** `90.13%` adaptive hit rate (`72.10 t/s` decode), `34.50 GiB` RSS, `1,056 t/s` prefill, single quant.
- **Static Dual-Band (`Control DB`):** `86.65%` static hit rate (`62.35 t/s` decode), `27.89 GiB` RSS, `1,396 t/s` prefill, `-58.5%` KLD mixed quant.

**Design:**
- Keep the permanent Dual-Band hot band (`~40–42%` experts in VRAM, e.g., `19.0–19.5 GiB` on 125B) with **zero** dynamic cache overhead.
- Allow `llama_moe_cache` (`--moe-cache-mib 1536..2048`) to wrap **only** `ffn_{gate,up,down}_exps_cold` (instead of disabling `moe_cache` completely when `is_dual_band` at `src/llama-graph.cpp:2604` and `src/llama-moe-cache.cpp`!).
- During **decode (`ubatch <= 8`)**: hot 40–42% hit permanent VRAM with zero sync, while the `1.5–2.0 GiB` dynamic warm cache captures ~12–16 trending cold experts/layer (`+5–6 pp` hit rate -> **`~92%+` total VRAM hit rate**!), pushing 125B decode to **`73–76+ t/s`**!
- During **prefill (`ubatch >= 2048`)**: `prefill_prefetch_state` **bypasses** the mini warm cache and uploads the contiguous pinned `*_exps_cold` tensor in **1 single `55.9 GB/s` DMA call** (keeping full `1,500–1,650+ t/s` prefill from C1/C2 and `~28 GiB` Host RSS!).
- **Guardrail:** Keep `moe_cache` on cold tensors strictly opt-in (`is_dual_band && moe_cache != nullptr`) so pure zero-sync Dual-Band (`--moe-cache-mib 0`) remains completely untouched.

---

### Step C5 — True Mixed-Precision 125B / 200B+ Production Build (Quality + Speed + Low RSS)

**Prerequisites & Disk Guardrail:**
- Requires user approval before downloading any new quant shard or running `llama-quantize` on a 125B+ model.
- Maintain **`>= 25 GiB` free on `/`** at all times (currently `100 GiB` free).
- **Recommended Mixed-Precision Pairings (validated by `-58.5%` KLD on `Qwen4-35B-A3B`):**
  1. **`Qwen3.8-Flash-Next` 125B (`40–45%` `Q4_K_M`/`UD-Q4_K_XL` Hot VRAM + `55–60%` `IQ2_XS`/`IQ3_XXS` Cold Pinned RAM):**
     - Hot band (`~22 GiB` VRAM) captures **`85–90%`** of token activations at 4.5 bpw!
     - Cold band (`~18 GiB` pinned DDR5 RAM) shrinks cold upload size by **~30%** vs `IQ3_S` (`25.8 GiB`), speeding up both prefill HtoD and CPU AVX-512 decode while dropping Host RSS to **`~20 GiB`**!
  2. **200B+ Model Feasibility on DISIRI (`32 GiB` VRAM + `59.2 GiB` RAM):**
     - With two-section GPU-head/CPU-tail Dual-Band packing + `IQ2_XS` cold band, a ~200B–235B MoE model (`~22 GiB` hot VRAM + `~30 GiB` pinned `IQ2_XS` cold RAM = `~32 GiB` Host RSS) fits cleanly inside DISIRI's `37 GiB` RSS guardrail with zero swap!
  3. **Optional `CPU_REPACK` Check:** If using `Q4_0` or `IQ4_XS` for the cold band, benchmark selective AVX-512 online repacking (`--load-mode none` or repacking `*_exps_cold` into `CPU_REPACK`) vs `mmap` + `LLAMA_PIN_COLD_EXPERTS=1` (note: `CPU_REPACK` speeds up CPU decode GEMV, while pinned `mmap` speeds up GPU prefill HtoD — benchmark the exact trade-off!).

---

## Guardrails & Completion Criteria

- **Target GPU:** Exclusively `--device ROCm0` (Radeon AI PRO R9700).
- **Untouched Service:** NEVER modify, stop, or restart `disiri-llama-server.service` (`qwen4-opt18-rc1` Vulkan). Leave zero lingering `llama-server` processes.
- **Memory & Disk:** Keep **Host RSS `<= 37 GiB`** (zero swap growth) and **`>= 25 GiB` free on `/`** at all times. Clean up temporary large test GGUFs after benchmarking unless explicitly kept as production default.
- **Parity & Quality Gates:**
  - Every engine optimization (C0, C1, C3, C4) must preserve **exact greedy SHA-256 parity** against its control baseline (`temperature=0`, zero NaNs/loops).
  - Any packer/quantization change (C2, C5) must pass `llama-perplexity --kl-divergence` (no KLD regression vs unfused / target `-50%+` KLD reduction for mixed-precision).
  - Commit only verified wins on `llama.cpp` branch `strata-disiri`; revert regressions cleanly.
- **Final Deliverables:**
  - Clean git commits on `strata-disiri` for kept Track C wins.
  - Updated `scripts/launch_strata_disiri.sh`, `handoff_c/state_c.json`, and `README.md`.
  - Complete before/after benchmark report saved to `/home/asens/Projects/STRATA/handoff_c/results/FINAL_REPORT_C.md`.
