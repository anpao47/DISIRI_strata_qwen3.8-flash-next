# STRATA-DISIRI Performance Optimization Handoff Package

**Target Machine:** DISIRI — AMD Ryzen 9 9950X (16c/32t, dual-CCD Zen 5, AVX-512/VNNI/BF16) · AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB GDDR6 @ 640 GB/s, PCIe 5.0 x16) · 64 GiB DDR5 (59.2 GiB usable) · WD_BLACK SN770 500 GB NVMe (`100 GiB` free on `/`)  
**Prototype Model:** 125B `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (`46.84 GiB` routed experts, `4.20 GiB` dense trunk, `26.82 GiB` PLE table) + standalone `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` (`2.6 GiB`)  
**Codebase Anchor:** `/home/asens/Projects/STRATA/llama.cpp` on branch `strata-disiri` (commit `6c1bcfc`, `+210/-16` lines over `master` `218c576`)  
**Userspace ROCm SDK:** `/home/asens/Projects/STRATA/.venv` (`rocm[libraries,devel]==7.13.0rc2`, `gfx120X-all`, no system ROCm required)

---

## Immutable Control Baseline (Do Not Change Without Re-Recording)

Measured on ChatML unseen prompts (`tools/bench_server.py`, `ROCm0`, `-c 16384`, `-b 2048 -ub 2048`, `--moe-cache-mib 21504`, `--moe-cache-cpu-share 0.95`, `-t 16`, `--spec-type draft-mtp --spec-draft-n-max 4`, `LLAMA_MOE_CACHE_PROFILE=profiles/qwen38_iq3s.epf1`):

| Control Arm | 962-tok Prefill | 7,722-tok Prefill | Decode @ 962 ctx | Decode @ 7,722 ctx | VRAM Hit Rate | Host RAM RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Control A (`DISJOINT=1`)** | 656.9 t/s | 978.4 t/s | 58.82 t/s | **64.27 t/s** | 89.60% | **35.8 GiB** |
| **Control B (`PINNED 46.8G`)** | 786.8 t/s | 1,123.8 t/s | 60.76 t/s | **64.96 t/s** | 89.60% | 52.8 GiB |

**Target Reference (Upstream Strata R9700 IQ3_S):** `75 tok/s` story / `95 tok/s` code decode, `2,045–2,506 tok/s` 8K prefill.

---

## Execution Order Overview

Execute strictly in this order so hardware bottlenecks and cheap config wins are resolved **before** writing C++ engine patches:

1. **Phase 0 — DDR5 Speed & Memory Bandwidth Check** (`handoff/phase0_ddr5_check.sh`)
2. **Phase 1 — Tier 1 Immediate Wins Sweep** (`handoff/phase1_tier1_sweep.sh` + `handoff/phase2_build.sh mmq`)
3. **Phase 2 — Tier 2 C++ Engine Optimizations** (`strata-disiri` branch in `llama.cpp`, 4 ordered patches: `2A → 2B → 2C → 2D`)

---

## Phase 0: DDR5 Speed & Memory Bandwidth Check (RUN FIRST)

**Why first:** CPU-computed MoE cache misses (95% of misses on DISIRI) are strictly bound by dual-channel DDR5 read bandwidth. If DIMMs are running at JEDEC 4800 MT/s instead of EXPO 6000 MT/s, every subsequent Tier 1 / Tier 2 benchmark is artificially depressed by 15–25%.

### Steps
1. Run the automated check & AVX-512 read-bandwidth microbenchmark:
   ```bash
   /home/asens/Projects/STRATA/handoff/phase0_ddr5_check.sh
   ```
2. If you have sudo access, verify exact DIMM configured speed:
   ```bash
   sudo dmidecode -t memory | grep -E "Size:|Speed:|Configured Memory Speed:|Part Number:|Locator:"
   ```
3. **Expected Healthy Numbers (Ryzen 9 9950X, 2×32 GiB DDR5-6000 EXPO):**
   - Configured speed: `6000 MT/s` (peak theoretical ~96 GB/s; real multi-threaded read bandwidth **~72–85 GB/s**).
   - If configured speed is `4800 MT/s` (real read bandwidth **~55–65 GB/s**), enable EXPO in BIOS before proceeding to Phase 1, then re-run `phase0_ddr5_check.sh` and re-record Control A/B.
4. Note the **fastest thread count** (`-t 8`, `12`, `14`, or `16`) and whether `OMP_PROC_BIND=close` improves read bandwidth — carry that directly into Phase 1 Step 1C.

---

## Phase 1: Tier 1 Immediate Wins (Ordered A/B Sweep)

All steps are automated in `/home/asens/Projects/STRATA/handoff/phase1_tier1_sweep.sh`. Run steps **in order** (each step builds on the winning setting of the previous step; keep a change **only if** it improves decode or prefill by >2% without degrading greedy token parity or causing OOM):

```bash
# Run all Tier 1 sweeps (logs & JSON saved to handoff/results/phase1/)
/home/asens/Projects/STRATA/handoff/phase1_tier1_sweep.sh --step all

# Or run one step at a time:
/home/asens/Projects/STRATA/handoff/phase1_tier1_sweep.sh --step 1a
/home/asens/Projects/STRATA/handoff/phase1_tier1_sweep.sh --step 1b
/home/asens/Projects/STRATA/handoff/phase1_tier1_sweep.sh --step 1c
/home/asens/Projects/STRATA/handoff/phase1_tier1_sweep.sh --step 1d
```

### Step-by-Step Rationale

- **Step 1A — Reclaim ~2.5 GiB VRAM & Expand `--moe-cache-mib` (`21504 → 22528 / 23552 / 24576`)**
  - Add `--parallel 1` (default is `4` slots → cuts DeltaNet recurrent state from `502 MiB` to `~125 MiB` and shrinks KV overhead).
  - Test offloading MTP routed experts (`-cmoed`) and/or MTP embeddings (`-otd token_embd.weight=CPU`): `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` currently consumes `1,750 MiB` for 512 MTP experts + `838 MiB` for duplicate `output`/`token_embd`.
  - Measure net tradeoff: does +1,000–1,300 more main-model VRAM expert slots (raising hit rate from `89.6%` → `94–96%`) outweigh slightly slower 1-layer MTP drafting?
- **Step 1B — Backend Sampling & MTP Threshold Sweep**
  - Add `--backend-sampling --spec-draft-backend-sampling` (avoids copying 248,320 float32 logits back to CPU every draft/verify step).
  - Sweep `--spec-draft-n-max` (`3`, `4`, `5`) × `--spec-draft-p-min` (`0.0`, `0.4`, `0.5`, `0.6`).
- **Step 1C — Ryzen 9 9950X Thread Count & CCD Affinity Sweep**
  - Sweep `-t 8`, `12`, `14`, `16` with and without `OMP_PROC_BIND=close` (dual-CCD 9950X can lose 5–12% from cross-CCD sync on small per-layer MoE misses).
- **Step 1D — PLE N-gram Table (`26.82 GiB`) OS Page-Cache Pre-Warm**
  - Only applicable in `LLAMA_MOE_CACHE_DISJOINT=1` mode (where `~23 GiB` RAM is free!).
  - Sequentially read `00002-of-00002.gguf` into OS page cache (`dd if=... of=/dev/null bs=16M`) before launching the server, then measure 962-tok & 7,722-tok prefill speedup vs. cold PLE.
- **Step 1E — `-DGGML_CUDA_FORCE_MMQ=ON` Side-by-Side HIP Build**
  - Build into a **separate** directory `/home/asens/Projects/STRATA/build-hip-mmq` (never overwrite `build-hip`):
    ```bash
    /home/asens/Projects/STRATA/handoff/phase2_build.sh mmq
    /home/asens/Projects/STRATA/handoff/phase1_tier1_sweep.sh --step 1e
    ```
  - Compare `build-hip-mmq/bin/llama-server` vs. `build-hip/bin/llama-server` on both prefill and decode.
- **Step 1F — Lock In New Tier 1 Control**
  - Update `/home/asens/Projects/STRATA/scripts/launch_strata_disiri.sh` with all winning Tier 1 flags and record the new **Tier 1 Control Baseline** in `handoff/state.json` before starting Phase 2.

---

## Phase 2: Tier 2 C++ Engine Optimizations (`strata-disiri` Branch)

Work on `/home/asens/Projects/STRATA/llama.cpp` branch `strata-disiri` (commit each sub-phase cleanly and benchmark against the Tier 1 Control). Rebuild incrementally after any C++ edit with:
```bash
/home/asens/Projects/STRATA/handoff/phase2_build.sh incremental
```

### Step 2A — Cross-Model Weight Borrowing for `mtp-shared-Q8_0.gguf` (~80 LoC, Highest ROI/Effort)
**Goal:** Eliminate the `838 MiB` duplicated `token_embd.weight` + `output.weight` in VRAM AND upgrade from `Q4_K_M` MTP to `Q8_0` MTP (higher draft acceptance rate).

- **Files & Anchors:**
  - `src/models/qwen4exp.cpp:186` & `:194` — Currently `tok_embd` is loaded with flags `0` (required). When loading an MTP-only GGUF (`trunk_flags` contains `TENSOR_NOT_REQUIRED`, see `src/llama-model.cpp:4293`), mark `tok_embd` and `output` with `trunk_flags` (optional) instead of aborting on missing tensor.
  - `src/llama-model.h` / `src/llama-model.cpp` — Add an optional borrow pointer or helper `llama_model_borrow_shared_tensors(llama_model * dft, const llama_model * tgt)` that binds `dft->tok_embd = tgt->tok_embd` and `dft->output = tgt->output` when null (matching dimensions & vocab check via `GGML_ASSERT`), without taking ownership on free.
  - `common/speculative.cpp` (around `common_speculative_init` / MTP driver init) — Call the borrow helper when `model_dft` is loaded for `COMMON_SPECULATIVE_TYPE_DRAFT_MTP` and `tok_embd`/`output` are null.
- **Validation:**
  1. Re-download `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (`2.6 GiB`) via `.venv/bin/hf download unsloth/Qwen3.8-Flash-Next-GGUF MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf --local-dir /home/asens/Models/qwen3.8-flash-next-iq3s`.
  2. Verify `llama-server` loads cleanly, uses `~838 MiB` less VRAM (re-invest into `--moe-cache-mib`), achieves **higher `draft_accepted / draft_n`**, and produces identical greedy tokens.

### Step 2B — Eliminate 48× Per-Layer Pageable `ids` Bounce + Full Stream Sync & Verify CPU/GPU Overlap
**Goal:** Close the remaining ~10–20% decode latency gap vs. Strata.

- **Profile First (Before Coding):**
  - Add lightweight `std::chrono` counters inside `llama_moe_cache::impl::copy()` (`src/llama-moe-cache.cpp:1519–1636`) measuring: (a) time in `ggml_backend_tensor_get_async` + `ggml_backend_synchronize(backend)` (line 1560–1561), (b) time in `g.lru.plan()`, (c) time queueing uploads. Print totals in `log_stats()`.
  - Also trace `ggml_backend_sched_compute_splits()` (`ggml/src/ggml-backend.cpp:2310–2388`) during a 1-token decode to confirm whether the GPU cached-expert split and the CPU miss split run **concurrently** or **serially** (watch line `2312–2318` & `2330–2332` `host_read_pending` sync!).
- **Implementation Targets:**
  1. Replace pageable `std::vector<int32_t> ids` (`src/llama-moe-cache.cpp:974, 1559`) with a **pinned host buffer** allocated via `ggml_backend_dev_host_buffer_type(dev)` so `hipMemcpyDtoHAsync` executes zero-bounce DMA directly over PCIe 5.0.
  2. Replace the full `ggml_backend_synchronize(backend)` on line `1561` with a dedicated lightweight **per-copy `ggml_backend_event_t`** recorded immediately after the DtoH `ids` transfer (or polling event) to reduce host-wait jitter.
  3. If profiling shows `ggml-backend.cpp:2330` is synchronizing the GPU *before* launching the CPU miss split, adjust split ordering/buffer lifetime so GPU cached `mul_mat_id` executes on HIP stream while CPU AVX-512 threads execute missed `mul_mat_id` simultaneously, synchronizing only at the final `ggml_add` merge node.
- **Validation:** Compare per-token decode latency (`ms/tok`), greedy output equality, and zero race conditions across 1,000+ generated tokens.

### Step 2C — Double-Buffered Async Layer `L+1` PCIe Prefill Prefetch
**Goal:** Push 7.7K+ prompt prefill from **`~1,124 tok/s` → `1,800–2,200+ tok/s`**.

- **Bottleneck:** During large-batch prefill (`n_tokens > 32`), `ggml-backend` uploads all 512 experts of layer `L` via `copy_experts()` + host DMA synchronously on the primary compute stream (`95 GiB` transferred for our 7.7K run).
- **Implementation Targets:**
  - Inspect `ggml_backend_sched_prefetch_inputs()` (`ggml/src/ggml-backend.cpp:2241, 2335`) and `llama_moe_cache::copy_experts()` (`src/llama-moe-cache.cpp:1484–1517`).
  - Allocate a 2-slot double-buffered staging region in VRAM (sized to hold 2 layers of experts, or 1 layer + current compute overlap) and issue layer `L+1` expert DMA (`hipMemcpyAsync` on a secondary `hipStreamNonBlocking` copy stream) while layer `L`'s attention + MoE GEMMs execute on the compute stream, synchronized via `hipEventRecord` / `hipStreamWaitEvent`.
- **Validation:** 4K, 8K, and 32K prompt prefill tok/s with identical first-token logits (KL = 0.0 / bit-identical greedy).

### Step 2D — Dual-Band Per-Expert Mixed-Precision GGUF (`hot_exps @ Q4_K` + `cold_exps @ IQ2_XS`)
**Goal:** Unlock Strata `SQ-64`-class quality-per-GB for **any** 120B–240B MoE model (e.g., `MiniMax-M2.5 230B-A10B`, `Qwen3.5-122B-A10B`, `Hy4-Flash`) while staying 100% pure GGUF.

- **Design:**
  1. **Offline Packer (`tools/pack_dual_band.py`):** Reads an `EPF1` profile + full/high-bit GGUF (e.g. `Q8_0` or `BF16`). For each layer `il`, permutes the `N` experts hottest-first using `EPF1`, splits them into:
     - `blk.il.ffn_{gate,up,down}_exps.weight` (top `K` hot experts, e.g., top 35–40% → quantized to `Q4_K`/`IQ4_XS`, placed permanently on `ROCm0` VRAM)
     - `blk.il.ffn_{gate,up,down}_exps_cold.weight` (bottom `N-K` cold experts → quantized to `IQ2_XS`/`Q2_0`, placed on `CPU` RAM)
     - `blk.il.ffn_exp_perm` (`I32[N]` mapping original router ID → `[0..K-1]` hot index or `[K..N-1]` cold index).
  2. **Graph Dispatch (`src/llama-graph.cpp:build_moe_ffn`):** When `*_exps_cold` exists, remap `selected_experts` through `ffn_exp_perm`, mask IDs `< K` for the permanent VRAM hot tensor (zero dynamic cache sync/eviction!) and IDs `>= K` (shifted by `-K`) for the CPU RAM cold tensor, then `ggml_add` the outputs.
- **Validation:** Prototype first on a small MoE (`Qwen4-35B-A3B`) checking perplexity & KL divergence vs. uniform `IQ3_S`, then apply to a 122B–230B model.

---

## Operational Guardrails & Rollback

- **Disk Space Guard:** `/` currently has **`100 GiB` free**. Keep at least `25 GiB` free at all times; delete temporary `/tmp/bench_*.log` or superseded MTP/GGUF files before downloading a second 120B+ model.
- **Existing `Qwen4-35B-A3B` Service:** `disiri-llama-server.service` is stopped. Restore anytime with:
  ```bash
  systemctl --user start disiri-llama-server.service
  ```
- **Clean Git Rollback:** Every custom change lives on branch `strata-disiri` in `/home/asens/Projects/STRATA/llama.cpp`. Upstream `master` (`218c576`) is untouched.
- **Parity Gate for Every Change:** Verify greedy output (`temperature=0`) on the ChatML benchmark prompt remains coherent and matches baseline acceptance ratio; never keep a speedup that introduces repetition loops or NaN/zero outputs.
