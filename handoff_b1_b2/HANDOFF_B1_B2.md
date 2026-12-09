# STRATA-DISIRI Next-Stage Optimization Handoff Package (Track B1 + Track B2)

**Target Machine:** DISIRI — AMD Ryzen 9 9950X (16c/32t, dual-CCD Zen 5, AVX-512/VNNI/BF16) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6 @ 640 GB/s, PCIe 5.0 x16 @ 32.0 GT/s) · 64 GiB DDR5-6000 **EXPO I** (`74.66 GB/s` AVX-512 read, 59.2 GiB usable) · WD_BLACK SN770 500 GB NVMe (`100 GiB` free on `/`)  
**Codebase Anchor:** `/home/asens/Projects/STRATA/llama.cpp` on branch `strata-disiri` (commit `cd861cf`, 5 clean commits over `master` `218c576`)  
**Userspace ROCm SDK:** `/home/asens/Projects/STRATA/.venv` (`rocm[libraries,devel]==7.13.0rc2`, `gfx120X-all`, no system ROCm required)  
**Build Helper:** `/home/asens/Projects/STRATA/handoff/phase2_build.sh incremental`

---

## Immutable Starting Control Baseline (Post-EXPO I, Commit `cd861cf`)

Measured on ChatML unseen prompts (`tools/bench_server.py`, `ROCm0`, `-c 16384`, `-b 2048 -ub 2048`, `--parallel 1`, `-t 16`, `OMP_PROC_BIND=close OMP_PLACES=cores`, `--moe-cache-cpu-share 0.95`, `--spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.0`, `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, `LLAMA_MOE_CACHE_PROFILE=profiles/qwen38_iq3s.epf1`, `LLAMA_MOE_CACHE_DISJOINT=1`):

| Control Arm | 962-tok Prefill | 7,722-tok Prefill | Decode @ 962 ctx | Decode @ 7,722 ctx | VRAM Hit % | Host RSS | Peak VRAM | Greedy SHA-256 (962 / 7,722) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Control D (`22272 MiB`, 1-slot decode mode)** | 703.43 t/s | 1,056.21 t/s | **66.88 t/s** | **72.10 t/s** | 90.13% | **34.50 GiB** | 32,528 MiB | `e93e061b8b56d038` / `e9ca984c07b3c09d` |
| **Control P (`21504 MiB`, 2-slot prefill mode)** | **906.22 t/s** | **1,291.32 t/s** | 61.05 t/s | 69.21 t/s | 90.02% | **35.22 GiB** | 32,468 MiB | `600bbd9ab9c32aec` / `eba847c33e3c9101` |

**Measured Hardware Ceilings on DISIRI:**
- **PCIe 5.0 x16 HtoD DMA:** `51.40 GB/s` (pinned 512M) · `43.20 GB/s` (pageable 512M) · `36.19 GB/s` (pageable 2M spans)
- **Scattered 512-expert dual-stream microbenchmark (45% VRAM hit / 55% Host miss):**
  - Interleaved DtoD + Pageable HtoD (old upstream): `11.55 ms/tensor` (`6,651 ms` / 576 tensors)
  - Dual-Stream DtoD + Pageable HtoD (current Phase 2C): `8.89 ms/tensor` (`5,123 ms` / 576 tensors; observed in server: `8.73 ms/tensor`)
  - Dual-Stream DtoD + **Pinned** HtoD: **`5.83 ms/tensor`** (`3,358 ms` / 576 tensors → matches GPU compute `3,088 ms`!)
  - Single Contiguous **Pinned** HtoD (`180 MiB` cold tensor): **`3.50 ms/tensor`** (`~2,016 ms` / 576 tensors → **100% compute-bound @ ~2,000+ tok/s!**)

**Target:** Push 125B `Qwen3.8-Flash-Next` 7.7K prefill from **`1,291 t/s` → `1,600–1,900 t/s` (Track B1)** and **`1,800–2,200+ t/s` + lower KLD (Track B2)** while preserving `~35 GiB` Host RSS and `>= 70 t/s` decode!

---

## Execution Order

Execute strictly in order: **B1 (Universal GGUF Prefill Engine)** → **B2 (Production Contiguous Dual-Band Packing & Selective Cold-Band Pinning)**.

---

## Track B1: Universal Prefill Boost (`1,291 → ~1,600–1,900 t/s`) Without Repacking

### Root Cause Diagnosed on Commit `cd861cf`
1. **Hidden Linux Pinning Default (`ggml/src/ggml-cuda/ggml-cuda.cu:173–182`):**
   - `ggml_cuda_register_host_enabled()` defaults `GGML_CUDA_REGISTER_HOST` to **`0`** on Linux (`#if defined(_WIN32) && !defined(GGML_USE_HIP) ... def = 1; #else def = 0;`).
   - Consequently, `ggml_backend_register_host_buffer` (`hipHostRegister`) is currently **silently disabled** unless `GGML_CUDA_REGISTER_HOST=1` is exported!
2. **Whole-Tensor Pinning vs. Disjoint Mode (`src/llama-moe-cache.cpp:811, 1369`):**
   - In `LLAMA_MOE_CACHE_DISJOINT=1` mode, `allow_pin` is `false` because pinning an entire 512-expert tensor (`46.84 GiB`) would also lock the `21.60 GiB` of VRAM-prewarmed experts in RAM (pushing RSS from `35 GiB` → `53 GiB`).
   - Meanwhile, our `54.8%` host-resident cold experts (`25.24 GiB`) stay **unpinned**, forcing `copy_all_experts_separated()` (`src/llama-moe-cache.cpp:2045`) to issue ~276 tiny (~675 KiB) **pageable** `hipMemcpyHtoDAsync` calls per tensor (`8.73 ms/tensor` vs `5.83 ms/tensor` pinned, and blocking the worker thread synchronously!).

### B1 Implementation Steps

#### Step B1-0 — Baseline Pinning Smoke Check (5 min, zero C++ edits)
Before writing C++, verify whether ROCm 7.13 `hipHostRegister` (`cudaHostRegisterPortable | cudaHostRegisterReadOnly` at `ggml-cuda.cu:3965`) works cleanly on DISIRI's `mmap`'d GGUF when `GGML_CUDA_REGISTER_HOST=1` is set:
```bash
GGML_CUDA_REGISTER_HOST=1 LLAMA_MOE_CACHE_DISJOINT=0 LLAMA_MOE_CACHE_PIN_MIB=48000 \
  /home/asens/Projects/STRATA/handoff_b1_b2/bench_b1_b2.sh --label b1_0_fullpin_probe --cache-mib 21504
```
- **Check server log for:** `pin: pinned 47962.50 MiB of mmap'd weights in place` (or `failed to register ...` if `cudaHostRegisterReadOnly` is rejected by `amdgpu`/KFD on read-only `mmap`!).
- **Important ROCm/KFD Gotcha:** If `hipHostRegister(..., hipHostRegisterReadOnly)` fails on Linux `amdgpu`, check `ggml/src/ggml-cuda/ggml-cuda.cu:3965`: retry without `cudaHostRegisterReadOnly` (`hipHostRegisterDefault` or `hipHostRegisterPortable`) — verify in a 3-second test! Also check `ulimit -l` (currently `8192` KiB, though ROCm KFD/HMM typically does not use `RLIMIT_MEMLOCK` for `hipHostRegister`; verify empirically!).

#### Step B1-1 — Selective Cold-Span Pinning in `DISJOINT=1` Mode (`src/llama-moe-cache.cpp`)
- **Goal:** Keep `LLAMA_MOE_CACHE_DISJOINT=1` Host RSS at **`~35 GiB`** while pinning **ONLY the non-VRAM-cached (cold) expert byte ranges** (`~25.24 GiB`, fitting easily in DISIRI's 59.2 GiB RAM!).
- **Files & Anchors:**
  - `src/llama-moe-cache.cpp:811` (`moe_cache_pins`) — Add a `pin_ranges(reg, std::vector<std::pair<void*, size_t>> ranges)` method that registers strict page-aligned **interior** sub-ranges of cold expert runs (coalescing consecutive cold experts `[e0..e1]` per tensor, aligning `lo` UP and `hi` DOWN to `4096 B` page boundaries so we NEVER pin or fault in a VRAM-prewarmed expert page!).
  - `src/llama-moe-cache.cpp:1369–1375` — When `disjoint` is true AND `vram_prewarmed_bytes > 0` AND `LLAMA_MOE_CACHE_PIN_COLD` (default `1` when `GGML_CUDA_REGISTER_HOST=1` or explicitly enabled), compute the complement of the VRAM-prewarmed slots per layer (`slots[e] >= g.n_slots`), build coalesced interior-page-aligned cold spans, and register them via `pins.pin_ranges(...)`!
  - **Safety Gate:** Verify Host RSS stays **`<= 37 GiB`** (NOT 53 GiB!) and `MADV_DONTNEED` VRAM pages stay evicted (check `VmRSS` in `bench_b1_b2.sh`).
  - **Guardrail:** If registering ~35,000 small scattered `hipHostRegister` ranges hits a KFD VMA/mapping limit or slows startup >3s, **STOP** and immediately pivot to Step B1-2 (pinned host gather-staging) and Track B2 (where there are only `48 × 3 = 144` contiguous `*_exps_cold` tensors to pin!).

#### Step B1-2 — Span Coalescing & Pinned Staging Benchmark in `copy_all_experts_separated` (`src/llama-moe-cache.cpp:2045`)
- **Problem:** Even when pinned, ~276 separate 675 KiB `hipMemcpyHtoDAsync` calls pay ~10 µs dispatch overhead each (`~2.8 ms/tensor`).
- **Evaluate Two Options (A/B benchmark both, keep only winners):**
  1. **Gap-Bridging / Run Coalescing:** If two cold miss spans are separated by only `1` hot expert (`675 KiB`) AND that page is already resident (non-disjoint or pinned), check if bridging 1-expert gaps cuts HtoD call count by 50% (only when safe without SSD page faults in disjoint mode!).
  2. **Async Multi-Threaded Gather into Dual Pinned Host Bounce Buffers (`2 × 256 MiB` `ROCm_Host`) vs. Direct Pinned Spans:** Note our earlier microbenchmark showed CPU memcpy from DDR5 at 51 GB/s capped at 19.9 GB/s; **re-test now under EXPO I (`74.66 GB/s` DDR5!)** — at 74.7 GB/s DDR5, parallel AVX-512 gather + 1 single contiguous `51.4 GB/s` pinned HtoD + 1 tiny HIP scatter kernel could reach **~30–35 GB/s** even on completely unpinned `DISJOINT=1` mmap!
- **Validation:** Run `handoff_b1_b2/bench_b1_b2.sh --label b1_final --cache-mib 21504` and `--cache-mib 22272`. Keep & commit on `strata-disiri` ONLY if prefill improves cleanly without regressing decode (`>= 71 t/s` @ 22272) or breaking greedy SHA-256 parity.

---

## Track B2: Production Contiguous Dual-Band Mixed-Precision + Contiguous Cold Pinning (`~1,800–2,200+ t/s` Prefill + Lower KLD)

### Why B2 Solves Both Prefill Speed AND Model Quality Simultaneously
Phase 2D already merged pure-GGUF Dual-Band loading (`src/llama-arch.{h,cpp}`, `src/llama-model.h`, `src/models/qwen4exp.cpp`, `src/llama-graph.cpp:2598,2773`) and the streaming packer (`tools/pack_dual_band.py`), proving **−33.9% Mean KL Divergence** on `Qwen4-35B-A3B`.

Now applying Dual-Band to a **125B+ model** unlocks TWO huge architectural advantages over scattered dynamic caching:
1. **Zero Scatter During Prefill:** Every layer has only **ONE** contiguous `blk.<il>.ffn_{gate,up,down}_exps_cold.weight` tensor in RAM (`~180 MiB` each, **144 tensors total** instead of ~40,000 scattered spans!).
2. **1-Call Contiguous Pinned `51.4 GB/s` DMA + Async Double-Buffer:**
   - Pinning ONLY `*_exps_cold` (`144` tensors totaling `~25 GiB`) takes `< 200 ms` at startup, keeps Host RSS at **`~35 GiB`**, and lets Phase 2C's `prefill_prefetch_state` upload each cold tensor in **ONE single contiguous `51.4 GB/s` `hipMemcpyHtoDAsync`** (`~3.5 ms/tensor`) while `compute_be` runs hot+cold MoE GEMMs (`~5.4 ms/tensor`) — **100% compute-bound prefill (`~1,800–2,200+ tok/s`)!**

### B2 Implementation Steps

#### Step B2-1 — Wire Dual-Band Cold Tensors into Phase 2C Async Prefetch & Selective Pinning (`llama.cpp`)
- **Files & Anchors:**
  - `src/llama-context.cpp:623` (`prefill_prefetch_state::init`) — Currently collects `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps` (host weights). Extend `maybe_add(...)` to ALSO collect `l.ffn_gate_exps_cold`, `l.ffn_up_exps_cold`, `l.ffn_down_exps_cold` in forward layer order when they are host-resident (`ggml_backend_buffer_is_host(t->buffer)`), so Dual-Band prefill gets automatic 2-slot async prefetch on `copy_be`!
  - `src/llama-context.cpp:3528` (`sched_copy_experts`) — For a Dual-Band cold tensor (`src->ne[2] == n_cold`), verify `all_experts_active` (`ids->ne[0] * ids->ne[1] >= 4 * n_expert` or `cold_ids` active) uploads the entire contiguous `*_exps_cold` tensor cleanly via `prefill_prefetch_state` (1 single `ggml_backend_tensor_set_async(copy_be, stage_t, src->data, 0, ggml_nbytes(src))` — zero `copy_experts` scatter!).
  - `src/llama-model.cpp` / `src/llama-context.cpp` — Add opt-in `LLAMA_PIN_COLD_EXPERTS=1`: pins all `ffn_{gate,up,down}_exps_cold.weight` tensors (`144` contiguous `mmap` ranges) via `ggml_backend_register_host_buffer` at context init, unregistering cleanly on destroy!
  - **Check `ggml/src/ggml-cuda/ggml-cuda.cu:2451` / `mmq.cu` for Dual-Band Prefill:** Verify that when `ggml_backend_offload_op` offloads `cold_out`'s `mul_mat_id` to `ROCm0` during large-batch prefill (`n_tokens = 2048`) with negative IDs (`cold_ids[i] == -1` for hot tokens), `mul_mat_id` on `ROCm0` produces **bit-identical** outputs to CPU (`KL = 0.0`) and zero NaNs!

#### Step B2-2 — Multi-Domain High-Coverage Calibration Trace (`calibrate_multidomain.py`)
- **Lesson Learned from Phase 2D:** A tiny 512-token calibration trace only achieved ~65–70% static hot-band hit rate on unseen prompts (yielding `43.6 t/s` static vs `54.4 t/s` dynamic LRU).
- Run `/home/asens/Projects/STRATA/handoff_b1_b2/calibrate_multidomain.py` to record **30K–60K tokens** across 4 balanced domains (C++/Python code, math/algorithms, systems prose, structured JSON/reasoning) and build a high-coverage `EPF1` profile (`static top-40–45% hit rate >= 85%` on unseen held-out prompts!).
- Verify held-out static hit rate *before* packing using `tools/profile_experts.py` on a separate held-out trace!

#### Step B2-3 — Validate End-to-End Contiguous Dual-Band on `Qwen4-35B-A3B` First, Then Target 125B+
1. **Fast Verification on `Qwen4-35B-A3B` (~15 min):**
   - Pack Dual-Band `40% UD-Q4_K_XL (VRAM) + 60% GSQ-RCO-IQ3_S (CPU)` using the new multi-domain `EPF1` profile.
   - Measure: (a) Prefill speedup with `LLAMA_PIN_COLD_EXPERTS=1` + Phase 2C 2-slot prefetch (target: **`> 2,400 t/s`**), (b) Decode speedup vs Phase 2D's `43.6 t/s` with the higher-coverage `EPF1` (target: **`>= 52–58 t/s`** with zero dynamic cache sync!), (c) PPL & KLD parity vs `UD-Q4_K_XL` (confirm `−30%+` KLD reduction holds on unseen text!).
2. **Scale to 125B+ Model (`Qwen3.8-Flash-Next` or 122B–230B Candidate):**
   - **Option 1 (Zero extra model download — pure speed test on existing 125B `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`):**
     - **Disk Space Guard:** `/` has `100 GiB` free, and shard 1 of `Qwen3.8-Flash-Next` is `~51 GiB`. Packing a second `51 GiB` file leaves `~49 GiB` free (**above the 25 GiB guardrail!**).
     - Run `tools/pack_dual_band.py --hot-gguf <shard1> --profile <multidomain.epf1> --hot-frac 0.45 --out <dualband-shard1>` (same quant both bands, isolating pure **contiguous cold pinning + zero-sync GPU/CPU** prefill & decode speedup!).
     - Benchmark 962 / 3.9K / 7.7K / 23K prefill (target: **`1,800–2,200+ t/s`**!) and decode (`>= 70 t/s`!).
   - **Option 2 (True Mixed-Precision 125B/230B Quality+Speed Build):**
     - If user approves downloading a second high/low quant pair (e.g., `Qwen3.5-122B-A10B` Q4_K + IQ2_XS or `Qwen3.8-Flash-Next` Q4_K hot + IQ2_XS cold), verify disk budget (`>= 25 GiB` free at all times) before downloading.
   - Clean up temporary large test GGUFs after benchmarking unless user chooses to keep the packed dual-band GGUF as production default!

---

## Guardrails & Completion Criteria

- **Target GPU:** Exclusively `--device ROCm0` (R9700).
- **Existing Service:** NEVER touch or restart `disiri-llama-server.service` (`qwen4-opt18-rc1` Vulkan — keep completely untouched, and leave it stopped if it auto-starts on reboot). Leave zero lingering `llama-server` processes when finished.
- **Disk Space:** Maintain **>= 25 GiB free** on `/` at all times (currently `100 GiB` free).
- **Parity Gate:** Every kept commit on `strata-disiri` must preserve coherent greedy (`temperature=0`) output and match baseline acceptance / PPL / KLD without NaNs or repetition loops; revert regressions cleanly.
- **Final Deliverables:**
  - Clean git commits on `strata-disiri` for kept B1 & B2 changes.
  - Updated `scripts/launch_strata_disiri.sh` (if B1/B2 flags improve default production performance).
  - Updated `handoff_b1_b2/state_b1_b2.json` and `README.md`.
  - Complete before/after benchmark report saved to `/home/asens/Projects/STRATA/handoff_b1_b2/results/B1_B2_REPORT.md`.
