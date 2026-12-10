# STRATA-DISIRI Track J Handoff: Breaking `80+ t/s` Single-User Decode, `110–120+ t/s` `2×64K` Multi-Agent & `160K–256K` Extended Context + Agentic Prefix Caching

**Date:** 2026-12-09  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `91 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` -> `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-i-mtp-gpu`, HEAD `34691e4`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `18708eb`, tag `strata-disiri-track-i`, 16 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_j/state_j.json`  
**Zero Downloads Required:** 100% local models & tools (`DB33-Blend50`, `MTP-shared-IQ4_NL-exps-Fused`, `MTP-shared-Q8_0`, `build-hip/bin/llama-quantize`, `.venv/bin/rocprofv3`, `profiles/qwen38_125b_blend50_coding_merged8k.epf1`).

---

## Executive Context & Five Connected Workstreams

Track I (`34691e4` / `18708eb`) reclaimed **`1,206 MiB` VRAM** via fused `IQ4_NL` MTP draft experts (`mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf`, `1,447.04 MiB`) and tuned RDNA 4 (`gfx1201`) multi-token `MMVQ` / `MMVQ_MOE` (`+22.3%` `Q6_K n=4`, `+18.2%` `Q8_0 n=4`, `+35.9%` `Q8_0 n=8`, `+59–86%` MoE `MUL_MAT_ID n=8`), delivering:
- **`speed-64k` (`1×64K`, 3-slot ZC):** **`75.67 / 72.73 / 64.12 t/s`** synth, **`70.12 t/s`** avg (`77.34 t/s` peak) on 6/6 `eval_prod_suite.py`, `74.22 t/s` raw coding, **`29,798 MiB` Peak VRAM** (`+2,582 MiB` spare headroom above 3-slot ZC!), `33.33 GiB` RSS.
- **`ctx-128k` (`1×128K`, FULL 3-slot ZC):** **`1,246 / 1,492 / 1,251 / 918 t/s`** pp, **`75.71 / 72.42 / 63.88 / 45.15 t/s`** tg @ up to 125K, **`31,427 MiB` Peak VRAM** (`+1,012 MiB` spare headroom above 3-slot ZC!).
- **`dual-2x64k` (`2×64K`, FULL 3-slot ZC):** **`69.79 t/s`** prod (6/6), **`95.52 t/s`** (512g after 42K park) / **`108.27 t/s`** (256g) combined 2-slot decode, **`31,408 MiB` Peak VRAM** (`+962 MiB` spare headroom above 3-slot ZC!).

Track I's `rocprofv3` + `GGML_SCHED_PROFILE` traces pinpointed **every remaining millisecond** of the `38.6–39.3 ms` single-user verify step and the `55–58 ms` 2-slot verify step:
- **MTP Draft `lm_head` (`output.weight`, `Q6_K`, `497.31 MiB`):** `3 × 825 µs = 2.474 ms/step` (100% GDDR6 bandwidth bound at `662 GB/s` — **50% of all draft time!**) + `~0.42 ms/step` `ctx_dft` graph-rebuild ping-pong (`process()` `n=4` ↔ `draft0` `n=1`).
- **Exposed CPU `cold_out` tails (`~3.0 ms/step` on `1×64K`; `~22 ms/step` bottleneck on `2×64K`):** Uniform `171` hot experts/layer leaves boundary layers (`blk.0` `723 µs` stall, `blk.47` `508 µs` stall) CPU-bound, and our Zen 5 AVX-512 multi-column kernels stop at `ny = 4` (streaming weights twice when 5–8 tokens hit a cold expert in `2×64K`).
- **RDNA 4 `MMVQ_MOE` `IQ3_XXS` (`6.58 ms/step` total hot MoE):** `IQ3_XXS` (`89.2 µs`, 72 VGPRs, `~210 GB/s`) is slower than 47%-larger `IQ4_NL` (`51.0 µs`, 40 VGPRs).
- **Tiny kernel dispatch overhead (`~4.9 ms/step` launch gaps + `3.2 ms` active across `1,811` micro-kernels):** `596` `quantize_q8_1` + `1,215` elementwise/copy dispatches per step.
- **Unspent `1.0–2.6 GiB` VRAM headroom + `~25 GiB` free host RAM:** Ready to unlock `1×160K` (`q8_0` 3-slot ZC), `1×256K` native context (`q4_0` KV 2–3 slot ZC), and `--cache-ram` multi-repo agentic prefix caching.

Track J packages **all five** workstreams into clean, modular, independently-testable phases (`J0 → J1 → J2 → J3 → J4 → J5 → J6`). Each phase has a strict parity + performance promotion gate so only proven net wins ship.

---

## Pre-Audited Files, Line Numbers & Exact Math

### Workstream 1 (`J1`) — MTP Draft `lm_head` Acceleration & Dual-Graph `ctx_dft` Reuse
- **Verified zero-C++ entry point (`src/llama-model.cpp:4499-4527`):** `llama_model_borrow_shared_tensors(dft, tgt)` checks `if (dft->output == nullptr && tgt->output != nullptr)` before borrowing `output.weight` (`[2560, 248320]` `Q6_K`, `497.31 MiB`). Therefore, embedding a re-quantized `output.weight` directly inside the MTP GGUF automatically keeps `token_embd.weight` borrowed while using the draft's own fast `output.weight`!
  - `IQ4_XS` (`4.25 bpw`): **`322.1 MiB`** → projected `~530 µs × 3` (**`-0.90 ms/step`**, zero C++ changes!).
  - `Q3_K` / `IQ3_XS` (`3.3–3.5 bpw`): **`~250–265 MiB`** → projected `~420 µs × 3` (**`-1.20 ms/step`**, zero C++ changes — check acceptance!).
  - **Vocab-Shortlisted Draft `output.weight` (top `32K` or `64K` frequent tokens + `I32` `draft_vocab_map`):** **`64–128 MiB`** (at `IQ4_NL`/`Q6_K`) → projected `~130–240 µs × 3` (**`-1.75 to -2.05 ms/step`!!**), requiring a small clean remap hook in `llama-model.cpp` / `common/speculative.cpp` (`draft-mtp`). *(Note: target verification remains 100% lossless over the full `248,320` vocab!)*
- **Dual-Graph `ctx_dft` Reuse (`src/llama-context.cpp:2418-2455`, `3577-3579`, `src/llama-context.h:473-476`):**
  - `gf_res_prev[0]` (`n_outputs == 0`, used by `draft-mtp::process()`, `n=4`) and `gf_res_prev[1]` (`n_outputs > 0`, used by `draft-mtp::draft()`, `n=1`) currently invalidate each other via `gf_res_prev_active == res` because they share one `ggml_backend_sched_t`.
  - Giving `ctx_dft` (small 1-layer decode graphs, `~5 MiB` at `n <= 8`) a dedicated secondary decode scheduler OR preserving both `n_outputs == 0` and `n_outputs > 0` graph allocations eliminates the `~350–420 µs/step` rebuild + realloc ping-pong on `process()` and `draft0`.

### Workstream 2 (`J2`) — Non-Uniform Per-Layer Hot Band & RDNA 4 `IQ3_XXS` `vec_dot` Audit
- **Verified native engine support for per-layer variable `n_hot` / `n_cold`:**
  - `src/models/qwen4exp.cpp:315-330` already reads `n_hot = w_hot_down->tensor->ne[2]` and `n_cold = w_cold_down->tensor->ne[2]` **independently per layer `il`**!
  - `src/llama-model.cpp:2231` already tracks `min_n_cold` per layer; `src/llama-graph.cpp:2602-2645` uses each layer's `ffn_exp_map_hot` / `ffn_exp_map_cold` independently!
  - `tools/pack_dual_band.py` currently uses a uniform `--hot-frac 0.334` (`171` hot / `341` cold on all 48 layers). Adding `--adaptive-hot-budget` (using EPF1 per-layer cumulative mass curves or measured per-layer CPU `cold_out` stalls from `GGML_SCHED_PROFILE` / `rocprofv3`) lets us allocate e.g. `220–260` hot experts on high-entropy boundary layers (`blk.0`, `blk.1`, `blk.46`, `blk.47`) and `155–165` on peaked middle layers while keeping **total hot VRAM identical (`23,180 MiB`)** and **`max(cold_tensor_nbytes)` within the 3-slot ZC staging budget** (`<= 566.11 MiB` per slot, or verify `free_vram`!).
  - *(Critical pre-check: check `prefill_prefetch` slot sizing in `src/llama-context.cpp`! `max_cold_tensor_bytes` sets the size of each of the 3 zero-copy staging slots (`3 × max_cold_bytes`). Increasing `n_cold` on an `IQ4_XS` layer like `blk.47` would raise `max_cold_bytes` above `566.11 MiB`, whereas decreasing `n_cold` on `blk.47` (`IQ4_XS`) and increasing `n_cold` on `IQ3_XXS` middle layers (`407.93 MiB` cold today — `158 MiB` below `566.11 MiB`!!) actually **SHRINKS** the 3-slot ZC staging ring and **SAVES EXTRA VRAM**!!)*
- **RDNA 4 `IQ3_XXS` Audit (`ggml/src/ggml-cuda/vecdotq.cuh:1235`, `ggml/src/ggml-cuda/mmvq.cu:55,997`):**
  - `mul_mat_vec_q_moe<IQ3_XXS, 2>` currently uses `72 VGPRs` and runs at `89.2 µs` (`~210 GB/s`), slower than 47%-larger `IQ4_NL` (`51.0 µs`, `40 VGPRs`). Audit `vec_dot_iq3_xxs_q8_1` (table loads, bit extraction, VGPR pressure / `__launch_bounds__` occupancy on `gfx1201`) and microbenchmark with `test-backend-ops perf -b ROCm0 -o MUL_MAT_ID -p "type_a=iq3_xxs"`.

### Workstream 3 (`J3`) — RDNA 4 `quantize_q8_1` Reuse & `qwen4exp` Micro-Op Fusion
- **`ggml/src/ggml-cuda/mmvq.cu:1688-1694` + `ggml/src/ggml-cuda/ggml-cuda.cu`:**
  - `quantize_q8_1` runs `596 times/step` (`0.79 ms` active + `~0.8 ms` dispatch gaps = **`~1.6 ms/step`**). Many sibling ops share the exact same `src1` tensor (`attn_q/k/v`, `ffn_gate/up_shexp`, `hc_*` projections, `hot_out` + `shexp`).
  - Audit `ggml/src/ggml-cuda/fusion.cu` for: (a) reusing a cached `src1_q8_1` buffer within a split when consecutive `MUL_MAT` nodes share `(src1->data, ne10..ne13, nb11..nb13)` (must remain 100% HIP-Graph capture safe!), and (b) fusing `RMSNorm + quantize_q8_1` or `qwen4exp` elementwise chains (`scale + silu`, `sigmoid + mul + add` in `shexp`, `dsv4_hc` chains) to cut `500–800` tiny kernel launches/step.

### Workstream 4 (`J4`) — Extended Context (`1×160K`, `1×256K` Native) & Agentic `--cache-ram`
- **Exact Verified KV + Compute Scaling (`DB33-Blend50` + `IQ4_NL-exps-Fused` MTP, `ubd=256`):**
  - Compiled FlashAttention K-V combos in `build-hip` (`CMake` output verified): **`f16-f16; q4_0-q4_0; q8_0-q8_0; bf16-bf16; f8_e4m3-f8_e4m3`** *(note: symmetric `q4_0/q4_0` and `q8_0/q8_0` are already compiled; asymmetric `q8_0/q4_0` would require adding it to CMake `GGML_CUDA_FA_ALL_QUANTS` or `FA_KV_TYPES`)*.
  - Measured Δ per `+64K` context (`q8_0/q8_0` target + `f16` draft): `+1,020 MiB` target KV + `+160 MiB` draft KV + `+375 MiB` target compute + `+16 MiB` draft compute = **`~1,571 MiB / +64K`** (`~785 MiB / +32K`).

| Target Profile (`DB33-Blend50` + `IQ4_NL-Fused` MTP, `ubd=256`) | Target KV / Draft KV | Projected `free_vram` | Projected ZC Slots | Projected Peak VRAM (`< 32,300`) | Goal |
| :--- | :---: | ---: | :---: | ---: | :--- |
| **`ctx-160k` (`1×163,840`, `-np 1`)** | `q8_0/q8_0` / `f16` | **`~2,693 MiB`** | **3-slot ZC!!** | **`~32,200 MiB`** | Lossless `q8_0` 160K with full 3-slot ZC |
| **`ctx-256k` (`1×262,144`, `-np 1`)** | `q4_0/q4_0` / `q8_0` (or `f16`) | **`~2,258–2,578 MiB`** | **2–3-slot ZC!!** | **`~31,900–32,200 MiB`** | Full native `256K` context (verify KLD/PPL + needle recall!) |
| **`speed-64k` / `dual-2x64k` + `--cache-ram 8192`** | `q8_0/q8_0` / `f16` | Unchanged (`5,048` / `3,428 MiB`) | **3-slot ZC** | Unchanged (`29,798` / `31,408 MiB`) | Instant multi-repo prefix switching in host RAM (verify RSS `<= 37.0 GiB` + 0 swap!) |

### Workstream 5 (`J5`) — `2×64K` Multi-Agent `ny = 6..8` Zen 5 AVX-512 Cold-Band Kernels
- **Pre-audited locations (`ggml/src/ggml-cpu/ggml-cpu.c:1262,1670` and `ggml/src/ggml-cpu/arch/x86/quants.c`):**
  - Track H capped multi-column cold-band weight reuse at `const int ny = (int) MIN(4, ir1_end - iir1);` (`ny = 2..4`).
  - Under simultaneous 2-slot MTP decode (`-np 2`, `n_tokens = 8`), hot-tail cold experts hit by `5..8` tokens stream their weights from DDR5 **twice** (`4 + 1..4`).
  - Extending our bit-exact AVX-512BW/VNNI/VBMI kernels (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ4_NL`, `Q2_0`) to **`ny = 6..8`** (or `ny = 8` in two 4-col accumulators sharing one weight dequant in ZMM registers — Zen 5 has **32 ZMM registers**, plenty for 8 `acc` + weight + 8 `y` loads!) cuts DDR5 cold traffic directly during `2×64K` simultaneous decode (`95.5–108.3 → 110–125+ t/s` combined!), with **100% bit-exact parity** on `1×64K` (`ny <= 4` untouched!).

---

## Strict Guardrails

1. **GPU Exclusivity:** Use `--device ROCm0` exclusively.
2. **Untouched Legacy Service:** **NEVER** modify, stop, disable, or restart `disiri-llama-server.service` (`qwen4-opt18-rc1` Vulkan).
3. **Zero Lingering Processes:** Stop every temporary `llama-server` / `llama-perplexity` / `llama-bench` process between steps and before finishing; stop `strata-disiri-llama.service` after any smoke test.
4. **Production Ceilings:**
   - **Host RSS `<= 37.0 GiB`** (zero swap growth — watch `--cache-ram` carefully so `33.5 GiB + cache_ram <= 37.0 GiB`, i.e., test `--cache-ram 2048` / `3072` rather than overshooting!).
   - **Peak VRAM `< 32,300 MiB`** (explicitly record 3-slot vs 2-slot ZC).
   - **`>= 25 GiB` free on `/`** at all times (`91 GiB` free at start; delete any rejected candidate GGUFs before finishing!).
5. **Zero Downloads:** Do **not** download any model files.
6. **Correctness & Parity Gate:**
   - Every C++ engine change MUST pass `test-backend-ops` (`ROCm0` + `CPU`), `test-moe-cache-ops` (14/14), and full 3-gate `tools/verify_strata_disiri.sh` (**100% bit-exact `Q8_0` MTP golden SHAs** `96602c52ea0bdc2e` / `ed16f9891ef8a678` / `d383e6a4f092f2d0` intact!).
   - Any new MTP draft `output.weight` or `q4_0` 256K KV profile MUST be validated on 6/6 `eval_prod_suite.py` + needle/long-context recall + KLD/PPL check.
7. **Git & Secret Hygiene:** Commit atomic C++ patches on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-j`, run `./scripts/sync_patches.sh`, verify zero secrets in `git diff --cached`, and push `main` + tag `track-j-80tps-256k` to `origin`.

---

## Ordered Execution Plan (`J0 -> J1 -> J2 -> J3 -> J4 -> J5 -> J6`)

### Step J0 — Host Sanity & Track I Baseline Confirmation
1. Confirm clean host state (`pgrep -af 'llama-'`, both services inactive, `>= 90 GiB` free on `/`) and run `/home/asens/Projects/STRATA/tools/verify_strata_disiri.sh --quick`.
2. Record a baseline `speed-64k` run with `bench_j.sh --label j0_baseline_64k --prompts "512 4096 24576"` (expected: `~75.7 / 72.7 / 64.1 t/s`, `29,798 MiB` Peak VRAM).

---

### Step J1 — MTP Draft `lm_head` Acceleration & Dual-Graph `ctx_dft` Reuse
1. **Zero-C++ Draft `output.weight` Sweep:**
   - Write a small helper `handoff_j/embed_mtp_output.py` that extracts `output.weight` from `DB33-Blend50`, re-quantizes it via `llama-quantize` (or gguf quantizer) to **`IQ4_XS` (`322 MiB`)**, **`IQ4_NL` (`341 MiB`)**, and **`Q3_K` / `IQ3_XS` (`~255 MiB`)**, and appends it to `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf`.
   - Benchmark on `DB33-Blend50` `1×64K` (`bench_j.sh`): measure draft `ms/call` (`5.33 → ~4.1–4.4 ms`), MTP acceptance rate (`>= 69%` on `eval_prod_suite.py`), net `decode_tps`, and VRAM cost (`+255–341 MiB`).
2. **Vocab-Shortlisted Draft `output.weight` Prototype (Stretch / High-ROI):**
   - If full-vocab `IQ4_XS`/`Q3_K` saves `~0.9–1.2 ms/step`, prototype a **top-32K / top-64K vocab-shortlisted draft `output.weight`** (`~65–130 MiB` VRAM, `-1.8 to -2.1 ms/step`, targeting **`80+ t/s`**!) with clean token-ID remapping in `common_speculative_impl_draft_mtp`.
   - Verify 6/6 `eval_prod_suite.py` + multi-domain coding/JSON/tool-calling acceptance (ensure special/code/JSON tokens are always included in the shortlist!).
3. **Dual-Graph `ctx_dft` Reuse:**
   - Profile `process()` (`n=4`) ↔ `draft0` (`n=1`) rebuild overhead with `rocprofv3` / timer; implement clean dual-graph preservation for small `ctx_dft` contexts (saving `~0.3–0.4 ms/step`), and verify `test-backend-ops` + `verify_strata_disiri.sh --quick`.
4. Delete rejected MTP GGUF candidates immediately after J1!

---

### Step J2 — Non-Uniform Per-Layer Hot Band & RDNA 4 `IQ3_XXS` `vec_dot` Audit
1. **Per-Layer Stall Profiling:**
   - Run a short `rocprofv3` or instrumented `GGML_SCHED_PROFILE` capture on `DB33-Blend50` `1×64K` and `2×64K` to print exact per-layer (`il = 0..47`) CPU `cold_out` µs vs GPU `hot_out + shexp` µs!
2. **RDNA 4 `vec_dot_iq3_xxs_q8_1` Optimization:**
   - Audit `ggml/src/ggml-cuda/vecdotq.cuh:1235` on `gfx1201` (`72 VGPRs`, `89.2 µs` vs `IQ4_NL` `51.0 µs`). Test VGPR reduction / `__launch_bounds__` / unroll / LUT optimizations in `test-backend-ops perf -b ROCm0 -o MUL_MAT_ID -p "type_a=iq3_xxs"`. Keep ONLY if it passes `1518/1518` `MUL_MAT_ID` and yields net end-to-end `ms/step` improvement with bit-exact `Q8_0` golden SHAs!
3. **Non-Uniform Per-Layer Hot Band (`pack_dual_band.py --adaptive-hot-budget`):**
   - Extend `tools/pack_dual_band.py` to accept a per-layer hot-expert count map (`--per-layer-hot <json>`) that shifts hot slots from low-entropy middle `IQ3_XXS` layers into high-entropy boundary layers (`blk.0–2`, `blk.45–47`, including `IQ4_XS` layers — which ALSO shrinks `max_cold_tensor_bytes` below `566.11 MiB` and reduces 3-slot ZC staging VRAM!).
   - Pack a test GGUF ONLY if `>= 60 GiB` free on `/` (`DB33` is `~50 GiB` — check `df -h /` first! With `91 GiB` free, a second `~50 GiB` shard leaves `~41 GiB >= 25 GiB`!). Benchmark head-to-head against uniform `DB33-Blend50` on `1×64K` + `2×64K` + `eval_prod_suite.py` + unseen PPL/KLD; promote ONLY if it decisively beats uniform `DB33-Blend50`, and remove the losing shard before finishing!

---

### Step J3 — RDNA 4 `quantize_q8_1` Reuse & `qwen4exp` Micro-Op Fusion
1. Audit `ggml/src/ggml-cuda/fusion.cu` and `mmvq.cu:1688` to implement the top 1–2 highest-ROI dispatch reductions:
   - **Candidate 3A:** Per-split `src1_q8_1` cache in `ggml_backend_cuda_context` (reusing the quantized `Q8_1` activation buffer across sibling `MUL_MAT`s sharing an unmodified `src1` tensor, HIP-Graph safe!).
   - **Candidate 3B:** Fuse `qwen4exp` hot elementwise chains (`scale + silu`, `sigmoid + mul + add` on `shexp`, or `RMSNorm + quantize_q8_1`).
2. Verify `test-backend-ops` (`ROCm0`), `test-moe-cache-ops` (14/14), `GGML_CUDA_GRAPH_DEBUG=1` (zero HIP-Graph regressions!), and `bench_j.sh` (`1×64K` + `Q8_0` golden SHA parity).

---

### Step J4 — Extended Context (`1×160K`, `1×256K` Native) & Agentic `--cache-ram`
1. **`ctx-160k` (`-c 163840 -np 1 -ctk q8_0 -ctv q8_0`):**
   - Benchmark with `bench_j.sh --label j4_ctx_160k_q8 --ctx 163840 --prompts "512 4096 24576 65536 140000"`.
   - Confirm **3-slot ZC**, Peak VRAM `< 32,300 MiB`, RSS `<= 37.0 GiB`, zero swap.
2. **`ctx-256k` (`-c 262144 -np 1 -ctk q4_0 -ctv q4_0`):**
   - Benchmark with `bench_j.sh --label j4_ctx_256k_q4 --ctx 262144 --kv-k q4_0 --kv-v q4_0 --prompts "512 4096 24576 65536 200000"`.
   - Also check whether `--spec-draft-kv` or `q8_0` draft KV is supported / pushes `256K` into full 3-slot ZC, and run a **needle-in-a-haystack recall + `eval_prod_suite.py`** check on `q4_0/q4_0` KV to verify quality!
3. **Agentic Multi-Repo `--cache-ram` Benchmark (`speed-64k` & `dual-2x64k`):**
   - Test `--cache-ram 2048` and `--cache-ram 3072` (keeping total Host RSS `<= 37.0 GiB` and `SwapDelta == 0`!) across 3 alternating `24K–40K` repo prompts; measure prompt-restore latency (`cache_n` hit rate & TTFT drop from `~25s` to `< 1s`!).

---

### Step J5 — `2×64K` Multi-Agent Zen 5 AVX-512 `ny = 6..8` Cold-Band Kernels
1. Extend `ggml/src/ggml-cpu/ggml-cpu.c` (`ny = MIN(8, ir1_end - iir1)`) and our Track H Zen 5 AVX-512BW/VNNI/VBMI kernels (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ4_NL`, `Q2_0`) to support `ny = 5..8` (two 4-column ZMM accumulator groups sharing a single weight dequant pass from DDR5 — leaving `ny = 1..4` 100% untouched for bit-exact `1×64K` parity!).
2. Verify `test-backend-ops test -b CPU -o MUL_MAT_ID` (including `n=6, 8`!) and `test-backend-ops perf -b CPU -o MUL_MAT_ID` (`n=8` speedup!).
3. Re-run `handoff_h/bench_dual_slot.py` (`--park-tokens 40960 --concurrent-tokens 4096 --n-predict 512` and `256`) on `dual-2x64k` and record combined simultaneous 2-slot decode t/s (targeting **`110–125+ t/s`**!), Peak VRAM, Peak RSS, and SwapDelta!

---

### Step J6 — Real-Workload Validation, Deployment, Patch Sync, Full Regression & GitHub Push
1. Validate final winning stack on `speed-64k`, `dual-2x64k`, and any promoted `ctx-160k`/`ctx-256k` profiles via `handoff_d/eval_prod_suite.py` (6/6 PASS) + exact 3-prompt raw coding eval (`eval_hip_uaf_debug`, `eval_agentic_ci_tools`, `eval_lruk_bash_bench`).
2. Update `scripts/launch_strata_disiri.sh` (add `ctx-160k` / `ctx-256k` profiles and `--cache-ram` default if promoted), `scripts/strata-disiri-llama.service`, `/home/asens/.config/systemd/user/strata-disiri-llama.service` (`daemon-reload`), and `scripts/switch_disiri_model.sh`, run live authenticated smoke test, and stop cleanly.
3. Commit atomic C++ patches on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-j`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, and pass full 3-gate `tools/verify_strata_disiri.sh` + `test-moe-cache-ops` (14/14).
4. Write `/home/asens/Projects/STRATA/handoff_j/results/FINAL_REPORT_J.md`, update `handoff_j/state_j.json` and `README.md`.
5. Final audit: zero lingering `llama-*` processes, `disiri-llama-server.service` untouched (`inactive`), `strata-disiri-llama.service` inactive, `>= 25 GiB` free on `/` (all rejected test GGUFs removed), zero secrets in `git diff --cached`; commit on `main`, create annotated tag `track-j-80tps-256k`, and push `git push origin main --follow-tags`.
