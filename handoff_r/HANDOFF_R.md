# STRATA-DISIRI Track R Handoff: Breaking the Dual-Band Split Wall (`Zero-Copy Mapped PCIe 5.0` + `ctx-256k` VRAM Reinvestment), Speculative Yield Multiplier (`140–160+ t/s` Long-Ctx / Repo Hybrid N-Gram + Self-Distilled MTP Head), and Second-Wave RDNA 4 Fusions

**Date:** 2026-12-11  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3: CCD0 cores `0–7`, CCD1 cores `8–15`) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `87 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` -> `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-q-115tps-hybrid-mtp-zen5`, HEAD `4e2e789`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `f2a0f4f`, tag `strata-disiri-track-q`, 50 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_r/state_r.json`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_r/bench_r.sh` (plus `/home/asens/Projects/STRATA/handoff_o/bench_multi_slot.py`, `/home/asens/Projects/STRATA/handoff_d/eval_prod_suite.py`, `/home/asens/Projects/STRATA/handoff_j/bench_j4_needle_and_cache.py`)  
**Local Assets Ready:** `DB33-Blend50-Fused` (`55 GiB`), `IQ3_S` (`78 GiB`), `MTP-shared-IQ4_NL-exps-Fused` (`1.5 GiB`), `MTP-shared-Q8_0` (`2.6 GiB`), `profiles/qwen38_125b_db33.imatrix` (`627 MiB`), `profiles/qwen38_125b_blend50_coding_merged8k.epf1`, `profiles/qwen38_125b_coding_agentic.epf1`, `tools/stream_repack_cold.py`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `handoff_q/results/q0_rocprof_summary.txt`, `handoff_q/results/FINAL_REPORT_Q.md`.

---

## Executive Context & Three Connected Pillars (`R1` + `R2` + `R3`)

Track Q (`4e2e789` / `f2a0f4f`, 6 atomic commits `0045–0050`) delivered:
- **`c876347` (Patch 0045):** Opt-in zero-copy hybrid prompt-lookup + MTP drafter (`LLAMA_MTP_HYBRID_NGRAM=1`, `min=4, max=12`, discrete HIP-Graph buckets, acceptance circuit breaker, `N_DECODE_OUT_SLOTS=16`) + `argmax_margin_f32` (`LLAMA_MTP_EARLY_STOP_MARGIN`, opt-in). Lifted code editing/refactoring `85.99 -> 109.51 avg` (`+27.4%`) and `90.90 -> 127.64 peak t/s` (`+40.4%`) with exact greedy SHA parity (`80.5%` acceptance), and coding peak to `110.26 t/s`.
- **`231f4a4` (Patch 0046):** Zen 5 AVX-512-VNNI/VBMI (`vpdpwssd`, `vpermt2b`, hoisted `perms[4]`) cold-band `IQ3_S`/`IQ3_XXS`/`IQ2_S` kernels saturating **`99.3–100%` of DISIRI's `74.66 GB/s` DDR5-6000 EXPO I peak** on native GGUF layout (`0 MiB` extra RAM, `0.0000 KLD`, `1,526/1,526` CPU `MUL_MAT_ID` PASS).
- **`ce5158f`, `4c42fb5`, `6c44726`, `f2a0f4f` (Patches 0047–0050):** Single-launch 1024-thread 8-copy LDS-privatized `top_k_radix_fused` (`-108` launches/c, `0` temp global allocs, **`-419 to -484 MiB` peak VRAM** on `ctx-256k`, `534/534` `TOP_K` PASS), `ADD(moe,shexp)+SCALE+SIGMOID+SCALE+DSV4_HC_POST+RMS_NORM+MUL` fusion (`-48` `op_add` launches/c), decode-only direct `Q4_0`/`Q8_0` RDNA 4 WMMA FA for `K > 16384` (`4,516/4,516` `FLASH_ATTN_EXT` PASS), and scoped `!ggml_cuda_tensors_overlap(li, k_idxs)` guard fixing the Layer-47 `pool_cells` leaf-aliasing crash at `46,757` tokens.

Measured Track Q production baselines (`f2a0f4f`, all 3-gate `verify_strata_disiri.sh` golden SHAs 100% bit-exact, all 6 profiles `< 32,300 MiB` VRAM & `<= 37.0 GiB` RSS & `0` swap):
- **`speed-64k` (`warm=0,47,2,1`, `admax=1[2..6]+q4_0`, `hngram=1[4..12]`, `cache-ram=3072`):** **`109.51 avg / 127.64 peak t/s`** code editing (`+40.4%`), **`90.72 avg / 110.26 peak t/s`** greedy coding, `97.04 / 87.06 / 92.36 t/s` (`256g dmax=4`), `6/6` prod PASS (`81.27 avg / 86.00 peak` `h=0`; `78.93 / 84.94` `h=1`), `32,274.3 MiB` VRAM, `33.99 GiB` RSS.
- **`ctx-160k` (`q8_0/q8_0`, `warm=0:341`, `admax=1[2..6]+q4_0`):** `90.56 / 85.80 / 87.11 / 89.10 t/s` (`+1.87` @ 157K), `1,040.4 t/s` 157K pp, **`32,106.5 MiB` VRAM** (`-143.8 MiB`), `33.56 GiB` RSS.
- **`ctx-256k` (`q4_0/q4_0`, `warm=0:288`, `admax=1[2..6]+q4_0`):** **`81.06 t/s`** @ 216K (`1,021.0 t/s` pp), **`233K` needle PASS @ `31,692.6 MiB` VRAM** (`-483.5 MiB`!), `6/6` prod PASS (`81.15` peak @ `31,811.6 MiB`), `33.42–33.50 GiB` RSS.
- **`dual-2x64k` (`q8_0/q8_0`, `warm=0,47,22:100`, `dmax=3`):** **`88.59 t/s`** @ 34K reuse (`+2.40`, `99.99%` ret.), `111.04 t/s` combined, `32,235.4 MiB` VRAM, `33.54 GiB` RSS.
- **`quad-4x32k` (`q8_0/q8_0`, `warm=0:256`, `dmax=2+q4_0`):** `72.89 t/s` @ 25K reuse (`99.98%` ret.), **`129.39 t/s` (4K) / `149.42 t/s` (1K)** combined, `32,124.3 MiB` VRAM, `34.20 GiB` RSS.
- **`dual-2x128k` (`q4_0/q4_0`, `warm=0:341`, `dmax=3+q4_0`):** `81.55 t/s` @ 102K reuse (`100.0%` ret.), **`105.35 t/s`** combined (`+3.97`), `31,999.3 MiB` VRAM, `33.06 GiB` RSS.

With Zen 5 cold-band `IQ3_S`/`IQ3_XXS`/`IQ2_S` compute now **roofline-saturated at DDR5-6000 peak (`74.66 GB/s`)**, post-Track-Q profiling shows **three orthogonal, high-leverage pillars** that attack the remaining `~39–41 ms/cycle` wall time without degrading target model quality (`0.0000 KLD`):

---

### Pillar 1 — Workstream R1: Break the Dual-Band Split Wall (`~9–10 ms/c`, ~23% of decode time) & Reinvest `ctx-256k` VRAM Headroom

From [q0_rocprof_summary.txt](file:///home/asens/Projects/STRATA/handoff_q/results/q0_rocprof_summary.txt), the **#1 single remaining bottleneck** is the GPU↔CPU Dual-Band split handoff across the 44 non-warm MoE layers:
- `moe_weighted_reduction_f32`: `BGap = 5.75 ms/c` (`dmax=4`) to `6.76 ms/c` (`admax=1[2..6]`) waiting on CPU `cold_out`.
- `__amd_rocclr_copyBuffer`: **`91.7–96.2×/cycle`** (`SGap = 1.14–1.17 ms/c`, `BGap = 2.93–3.44 ms/c`) moving tiny per-layer tensors (`cold_ids` ~160 B, `cold_in` ~40–50 KB, `cold_out` ~40–60 KB).

**CRITICAL LESSON FROM TRACK Q2.3 (Do NOT Repeat):**
- Putting `hipMemcpyAsync` on a secondary `d2h_stream` with `hipEventRecord` + `hipStreamWaitEvent` **regressed Gate 3 by `-5.5 t/s`** (`82.45 -> 76.96 t/s`) because cross-stream AQL queue synchronization delayed CPU cold-expert launch.
- Therefore, **do NOT use a secondary copy stream**. Eliminate the `copyBuffer` commands and AQL round-trip stalls directly via **zero-copy device-mapped pinned host memory (`hipHostMallocMapped`)**.

#### R1.1 — Zero-Copy Mapped PCIe 5.0 Split Handoff (`GGML_SCHED_MAPPED_SPLIT=1`)
- `ggml/src/ggml-cuda/vendors/hip.h:79–81` already exposes `cudaHostAlloc` / `cudaHostAllocPortable` / `cudaHostAllocMapped` (see reference pattern in `ggml/src/ggml-cuda/allreduce.cu:268–280` using `cudaHostAlloc(..., cudaHostAllocPortable | cudaHostAllocMapped)` + `cudaHostGetDevicePointer`).
- **Step A (Audit & Microbenchmark PCIe 5.0 Mapped Read/Write on R9700 `gfx1201`):** Confirm coherency & bandwidth/latency of `hipHostMallocMapped` (and `hipHostMallocCoherent` / fine-grain system memory flags on ROCm gfx1201) for 160 B–64 KB transfers vs `hipMemcpyAsync` (`copyBuffer`).
- **Step B (Zero-Copy H2D `cold_out` Read inside `moe_weighted_reduction_f32`):**
  - Currently `cold_out` is written by Zen 5 into a CPU buffer, copied H2D via `__amd_rocclr_copyBuffer` (`~44×/c`), and then consumed as `experts_add` in `moe_weighted_reduction_f32` (`ggml/src/ggml-cuda/moe-weighted-reduction.cu:3–38`).
  - Place `cold_out` in a host-mapped pinned staging buffer (`ROCm_Host` mapped device pointer) so `moe_weighted_reduction_f32` reads `experts_add` **directly over PCIe 5.0 x16**—eliminating **~44 H2D `copyBuffer` dispatches/cycle** and their AQL barriers with **100% bit-exact** math.
- **Step C (Zero-Copy D2H `cold_ids` / `cold_in` + Spin-Assisted Host Wakeup):**
  - Have `topk_moe_cuda` (`ggml/src/ggml-cuda/topk-moe.cu:157`) write `cold_ids` (and optionally a monotonic per-layer release-atomic sequence counter) directly to the host-mapped staging slot, and evaluate zero-copy mapped staging for tiny `cold_in` (`<= 64 KB`) so Zen 5 wakes and launches cold `MUL_MAT_ID` immediately without a D2H `copyBuffer` + full stream sync.
  - Strictly verify: `GGML_CUDA_GRAPH_DEBUG=1` (`0` HIP-Graph failures—mapped device pointers must be stable across graph replays!), `14/14` `test-moe-cache-ops`, and **100% bit-exact Gate 1–3 golden SHAs**!
- **Target:** Cut `__amd_rocclr_copyBuffer` count from `92–96/c` → `< 10/c` and reclaim **`2.5–4.5 ms/cycle`** (`+5–10 t/s` across all 6 profiles, `0.0000 KLD`).

#### R1.2 — Reinvest Reclaimed `ctx-256k` & `ctx-160k` VRAM Headroom (`484 MiB` / `193 MiB` Free Under Ceiling)
- Track Q's `top_k_radix_fused` cut `ctx-256k` peak VRAM to **`31,692.6 MiB`** (`233K` needle) / **`31,721.4 MiB`** (`216K`) — leaving **`~580–600 MiB`** below the `< 32,300 MiB` hard ceiling! `ctx-160k` sits at `32,106.5 MiB` (`~193 MiB` headroom).
- Use `profiles/qwen38_125b_blend50_coding_merged8k.epf1` (and live cold-miss telemetry across all 48 layers) to identify which non-warm layers have the highest cold-band miss rates per MiB of VRAM (e.g., Layer `47`, Layer `1`, Layer `2`, or Layer `46`).
- Sweep expanded `LLAMA_DUAL_BAND_STATIC_WARM_SPEC` on `ctx-256k` (e.g. `0:341,47:200`, `0:341,47:288`, `0:341,47:170,1:120`) and `ctx-160k` (e.g. `0:341,47:120`), keeping **strictly `< 32,300 MiB` peak VRAM** at `233K` needle depth + `6/6` `eval_prod_suite.py` PASS + `RSS <= 37.0 GiB` + `0` swap.
- **Target:** Lift `ctx-256k @ 216K` from `81.06 t/s` → **`84–88+ t/s`** (even before R2/R3 wins).

---

### Pillar 2 — Workstream R2: Speculative Yield Multiplier (`140–160+ t/s` Edits, `110–130+ t/s` Long-Context, & `+15–25%` General Lift)

Speculative decoding multiplies throughput *past* both GDDR6 and DDR5 hardware ceilings with **`0.0000 KLD`** (target model verification is mathematically exact).

#### R2.1 — Long-Context Hybrid Prompt-Lookup + MTP (`ctx-160k` & `ctx-256k`)
- Currently `LLAMA_MTP_HYBRID_NGRAM=1` (`min=4, max=12`) is default-enabled only on `speed-64k`. Long-context prompts (`32K–216K` tokens of source files/docs) have even higher verbatim suffix overlap than `64K`.
- Audit `common_speculative_impl_draft_mtp` (`common/speculative.cpp:2003–2490`) for `O(1)` scaling at `160K–256K` tokens:
  - Ensure hash table sizing / bucket chaining stays fast (`< 50 µs`/step) even when indexing `200K+` prompt tokens (avoid linear chain degradation on repetitive tokens like spaces/newlines by capping per-bucket probe depth or skipping ultra-frequent trivial n-grams).
  - Verify `n_ctx` headroom & `need_n_rs_seq()` / `N_DECODE_OUT_SLOTS=16` do not inflate VRAM on `ctx-160k`/`ctx-256k` (`< 32,300 MiB` at `233K` needle!).
- Benchmark realistic long-context code editing/refactoring (`32K`–`160K` prompts), `eval_prod_suite.py` (`6/6`), `216K` decode, and `233K` needle. Promote `HYBRID_NGRAM=1` to `ctx-160k` / `ctx-256k` (and evaluate `dual-2x64k`/`dual-2x128k`) if zero regressions and strict VRAM safety.
- **Target:** Push long-context code editing from `81–89 t/s` → **`110–130+ t/s`** at `160K–256K` context.

#### R2.2 — Repo / Prefix-Cache-Aware N-Gram Index (`--cache-ram` Persistence + Optional Corpus Seeding)
- Right now, the Q1.1 intrusive suffix index in `common/speculative.cpp:2003` only indexes tokens from the active request prompt, and resets when a new slot/request starts or restores a cached prefix.
- **Part 1 (Slot Prefix-Cache Warmth):** In `tools/server/server-context.cpp:3057–3460` (`save_slot_draft` / `load_slot_draft`) and `common/speculative.cpp`, ensure that when a slot restores a prompt cache from `--cache-ram` (multi-turn agentic coding loops), the hybrid n-gram index is immediately populated from the restored prompt tokens so turn 2+ gets full hit rates on token 1 without re-prefilling.
- **Part 2 (Opt-In Workspace / Cross-Turn Corpus Ring, `LLAMA_MTP_HYBRID_NGRAM_CORPUS`):** Add an opt-in, RAM-capped (`<= 16 MiB`, default OFF for bit-exact gates) shared token ring/corpus loader (either pre-seeded from a workspace token file/directory or updated across turns in a session) checked *after* active-prompt suffix matches and *before* MTP fallback—allowing first-turn edits and cross-file references to hit `130–160+ t/s` immediately.
- Benchmark on multi-turn agentic coding / cross-file edit traces; verify exact greedy SHA parity and `0` HIP-Graph failures.

#### R2.3 — Self-Distillation of the 1-Layer MTP Draft Head (`0.0000 KLD` on Target Model)
- **Why this is the highest general-purpose ceiling breaker:** Target model (`DB33-Blend50-Fused`) is **never modified (`0.0000 KLD`)**. The MTP draft model (`mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, `2.6 GiB`, single QSA+MoE block + `eh_proj` + norms) is tiny enough to fine-tune directly on DISIRI's R9700 (`32 GiB` VRAM) in BF16!
- Currently draft acceptance decays across positions `1..6` (`~0.83 / 0.66 / 0.52 / 0.41`), yielding mean accepted length `~3.2–3.4`. Lifting positions 3–6 acceptance by `+8–12%` via self-distillation on Qwen3.8-Flash-Next's own coding/reasoning outputs delivers a **multiplicative `+15–25%` speedup across *all* workloads** at **0 extra runtime cost**.
- **Environment & Disk Note (Verified on DISIRI):**
  - `/home/asens/Projects/STRATA/.venv` currently contains ROCm SDK + `numpy` + `cmake` + `rocprofv3`, **not PyTorch**.
  - `/` currently has **`87 GiB` free** (hard floor `>= 25 GiB`). If using PyTorch ROCm for training, spin up a **separate isolated temporary `uv` venv** (e.g. under `/tmp/mtp_train_venv` or scratch, monitoring disk `< 12 GiB` total) or build a lightweight C++/ggml trainer—and **never pollute `.venv`**! Delete temporary training checkpoints/venv once the distilled GGUF (`~1.5 GiB`) is exported and verified.
  - **NEVER overwrite** the original `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf` or `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`! Save the distilled candidate as a new versioned file (e.g. `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillR1.gguf`) so instant rollback and exact A/B comparison are preserved.
- **Concrete Pipeline:**
  1. **Step 1 — Teacher Data Collection (`2K–5K` rollouts):** Generate on-policy coding, debugging, refactoring, tool-call JSON, and `<think>` reasoning rollouts from live `DB33-Blend50-Fused` (or extract `(trunk_hidden_h, token_ids, target_topK_logits)` via a small teacher-dump hook in `llama-completion` / `llama-server`).
  2. **Step 2 — Multi-Step Self-Distillation Training:** Dequantize `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (`2.6 GiB`) to BF16 in-memory, train `eh_proj` + MTP attention + router + shared expert (or LoRA rank 32–64 merged back cleanly) with multi-step rollout KL divergence + CE loss (`k = 1..6`, weighting steps `2..6` to cure exposure bias!).
  3. **Step 3 — Re-Quantize & A/B Validate:** Quantize distilled MTP back to `IQ4_NL-exps-Fused` (`~1.5 GiB`) using the exact same recipe as Track L/M, then A/B against baseline `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf` on:
     - `eval_prod_suite.py` (`6/6` PASS, greedy & `temp=0.6`),
     - Greedy coding + `temp=0.6` coding + code editing (`speed-64k`),
     - `ctx-256k @ 216K` + `233K` needle.
  4. **Go/No-Go Gate:** Promote distilled MTP as production default **ONLY IF** it raises mean accepted length by `>= +0.35` (or `>= +8%` net decode `t/s`) on **BOTH** coding AND `eval_prod_suite.py`, with `0` regressions on `ctx-256k` and `0.0000` target KLD. (Note: `verify_strata_disiri.sh` uses `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, which stays untouched and 100% bit-exact!)

---

### Pillar 3 — Workstream R3: Second-Wave RDNA 4 Kernel Fusions (`~7 ms/cycle` Remaining `<35 µs` Gaps, `0.0000 KLD`)

After Track Q eliminated `~156` dispatches/cycle (`TOP_K` + `op_add`), [q0_rocprof_summary.txt](file:///home/asens/Projects/STRATA/handoff_q/results/q0_rocprof_summary.txt) identifies the next three clean kernel-fusion clusters (all `0.0000 KLD`, all RDNA 4 friendly):

#### R3.1 — Fused `w_up` (`Q8_0` `MMVQ`) + `dsv4_hc_pre` (`-109` launches/c, `~580 µs/c` + eliminates 200 KB/layer gate VRAM traffic)
- In `src/models/qwen4exp.cpp:416–425`:
  ```cpp
  ggml_tensor * gate = build_lora_mm(w_up, lo);          // w_up: [64, 10240] Q8_0, lo: [64, T] F32
  mixed = ggml_dsv4_hc_pre_gated(ctx0, reshape(xn), reshape(gate), 1.0f / hc);
  ```
- Today `w_up` (`mul_mat_vec_q<Q8_0>`) materializes the `[10240, T]` `gate` tensor to VRAM/L2, and `dsv4_hc_pre<true, float>` (`109–111/c`, `245 µs` act + `330 µs` SGap = `575 µs/c`) immediately reloads `gate` + `xn`, applies `sigmoid(gate) * xn`, and averages across the `hc=4` streams.
- **Fusion design (`dsv4-hc.cu` + `fusion.cu`):** For decode (`T <= 16`, `w_up->type == GGML_TYPE_Q8_0`, `n_lo == 64` = just **2 `Q8_0` blocks per row**!), load quantized `lo` (`[64, T]`) into LDS once per block, compute the 4 stream dot products `gate[col, s]` directly in registers for each output `col in [0, n_embd)`, multiply by `xn[col, s]`, apply `sigmoid`, and sum/average over `s = 0..hc-1` in a **single kernel**—never materializing `gate`!
- Keep `has_fusion=false` VGPR footprint clean in `mmvq.cu` by implementing this as a dedicated fused kernel in `dsv4-hc.cu` dispatched by `fusion.cu`.

#### R3.2 — Fused `hc_down_inject` (`mul_mat_vec_f_splitk_f32_kernel`) + `scale_silu_f32_kernel` (`-96..112` launches/c, `~500 µs/c`)
- In `src/models/qwen4exp.cpp:407–415`:
  - `lo_inject = build_lora_mm(w_down_inject, xn)` runs `mul_mat_vec_f_splitk_f32_kernel<5, 16, 64>` (`96/c` @ `dmax=4`, `680 µs/c` act+gap).
  - Immediately after, `lo = scale(view(lo_inject, 0..n_lo), 1/hc)` -> `silu(lo)` runs `scale_silu_f32_kernel` (`110–112/c`, `163 µs` act + `334 µs` SGap = `497 µs/c`), while `inject = view(lo_inject, n_lo..n_lo+hc)` is left unscaled for `build_hc_combine`'s fused `SCALE->SIGMOID->SCALE->DSV4_HC_POST`.
- **Fusion design (`mmvf.cu:782` + `fusion.cu:3760`):** Detect `MUL_MAT(w_down_inject, xn) -> VIEW(lo) -> SCALE -> UNARY(SILU)` in `fusion.cu` and apply `silu(val * scale)` directly in the `mul_mat_vec_f_splitk_f32_kernel` writeback epilogue for rows `row < n_lo` (writing `lo` directly or in-place while leaving `row >= n_lo` untouched for `inject`!).
- Bonus: if R3.1 isn't active or another consumer reads `Q8_1(lo)`, optionally seed `q8_1_cache` in the same epilogue.
- Verify `!ggml_cuda_tensors_overlap` safety (Track Q's leaf-aliasing rule!) and exact `test-backend-ops -b ROCm0 -o MUL_MAT` + Gate 1–3 bit-exactness.

#### R3.3 — GDN Prologue Chain (`108/c`, `~647 µs/c`) & Remaining `quantize_q8_1` (`59/c`, `281 µs/c`)
- Based on fresh post-Track-Q `rocprofv3` rankings from Step R0:
  - **GDN `36×/c` chain:** `k_get_rows_multi_copy` (`36/c`, `176 µs/c`) + `ssm_conv_state_f32` (`36/c`, `263 µs/c`) + `rms_norm_mul_rope_f32` (`36/c`, `208 µs/c`) + `rms_norm_mul_sigmoid_f32` (`36/c`, `185 µs/c`). Fuse adjacent GDN state-gather (`k_get_rows_multi_copy` -> `ssm_conv_state_f32`) or `rms_norm_mul_rope + l2_norm` (`qwen4exp.cpp:1394–1395`) while keeping VGPRs lean.
  - **Remaining `quantize_q8_1` (`59/c`, `281 µs/c`):** Seed `q8_1_cache` inside the remaining F32 producers (e.g. `dsv4_hc_pre` output `mixed`, QSA `flash_attn` output) so downstream `MMVQ` skips `quantize_q8_1` launches (`-36..59` launches/c).
- **Target for R3 total:** `-250 to -330` kernel launches/cycle (`~1.5–2.2 ms/cycle` shaved), **`+2.5–4.5 t/s`** steadily across ALL 6 profiles, `0.0000 KLD`, 100% bit-exact Gate 1–3 SHAs.

---

## Pre-Audited Code Anchors (`llama.cpp` HEAD `f2a0f4f`)

### Environment & Build Reminders
- **CMake:** Always prefix `PATH="/home/asens/Projects/STRATA/.venv/bin:$PATH"` before `cmake --build /home/asens/Projects/STRATA/build-hip --target ... -j32`.
- **ROCm0 Exclusivity:** Always pass `HIP_VISIBLE_DEVICES=0` / `--device ROCm0` (never touch `ROCm1` gfx1036 iGPU).
- **Disk Budget (`87 GiB` free on `/`):** Original `DB33-Blend50-Fused` (`55 GiB`), `IQ3_S` (`78 GiB`), `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf` (`1.5 GiB`), and `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (`2.6 GiB`) MUST NEVER be modified or deleted. Always maintain `>= 25 GiB` free on `/`.
- **Safety for `pkill`:** Always use `pkill -x llama-server` (never `pkill -f` matching the current shell).
- **Production `eval_prod_suite.py` Flags:** Always launch `llama-server` with `--jinja --reasoning-format deepseek --reasoning-budget 512`.

### Verified Line Anchors (`llama.cpp` `f2a0f4f`)
- **R1 (Zero-Copy Mapped Split Handoff & `ctx-256k` VRAM Reinvestment):**
  - `ggml/src/ggml-backend.cpp:924, 1298, 2303–2340, 2449–2797` (`ggml_backend_tensor_copy_async`, `GGML_SCHED_HOST_STAGE_HALF`, `host_buft`, `ggml_backend_sched_compute_splits`)
  - `ggml/src/ggml-cuda/vendors/hip.h:79–90` (`cudaHostAlloc` / `cudaHostAllocPortable` / `cudaHostAllocMapped`)
  - `ggml/src/ggml-cuda/allreduce.cu:268–285` (reference `cudaHostAllocPortable | cudaHostAllocMapped` + `cudaHostGetDevicePointer` pattern)
  - `ggml/src/ggml-cuda/moe-weighted-reduction.cu:3–88` (`moe_weighted_reduction_f32` — `experts_add` direct mapped read target)
  - `ggml/src/ggml-cuda/topk-moe.cu:157–506` (`topk_moe_cuda` — direct mapped `cold_ids` + atomic completion epoch target)
  - `src/llama-model.cpp:1496, 1925–1965, 3215` (`db_static_warm_spec`, `LLAMA_DUAL_BAND_STATIC_WARM_SPEC`)
- **R2 (Long-Ctx & Repo Hybrid N-Gram + MTP Self-Distillation):**
  - `common/speculative.cpp:1957–2500, 3390` (`common_speculative_impl_draft_mtp`, `LLAMA_MTP_HYBRID_NGRAM`, intrusive suffix hash chain, `draft()`, `common_speculative_n_max()`)
  - `tools/server/server-context.cpp:3057–3091, 3385–3460, 4060` (`save_slot_draft`, `load_slot_draft`, `common_speculative_draft`)
  - `src/models/qwen4exp.cpp:345–361, 587–850` (MTP 1-layer QSA+MoE architecture: `enorm`, `hnorm`, `eh_proj`, QSA, MoE, `LLAMA_MTP_VOCAB_SHORTLIST`, `LLAMA_MTP_GPU_ARGMAX`)
- **R3 (Second-Wave RDNA 4 Fusions):**
  - `src/models/qwen4exp.cpp:383–450` (`build_hc_mix`: `w_down_inject`, `scale+silu`, `w_up`, `ggml_dsv4_hc_pre_gated`)
  - `ggml/src/ggml-cuda/dsv4-hc.cu:105–355` (`dsv4_hc_pre`, `dsv4_hc_pre_cuda`)
  - `ggml/src/ggml-cuda/mmvf.cu:782–1005` (`mul_mat_vec_f_splitk_f32_kernel`, `mul_mat_vec_f_splitk_f32_cuda`)
  - `ggml/src/ggml-cuda/unary.cu:817–860` (`scale_silu_f32_kernel`, `ggml_cuda_op_scale_silu`)
  - `ggml/src/ggml-cuda/ssm-conv.cu:128–215` (`ssm_conv_state_f32`)
  - `ggml/src/ggml-cuda/getrows.cu:483–590` (`k_get_rows_multi_copy`)
  - `ggml/src/ggml-cuda/fusion.cu:905–925, 1149–1175, 1338–1360, 2294–2455, 2892–2998, 3454–3765` (`moe_weighted_reduction`, `rms_norm_mul_rope`, `ssm_conv_state`, `scale_silu`, `q8_1_cache`)

---

## Strict Guardrails

1. **GPU Exclusivity:** Use `--device ROCm0` / `HIP_VISIBLE_DEVICES=0` exclusively (never touch `ROCm1` gfx1036 iGPU).
2. **Untouched Legacy Service:** **NEVER** modify, stop, disable, or restart `disiri-llama-server.service` (legacy 35B Vulkan).
3. **Zero Lingering Processes:** Stop every temporary `llama-*` process between steps and before finishing; stop `strata-disiri-llama.service` after live smoke tests.
4. **Production Ceilings:**
   - **Host RSS `<= 37.0 GiB`** (zero swap growth).
   - **Peak VRAM `< 32,300 MiB`** on ALL 6 production profiles (`speed-64k`, `dual-2x64k`, `quad-4x32k`, `dual-2x128k`, `ctx-160k`, AND `ctx-256k` @ `233K` needle depth!).
   - **`>= 25 GiB` free on `/`** at all times (`87 GiB` free at start). Never modify or delete `DB33-Blend50-Fused`, `IQ3_S`, or the original `MTP` GGUFs.
   - **Zero Target Quality Regression (`0.0000 KLD`):** Target model weights stay 100% untouched; every R2 speculative/MTP change must preserve exact target-model distribution (`6/6` `eval_prod_suite.py` + `233K` needle PASS + exact greedy parity), and every R1/R3 kernel/scheduler change must pass unit tests + bit-exact regression gates.
   - **Leaf-Aliasing Rule (from Track Q):** Any new `fusion.cu` multi-op fusion MUST check `!ggml_cuda_tensors_overlap(...)` whenever a fused consumer writes to a buffer that `ggml-alloc` could alias onto a freed `GGML_OP_NONE` leaf input!
5. **Correctness & Parity Gate:**
   - Every C++ engine change MUST pass `test-backend-ops` (`ROCm0` + `CPU` for all touched ops, including `MUL_MAT_ID` CPU, `TOP_K`, `MUL_MAT`, `SSM_CONV`, `GET_ROWS`, `ROPE`, `ARGMAX`, and `4,516/4,516` `FLASH_ATTN_EXT`), `HIP_VISIBLE_DEVICES=0 build-hip/bin/test-moe-cache-ops` (`14/14`), `GGML_CUDA_GRAPH_DEBUG=1` (`0` HIP-Graph failures), and **FULL 3-gate `tools/verify_strata_disiri.sh`** (**100% bit-exact `Q8_0` MTP golden SHAs**: Gate 1 `8d317a45e9a3dc94/ee74d132da05bfc0`, Gate 2 `4c7b066d18d2bcac/f89727d27fbd9e72`, Gate 3 `96602c52ea0bdc2e/ed16f9891ef8a678`!).
6. **Git & Secret Hygiene:** Commit atomic C++ patches on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-r`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, verify zero secrets and zero `.gguf`/`.imatrix`/`.bin`/venv binaries in `git diff --cached` (never print or commit `/home/asens/.config/disiri-llama/api.key`), and push `main` + tag `track-r-...` to `origin`.

---

## Ordered Execution Plan (`R0 -> R1 -> R2 -> R3 -> R4`)

### Step R0 — Clean Host Sanity, Track Q Quick Gate & Fresh Post-Track-Q `rocprofv3` Traces
1. Confirm clean host (`pgrep -a llama` empty, both systemd services `inactive`, `>= 85 GiB` free on `/`), verify `tools/verify_strata_disiri.sh --quick` passes on `f2a0f4f`.
2. Capture fresh **post-Track-Q `rocprofv3 --kernel-trace` + `GGML_SCHED_PROFILE=1`** on `f2a0f4f` for:
   - `speed-64k` (`warm=0,47,2,1`, `dmax=4` & `admax=1[2..6]`),
   - `ctx-256k @ 216K` (`warm=0:288`, `admax=1[2..6]`, `q4_0/q4_0`).
3. Confirm post-Q3 kernel ranks (`__amd_rocclr_copyBuffer`, `moe_weighted_reduction_f32`, `dsv4_hc_pre`, `scale_silu_f32_kernel`, `mul_mat_vec_f_splitk_f32_kernel`, GDN chain, `quantize_q8_1`) and save summary to `handoff_r/results/r0_rocprof_summary.txt` (delete raw multi-GB trace CSVs after summarizing).

### Step R1 — Break the Dual-Band Split Wall & Reinvest `ctx-256k` VRAM Headroom
1. **R1.1 (Zero-Copy Mapped PCIe 5.0 Split Handoff — `GGML_SCHED_MAPPED_SPLIT=1`):**
   - Microbenchmark `hipHostMallocMapped` / fine-grain coherent device-pointer reads & writes on R9700 (`gfx1201`) for 160 B–64 KB transfers.
   - Implement zero-copy mapped `cold_out` H2D read inside `moe_weighted_reduction_f32` (`experts_add`) and zero-copy mapped `cold_ids` (+ atomic completion flag / tiny `cold_in`) D2H handoff in `ggml-backend.cpp` + `ggml-cuda.cu` + `topk-moe.cu` (strictly NO secondary `d2h_stream`!).
   - Verify `rocprofv3` `__amd_rocclr_copyBuffer` count & `moe_weighted_reduction_f32` `BGap` drop, `GGML_CUDA_GRAPH_DEBUG=1` (`0` fails), `14/14` `test-moe-cache-ops`, and `verify_strata_disiri.sh --quick` (100% bit-exact!).
   - Benchmark on `speed-64k`, `ctx-256k @ 216K`, `dual-2x64k`, and `quad-4x32k`. Commit atomic patch on `strata-disiri`.
2. **R1.2 (Reinvest `ctx-256k` & `ctx-160k` VRAM Headroom):**
   - Rank highest cold-miss layers from `profiles/qwen38_125b_blend50_coding_merged8k.epf1` / live miss telemetry.
   - Sweep expanded `LLAMA_DUAL_BAND_STATIC_WARM_SPEC` on `ctx-256k` (targeting `< 32,200 MiB` @ `233K` needle + `6/6` prod) and `ctx-160k` (`< 32,250 MiB` @ `157K`). Record best safe specs for `launch_strata_disiri.sh`.

### Step R2 — Speculative Yield Multiplier (Long-Ctx / Repo Hybrid N-Gram + Self-Distilled MTP Head)
1. **R2.1 (Long-Context Hybrid N-Gram on `ctx-160k` & `ctx-256k`):**
   - Audit & harden `common_speculative_impl_draft_mtp` suffix hash-chain scaling at `160K–256K` tokens (cap bucket probe depth, skip trivial ultra-high-frequency n-grams).
   - Benchmark long-context code editing/refactoring (`32K–160K`), `216K` synth, `233K` needle (`< 32,300 MiB`), and `6/6` `eval_prod_suite.py` on `ctx-160k` and `ctx-256k`.
2. **R2.2 (Repo / Prefix-Cache-Aware N-Gram Index):**
   - Keep the hybrid n-gram suffix index warm across `--cache-ram` slot restores (`load_slot_draft` / multi-turn sessions) and add opt-in RAM-capped (`<= 16 MiB`) `LLAMA_MTP_HYBRID_NGRAM_CORPUS` workspace seeding.
   - Benchmark multi-turn agentic coding / cross-file refactoring traces; verify exact greedy SHA parity, `0` HIP-Graph fails, and `verify_strata_disiri.sh --quick`. Commit atomic patch on `strata-disiri`.
3. **R2.3 (Self-Distill the 1-Layer MTP Draft Head — `0.0000 KLD` on Target):**
   - Collect `2K–5K` on-policy coding/reasoning/agentic trajectories from `DB33-Blend50-Fused` (hidden states + target token/top-K logits).
   - Run multi-step KL+CE self-distillation (`k = 1..6`) starting from `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` in an isolated temporary training env (strictly keeping `>= 25 GiB` free on `/`, never modifying `.venv` or original MTP GGUFs).
   - Export & quantize candidate to `IQ4_NL-exps-Fused` (`mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillR1.gguf`), clean up temporary training env/checkpoints, and A/B test on `eval_prod_suite.py`, greedy coding, `temp=0.6` coding, code editing, and `ctx-256k`. Promote only if it clears the Go/No-Go gate (`>= +0.35` mean accepted length or `>= +8%` net decode `t/s` on BOTH coding & `eval_prod_suite.py`).

### Step R3 — Second-Wave RDNA 4 Kernel Fusions (`-250 to -330` Dispatches/c, `0.0000 KLD`)
1. **R3.1 (`w_up` `Q8_0` + `dsv4_hc_pre` Fusion):**
   - Implement fused `w_up_q8_0 + dsv4_hc_pre_gated` kernel in `dsv4-hc.cu` + `fusion.cu` (`-109` launches/c, eliminates `[10240, T]` gate VRAM traffic).
   - Verify `test-backend-ops` + `GGML_CUDA_GRAPH_DEBUG=1` (`0` fails) + `verify_strata_disiri.sh --quick` (100% bit-exact!).
2. **R3.2 (`hc_down_inject` `mul_mat_vec_f_splitk_f32` + `scale_silu_f32` Fusion):**
   - Fuse `scale(1/hc) + silu` epilogue for `row < n_lo` directly into `mul_mat_vec_f_splitk_f32_kernel` (`mmvf.cu` + `fusion.cu`, `-96..112` launches/c), preserving unscaled `inject` rows and checking `!ggml_cuda_tensors_overlap`.
   - Verify `test-backend-ops -b ROCm0 -o MUL_MAT` (`2,883/2,883` PASS) + `verify_strata_disiri.sh --quick` (100% bit-exact!).
3. **R3.3 (GDN Prologue Chain + Remaining `quantize_q8_1` Fusions):**
   - Fuse top remaining `<35 µs` gap kernels ranked by `r0_rocprof_summary.txt` (GDN `k_get_rows_multi_copy -> ssm_conv_state_f32` or `rms_norm_mul_rope + l2_norm`, plus `q8_1_cache` seeding in remaining F32 producers).
   - Capture final post-R3 `rocprofv3` comparison trace showing total dispatch & cycle-time reduction. Commit atomic patch(es) on `strata-disiri`.

### Step R4 — Full 6-Profile Validation Matrix, Deployment, Patch Sync, 3-Gate Verification, Report & GitHub Push
1. Run full validation matrix across ALL 6 profiles (`speed-64k`, `ctx-160k`, `ctx-256k` incl. `233K` needle + `6/6` prod, `dual-2x128k`, `dual-2x64k`, `quad-4x32k`), plus code-editing / multi-turn repo-edit benchmarks (short-ctx & long-ctx).
2. Update `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service`, `/home/asens/.config/systemd/user/strata-disiri-llama.service` (`systemctl --user daemon-reload`), and `scripts/switch_disiri_model.sh`. Run live authenticated systemd smoke test (`TRACK_R_SMOKE_OK`, live VRAM `< 32,300 MiB`, RSS `<= 37.0 GiB`), then stop cleanly.
3. Tag `llama.cpp` `strata-disiri` as `strata-disiri-track-r`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, and pass:
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops` (`14/14`)
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops` (`ROCm0` + `CPU` for all touched ops, including `MUL_MAT_ID` CPU, `TOP_K`, `MUL_MAT`, `SSM_CONV`, `GET_ROWS`, `ROPE`, `ARGMAX`, `4,516/4,516` `FLASH_ATTN_EXT`)
   - **FULL 3-gate `./tools/verify_strata_disiri.sh`** (**100% bit-exact golden SHAs across ALL 3 GATES!**)
4. Write `/home/asens/Projects/STRATA/handoff_r/results/FINAL_REPORT_R.md`, update `handoff_r/state_r.json` and `README.md`.
5. Final audit: zero lingering `llama-*` processes, `disiri-llama-server.service` untouched (`inactive`), `strata-disiri-llama.service` `inactive`, `>= 25 GiB` free on `/`, raw trace CSVs & temp training venvs removed, zero secrets or `.gguf`/`.imatrix`/`.bin` binaries in `git diff --cached`; commit on `main`, create annotated tag `track-r-...`, and run `git push origin main --follow-tags`.
