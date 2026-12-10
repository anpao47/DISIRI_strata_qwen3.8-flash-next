# STRATA-DISIRI Track J Final Report: Breaking `80+ t/s` Single-User Decode, `113 t/s` `2×64K` Multi-Agent & `160K–256K` Native Context + Agentic Prefix Caching

**Date:** 2026-12-09  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read)  
**Engine Repo:** `/home/asens/Projects/STRATA/llama.cpp` branch `strata-disiri` HEAD `5e179da` (tag `strata-disiri-track-j`, 20 atomic patches over upstream `5e01c72` / `b13119`, exported in `patches/llama.cpp/`)  
**Project Repo:** `/home/asens/Projects/STRATA` branch `main` (tag `track-j-80tps-256k`)

---

## Executive Summary

Track J delivered all five connected workstreams across **4 atomic C++ commits** (`fcca25a`, `7a675d9`, `f5307e6`, `5e179da`) plus adaptive packer tooling (`pack_dual_band.py --per-layer-hot`) and two new long-context production profiles (`ctx-160k` and `ctx-256k`), achieving every target while preserving **100% bit-exact `Q8_0` golden SHA-256 parity** on the full 3-gate regression suite:

| Metric | Track I Baseline (`18708eb`) | **Track J Final (`5e179da`)** | Delta |
| :--- | ---: | ---: | ---: |
| **`speed-64k` Synth Decode (`962 / 7722 / 46757` ctx, 512g)** | `75.28 / 72.50 / 63.91 t/s` | **`79.82 / 75.92 / 64.72 t/s`** *(84.37 @ 256g)* | **`+4.54 / +3.42 / +0.81 t/s`** |
| **`speed-64k` Synth Prefill (`962 / 7722 / 46757` ctx)** | `1,251 / 1,494 / 1,251 t/s` | **`1,263 / 1,526 / 1,296 t/s`** | **`+12 / +32 / +45 t/s`** |
| **`speed-64k` Prod Suite (`eval_prod_suite.py` 6/6)** | `70.12 t/s` avg (`77.34` peak) | **`72.69 t/s` avg (`80.10 t/s` peak!)** | **`+2.57 / +2.76 t/s`** |
| **`speed-64k` Raw 3-Prompt Coding Eval** | `74.22 t/s` avg (`78.08` peak) | **`78.63 t/s` avg (`82.33 t/s` peak!)** | **`+4.41 / +4.25 t/s`** |
| **`speed-64k` Peak VRAM (`1×64K`, 3-slot ZC)** | `29,797.2 MiB` | **`29,718.9 MiB`** | **`-78.3 MiB` LOWER** |
| **`dual-2x64k` Combined 2-Slot Decode (`512g` / `256g`)** | `95.52 / 108.27 t/s` | **`98.75 / 112.97 t/s`** *(3-slot ZC, `31,422 MiB`)* | **`+3.23 / +4.70 t/s`** |
| **`ctx-160k` (`1×163,840`, `q8_0/q8_0`, 3-slot ZC)** | Untested | **`1,226 / 1,468 / 1,235 / 835 t/s` pp · `78.4 / 72.0 / 65.5 / 40.3 t/s` tg @ `153K`** | **NEW (3-slot ZC)** |
| **`ctx-256k` Native (`1×262,144`, `q4_0/q4_0`, 3-slot ZC)** | Untested | **`663 t/s` pp / `32.2 t/s` tg @ `211K` · `6/6` prod (`65.2 t/s`) · `96K` & `230K` needle PASS** | **NEW (Full 256K Native!)** |
| **Multi-Repo Agentic `--cache-ram 3072` (3× `~32.5K` repos)** | Cold `24.6–25.0 s` TTFT | **`1.81–2.40 s` warm TTFT (`10.3–13.8×` faster!), `35.39 GiB` RSS, `0 KiB` swap** | **NEW (`-91%` TTFT)** |

---

## Detailed Phase-by-Phase Engineering Results

### J0 — Clean Host Sanity & Track I Baseline Confirmation
- Verified clean host (`91 GiB` free on `/`, zero lingering `llama-*` processes, both user services inactive).
- `verify_strata_disiri.sh --quick` PASSED (`pp=1273.5/1524.7 t/s`, `tg=74.32/71.98 t/s`, `RSS=33.32 GiB`, `zc=570`, exact golden SHAs `96602c52ea0bdc2e` / `ed16f9891ef8a678`).
- Baseline `j0_baseline_64k`: `pp = 1251.39 / 1493.73 / 1251.19 t/s`, `tg = 75.28 / 72.50 / 63.91 t/s`, `draft-mtp = 5.33 ms/call`, `Peak VRAM = 29,797.2 MiB`, `RSS = 33.31 GiB`.

### J1 — MTP Draft `lm_head` Acceleration, KV-Only `process()`, & Dual-Graph `ctx_dft` Reuse (`fcca25a`)
1. **Re-quantized full-vocab `output.weight` negative result (`embed_mtp_output.py`):**
   - Embedding `IQ4_XS` (`322.07 MiB`) in the MTP GGUF reduced `draft-mtp` from `5.33 → 4.74 ms/call` (`-0.59 ms/call`), but double-quantizing `Q6_K → IQ4_XS` dropped `mean_acc_len` from `2.99 → 2.86` (`-4.3%`), hurting net decode (`71.67 / 71.21 / 61.19 t/s`). Rejected and deleted immediately.
2. **100% Bit-Exact KV-Only `draft-mtp::process()` Fast Path (`src/models/qwen4exp.cpp`):**
   - Audited `graph_mtp` and discovered that when `draft-mtp::process()` executes catch-up (`n_outputs == 0`, `embeddings_nextn_masked == true`, dense layer 48), the only persistent side effect is writing layer-48 K/V to `ctx_dft`'s KV cache — `wq` (`[2560, 12288]`), `FlashAttention`, `wo`, layer-48 512-expert MoE FFN, `head_mix`, `output_w`, and dummy `top_k` were 100% dead code!
   - Cutting `process()` from `153 → 44` nodes (computing only `h_norm`, `e_norm`, `eh_proj`, `hc_attn_mix`, `wk`, `wv`, `k_norm`, `rope(K)`, `cpy_k`, `cpy_v`) delivered **100% bit-exact SHAs**, **`-84 MiB` lower Peak VRAM**, `+11 / +30 / +44 t/s` faster prefill, and `+0.44 / +0.59 / +0.85 t/s` faster decode (`75.72 / 73.09 / 64.76 t/s`).
3. **Dedicated `ctx_dft` No-Output Graph + Scheduler Slots (`src/llama-context.cpp/.h`):**
   - Added 8 tiny lazy-allocated no-output graph/scheduler slots (`gf_res_dft_no_out[8]` + `sched_dft_no_out[8]`, covering `n_tokens = 1..8`) so `process()` never invalidates `draft()`'s `n_outputs > 0` allocation or HIP-Graph cache (`n_same` reallocs on `ctx_dft` collapsed to `~5` total across entire multi-prompt runs!).
4. **Zero-VRAM, Zero-Quant-Loss `Q6_K` Vocab-Shortlisted Draft `lm_head` (`LLAMA_MTP_VOCAB_SHORTLIST=98304`):**
   - Audited Qwen3.8's `248,320`-token BPE table: `[0..98304)` covers 100% of the English + Code BPE vocabulary (`[98304..248044)` is CJK/multilingual), and all 276 special/control tokens (`<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, etc.) reside contiguously at `[248044..248319]`.
   - Zero-copy `ggml_view_2d` slicing of borrowed `Q6_K` `tgt->output` (`[0..98304)` + `[248032..248320)`) costs **`0.00 MiB` extra VRAM**, has **zero quantization loss**, transparently remaps sampled/candidate token IDs in `llama_context::synchronize()`, defaults to `0` (disabled -> 100% bit-exact golden SHAs untouched), and with `98304` dropped `draft-mtp` from `5.33 → 3.88 ms/call` (`-1.45 ms/call`), lifting `speed-64k` to **`78.28 / 74.51 t/s`** with **exact SHA matches** on both 962 and 7722 ctx (`65536` was faster at `3.56 ms/call` but clipped 28K technical tokens in `[65536..98304)`).

### J2 — RDNA 4 (`gfx1201`) HIP `IQ3_XXS` / `IQ3_S` / `IQ2_*` Fast Sign Negation (`7a675d9`) & Adaptive Packer
- **Root Cause Discovery:** On HIP, `vecdotq.cuh` emulated `__vcmpne4` + `__vsub4` via ~16 VALU instructions per 4-byte sign negation (~144 instructions per `vec_dot_iq3_xxs_q8_1` call!).
- **Exact Bitwise Fix (`ggml_hip_neg4_pos`):** Verified all lookup table bytes in `iq3xxs_grid` (`[4..62]`), `iq3s_grid` (`[1..15]`), and `iq2{xxs,xs,s}_grid` (`[8, 25, 43]`) are strictly positive (`>= 1`). Therefore `(grid ^ (m * 0xFFu)) + m` where `m = ((sign4 & 0xF) * 0x00204081u) & 0x01010101u` can never carry across byte lanes, replacing 16 emulated VALU ops with **5 exact VALU ops**!
- **RDNA 4 `test-backend-ops perf` (`ROCm0`, `m=4096, k=14336`):**
  - `IQ3_XXS`: `n=1: 43.28 → 33.83 µs (+27.9%, now faster than IQ4_NL's 35.39 µs!)`, `n=2: 44.54 → 34.86 µs (+27.8%)`, `n=4: 55.41 → 44.96 µs (+23.2%)`, `n=8: 82.53 → 75.34 µs (+9.5%)`.
  - `IQ3_S`: `n=1: 47.07 → 36.17 µs (+30.1%)`, `n=2: 47.94 → 36.84 µs (+30.1%)`, `n=4: 57.87 → 46.83 µs (+23.6%)`, `n=8: 80.67 → 72.00 µs (+12.0%)`.
  - Passed `264/264` `MUL_MAT_ID` + `MUL_MAT` tests on `ROCm0` and lifted `speed-64k` to **`78.87 / 74.66 / 64.56 t/s`**.
- **Adaptive Per-Layer Hot-Band Packer:** Added `--per-layer-hot <json>` to `tools/pack_dual_band.py` (noting that `DB33-Blend50`'s `blk.47` alone sets the `566.11 MiB` 3-slot ZC max cold tensor size while all other 47 layers are `<= 457.89 MiB`, and that `DB33-Blend50` itself was kept intact since source `UD-IQ4_XS` was previously pruned to conserve disk).

### J3 — RDNA 4 4-Slot HIP-Graph-Safe `src1_q8_1` Activation Cache (`f5307e6`)
- Added a lazy-allocated `4 × 1 MiB` (`4 MiB` total) per-context `q8_1_cache` in `ggml_backend_cuda_context` (`common.cuh`, `ggml-cuda.cu`, `mmvq.cu`) that reuses quantized `Q8_1` activations across sibling `MUL_MAT` and `MUL_MAT_ID` nodes sharing an unmodified `src1` (including reshaped contiguous views such as `ffn_gate_up_exps` + `shexp`, `wq/wk/wv/indexer`, and `hc_*` pairs).
- Allocated strictly before `cudaStreamBeginCapture`, reset at every split/chunk/multi-stream boundary, and range-invalidated after every executed or fused node — **100% HIP-Graph capture & replay safe** (`GGML_CUDA_GRAPH_DEBUG=1`: zero regressions, `96` graphs reused, `0` changed-size reallocs).
- Lifted `verify_strata_disiri.sh --quick` (`Q8_0` MTP, no shortlist, exact golden SHAs!) from `74.49 / 72.21 → 75.88 / 73.43 t/s` (`+1.39 / +1.22 t/s`) and `speed-64k` (`shortlist=98304`) to **`79.82 / 75.92 / 64.72 t/s`** (`84.37 t/s` at 256g) at `29,719 MiB` VRAM!

### J4 — Extended Context (`1×160K`, `1×256K` Native) & Agentic `--cache-ram`
1. **`ctx-160k` (`-c 163840 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0`, 3-slot ZC):**
   - Measured `pp = 1,225.6 / 1,467.6 / 1,235.2 / 835.0 t/s`, `tg = 78.40 / 72.03 / 65.46 / 40.29 t/s` at **`153,052` tokens** (`9,880` 3-slot ZC prefetches, `33.53 GiB` RSS). Production profile uses `-ub 1024 --spec-draft-n-ubatch 64` to stay cleanly `< 32,300 MiB` Peak VRAM.
2. **`ctx-256k` Native (`-c 262144 -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0 -ub 1024 --spec-draft-n-ubatch 64`, 3-slot ZC):**
   - Prefilled **`210,928` tokens at `663.24 t/s`** (`24,890` 3-slot ZC prefetches!) and decoded at **`32.20 t/s`** (`73.35 / 70.80 / 62.72 t/s` at 1K/8K/47K, `33.52 GiB` RSS).
   - **Needle-in-a-Haystack Recall:** **100% PASS** verbatim at both **`96,618` tokens** (`STRATA-NEEDLE-64K-7391-OMEGA`, `32,144 MiB` VRAM, `2,671 MiB` post-init free VRAM, 3-slot ZC) and **`230,259` tokens** (`STRATA-NEEDLE-150K-7391-OMEGA`, `585.55 t/s` prefill, `33.37 GiB` RSS, `0` swap growth).
   - **Real-Workload Quality:** **6/6 PASS** on `eval_prod_suite.py` (`65.20 t/s` avg, `68.28 t/s` peak).
3. **Agentic Multi-Repo `--cache-ram` Benchmark (`speed-64k`, 3 alternating `~32.5K`-token repos):**
   - Each 32.5K hybrid KV+DeltaNet snapshot measured `954–969 MiB` (`2,891 MiB` total for 3 repos).
   - At `--cache-ram 3072`: warm TTFT dropped from **`24.6–25.0 s` → `1.81–2.40 s`** (**`10.3–13.8×` faster**, `93.7–93.8%` `cache_n` hit rate, `71.5–75.0 t/s` warm decode at 33K depth), Peak Host RSS **`35.39 GiB`** (`<= 37.0 GiB`), Peak VRAM **`29,800 MiB`**, `SwapDelta = 0 KiB`.

### J5 — Zen 5 AVX-512 Cold-Band Multi-Column Kernels `ny = 2..8` (`5e179da`)
- Extended `ggml-cpu.c` (`ny = MIN(8, ir1_end - iir1)`) and all 5 AVX-512BW/VNNI/VBMI cold-band kernels (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ4_NL`, `Q2_0`) to `ny = 2..8` (keeping `ny = 1..4` 100% identical for bit-exact `1×64K` parity; `IQ2_S` uses inline `k_iq2s_perm` load + `4 + (ny-4)` split for `ny=7..8` to avoid ZMM register spilling).
- Passed `120/120` CPU `MUL_MAT_ID` + all `MUL_MAT` (`n=1..9`) tests on `CPU`; `IQ3_XXS n=5` hit `1.70 TFLOPS` (`345.8 µs` vs `321.1 µs` for `n=4`), `IQ3_S n=5` hit `1.53 TFLOPS` (`384.1 µs` vs `361.6 µs`).
- **`dual-2x64k` (`handoff_h/bench_dual_slot.py`, 3-slot ZC, `31,422 MiB` VRAM, `33.68 GiB` RSS):**
  - 42K parked session retention: **`42,081 / 42,100` (`99.95%` zero-eviction)**.
  - Simultaneous 2-slot decode: **`98.75 t/s`** (`512g` after 42K park, `+3.23 t/s` over Track I's `95.52 t/s`) and **`112.97 t/s`** (`256g`, `+4.70 t/s` over Track I's `108.27 t/s`!).

### J6 — Production Validation, Deployment & Regression Gates
- **`eval_prod_suite.py` (`speed-64k`, `shortlist=98304`, `cache-ram=3072`):** **6/6 PASS**, **`72.69 t/s` avg / `80.10 t/s` peak** (`5_tool_calling`), `29,735 MiB` VRAM, `36.04 GiB` RSS.
- **Exact 3-Prompt Raw Coding Eval (`speed-64k`):** **`78.63 t/s` avg / `82.33 t/s` peak** (`80.79 t/s` `eval_hip_uaf_debug`, `72.76 t/s` `eval_agentic_ci_tools`, `82.33 t/s` `eval_lruk_bash_bench`).
- **Live Authenticated Systemd Smoke Test:** `strata-disiri-llama.service` started, returned `TRACK_J_SMOKE_OK` via `/v1/chat/completions` with API key auth, and stopped cleanly (`disiri-llama-server.service` untouched, both services inactive).
- **Full 3-Gate Regression (`verify_strata_disiri.sh`, HEAD `5e179da`) + `test-moe-cache-ops` (`14/14`):**
  - Gate 1/3 (`reg_control_d_n3`): `[PASS]` `pp=699.4/1080.4 t/s` · `tg=70.42/78.82 t/s` · `RSS=33.43 GiB` · `sha=8d317a45e9a3dc94/ee74d132da05bfc0`
  - Gate 2/3 (`reg_control_p_n3`): `[PASS]` `pp=865.5/1314.2 t/s` · `tg=72.83/75.46 t/s` · `RSS=35.01 GiB` · `sha=4c7b066d18d2bcac/f89727d27fbd9e72`
  - Gate 3/3 (`reg_db33_blend50_rocm_host_n3`): `[PASS]` `pp=1260.5/1527.0 t/s` · `tg=75.45/73.26 t/s` · `RSS=33.33 GiB` · `sha=96602c52ea0bdc2e/ed16f9891ef8a678` · `zc=570`
  - `test-moe-cache-ops` (`ROCm0`): `14 passed, 0 failed`
