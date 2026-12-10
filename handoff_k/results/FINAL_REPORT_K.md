# STRATA-DISIRI Track K Final Report: `87.2 / 89.7 t/s` Single-User Decode, `86.1 t/s` Real Coding Peak, Full-Layer Zero-Split Static Warm, RDNA 4 `MMQ` Fast-Neg & `qwen4exp` Micro-Op Fusions, and Hardened `< 32,000 MiB` `233K` Long Context

**Date:** 2026-12-09  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI) · AMD Radeon AI PRO R9700 (`gfx1201`, `32,624 MiB` GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`74.66 GB/s`)  
**Engine Git Repo:** `llama.cpp` branch `strata-disiri`, HEAD `ceb3ff2`, tag `strata-disiri-track-k` (**25 atomic commits** over upstream `5e01c72` / `b13119`, exported to `patches/llama.cpp/`)  
**Zero Downloads / Zero Repacks:** All Track K wins are pure C++/HIP/runtime optimizations on existing `DB33-Blend50` + `MTP-shared-IQ4_NL-exps-Fused` shards.

---

## Executive Summary & Atomic Track K Commits (`70d04f8 → ceb3ff2`)

Track K executed cleanly across `K0 → K1 → K2 → K3 → K4 → K5`, delivering **five verified atomic C++/HIP patches** (Patches `0021`–`0025`) with **100% bit-exact `Q8_0` golden SHA parity** across all 3 regression gates:

1. **Patch 0021 (`70d04f8`) — MTP `ctx_dft` KV-Only `pp` Compute Reservation:**
   - Reserves `qwen4exp` `LLM_GRAPH_TYPE_DECODER_MTP` `pp` graphs using the KV-only path (`n_outputs = 0`) while keeping `tg` at `n_seqs`, eliminating wasted `n_tokens = ubd` FlashAttention + MoE + logits reservations.
   - Cuts `ctx_dft` `ROCm0 compute buffer` from `94.51 → 42.51 MiB` (`ROCm_Host` `44.51 → 12.51 MiB`) at `64K`, and reclaims `426 MiB` even in Gate 3 (`16K`, `ubd=2048`).
   - Also audited `ctx_dft` `splits = 2` (`token_embd.weight` `322 MiB` on `ROCm_Host`): moving `token_embd.weight` to `ROCm0` cleanly reaches `splits = 1` on both `draft()` and `process()` with bit-exact SHAs, but yields ~`0.0 t/s` delta at `+321 MiB` VRAM, so keeping `token_embd.weight` on host preserves that VRAM for K2 full-layer static warm and K4 `256K` headroom.
   - Confirmed via 5-config draft policy sweep that `draft_max = 3, p_min = 0.0` decisively beats `draft_max = 4` (`79.8 / 75.6` vs `77.0 / 73.1 t/s`) because `n_tokens = 4` stays inside `mul_mat_vec_q<type, 4>`.

2. **Patch 0022 (`09bc460`) — Selective Per-Layer & Full-Layer Zero-Split Static Warm Promotion:**
   - Extends `llama_model_base::init_dual_band_static_warm()` with `LLAMA_DUAL_BAND_STATIC_WARM_LAYERS` and `LLAMA_DUAL_BAND_STATIC_WARM_SPEC` (`il:k` / `a-b:k`), driven directly by K0's `rocprofv3` per-layer CPU `cold_out` stall table (which exposed the exact top stalling layers across both `1×64K` and `2×64K`: `blk.00`, `blk.47`, `blk.02`, `blk.22`, `blk.01`, `blk.38`, `blk.18`, `blk.07`, `blk.28`, `blk.29`).
   - When `k == n_cold` (`341`), `build_moe_ffn()` skips `cold_ids`, `cold_out`, and `ggml_add(hot_out, cold_out)` completely — **eliminating the CPU split, D2H/H2D copies, and `host_read_sync`** on promoted layers (`splits = 146 → 137` on `speed-64k` with `0:341,47:341,2:341`, `146 → 143` on `dual-2x64k` with `0:341`) while keeping full **3-slot zero-copy prefill** and `< 32,100 MiB` Peak VRAM!

3. **Patch 0023 (`3552eae`) — RDNA 4 (`gfx1201`) Prefill `MMQ` Fast Sign Negation:**
   - Hoists 5-op two's-complement `ggml_hip_neg4_pos` to `common.cuh` and replaces emulated `__vcmpne4` + `__vsub4` in all five `IQ2`/`IQ3` prefill `MMQ` tile loaders (`iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s` in `mmq-load-tiles.cuh`).
   - 100% `test-backend-ops` PASS on `ROCm0` `MUL_MAT` and `MUL_MAT_ID`; `n=512` `MMQ` perf gains: **`+5.8%` `iq3_s` (`79.7 → 84.3 TFLOPS`), `+5.2%` `iq2_xxs` (`83.4 → 87.8 TFLOPS`), `+4.3%` `iq3_xxs` (`84.1 → 87.7 TFLOPS`), `+2.8%` `iq2_xs`, `+2.7%` `iq2_s`**.

4. **Patch 0024 (`7304299`) — K0-Driven `qwen4exp` Micro-Op Fusions:**
   - **Fused `scale + silu` + `dsv4_hc_post` scale absorption:** Slices `lo` and `inject` from `lo_inject` before `1/hc` scaling in `build_hc_mix`, firing a new stride-aware `scale_silu_f32_kernel` (`1.24 µs` replacing `5.13 µs`, `2,756` hits) while absorbing `inject / hc` for free into the existing 4-op `dsv4_hc_post` fusion (`2.24 µs`).
   - **Fused dim-0 broadcast `sigmoid([1, nt]) * x([ne0, nt])`:** Extends `ggml_cuda_op_unary_mul` + subgraph matcher with `unary_bcast0_mul_kernel` for `shexp` scalar sigmoid gating.
   - *(Note: Prototype multi-column `mmvq <= 4` GLU fusion was tested and rejected during full 3-gate regression because it altered a 1-ULP tie-breaker and regressed Gate 1 `IQ3_S` `7722` decode from `78.52 → 73.06 t/s` due to VGPR pressure; keeping only `scale_silu` + 4-op `dsv4_hc_post` + `unary_bcast0_mul` preserves 100% bit-exact SHAs across all 3 gates while delivering `+1.19–1.43 t/s` decode and `+27–54 t/s` prefill on Gate 1 as well.)*
   - 100% bit-exact SHAs across all 3 gates, zero HIP-Graph regressions (`GGML_CUDA_GRAPH_DEBUG=1`), lifting zero-warm `speed-64k` to `80.36 / 76.59 / 65.29 t/s` (`pp` `1,273 / 1,539 / 1,304 t/s`) at `-58 MiB` VRAM.

5. **Patch 0025 (`ceb3ff2`) — Rotated-KV Support in MTP `kv_only` Fast Path (160K & 256K Breakthrough):**
   - K4 auditing revealed that `qwen4exp` rejects FP8 KV (`f8_e4m3`), and that quantized draft KV (`-ctkd q8_0` / `q4_0`) enables Hadamard KV rotation (`self_k_rot[il]` / `self_v_rot[il]`), which had been disabling `ctx_dft`'s `kv_only` fast path on BOTH `ctx-160k` (`353 MiB` GPU compute, `822` reallocs) and `ctx-256k` (`557 MiB` GPU compute, `32,570 MiB` Peak VRAM)!
   - Adding 4 lines of `llama_mul_mat_hadamard` rotation inside `kv_only` slashed `ctx_dft` `ROCm0 compute buffer` from **`353.13 / 557.13 MiB → 10.63 MiB`** (`-546.5 MiB` at 256K, `52×` smaller!), cut `ctx_dft` reallocs at `160K` from `822 → 9`, lifted `ctx-160k` `153K` prefill `+10%` (`746.3 → 820.6 t/s`, 100% bit-exact SHAs), lifted `ctx-256k` `211K` prefill `+6.8%` (`663.2 → 708.0 t/s`), and pulled `ctx-256k` **`233,337`-token needle recall Peak VRAM from `32,570.0 → 31,998.3 MiB` (`-571.7 MiB`, `626 MiB` free VRAM!!)**.

---

## K0 Post-Track-J `rocprofv3` Summary (`handoff_k/results/k0_rocprof_summary.txt`)

- **`1×64K` Verify+Draft Cycle (`40.86 ms` mean):** `24.28 ms` GPU active (`59.4%`), `12.32 ms` inter-kernel gaps (`30.1%`, `~3.0 µs/launch`), `4.25 ms` stall/sync gaps (`10.4%`, `2.36 ms` across 48 target layers). Shortlist `out_tail + concat` measured only `11.1 µs/call` (`5.6 + 5.5 µs`).
- **`2×64K` Verify+Draft Cycle (`59.59 ms` mean):** `31.84 ms` GPU active (`53.4%`), `12.10 ms` inter-kernel gaps (`20.3%`), `15.65 ms` stall/sync gaps (`26.3%`, `11.57 ms` across 48 target layers).
- **Top CPU-Stalling Layers (identical across `1×64K` and `2×64K`):**
  - `blk.00`: `371.9 µs` (`1×64K`) / `1,534.7 µs` (`2×64K`)
  - `blk.47`: `311.4 µs` (`1×64K`) / `711.8 µs` (`2×64K`)
  - `blk.02`: `132.5 µs` (`1×64K`) / `598.2 µs` (`2×64K`)
  - `blk.22`: `124.6 µs` (`1×64K`) / `509.7 µs` (`2×64K`)
  - `blk.01`: `98.1 µs` (`1×64K`) / `416.7 µs` (`2×64K`)

---

## Final Track K Production Profile Matrix (All Profiles `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0` Swap, Full 3-Slot ZC)

| Profile | Key Settings | Prefill (`pp`, t/s) | Decode (`tg`, t/s) | Real Workload / Quality | Peak VRAM | Host RSS |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| **`speed-64k`** *(zero-warm bit-exact)* | `1×64K`, `q8_0`, 3-slot ZC, `sl=98304`, `cache-ram=3072` | `1,273.0 / 1,539.0 / 1,304.0` | `80.36 / 76.59 / 65.29` | `6/6` prod (`72.87` avg / `80.35` peak), `76.27 / 81.53` coding, warm TTFT `1.80–2.38 s` | `29,663 MiB` | `33.3–36.0 GiB` |
| **`speed-64k`** *(Track K default, `warm=0:341,47:341,2:341`)* | `1×64K`, `q8_0`, 3-slot ZC, `splits=137`, `cache-ram=3072` | `1,273.5 / 1,536.5 / 1,302.8` | **`87.18`** (`512g`) / **`89.72`** (`256g`), `74.78 / 64.44` | `6/6` prod (**`73.04`** avg), coding **`78.51` avg / `86.14` peak** | **`31,885 MiB`** | **`36.02 GiB`** |
| **`dual-2x64k`** *(Track K default, `warm=0:341`)* | `2×64K` (`--no-kv-unified`), 3-slot ZC, `splits=143`, `cache-ram=2048` | `1,295.0` (4K) / `1,248.3` (43K) | **`99.82`** (`512g`) / **`104.08`** (`256g`) 2-slot sum; `79.74` fresh 1-slot | `99.99%` 43K parked retention (`43,145 / 43,149`) | **`32,076 MiB`** | **`35.25 GiB`** |
| **`ctx-160k`** | `1×163,840`, `q8_0/q8_0` target+draft, 3-slot ZC, `-ub 1024`, `ubd=64` | `1,271.0 / 1,303.3 / 1,160.9 / 820.6` @ `153K` | `79.77 / 76.50 / 63.92 / 40.33` @ `153K` | 100% bit-exact vs non-`kv_only`; `ctx_dft` `353 → 10.6 MiB` (`-427 MiB` total VRAM!) | **`31,341 MiB`** | **`33.35 GiB`** |
| **`ctx-256k`** | `1×262,144`, `q4_0/q4_0` target+draft, 3-slot ZC, `-ub 1024`, `ubd=64` | `1,274.7 / 1,324.9 / 1,157.1 / 708.0` @ `211K` (`643.8` @ `233K`) | `74.17 / 68.31 / 59.18 / 29.72` @ `211K` (`28.89` @ `233K`) | `6/6` prod (**`65.98`** avg), `145K` (`31,654 MiB`) & **`233,337`-tok needle PASS** (`-572 MiB` VRAM!) | **`31,998 MiB`** *(233K)* / `32,014 MiB` *(211K)* | **`33.34 GiB`** |

---

## Verification & Deployment Checklist

- **`test-backend-ops`:** `ROCm0` `MUL_MAT` & `MUL_MAT_ID` across all 5 `IQ2`/`IQ3` types PASS; `SCALE` (`11/11`), `DSV4_HC_POST` (`29/29`), `SWIGLU`/`SILU`/`SIGMOID`/`MUL` (`149/149`) PASS.
- **`test-moe-cache-ops`:** `14/14` PASS on `ROCm0`.
- **Full 3-Gate `tools/verify_strata_disiri.sh`:** ALL 3 GATES PASS with 100% bit-exact `Q8_0` golden SHAs:
  - Gate 1 (`reg_control_d_n3`): `pp=865.5/1284.8 t/s | tg=71.65/78.52 t/s | RSS=33.62 GiB | sha=8d317a45e9a3dc94/ee74d132da05bfc0`
  - Gate 2 (`reg_control_p_n3`): `pp=821.1/1399.1 t/s | tg=72.67/75.74 t/s | RSS=34.94 GiB | sha=4c7b066d18d2bcac/f89727d27fbd9e72`
  - Gate 3 (`reg_db33_blend50_rocm_host_n3`): `pp=1276.7/1532.9 t/s | tg=75.96/73.78 t/s | RSS=33.27 GiB | sha=96602c52ea0bdc2e/ed16f9891ef8a678 | zc=570`
- **Deployment:** Updated `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service`, `/home/asens/.config/systemd/user/strata-disiri-llama.service` (`daemon-reload`), `scripts/setup_llama_cpp.sh` (25 patches), exported 25 patches via `scripts/sync_patches.sh`, and passed live authenticated systemd smoke test (`TRACK_K_SMOKE_OK`).
- **Host Hygiene:** Zero lingering `llama-*` processes, `disiri-llama-server.service` untouched (`inactive`), `strata-disiri-llama.service` cleanly stopped (`inactive`), `>= 90 GiB` free on `/`, zero secrets in `git diff --cached`.
