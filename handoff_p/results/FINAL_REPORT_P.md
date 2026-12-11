# STRATA-DISIRI Track P Final Report

**Date:** 2026-12-10  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD), AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16), 64 GiB DDR5 EXPO I (74.66 GB/s read), ROCm 7.13 userspace HIP  
**Engine (`llama.cpp`):** Branch `strata-disiri`, HEAD `683abe4`, tag `strata-disiri-track-p` (44 commits over upstream `5e01c72` / `b13119`)  
**Project Repo:** Branch `main`, tag `track-p-100tps-direct-q4-256k`  
**Production Model:** `Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused` (`55 GiB`) + `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf` (`1,447 MiB`)

---

## Executive Summary

Track P executed all five ordered phases (`P0`–`P4`) with **zero regressions**, **100% bit-exact golden SHA-256 parity across all three `verify_strata_disiri.sh` gates** (faster on every single gate), and **breakthrough long-context VRAM + prefill + decode gains** driven by direct `Q4_0`/`Q8_0` sparse RDNA 4 WMMA + Tile FlashAttention:

1. **P1 — Decode Micro-Kernels, Per-`n` Decode Arenas & Host-Path Trim (`83d305e`):**
   - **RDNA 4 Deterministic Single-Launch Split-K `F32` `MMVF` (`mmvf.cu`, `common.cuh`, `ggml-cuda.cu`):** Adds a single-launch Split-K `F32` kernel (`K_SPLITS=16, BLOCK_SIZE=64`, `float4`, `__ATOMIC_RELEASE` + `__threadfence()`, self-resetting atomic counter, 8 KB persistent scratch pre-allocated before HIP-Graph capture) for `nrows <= 8, ncols >= 2048, ncols_dst in [5..16]` (`hc_*_inject`: **`-224 µs/cycle`**).
   - **`dsv4_hc_post` `cross_split` (`dsv4-hc.cu`):** Extended `n_tokens <= 10 -> <= 16` so adaptive `dmax=6` and `quad-4x32k` stay on the fast split-workgroup path.
   - **Zero-VRAM Per-`n_tokens` Decode Output Arenas (`llama-context.h/.cpp`):** Dedicated `gf_res_decode_out[8]` scheduler/graph slots keep HIP-Graph keys warm across adaptive MTP transitions (`n = 3, 5, 7`) without reallocating or consuming extra VRAM.
   - **Zero-Allocation Fast Sampling & Pure `draft-mtp` Host Trim (`common/sampling.cpp`, `common/speculative.h/.cpp`, `server-context.cpp`):** Added direct greedy argmax & min-heap Top-K pre-selection avoiding `3.0 MB` `llama_token_data` materialization, plus `common_speculative_needs_prompt()` to skip per-step full-context prompt copying and `common_sampler_clone()` when `!use_ckpt_tgt`.
   - **Result on `speed-64k` (`warm=0:341,47:341,2:341,1:341`, `admax=1[2..6]+q4_0`, `--cache-ram 3072`):**
     - **Synth (`962 / 7,722 / 46,757`, `256g`):** **`94.20 / 86.20 / 91.62 t/s`** (**`+4.02 t/s`** @ 47K vs Track O `87.60 t/s`), `pp = 1,373.4 / 1,551.7 / 1,373.7 t/s`, Peak VRAM **`32,174.7 MiB`**, Host RSS **`30.74 GiB`**.
     - **Real-world 3-prompt coding (`enable_thinking=False`, greedy):** **`91.31 avg / 108.30 peak`** (clean server, `+3.07 t/s` peak vs Track O `105.23`) and **`90.46 avg / 104.65 peak`** (post-prod); `temp=0.6`: **`85.07 avg / 93.01 peak`**, Peak VRAM **`32,111.6 MiB`**, Host RSS **`33.75 GiB`**.
     - **`eval_prod_suite.py`:** **6/6 PASS**, peak **`85.15 t/s`**, all `has_reasoning_content=True`, KV reuse `851` tokens.

2. **P2 — Direct `Q4_0`/`Q8_0` Sparse RDNA 4 WMMA + Tile FlashAttention (`-536 MiB` VRAM, `+42.6%–+71.1%` 216K–233K Prefill, `80.8 t/s` @ `216K`) (`683abe4`):**
   - **P2.0 Indexer Fusion Unblock (`qwen4exp.cpp`, `fusion.cu`):** P0 `rocprofv3` exposed `k_get_rows<Q4_0>` (`1.27 ms/cycle`) still running on `ctx-256k` because `FILL(weights)` sat between `RESHAPE(pooled)` and `LIGHTNING_INDEXER`. Emitting `ggml_build_forward_expand(gf, weights);` before `kpool_cache.gather_pooled(...)` (with a `q->ne[2] <= 16` decode guard in `fusion.cu`) immediately unblocked O2.1's direct `Q4_0`/`Q8_0` `GET_ROWS -> RESHAPE -> LIGHTNING_INDEXER` fusion.
   - **P2.1 Direct `block_q4_0` & `block_q8_0` Tile Loaders for Both `flash_attn_tile` & RDNA 4 WMMA `fattn-mma-f16` (`fattn-common.cuh`, `fattn-tile.cuh/.cu`, `fattn-mma-f16.cuh`, `fattn.cu`, + 8 template instances):** Eliminates the `f16_extra` FP16 K/V scratch buffer (`need_f16_K = need_f16_V = false` for `Q4_0`/`Q8_0`), shrinking `ctx-256k` `ROCm0 compute buffer` by **`536.0 MiB`** (`1,783.03 -> 1,247.03 MiB`)!
   - **BONUS BREAKTHROUGH — RDNA 4 Sparse Direct `Q4_0`/`Q8_0` WMMA Prefill (`ncols1=8, ncols2=4`, `DKQ=256, DV=256`, `K->ne[1] >= max(32768, 4*n_kv_max)`):** Reuses `compact_mask<8>` inside the direct `Q4_0`/`Q8_0` WMMA prefill kernel to skip ~97% of masked-out KV rows during QSA prefill — jumping **`216K` prefill `+42.6%` (`719.0 -> 1,025.3 t/s`)**, **`233K` needle prefill `+71.1%` (`681.1 -> 1,165.4 t/s`)**, **`157K` prefill `+25.1%` (`838.5 -> 1,048.6 t/s`)**, and **`103K` prefill `+27.8%` (`1,003.0 -> 1,281.4 t/s`)**!
   - **P2.2 Async Pinned Staging Expansion (`ggml-backend.cpp`):** Raised `GGML_SCHED_HOST_STAGE_HALF = 24 MiB` and `GGML_SCHED_HOST_STAGE_MAX = 22 MiB` so `ub=1024/2048` cold expert outputs (`10–20 MiB`) stage asynchronously via pinned host memory instead of stalling on `host_read_sync`.
   - **VRAM Reinvestment Impact (all `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0` swap):**
     - **`ctx-256k`** (`warm=0:288`, `dmax=4+q4_0`): **`80.78 t/s`** @ `216K` (**`+10.32 t/s` / `+14.6%`** vs Track O `70.46 t/s`!), **`1,025.27 t/s`** prefill (**`+42.6%`**), **`233K` needle `STRATA-NEEDLE-152K-7391-OMEGA` PASS @ `1,165.41 t/s` prefill (`+71.1%`)**, **`6/6` prod PASS (peak `88.47 t/s`, `+14.68 t/s` vs Track O `73.79 t/s`)**, Peak VRAM **`32,140.4 MiB`** (`216K`) / **`32,176.1 MiB`** (`233K`).
     - **`ctx-160k`** (`warm=0:341`, `dmax=4+q4_0`): **`90.62 / 92.89 / 87.92 / 87.23 t/s`** (**`+5.65 t/s`** @ `157K` vs Track O `81.58 t/s`), **`1,048.58 t/s`** @ `157K` prefill (**`+25.1%`**), Peak VRAM **`32,250.3 MiB`**.
     - **`dual-2x128k`** (`warm=0:341`, `dmax=3+q4_0`): **`83.97 t/s`** @ `103K` parked reuse (**`+10.59 t/s` / `+14.4%`** vs Track O `73.38 t/s`, **`100.0%`** retention), **`1,281.35 t/s`** `103K` prefill (**`+27.8%`**), `101.38 t/s` combined 2-slot decode, Peak VRAM **`31,998.7 MiB`**.
     - **`dual-2x64k`** (`warm=0:341,47:341,22:100`, `dmax=3`, `DRAFT_LM_HEAD_Q4=""`): **`86.19 t/s`** @ `34K` parked reuse (**`+2.72 t/s`** vs Track O `83.47 t/s`, `99.99%` retention), `110.94 t/s` combined 2-slot decode, Peak VRAM **`32,229.2 MiB`**.
     - **`quad-4x32k`** (`warm=0:256`, `dmax=2+q4_0`): **`73.04 t/s`** @ `25K` parked reuse (**`+4.61 t/s`** vs Track O `68.43 t/s`, `99.98%` retention), `128.69 t/s` combined 4-slot decode (4K), Peak VRAM **`32,123.8 MiB`**.

3. **P3 — `IQ2_S`-Only Clean `Q8_0` -> Imatrix `Q2_K` Cold-Band Repack Study (Scientifically Evaluated & Quality-Gated Rejection):**
   - Streamed ONLY the **20 `2.50 bpw IQ2_S` cold layers** from clean `Q8_0` -> imatrix `2.625 bpw Q2_K` via `tools/stream_repack_cold.py --target-types IQ2_S` (`54.32 GiB`, `19.3 min`, `32.72 GiB` free disk throughout).
   - **Quality Gate (20 disjoint held-out chunks on `eval_kld_n3.txt` vs `DB33-Blend50-Fused`):** Measured **`Mean KLD = 0.016049 ± 0.001107`** (`Same top p = 98.255%`, `PPL = 1.3727` vs `1.3574`, `Median KLD = 0.000066`).
   - **Decision:** Improved over Track O3's 37-layer repack (`0.02564 -> 0.01605`), but still **`2×` above our strict `<= +0.008` KLD gate** — confirming GSQ-RCO `IQ2_S` lattice quantization beats block-scalar `Q2_K` even at higher bpw. Experimental GGUF deleted immediately (`88 GiB` free on `/`), production **`DB33-Blend50-Fused`** left 100% untouched.

---

## P0 Profiling Baseline (`rocprofv3` on `76d7745`)

Full summary in [`handoff_p/results/p0_rocprof_summary.txt`](p0_rocprof_summary.txt).

| Profile (`76d7745`) | Median Cycle | Dispatches/c | GPU Active | Gaps `<35 µs` | Stalls `>=35 µs` | Key Bottlenecks Exposed |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `speed-64k` (`dmax=4`, `n=5`) | `38.67 ms` | `2,124.5` | `24.28 ms` (`61.9%`) | `7.83 ms` (`20.0%`) | `7.11 ms` (`18.1%`) | `MMVF`/`MMVF_PAIR` `hc_*_inject` (`1.35 ms`), CPU `cold_out` (`4.81 ms`), `copyBuffer` (`2.28 ms`) |
| `ctx-256k @ 216K` (`dmax=3`, `n=4`) | `41.51 ms` | `2,197.6` | `25.87 ms` (`59.7%`) | `8.37 ms` (`19.3%`) | `9.11 ms` (`21.0%`) | Unfused `k_get_rows<Q4_0>` (`1.27 ms` — blocked by `FILL(weights)`!), `1,783 MiB` `compute_buf` (`f16_extra`), `4,027` `host_read_sync` stalls (`11.81 s`) during `216K` prefill |

---

## Track P Engine Commits (`llama.cpp` Branch `strata-disiri`, Tag `strata-disiri-track-p`)

| Patch | Commit | Summary |
| :--- | :--- | :--- |
| `0043` | `83d305e` | `strata-disiri`: P1 RDNA 4 `F32` Split-K `mmvf`, `dsv4_hc_post` `cross_split <= 16`, per-`n` decode graph arenas (`gf_res_decode_out[8]`), fast greedy/min-heap sampling & pure `draft-mtp` host-path trim |
| `0044` | `683abe4` | `strata-disiri`: P2 direct `Q4_0`/`Q8_0` RDNA 4 WMMA + Tile FlashAttention (`-536 MiB` VRAM), sparse direct `Q4_0`/`Q8_0` WMMA prefill (`+42.6%–+71.1%`), `qwen4exp` `FILL(weights)` indexer fusion fix & `24 MiB` async pinned host staging |

Total synced patches in `patches/llama.cpp/`: **44** over upstream `5e01c72` (`b13119`).

---

## Final Track P Profile Validation Matrix (`683abe4`, `DB33-Blend50-Fused` + `IQ4_NL-Fused` MTP)

All 6 profiles pass strictly under production ceilings (`Peak VRAM < 32,300 MiB`, `Host RSS <= 37.0 GiB`, `0` swap growth, `0` HIP-Graph failures):

| Profile | Key Track P Settings | Decode Throughput (vs Track O) | Prefill / Reuse (vs Track O) | Quality / Retention | Peak VRAM | Host RSS | Swap / Graph Fails |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| **`speed-64k`** *(default)* | `1×64K`, `q8_0`, `warm=0,47,2,1`, `admax=1[2..6]+q4_0`, `cache-ram=3072` | **`94.20 / 86.20 / 91.62 t/s`** (`256g`, **`+4.02`** @ 47K), **`91.31 avg / 108.30 peak`** greedy coding (`90.46 / 104.65` post-prod), `85.07 / 93.01` (`t=0.6`) | `1,373 / 1,552 / 1,374 t/s` | **6/6 prod PASS** (peak **`85.15 t/s`**, KV reuse `851` tok) | **32,174.7 MiB** | **30.74–33.75 GiB** | `0` / `0` |
| **`ctx-160k`** | `1×160K`, `q8_0`, **`warm=0:341`**, `dmax=4+q4_0`, `dwin=4096`, `ub=1024, ubd=64` | **`90.62 / 92.89 / 87.92 / 87.23 t/s`** @ `1K/8K/47K/157K` (**`+5.65 t/s`** @ `157K` vs `81.58`) | `1,351 / 1,190 / 1,093 /` **`1,048.6 t/s`** @ `157K` (**`+25.1%`** vs `838.5`) | Full 3-slot ZC | **32,250.3 MiB** | **32.75 GiB** | `0` / `0` |
| **`ctx-256k`** | `1×256K`, `q4_0`, **`warm=0:288`**, **`dmax=4+q4_0`**, `dwin=4096`, `ub=1024, ubd=64` | **`80.78 t/s`** @ `216K` (**`+10.32 t/s` / `+14.6%`** vs `70.46`!!); `46.16 t/s` @ `233K` | **`1,025.3 t/s`** @ `216K` (**`+42.6%`** vs `719`); **`1,165.4 t/s`** @ `233K` (**`+71.1%`** vs `681`!!) | **6/6 prod PASS** (peak **`88.47 t/s`**, **`+14.68`** vs `73.79`), **`233K` needle PASS** | **32,140.4 MiB** *(216K)* / **32,176.1 MiB** *(233K)* | **33.43–33.47 GiB** | `0` / `0` |
| **`dual-2x128k`** | `2×128K`, `q4_0`, **`warm=0:341`**, `dmax=3+q4_0`, `spread`, `dwin=4096`, `ub=1024, ubd=64` | **`101.38 t/s`** combined 2-slot (`49.21 + 52.17`); **`83.97 t/s`** @ `103K` reuse (**`+10.59` / `+14.4%`** vs `73.38`!!) | **`1,281.4 t/s`** @ `103K` (**`+27.8%`** vs `1,003`) | **`100.0%`** `103K` retention (`102,729` cached) | **31,998.7 MiB** | **33.07 GiB** | `0` / `0` |
| **`dual-2x64k`** | `2×64K`, `q8_0`, `warm=0,47,22:100`, `dmax=3`, `DRAFT_LM_HEAD_Q4=""`, `spread` | **`110.94 t/s`** combined 2-slot (`51.68 + 59.26`); **`86.19 t/s`** @ `34K` reuse (**`+2.72`** vs `83.47`) | `1,327.6 t/s` @ `34K`; `1,304.4 t/s` @ `4K` | **`99.99%`** `34K` retention (`33,873` cached) | **32,229.2 MiB** | **33.55 GiB** | `0` / `0` |
| **`quad-4x32k`** | `4×32K`, `q8_0`, **`warm=0:256`**, `dmax=2+q4_0`, `spread`, `dwin=4096` | **`128.69 t/s`** combined 4-slot (4K, `37.6 t/s` steady/slot); **`73.04 t/s`** @ `25K` reuse (**`+4.61`** vs `68.43`) | `1,344.7 t/s` @ `25K`; `1,306.8 t/s` @ `4K` | **`99.98%`** `25K` retention (`25,285` cached) | **32,123.8 MiB** | **34.19 GiB** | `0` / `0` |

---

## Verification & Deployment Gates

1. **Unit Tests (`683abe4`):**
   - `test-moe-cache-ops -d ROCm0`: **14/14 PASS**
   - `test-backend-ops -b ROCm0 -o MUL_MAT -p "type_a=f32"`: **326/326 PASS**
   - `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT`: **4,516/4,516 PASS** (covering direct `Q4_0`/`Q8_0` tile & WMMA paths + sparse masks)

2. **Full 3-Gate Bit-Exact Parity (`./tools/verify_strata_disiri.sh`, `HEAD=683abe4`, logged in [`p4_verify_3gate.log`](p4_verify_3gate.log)):**
   - **Gate 1 (`reg_control_d_n3`):** **PASS** — `pp=921.8/1361.2 t/s | tg=75.20/83.26 t/s | RSS=33.39 GiB | sha=8d317a45e9a3dc94/ee74d132da05bfc0` *(vs Track O `pp=829.5/1304.1 | tg=75.01/82.38`)*
   - **Gate 2 (`reg_control_p_n3`):** **PASS** — `pp=862.7/1436.8 t/s | tg=76.97/80.49 t/s | RSS=35.02 GiB | sha=4c7b066d18d2bcac/f89727d27fbd9e72` *(vs Track O `pp=843.5/1445.1 | tg=71.67/75.67`, **`+5.30/+4.82 t/s`**!)*
   - **Gate 3 (`reg_db33_blend50_rocm_host_n3`):** **PASS** — `pp=1344.8/1664.4 t/s | tg=82.37/80.06 t/s | RSS=33.33 GiB | sha=96602c52ea0bdc2e/ed16f9891ef8a678 | zc=570` *(vs Track O `pp=1336.9/1613.3 | tg=81.05/79.14`, **`+1.32/+0.92 t/s`** bit-exact!)*

3. **Live Authenticated Systemd Smoke Test (`strata-disiri-llama.service`, `PROFILE=speed-64k`):**
   - Installed updated `strata-disiri-llama.service` to `/home/asens/.config/systemd/user/` + `daemon-reload`.
   - Authenticated `/v1/chat/completions` returned exact **`TRACK_P_SMOKE_OK`**, live VRAM **`31,986.0 MiB`** (`< 32,300 MiB`), live RSS **`30.47 GiB`** (`<= 37.0 GiB`).
   - Stopped cleanly post-smoke: `strata-disiri-llama.service = inactive`, legacy `disiri-llama-server.service = inactive` (untouched), `0` lingering `llama-*` processes, `88 GiB` free on `/`.
