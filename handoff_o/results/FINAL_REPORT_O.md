# STRATA-DISIRI Track O Final Report

**Date:** 2026-12-10  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD), AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16), 64 GiB DDR5 EXPO I (74.66 GB/s read), ROCm 7.13 userspace HIP  
**Engine (`llama.cpp`):** Branch `strata-disiri`, HEAD `76d7745`, tag `strata-disiri-track-o` (42 commits over upstream `5e01c72` / `b13119`)  
**Project Repo:** Branch `main`, tag `track-o-100tps-quad-256k`  
**Production Model:** `Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused` (`55 GiB`) + `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf` (`1,447 MiB`)

---

## Executive Summary

Track O pushed STRATA-DISIRI across four engineering workstreams (`O0`–`O4`) with **zero regressions** and **100% bit-exact golden SHA-256 parity across all three `verify_strata_disiri.sh` gates**:

1. **O1 — Breaking `105–110+ t/s` Single-User Decode (`speed-64k`):**
   - **O1.1 (`7418865`):** Opt-in adaptive MTP `draft_max` (`LLAMA_MTP_ADAPTIVE_DMAX=1`, `LLAMA_MTP_DMAX_MIN=2`, `LLAMA_MTP_DMAX_MAX=6`, default off to preserve bit-exact regression gates). Uses a scale-invariant geometric continuation probability estimator (`p_hat = ema_acc / ema_trials`, where `trials = min(n_accepted + 1, n_draft)`) over 3 discrete levels `{2, 4, 6}` with roofline-calibrated hysteresis (`alpha = 0.18`, `promote_hi = 0.875`, `demote_hi = 0.81`, `hold >= 10`, `streak >= 5`) and a multi-slot concurrency guard (`n_active_gen >= 2`).
   - **O1.2 (`a276a41`):** Extended RDNA 4 `F32` `mul_mat_vec_f` and `mul_mat_vec_f_pair_kernel` from `n <= 10` to **`n <= 16`**, replaced the `2 * ncols_dst` `__syncthreads()` reduction loop with a **single-barrier** `[ncols_dst * warp_size]` warp reduction (100% bit-exact, `+0.9–2.0 t/s` on `speed-64k`), and enabled `multi_token_fusion_ok` for `n = 3, 6, 7` in `mmvq.cu` so adaptive `dmax = 2, 5, 6` retains `sigmoid_bcast0`/`shared_expert` fusion.
   - **Result on `speed-64k` (`warm=0:341,47:341,2:341,1:341`, `--cache-ram 3072`):**
     - **Real-world 3-prompt coding (greedy):** **`90.62 t/s` avg / `105.23 t/s` peak** (`+4.11` avg / `+6.52` peak vs Track N `86.51 / 98.71 t/s`).
     - **Real-world 3-prompt coding (`temp=0.6, top_p=0.95`):** **`90.20 t/s` avg / `110.11 t/s` peak**!
     - **`eval_prod_suite.py`:** **6/6 PASS**, peak **`86.90 t/s`** (`+3.32 t/s` vs Track N `83.58 t/s`).
     - **Synth (`962 / 7,722 / 46,757`):** **`93.93 / 86.62 / 87.60 t/s`** (`256g`, adaptive) and **`92.62 / 87.82 / 85.46 t/s`** (`512g`, static `dmax=4`), Peak VRAM **`32,166.9 MiB`** (`< 32,300 MiB`), Host RSS **`33.68 GiB`** (`<= 37.0 GiB`), `0` HIP-Graph failures, `0` swap growth.
   - **O1.3 Audit:** Adding partial warm `22:40` lifted `962` synth to `94.39 t/s` (`32,251 MiB` VRAM), but reduced VRAM headroom to `49 MiB` under `32,300 MiB` — retained `0:341,47:341,2:341,1:341` (`133 MiB` headroom) as production default.

2. **O2 — Long-Context Kernel Overhaul (`216K` `-13.0%` Cycle Time, `157K` `81.58 t/s`) & Production Multi-Agent Concurrency (`quad-4x32k` `154.97 t/s`, `dual-2x128k` `105.43 t/s`):**
   - **O2.1 (`622da67`):**
     - **Fused `GET_ROWS -> RESHAPE -> LIGHTNING_INDEXER` (`lightning_indexer_kernel_vec_mb`):** Reordered `kpool_cache.gather_pooled` immediately before `ggml_lightning_indexer` in `qwen4exp.cpp` and fused all 3 ops directly on quantized `Q4_0`/`Q8_0` KV storage with multi-batch key sharing (loading `K` once for up to 8 verify tokens, cutting HBM traffic `~35×`, eliminating `12` `k_get_rows` launches/cycle and `~28 MiB` intermediate `F32` scratch).
     - **Parallel `top_k_radix_select` (`top-k.cu`):** Replaced the serial 256-iteration `tid == 0` loop with a 100%-exact parallel warp/block reverse-prefix scan across all 256 threads.
     - **Multi-Query Sparse FlashAttention (`fattn.cu`, `fattn-tile.cuh`):** Extended `ggml_cuda_flash_attn_ext_compact_mask` and RDNA `flash_attn_tile` (`use_sparse=true`) to `ncols1 = 2` and `ncols1 = 4`, sharing sparse KV loads across speculative verify tokens.
     - **Result:** `ctx-256k @ 216K` cycle time dropped **`44.51 -> 38.75 ms/cycle` (`-13.0%`)**, hitting **`70.46 t/s`** (`719.0 t/s` prefill) at **`32,066.7 MiB` VRAM (`-136 MiB` saved)**, **`233K` needle PASS (`32,108 MiB`, `0` swap)**, and **`6/6` prod PASS (peak `73.79 t/s`)**. `ctx-160k @ 157K` jumped **`75.73 -> 81.58 t/s` (`+5.85 t/s`, `96.63 t/s` @ 1K, `31,526 MiB` VRAM)**.
   - **O2.2 (`76d7745`):**
     - Extended `LLAMA_MTP_DRAFT_KV_WINDOW` to `n_stream > 1` for single-sequence draft ubatches (`ubatch.n_seqs_unq == 1`, indexing `v_cells[seq_to_stream[seq_id]]`).
     - Extended RDNA sparse FlashAttention `to_fp16_rows` to multi-stream KV caches (`K->ne[3] == mask->ne[3]`), unlocking sparse QSA decode on `dual-2x128k` at `100K+` depth.
     - **`quad-4x32k` (`CTX=131072, PARALLEL=4, q8_0/q8_0, dmax=2, spread`):** Eliminated the O0 `50.99 ms/cycle` rocBLAS SGEMM cliff (`n=12 > 10`) — jumping **`76.23 -> 154.97 t/s` (`2.03×`, `+103.3%`)** at 1K concurrent (`129.86 t/s` at 4K concurrent, `37.5 t/s` steady-state/slot, `99.98%` 25K retention, `31,591.5 MiB` VRAM, `34.12 GiB` RSS, `0` swap).
     - **`dual-2x128k` (`CTX=262144, PARALLEL=2, q4_0/q4_0, dwin=4096, dmax=3, spread`):** **`105.43 t/s`** combined 2-slot decode (`51.06 + 54.37 t/s`), **`73.38 t/s`** follow-up at **`101K` parked depth (`100.0%` retention, `100,981` cached)**, `31,605.1 MiB` VRAM, `33.65 GiB` RSS, `0` swap.
     - **`dual-2x64k` (`warm=0:341,47:341,22:100, dmax=3, spread`):** Jumped **`114.63 -> 117.33 t/s`** combined 2-slot decode (`+2.70 t/s`), **`83.47 t/s`** 33K parked follow-up (`99.99%` retention), `32,231.2 MiB` VRAM, `33.45 GiB` RSS, `0` swap.

3. **O3 — Non-Double-Quantized Clean `Q8_0` -> Imatrix `Q2_K` Cold-Band Repack Study (Scientifically Concluded & Quality-Gated Rejection):**
   - Built and unit-tested [`tools/stream_repack_cold.py`](../../tools/stream_repack_cold.py): streams ONLY targeted cold experts (`341/512`) directly from HuggingFace `unsloth/Qwen3.8-Flash-Next-GGUF/Q8_0` via HTTP Range requests (**0 GiB temp shards on disk**, `< 1.5 GiB` RAM, enforcing `>= 25 GiB` free disk at every layer) and quantizes clean `Q8_0 -> F32 -> imatrix Q2_K` via `libggml-base.so` `ggml_quantize_chunk` using `profiles/qwen38_125b_db33.imatrix`.
   - Streamed all **37 `IQ2_S`/`IQ3_XXS` cold-band layers** (leaving 11 sensitive `IQ3_S`/`IQ4_XS` layers untouched) in `29.1 min` (`53.35 GiB` output, `34.77 GiB` free on `/` throughout).
   - **Speed Gate (`quad-4x32k` 1K concurrent):** Jumped **`154.97 -> 164.31 t/s` (`+9.34 t/s`)** and cut Host RSS **`33.80 -> 33.00 GiB` (`-0.80 GiB`)**, confirming Zen 5 AVX-512-VNNI `Q2_K` delivers real throughput gains.
   - **Quality Gate (20 disjoint held-out chunks vs `DB33-Blend50-Fused`):** Measured **`Mean KLD = 0.02564 ± 0.00181`** (`Same top p = 97.75%`, `Median KLD = 0.000113`) — **REJECTED** against the strict `<= +0.008` KLD gate.
   - **Scientific Conclusion:** Eliminating double quantization moved KLD only marginally (`0.02603 -> 0.02564`). The remaining gap comes from `DB33-Blend50`'s **GSQ-RCO** (Hessian-rotated/compensated) cold weights outperforming standard block-scalar `Q2_K`. Experimental GGUF deleted immediately (`89 GiB` free on `/`), original `DB33-Blend50-Fused` untouched as the Pareto-optimal production model, and `tools/stream_repack_cold.py` retained in repo.

---

## O0 Profiling Baseline (`rocprofv3` on `99c2fb6`)

Full summary in [`handoff_o/results/o0_rocprof_summary.txt`](o0_rocprof_summary.txt).

| Profile (`99c2fb6`) | Median Cycle | Dispatches/c | GPU Active | Gaps `<35 µs` | Stalls `>=35 µs` | Key Bottleneck Exposed |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `speed-64k` (`dmax=4`, `n=5`) | `39.69 ms` | `2,126.0` | `24.66 ms` | `7.92 ms` | `7.90 ms` | `MMVF`/`MMVF_PAIR` `2*n` barriers (`2.06 ms`), CPU `cold_out` (`5.28 ms`) |
| `ctx-256k @ 216K` (`dmax=3`, `n=4`) | `44.93 ms` | `2,202.2` | `26.69 ms` | `8.27 ms` | `9.54 ms` | `k_get_rows<Q4_0>` (`1.34 ms`), `lightning_indexer` (`0.86 ms`), `top_k_radix_select` (`0.79 ms`), `flash_attn_tile ncols1=1` (`1.09 ms`) |
| `quad-4x32k` (`dmax=2`, `n=12`) | `131.43 ms` | `2,715.1` | `84.44 ms` | `9.45 ms` | `17.95 ms` | **`50.99 ms/c` rocBLAS SGEMM cliff** (`164` calls × `311 µs`) because `F32 MMVF` capped at `n <= 10` |

---

## Track O Engine Commits (`llama.cpp` Branch `strata-disiri`, Tag `strata-disiri-track-o`)

| Patch | Commit | Summary |
| :--- | :--- | :--- |
| `0039` | `7418865` | `server/speculative`: opt-in adaptive MTP `draft_max` (`LLAMA_MTP_ADAPTIVE_DMAX=1`, `2..6`, scale-invariant EMA + hysteresis + multi-slot guard) |
| `0040` | `a276a41` | `ggml-cuda`: RDNA 4 `F32` `MMVF`/`MMVF_PAIR` up to `n <= 16`, single-barrier warp reduction, `MMVQ` `multi_token_fusion_ok` for `n = 3, 6, 7` |
| `0041` | `622da67` | `ggml-cuda/qwen4exp`: fused `GET_ROWS -> RESHAPE -> LIGHTNING_INDEXER` (`lightning_indexer_kernel_vec_mb`), parallel `top_k_radix_select`, multi-query (`ncols1=2,4`) RDNA sparse `flash_attn_tile` |
| `0042` | `76d7745` | `llama/ggml-cuda`: multi-stream `LLAMA_MTP_DRAFT_KV_WINDOW` (`ubatch.n_seqs_unq == 1`) & multi-stream sparse FA `to_fp16_rows` |

Total synced patches in `patches/llama.cpp/`: **42** over upstream `5e01c72` (`b13119`).

---

## Final Track O Profile Validation Matrix (`76d7745`, `DB33-Blend50-Fused` + `IQ4_NL-Fused` MTP)

| Profile | Key Settings | Decode Throughput | Prefill / Reuse | Quality / Retention | Peak VRAM | Host RSS | Swap / Graph Fails |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| **`speed-64k`** *(default)* | `1×64K`, `q8_0`, `warm=0,47,2,1`, `admax=1[2..6]+q4_0`, `cache-ram=3072` | **90.62 avg / 105.23 peak** (greedy coding), **90.20 avg / 110.11 peak** (`t=0.6`), **93.93 / 86.62 / 87.60** (`256g`), **92.62 / 87.82 / 85.46** (`512g` `d4`) | `1,344 / 1,644 / 1,347 t/s` | **6/6 prod PASS** (peak **`86.90 t/s`**) | **32,166.9 MiB** | **33.68 GiB** | `0` / `0` |
| **`dual-2x64k`** | `2×64K`, `q8_0`, `warm=0,47,22:100`, `dmax=3`, `spread`, `dwin=4096` | **`117.33 t/s`** combined 2-slot (`55.27 + 62.06`) | `1,316 t/s` @ 33K; **`83.47 t/s`** parked reuse | **`99.99%`** 33K retention | **32,231.2 MiB** | **33.45 GiB** | `0` / `0` |
| **`quad-4x32k`** *(NEW)* | `4×32K`, `q8_0`, `dmax=2+q4_0`, `spread`, `dwin=4096` | **`154.97 t/s`** (1K conc., **2.03×** vs O0 `76.23`), **`129.86 t/s`** (4K conc., `37.5 t/s` steady/slot) | `1,439 t/s` @ 25K; `68.43 t/s` parked reuse | **`99.98%`** 25K retention | **31,591.5 MiB** | **34.12 GiB** | `0` / `0` |
| **`dual-2x128k`** *(NEW)* | `2×128K`, `q4_0`, `dmax=3+q4_0`, `spread`, `dwin=4096`, `ub=1024, ubd=64` | **`105.43 t/s`** combined 2-slot (`51.06 + 54.37`) | `1,003 t/s` @ 101K; **`73.38 t/s`** @ 101K reuse | **`100.0%`** 101K retention (`100,981` cached) | **31,605.1 MiB** | **33.65 GiB** | `0` / `0` |
| **`ctx-160k`** | `1×160K`, `q8_0`, `dmax=4+q4_0`, `dwin=4096`, `ub=1024, ubd=64` | **`96.63 / 87.28 / 85.06 / 81.58 t/s`** @ `1K / 8K / 47K / 157K` (`+5.85 t/s` @ 157K) | `1,326 / 1,375 / 1,220 / 838.5 t/s` | Full 3-slot ZC (`19,855/19,855`) | **31,526.4 MiB** | **33.35 GiB** | `0` / `0` |
| **`ctx-256k`** | `1×256K`, `q4_0`, `dmax=3+q4_0`, `dwin=4096`, `ub=1024, ubd=64` | **`70.46 t/s`** @ `216K` (**`38.75 ms/c`**, `-13.0%` cycle time vs `44.51 ms/c`) | `719.0 t/s` @ 216K; `681.1 t/s` @ 233K | **6/6 prod PASS** (peak `73.79`), **`233K` needle PASS** | **32,108.3 MiB** *(233K)* / **32,066.7 MiB** *(216K)* | **33.34 GiB** | `0` / `0` |

---

## Verification & Deployment Gates

1. **Unit Tests (`76d7745`):**
   - `test-moe-cache-ops`: **14/14 PASS** (`ROCm0`)
   - `test-backend-ops -b ROCm0 -o MUL_MAT -p "type_a=(q6_K|f32)"`: **397/397 PASS**
   - `test-backend-ops -b ROCm0 -o TOP_K`: **100% PASS**
   - `test-backend-ops -b ROCm0 -o LIGHTNING_INDEXER`: **100% PASS**
   - `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT`: **4,516/4,516 PASS**
   - `test-backend-ops -b CPU -o MUL_MAT_ID -p "type_a=(q2_K|iq3_xxs|iq2_s|iq4_nl)"`: **36/36 PASS**

2. **Full 3-Gate Bit-Exact Parity (`./tools/verify_strata_disiri.sh`, `HEAD=76d7745`):**
   - Gate 1 (`reg_control_d_n3`): **PASS** — `pp=829.5/1304.1 t/s | tg=75.01/82.38 t/s | RSS=33.64 GiB | sha=8d317a45e9a3dc94/ee74d132da05bfc0`
   - Gate 2 (`reg_control_p_n3`): **PASS** — `pp=843.5/1445.1 t/s | tg=71.67/75.67 t/s | RSS=34.95 GiB | sha=4c7b066d18d2bcac/f89727d27fbd9e72`
   - Gate 3 (`reg_db33_blend50_rocm_host_n3`): **PASS** — `pp=1336.9/1613.3 t/s | tg=81.05/79.14 t/s | RSS=33.27 GiB | sha=96602c52ea0bdc2e/ed16f9891ef8a678 | zc=570`

3. **Live Authenticated Systemd Smoke Test (`strata-disiri-llama.service`, `PROFILE=speed-64k`):**
   - Ready at `30s`, authenticated `/v1/chat/completions` returned exact `TRACK_O_SMOKE_OK` (`83.3 t/s`), live VRAM **`31,985.7 MiB`** (`< 32,300 MiB`), live RSS **`30.53 GiB`** (`<= 37.0 GiB`).
   - Service stopped cleanly post-smoke: `strata-disiri-llama.service = inactive`, legacy `disiri-llama-server.service = inactive` (untouched), `0` lingering `llama-*` processes, `89 GiB` free on `/`.
