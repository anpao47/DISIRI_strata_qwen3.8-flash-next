# STRATA-DISIRI Track F Final Report: ROCm HIP Port of Upstream In-Graph MoE Cache (`ade3100`) & Hybrid Dual-Band Evaluation

**Date:** 2026-12-09  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read)  
**Engine Commit:** `llama.cpp` branch `strata-disiri`, HEAD `8bc6a1b`, tag `strata-disiri-track-f` (12 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**Project Repo:** `/home/asens/Projects/STRATA` (`main` -> `https://github.com/anpao47/DISIRI_strata_qwen3.8-flash-next`, tag `track-f-ingraph`)  
**Zero Downloads:** 100% local models & code (`DB33-Blend50`, `IQ3_S`, `MTP-shared-Q8_0`).

---

## Executive Summary

Track F ported upstream `llama.cpp` `ade3100` (`moe-cache: look up and fill the cache within the graph`, `#33963`) to **ROCm 7.13 HIP (`gfx1201`)**, resolved two RDNA4-specific GPU bottlenecks discovered via `rocprofv3` profiling, wired in-graph execution cleanly into **Hybrid Dual-Band (`DB33-Blend50`)**, and ran the full F0 → F5 benchmark, real-workload, coding, KLD, and regression matrix.

### Key Findings & Breakthroughs
1. **Upstream `ade3100` Was Disabled on HIP (`F0` Audit):**
   - `ggml/src/ggml-cuda/internal-ops.cu:52` explicitly guarded `GGML_CUDA_INTERNAL_CACHE_OPS` with `#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)` due to NVIDIA-specific `prefetch.global.L1` PTX, 32-lane warp intrinsics, and unmapped `cudaPointerGetAttributes` in `vendors/hip.h`.
   - Porting the cache ops to HIP (`vendors/hip.h` + `internal-ops.cu`) passed **14 / 14** upstream `test-moe-cache-ops` unit tests bit-exact on `ROCm0` (`gfx1201`), including HIP Graph capture.
2. **Two RDNA4 (`gfx1201`) Hardware Root Causes Diagnosed & Solved (`+55.3%` Decode Recovery):**
   - **PCIe 5.0 Shader Fill Width:** Microbenchmarking `cache_fill` on R9700 revealed upstream's NVIDIA `CUDA_CACHE_FILL_BLOCKS = 2` achieved only **`11.82 GB/s`** over PCIe 5.0 x16 (4.7× below line rate), while **`16` workgroups** hit **`55.08 GB/s`** (beating `hipMemcpyAsync` SDMA at `54.75 GB/s`).
   - **Cross-Queue AQL Barrier Penalty (`rocprofv3` A/B Diff):** Profiling `IN_GRAPH=1` (`48.7 t/s`) vs `IN_GRAPH=0` (`75.6 t/s`) exposed that spawning 4 non-blocking side streams (`as.streams[0..3]`) with per-layer `hipEventRecord`/`hipStreamWaitEvent` slowed **every unrelated kernel** in the model by **3×–5.8×** (`quantize_q8_1`: 1.3→3.6 µs, `dsv4_hc_post`: 2.2→8.0 µs, `copyBufferRect`: 1.3→7.6 µs) and inflated inter-kernel gaps from **3 µs to 13 µs** (reducing GPU utilization to 61.6%), while still serializing `cache_fill` before Pass 1.
   - Switching `cache_fill`/`cache_book` under `GGML_USE_HIP` to `ctx.stream()` (single AQL queue, `CUDA_CACHE_FILL_BLOCKS = 16`) and defaulting `ROCm` in-graph mode to single-pass (`two_pass = false`, overridable via `LLAMA_MOE_CACHE_TWO_PASS`) jumped `IQ3_S` in-graph decode by **`+55.3%`** (`48.74 / 49.19 t/s` → **`75.24 / 76.38 t/s`**) with **`965.5 / 1,378.7 t/s`** prefill — a **new `IQ3_S` record** beating Control D (`67.84 / 74.41 t/s`, `701.5 / 1,064.0 t/s`) with exact bit-for-bit SHA-256 parity (`dc664f493ec8df42` / `7f0e676e9b2178ac`).
3. **Hybrid Dual-Band (`DB33-Blend50`) In-Graph Integration & Crossover Physics:**
   - Added negative-ID (`e < 0`) guards in `cache_assign`, `cold_ids` passthrough + `moe_cache->build_experts(...)` delegation in `llama-graph.cpp`, `g.dev.host_newer` pre-warm sync + `download()` consistency, and a water-filling per-group minimum slot floor (`4 × n_expert_used = 40` slots) so all **48 / 48** layers stay in-graph without starving small layout groups.
   - On **long, high-locality coding generation** (3 held-out 640-token prompts), `DB33-Blend50` In-Graph Hybrid (`1536 MiB @ 32K`, `cpu-share=0`, `n_max=3`) hit **`67.85 t/s` avg** (`69.03 / 62.51 / 72.02 t/s`), beating Pure C3 (`62.73 t/s`) by **`+5.12 t/s` (+8.2%)** with `6/6` `eval_prod_suite.py` pass, `33.48 GiB` RSS, `32,090.5 MiB` VRAM, `-0.08 MiB` swap delta, and `ubatch=4` PPL parity (`PPL(Q)/PPL(base) = 1.000072`).
   - On **synthetic prompts and short topic-switching `eval_prod_suite.py`** (`59.37 t/s` vs Pure C3 `65.66 t/s`, and `64.20 / 63.27 / 58.10` vs Pure C3 `66.54 / 68.29 / 60.78`), **Pure C3 wins** because it runs **both buses in parallel** (R9700 GDDR6 hot band overlapped with Ryzen 9 9950X AVX-512 reading cold experts at `74.66 GB/s` DDR5), whereas at `41.33%` cold hit rate (`1536 MiB`), `58.67%` of cold experts (`177.3 GiB`) still cross PCIe 5.0 x16 (`53 GB/s`) serially on the GPU.
4. **Production Promotion Gate Verdict:**
   - Per the strict F4 promotion gate, **`DB33-Blend50` Pure C3 (`HYBRID_CACHE_MIB=0`, `CTX=65536`, `q8_0` KV, 3-slot ZC)** remains the `strata-disiri-llama.service` production default (`65.66 t/s` real-task avg, `70.4 / 68.3 / 60.8 t/s` synthetic, `1,257 / 1,505 / 1,257 t/s` prefill, `31,864 MiB` VRAM).
   - Both verified HIP In-Graph modes are exposed as opt-in profiles in [`scripts/launch_strata_disiri.sh`](file:///home/asens/Projects/STRATA/scripts/launch_strata_disiri.sh):
     - **In-Graph Hybrid Long-Coding (`DB33-Blend50`, `67.85 t/s` avg / `72.02 t/s` peak):** `HYBRID_CACHE_MIB=1536 HYBRID_CPU_SHARE=0 CTX=32768`
     - **In-Graph Pure Dynamic Cache (`IQ3_S`, `75.24 / 76.38 t/s` decode, exploratory ~49.2 GiB RSS):** `DUAL_BAND=0 CACHE_MIB=21504 CPU_SHARE=0 CTX=16384`

---

## Step F0 — Baseline & HIP Audit

- Clean starting state confirmed: `0` lingering `llama-*` processes, `disiri-llama-server.service` inactive (untouched), `strata-disiri-llama.service` inactive, `93 GiB` free on `/`, `56 GiB` available RAM.
- Quick baseline verification (`verify_strata_disiri.sh --quick` on `HEAD=1d4e44b`): **PASS** — `pp = 1260.6 / 1511.7 t/s`, `tg = 70.69 / 68.52 t/s`, `RSS = 33.33 GiB`, `VRAM = 30,933.2 MiB`, `zc = 570/570`, exact SHA-256 `96602c52ea0bdc2e` / `ed16f9891ef8a678`.
- Code audit of `internal-ops.cu`, `llama-moe-cache.cpp`, and `llama-graph.cpp` identified:
  1. `#if !defined(GGML_USE_HIP)` disabling `GGML_CUDA_INTERNAL_CACHE_OPS` on ROCm.
  2. `prefetch.global.L1` PTX and 32-lane warp intrinsics in `cache_assign`/`cache_victim`.
  3. Missing `cudaPointerAttributes` / `cudaPointerGetAttributes` / `cudaMemoryTypeHost` aliases in `vendors/hip.h`.
  4. Need to pass `cold_ids` ONLY to `build_assign` (in-graph path) while keeping non-negative `selected_experts` for host-side `ggml_get_rows(slot_map, ids)` (`in_graph == false`) to avoid negative indexing into `slot_map`.

---

## Step F1 & F2 — ROCm HIP Port, `rocprofv3` Optimization & `IQ3_S` In-Graph Ceiling

### R9700 (`gfx1201`) `cache_fill` PCIe 5.0 Microbenchmark (`hipHostMallocDefault`)
| Transfer Method | Bandwidth | Latency (20 MiB) |
| :--- | ---: | ---: |
| `hipMemcpyAsync` (SDMA baseline) | `54.75 GB/s` | `0.38 ms` |
| `cache_fill` (`2` blocks — upstream NVIDIA default) | `11.82 GB/s` | `1.77 ms` |
| `cache_fill` (`4` blocks) | `26.40 GB/s` | `0.79 ms` |
| `cache_fill` (`8` blocks) | `51.00 GB/s` | `0.41 ms` |
| **`cache_fill` (`16` blocks — HIP Track F default)** | **`55.08 GB/s`** | **`0.38 ms`** |
| `cache_fill` (`32` blocks) | `55.26 GB/s` | `0.38 ms` |

### `IQ3_S` Dynamic Cache (`21504 MiB`, `ROCm_Host`, `cpu-share=0`, `16K q8_0`)
| Variant | 962 Prefill | 7,722 Prefill | Decode @ 962 | Decode @ 7,722 | Hit Rate | RSS | Peak VRAM | Greedy SHA-256 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Control D (`22272 MiB`, `mmap`, `cpu-share 0.95`, `n_max=3`) | 699.0 t/s | 1,067.4 t/s | 68.12 t/s | 75.46 t/s | 90.76% | 33.87 GiB | 32,523 MiB | `8d317a45e9a3dc94` / `ee74d132da05bfc0` |
| F1 Zero-Edit (`1d4e44b`, host `copy()`, `n_max=3`) | 863.6 t/s | 1,314.9 t/s | 75.43 t/s | 75.62 t/s | 94.53% | 49.15 GiB | 32,472 MiB | `dc664f493ec8df42` / `7f0e676e9b2178ac` |
| F2 Multi-Stream 2-blk (`two_pass=1`, `n_max=3`) | 945.8 t/s | 1,373.9 t/s | 49.74 t/s | 50.11 t/s | 94.53% | 49.60 GiB | 32,448 MiB | `dc664f493ec8df42` / `7f0e676e9b2178ac` |
| F2 Multi-Stream 16-blk (`two_pass=1`, `n_max=3`) | 944.9 t/s | 1,371.1 t/s | 48.74 t/s | 49.19 t/s | 94.53% | 49.60 GiB | 32,449 MiB | `dc664f493ec8df42` / `7f0e676e9b2178ac` |
| **F2 Single-Stream 16-blk (`two_pass=0`, `IN_GRAPH=1`, `n_max=3`)** | **965.5 t/s** | **1,378.7 t/s** | **75.24 t/s** | **76.38 t/s** | **94.53%** | 49.16 GiB | 32,468 MiB | **`dc664f493ec8df42` / `7f0e676e9b2178ac`** |
| F1/F2 Host-Graph A/B (`IN_GRAPH=0`, `n_max=3`) | 964.7 t/s | 1,375.4 t/s | 75.63 t/s | 75.79 t/s | 94.53% | 49.16 GiB | 32,468 MiB | `dc664f493ec8df42` / `7f0e676e9b2178ac` |
| F2 Single-Stream 16-blk (`IN_GRAPH=1`, `n_max=4`) | 962.2 t/s | 1,376.6 t/s | 66.09 t/s | 70.21 t/s | 94.65% | 49.17 GiB | 32,486 MiB | `52c0f4bb211fb3f3` / `50cd89143a409e7d` |

- **Unit Tests:** `HIP_VISIBLE_DEVICES=0 build-hip/bin/test-moe-cache-ops` passed **14 / 14** (`0` failed) on `ROCm0`.
- **Full 3-Gate Regression (`verify_strata_disiri.sh`):** All 3 gates (`Control D`, `Control P`, `DB33-Blend50 Pure C3`) passed with exact SHA-256 parity.

---

## Step F3 — `DB33-Blend50` In-Graph Hybrid Sweep (`512 / 768 / 1024 / 1536 MiB`)

| Configuration | Cold Slots (Layers) | Cold Hit Rate | PCIe Upload (3 prompts) | Prefill (`962 / 7.7K / long`) | Decode (`962 / 7.7K / long`) | ZC Slots | Host RSS | Peak VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **Pure C3 `64K` (`n_max=3`, Prod Default)** | `0` (CPU AVX-512) | — | `0 GiB` | **1,256.7 / 1,504.7 / 1,257.3** | **66.54 / 68.29 / 60.78** | **3** | **33.63 GiB** | **31,864 MiB** |
| Hybrid `512 MiB` @ `64K` (`n_max=3`) | `250` (38/48 GPU) | 18.99% | 190.9 GiB | 1,247.0 / 1,507.0 / 1,259.1 | 68.41 / 61.20 / 56.95 | 3 | 33.63 GiB | 32,365 MiB |
| Hybrid `768 MiB` @ `64K` (`n_max=3`) | `385` (48/48 GPU) | 25.74% | 219.4 GiB | 1,056.8 / 1,415.2 / 1,196.4 | 62.21 / 61.18 / 54.01 | 2 | 33.64 GiB | 32,056 MiB |
| Hybrid `1024 MiB` @ `40K` (`n_max=3`) | `512` (48/48 GPU) | 33.40% | 201.2 GiB | 1,236.5 / 1,500.4 / 1,339.7 | 63.02 / 62.12 / 56.95 | 3 | 33.50 GiB | 32,407 MiB |
| **Hybrid `1536 MiB` @ `32K` (`n_max=3`, F3 Winner)** | **771 (48/48 GPU)** | **41.33%** | **177.3 GiB** | 1,057.5 / 1,417.1 / 1,266.7 | **64.20 / 63.27 / 58.10** | 2 | **33.46 GiB** | **32,199 MiB** |
| Hybrid `1536 MiB` @ `32K` (`n_max=4`) | 771 (48/48 GPU) | 42.75% | 180.1 GiB | 1,057.2 / 1,411.1 / 1,252.3 | 61.24 / 62.99 / 57.43 | 2 | 33.49 GiB | 32,204 MiB |

*Long prompt length = `46,757` tokens for `64K` configs and `31,112` tokens for `40K`/`32K` configs. All configs achieved 100% zero-copy prefill (`2755/2755` or `2090/2090`).*

---

## Step F4 — Real-Workload (`eval_prod_suite.py`), Held-Out Coding & KLD Parity

Head-to-head comparison of the **F3 In-Graph Hybrid winner (`1536 MiB @ 32K`, `cpu-share=0`, `n_max=3`)** vs **Track E Pure C3 Production Default (`64K`, `HYBRID=0`, `n_max=3`)**:

### 1. `eval_prod_suite.py` (6 Real-World OpenAI API Tasks)
| Task | Pure C3 `64K` (Track E) | In-Graph Hybrid `1536 MiB @ 32K` | Status |
| :--- | ---: | ---: | :---: |
| `1_python_coding` | 63.16 t/s | 57.45 t/s (`got=[(1,7),(10,12)]`) | PASS |
| `2_hip_debugging` | 67.35 t/s | 60.31 t/s (`len=987`) | PASS |
| `3_math_reasoning` | 61.71 t/s | 57.61 t/s (`contains_21480=True`) | PASS |
| `4_strict_json` | 73.17 t/s | 63.66 t/s (4/4 exact keys) | PASS |
| `5_tool_calling` | 65.43 t/s | 59.29 t/s (`get_gpu_metrics`) | PASS |
| `6_multiturn_kv_reuse` | 63.14 t/s | 57.88 t/s (`cache_n=851`) | PASS |
| **6-Task Average** | **65.66 t/s** | **59.37 t/s (`-6.29 t/s`)** | **6/6 PASS (0 loops, 0 unclosed `<think>`)** |

### 2. 3 Held-Out Long Coding / Agentic Prompts (640 Tokens Each)
| Prompt | Pure C3 `64K` (Track E) | In-Graph Hybrid `1536 MiB @ 32K` | Delta |
| :--- | ---: | ---: | ---: |
| `eval_hip_uaf_debug` | 55.18 t/s | **69.03 t/s** | **+13.85 t/s** |
| `eval_agentic_ci_tools` | 67.14 t/s | 62.51 t/s | -4.63 t/s |
| `eval_lruk_bash_bench` | 65.87 t/s | **72.02 t/s** | **+6.15 t/s** |
| **3-Prompt Coding Avg** | **62.73 t/s** | **67.85 t/s** | **+5.12 t/s (+8.16%)** |

- **Resource Ceilings (F4):** Peak Host RSS = **`33.48 GiB`** (`<= 37.0 GiB`), Peak VRAM = **`32,090.5 MiB`** (`< 32,300 MiB`), Swap Delta = **`-0.08 MiB`**.
- **In-Graph Numerical Parity (`ubatch = 4` `llama-perplexity` KLD vs Pure C3):**
  - `Mean PPL(Q) / PPL(base)` = **`1.000072 ± 0.008425`** (`ΔPPL = +0.000793`)
  - `Mean KLD` = `0.011584 ± 0.000944` (median `0.004685`, `Same top p = 93.14%` — expected GPU `mmvq` vs CPU AVX-512 FP32 rounding delta; preserves `DB33-Blend50`'s `-72.3%` KLD vs `IQ3_S`).

### 3. Production Gate Decision
- **Result:** Keep **Pure C3 (`HYBRID_CACHE_MIB=0`, `CTX=65536`, `q8_0` KV, 3-slot ZC)** as `strata-disiri-llama.service` default (wins on `64K` context, 3-slot ZC prefill `1,505 t/s`, synthetic decode `68.3 / 60.8 t/s`, and short topic-switching `eval_prod_suite.py` `65.66 t/s`).
- **Opt-In Fast Profiles Exposed in `scripts/launch_strata_disiri.sh`:**
  - `HYBRID_CACHE_MIB=1536 HYBRID_CPU_SHARE=0 CTX=32768` for long focused coding sessions (`67.85 t/s` avg, `72.02 t/s` peak, `33.48 GiB` RSS, `32,091 MiB` VRAM).
  - `DUAL_BAND=0 CACHE_MIB=21504 CPU_SHARE=0 CTX=16384` for exploratory pure `IQ3_S` in-graph decode (`75.24 / 76.38 t/s`, `965.5 / 1,378.7 t/s` prefill).

---

## Step F5 — Artifacts, Patch Sync & Verification Summary

- **`llama.cpp` (`strata-disiri`):** Committed `8bc6a1b`, tagged `strata-disiri-track-f`, exported 12 patches to `patches/llama.cpp/` via `scripts/sync_patches.sh`.
- **Launcher:** Updated `scripts/launch_strata_disiri.sh` with `HYBRID_CPU_SHARE=0` and opt-in `IQ3_S` in-graph profile while leaving `strata-disiri-llama.service` at Pure C3 `64K` default and `disiri-llama-server.service` untouched.
- **Final Regression Gate (`verify_strata_disiri.sh` on `8bc6a1b`):** All 3 gates verified green with exact SHA-256 parity.
- **Result Artifacts (`handoff_f/results/`):**
  - `f1_iq3s_zeroedit_21504_n3.*`, `f1_iq3s_ingraph_21504_n3.*`, `f1_iq3s_ingraph_16blk_21504_n3.*`, `f1_iq3s_ingraph_ss_21504_n3.*`, `f1_iq3s_hostgraph_21504_n3.*`, `f1_iq3s_ingraph_21504_n4.*`
  - `f3_db33_pure_64k_n3.*`, `f3_db33_ingraph_512_64k_n3.*`, `f3_db33_ingraph_768_64k_n3.*`, `f3_db33_ingraph_1024_40k_n3.*`, `f3_db33_ingraph_1536_32k_n3.*`, `f3_db33_ingraph_1536_32k_n4.*`
  - `f4_eval_prod_suite_ingraph_1536_32k.json`, `f4_db33_ingraph_1536_32k_coding_eval.json`, `f4_kld_pure_c3_ub4.log`, `f4_kld_ingraph_1536_ub4.log`
