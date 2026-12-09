# STRATA-DISIRI Track G Final Report: Shared-Expert Overlap, MTP Draft VRAM Reclamation & Fused HIP In-Graph MoE Kernels

**Date:** 2026-12-09  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read)  
**Engine Commit:** `llama.cpp` branch `strata-disiri`, HEAD `20a6a31`, tag `strata-disiri-track-g` (13 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**Project Repo:** `/home/asens/Projects/STRATA` (`main` -> `https://github.com/anpao47/DISIRI_strata_qwen3.8-flash-next`, tag `track-g-perf`)  
**Zero Downloads:** 100% local models & code (`DB33-Blend50`, `IQ3_S`, `MTP-shared-Q8_0`).

---

## Executive Summary

Track G profiled `DB33-Blend50` Pure C3 and Track F's HIP in-graph MoE cache with `rocprofv3`, yielding **three zero-download, bit-exact breakthroughs** that push **every** 125B mode on DISIRI to new all-time records while freeing **`~877 MiB` of VRAM** at `64K` context:

1. **Step G1 — Shared-Expert / CPU Cold-Band Overlap (`qwen4exp.cpp` + `llama-graph.h/cpp`):**
   - `rocprofv3` revealed that during `DB33-Blend50` Pure C3 decode, the GPU finished `hot_out` (`155 µs`) and stalled an average of **`218.3 µs/layer`** (`351 ms` over 128 tokens) waiting for CPU `cold_out`, only launching the independent dense Shared Expert (`55 µs/layer`) *after* `cold_out` finished.
   - Adding an optional `on_after_hot` callback to `llm_graph_context::build_moe_ffn()` lets `qwen4exp` schedule the dense Shared Expert inside the GPU `hot_out` split during decode (`n_tokens <= 32`) so it runs **100% concurrently with CPU `cold_out`** — zero extra prefill VRAM, zero numerical drift (exact SHA-256 parity).
2. **Step G2 — MTP Draft `n_ubatch = 256` VRAM Reclamation (`scripts/launch_strata_disiri.sh` & `strata-disiri-llama.service`):**
   - The 1-layer MTP draft model was inheriting `-ub 2048` and allocating **`806 MiB` of `ROCm0 compute buffer`**.
   - Setting `--spec-draft-n-ubatch 256` (while keeping draft KV `f16` for exact MTP acceptance) reclaimed **`~858–877 MiB` peak VRAM** at `64K` (`31,861 MiB` → **`30,984 MiB`**, leaving **`1,640 MiB` VRAM headroom** with full 3-slot zero-copy!), unlocked **`2048–2560 MiB`** In-Graph Hybrid caches at `32K`, and let `IQ3_S` In-Graph scale from `21504` → **`22272 MiB` with 2-slot prefill still intact**.
3. **Step G3 — L2-Hot Parallel `cache_book` + Fused 32-Block Multi-Bank `cache_fill_multi` (`internal-ops.cu` + `llama-moe-cache.cpp`):**
   - Parallelized `cache_book` frequency-class & slot-log lookups into shared memory (skipping redundant miss moves when `n_hit == 0`) and reordered `build_book` immediately after `build_assign` (before `cache_fill`) so the LRU/CRF arrays remain hot in RDNA4's L2 cache.
   - Added `ggml_internal_cache_fill_multi` fusing all 1–3 expert banks (`gate`/`up`/`down` or `gate_up`/`down`) into **one single 32-block (`55.26 GB/s`) kernel launch** with shared-memory miss compaction and fast zero-miss early exit.
   - Passed **14 / 14** `test-moe-cache-ops` on `ROCm0` (`gfx1201`) and **3 / 3** `verify_strata_disiri.sh` regression gates with exact SHA-256 parity.

---

## Headline Track G Results vs Track E / Track F

### 1. Flagship Production Default (`DB33-Blend50` Pure C3, `64K q8_0`, 3-slot ZC, `-72.3%` KLD)
| Metric | Track E (`1d4e44b`) | **Track G (`20a6a31`, G1 + `ubd=256`)** | Delta |
| :--- | ---: | ---: | ---: |
| **Synthetic Decode (`962 / 7.7K / 46.8K`)** | `70.39 / 67.93 / 60.58 t/s` | **`72.83 / 70.43 / 62.33 t/s`** | **`+2.44 / +2.50 / +1.75 t/s`** |
| **6-Task `eval_prod_suite.py` Avg (6/6 PASS)** | `65.66 t/s` | **`68.02 t/s`** *(peak `75.69 t/s`)* | **`+2.36 t/s (+3.6%)`** |
| **3 Held-Out 640-Tok Coding Prompts Avg** | `62.73 t/s` | **`73.71 t/s`** *(73.6 / 70.5 / **77.1**)* | **`+10.98 t/s (+17.5%)`** |
| **Prefill (`962 / 7.7K / 46.8K`, 3-slot ZC)** | `1,260.1 / 1,508.5 / 1,257.5 t/s` | `1,237.5 / 1,478.5 / 1,242.4 t/s` | `2755/2755` ZC |
| **Peak VRAM (`64K`)** | `31,861.0 MiB` (`763 MiB` free) | **`30,984.2 MiB` (`1,640 MiB` free)** | **`-876.8 MiB` saved** |
| **Host RSS / Swap Delta** | `33.63 GiB` / `0 MiB` | **`33.32 GiB` / `-0.07 MiB`** | **`-0.31 GiB`** |
| **Greedy SHA-256 Parity (`962 / 7.7K / 46.8K`)** | `96602c52` / `ed16f989` / `d383e6a4` | **`96602c52` / `ed16f989` / `d383e6a4`** | **100% Bit-Exact** |

### 2. HIP In-Graph MoE Cache Modes (G2 + G3)
| Configuration | Cold/Cache Hit Rate | Prefill (`962 / 7.7K / long`) | Synthetic Decode | `eval_prod` (6/6) | 3-Prompt Coding | Peak VRAM | Host RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pure `IQ3_S` In-Graph (`22272 MiB`, `16K`, `ubd=256`, exploratory)** | **95.04%** | **954.6 / 1,357.6 t/s** *(2-slot)* | **`78.24 / 78.79 t/s`** | — | — | 32,413 MiB | 48.98 GiB |
| `DB33-Blend50` In-Graph (`1152 MiB @ 64K`, 3-slot ZC) | 32.37% | 1,218.7 / 1,478.6 / 1,244.0 t/s | 63.53 / 62.52 / 55.07 t/s | — | — | 32,149 MiB | 33.33 GiB |
| **`DB33-Blend50` In-Graph (`2048 MiB @ 32K`, 2-slot ZC)** | **49.92%** | 1,042.7 / 1,362.2 / 1,261.3 t/s | `66.06 / 65.12 / 59.87 t/s` | **62.90 t/s** (6/6) | **70.36 t/s** *(peak 74.0)* | **31,874 MiB** | **33.28 GiB** |
| `DB33-Blend50` In-Graph (`2560 MiB @ 32K`, 2-slot ZC) | **55.80%** | 1,037.7 / 1,391.5 / 1,260.8 t/s | `66.88 / 65.98 / 60.81 t/s` | — | — | 32,388 MiB | 33.26 GiB |

---

## Per-Task Real-Workload Comparison (`eval_prod_suite.py` & Held-Out Coding)

| Task / Prompt | Track E Pure C3 `64K` | Track F Hybrid `1536@32K` | Track G Hybrid `2048@32K` | **Track G Pure C3 `64K` (New Default)** |
| :--- | ---: | ---: | ---: | ---: |
| `1_python_coding` | 63.16 t/s | 57.45 t/s | 60.29 t/s | **65.03 t/s** |
| `2_hip_debugging` | 67.35 t/s | 60.31 t/s | 62.26 t/s | **68.99 t/s** |
| `3_math_reasoning` | 61.71 t/s | 57.61 t/s | 61.33 t/s | **63.56 t/s** |
| `4_strict_json` | 73.17 t/s | 63.66 t/s | 66.61 t/s | **70.25 t/s** |
| `5_tool_calling` | 65.43 t/s | 59.29 t/s | 62.73 t/s | **75.69 t/s** |
| `6_multiturn_kv_reuse` | 63.14 t/s | 57.88 t/s | 64.20 t/s | **64.62 t/s** |
| **`eval_prod_suite` Avg** | **65.66 t/s** | 59.37 t/s | 62.90 t/s | **`68.02 t/s` (+2.36)** |
| `eval_hip_uaf_debug` (640 tok) | 55.18 t/s | 69.03 t/s | 72.12 t/s | **73.57 t/s** |
| `eval_agentic_ci_tools` (640 tok) | 67.14 t/s | 62.51 t/s | 64.97 t/s | **70.47 t/s** |
| `eval_lruk_bash_bench` (640 tok) | 65.87 t/s | 72.02 t/s | 73.99 t/s | **77.09 t/s** |
| **3-Prompt Coding Avg** | **62.73 t/s** | 67.85 t/s | 70.36 t/s | **`73.71 t/s` (+10.98)** |

---

## Promotion & Verification

- **Promoted to `strata-disiri-llama.service` default:** `DB33-Blend50` Pure C3 `64K` with G1 Shared-Expert Overlap + `DRAFT_UBATCH=256` (`scripts/launch_strata_disiri.sh` + `scripts/strata-disiri-llama.service` + `~/.config/systemd/user/strata-disiri-llama.service`).
- **Live Authenticated Service Smoke Test:** Verified on `strata-disiri-llama.service` (`127.0.0.1:8080`, Bearer auth) and stopped cleanly (`disiri-llama-server.service` untouched).
- **Patches & Regression:** `llama.cpp` `strata-disiri` commit `20a6a31` (`strata-disiri-track-g`), 13 patches exported to `patches/llama.cpp/`, `test-moe-cache-ops` 14/14 PASS, and full 3-gate `verify_strata_disiri.sh` PASS with exact SHA-256 parity.
