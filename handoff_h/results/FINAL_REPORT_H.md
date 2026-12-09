# STRATA-DISIRI Track H Final Report: Zen 5 AVX-512 Cold-Band MoE Kernels, Static Warm VRAM Analysis & Long-Context / `2×64K` Dual-Slot

**Date:** 2026-12-09  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read)  
**Engine Git (`llama.cpp`):** branch `strata-disiri`, HEAD `0bdc3de`, tag `strata-disiri-track-h` (15 commits over upstream `5e01c72` / `b13119`, exported to `patches/llama.cpp/`)  
**Project Git (`STRATA`):** branch `main`, tag `track-h-cpu-ctx`  
**Zero Downloads:** 100% local `DB33-Blend50`, `IQ3_S`, and `MTP-shared-Q8_0` GGUFs.

---

## Executive Summary

Track H delivered **two orthogonal wins on the exact same `DB33-Blend50` GGUF** without repacking, without losing bit-exact greedy SHA-256 determinism, and while staying comfortably inside DISIRI's `32,300 MiB` VRAM and `37.0 GiB` Host RSS ceilings:

1. **Part 1 — Bit-Exact Zen 5 AVX-512BW/VNNI/VBMI + Multi-Column (`ny=2..4`) Cold-Band MoE Kernels (`b60ffd9`):**
   - **Pre-implementation audit catch:** Inspecting all 48 layers of `DB33-Blend50` revealed that cold-band `MUL_MAT_ID` spans **five** quant types (`39× IQ4_NL` + `9× Q2_0` on `ffn_down_exps_cold`; `20× IQ2_S` + `17× IQ3_XXS` + `10× IQ3_S` + `1× IQ4_XS` on `ffn_gate_up_exps_cold`), not just `IQ3_S`.
   - Upgraded **all five** (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ4_NL`, `Q2_0`) to 512-bit Zen 5 AVX-512BW/VNNI/VBMI with multi-column (`ny = 2..4`) weight-unpack reuse in `ggml_compute_forward_mul_mat_id_one_chunk`, plus bit-exact AVX2 float accumulation order, static `chunk_size=64` for `nr1<=4`, parallel `-1` `dst` row zeroing, and inactive `src1` quantization skip.
   - **Raw CPU kernel speedups (`test-backend-ops perf`, 16c 9950X, 437/437 PASS):** `IQ2_S` **`3.26×`** (`708 GFLOPS → 2.30 TFLOPS` at `n=4`, `1.37×` at `n=1`), `IQ3_S` **`3.01×`** (`450 GFLOPS → 1.36 TFLOPS`), `IQ3_XXS` **`2.77×`** (`539 GFLOPS → 1.49 TFLOPS`), `IQ4_NL` **`1.26×`** at `n=1` (`1.10 → 1.38 TFLOPS`), `Q2_0` **`1.37×`** at `n=4` (`1.53 → 2.10 TFLOPS`).
   - **Zero-VRAM end-to-end production speedup (bit-exact golden SHA-256 across all 3 regression gates!):**
     - `1×64K` synthetic decode: **`72.83 / 70.43 / 62.33 → 73.83 / 71.38 / 62.67 t/s`** (`39.74 → 38.96 ms/step`, **-0.78 ms/step**), prefill **`1,245.8 / 1,491.2 / 1,246.3 t/s`** (3-slot ZC `2,755/2,755`).
     - Real-workload `eval_prod_suite.py` (6/6 PASS): **`68.02 → 69.02–69.31 t/s`** avg (**+1.00–1.29 t/s**), peak **`75.69 → 76.54–76.76 t/s`**.
     - 3 held-out 640-token coding prompts (`/completion`, exact Track G format): **`73.71 → 74.41 t/s`** (`eval_agentic_ci_tools` `70.47 → 72.56 t/s`, `eval_lruk_bash_bench` `77.09 → 78.33 t/s`).
   - **H2 Static Warm VRAM Slice (`0bdc3de`, `LLAMA_DUAL_BAND_STATIC_WARM_MIB`) — Profile-Proven Negative Default Finding:**
     - Cleanly implemented zero-repack static warm slicing (`k_warm = 8 / 10 / 13` for `768 / 1024 / 1280 MiB`, 3-slot ZC intact).
     - `GGML_SCHED_PROFILE=1` over 100 pure-decode verify graphs proved that **H1 already pushed CPU `cold_out` (`196 µs/layer`) below the GPU `hot_out + shexp` overlap budget (`~210 µs/layer`)**. Adding a separate GPU `warm_out` pass reduced `cpu_compute` (`196 → 184 µs/layer`) but added `+31 µs/layer` to GPU latency (`nonweight_copy` wait `447 → 478 µs/layer`), making net wall time `+0.54–1.85 ms/step` slower. Keeping `LLAMA_DUAL_BAND_STATIC_WARM_MIB=0` as default preserves bit-exact parity and frees all `1,640 MiB` VRAM headroom for Part 2.

2. **Part 2 — Selectable Long-Context (`1×96K`, `1×128K`) & Dual-Slot (`2×64K`) Profiles on the Same `DB33-Blend50` GGUF:**
   - **`PROFILE=speed-64k` (default):** `1×64K`, **3-slot ZC**, `30,995 MiB` peak VRAM, `33.48 GiB` RSS, **`73.83 / 71.38 / 62.67 t/s`** synth, **`69.02–69.31 t/s`** prod (6/6 PASS), **`74.41 t/s`** coding.
   - **`PROFILE=ctx-96k`:** `1×96K`, **3-slot ZC preserved** (`free_vram = 3,070 MiB`), `31,780 MiB` peak VRAM, `33.44 GiB` RSS, **`1,026.6 t/s` prefill & `47.89 t/s` decode at `93,692` tokens** (bit-exact SHA-256 up to 47K!).
   - **`PROFILE=ctx-128k`:** `1×128K`, **2-slot ZC** (`8,645/8,645` ZC), `32,076 MiB` peak VRAM, `33.52 GiB` RSS, **`884.2 t/s` prefill & `44.39 t/s` decode at `125,174` tokens** (`66.5%` MTP acceptance at 125K!).
   - **`PROFILE=dual-2x64k`:** `2×64K` dedicated slots (`-c 131072 -np 2 --no-kv-unified`, `q8_0` target KV + `f16` draft KV), **2-slot ZC**, `32,052 MiB` peak VRAM, `33.67–33.79 GiB` RSS, **6/6 PASS** on `eval_prod_suite.py` (`69.32 t/s` avg), **zero-eviction `42K–59K` parked-session retention** (`cache_n = 42,081 / 42,085`), and **`95.90 t/s` combined simultaneous 2-slot decode** (`43.91 + 51.99 t/s`, 61.6% / 64.6% MTP acceptance).

---

## Step H0 — Build Audit & Dual-CCD Ryzen 9 9950X Threading Sweep

- Verified `ggml/src/ggml-cpu/arch/x86/quants.c` and `ggml-cpu.c` compile with `-O3 -DNDEBUG -march=native -fopenmp`, enabling `__AVX512F__`, `__AVX512BW__`, `__AVX512VL__`, `__AVX512VNNI__`, `__AVX512VBMI__`, `__AVX512BF16__`.
- Threading & affinity sweep on `DB33-Blend50` `1×64K` (`512 / 4096` prompts, identical golden SHA-256 `96602c52ea0bdc2e / ed16f9891ef8a678`):

| Config | 962 pp (t/s) | 7,722 pp (t/s) | 962 tg (t/s) | 7,722 tg (t/s) | Peak VRAM (MiB) | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `-t 8`, `close` (single CCD) | 1,234.4 | 1,484.7 | 70.06 | 67.32 | 31,004.5 | Within 3.2% of 16c (DDR5 BW near saturation) |
| `-t 12`, `close` | 1,238.8 | 1,473.8 | 71.04 | 68.21 | 31,004.6 | — |
| **`-t 16`, `close` (default)** | **1,240.1** | **1,480.3** | **72.38** | **70.15** | **31,002.7** | **Optimal (1 thread / physical Zen 5 core)** |
| `-t 16`, `spread` | 1,239.8 | 1,483.1 | 72.47 | 70.16 | 31,002.0 | Tied within noise |
| `-t 16`, `close`, `ACTIVE` | 1,238.3 | 1,479.6 | 72.45 | 70.09 | 31,000.6 | Tied within noise |
| `-t 24`, `close` (SMT) | 1,217.1 | 1,479.5 | 53.50 | 52.84 | 31,001.4 | -26% regression from SMT contention |
| `-t 32`, `close` (SMT) | 1,225.6 | 1,470.9 | 50.62 | 48.94 | 31,000.9 | -30% regression from SMT contention |

---

## Step H1 — Zen 5 AVX-512BW/VNNI/VBMI + Multi-Column Cold-Band Kernels

### Cold-Band Quant Distribution in `DB33-Blend50` (48 layers)
- `ffn_down_exps_cold.weight` `(640, 2560, 341)`: **39 layers `IQ4_NL`**, **9 layers `Q2_0`**
- `ffn_gate_up_exps_cold.weight` `(2560, 1280, 341)`: **20 layers `IQ2_S`**, **17 layers `IQ3_XXS`**, **10 layers `IQ3_S`**, **1 layer `IQ4_XS`**

### Microbenchmark Speedup (`test-backend-ops perf -b CPU -o MUL_MAT`, `OMP_NUM_THREADS=16`, `m=4096, k=14336`)

| Quant Type | `n=1` Before | `n=1` After (H1) | `n=1` Gain | `n=4` Before | `n=4` After (H1) | `n=4` Gain |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `IQ2_S` (20L) | 169.86 µs (691 GFLOPS) | **124.05 µs (947 GFLOPS)** | **1.37×** | 663.94 µs (708 GFLOPS) | **203.97 µs (2.30 TFLOPS)** | **3.26×** |
| `IQ3_S` (10L) | 264.20 µs (445 GFLOPS) | 258.84 µs (454 GFLOPS) | 1.02× | 1,043.74 µs (450 GFLOPS) | **346.48 µs (1.36 TFLOPS)** | **3.01×** |
| `IQ3_XXS` (17L) | 225.89 µs (520 GFLOPS) | 217.63 µs (540 GFLOPS) | 1.04× | 871.47 µs (539 GFLOPS) | **314.55 µs (1.49 TFLOPS)** | **2.77×** |
| `IQ4_NL` (39L) | 106.82 µs (1.10 TFLOPS) | **84.82 µs (1.38 TFLOPS)** | **1.26×** | 218.68 µs (2.15 TFLOPS) | 218.15 µs (2.15 TFLOPS*) | *llamafile (`MUL_MAT_ID` uses `_multi`) |
| `Q2_0` (9L) | 75.58 µs (1.55 TFLOPS) | **71.13 µs (1.65 TFLOPS)** | **1.06×** | 306.50 µs (1.53 TFLOPS) | **224.14 µs (2.10 TFLOPS)** | **1.37×** |

- **Bit-exact accumulation order:** Folding 512-bit integer `sumi` lanes (`sumi_lo + sumi_hi`) into 256-bit `accumf` before FP32 conversion matches upstream AVX2 bit-for-bit across all 5 quants (`437/437` `test-backend-ops` PASS, exact golden SHA-256 across all 3 regression gates).
- **End-to-end `DB33-Blend50` `1×64K` (`h1_avx512_exact_64k`):** **`73.83 / 71.38 / 62.67 t/s`** decode (`38.96 / 40.75 / 48.34 ms/step`), **`1,245.8 / 1,491.2 / 1,246.3 t/s`** prefill, `31,000.2 MiB` peak VRAM, `33.32 GiB` RSS, exact golden SHA-256 (`96602c52ea0bdc2e` / `ed16f9891ef8a678` / `d383e6a4f092f2d0`).

---

## Step H2 — Zero-Repack Static Warm VRAM Slice (`LLAMA_DUAL_BAND_STATIC_WARM_MIB`)

| Warm Budget | `k_warm` / layer | Alloc VRAM | Post-init `free_vram` | ZC Prefill | Peak VRAM | 962 tg (`ms/st`) | 7,722 tg (`ms/st`) | 46,757 tg (`ms/st`) |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **`0 MiB` (H1 default)** | **0** | **0.0 MiB** | **3,842.0 MiB** | **3-slot ZC** | **31,000.2 MiB** | **73.83 (38.96)** | **71.38 (40.75)** | **62.67 (48.34)** |
| `768 MiB` | 8 | 749.6 MiB | 3,092.0 MiB | 3-slot ZC | 31,750.2 MiB | 70.57 (40.08) | 66.08 (41.43) | 62.43 (49.40) |
| `1024 MiB` | 10 | 937.0 MiB | 2,904.0 MiB | 3-slot ZC | 31,938.7 MiB | 77.18* (39.96) | 72.51* (41.29) | 61.84 (48.99) |
| `1280 MiB` | 13 | 1,218.0 MiB | 2,624.0 MiB | 3-slot ZC | 32,218.2 MiB | 72.02 (39.94) | 72.07 (41.55) | 63.36 (50.19) |

*\*Higher raw t/s at 1024 MiB came solely from a non-identical FP branch with higher MTP acceptance (`346/494` vs `334/528`); exact wall time per verify step (`ms/st`) was `+0.54 to +1.85 ms/st` slower at every warm size.*

### `GGML_SCHED_PROFILE=1` Root-Cause Proof (`delta(graphs=150 - graphs=50)`, 100 pure-decode verify graphs)

| Metric (100 decode steps / 4,800 layers) | `warm=0` (H1) | `warm=1024` (`k=10`) | Per-Layer Delta |
| :--- | ---: | ---: | ---: |
| `cpu_compute` (`cold_out` on 16c 9950X) | `939.2 ms` (`196 µs/L`) | `885.4 ms` (`184 µs/L`) | **`-12 µs/L`** |
| `nonweight_copy` (GPU split wait) | `2,146.5 ms` (`447 µs/L`) | `2,294.1 ms` (`478 µs/L`) | **`+31 µs/L`** |
| Net wall time (100 verify steps) | **`3,873.0 ms` (`38.73 ms/st`)** | `3,964.5 ms` (`39.65 ms/st`) | **`+19 µs/L` (+0.92 ms/st slower)** |

**Conclusion:** Because H1 already brought CPU `cold_out` (`196 µs/layer`) under the GPU `hot_out + shexp` overlap window (`~210 µs/layer`), launching a separate GPU `warm_out` pass adds fixed GPU launch/quant overhead to the critical path while saving time on an already-hidden CPU split. The feature stays cleanly available as an opt-in env knob (`LLAMA_DUAL_BAND_STATIC_WARM_MIB`, default `0`).

---

## Step H3 — Extended Context (`1×96K`, `1×128K`) & Dual-Slot (`2×64K`) Matrix

### Single-Slot & Dual-Slot Context Matrix (`DB33-Blend50`, `ubd=256`, H1 active)

| Profile / Run | Context / Slots | Draft KV | Prefill ZC | Post-init `free_vram` | Peak VRAM | Peak RSS | Prefill t/s (`962 / 7.7K / 46.8K / Max`) | Decode t/s (`962 / 7.7K / 46.8K / Max`) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :--- | :--- |
| **`speed-64k`** | `1×64K` (`-c 65536 -np 1`) | `f16` | **3-slot ZC** | `3,842 MiB` | **`31,000 MiB`** | **`33.32 GiB`** | `1,246 / 1,491 / 1,246 / —` | **`73.83 / 71.38 / 62.67 / —`** |
| **`ctx-96k`** | `1×96K` (`-c 98304 -np 1`) | `f16` | **3-slot ZC** | `3,070 MiB` | **`31,780 MiB`** | **`33.44 GiB`** | `1,242 / 1,481 / 1,243 / 1,027 (@94K)` | **`73.63 / 71.32 / 62.67 / 47.89 (@94K)`** |
| **`ctx-128k`** | `1×128K` (`-c 131072 -np 1`) | `f16` | **2-slot ZC** | `2,278 MiB` | **`32,076 MiB`** | **`33.52 GiB`** | `1,056 / 1,398 / 1,192 / 884 (@125K)` | **`73.26 / 71.28 / 62.51 / 44.39 (@125K)`** |
| **`dual-2x64k` (Config A, winner)** | `2×64K` (`-c 131072 -np 2 --no-kv-unified`) | **`f16`** | **2-slot ZC** | `2,222 MiB` | **`32,072 MiB`** | **`33.66 GiB`** | `1,055 / 1,340 / 1,189 / —` | **`73.58 / 71.25 / 61.68 / —`** |
| `dual-2x64k` (Config B, rejected) | `2×64K` (`-c 131072 -np 2 --no-kv-unified`) | `q8_0` | 2-slot ZC | `2,132 MiB` | `32,160 MiB` | `33.66 GiB` | `1,059 / 1,398 / 1,189 / —` | `74.34 / 71.28 / 59.42 / —` |

*Why Config A (`f16` draft KV) beat Config B (`q8_0` draft KV):* Quantizing draft KV to `q8_0` saved `150 MiB` of draft KV (`320 → 170 MiB`) but increased draft compute scratch by `+240 MiB` (`100.8 → 340.5 MiB`), costing `+90 MiB` net VRAM and hurting long-context decode.

### Real `2×64K` Parked-Session & Simultaneous 2-Slot Decode Stress (`bench_dual_slot.py`)
- **Phase 1a (Park Slot 0):** `42,085` tokens prefilled at `1,166.7 t/s`, `64` tok decode at `63.61 t/s` (`81.5%` MTP acceptance). *(Earlier raw-completion test also verified `59,298` parked tokens with `cache_n = 59,294`!)*
- **Phase 1b (Fresh Slot 1 while Slot 0 parked):** `4,237` tok prefill at `1,207.8 t/s`, `512` tok decode at **`72.10 t/s`** (`64.9%` MTP acceptance) — zero interference from parked 42K session.
- **Phase 1c (Follow-up on Slot 0):** **`cache_n = 42,081 / 42,085` (99.99% KV + DeltaNet retention, zero eviction!)**, `19` new prompt tokens, `128` tok decode at **`60.24 t/s`** (`2.38s` total wall time).
- **Phase 2 (Simultaneous 2-Slot 512-Token Decode):**
  - Slot 0: **`43.91 t/s`** (`331/537 = 61.6%` MTP acceptance)
  - Slot 1: **`51.99 t/s`** (`337/522 = 64.6%` MTP acceptance)
  - **Combined decode throughput:** **`95.90 t/s`** (`17.31s` end-to-end wall for `8,698` prompt + `1,024` generated tokens)
  - **Peak VRAM:** **`32,052.2 MiB`** (`< 32,300 MiB`) · **Host RSS:** **`33.67 GiB`** (`<= 37.0 GiB`) · **SwapDelta:** `-20 KiB` (zero swap growth).

---

## Step H4 — Real-Workload Validation (`eval_prod_suite.py` + Held-Out Coding)

| Candidate | `eval_prod_suite.py` (6 tasks) | Prod Avg / Peak tg | 3-Prompt Coding Avg (`/completion`) | Peak VRAM | Peak RSS | Swap Delta |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| Track G Baseline (`1×64K`) | 6/6 PASS | `68.02 / 75.69 t/s` | `73.71 t/s` | `30,984.2 MiB` | `33.32 GiB` | `-0.07 MiB` |
| **Track H `speed-64k` (PROMOTED DEFAULT)** | **6/6 PASS** | **`69.02–69.31 / 76.54–76.76 t/s`** | **`74.41 t/s`** (`72.33 / 72.56 / 78.33`) | **`30,994.7 MiB`** | **`33.48 GiB`** | **`0.00 MiB`** |
| **Track H `dual-2x64k` (`PROFILE=dual-2x64k`)** | **6/6 PASS** | **`69.32 / 76.19 t/s`** | `64.14 t/s` (chat+think mode) | **`32,040.4 MiB`** | **`33.79 GiB`** | **`-0.01 MiB`** |

---

## Step H5 — Regression Gates, Service Smoke Test & Production Profiles

- **Live authenticated `strata-disiri-llama.service` smoke test:** `SMOKE_OK: content='TRACK_H_OK' tg_tps=73.04 draft=25/27`, cleanly stopped afterward.
- **`test-backend-ops` (CPU `MUL_MAT` + `MUL_MAT_ID` across all 5 cold quants):** **437/437 PASS**.
- **`test-moe-cache-ops` (`ROCm0`):** **14/14 PASS**.
- **Full 3-Gate `verify_strata_disiri.sh` (`HEAD=0bdc3de`):**
  - Gate 1/3 (`reg_control_d_n3`): **PASS** — `pp=725.5/1055.8`, `tg=68.38/72.14`, `RSS=33.88 GiB`, exact golden SHA `8d317a45e9a3dc94/ee74d132da05bfc0`
  - Gate 2/3 (`reg_control_p_n3`): **PASS** — `pp=865.1/1298.8`, `tg=70.26/72.83`, `RSS=35.15 GiB`, exact golden SHA `4c7b066d18d2bcac/f89727d27fbd9e72`
  - Gate 3/3 (`reg_db33_blend50_rocm_host_n3`): **PASS** — `pp=1267.0/1511.0`, `tg=73.82/71.49`, `RSS=33.31 GiB`, exact golden SHA `96602c52ea0bdc2e/ed16f9891ef8a678`, `zc=570/570`
- **Selectable one-env-var profiles in `scripts/launch_strata_disiri.sh` & `strata-disiri-llama.service`:**
  - `PROFILE=speed-64k` (default) · `PROFILE=ctx-96k` · `PROFILE=ctx-128k` · `PROFILE=dual-2x64k`
