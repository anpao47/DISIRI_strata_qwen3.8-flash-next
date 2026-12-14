# STRATA-DISIRI Track W Final Report: Dual-Bus `DDR5 + PCIe 5.0` Split-Cold MoE Execution & Host-Wait Elimination

**Date:** 2026-12-13  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3, DDR5-6000 EXPO I `74.66 GB/s` CPU / `96.0 GB/s` IMC) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6 `640 GB/s`, PCIe 5.0 x16 `~55.3 GB/s`) · 64 GiB DDR5 (`59.2 GiB` usable)  
**Project Repo:** `/home/asens/Projects/STRATA` (`main`, tag `track-w-dual-bus-split-cold`)  
**Engine Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `c441768`, tag `strata-disiri-track-w`, **66 commits** over upstream `5e01c72` / `b13119`, exported in `patches/llama.cpp/`)

---

## Executive Summary

Track W targeted the #1 remaining wall-time bottleneck after Track V's GPU roofline polish (`8.87 ms/c` host/CPU-cold-wait gap on `speed-64k` and `6.90+ ms/c` CPU cold-tail wait on long-context / multi-slot profiles) via two synergistic mechanisms:

1. **W1.2 — Bit-Exact Host-Bubble & CPU MoE Trim (`53475db`, Patch `0065`, always ON, 100% Gate 1–3 golden SHA parity):**
   - Fixed `GGML_MMID_CCD_GROUPS=-1` odd-`k` / straggler cliffs (`ggml-cpu.c`: stock 16-thread row-split for `k < 10`, 2 CCD-local 8-thread groups for `k >= 10`, eliminating `k = 5, 9, 12, 14, 17, 24, 48` cliffs for up to **`+28.6%`** speedup on odd `k`).
   - Added bit-exact inactive (`-1`) MoE slot fast-skip in `ggml_compute_forward_swiglu_f32` (`ops.cpp`, zeroing inactive slots directly since `silu(0.0f) * 0.0f == +0.0f`).
   - Added zero-work cold MoE split fast-path in `ggml_backend_cpu_graph_compute` (`ggml-cpu.cpp`, bypassing `ggml_graph_plan` and 16-thread OpenMP fork/join when all `cold_cpu_ids < 0`).
   - Tuned OpenMP spin-wait (`GOMP_SPINCOUNT=5000000` in launcher & systemd unit) to eliminate 47×/cycle futex wakeups while sleeping cleanly to `0%` CPU when idle.
   - **Verified `rocprofv3` impact on `speed-64k` (100% bit-exact, `SPLIT_COLD=0`):** cycle wall time **`31.95 → 30.53 ms/c` (`-4.44%`)**, host bubble **`8.87 → 7.84 ms/c` (`-11.6%`)**, GPU duty **`72.3% → 74.3%` (`+2.0 pp`)**.

2. **W1.1 — Dual-Bus `DDR5 + PCIe 5.0` Split-Cold MoE Engine (`c441768`, Patch `0066`, `0 MiB` extra VRAM, `0.0000` weight KLD):**
   - Guided by W0's standalone IMC microbenchmark (**Branch A GO**: `80.81 GB/s` simultaneous dual-bus IMC = **`+12.5%`** past the `74.66 GB/s` GMI3 CPU ceiling; Direct Zero-Copy `ROCm_Host` beats Staged DMA for `k_gpu <= 6` by staying inside R9700's 64 MiB Infinity Cache with **`0 MiB` extra VRAM** and **`0` extra launches**).
   - Extended `topk_moe_cuda` (`topk-moe.cuh`, `topk-moe.cu`, `fusion.cu`) with a 1-block shared-memory deduplicating staggered-overlap partitioner (`cold_cpu_ids` / `cold_gpu_ids` strictly disjoint, highest-reuse experts assigned to GPU, `k_gpu = clamp(((k_uniq - (min_experts - 2)) * pct + 50) / 100, 1, min(max_gpu, k_uniq - 1))`).
   - Enabled zero-copy `ROCm_Host` decode `MUL_MAT_ID` (`n_tokens <= 16`) on `ROCm0` (`ggml-backend.cpp`, `ggml-cuda.cu`, `llama-graph.cpp`), gated behind `LLAMA_DUAL_BAND_SPLIT_COLD` (default `0` in bare `llama-server` / `verify_strata_disiri.sh` so Gate 1–3 golden SHAs remain **100% bit-exact**; promoted to default `1` in `scripts/launch_strata_disiri.sh` with `PCT=35, MIN=10, MAX_GPU=5` and `MAX_GPU=6` on `quad-4x32k`).
   - **Verified `rocprofv3` impact on `quad-4x32k`:** cycle wall time **`59.06 → 46.81 ms/c` (`-20.7%`)**, host bubble **`22.65 → 13.91 ms/c` (`-38.6%`)**, CPU cold-tail gap **`16.07 → 6.78 ms/c` (`-57.8%`)**, GPU duty **`61.7% → 70.3%` (`+8.6 pp`)**, `0` HIP-Graph failures, `0.0 MiB` extra VRAM.

### Headline Full 6-Profile Hardened Matrix Wins (Track W vs Track V)

| Profile | Metric | Track V (`2a0f58b`) | Track W (`c441768`) | Delta | Peak VRAM | Peak RSS | Swap Δ / Graph Fails |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`speed-64k`** | 6/6 Prod Avg / Peak | `92.69 / 103.47 t/s` | **`95.22 / 105.63 t/s`** | **`+2.73% / +2.09%`** | `32,191.0 MiB` | `35.36 GiB` | `0.0 MiB` / `0` |
| **`speed-64k`** | Multi-Turn `cache-ram` | `134.87 t/s` | **`140.56 t/s`** | **`+4.22%`** | `32,191.0 MiB` | `35.36 GiB` | `0.0 MiB` / `0` |
| **`speed-64k (s1)`** | 6/6 Prod Avg / Peak | `94.59 / 103.12 t/s` | **`95.75 / 100.81 t/s`** | **`+1.23%`** | `32,145.9 MiB` | `35.25 GiB` | `0.0 MiB` / `0` |
| **`ctx-160k`** | 145K Needle `pp` / `tg` | `1,258.9 / 46.80 t/s` | **`1,288.7 / 49.33 t/s`** | **`+2.37% / +5.41%`** | `32,137.4 MiB` | `32.54 GiB` | `0.0 MiB` / `0` |
| **`ctx-256k`** | 6/6 Prod Avg / Peak | `81.17 / 85.96 t/s` | **`83.96 / 92.75 t/s`** | **`+3.44% / +7.90%`** | `32,149.6 MiB` | `33.87 GiB` | `0.0 MiB` / `0` |
| **`ctx-256k`** | 57K Repo-Edit `tg` | `92.78 t/s` | **`97.58 t/s`** | **`+5.17%`** | `32,149.6 MiB` | `33.87 GiB` | `0.0 MiB` / `0` |
| **`ctx-256k`** | 233K Needle `pp` / `tg` | `1,221.3 / 50.81 t/s` | **`1,248.5 / 54.21 t/s`** | **`+2.23% / +6.69%`** | `32,149.6 MiB` | `33.87 GiB` | `0.0 MiB` / `0` |
| **`dual-2x64k`** | Combined 2-Slot `tg` | `145.48 t/s` | **`152.06 t/s`** *(wall `135.18`)* | **`+4.52%`** | `32,162.7 MiB` | `34.12 GiB` | `0.0 MiB` / `0` |
| **`quad-4x32k`** | Combined 4-Slot / Wall | `177.66 / 156.33 t/s` | **`184.80 / 162.50 t/s`** | **`+4.02% / +3.95%`** | `32,124.0 MiB` | `33.58 GiB` | `0.0 MiB` / `0` |
| **`quad-4x32k`** | 28.4K Reuse `tg` | `94.45 t/s` | **`95.80 t/s`** | **`+1.43%`** | `32,124.0 MiB` | `33.58 GiB` | `0.0 MiB` / `0` |
| **`dual-2x128k`** | 2-Slot Wall Agg `tg` | `112.95 t/s` *(comb `147.33`)* | **`130.96 t/s`** *(comb `146.36`)* | **`+15.95%` wall** | `32,106.7 MiB` | `32.73 GiB` | `0.0 MiB` / `0` |
| **`dual-2x128k`** | 97.8K Parked Reuse `pp` / `tg` | `1,284.5 / 75.78 t/s` | **`1,314.7 / 83.18 t/s`** | **`+2.35% / +9.77%`** | `32,106.7 MiB` | `32.73 GiB` | `0.0 MiB` / `0` |

Every single run stayed strictly under `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0.0 MiB` swap growth, `0` HIP-Graph failures, and `100%` quality PASS (`6/6` prod, `145K` needle, `233K` needle, `98K` key).

---

## Step W0 — Hardware Dual-Bus IMC Physics & Cold-Wait Attribution

Artifact: [`handoff_w/results/w0_dual_bus_imc_audit.txt`](w0_dual_bus_imc_audit.txt) (temporary `/var/tmp/w0_bench` and audit hook cleanly removed).

1. **Simultaneous Dual-Bus IMC Scaling (2.075 GiB `ROCm_Host` slab, real `IQ3_XXS + IQ4_NL` experts, `libggml-cpu` 16t + `libggml-hip` `mul_mat_vec_q_moe`):**
   - CPU-only saturates GMI3 at **`71.86 GB/s`** (`n=5, k=16`, `484.5 µs`).
   - Simultaneous Dual-Bus (`kCPU=10, kGPU=6` Direct Zero-Copy) reaches **`80.81 GB/s` (`+12.5%` aggregate IMC BW)** in **`430.8 µs`**, breaking past the 2× GMI3 CPU ceiling because PCIe 5.0 enters the Zen 5 cIOD memory controller directly.
   - **Transport Selection:** For `k_gpu <= 6` (`<= 12.5 MiB`), **Direct Zero-Copy `ROCm_Host` beats Staged DMA** even under `3.0×` multi-token reuse (`219.6 vs 247.1 µs` at `k=4`), because `<= 6` experts fit inside R9700's 64 MiB Infinity Cache with `0 MiB` extra VRAM and `0` extra launches. Above `k_gpu >= 8`, Zero-Copy hits Infinity Cache thrashing (`18–27 GB/s`), motivating the strict `MAX_GPU <= 5..6` cap (confirmed live: `MAX_GPU=8` regressed `quad-4x32k` to `168.76 t/s`, whereas `MAX_GPU=6` hit `184.80 t/s`).
2. **Staggered Production Overlap (`GPU hot_vram 82–105 µs → cold_gpu` vs `CPU cold_cpu @ t=0`):**
   - `k < 6`: Do NOT split (CPU already finishes behind GPU hot+warm+shexp).
   - `k = 6..20`: Staggered overlap cuts layer critical-path wall time by **`+13.3%` to `+20.6%`** (`557.0 → 467.2 µs` at `k=16`, `694.2 → 575.6 µs` at `k=20`).
3. **Live `k_cold_unique` Distribution & CCD Cliff Discovery:**
   - Layers with `k >= 8` account for **`58.3%`** of CPU MMID time on `speed-64k`, **`71.1%`** on `ctx-256k @ 64K`, and **`96.5%`** on `quad-4x32k`.
   - Exposed severe odd-`k` / threshold cliffs in `GGML_MMID_CCD_GROUPS=-1` (`k=5: +19.9%`, `k=9: +21.8%`, `k=14: +11.6%`, `k=17: +28.6%`, plus live `k=11→12`, `23→24`, `47→48` spikes).

---

## Step W1 — Engine Implementation & Post-W1 `rocprofv3` Verification

Artifact: [`handoff_w/results/w1_rocprof_summary.txt`](w1_rocprof_summary.txt) (all raw CSVs deleted).

### Commits on `llama.cpp` branch `strata-disiri` (Tag `strata-disiri-track-w`, 66 patches over `5e01c72`):
- **Patch `0065` (`53475db`, W1.2 bit-exact):**
  - `ggml/src/ggml-cpu/ggml-cpu.c`: Fix adaptive `GGML_MMID_CCD_GROUPS=-1` (`n_groups = (n_active >= 10) ? 2 : 0`).
  - `ggml/src/ggml-cpu/ops.cpp`: Bit-exact inactive (`-1`) MoE slot fast-skip in `ggml_compute_forward_swiglu_f32`.
  - `ggml/src/ggml-cpu/ggml-cpu.cpp`: Zero-work cold MoE split fast-path in `ggml_backend_cpu_graph_compute`.
- **Patch `0066` (`c441768`, W1.1 Dual-Bus Split-Cold):**
  - `ggml/src/ggml-cuda/topk-moe.cuh`, `topk-moe.cu`, `fusion.cu`: `MAX_MAPS=4`, `split_cold` 1-block shared-memory deduplicating staggered-overlap partitioner (`PCT`, `MAX_BYPASS`, `MIN_EXPERTS`, `MAX_GPU`, `sig_inc` release).
  - `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`: `ggml_backend_sched_is_zero_copy_host_weight` permitting zero-copy `ROCm_Host` decode `MUL_MAT_ID` (`n_tokens <= 16`, `0 MiB` extra VRAM).
  - `src/llama-graph.cpp`: Gated behind `LLAMA_DUAL_BAND_SPLIT_COLD` (default `0`), checks `_Host` buffer residency (never activates on `mmap`), overlaps `cold_gpu_out` right after `hot_out + warm_out + on_after_hot()` concurrently with CPU `cold_out`.
- **Rejected Experiment (Cleanly Reverted):** Bit-exact `MUL_MAT_ID + ADD` fusion in `mmvq.cu` allocated `tmp_gate[8]` on `rpb=8` down projection and measured flat/slightly negative (`114.48/115.79` vs `114.67/115.87`); reverted cleanly.

### Post-W1 `rocprofv3` Steady-State Decode Summary

| Workload | Metric | Before | After | Delta |
| :--- | :--- | ---: | ---: | ---: |
| `speed-64k` (`W1.2` bit-exact, `SC=0`) | Wall time / cycle | `31.95 ms/c` *(Track V)* | **`30.53 ms/c`** | **`-1.42 ms/c (-4.44%)`** |
| `speed-64k` (`W1.2` bit-exact, `SC=0`) | Host / bubble gap | `8.87 ms/c` | **`7.84 ms/c`** | **`-1.03 ms/c (-11.6%)`** |
| `speed-64k` (`W1.2` bit-exact, `SC=0`) | GPU duty cycle | `72.3%` | **`74.3%`** | **`+2.0 pp`** |
| `quad-4x32k` (`W1.1+W1.2` `SC=1` vs `SC=0`) | Wall time / cycle | `59.06 ms/c` *(W1.2 SC=0)* | **`46.81 ms/c`** | **`-12.25 ms/c (-20.7%)`** |
| `quad-4x32k` (`W1.1+W1.2` `SC=1` vs `SC=0`) | Host / bubble gap | `22.65 ms/c` | **`13.91 ms/c`** | **`-8.74 ms/c (-38.6%)`** |
| `quad-4x32k` (`W1.1+W1.2` `SC=1` vs `SC=0`) | CPU cold-tail gap | `16.07 ms/c` | **`6.78 ms/c`** | **`-9.29 ms/c (-57.8%)`** |
| `quad-4x32k` (`W1.1+W1.2` `SC=1` vs `SC=0`) | GPU duty cycle | `61.7%` | **`70.3%`** | **`+8.6 pp`** |

Both traces verified **`0.00/c` rocBLAS**, `1.00/c` `mul_mat_q`, and **`0` HIP-Graph failures**.

---

## Step W2 — Multi-Profile A/B, Exact Parity Audit & `ADAPTIVE_WARM=1` Synergy

Artifacts: [`handoff_w/results/w2_split_cold_ab.json`](w2_split_cold_ab.json), [`handoff_w/results/w2_adaptive_synergy.json`](w2_adaptive_synergy.json).

1. **Exact Parity & Perplexity Audit (`0.0000` Target Weight KLD):**
   - **Plumbing Parity (`SPLIT_COLD=1, MIN_EXPERTS=999` → `k_gpu=0`):** 100% bit-exact vs `SPLIT_COLD=0` (`PPL 10.8866 vs 10.8866`).
   - **Active Split-Cold (`4,096` unseen tokens):** Uses identical dequantized weights (`0.0000` weight KLD); GPU `mmvq.cu` quantizes activations in finer 32-element `Q8_1` blocks vs CPU's 256-element `Q8_K` blocks — **strictly improving perplexity (`7.9055 → 7.8854`, `-0.0201`)**, with a token-level activation-quant shift (`tok[0] KL = 0.0283`) that is `4.2×` smaller than Track V's standard `gwarm=0 vs gwarm=2640` GPU/CPU placement shift (`tok[0] KL = 0.1188`).
2. **Controlled W2.1 A/B (`W1.2 SC=0` vs `W1.1+W1.2 SC=1`, `PCT=35, MIN=10, MAX_GPU=5`, `6` on `quad-4x32k`):**
   - `speed-64k`: `93.13 → 94.97 t/s` 6/6 prod (`+1.98%` over W1.2, `+2.46%` over Track V), multi-turn `135.17 → 139.18 t/s`.
   - `ctx-256k`: `82.11 → 84.20 t/s` 6/6 prod (`+2.55%` over W1.2, `+3.73%` over Track V), `57K` edit `93.64 → 97.53 t/s` (`+4.15%`), `233K` needle `51.95 → 54.00 t/s` (`+3.95%`).
   - `quad-4x32k`: `175.96 → 182.07 t/s` 4-slot (`+3.47%` over W1.2), `28.4K` reuse `93.36 → 96.21 t/s` (`+3.05%`).
   - `dual-2x128k`: `145.61 → 148.06 t/s` 2-slot (`+1.68%`), `97.8K` reuse `57.93 → 59.91 t/s` (`+3.42%`).
   - Cleared Track W's strict promotion gate across all profiles with 0 regressions, `0` HIP-Graph fails, and `0.0 MiB` swap Δ → promoted to default in `scripts/launch_strata_disiri.sh` (overridable via `SPLIT_COLD=0|1`, bare `llama-server` default remains `0`).
3. **W2.2 `ADAPTIVE_WARM=1` + `SPLIT_COLD=1` Synergy:**
   - 20-turn `speed-64k` coding: **`111.28 → 114.53 t/s` (`+2.92%`)**, `max_ms = 7.49 ms`, `0` HIP-Graph fails, `32,052.7 MiB` peak VRAM.
   - 4-turn `ctx-256k` `57K` repo-edit: `95.72 t/s` (`AW=0`) / `89.17 t/s` (`AW=1`, `max_ms = 1.93 ms`, `+0.1 MiB` creep, `0` HIP-Graph fails). `ADAPTIVE_WARM=1` remains cleanly opt-in.

---

## Step W3 — Deployment, Smoke Test & All 4 Verification Gates

Artifact: [`handoff_w/results/w3_6profile_matrix.json`](w3_6profile_matrix.json) (`/var/tmp/w3_logs` deleted immediately).

1. **Systemd Deployment & Authenticated `TRACK_W_SMOKE_OK` Smoke Test:**
   - Updated `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service` (deployed to `/home/asens/.config/systemd/user/strata-disiri-llama.service` + `daemon-reload`), and `scripts/switch_disiri_model.sh`.
   - Started `strata-disiri-llama.service` (healthy in `25.5s`), authenticated `POST /v1/chat/completions` returned exact `'TRACK_W_SMOKE_OK'`, `RSS = 32.29 GiB` (`<= 37.0 GiB`), `VRAM = 32,015.0 MiB` (`< 32,300 MiB`), then stopped cleanly (`inactive`, `0` `llama-*` processes).
2. **All 4 Verification Gates (`c441768`, 66 patches):**
   - **Gate A (Offline Audit + C++ Sampler Gate):** `13/13` Python tests PASS, `4,096` argmax cases PASS (`Selected offline gate passed.`).
   - **Gate B (`test-moe-cache-ops` on `ROCm0`):** **`14/14` PASS, `0` failed**.
   - **Gate C (`test-backend-ops`):** `CPU` `MUL_MAT_ID` (`1526/1526`), `ARGMAX` (`10/10`), `SWIGLU` (`36/36`) and `ROCm0` `TOP_K`, `MUL_MAT`, `MUL_MAT_ID`, `SSM_CONV`, `GET_ROWS`, `ROPE`, `ARGMAX`, `FLASH_ATTN_EXT` — **ALL OK**.
   - **Gate D (Full 3-Gate Bit-Exact `./tools/verify_strata_disiri.sh`):** **ALL 3 GATES PASSED WITH 100% BIT-EXACT GOLDEN SHAS:**
     - **Gate 1 (`reg_control_d_n3`):** `pp=810.7/1319.7 t/s | tg=81.89/88.05 t/s | RSS=33.67 GiB | sha=8d317a45e9a3dc94/ee74d132da05bfc0`
     - **Gate 2 (`reg_control_p_n3`):** `pp=864.5/1442.4 t/s | tg=80.92/82.66 t/s | RSS=35.08 GiB | sha=4c7b066d18d2bcac/f89727d27fbd9e72`
     - **Gate 3 (`reg_db33_blend50_rocm_host_n3`):** `pp=1354.6/1666.9 t/s | tg=95.87/94.21 t/s | RSS=33.29 GiB | sha=96602c52ea0bdc2e/ed16f9891ef8a678 | zc=570`
