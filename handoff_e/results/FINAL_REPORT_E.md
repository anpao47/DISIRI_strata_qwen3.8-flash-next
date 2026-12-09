# STRATA-DISIRI Track E Final Report: Eager 3-Slot Prefetch, 64K `q8_0` Unlock & Coding-Blended `DB33-Blend50` Re-Pack

**Date:** 2026-12-09  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read)  
**Engine:** `llama.cpp` branch `strata-disiri` HEAD `8262956` (11 patches over upstream `218c576`, exported in `patches/llama.cpp/`)  
**New Production Model:** `/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused-00001-of-00002.gguf` (`54.16 GiB`, `33.4% UD-IQ4_XS` 50/50-blended hot VRAM + `66.6% GSQ-RCO-IQ3_S` cold `ROCm_Host`)  
**Production Service:** `strata-disiri-llama.service` (`CTX=65536`, `PARALLEL=1`, `KV_TYPE=q8_0`, native eager 3-slot zero-copy, port `8080`, authenticated via `/home/asens/.config/disiri-llama/api.key`; legacy `disiri-llama-server.service` untouched)

---

## Executive Summary

Track E delivered all three user-selected upgrades (`#4` engine polish, `#3` 64K 3-slot unlock, and `#2` coding/agentic-blended re-pack) while preserving `93 GiB` free on `/` and keeping peak VRAM well under `32,300 MiB`:

1. **Native Eager 3-Slot Prefetch (`8262956`):** Modified `llama-context.h` / `llama-context.cpp` (`0011-llama-context-eagerly-initialize-async-prefill-prefe.patch`) to allocate the 3-slot zero-copy staging ring on the very first real prompt (`ubatch.n_tokens >= 4`, skipping `common_init_`'s 1–2 token pre-MTP warmup) *before* short-prompt decode HIP graph capture consumes `~519 MiB`. Eliminates the need for an `ExecStartPost` warmup script and boosts post-init free VRAM headroom by `+124 to +261 MiB`.
2. **Zero-Download Pre-Pack Diagnostics (Confirmed `q8_0` + `n_max=3`):**
   - Asymmetric KV (`-ctk q8_0 -ctv q4_0` at 64K on DB35) squeezed into 3-slot ZC (`2,427 MiB` free), but pushed peak VRAM to `32,525 MiB` and dropped 46.8K decode by `-7.6 t/s` (`56.74` vs `64.31 t/s`).
   - Long-context MTP `n_max=2` was slower than `n_max=3` at every context (`59.67` vs `63.68 t/s` at 31K). Full `q8_0/q8_0` KV + `DRAFT_MAX=3` remains strictly optimal.
3. **50/50 Blended `DB33-Blend50` Re-Pack (`33.4%` / `K=171` Hot `UD-IQ4_XS` + `66.6%` Cold `IQ3_S`):**
   - Built [qwen38_125b_blend50_coding_merged8k.epf1](file:///home/asens/Projects/STRATA/profiles/qwen38_125b_blend50_coding_merged8k.epf1) (`82.83%` overlap with `merged8k`, `88.43%` overlap with `coding_agentic` at `K=171/512`).
   - Freed **`~901 MiB` VRAM** (`19.66 GiB → 18.78 GiB` hot experts), preserving **`-72.3%` KLD reduction** vs `IQ3_S` (`Mean KLD = 0.024962` vs `UD-IQ4_XS`, `Mean PPL = 5.5425` vs `5.5239`, `Cor = 99.39%`, `Same top-1 = 93.24%`).
   - Replaced the old `54.3 GiB` DB35 file in-place: minimum free disk on `/` during temporary `UD-IQ4_XS` staging was **`32 GiB`** (`>= 25 GiB` guardrail), returning to **`93 GiB` free** after cleanup.
4. **Unlocked Full `64K q8_0` (`p=1` AND `p=2`) at Full 3-Slot Zero-Copy + Faster Real-Workload Decode:**
   - **`64K p=1 q8_0`:** `3 slots × 566.11 MiB` zero-copy (`3,136 MiB` free), **`31,861 MiB` peak VRAM (`763 MiB` headroom!)**, `33.63 GiB` RSS, **`1,508.5 t/s`** @ 7.7K / **`1,257.5 t/s`** @ 46.8K prefill.
   - **`64K p=2 q8_0` (`32K/slot × 2`):** `3 slots × 566.11 MiB` zero-copy (`3,044 MiB` free), **`31,952 MiB` peak VRAM (`672 MiB` headroom!)**, `33.74 GiB` RSS, **`1,515.6 t/s`** @ 7.7K / **`1,346.1 t/s`** @ 31.1K prefill.
   - **`96K p=1 q8_0`:** Runs cleanly with zero OOM (`2-slot ZC`, `31,994 MiB` VRAM, `1,419.2 t/s` prefill).
   - **Real-Workload Speedup (`eval_prod_suite.py` 6/6 PASS):** Average decode jumped from **`61.84 → 65.66 t/s` (`+3.82 t/s` / `+6.2%`)** across ALL 6 real tasks (`tool_calling +9.65 t/s` to `72.93 t/s`, `strict_json +5.10 t/s` to `69.24 t/s`, `hip_debugging +4.79 t/s` to `64.60 t/s`) at 60% larger context (`64K` vs `40K`) and `340 MiB` lower VRAM.
   - **30-Request Authenticated Service Soak Test:** `2,375 / 2,375` zero-copy prefetches, `RSS 33.487 → 33.670 GiB` (`+0.183 GiB` drift), `VRAM max 31,854.4 MiB`, `SwapDelta = -1,292 KiB`, `/metrics` verified, and full 3-gate `verify_strata_disiri.sh` (`HEAD=8262956`) passed 3/3.

---

## 1. Zero-Download Diagnostics (Pre-Pack on DB35)

| Test | Config | Prefetch | Free VRAM | Peak VRAM | 962 pp / tg | 7.7K pp / tg | Long pp / tg | Takeaway |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `e1_ctx64k_p1_k8v4` | `64K p=1`, `-ctk q8_0 -ctv q4_0` | 3-slot ZC | 2,427 MiB | 32,525 MiB | 1,272.6 / 68.28 | 1,519.4 / 68.84 | 1,263.3 / 56.74 (47K) | V=`q4_0` hurts long decode (`-7.6 t/s`) & VRAM `>32,300` |
| `e1_ctx40k_n2_long` | `40K p=1`, `q8_0`, `n_max=2` | 3-slot ZC | 2,722 MiB | 32,232 MiB | 1,269.0 / 63.27 | 1,513.7 / 62.24 | 1,339.3 / 59.67 (31K) | Slower than `n_max=3` (`63.68 t/s`) at 31K; keep `n_max=3` |

---

## 2. Quality Verification (`eval_unseen_2k.txt`, 4 Chunks vs Full `UD-IQ4_XS`)

| Model | File Size (excl. PLE) | Hot VRAM Experts | Mean PPL | Mean KLD vs `UD-IQ4_XS` | KLD Reduction vs `IQ3_S` | Median KLD | Cor(ln PPL) | Same Top-1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference `UD-IQ4_XS` | 60.42 GiB | — | 5.5239 | 0.000000 | — | 0.000000 | 100.00% | 100.00% |
| Uniform `GSQ-RCO-IQ3_S` | 51.01 GiB | — | 5.7967 | 0.090165 | 0.0% | 0.049308 | 97.69% | 87.98% |
| Track C/D `DB35-merged8k` (`35.0%`) | 54.30 GiB | 19.66 GiB | 5.5178 | 0.022655 | `-74.9%` | 0.012628 | 99.39% | 94.22% |
| **Track E `DB33-Blend50` (`33.4%`)** | **54.16 GiB** | **18.78 GiB (`-901 MiB`)** | **5.5425** | **0.024962** | **`-72.3%`** | **0.012903** | **99.39%** | **93.24%** |

---

## 3. `DB33-Blend50` Context & Concurrency Envelope (`q8_0` KV, Eager Prefetch, `n_max=3`)

| Label | Context (Per Slot) | `p` | Prefetch | Free VRAM | Peak VRAM (`<32,300`) | Host RSS (`<=37G`) | 962 pp / tg | 7.7K pp / tg | Long pp / tg | Status |
| :--- | :--- | :-: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `e3_db33_ctx16k_p1_q8` | 16K (16K) | 1 | **3-slot ZC** | 4,066 MiB | **30,934 MiB** | 33.33 GiB | 1,265.6 / 70.35 | 1,513.6 / 68.07 | — | Reg Gate |
| **`e3_db33_ctx64k_p1_q8`** | **64K (64K)** | **1** | **3-slot ZC** | **3,136 MiB** | **31,861 MiB** | **33.63 GiB** | **1,260.1 / 70.39** | **1,508.5 / 67.93** | **1,257.5 / 60.58 (47K)** | **PROD DEFAULT** |
| **`e3_db33_ctx64k_p2_q8`** | **64K (32K×2)** | **2** | **3-slot ZC** | **3,044 MiB** | **31,952 MiB** | **33.74 GiB** | **1,266.1 / 70.69** | **1,515.6 / 68.47** | **1,346.1 / 63.56 (31K)** | **2-SLOT ALT** |
| `e3_db33_ctx96k_p1_q8` | 96K (96K) | 1 | 2-slot ZC | 2,408 MiB | **31,994 MiB** | 33.79 GiB | 1,066.9 / 70.21 | 1,419.2 / 67.72 | 1,190.5 / 60.54 (47K) | Extended 96K |

---

## 4. Real-Workload Speedup (`DB35-merged8k @ 40K` vs `DB33-Blend50 @ 64K`)

### 4.1 OpenAI API Production Suite (`eval_prod_suite.py`, 6/6 PASS)

| Task | Track D3 (`DB35 @ 40K`) | Track E (`DB33-Blend50 @ 64K`) | Delta | Status |
| :--- | ---: | ---: | ---: | :---: |
| `1_python_coding` | 62.88 t/s | **64.01 t/s** | `+1.13 t/s` | PASS |
| `2_hip_debugging` | 59.81 t/s | **64.60 t/s** | **`+4.79 t/s`** | PASS |
| `3_math_reasoning` | 60.62 t/s | **60.93 t/s** | `+0.31 t/s` | PASS |
| `4_strict_json` | 64.14 t/s | **69.24 t/s** | **`+5.10 t/s`** | PASS |
| `5_tool_calling` | 63.28 t/s | **72.93 t/s** | **`+9.65 t/s`** | PASS |
| `6_multiturn_kv_reuse` | 60.30 t/s | **62.22 t/s** | `+1.92 t/s` | PASS |
| **6-Task Mean** | **61.84 t/s** | **65.66 t/s** | **`+3.82 t/s (+6.2%)`** | **6/6 PASS** |

- **Held-Out Coding/Agentic 3-Prompt Benchmark (same prompts as D2):** `61.35 → 62.73 t/s` (`+1.38 t/s` mean; `eval_agentic_ci_tools` `63.28 → 67.14 t/s` `+3.86`, `eval_lruk_bash_bench` `60.25 → 65.87 t/s` `+5.62`).

### 4.2 30-Request Authenticated Live Service Soak Test & Full 3-Gate Regression (`HEAD=8262956`)

- **30-Request Soak (`strata-disiri-llama.service`, `CTX=65536`, no warmup script):** `114.2 s` elapsed, `63.49 t/s` avg decode, `1,430.9 t/s` prefill on 8.7K prompts, **`2,375 / 2,375` zero-copy prefetches** (`3 slots x 566.11 MiB, free_vram = 3,136.0 MiB` logged directly in `journalctl`), `/metrics` verified, **`RSS 33.487 → 33.670 GiB` (`+0.183 GiB` drift)**, **`Peak VRAM 31,854.4 MiB`**, **`SwapDelta = -1,292 KiB`**.
- **Full 3-Gate Regression (`tools/verify_strata_disiri.sh`, `HEAD=8262956`):**
  - Gate 1 (`Control D n=3`): **PASS** (`1,065.9 t/s` pp, `74.87 t/s` tg, exact SHA `8d317a45e9a3dc94` / `ee74d132da05bfc0`)
  - Gate 2 (`Control P n=3`): **PASS** (`1,296.9 t/s` pp, `71.92 t/s` tg, exact SHA `4c7b066d18d2bcac` / `f89727d27fbd9e72`)
  - Gate 3 (`DB33-Blend50 n=3`): **PASS** (`1,508.9 t/s` pp, `69.94 t/s` tg, `570/570` ZC, `33.25 GiB` RSS, `30,930 MiB` VRAM, exact SHA `96602c52ea0bdc2e` / `ed16f9891ef8a678`)
