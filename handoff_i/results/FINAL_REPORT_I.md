# STRATA-DISIRI Track I Final Report: Fused `IQ4_NL` MTP Draft (`-1,206 MiB` VRAM), RDNA 4 (`gfx1201`) Multi-Token `MMVQ`/`MMVQ_MOE` Tuning & Full 3-Slot Zero-Copy `1×128K` / `2×64K`

**Date:** 2026-12-09  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read)  
**Engine Commit:** `llama.cpp` branch `strata-disiri` HEAD `18708eb` (tag `strata-disiri-track-i`, 16 patches over upstream `5e01c72` / `b13119`, exported under `patches/llama.cpp/`)  
**Default Production MTP:** `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf` (`1,447.04 MiB`, original `Q8_0` kept on disk as fallback)

---

## Executive Summary

Track I delivered three compounding wins across VRAM efficiency, single-user decode speed, and long-context / multi-agent prefill throughput — all with zero downloads, zero host swap growth, and 100% bit-exact golden SHA-256 parity on the `Q8_0` regression baseline:

1. **MTP Draft Expert Re-Quantization + `gate_up` Fusion (`-1,206 MiB` Total VRAM Reclaimed):**
   - `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (`2,647.04 MiB`, 32 tensors) spent **96.3% (`2,550.00 MiB`)** on just three `Q8_0` MoE expert tensors (`blk.48.ffn_{gate,up,down}_exps.weight`), while all 29 attention, HyperConnection, shared-expert, indexer, projection, and norm tensors totaled only `97.04 MiB`.
   - Re-quantizing **only** those 3 expert tensors to `IQ4_NL` (leaving all 29 dense/attn/HC/indexer/norm tensors untouched at `Q8_0`/`F32`/`BF16`) and fusing `blk.48.ffn_gate_exps` + `blk.48.ffn_up_exps` → `blk.48.ffn_gate_up_exps` (31 tensors, `1,447.04 MiB`) reclaimed **`1,200.00 MiB` model VRAM + `6.25 MiB` draft compute buffer (`100.76 → 94.51 MiB`) = `1,206 MiB` total VRAM** while matching or exceeding `Q8_0` MTP acceptance (`70.24%`, mean len `3.11` on `eval_prod_suite.py`; `66.30%` vs `65.27%` on synthetic `1×64K`).
   - Token-by-token logprob verification confirmed target speculative verification remains mathematically lossless: `IQ4_NL` and `Q8_0` match **bit-for-bit through token 394**, where a `0.068`-nat near-tie flips solely due to batch-alignment FP non-associativity (the same mechanism by which pure target `n=1` already diverges from `Q8_0` MTP `n=4` at token 95 on a `0.008`-nat near-tie).

2. **`ROCm0` (`gfx1201`) `rocprofv3` Decode Audit + RDNA 4 Multi-Token `MMVQ` / `MMVQ_MOE` Patch (`18708eb`):**
   - `GGML_CUDA_GRAPH_DEBUG=1` (`-lv 5`) confirmed **zero** `disabling CUDA graphs` events on `DB33-Blend50` or `MTP`: target splits actively capture and replay HIP graphs (`3,967` reuses per 128-token run).
   - `rocprofv3` steady-state decode profiling dissected the `39.3 ms` verify step into `22.65 ms` target GPU kernels (`6.58 ms` `MMVQ_MOE`, `4.17 ms` dense `Q6_K`, `3.72 ms` dense `Q8_0`, `1.82 ms` `F32`, `0.89 ms` target `lm_head`, `0.69 ms` `DeltaNet`), `4.71 ms` draft GPU kernels (`2.47 ms` shared `Q6_K` `lm_head` at 100% GDDR6 bandwidth ~`662 GB/s`, `1.09 ms` dense/attn, `0.44 ms` `IQ4_NL` MoE), and `11.95 ms` non-kernel gaps (`~3.0 ms` high-cold-count CPU tails, `~4.9 ms` inter-kernel dispatch gaps, `~1.0 ms` H2D/D2H, host overhead).
   - **Key RDNA 4 (`gfx1201`) kernel root causes fixed in `ggml/src/ggml-cuda/mmvq.cu`:**
     - `calc_rows_per_block` for `MMVQ_PARAMETERS_RDNA4` returned `1` for `ncols_dst=2..8` (with `nwarps=1`), capping wave occupancy and halving `q8_1` L1 reuse. Setting `rows_per_block = 2` for `ncols_dst=2..8` (keeping `nwarps=1` for `n=2..4` for **100% bit-exact K-reduction parity**, and `nwarps=2` for `n=5..8`) sped up **`Q6_K n=4` by `+22.3%`** (`70.24 → 57.41 µs`), **`Q8_0 n=4` by `+18.2%`** (`58.59 → 49.56 µs`), and **`Q8_0 n=8` by `+35.9%`** (`107.79 → 79.32 µs`).
     - `get_mmvq_mmid_max_batch_rdna4` previously capped quantized MoE types at `4..7`, causing 2-slot concurrent MTP decode (`n=8`) to fall off a `1.6–1.9×` cliff into `MMQ`. Raising it to `MMVQ_MAX_BATCH_SIZE` (`8`) sped up **`IQ4_XS n=8` by `+59.2%`** (`81.85 → 51.41 µs`), **`Q4_0 n=8` by `+51.8%`** (`81.11 → 53.42 µs`), and **`Q6_K n=8` by `+86.3%`** (`133.35 → 71.56 µs`).
   - Verified with **`2,883/2,883` `MUL_MAT`**, **`1,518/1,518` `MUL_MAT_ID`**, **`14/14` `test-moe-cache-ops`**, and **full 3-gate `verify_strata_disiri.sh`** (bit-exact `Q8_0` golden SHAs `96602c52ea0bdc2e` / `ed16f9891ef8a678` / `d383e6a4f092f2d0` intact!).

3. **Full 3-Slot Zero-Copy Prefill Unlocked on BOTH `1×128K` and `2×64K` (`< 31,430 MiB` Peak VRAM):**
   - **`speed-64k` (`1×64K`):** **`75.67 / 72.73 / 64.12 t/s`** synth (`+1.84 / +1.35 / +1.45 t/s` over Track H), **`70.12 t/s`** avg (`77.34 t/s` peak) on 6/6 `eval_prod_suite.py` (vs Track H `69.02 t/s`), **`74.22 t/s`** raw coding (`74.57 / 69.78 / 78.32`), Peak VRAM **`29,797.6 MiB`** (`-1,197 MiB`), RSS `33.33 GiB`.
   - **`ctx-128k` (`1×128K`):** **`free_vram` jumped `2,278 → 3,478 MiB`**, unlocking **full 3-slot ZC** (`8,645/8,645` zero-copy), lifting prefill **`1,056 / 1,398 / 1,192 / 884 → 1,246 / 1,492 / 1,251 / 918 t/s`** and decode **`73.26 / 71.28 / 62.51 / 44.39 → 75.71 / 72.42 / 63.88 / 45.15 t/s`** at **`31,426.6 MiB` Peak VRAM** (`-650 MiB`, `873 MiB` below ceiling).
   - **`dual-2x64k` (`2×64K`):** **`free_vram` jumped `2,222 → 3,428 MiB`**, unlocking **full 3-slot ZC** (`2,755/2,755` zero-copy), lifting single-slot prefill **`1,055 / 1,340 / 1,189 → 1,250 / 1,493 / 1,250 t/s`**, single-slot decode **`73.58 / 71.25 / 61.68 → 76.06 / 72.65 / 63.38 t/s`**, `eval_prod_suite.py` **6/6 PASS at `69.79 t/s`**, and simultaneous 2-slot decode **`95.52 t/s`** (`512` gen after `42K` park, **`108.27 t/s`** on `256` gen) at **`31,407.8 MiB` Peak VRAM** (`-644 MiB`, zero swap). Static warm (`512`/`768 MiB`) added at most `+1.0 t/s` within acceptance noise while consuming `750 MiB` VRAM, so `LLAMA_DUAL_BAND_STATIC_WARM_MIB=0` remains the default.

---

## Step I1 — MTP Draft Expert Re-Quantization & Fusion Sweep (`DB33-Blend50`, `1×64K`, Pre-I2)

| Candidate | MTP Size | `free_vram` | Peak VRAM | Decode `962 / 7722 / 46757` (t/s) | Avg `tg` | Accept % | Draft ms/call | Decision |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| `Q8_0` (control, `d3`) | `2,647.04 MiB` | `3,842 MiB` | `31,002.5 MiB` | `73.53 / 70.80 / 62.82` | `69.05` | `65.27%` | `5.473 ms` | Kept as fallback |
| `Q5_0-exps` (`d3`) | `1,747.04 MiB` | `4,742 MiB` | `30,102.9 MiB` | `72.28 / 70.76 / 61.65` | `68.23` | `63.60%` | `5.385 ms` | Rejected & removed |
| `Q4_0-exps` (`d3`) | `1,447.04 MiB` | `5,042 MiB` | `29,802.9 MiB` | `70.78 / 68.10 / 62.33` | `67.07` | `62.13%` | `5.326 ms` | Rejected & removed |
| `IQ4_NL-exps` (`d3`) | `1,447.04 MiB` | `5,042 MiB` | `29,801.7 MiB` | `74.55 / 72.08 / 63.48` | `70.04` | `66.30%` | `5.332 ms` | Superseded by Fused |
| **`IQ4_NL-exps-Fused` (`d3`)** | **`1,447.04 MiB`** | **`5,048 MiB`** | **`29,795.5 MiB`** | **`74.79 / 72.22 / 63.84`** | **`70.28`** | **`66.30%`** | **`5.335 ms`** | **WINNER (69.37 prod, 70.24% acc)** |
| `IQ4_NL-exps-Fused` (`d4`) | `1,447.04 MiB` | `5,046 MiB` | `29,799.1 MiB` | `71.29 / 63.36 / 59.61` | `64.75` | `53.59%` | `7.023 ms` | `d4` regressed |
| `IQ4_XS-IQ4_NL-exps` (`d3`) | `1,397.04 MiB` | `5,092 MiB` | `29,751.4 MiB` | `75.58 / 73.56 / 62.17` | `70.44` | `66.82%` | `5.332 ms` | Superseded by Fused |
| `IQ4_XS-IQ4_NL-Fused` (`d3`) | `1,397.04 MiB` | `5,098 MiB` | `29,745.4 MiB` | `76.14 / 73.69 / 62.01` | `70.61` | `66.82%` | `5.336 ms` | Runner-up (69.11 prod, 69.78% acc) |
| `IQ4_XS-IQ4_NL-Fused` (`d4`) | `1,397.04 MiB` | `5,096 MiB` | `29,748.6 MiB` | `71.39 / 73.84 / 59.61` | `68.28` | `58.31%` | `7.022 ms` | `d4` regressed |

---

## Step I2 — `rocprofv3` Decode Profile & RDNA 4 (`gfx1201`) `mmvq.cu` Acceleration

### Per-Verify-Step `ROCm0` GPU Kernel Breakdown (`DB33-Blend50` + `IQ4_NL-exps-Fused`, 22 steps/s)
- **Target GPU kernels (`22.65 ms/step`, 3,257 kernels):** `MMVQ_MOE` hot experts `6.58 ms` · dense `Q6_K` `4.17 ms` · dense `Q8_0` `3.72 ms` · elementwise/copy `2.43 ms` · `F32` `MMVF` `1.82 ms` · target `lm_head` `0.89 ms` · `quantize_q8_1` `0.79 ms` · `DeltaNet + ssm_conv` `0.69 ms` · MoE topk/reduce `0.46 ms` · HyperConnection `0.40 ms` · RMSNorm/RoPE `0.38 ms` · QSA FlashAttn/Indexer `0.34 ms`.
- **Draft GPU kernels (`4.71 ms/step`, 341 kernels = `process()` + 3× `draft()`):** shared `Q6_K` `lm_head` `2.47 ms` (3× `825 µs`, ~`662 GB/s`) · dense/attn/HC/shexp `1.09 ms` · `IQ4_NL` MoE `0.44 ms` · norms/misc `0.37 ms` · GPU top-k `0.27 ms` · FlashAttn `0.06 ms`.

### RDNA 4 (`gfx1201`) `mmvq.cu` Microbenchmark & End-to-End Impact (`18708eb`)
| Benchmark | Before (`0bdc3de`) | After (`18708eb`) | Gain | Parity |
| :--- | ---: | ---: | :---: | :--- |
| `MUL_MAT Q6_K` (`m=4096, k=14336, n=4`) | `70.24 µs` | **`57.41 µs`** | **+22.3%** | Bit-exact (`nwarps=1`) |
| `MUL_MAT Q8_0` (`m=4096, k=14336, n=4`) | `58.59 µs` | **`49.56 µs`** | **+18.2%** | Bit-exact (`nwarps=1`) |
| `MUL_MAT Q8_0` (`m=4096, k=14336, n=8`) | `107.79 µs` | **`79.32 µs`** | **+35.9%** | `test-backend-ops` PASS |
| `MUL_MAT_ID IQ4_XS` (`128×8, n=8`) | `81.85 µs` | **`51.41 µs`** | **+59.2%** | `test-backend-ops` PASS |
| `MUL_MAT_ID Q4_0` (`128×8, n=8`) | `81.11 µs` | **`53.42 µs`** | **+51.8%** | `test-backend-ops` PASS |
| `MUL_MAT_ID Q6_K` (`128×8, n=8`) | `133.35 µs` | **`71.56 µs`** | **+86.3%** | `test-backend-ops` PASS |
| **`DB33 1×64K` (`Q8_0` MTP)** | `73.53 / 70.80 / 62.82 t/s` | **`74.31 / 71.95 / 63.18 t/s`** | **`+0.78 / +1.15 / +0.36 t/s`** | **100% golden SHA-256** |
| **`DB33 1×64K` (`IQ4_NL-Fused` MTP)** | `74.79 / 72.22 / 63.84 t/s` | **`75.67 / 72.73 / 64.12 t/s`** | **`+0.88 / +0.51 / +0.28 t/s`** | **Bit-exact vs I1** |

*(Experiments tested & rejected: `nwarps=4` for `n=2..4` broke golden SHA-256 parity via K-reduction order; `rows_per_block=4` slightly regressed end-to-end `DB33` due to wave starvation on smaller `nrows=320..640` dense projections; bumping `GGML_SCHED_HOST_STAGE_MAX` from `512 KiB → 2 MiB` added a single-threaded `38.4 MiB/step` CPU memcpy that regressed 2-slot decode `95.52 → 93.57 t/s`.)*

---

## Step I3 & I4 — Full Profile Matrix (`DB33-Blend50` + `IQ4_NL-exps-Fused` MTP + `18708eb`)

| Profile | ZC Slots (`free_vram`) | Peak VRAM (`< 32,300`) | Host RSS (`<= 37.0`) | Synth Prefill (`962 / 7.7K / 47K / 125K`) | Synth Decode (`962 / 7.7K / 47K / 125K`) | Real-Workload Validation |
| :--- | :---: | ---: | ---: | :---: | :---: | :--- |
| **`speed-64k` (`1×64K`)** | **3-slot** (`5,048 MiB`) | **`29,797.6 MiB`** (`-1,197`) | `33.33 GiB` | `1,245 / 1,484 / 1,247` | **`75.67 / 72.73 / 64.12`** | **6/6 PASS: `70.12 t/s`** (peak `77.34`), coding `74.22 t/s` |
| **`ctx-128k` (`1×128K`)** | **3-slot!!** (`3,478 MiB`) | **`31,426.6 MiB`** (`-650`) | `33.52 GiB` | **`1,246 / 1,492 / 1,251 / 918`** | **`75.71 / 72.42 / 63.88 / 45.15`** | 8,645/8,645 zero-copy prefill |
| **`dual-2x64k` (`2×64K`, `warm=0`)** | **3-slot!!** (`3,428 MiB`) | **`31,407.8 MiB`** (`-644`) | `33.67 GiB` | **`1,250 / 1,493 / 1,250`** | **`76.06 / 72.65 / 63.38`** | **6/6 PASS: `69.79 t/s`**, 2-slot **`95.52`** (512g) / **`108.27`** (256g) |
| `dual-2x64k` (`warm=512 MiB`) | 3-slot (`2,958 MiB`) | `31,897.9 MiB` | `33.67 GiB` | `1,227` (42K park) | — | 2-slot `94.49 t/s` (not promoted) |
| `dual-2x64k` (`warm=768 MiB`) | 3-slot (`2,678 MiB`) | `32,160.0 MiB` | `33.68 GiB` | `1,226` (42K park) | — | 2-slot `96.52 t/s` (+1.0 within noise, -752 MiB headroom; not promoted) |

---

## Step I5 — Deployment, Regression & Cleanliness Audit

- **Production scripts & systemd service updated:** `scripts/launch_strata_disiri.sh` (defaults to `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf` with automatic fallback to `Q8_0`), `scripts/strata-disiri-llama.service` (+ `/home/asens/.config/systemd/user/strata-disiri-llama.service` reloaded), `scripts/switch_disiri_model.sh` (supports `switch_disiri_model.sh 125b [speed-64k|ctx-96k|ctx-128k|dual-2x64k]`), and `scripts/setup_llama_cpp.sh` (16 patches).
- **Live authenticated systemd smoke test:** Passed (`Health OK after 32s`, `3-slot ZC`, `free_vram = 5,048.0 MiB`, `content: 'OK'`, stopped cleanly afterward).
- **Full 3-gate regression (`tools/verify_strata_disiri.sh`) + `test-moe-cache-ops` (14/14):** Passed with exact golden SHA-256 parity.
- **Guardrails verified:** `--device ROCm0` only, legacy `disiri-llama-server.service` untouched (`inactive`), zero lingering `llama-*` processes, `90 GiB` free on `/` (`>= 25 GiB` floor, losing MTP test GGUFs removed), zero secrets in git.
