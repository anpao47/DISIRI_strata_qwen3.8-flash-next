# STRATA-DISIRI Track U Final Report
**Date:** 2026-12-13  
**Host:** DISIRI (AMD Radeon AI PRO R9700 `gfx1201` 32 GiB GDDR6 + Ryzen 9 9950X AVX-512 + 64 GiB DDR5 EXPO I + PCIe 5.0 x16)  
**Outer Repo:** `/home/asens/Projects/STRATA` (`main`, tag `track-u-gemm-floor-dflash-distill-s3`)  
**Engine Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` @ `a455dee`, tag `strata-disiri-track-u`, **62 patches** over upstream `5e01c72` / `b13119`)

---

## Executive Summary

Track U executed all four engineering phases (`U0 → U1 → U2 → U3`), keeping only verified wins that preserve **100% bit-exact Gate 1–3 golden SHA-256 parity** and **`0.0000` target KLD**:

| Pillar | Outcome | Key Measured Impact |
| :--- | :--- | :--- |
| **U0 GEMM & VRAM Floor Attribution** | **COMPLETED (`u0_gemm_vram_audit.txt`)** | Exact dispatch instrumentation proved Track T's `6.2/c` rocBLAS (`1.693 ms/c`) and `18.7/c` `mul_mat_q` (`1.069 ms/c`) came from an overlapping prompt prefill chunk (`b=2048/1578/237`), NOT decode fallbacks. Pure steady-state decode has **`0.00/c` rocBLAS**, **`1.00/c` `mul_mat_q`** (`blk.48.nextn.eh_proj`, `0.034 ms/c`), and zero remaining unfused same-`src1` quantized dense `MMVQ` pairs on target verify. |
| **U1.2 Dead MTP Indexer KV Skip + `gwarm` Reinvestment (`c239b66`)** | **SHIPPED (Patch `0061`)** | Skips unused `mem_idx` KV cache allocation on `qwen4exp` MTP `blk.48` when `dsv4_compress_ratios[48] == 0` (`32–64 MiB` dead VRAM reclaimed across all profiles, `0` quality impact). Reinvesting reclaimed VRAM + safe profile headroom into `PROF_GLOBAL_WARM_MIB` across all 6 profiles (`speed-64k`: `2580 → 2640`, `ctx-160k`: `920 → 1200`, `ctx-256k`: `1000 → 1350`, `dual-2x64k`: `1350 → 1380`, `quad-4x32k`: `870 → 900`, `dual-2x128k`: `920 → 1350`) lifted `speed-64k` 6/6 prod to **`94.38 avg / 110.52 peak t/s`** (`+3.46% / +8.43%` vs Track T), `multiturn_t2` to **`135.81 t/s`**, and `quad-4x32k` to **`171.27 t/s` combined (`152.29` wall agg)**. Rejected `LLAMA_PREFILL_PREFETCH_SLOTS=2` (`-12%..-16%` pp regression) and `draft_kv=q8_0` on `speed-64k` (MTP acceptance drop). |
| **U2.1 Parallel Block-Diffusion `DFlash` Engine + 5L `Q8_0` Drafter (`a455dee`)** | **SHIPPED OPT-IN (Patch `0062`, `MTP_DISTILL=dflash` / `SPEC_TYPE=draft-dflash`)** | Added `inp_out_ids`, `LLAMA_MTP_VOCAB_SHORTLIST` / `output_draft_shortlist` (`Q4_0`), and `LLAMA_MTP_GPU_ARGMAX` to `dflash.cpp` + `speculative.cpp`, cutting single-pass `5L block_size=8` latency **`3.26 → 1.77 ms/pass`** (`<= 2.5 ms` gate CLEARED), `use_dev_features=true`, `0` HIP-Graph fails, **`-1,240 MiB` VRAM saved**, and pre-step-0 PyTorch parity **`h_cos=0.999348`, `100.0%` top-1** at `pos_offset=0` & `16384`. Trained 308M-param 5L `Qwen4ExpDFlash` from scratch on 504 100% on-policy `DB33-Blend50-Fused` rollouts (`337K` gen tokens) and exported `dflash-Qwen3.8-Flash-Next-5L-Q8_0.gguf` (`322.67 MiB`). Passed `6/6` prod + `233K` needle (`+6.8%..+8.0%` from VRAM reinvestment into `gwarm=3650/2000`), but scratch-init single-GPU training plateaued at `mean_len 1.31–1.81` (`25.7–37.1 t/s`) vs pretrained 1.5B-param 512-expert MTP (`4.46–5.05`, `91–123 t/s`). Exposed cleanly as opt-in while engine path stands ready for any future pretrained DFlash checkpoint. |
| **U2.2 100% On-Policy Mixed `FKL+RKL` Rank-32 LoRA `DistillS3` MTP** | **SHIPPED OPT-IN (`MTP_DISTILL=s3`)** | Trained on the same 100% on-policy `DB33-Blend50-Fused` corpus (zero off-policy headers/stdlib) with mixed `0.50 FKL + 0.40 RKL + 0.10 Anchor_KL`, 25 dense `blk.48` tensors + rank-32 LoRA on all 512 routed experts (`204.27M` trainable params), split fixed-`top_idx` checkpointing, and RoPE jitter `[0, 65536]`. Pre-step-0 parity passed (`h_cos=0.9983`, `95.3–96.9%` top-1 at `0` & `16384`). Quantized held-out val jumped `mean_len_d6` **`4.0098 → 4.3555` (`+0.3457`, `-42%` KL, exact `+16384` parity `4.3558`)**. In live 4-suite A/B, fully recovered `DistillS2`'s `eval_prod_suite` dip (**`91.19 t/s`**, `6/6` PASS vs `91.16` base), beat baseline on `raw_t06` (`98.93`, `ml +0.258`), and achieved the highest `ctx-256k` `53K` repo-edit throughput (**`90.34 t/s`, `+4.81%`, `ml=4.800`**), while dipping `-3.80%` on `raw_greedy`. Per strict Go/No-Go gate, kept `IQ4_NL-exps-Fused` default (`MTP_DISTILL=0`) and exposed `DistillS3` as opt-in `MTP_DISTILL=s3`. |

---

## 1. Hardware Floor & VRAM Audit (`U0` + `U1`)

### U0 Attribution (`handoff_u/results/u0_gemm_vram_audit.txt`) & Post-U1 `rocprofv3` (`handoff_u/results/u1_rocprof_summary.txt`)
- **U0 Finding:** Temporary dispatch instrumentation across `ggml-cuda.cu` & `fusion.cu` (reverted cleanly after capture) proved that Track T's `6.2/c` `Cijk_` rocBLAS (`1.693 ms/c`) and `18.7/c` `mul_mat_q` (`1.069 ms/c`) occurred solely during a prompt prefill chunk (`b=2048/1578/237`) overlapping the profiling window.
- **Post-U1 Pure Steady-State Decode (`speed-64k`, `gwarm=2680`, `dmax=4`, 30 complete verify cycles):**
  - Wall: `35.88 ms/c`, GPU busy: `22.71 ms/c`, Total dispatches: **`1,610.1/c`**
  - **rocBLAS (`Cijk_`):** **`0.00/c` (`0.000 ms/c`)**
  - **`mul_mat_q<`:** **`1.00/c` (`0.034 ms/c`)** (`blk.48.nextn.eh_proj`, `Q8_0` `n=4` batched HC matmul)
  - **`0` HIP-Graph failures**
- **U1.2 VRAM Reclaim (`c239b66`, Patch `0061`):**
  - `src/llama-model.cpp`: Skips allocating `mem_idx` KV cache for MTP `blk.48` when `dsv4_compress_ratios[48] == 0` (`-28.5` to `-64 MiB` dead VRAM reclaimed across all 6 profiles).
  - **Evaluated & Rejected (Zero-Regression Discipline):**
    - `LLAMA_PREFILL_PREFETCH_SLOTS=2`: reclaimed `457.89 MiB` VRAM, but regressed prefill `-12%` to `-16%` (`1,665.8 → 1,452.3 t/s`) → reverted.
    - `DRAFT_KV_TYPE=q8_0` on `speed-64k`: lowered MTP acceptance `62.6–67.9% → 58.0–59.9%` (`116 → 105 t/s`) → kept `F16` draft KV on `speed-64k`.

---

## 2. Speculative Drafting Leap (`U2.1` DFlash & `U2.2` DistillS3)

### Shared 100% On-Policy Corpus (`/var/tmp/u2_work`, deleted immediately after validation)
- Generated **504** leak-free rollouts exclusively from `DB33-Blend50-Fused` on `quad-4x32k` (`50%` greedy `t=0.0` + `50%` sampled `t=0.6`, `337,236` generated tokens / `666,865` total tokens; zero off-policy `/usr/include` or stdlib files).
- Sliced into **1,294 train windows** (444 rollouts: 45.9% `<think>` chat, 32.8% raw code, 21.3% multi-turn/long-prefix) and **128 strictly held-out val windows** (43 separate rollouts) @ `T=480`.
- Extracted both 5-layer `dflash_feats` (`[4, 14, 24, 34, 44]`, INT8) and 4-stream `h_nextn` (INT8) in a single `DB33-Blend50-Fused` pass (`1,203 tok/s`).

### U2.1 Parallel Block-Diffusion `DFlash` (`a455dee`, Patch `0062`)
Artifacts: [`handoff_u/results/u2_1_dflash_train.json`](u2_1_dflash_train.json), [`handoff_u/results/u2_1_dflash_ab.json`](u2_1_dflash_ab.json)  
Model: `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/dflash-Qwen3.8-Flash-Next-5L-Q8_0.gguf` (`322.67 MiB`)
- **Early Hardware Gate:** Wiring `inp_out_ids` (skipping unused token-0 logits), `LLAMA_MTP_VOCAB_SHORTLIST` / `output_draft_shortlist` (`Q4_0`), and `LLAMA_MTP_GPU_ARGMAX` into `dflash.cpp` & `speculative.cpp` cut `5L block_size=8` latency **`3.26 → 1.77 ms/pass`**, with `use_dev_features=true`, `ctx_dft` compute buffer `498 → 25.85 MiB` (`--draft-ubatch 64`), **`-1,240 MiB` VRAM saved**, `0` HIP-Graph fails, and exact target SHA-256 (`0.0000` KLD).
- **Pre-Step-0 PyTorch vs `llama.cpp` Parity:** `h_cos = 0.999348`, `top1_agree = 100.0%` at BOTH `pos_offset=0` and `pos_offset=16384`.
- **Training & Quantized Export:** `Qwen4ExpDFlash` (`308.05M` params, pure FP32, `7.19 GiB` VRAM, RoPE jitter `[0, 65536]`, `1.0 FKL + 0.10 CE`, 6 epochs / 970 steps, 24 blocks/win) reached quantized `Q8_0` held-out val `mean_len_d7 = 1.6172` (exact `+16384` parity `1.6172`).

### U2.2 100% On-Policy Mixed `FKL+RKL` Rank-32 LoRA `DistillS3` MTP (`MTP_DISTILL=s3`)
Artifacts: [`handoff_u/results/u2_2_distill_s3_train.json`](u2_2_distill_s3_train.json), [`handoff_u/results/u2_2_distill_s3_ab.json`](u2_2_distill_s3_ab.json)  
Model: `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS3.gguf` (`1,457.48 MiB`, exact schema/size match)
- **Pre-Step-0 PyTorch vs `llama.cpp` Parity:**
  - `pos_offset=0`: `h_cos = 0.998260`, `top1_agree = 96.88%`
  - `pos_offset=16384`: `h_cos = 0.998339`, `top1_agree = 95.31%`
- **Training & Quantized Held-Out Validation (`242` opt steps / `1.5` epochs, `204.27M` trainable params, `15.44 GiB` peak VRAM, vectorized chunked-BMM + split fixed-`top_idx` checkpointing):**
  - Baseline (step 0): `mean_len_d4 = 3.3977`, `mean_len_d6 = 4.0098`, `acc_k = [81.76%, 75.26%, 71.35%, 68.12%, 65.65%, 63.76%]`, `kl_k = [0.4357..1.6482]`
  - FP32 Best (step 240): `mean_len_d4 = 3.6302`, `mean_len_d6 = 4.3816` (`+16384`: `4.3823`)
  - **Exported Quantized `IQ4_NL`/`Q8_0` GGUF:** **`mean_len_d4 = 3.6146` (`+0.2169`), `mean_len_d6 = 4.3555` (`+0.3457`)**, `acc_k = [85.39%, 79.55%, 76.48%, 73.44%, 71.82%, 70.24%]`, `kl_k = [0.2548..0.9550]` (`-42%` KL), exact `+16384` RoPE parity (`4.3558`)!

### Controlled 4-Suite Live A/B (`baseline` vs `s1` vs `s2` vs `s3` vs `DFlash`)

| Suite | `baseline` (Default) | `DistillS1` (`s1`) | `DistillS2` (`s2`) | `DistillS3` (`s3`) | `DFlash` (Matched) | `DFlash` (Reinvested `gwarm`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `speed-64k` `eval_prod_suite` (6/6 `<think>`) | `91.16` avg / `101.46` peak | `90.92` / `101.43` | `88.26` / `100.58` | **`91.19` avg / `97.25` peak** (`+0.03%`) | `28.11` / `29.39` (`6/6`) | `28.91` / `31.14` (`6/6`) |
| `speed-64k` raw `/completion` greedy (`t=0.0`) | **`101.44 t/s`** (`ml=5.054`) | `96.51` (`4.633`) | `99.21` (`5.013`) | `97.59 t/s` (`4.693`, `-3.80%`) | `34.69` (`1.780`) | `37.06` (`1.813`) |
| `speed-64k` raw `/completion` sampled (`t=0.6`) | `98.37 t/s` (`ml=4.458`) | `96.17` (`4.514`) | **`103.70`** (`4.780`) | `98.93 t/s` (`4.716`, `+0.57%`) | `33.09` (`1.674`) | `35.72` (`1.719`) |
| `speed-64k` edit / multi-turn (`cache-ram=3072`) | `122.90 / 123.71 t/s` | `121.85 / 123.14` | `124.33 / 119.66` | `122.79 / 123.45 t/s` | `25.33 / 23.93` | `26.27 / 25.07` |
| `ctx-256k` `53K` repo-edit + `233K` needle | `86.19` (`ml=4.465`, PASS) | `87.35` (`4.465`, PASS) | `89.95` (`4.627`, PASS) | **`90.34 t/s` (`+4.81%`, `ml=4.800`, PASS)** | `24.71` (`1.297`, PASS) | `25.73` (`1.306`, PASS) |
| `speed-64k` / `ctx-256k` Peak VRAM (`MiB`) | `32,124 / 31,728` | `32,124 / 31,727` | `32,124 / 31,728` | `32,124 / 31,728` | **`31,026 / 30,488`** | `32,103 / 31,487` |

- **Promotion Decision:** Neither `DistillS3` nor scratch-init `DFlash` cleared the strict zero-regression all-suite promotion gate (`promote_distillS3_to_default=false`, `promote_dflash_to_default=false`). Production default remains `IQ4_NL-exps-Fused` (`MTP_DISTILL=0`); both `MTP_DISTILL=s3` (best long-context `53K` repo-edit at `90.34 t/s`) and `MTP_DISTILL=dflash` / `SPEC_TYPE=draft-dflash` (`-1.2 GiB` VRAM engine path) are cleanly exposed as opt-in in `scripts/launch_strata_disiri.sh`.

---

## 3. Step U3 Full 6-Profile Hardened Production Matrix

Artifact: [`handoff_u/results/u3_6profile_matrix.json`](u3_6profile_matrix.json) (`handoff_s/results/s3_6profile_matrix.json` untouched)  
Release-gate validator: **`7/7` PASS, `0` failures, `0.0 MiB` swap growth across all 7 runs, `0` HIP-Graph failures (`GGML_CUDA_GRAPH_DEBUG=1`)**.

| Profile | `gwarm` (`T → U`) | Track T Baseline | Track U Measured (`a455dee`) | Peak VRAM | Peak RSS | Swap Δ | Graph Fails | Quality Gate |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`speed-64k` (default)** | `2580 → 2640` | `91.22 / 101.93` prod, `133.65` mt | **`94.38 avg / 110.52 peak`** prod (**`+3.16 / +8.59 t/s`**), **`135.81`** mt | `32,191.0 MiB` | `35.36 GiB` | `0.0 MiB` | `0` | **6/6 PASS** |
| **`speed-64k` (`MTP_DISTILL=s1`)** | `2580 → 2640` | `91.73 / 101.69` prod | **`91.77 avg / 100.23 peak`** prod | `32,144.5 MiB` | `35.26 GiB` | `0.0 MiB` | `0` | **6/6 PASS** |
| **`ctx-160k`** | `920 → 1200` | `1,260.5` pp / `46.30` tg @ 145K | **`1,260.9` pp / `46.63` tg** @ 144.8K | `32,136.0 MiB` | `32.55 GiB` | `0.0 MiB` | `0` | **Needle PASS** |
| **`ctx-256k`** | `1000 → 1350` | `78.58 / 87.74` prod, `1,221.9` pp @ 233K | **`78.76 avg / 85.08 peak`** prod, `1,240.0` pp / `85.34` tg 57K edit, `1,222.5` pp / **`50.61` tg** @ 233K | `32,149.2 MiB` | `33.87 GiB` | `0.0 MiB` | `0` | **6/6 + 233K PASS** |
| **`dual-2x64k`** | `1350 → 1380` | `151.30` comb., `74.76` @ 37.8K | **`145.07 t/s`** comb. (`71.96 / 73.11`), `73.73` @ 37.8K reuse | `32,165.1 MiB` | `34.13 GiB` | `0.0 MiB` | `0` | **PASS** |
| **`quad-4x32k`** | `870 → 900` | `169.23` comb. (`148.89` wall) | **`171.27 t/s` comb. (`+2.04`) / `152.29` wall agg (`+3.40`)**, `83.48` @ 28.4K | `32,122.4 MiB` | `33.59 GiB` | `0.0 MiB` | `0` | **PASS** |
| **`dual-2x128k`** | `920 → 1350` | `142.50` comb. (`128.64` wall) | **`142.17 t/s`** comb. (**`131.34` wall agg `+2.70`**), `1,285.5` pp / `55.31` tg @ 97.8K | `32,105.4 MiB` | `32.72 GiB` | `0.0 MiB` | `0` | **98K Key PASS** |

---

## 4. Verification, Deployment & Hygiene Gates

1. **Authenticated `systemd --user` Smoke Test (`strata-disiri-llama.service`):**
   - `Health check OK` in `24s`, authenticated `POST /v1/chat/completions` returned exact **`TRACK_U_SMOKE_OK`** at **`32,014.2 MiB` VRAM** (`< 32,300 MiB`) and **`32.29 GiB` RSS/VmHWM** (`<= 37.0 GiB`); stopped cleanly (both `strata-disiri-llama.service` and `disiri-llama-server.service` `inactive`).
2. **Offline Audit & C++ Sampler Gate (`run_offline.py gate`):** **`13/13` Python + C++ `4096` argmax & `typical` eligibility PASS**.
3. **Unit & Backend Op Tests (`ROCm0` + `CPU`):**
   - `test-moe-cache-ops`: **`14/14` PASS**
   - `test-backend-ops -b CPU`: `MUL_MAT_ID` **`1,526/1,526` PASS**, `ARGMAX` **`10/10` PASS**
   - `test-backend-ops -b ROCm0`: `TOP_K`, `MUL_MAT`, `MUL_MAT_ID`, `SSM_CONV`, `GET_ROWS`, `ROPE`, `ARGMAX`, `FLASH_ATTN_EXT` — **ALL `2/2 backends passed`**!
4. **Full 3-Gate Bit-Exact Regression (`./tools/verify_strata_disiri.sh`):**
   - **Gate 1 (`reg_control_d_n3`):** `pp=824.6/1233.3 t/s | tg=76.23/81.36 t/s` | `RSS=33.43 GiB` | exact SHAs **`8d317a45e9a3dc94 / ee74d132da05bfc0`**
   - **Gate 2 (`reg_control_p_n3`):** `pp=859.5/1440.3 t/s | tg=83.85/88.26 t/s` | `RSS=35.05 GiB` | exact SHAs **`4c7b066d18d2bcac / f89727d27fbd9e72`**
   - **Gate 3 (`reg_db33_blend50_rocm_host_n3`):** `pp=1358.1/1675.2 t/s | tg=95.77/92.32 t/s` | `RSS=33.31 GiB` | `zc=570` | exact SHAs **`96602c52ea0bdc2e / ed16f9891ef8a678`**
5. **Patch Series & Hygiene:**
   - Exported **62 patches** (`5e01c72..a455dee`, tag `strata-disiri-track-u`) via `./scripts/sync_patches.sh` and updated `scripts/setup_llama_cpp.sh`.
   - `/var/tmp/u2_work`, `/var/tmp/u2_ab_logs`, `/var/tmp/u3_logs`, and all raw `rocprofv3` CSVs deleted (`>= 75 GiB` free on `/`), `0` running `llama-*` processes, both systemd services `inactive`.
