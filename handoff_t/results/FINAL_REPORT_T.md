# STRATA-DISIRI Track T Final Report
**Date:** 2026-12-13  
**Host:** DISIRI (AMD Radeon AI PRO R9700 `gfx1201` 32 GiB GDDR6 + Ryzen 9 9950X AVX-512 + 64 GiB DDR5 EXPO I + PCIe 5.0 x16)  
**Outer Repo:** `/home/asens/Projects/STRATA` (`main`, tag `track-t-dense-fusion-spec-beam-distill-s2`)  
**Engine Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` @ `7cb0139`, tag `strata-disiri-track-t`, **60 patches** over upstream `5e01c72` / `b13119`)

---

## Executive Summary

Track T executed a scoped pre-track correctness hardening pass (`42d25f1`, Patch `0058`) followed by all four engineering phases (`T0 → T1 → T2 → T3`), keeping only verified wins that preserve **100% bit-exact Gate 1–3 golden SHA-256 parity** and **`0.0000` target KLD**:

| Pillar | Outcome | Key Measured Impact |
| :--- | :--- | :--- |
| **Pre-Track Hardening (`42d25f1`, `d55f4f0`)** | **SHIPPED (Patch `0058`)** | Fixed greedy GPU argmax eligibility (`common_sampler_is_pure_greedy`), hybrid draft hard cap (`std::min(n_draft_max, n_max)`), dynamic global warm `n_cold`, `pack_dual_band.py` padding alignment, `profile_experts.py` validation, `watch_ngram_corpus.py` content hashing, and hardened `run_s3_matrix.py` continuous VRAM/RSS/swap/boolean release gate (`13/13` offline + C++ sampler gate). |
| **T1.1 Sibling Dense `MMVQ` Pair/Triple Fusion (`1a67456`)** | **SHIPPED (Patch `0059`)** | Bit-exact 2/3-way `mul_mat_vec_q_multi` (`Q6_K`/`Q8_0`) fusing QSA `wq+wk+wv`, shared-expert `gate+up`, and `hc_down+hc_inject` (`-82` dispatches/cycle, `2,883/2,883` `MUL_MAT` PASS). |
| **T1.2 Host Boundary Audit** | **AUDITED / NO-GO** | Audited remaining `k_scatter_h2d_batch` BGap and tested `LLAMA_MTP_MAPPED_SYNC`; flat within noise -> cleanly reverted. |
| **T1.3 RDNA 4 `MMVQ n<=12` Unlock & `mul_mat_vec_q_moe rpb=4/8` (`7cb0139`)** | **SHIPPED (Patch `0060`)** | Unlocked RDNA 4 dense `MMVQ` `ne11 <= 12` & multi-token fusion `3..12`; 8-config sweep locked **`rpb=4` (wide-K `>1024`) + `rpb=8` (short-K `<=1024`)** with VGPR-safe `#pragma unroll` selection and bounds guards. Slashed `mul_mat_vec_q_moe` **`8.03 → 6.128 ms/c` (`-23.7%`)**; lifted `speed-64k dmax=4` to **`115.19 / 108.92 / 116.13 t/s` (`+2.68 t/s` avg)**, `quad-4x32k` to **`169.23 t/s` (`+5.30 t/s`)**, and `dual-2x128k` to **`142.50 t/s` (`+7.74 t/s`)**. |
| **T2.1 Forked 2-Branch Speculative Beam (`LLAMA_MTP_SPEC_BRANCHES=2`)** | **EVALUATED / REVERTED (NO-GO)** | Full lossless GDN+QSA dual-branch verification implemented & swept across 5 configs (`t2_1_spec_beam_ab.json`). Rescued ~21% of forks (`mean_len 3.52 → 3.88`, `+10.2%`), **but** RDNA 4 `n=10` MoE+GDN verify cost (`+38–40%`) + dual-shape graph reallocs caused **`-20.2%` to `-29.4%`** net decode regression (`110.95 → 78.31–88.50 t/s`). Cleanly reverted to `7cb0139`. |
| **T2.2 RoPE-Jittered Balanced `DistillS2` MTP** | **SHIPPED OPT-IN (`MTP_DISTILL=s2`)** | Pure-FP32 EAGLE-3 `k=1..6` distillation on balanced leak-free corpus (`2,048` train / `130` val: 40% `<think>`, 40% raw code, 20% `2K–6K` long-prefix) with RoPE jitter `[0, 65536]` & base-MTP anchor KL (`λ=0.08`). Quantized held-out val jumped `mean_len_d6` **`3.4415 → 4.1285` (`+0.687`, identical at `+16384`)**. In 4-suite live A/B, won sampled `t=0.6` raw coding (**`103.29 t/s`, `+5.05%` vs base / `+7.3%` vs S1**) and `53K` repo-edit (**`90.09 t/s`, `+3.71%`, `ml 3.34 → 4.68`**), while `baseline` stayed faster on greedy `eval_prod_suite` (`90.88` vs `88.45`) and raw greedy (`101.14` vs `99.15`). Kept `baseline` default (`MTP_DISTILL=0`), exposed `DistillS2` as opt-in `MTP_DISTILL=s2`. |

---

## 1. Hardware Floor Squeeze (`T0` + `T1.1` + `T1.3`)

### Post-T1 `rocprofv3` Kernel Profile (`speed-64k dmax=4`, `7cb0139` vs Track S `fc09103`)
Artifact: [`handoff_t/results/t1_rocprof_summary.txt`](t1_rocprof_summary.txt)
- **`mul_mat_vec_q_moe` (`rpb=4` wide-K / `rpb=8` short-K):** **`8.03 → 6.128 ms/c` (`-23.7%`)** across `122` dispatches/cycle.
- **Dense `MMVQ` dispatches:** **`420.4 → 333.9/c` (`-86.5/c`)** (`277.9` single + `56.0` fused pair/triple `mul_mat_vec_q_multi`).
- **T1.3 8-Config `rpb` Sweep:** Tested `1:0, 2:0, 4:0, 8:0, 2:4, 4:2, 2:8, 4:8`; `4:8` (`rpb=4` for `K > 1024`, `rpb=8` for `K <= 1024`) won both `speed-64k` (`113.41 t/s` avg across `512/4K/24K`, `+2.68 t/s` over T0 `110.73`) and `quad-4x32k` (`174.36 t/s` combined / `155.58 t/s` wall agg in `t1_3_final`, `+4.47 t/s` over `rpb=2`).

---

## 2. Speculative Yield Experiments (`T2.1` & `T2.2`)

### T2.1 Forked 2-Branch Speculative Beam — Verified NO-GO
Artifact: [`handoff_t/results/t2_1_spec_beam_ab.json`](t2_1_spec_beam_ab.json)
- Matched `gwarm=2400` A/B (`b1` vs 5 `b2` margin/pos/`dmax` configs):
  - Best acceptance config (`m=2.5, p=1, dmax=4`): `118` forks, `25` alternate-branch rescues (~21%), `mean_len` `3.52 → 3.88` (`+10.2%`).
  - Net decode throughput: **`110.95 → 78.31 t/s` (`-29.4%`)** (`m=1.0, p=0`: `88.50 t/s`, `-20.2%`), peak VRAM `+400 MiB`, graph reallocs `32 → 74..166`.
  - **Root cause:** On RDNA 4 hybrid GDN+MoE, verifying `n=10` tokens (2 branches × 5) costs `+38–40%` verify time (2× MoE expert-token matvecs + 2× GDN state updates) plus dual-shape graph cache thrashing, making `+10.2%` acceptance gain strictly below breakeven. All T2.1 engine changes were cleanly reverted.

### T2.2 RoPE-Jittered Balanced `DistillS2` MTP (`MTP_DISTILL=s2`)
Artifacts: [`handoff_t/results/t2_2_distill_s2_train.json`](t2_2_distill_s2_train.json), [`handoff_t/results/t2_2_distill_s2_ab.json`](t2_2_distill_s2_ab.json)  
Model: `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS2.gguf` (`1,457.48 MiB`, exact schema/size match to base `IQ4_NL-exps-Fused`)

- **Pre-Step-0 PyTorch vs `llama.cpp` Parity:**
  - `pos_offset=0`: `h_cos = 0.999507`, `top1 = 98.43%`
  - `pos_offset=16384`: `h_cos = 0.999534`, `top1 = 98.95%`
  - Per-stream-row INT8 `h_nextn` round-trip: `cos = 0.999735`, `100.00%` teacher top-1 agreement
- **Training & Quantized Held-Out Validation (`384` steps / `1.5` epochs, `2,048` train / `130` val windows @ `T=480`, `20.86 GiB` peak VRAM):**
  - Baseline (step 0): `mean_len_d4 = 3.1223`, `mean_len_d6 = 3.4415` (`kl = [0.594, 1.356, 2.012, 2.632, 3.202, 3.786]`)
  - FP32 Best (step 384): `mean_len_d4 = 3.5048`, `mean_len_d6 = 4.1661` (identical at `native` and `+16384`)
  - **Exported Quantized `IQ4_NL`/`Q8_0` GGUF:** **`mean_len_d4 = 3.4831` (`+0.361`), `mean_len_d6 = 4.1285` (`+0.687`)**, `kl = [0.338, 0.668, 0.909, 1.095, 1.249, 1.378]` (`-43%` to `-64%`), identical at both `native` and `+16384`!
- **Controlled 4-Suite Live A/B (`baseline` vs `DistillS1` vs `DistillS2`):**

| Suite | `baseline` (Default) | `DistillS1` (`s1`) | `DistillS2` (`s2`) |
| :--- | ---: | ---: | ---: |
| `speed-64k` `eval_prod_suite` (6/6 `<think>`) | **`90.88` avg / `101.52` peak** (`6/6`) | **`91.37` avg / `101.53` peak** (`6/6`) | `88.45` avg / `100.74` peak (`6/6`) |
| `speed-64k` raw `/completion` greedy (`t=0.0`) | **`101.14 t/s`** (`ml=5.054`) | `96.44 t/s` (`ml=4.633`) | `99.15 t/s` (`ml=5.013`) |
| `speed-64k` raw `/completion` sampled (`t=0.6`) | `98.32 t/s` (`ml=4.458`) | `96.26 t/s` (`ml=4.514`) | **`103.29 t/s` (`+5.05%`, `ml=4.780`)** |
| `speed-64k` edit / multi-turn (`cache-ram=3072`) | `124.06 / 123.69 t/s` | `122.39 / 123.46 t/s` | `124.18 / 119.98 t/s` |
| `ctx-256k` `53K` repo-edit + `233K` needle | `86.87 t/s` (`ml=3.339`, **PASS**) | **`95.24 t/s`** (`ml=6.194`, **PASS**) | **`90.09 t/s` (`+3.71%`, `ml=4.683`, PASS)** |

---

## 3. Step T3 Full 6-Profile Hardened Production Matrix

Artifact: [`handoff_t/results/t3_6profile_matrix.json`](t3_6profile_matrix.json)  
Release-gate validator: **`7/7` PASS, `0` failures, `0.0 MiB` swap growth across all 7 runs, `0` HIP-Graph failures (`GGML_CUDA_GRAPH_DEBUG=1`)**.

| Profile | Track S Baseline | Track T Measured (`7cb0139`) | Delta | Peak VRAM | Peak RSS | Swap Δ | Graph Fails | Quality Gate |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`speed-64k` (default)** | `89.78 / 99.29` prod | **`91.22 avg / 101.93 peak`** prod; `123.31 / 133.65` edit/multi-turn | **`+1.44 / +2.64 t/s`** | `32,152.8 MiB` | `35.34 GiB` | `0.0 MiB` | `0` | **6/6 PASS** |
| **`speed-64k` (`MTP_DISTILL=s1`)** | `90.49 / 97.64` prod | **`91.73 avg / 101.69 peak`** prod | **`+1.24 / +4.05 t/s`** | `32,106.9 MiB` | `35.25 GiB` | `0.0 MiB` | `0` | **6/6 PASS** |
| **`ctx-160k`** | `1,263.0` pp @ 145K | **`1,260.5` pp / `46.30` tg** @ 144.8K | parity | `31,854.7 MiB` | `32.56 GiB` | `0.0 MiB` | `0` | **Needle PASS** |
| **`ctx-256k`** | `76.41 / 84.74` prod, `1,224.6` pp @ 233K | **`78.58 avg / 87.74 peak`** prod, `90.72` 57K edit, `1,221.9` pp / `50.37` tg @ 233K | **`+2.17 / +3.00 t/s`** prod | `31,850.7 MiB` | `33.89 GiB` | `0.0 MiB` | `0` | **6/6 + 233K PASS** |
| **`dual-2x64k`** | `151.06` comb. 2-slot | **`151.30 t/s`** comb. (`75.23 / 76.07`), `74.76` @ 37.8K reuse | `+0.24 t/s` | `32,165.4 MiB` | `34.13 GiB` | `0.0 MiB` | `0` | **PASS** |
| **`quad-4x32k`** | `163.93` comb. 4-slot | **`169.23 t/s`** comb. (`148.89` wall agg), `84.39` @ 28.4K reuse | **`+5.30 t/s` (`+3.2%`)** | `32,157.4 MiB` | `33.59 GiB` | `0.0 MiB` | `0` | **PASS** |
| **`dual-2x128k`** | `134.76` comb. 2-slot | **`142.50 t/s`** comb. (`128.64` wall agg), `1,286.1` pp / `72.21` tg @ 97.8K | **`+7.74 t/s` (`+5.7%`)** | `31,671.7 MiB` | `32.73 GiB` | `0.0 MiB` | `0` | **98K Key PASS** |

---

## 4. Verification & Deployment Gates

1. **Authenticated `systemd --user` Smoke Test (`strata-disiri-llama.service`):**
   - `HEALTH_OK` in `30s`, authenticated `POST /v1/chat/completions` returned exact `TRACK_T_SMOKE_OK` at **`31,976.0 MiB` VRAM** and **`32.28 GiB` RSS/VmHWM**; stopped cleanly (both `strata-disiri-llama.service` and `disiri-llama-server.service` `inactive`).
2. **Offline Audit & C++ Sampler Gate (`run_offline.py gate`):** **`13/13` Python + C++ `4096` argmax & `typical` eligibility PASS**.
3. **Unit & Backend Op Tests (`ROCm0` + `CPU`):**
   - `test-moe-cache-ops`: **`14/14` PASS**
   - `test-backend-ops -b CPU`: `MUL_MAT_ID` **`1,526/1,526` PASS**, `ARGMAX` **`10/10` PASS**
   - `test-backend-ops -b ROCm0`: `TOP_K`, `MUL_MAT` (`2,883/2,883`), `MUL_MAT_ID` (`1,518/1,518`), `SSM_CONV`, `GET_ROWS`, `ROPE`, `ARGMAX`, `FLASH_ATTN_EXT` (`4,516/4,516`) — **ALL `2/2 backends passed`**!
4. **Full 3-Gate Bit-Exact Regression (`./tools/verify_strata_disiri.sh`):**
   - **Gate 1 (`reg_control_d_n3`):** `pp=763.9/1299.2 t/s | tg=81.21/91.20 t/s` (`+1.48/+1.52 t/s` vs Track S) | `RSS=33.41 GiB` | exact SHAs **`8d317a45e9a3dc94 / ee74d132da05bfc0`**
   - **Gate 2 (`reg_control_p_n3`):** `pp=859.5/1434.4 t/s | tg=84.09/88.61 t/s` (`+0.56/+1.03 t/s` vs Track S) | `RSS=34.94 GiB` | exact SHAs **`4c7b066d18d2bcac / f89727d27fbd9e72`**
   - **Gate 3 (`reg_db33_blend50_rocm_host_n3`):** `pp=1356.2/1672.9 t/s | tg=95.85/93.48 t/s` (`+2.72/+2.12 t/s` vs Track S) | `RSS=33.16 GiB` | `zc=570` | exact SHAs **`96602c52ea0bdc2e / ed16f9891ef8a678`**
5. **Patch Series & Hygiene:**
   - Exported **60 patches** (`5e01c72..7cb0139`, tag `strata-disiri-track-t`) via `./scripts/sync_patches.sh`.
   - `/var/tmp/t2_2_work` deleted (`~79 GiB` free on `/`), `0` running `llama-*` processes, both systemd services `inactive`.
