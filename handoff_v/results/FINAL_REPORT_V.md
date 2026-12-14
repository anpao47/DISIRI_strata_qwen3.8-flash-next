# STRATA-DISIRI Track V Final Report
**Date:** 2026-12-13  
**Host:** DISIRI (AMD Radeon AI PRO R9700 `gfx1201` 32 GiB GDDR6 + Ryzen 9 9950X AVX-512 + 64 GiB DDR5 EXPO I + PCIe 5.0 x16)  
**Outer Repo:** `/home/asens/Projects/STRATA` (`main`, tag `track-v-engine-polish-distill-s4`)  
**Engine Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` @ `2a0f58b`, tag `strata-disiri-track-v`, **64 patches** over upstream `5e01c72` / `b13119`)

---

## Executive Summary

Track V executed all four engineering phases (`V0 → V1 → V2 → V3`), keeping only verified wins that preserve **100% bit-exact Gate 1–3 golden SHA-256 parity** and **`0.0000` target KLD**:

| Pillar | Outcome | Key Measured Impact |
| :--- | :--- | :--- |
| **V0 Roofline, Bubble & `220K` Split Attribution** | **COMPLETED (`v0_roofline_bubble_audit.txt`)** | Exposed two major hardware discoveries: (1) `llama_model_borrow_shared_tensors` borrowed `output` without borrowing `output_draft_shortlist`, so `qwen4exp`/`dflash` silently fell back to `Q6_K` (`328.8 µs/call`) while wasting `135.4 MiB` VRAM; (2) RDNA 4 `n=1` `MMVQ` left `6/8` warps idle on `MTP blk.48 ffn_down_exps` (`K=640`, `56.1 µs`, `164.3 GB/s`) and `3/8` warps idle at `K=2560`. Also proved MTP inter-step host gap `B1` is only `0.031 ms/c` (`< 1.5 ms/c`, no invasive loop surgery needed) and `220K` long-context CPU `cold_out` wait (`6.90 ms/c`) dominates all attention/indexer/top-k kernels combined (`3.10 ms/c`). |
| **V1.1 Borrow `output_draft_shortlist` + Bit-Exact RDNA 4 `MMVQ` `nwarps=2/5` & LDS Skip (`83522ad`)** | **SHIPPED (Patch `0063`)** | Fixed `output_draft_shortlist` cross-model borrow (`llama-model.cpp`, `qwen4exp.cpp`, `dflash.cpp`), trimmed idle warps (`nwarps=2` `small_k`, `nwarps=5` `halve_iters`) while preserving exact IEEE-754 reduction trees + `if constexpr (nwarps > 1)` LDS/barrier skip in `mmvq.cu`, and hoisted `get_int_b2(bq5_0->qh, 0)` in `vecdotq.cuh`. Cut `MTP draft lm_head` **`328.8 → 227.0 µs/call` (`-31.0%`, `625.4 GB/s` = `97.7%` GDDR6 peak!)**, `MTP blk.48 ffn_down_exps` **`56.1 → 20.0 µs/call` (`2.81×`, `461.0 GB/s`)**, `MTP blk.48 ffn_gate_up_exps` **`36.5 → 31.8 µs/call` (`-12.9%`, `579.6 GB/s`)**, `TGT mul_mat_vec_q_moe<Q5_0, 8>` **`63.7 → 61.7 µs/call` (`-3.1%`)**, total `draft-mtp` duration **`-20.9%`**, and GPU busy **`-2.94%`** (`23.79 → 23.09 ms/c`) with **100% bit-exact Gate 1–3 golden SHAs**. |
| **V1.2 `ADAPTIVE_WARM=1` Hardening & `lm_head` A/B** | **VERIFIED (`v1_2_ab_results.json`)** | Verified `PROF_DRAFT_LM_HEAD_Q4="q4_0"` beats both `off+gwarm2775` and `iq4_nl` on `speed-64k` `6/6` prod (`92.51` vs `91.42` / `91.31`), and `ctx-256k` `gwarm=1350` beats `1450`. Hardened `ADAPTIVE_WARM=1`: **20-turn `speed-64k` coding `+3.08%`** (`avg(5..20)` `90.79 → 93.59 t/s`, `max_ms=7.36 ms`, `1,825` swaps, `0.0 MiB` VRAM creep, `0` graph fails) and **4-turn `ctx-256k` `57K` repo-edit `+7.29%`** (`avg(2..4)` `72.11 → 77.37 t/s`, `max_ms=1.90 ms`, `0` graph fails). Kept opt-in (`ADAPTIVE_WARM=1`) due to CPU-vs-GPU 1-ULP greedy SHA divergence (`0.0000` KLD). |
| **V2.2 `DFlash` Importer & O(1) Hybrid N-Gram on `draft-dflash` (`2a0f58b`)** | **SHIPPED (Patch `0064` + `tools/export_dflash_gguf.py`)** | Created self-contained `tools/export_dflash_gguf.py` (PyTorch/safetensors → `Q8_0`/`F16`/`F32` `dflash` GGUF converter via `libggml-base.so`, `n_layer=4..8`, `block_size=8..16`, atomic write; passed `--self-test` & `--validate-gguf`). Wired `common_hybrid_flat_table` (`LLAMA_MTP_HYBRID_NGRAM=1`) onto `common_speculative_impl_draft_dflash` (`common/speculative.cpp`): **`DFlash` code-edit jumped `27.35 → 127.51 t/s` (`4.66×`, `ml 1.293 → 8.258`, `0` graph fails, exact greedy SHA `5102949e59e14f29`)**. |
| **V2.1 2.2M-Token 100% On-Policy `DistillS4` MTP** | **SHIPPED OPT-IN (`MTP_DISTILL=s4`)** | Scaled 100% on-policy `DB33-Blend50-Fused` corpus **`3.3×` over Track U** (`1,903` leak-free rollouts, `2.20M` total / `1.15M` gen tokens, `2,849` train + `192` strictly held-out 3-split val windows across `chat`, `raw_greedy`, `long16k`). Trained `204.27M` params (25 dense + rank-32 LoRA on 512 routed experts) with `0.45 FKL + 0.30 RKL + 0.25 Anchor_KL`, `K_UNROLL=3`, RoPE jitter `[0, 65536]`. Quantized `IQ4_NL`/`Q8_0` GGUF (`1,457.48 MiB`) cleared all 3 offline val splits (`gmean_d6` `4.1333 → 4.4935`, `val_raw_greedy` `4.9710 → 5.2388`, `val_long16k` `3.6406 → 4.1004`, exact `+16384` parity `4.4973`). In 4-suite live A/B, `DistillS4` is the strongest distilled draft (`+2.79%` / `+0.272 ml` on `raw_t06`, `+1.67%` on `53K` repo-edit, `+0.77%` net across 4 suites, recovering `raw_greedy` `ml` drop to `-0.02`), but did not clear the strict `>= +3%` zero-regression default gate; kept `IQ4_NL-exps-Fused` default and exposed `MTP_DISTILL=s4` opt-in. |

---

## 1. Roofline Audit & Pure-Engine Polish (`V0` + `V1`)

### V0 Roofline, Bubble & `220K` Split (`handoff_v/results/v0_roofline_bubble_audit.txt`)
- **Top-3 GPU kernel families (`speed-64k dmax=4`, `gwarm=2640`):** `mul_mat_vec_q_moe<` (`6.97 ms/c`), `mul_mat_vec_q<` (`6.70 ms/c`), `mul_mat_vec_q_multi<` (`3.26 ms/c`), totaling `71.2%` of GPU busy time (`23.79 ms/c`).
- **Host/Bubble Breakdown:**
  - `B1` MTP inter-step host gap: **`0.031 ms/c`** (target verify + CPU `cold_out` wait dominates `B2`/`B3` at `8.8+ ms/c`).
- **`ctx-256k @ 220,468` Tokens:** CPU `cold_out` wait (`6.90 ms/c`) is `2.2×` larger than all attention/indexer/top-k kernels combined (`3.10 ms/c`), confirming long-context attention is already near its hardware floor.

### V1.1 Bit-Exact Kernel Wins (`83522ad`, Patch `0063`) & Post-V1 `rocprofv3` (`handoff_v/results/v1_rocprof_summary.txt`)
- **Root-Cause Bug Fixed:** `llama_model_borrow_shared_tensors` in `src/llama-model.cpp` now borrows `output_draft_shortlist`, `output_draft_shortlist_head`, and `output_draft_shortlist_tail`, and `qwen4exp.cpp`/`dflash.cpp` check `out_src_model` consistently.
- **Bit-Exact RDNA 4 `mmvq.cu` + `vecdotq.cuh` Polish:**
  - Rejected Experiment V1.1-B (`has_ids && ncols_dst==1 -> mul_mat_vec_q_moe` + `n=5 nwarps=1/4`): passed `test-backend-ops`, but 1-warp vs 8-warp reduction changed Gate 3 `962` SHA by 1 ULP (`93a6da1a129b9a3c` vs `96602c52ea0bdc2e`) → abandoned immediately.
  - Shipped V1.1-C: `nwarps=2` (`small_k`) and `nwarps=5` (`halve_iters`) on RDNA 4 `n=1` (pruning only 100%-idle warps that accumulated `0.0f` → identical IEEE-754 reduction tree!), `if constexpr (nwarps > 1)` skipping dead LDS + `__syncthreads()`, and hoisted `get_int_b2(bq5_0->qh, 0)` in `vecdotq.cuh`.
- **Measured Post-V1 `rocprofv3` (`speed-64k dmax=4`, `gwarm=2640`, 30 pure steady-state cycles):**
  - `MTP draft lm_head shortlist (Q4_0, wg=(32,5))`: **`328.8 → 227.0 µs/call` (`-31.0%`, `625.4 GB/s` = `97.7%` GDDR6 peak)**
  - `MTP blk.48 ffn_down_exps (IQ4_NL, wg=(32,2))`: **`56.1 → 20.0 µs/call` (`2.81×`, `164.3 → 461.0 GB/s`)**
  - `MTP blk.48 ffn_gate_up_exps (IQ4_NL, wg=(32,5))`: **`36.5 → 31.8 µs/call` (`-12.9%`, `505.0 → 579.6 GB/s`)**
  - `TGT mul_mat_vec_q_moe<Q5_0, 8>`: **`63.7 → 61.7 µs/call` (`-3.1%`)**
  - Total `draft-mtp` dur (`bench_v.sh` 3-prompt): **`880.3 → 702.0 ms` (`-20.9%`)**
  - Steady-state decode (`prompt_n=550, pred_n=220`): **`98.61 → 100.40 t/s` (`+1.82%`)**, GPU busy **`23.79 → 23.09 ms/c` (`-2.94%`)**, `0.00/c` rocBLAS, `1.00/c` `mul_mat_q`, **`0` HIP-Graph failures**.

### V1.2 `ADAPTIVE_WARM=1` Hardening & `lm_head` A/B (`handoff_v/results/v1_2_ab_results.json`)
- `speed-64k` `6/6` `eval_prod_suite` `lm_head` A/B: `q4_0` (**`92.51 avg / 101.51 peak`, `6/6` PASS**) > `off+gwarm2775` (`91.42`) > `iq4_nl` (`91.31`) → `PROF_DRAFT_LM_HEAD_Q4="q4_0"` retained.
- `ctx-256k` `gwarm=1450` regressed Turn 1 (`80.54 → 69.52`) vs `1350` → `ctx-256k` remains `gwarm=1350`.
- `ADAPTIVE_WARM=1` vs `0` (`GGML_CUDA_GRAPH_DEBUG=1`):
  - **20-turn `speed-64k` coding:** `avg(1..20)` `91.39 → 93.42 t/s` (`+2.22%`), **`avg(5..20)` `90.79 → 93.59 t/s` (`+3.08%`)**, `20` rebalances, `max_ms = 7.36 ms` (`< 20 ms`), `1,825` swaps, `0.0 MiB` adaptive VRAM creep, `0` HIP-Graph fails.
  - **4-turn `ctx-256k` `57K` repo-edit:** `avg(1..4)` `74.22 → 78.09 t/s` (`+5.21%`), **`avg(2..4)` `72.11 → 77.37 t/s` (`+7.29%`)**, `max_ms = 1.90 ms`, `0` HIP-Graph fails.
  - Kept opt-in (`ADAPTIVE_WARM=1`) because CPU AVX-512 vs GPU HIP expert execution introduces 1-ULP accumulation differences across turns (`1/20` exact greedy SHA parity on turns 2..20, `0.0000` KLD).

---

## 2. Speculative Drafting (`V2.1` DistillS4 & `V2.2` DFlash Importer + Hybrid N-Gram)

### V2.2 `tools/export_dflash_gguf.py` & `draft-dflash` Hybrid N-Gram (`2a0f58b`, Patch `0064`)
Artifact: [`handoff_v/results/v2_2_dflash_hybrid_ngram.json`](v2_2_dflash_hybrid_ngram.json)
- Created `/home/asens/Projects/STRATA/tools/export_dflash_gguf.py`: self-contained PyTorch / safetensors → `Q8_0`/`F16`/`F32` `dflash` GGUF converter using `libggml-base.so` (supports `n_layer=4..8`, `block_size=8..16`, `target_layers`, SWA metadata, shape/NaN validation, atomic write). Verified with `--self-test` and `--validate-gguf` on `dflash-Qwen3.8-Flash-Next-5L-Q8_0.gguf`.
- Hoisted `common_hybrid_flat_table` in `common/speculative.cpp` and wired `LLAMA_MTP_HYBRID_NGRAM=1` onto `common_speculative_impl_draft_dflash` (zero impact on `draft-mtp`):
  - `DFlash hngram=0`: `27.35 t/s` (`ml=1.293`, `116 / 2,757`, `0` graph fails, SHA `5102949e59e14f29`)
  - **`DFlash hngram=1`:** **`127.51 t/s` (`4.66×`, `ml=8.258`, `450 / 615`, `0` graph fails, exact SHA `5102949e59e14f29`)**

### V2.1 2.2M-Token 100% On-Policy `DistillS4` MTP (`MTP_DISTILL=s4`)
Artifacts: [`handoff_v/results/v2_1_distill_s4_train.json`](v2_1_distill_s4_train.json), [`handoff_v/results/v2_1_distill_s4_ab.json`](v2_1_distill_s4_ab.json)  
Model: `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS4.gguf` (`1,457.48 MiB`, exact schema/size match)
- **Corpus (`/var/tmp/v2_work`, deleted immediately after export):** Generated **1,903** leak-free 100% on-policy `DB33-Blend50-Fused` rollouts (`1,152,397` gen / `2,196,799` total tokens, `3.3×` Track U) → `2,849` train windows (`1,661` rollouts: `909` chat, `706` raw greedy, `514` raw `t=0.6`, `720` long-prefix) + `192` strictly held-out 3-split val windows (`111` separate rollouts: `64` `val_chat`, `64` `val_raw_greedy`, `64` `val_long16k`).
- **Pre-Step-0 Parity:** Target head top-1 `100.00%`; `pos_offset=0`: `h_cos=0.999374`, `top1=96.83%`; `pos_offset=16384`: `h_cos=0.999331`, `top1=95.24%`.
- **Training & Quantized Held-Out Validation (`474` opt steps / `1.0` epoch, `204.27M` trainable params = 25 dense + rank-32 LoRA on 512 routed experts, `0.45 FKL + 0.30 RKL + 0.25 Anchor_KL`, `K_UNROLL=3`, `15.20 GiB` peak VRAM, `240.1 min`):**
  - Step 0 baseline: `gmean_d6 = 4.1333` (`chat = 3.9018`, `raw_greedy = 4.9710`, `long_16k = 3.6406`)
  - Best FP32 (step 474): `gmean_d6 = 4.5268` (`chat = 4.2606`, `raw_greedy = 5.2489`, `long_16k = 4.1479`)
  - **Exported Quantized `IQ4_NL`/`Q8_0` GGUF:** **`gmean_d6 = 4.4935` (`+0.3602` vs step-0, `+16384: 4.4973`)**, `val_chat = 4.2238` (`+0.322`), **`val_raw_greedy = 5.2388` (`+0.268`, zero-regression gate cleared!)**, **`val_long16k = 4.1004` (`+0.460`, `+16384: 4.0999`)**.

### Controlled 4-Suite Live A/B (`baseline` vs `DistillS1–S4`)

| Suite | `baseline` (Default) | `DistillS1` (`s1`) | `DistillS2` (`s2`) | `DistillS3` (`s3`) | `DistillS4` (`s4`) | `S4 vs base` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `speed-64k` `eval_prod_suite` (6/6 `<think>`) | `92.63` avg / `103.19` peak | **`94.25` / `103.20`** | `89.58` / `98.98` | `92.09` / `100.02` | `92.48` avg / `102.09` peak (`6/6`) | `-0.16%` |
| `speed-64k` raw `/completion` greedy (`t=0.0`) | **`103.76 t/s`** (`ml=5.074`) | `97.90` (`4.748`) | `101.23` (`4.814`) | `99.62` (`4.835`) | `102.47 t/s` (`ml=5.054`) | `-1.24%` (`-0.020 ml`) |
| `speed-64k` raw `/completion` sampled (`t=0.6`) | `100.73 t/s` (`ml=4.526`) | `96.44` (`4.244`) | `103.71` (`4.784`) | `99.47` (`4.376`) | **`103.54 t/s`** (**`ml=4.798`**) | **`+2.79%` (`+0.272 ml`)** |
| `speed-64k` edit / multi-turn (`cache-ram=3072`) | `124.27 / 125.66 t/s` | `121.92 / 126.00` | `124.59 / 122.93` | **`127.57 / 127.88`** | `126.22 / 122.55 t/s` | `+1.57% / -2.47%` |
| `ctx-256k` `53K` repo-edit + `233K` needle | `91.96` (`ml=5.818`, PASS) | `90.77` (`4.923`, PASS) | **`96.66`** (`6.194`, PASS) | `94.66` (`5.908`, PASS) | **`93.50 t/s`** (`5.818`, PASS) | **`+1.67%`** |
| **Net 4-Suite Avg vs Baseline** | `0.00%` | — | — | `-0.72%` | **`+0.77%`** | **`promote=false`** |

- **Promotion Decision:** `DistillS4` outperformed `DistillS3` on `eval_prod_suite`, `raw_greedy` (`+2.86%`), and `raw_t06` (`+4.09%`), achieving `+0.77%` net across the 4 suites and recovering `raw_greedy` `mean_len` from `S1/S3`'s `-0.33/-0.24` down to `-0.020`, while hitting the highest sampled `t=0.6` `mean_len` (`4.798`, `+0.272`). Because it did not clear Track V's strict `>= +3%` / zero-regression default promotion gate, **`IQ4_NL-exps-Fused` (`MTP_DISTILL=0`) remains default** and **`DistillS4` is exposed cleanly as opt-in `MTP_DISTILL=s4`**.

---

## 3. Step V3 Full 6-Profile Hardened Production Matrix

Artifact: [`handoff_v/results/v3_6profile_matrix.json`](v3_6profile_matrix.json) (`s3` and `u3` matrices untouched)  
Release-gate validator: **`7/7` PASS, `0` failures, `0.0 MiB` swap growth across all 7 runs, `0` HIP-Graph failures (`GGML_CUDA_GRAPH_DEBUG=1`)**.

| Profile | Track U Baseline (`a455dee`) | Track V Measured (`2a0f58b`) | Peak VRAM | Peak RSS | Swap Δ | Graph Fails | Quality Gate |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`speed-64k` (default)** | `94.38 / 110.52` prod, `114.86 / 135.81` edit/mt | **`92.69 avg / 103.47 peak`** prod, **`125.80` edit (`+9.5%`) / `134.87` mt** | `32,193.7 MiB` | `35.34 GiB` | `0.0 MiB` | `0` | **6/6 PASS** |
| **`speed-64k` (`MTP_DISTILL=s1`)** | `91.77 / 100.23` prod | **`94.59 avg / 103.12 peak`** prod (**`+3.07%`**) | `32,148.8 MiB` | `35.24 GiB` | `0.0 MiB` | `0` | **6/6 PASS** |
| **`ctx-160k`** | `1,260.9` pp / `46.63` tg @ 145K | **`1,258.9` pp / `46.80` tg** @ 144.8K | `32,139.5 MiB` | `32.54 GiB` | `0.0 MiB` | `0` | **Needle PASS** |
| **`ctx-256k`** | `78.76 / 85.08` prod, `85.34` 57K edit, `50.61` @ 233K | **`81.17 avg / 85.96 peak`** prod (**`+3.06%`**), **`92.78` 57K edit (`+8.72%`)**, `1,221.3` pp / **`50.81` tg** @ 233K | `32,151.7 MiB` | `33.85 GiB` | `0.0 MiB` | `0` | **6/6 + 233K PASS** |
| **`dual-2x64k`** | `145.07` comb., `73.73` @ 37.8K | **`145.48 t/s`** comb. (`72.46 / 73.02`), **`78.15` @ 37.8K reuse (`+5.99%`)** | `32,163.7 MiB` | `34.09 GiB` | `0.0 MiB` | `0` | **PASS** |
| **`quad-4x32k`** | `171.27` comb. (`152.29` wall), `83.48` @ 28.4K | **`177.66 t/s` comb. (`+3.73%`) / `156.33` wall agg (`+2.65%`)**, **`94.45` @ 28.4K (`+13.14%`)** | `32,124.6 MiB` | `33.56 GiB` | `0.0 MiB` | `0` | **PASS** |
| **`dual-2x128k`** | `142.17` comb., `55.31` @ 97.8K | **`147.33 t/s` comb. (`+3.63%`)**, `1,284.5` pp / **`75.78` tg @ 97.8K (`+37.0%`)** | `32,110.4 MiB` | `32.73 GiB` | `0.0 MiB` | `0` | **98K Key PASS** |

---

## 4. Verification, Deployment & Hygiene Gates

1. **Authenticated `systemd --user` Smoke Test (`strata-disiri-llama.service`):**
   - `Health check OK`, authenticated `POST /v1/chat/completions` returned exact **`TRACK_V_SMOKE_OK`** at **`30,494.9 MiB` VRAM** (`< 32,300 MiB`) and **`34 GiB` Host RAM used** (`<= 37.0 GiB`); stopped cleanly (both `strata-disiri-llama.service` and `disiri-llama-server.service` `inactive`).
2. **Offline Audit & C++ Sampler Gate (`run_offline.py gate`):** **`13/13` Python + C++ `4096` argmax & `typical` eligibility PASS**.
3. **Engine Unit Tests (`2a0f58b`):**
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops`: **`14/14` PASS**.
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops test -b CPU -o MUL_MAT_ID,ARGMAX`: **`OK`**.
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops test -b ROCm0 -o TOP_K,MUL_MAT,MUL_MAT_ID,SSM_CONV,GET_ROWS,ROPE,ARGMAX,FLASH_ATTN_EXT`: **`10,492/10,492` PASS**.
4. **Full 3-Gate Bit-Exact Regression (`./tools/verify_strata_disiri.sh`):** **`ALL STRATA-DISIRI REGRESSION GATES PASSED`**:
   - Gate 1 (`reg_control_d_n3`): `pp=814.5/1308.6`, `tg=81.44/90.00 t/s`, `RSS=33.41 GiB`, `sha=8d317a45e9a3dc94/ee74d132da05bfc0`
   - Gate 2 (`reg_control_p_n3`): `pp=856.5/1437.7`, `tg=81.42/88.46 t/s`, `RSS=35.09 GiB`, `sha=4c7b066d18d2bcac/f89727d27fbd9e72`
   - Gate 3 (`reg_db33_blend50_rocm_host_n3`): `pp=1080.6/1604.8`, `tg=96.30/94.13 t/s`, `RSS=33.36 GiB`, `sha=96602c52ea0bdc2e/ed16f9891ef8a678`, `zc=570`
5. **Patch Stack & Hygiene:**
   - Engine tagged `strata-disiri-track-v` (`2a0f58b`, **64 patches** exported via `./scripts/sync_patches.sh` into `patches/llama.cpp/`, `scripts/setup_llama_cpp.sh` updated).
   - Deleted `/var/tmp/v2_work`, `/var/tmp/v3_logs`, `/var/tmp/v2_ab_logs`, all raw `rocprofv3` CSVs, and temporary `.server.log` files (`>= 73 GiB` free on `/`).
   - `0` running `llama-*` processes, both `systemd --user` services `inactive`, zero secrets or binary artifacts staged.
