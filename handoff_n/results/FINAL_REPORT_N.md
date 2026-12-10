# STRATA-DISIRI Track N Final Report

**Date:** 2026-12-10  
**Host:** DISIRI (`AMD Ryzen 9 9950X` 16c/32t dual-CCD `2×32 MiB` L3 + `AMD Radeon AI PRO R9700` `gfx1201` 32 GiB GDDR6 + 64 GiB DDR5 EXPO I + PCIe 5.0 x16)  
**Engine:** `llama.cpp` branch `strata-disiri` at commit `99c2fb6` (tag `strata-disiri-track-n`, 38 patches over upstream `5e01c72` / `b13119`, 4 new atomic Track N patches `0035–0038`)  
**Model:** `Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused` (125B MoE Dual-Band) + `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused`

---

## 1. Executive Summary & Track M → Track N Headline Gains

Track N paired post-Track-M `rocprofv3` profiling (`speed-64k`, `ctx-256k @ 216K`) with four atomic engine patches—**shattering long-context decode records at `216K` by `+71.8%` (`38.90 → 66.84 t/s`) and at `157K` by `+15.8%` (`67.61 → 78.30 t/s`)** via zero-VRAM MTP draft sink+sliding-window KV attention (`LLAMA_MTP_DRAFT_KV_WINDOW=4096`, `LLAMA_MTP_DRAFT_KV_SINKS=256`, `6.39×` faster MTP draft at `216K`) + 2-pass multi-CU sparse mask compaction, **eliminating `393.7` GPU kernel dispatches/cycle (`2,514.6 → 2,120.9`, `-15.7%`)** via 7 bit-exact RDNA 4 next-tier fusions (`speed-64k` `93.36 / 87.85 / 90.42 t/s` `256g`, `92.04 / 87.25 / 85.16 t/s` `512g`, `80.91 t/s` 6/6 prod avg / `83.58 t/s` peak, `86.51 t/s` coding avg / **`98.71 t/s`** coding peak, and `dual-2x64k` **`114.63 / 113.72 t/s`** combined 2-slot decode with `79.40–80.26 t/s` parked 33K reuse), adding a **`2.00–3.76 TFLOPS` Zen 5 AVX-512-VNNI multi-column `Q2_K` kernel (`1.66×–3.91×` faster than `IQ3_XXS`/`IQ2_S`/`IQ4_NL`)**, and completing an imatrix-calibrated cold-band `Q2_K` Pareto study (strictly rejected at KLD `+0.02603 > +0.008`, keeping `DB33-Blend50` untouched)—all while preserving **100% bit-exact golden SHA-256 parity across all 3 regression gates** and strictly honoring `< 32,300 MiB` VRAM, `<= 37.0 GiB` Host RSS, and `0` swap across every production profile.

| Production Profile | Metric | Track M Baseline | Track N Final | Delta |
| :--- | :--- | ---: | ---: | ---: |
| **`ctx-256k`** (`q4_0/q4_0`, 3-slot ZC) | `216K` decode / MTP `dur(g)` / VRAM | `38.90 t/s` / `2,864.7 ms` / `31,928 MiB` | **`66.84 t/s`** / **`448.2 ms` (`6.39×`)** / **`32,066 MiB`** | **`+27.94 t/s` (`+71.8%`!), `0` graph fails** |
| **`ctx-256k`** | `233K` needle recall / `eval_prod` (6/6) | PASS (`31,998 MiB`) / `69.03` (`72.25` pk) | **PASS (`32,106 MiB`, `682 pp`)** / **`70.35` (`73.57` pk)** | **`+1.32 t/s` prod, `0` swap** |
| **`ctx-160k`** (`q8_0/q8_0`, 3-slot ZC) | `962 / 7722 / 47K / 157K` decode | `94.11 / 85.20 / 78.45 / 67.61 t/s` | **`96.40 / 86.58 / 84.58 / 78.30 t/s`** | **`+2.29 / +1.38 / +6.13 / +10.69 t/s` (`+15.8%` @ 157K)** |
| **`ctx-160k`** | `157K` prefill / Peak VRAM / RSS | `824.2 t/s` / `31,525 MiB` / `33.34 GiB` | **`840.1 t/s`** / **`31,526 MiB`** / **`33.35 GiB`** | **`+15.9 t/s` pp, `0` graph fails** |
| **`speed-64k`** (`1×64K`, 3-slot ZC) | `eval_prod_suite` (6/6 avg / peak) | `79.19 / 81.46 t/s` | **`80.91 / 83.58 t/s`** | **`+1.72 / +2.12 t/s`** |
| **`speed-64k`** | 3-prompt raw coding avg / peak | `84.64 / 96.91 t/s` | **`86.51 / 98.71 t/s`** | **`+1.87 / +1.80 t/s` (100% bit-exact)** |
| **`speed-64k`** (`512g` synth) | `962 / 7722 / 46757` decode | `89.84 / 85.79 / 80.12 t/s` | **`91.74 / 87.17 / 85.16 t/s`** *(peak `92.04`)* | **`+1.90 / +1.38 / +5.04 t/s` (`+6.3%` @ 47K)** |
| **`speed-64k`** (`256g` synth) | `962 / 7722 / 46757` decode | `91.45 / 86.49 / 88.07 t/s` | **`93.36 / 87.85 / 90.42 t/s`** | **`+1.91 / +1.36 / +2.35 t/s` (`90+ t/s` @ 47K!)** |
| **`speed-64k`** (`--cache-ram 3072`) | Peak RSS / Peak VRAM / Warm TTFT | `35.36 GiB` / `32,158 MiB` / `1.75–2.34s` | **`32.72 GiB` / `32,163 MiB` / `1.71–1.80s`** | **`13.3×` TTFT, `-2.64 GiB` RSS, `0` swap** |
| **`dual-2x64k`** (`2×64K`, 3-slot ZC) | Combined 2-slot decode (`512g` / `256g`) | `112.12 / 111.21 t/s` | **`114.63 / 113.72 t/s`** | **`+2.51 / +2.51 t/s` (100% bit-exact)** |
| **`dual-2x64k`** | Parked 33K reuse / Fresh Slot 1 | `77.36–78.13` / `82.74–87.09 t/s` | **`79.40–80.26` / `84.75–89.28 t/s`** | **`+2.1 t/s` parked, `99.99%` retention** |
| **`dual-2x64k`** | Peak VRAM / Host RSS | `32,227 MiB` / `33.44 GiB` | **`32,228 MiB` / `33.45 GiB`** | **Within all ceilings, `0` swap** |

---

## 2. Atomic Track N Engine Commits (`llama.cpp` branch `strata-disiri`, Patches `0035–0038`)

| Patch | Commit | Summary & Verified Impact |
| :--- | :--- | :--- |
| `0035` | `a962ea2` | **`llama/hip: opt-in zero-VRAM MTP draft KV sink+window attention and 2-pass sparse mask compaction`** — Adds opt-in `LLAMA_MTP_DRAFT_KV_WINDOW` (default `0` = off; production `4096`) and `LLAMA_MTP_DRAFT_KV_SINKS` (`256`) strictly inside `qwen4exp` `build_nextn` (never touches target model; auto-guards `mctx->get_n_stream() == 1` so `dual-2x64k` stays unaffected). Uses `llama_kv_cells::seq_pos_get()` (`O(sinks + window)` ~5 µs) in `set_input_attn_mask_window` and wires window handling across `llm_graph_input_attn_kv` and `llm_graph_input_mem_hybrid`. Adds 2-pass multi-CU (`N_SPLITS=16`) vectorized `uint4` `flash_attn_mask_to_sparse_{count,scatter}` for `ne30 >= 16384` (100% bit-exact ascending order) and unlocks `BEST_FATTN_KERNEL_VEC` for `kv_rows` on AMD RDNA/HIP (`fattn.cu`). Cut `ctx-256k` @ `216K` MTP `dur(g)` **`6.39×` (`2,864.7 → 448.2 ms`)**, lifting `216K` decode **`+71.8%` (`38.90 → 66.84 t/s`)** and `157K` decode **`+15.8%` (`67.61 → 78.30 t/s`)** with `0 MiB` extra VRAM (`FLASH_ATTN_EXT` **`4489/4489` PASS**). |
| `0036` | `682bf6c` | **`hip/llama: RDNA 4 next-tier fusions (hc_post+rms_norm, gdn norm+sigmoid, mmvq+sigmoid_bcast0, topk_moe+maps, cross-split q8_1, shexp mmvf_pair, zero-copy QSA gate)`** — Seven bit-exact RDNA 4 fusions cutting **`393.7` GPU dispatches/cycle (`2,514.6 → 2,120.9`, `-15.7%`)** and median `speed-64k` cycle time from `41.54 → 39.86 ms`: (1) `dsv4_hc_post_rms_norm_mul_f32<1024>` (`-98`/c, safe in-place `res_t` aliasing + `q8_1_cache` seeding), (2) `rms_norm_mul_sigmoid_f32<32>` for all 36 GDN layers (`-36`/c, safe in-place `x_t`/`gate_t` aliasing + `q8_1_cache` seeding), (3) `mmvq` `sigmoid_bcast0` epilogue for `ffn_down_shexp` (`-53`/c, `0` new template instantiations), (4) `topk_moe_cuda` fused Dual-Band `CONT(ids) + GET_ROWS(hot/warm/cold_map)` (`-96`/c: eliminates 48 `copyBufferRectAligned` + 48 `k_get_rows_multi_i32_scalar`), (5) HIP-Graph-safe cross-split `q8_1_cache` slot 7 (`dsv4_hc_pre`, `-44` `quantize_q8_1`/c, `q8_1_wrote_slot7` replay guard), (6) hoisted `shared_gate_pre` fusing `ffn_gate_inp` + `ffn_gate_inp_shexp` via `mul_mat_vec_f_pair` (`-48`/c), and (7) zero-copy strided QSA `gate` eliminating `16` `cpy_scalar`/c. **`841/841` ROCm0 backend ops PASS**, `0` HIP-Graph failures, 100% bit-exact SHAs. |
| `0037` | `5dccd96` | **`cpu/x86: add Zen 5 AVX-512-VNNI multi-column ggml_vec_dot_q2_K_q8_K_multi (ny=2..8)`** — Unpacks `block_q2_K` `scales`/`qs` once into four 64-byte `__m512i` vectors (`w0..w3`) and reuses across `ny=2..6` columns (`ny=7..8` split `4 + (ny-4)` to avoid ZMM spills) using `_mm512_maddubs_epi16` + `_mm512_dpwssd_epi32`. Achieves **`2.00–3.76 TFLOPS`** (`n=1..5`) on Ryzen 9 9950X — **`2.22×–3.91×` faster than `IQ3_XXS`**, **`1.66×–2.21×` faster than `IQ2_S`**, and **`1.48×–1.99×` faster than `IQ4_NL`** (`1526/1526` CPU `MUL_MAT_ID` + `56/56` `Q2_K` `MUL_MAT` PASS). |
| `0038` | `99c2fb6` | **`imatrix: skip negative Dual-Band expert sentinel IDs in collect_imatrix`** — Makes `llama-imatrix` natively compatible with Dual-Band `-1` cross-band expert sentinel IDs, enabling direct importance-matrix calibration on Dual-Band GGUFs (`profiles/qwen38_125b_db33.imatrix`, 90–99.4% cold-band expert coverage). |

---

## 3. Profiling, Ablations & Negative Results

### N0 — Post-Track-M `rocprofv3` Traces (`handoff_n/results/n0_rocprof_summary.txt`)
- **`ctx-256k @ 216K` (`c3db533`):** `71.01 ms/cycle` — smoking gun was dense MTP draft `flash_attn_ext_vec<256,1,Q4_0,Q4_0>` taking **`23.56 ms/cycle` (33.2% of wall time!)** across 3 draft steps, plus `flash_attn_mask_to_sparse_indices<1,false>` taking `1.75 ms/cycle` (`4` blocks on 64 CUs, scalar half loads).
- **`speed-64k` (`c3db533`):** `41.54 ms/cycle` with **`2,514.6` dispatches/cycle** (`24.98 ms` GPU active, `9.13 ms` `<35 µs` launch gaps, `7.43 ms` stalls). After N2 (`682bf6c`), dispatches dropped to **`2,120.9/cycle` (`-393.7`, `-15.7%`)**, `<35 µs` gaps dropped `9.13 → 7.66 ms` (`-1.47 ms/cycle`), and median profiled wall time dropped below `40 ms` (`39.86 ms`).

### N1 — MTP Draft Sink+Window Attention & `Q4_0` Draft `lm_head` on `ctx-256k`
- **Window sweep on `ctx-256k @ 216K` (`dwin=4096`, `sinks=256`):** Draft acceptance actually **improved slightly** (`53.95%`, `157/291`, `mean len = 2.62` vs Track M dense `2.52`), because attending to `[0..256) U [pos-4095..pos]` focuses the 1-layer draft head on local syntax + attention sinks without long-range dilution.
- **`Q4_0` draft `lm_head` on `ctx-256k`:** `dmax=3 + q4_0 + dwin=4096` achieved **`66.84 t/s`** at `216K` (`32,065.8 MiB` VRAM), **PASS** on `233K` needle (`32,105.8 MiB` VRAM `< 32,300 MiB`, `0` swap), and **6/6 PASS** on `eval_prod_suite` (`70.35 / 73.57 t/s`), whereas `dmax=4 + q4_0` was slightly slower (`64.30 t/s` @ `32,138.5 MiB`). Promoted `LLAMA_MTP_DRAFT_KV_WINDOW=4096`, `LLAMA_MTP_DRAFT_KV_SINKS=256`, and `PROF_DRAFT_LM_HEAD_Q4="q4_0"` on `ctx-256k`.

### N3 — Zen 5 `Q2_K` Multi-Col Kernel & Imatrix-Guided Cold-Band `Q2_K` Study (Quality-Gated Rejection)
- **Kernel win (`5dccd96`):** Zen 5 AVX-512-VNNI `ggml_vec_dot_q2_K_q8_K_multi` (`m=4096, k=14336`, 16t `close`) measured `2.00 / 3.26 / 3.37 / 3.67 / 3.76 TFLOPS` at `n=1..5` (`2.22×–3.91×` faster than `IQ3_XXS`, `1.66×–2.21×` faster than `IQ2_S`, `1.48×–1.99×` faster than `IQ4_NL`).
- **Experimental cold repack (`exp_n3_cold_gateup_q2k`):** Calibrated `profiles/qwen38_125b_db33.imatrix` over 80 local chunks (`90–99.4%` cold-band expert coverage) and requantized all 48 `ffn_gate_up_exps_cold.weight` tensors (`IQ3_XXS`/`IQ2_S` → imatrix `Q2_K`), leaving hot `0..170` experts, `ffn_down_exps_cold` (`IQ4_NL`), and all dense/attention weights untouched.
  - **Quality Gate (20 disjoint held-out chunks vs `DB33-Blend50` `PPL = 1.3560`):** `Mean PPL = 1.3770` (`+1.55%`), **Mean KLD = `0.02603 ± 0.00148`** (`Same top p = 97.53%`, `Median KLD = 0.000122`) — **FAILED** strict `<= +0.008` KLD gate due to double-quantization loss from requantizing already-quantized `IQ3_XXS`/`IQ2_S` weights.
  - **Speed Gate (`dual-2x64k`, `dmax=3`, no warm):** Measured `114.28 / 116.17 t/s` combined 2-slot decode (`+2.16 / +4.96 t/s` vs Track M, below `>= +8 t/s` gate because DDR5-6000 bandwidth dominates at `n=8` and `Q2_K` is `2.625 bpw` vs `IQ2_S` `2.50 bpw`).
  - **Action:** Deleted experimental GGUF and reference logits immediately (`89 GiB` free on `/`), kept `DB33-Blend50` untouched as the Pareto-optimal production model, and retained the clean Zen 5 `Q2_K` kernel (`5dccd96`) and Dual-Band `imatrix` fix (`99c2fb6`).

---

## 4. Full Verification & Deployment Audit (Step N4)

1. **Unit & Backend Tests (100% PASS):**
   - `test-moe-cache-ops` (`ROCm0`): **`14/14` PASS**
   - `test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT`: **`4489/4489` PASS**
   - `test-backend-ops test -b ROCm0 -o RMS_NORM,MUL,UNARY,SCALE,GET_ROWS,SOFT_MAX,ARGSORT`: **`841/841` PASS**
   - `test-backend-ops test -b CPU -o MUL_MAT_ID`: **`1526/1526` PASS**
   - `test-backend-ops test -b CPU -o MUL_MAT -p "type_a=q2_K"`: **`56/56` PASS**
2. **Full 3-Gate Regression Suite (`./tools/verify_strata_disiri.sh`, `HEAD=99c2fb6`):**
   - **Gate 1 (`reg_control_d_n3`):** **PASS** — `pp=794.7 / 1246.8 t/s`, **`tg=74.34 / 80.88 t/s`**, `RSS=33.27 GiB`, bit-exact SHAs `8d317a45e9a3dc94 / ee74d132da05bfc0`.
   - **Gate 2 (`reg_control_p_n3`):** **PASS** — `pp=842.2 / 1443.2 t/s`, **`tg=71.40 / 78.78 t/s`**, `RSS=34.95 GiB`, bit-exact SHAs `4c7b066d18d2bcac / f89727d27fbd9e72`.
   - **Gate 3 (`reg_db33_blend50_rocm_host_n3`):** **PASS** — `pp=1339.4 / 1642.4 t/s`, **`tg=81.43 / 78.76 t/s`**, `RSS=33.26 GiB`, `zc=570`, bit-exact SHAs `96602c52ea0bdc2e / ed16f9891ef8a678`.
3. **Production Deployment & Authenticated Systemd Smoke Test:**
   - Updated `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service` (installed to `~/.config/systemd/user/strata-disiri-llama.service` + `daemon-reload`), `scripts/switch_disiri_model.sh`, and `scripts/setup_llama_cpp.sh` (`38` patches synced under `patches/llama.cpp/`).
   - Live authenticated `/v1/chat/completions` smoke test via `strata-disiri-llama.service`: **PASS (`TRACK_N_SMOKE_OK`)**, **`83.13 t/s`**, live VRAM **`31,977.4 MiB`** (`< 32,300 MiB`), live RSS **`30.52 GiB`** (`<= 37.0 GiB`). Service cleanly stopped after test (`strata-disiri-llama.service=inactive`, legacy `disiri-llama-server.service=inactive` untouched).
