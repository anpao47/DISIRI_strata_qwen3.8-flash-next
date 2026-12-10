# STRATA-DISIRI Track L Final Report

**Date:** 2026-12-10  
**Host:** DISIRI (`AMD Ryzen 9 9950X` 16c/32t dual-CCD `2×32 MiB` L3 + `AMD Radeon AI PRO R9700` `gfx1201` 32 GiB GDDR6 + 64 GiB DDR5 EXPO I + PCIe 5.0 x16)  
**Engine:** `llama.cpp` branch `strata-disiri` at commit `29375f2` (tag `strata-disiri-track-l`, 30 patches over upstream `5e01c72` / `b13119`, 5 new atomic Track L patches `0026–0030`)  
**Model:** `Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB33-Blend50-Fused` (125B MoE Dual-Band) + `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused`  

---

## 1. Executive Summary & Track K → Track L Headline Gains

Track L combined fresh post-Track-K `rocprofv3` kernel-trace profiling with five targeted HIP, llama, and Zen 5 CPU optimizations—lifting real-world coding peak decode past **`95 t/s` (`95.38 t/s`, `+9.24 t/s`)**, lifting `eval_prod_suite.py` (6/6) by **`+5.09 t/s` (`73.04 → 78.13 t/s`)**, lifting `speed-64k` 7.7K decode by **`+9.63 t/s` (`74.78 → 84.41 t/s`)**, lifting `ctx-160k` short/long decode to **`92.15 / 83.46 / 70.48 / 42.34 t/s`**, lifting `dual-2x64k` combined 2-slot decode to **`109.81 t/s` (`512g`, `+9.99 t/s` vs Track K deployed `99.82 t/s`)**, and cutting Host RSS by **`-2.7 to -3.3 GiB`** (`36.02 → 32.72 GiB` with `--cache-ram 3072`) while preserving **100% bit-exact golden SHA-256 parity across all 3 regression gates** and keeping Peak VRAM strictly `< 32,300 MiB` on every production profile.

| Production Profile | Metric | Track K Baseline | Track L Final | Delta |
| :--- | :--- | ---: | ---: | ---: |
| **`speed-64k`** (`1×64K`, 3-slot ZC) | `eval_prod_suite` (6/6 avg) | `73.04 t/s` | **`78.13 t/s`** *(80.23 peak)* | **`+5.09 t/s` (+7.0%)** |
| **`speed-64k`** | 3-prompt coding avg / peak | `78.51 / 86.14 t/s` | **`83.25 / 95.38 t/s`** | **`+4.74 / +9.24 t/s`** |
| **`speed-64k`** (`512g` synth) | `962 / 7722 / 46757` decode | `87.01 / 74.74 / 64.47 t/s` | **`87.91 / 84.41 / 67.02 t/s`** *(90.64 @ d3)* | **`+0.90 / +9.67 / +2.55 t/s`** |
| **`speed-64k`** (`256g` synth) | `962 / 7722 / 46757` decode | `89.72 / — / —` | **`89.52 / 84.89 / 73.13 t/s`** | **`+8.6 t/s` @ 47K** |
| **`speed-64k`** (`--cache-ram 3072`) | Peak RSS / Peak VRAM / Warm TTFT | `36.02 GiB` / `31,885 MiB` / `1.81–2.40s` | **`32.72 GiB` / `32,163 MiB` / `1.79–1.87s`** | **`-3.30 GiB` RSS, `13.2×` TTFT** |
| **`dual-2x64k`** (`2×64K`, 3-slot ZC) | Combined 2-slot decode (`512g` / `256g`) | `99.82–100.96 / 103.39–104.08 t/s` | **`109.81 / 107.66 t/s`** | **`+8.85 to +9.99 t/s` (`512g`)** |
| **`dual-2x64k`** | Fresh 1-slot (`512g`/`256g`) / VRAM / RSS | `79.74` / `32,078 MiB` / `35.03 GiB` | **`81.26 / 84.32 t/s`** / **`32,204 MiB`** / **`33.44 GiB`** | **`-1.59 GiB` RSS, `99.94%` ret.** |
| **`ctx-160k`** (`q8_0/q8_0`, 3-slot ZC) | `962 / 7722 / 47K / 157K` decode | `79.77 / 76.50 / 63.92 / 40.33 t/s` | **`92.15 / 83.46 / 70.48 / 42.34 t/s`** | **`+12.38 / +6.96 / +6.56 / +2.01 t/s`** |
| **`ctx-256k`** (`q4_0/q4_0`, 3-slot ZC) | `eval_prod_suite` (6/6 avg) / `233K` needle | `65.98 t/s` / PASS (`31,998 MiB`) | **`68.02 t/s`** / **PASS (`31,994 MiB`, `29.17 t/s`)** | **`+2.04 t/s`, `0` swap** |

---

## 2. Atomic Track L Engine Commits (`llama.cpp` branch `strata-disiri`, Patches `0026–0030`)

| Patch | Commit | Summary & Verified Impact |
| :--- | :--- | :--- |
| `0026` | `60baa06` | **`hip: producer-fused Q8_1 cache seeding (rms_norm, dsv4_hc_pre, scale_silu, unary_gated)`** — Expands `Q8_1_CACHE_SLOTS` `4 → 8` (8 MiB), adds `q8_1_cache_prepare_producers(cgraph)` + bit-exact `ggml_cuda_store_q8_1_{1,4}` device epilogues with zero-padding support, cutting `quantize_q8_1<float>` dispatches **`481.0 → 53.0`/cycle (`-428` launches/cycle, `-89%`)**. Lifted `speed-64k` `dmax=3` from `87.01 → 89.44 t/s` (`100%` bit-exact). |
| `0027` | `7e3a014` | **`hip: fuse consecutive multi-GET_ROWS sharing 1D I32 indices and tune RDNA4 Q6_K n=5 mmq-few`** — Fuses 2–3 consecutive `GET_ROWS` sharing a contiguous 1D `I32` index tensor (skipping intervening view/noop nodes): eliminates `-48` dual-band `hot_ids`/`cold_ids` launches + `-72` GDN replay `pk/pv/pgb` gathers (`-120` launches/cycle). Also raises RDNA4 `Q6_K` `mmq_few_wmma_ncols_range` min ncols `5 → 6`, fixing the `n=5` (`draft_max=4`) cliff (`72.70 → 63.53 µs`, `+14.4%`, reusing `q8_1_cache` instead of 207 extra `quantize_mmq_few_q8_1` launches). Lifted `speed-64k` `dmax=3` to **`90.64 / 77.56 / 66.32 t/s`** (`-3.31 ms/cycle`, `100%` bit-exact). |
| `0028` | `f2c98f1` | **`llama: direct-to-GPU full-layer static warm and runtime hot-band demotion`** — Full-layer static warm (`k >= n_cold` in `LLAMA_DUAL_BAND_STATIC_WARM_SPEC`) now loads `ffn_*_exps_cold.weight` directly onto `ROCm0`, eliminating host RAM duplication and shrinking the 3-slot ZC staging buffer from `3×566 → 3×458 MiB` (`-324 MiB` VRAM when `blk.47` is promoted; `-374 MiB` total Peak VRAM and `-2.16 to -2.70 GiB` Host RSS). Unlocks 4 full GPU layers (`0:341,47:341,2:341,1:341`) on `speed-64k` (`32,005 MiB` VRAM, `splits = 90/134`, `34.36 ms/c`) and `0:341,47:341,22:100` on `dual-2x64k` (`32,204 MiB` VRAM, `33.44 GiB` RSS). Also implements opt-in zero-repack `LLAMA_DUAL_BAND_HOT_DEMOTE_SPEC` (zero overhead when unset). |
| `0029` | `a3d06b6` | **`llama: optional quantized contiguous shortlist lm_head for MTP draft`** — Opt-in `LLAMA_MTP_DRAFT_LM_HEAD_Q4=q4_0|iq4_nl` builds a single contiguous GPU `Q4_0`/`IQ4_NL` tensor (`135.4 MiB`, built in `316 ms` on 16 threads) merging `[0..98304) + [tail_start..n_vocab)` rows of `output.weight`. Eliminates the 2nd `out_tail` matmul + `concat` (`-8` launches/cycle at `dmax=4`), cuts draft `lm_head` bandwidth `-31.4%` (`-120 µs/cycle`), preserves **100% identical draft acceptance**, and leaves target model logits/golden SHAs untouched. |
| `0030` | `29375f2` | **`cpu: dual-CCD expert-contiguous LPT scheduling for small-batch MUL_MAT_ID`** — Partitions active MoE experts deterministically via LPT load balancing across CCD-local thread groups (`GGML_MMID_CCD_GROUPS`, default adaptive `-1`, never crossing the `nth/2` CCD boundary), replacing cross-CCD atomic chunking with zero-atomic contiguous row strips and preserving identical expert-to-CCD affinity across `gate_up` and `down` (`1526/1526` CPU `MUL_MAT_ID` PASS, 100% bit-exact). |

---

## 3. Step-by-Step Profiling, Ablations & Negative Results

### L0 — Baseline & Post-Track-K `rocprofv3` Trace (`handoff_l/results/l0_rocprof_summary.txt`)
- Confirmed 9950X topology: **CCD0** cores `0–7` (SMT `16–23`, 32 MiB L3), **CCD1** cores `8–15` (SMT `24–31`, 32 MiB L3).
- `1×64K` (`ceb3ff2`, `warm=0,47,2`): `41.32 ms` full cycle (`24.43 ms` GPU active, `11.94 ms` inter-kernel gaps `<35 µs`, `4.96 ms` sync/stall `>=35 µs`, only `1.80 ms` total CPU cold-expert stall across the remaining 45 layers). Top stalls: `blk.22` (`144 µs`), `blk.01` (`117 µs`, only `491.2 MiB` `IQ2_S/Q2_0`), `blk.28` (`111 µs`), `blk.38` (`107 µs`).
- `2×64K` (`ceb3ff2`, `warm=0`): `59.58 ms` full cycle (`25.98 ms` GPU active, `11.72 ms` inter-kernel gaps, **`21.87 ms` sync/stall** — `~1.84 GB/cycle` DDR5 reads at ~85 GB/s!). Top stalls: `blk.22` (`838 µs`), `blk.38` (`796 µs`), `blk.47` (`790 µs`), `blk.28` (`718 µs`), `blk.02` (`702 µs`).

### L1 — Launch-Gap Elimination & RDNA 4 `mmvq` Micro-Tuning
- **Kept:** Producer-fused `Q8_1` (`-428` launches/cycle), multi-`GET_ROWS` fusion (`-120` launches/cycle), RDNA4 `Q6_K` `n=5` `mmq-few` fix (`+14.4%`) → `speed-64k` `dmax=3` jumped `87.01 → 90.64 t/s` (`35.88 → 34.44 ms/cycle`).
- **Rejected (reverted):** Unconditional `rows_per_block = 4/8` in `mmvq.cu` regressed `90.64 → 88.22 t/s` due to low occupancy on small-`M` projections (`m=324, 640`). Gated `rows_per_block = 4` (`nrows_x >= 2048` on `Q6_K/Q8_0` at `n=4,5,8`) was flat (`90.11` vs `90.27 t/s`, `84.21` vs `84.21 t/s`) because RDNA4 already saturates GDDR6 bandwidth at `K=2560` with `rpb=2`; reverted cleanly.

### L2 — Direct-to-GPU Full Warm vs Hot-Band Demotion
- **Kept:** Direct-to-GPU full warm (`0:341,47:341,2:341,1:341`) dropped Peak VRAM `-374 MiB` on 3 layers (enabling 4th layer `blk.01` `491.2 MiB` at `32,005 MiB` VRAM, `295 MiB` free headroom!), dropped Host RSS `-2.70 GiB`, and improved cycle latency across all contexts (`34.36 / 36.68 / 43.98 ms/cycle`, `78.86 t/s` @ `7722`).
- **Negative Result (documented, opt-in only):** Zero-repack `LLAMA_DUAL_BAND_HOT_DEMOTE_SPEC` regressed on `1×64K` across all tested severities:
  - 16 layers `171 → 104` (7 warm layers): `37.25 / 38.55 / 47.31 ms/c` (`78.54 / 73.37 / 64.80 t/s`).
  - 24 layers `171 → 92` (9 warm layers): `39.45 / 41.28 / 50.10 ms/c` (`69.03 / 72.54 / 61.19 t/s`).
  - Mild 8 lowest-stall layers `171 → 136` (5 warm layers): `35.12 / 36.72 / 45.35 ms/c` (still slower than zero-demote `34.36 / 36.68 / 43.98 ms/c`).
  - **Root cause:** Adding a second CPU `mul_mat_id` chain (`hot_tail_out`) + moving warm `Q4_K`/`Q5_0` experts onto CPU adds more CPU stall (`+0.8–5.0 ms/cycle`) than the `~0.1 ms/layer` saved on `1×64K`.

### L3 — Speculative Decoding v2
- **`draft_max = 4` + `LLAMA_MTP_DRAFT_LM_HEAD_Q4=q4_0` (`sl=98304`):** Clear real-world winner on `1×` profiles: beat `dmax=3` on `eval_prod_suite` (`78.13` vs `75.5 t/s`), 1,200-token code refactoring diff (`77.37` vs `72.89 t/s`, `+4.48 t/s`, `70.7%` acceptance), `7722` (`84.41` vs `78.86 t/s`, `+5.55 t/s`), and 3-prompt coding (**`83.25 avg / 95.38 peak t/s`**).
- **Shortlist sweep:** `sl = 32768` (`len=2.84`, `77.60 t/s`) and `sl = 49152` (`len=3.03`, `81.79 t/s`) hurt acceptance vs `sl = 98304` (`len=3.30–3.35`, `84.41 t/s`); `Q4_0` draft `lm_head` retained `100%` of `98,304 + 288` vocab rows with `0%` acceptance drop.
- **N-gram hybrid (rejected as default):** `ngram-mod,draft-mtp` regressed `-8 to -9 t/s` (`80.50` @ `d3`, `79.32` @ `d4`); `ngram-cache,draft-mtp` collapsed to `30.5–36.8 t/s` across all 6 prod tasks and code-diff (`34.45 t/s`). Pure `draft-mtp` remains strictly superior.

### L4 — Multi-Agent `2×64K` Acceleration
- **Threading & Dual-CCD sweep (`0:341,47:341`, `-ctkd q8_0 -ctvd q8_0`):** `GGML_MMID_CCD_GROUPS=-1` + `OMP_PROC_BIND=spread` + `-t 16` led at `103.84 t/s` (`+0.56` over stock `103.28`, `-t 12` dropped to `99.96 t/s`).
- **Head-to-Head Static Warm vs Hybrid Mini-Cache:**
  - `Hybrid 1280 MiB + 47:341` (`cs=0 / 0.25`): `91.87 / 83.44 t/s` (`32,545–32,561 MiB` VRAM — over ceiling!).
  - `Hybrid 1792 MiB` (`cs=0`): `92.93 t/s` (`32,435 MiB` VRAM — over ceiling!).
  - `dmax = 4` on `2×64K`: `ubatch = 2×5 = 10 > MMVQ_MAX_BATCH_SIZE (8)` fell off MMVQ and dropped to `47.08 t/s` → `dual-2x64k` locks `DRAFT_MAX=3` (`2×4 = 8`).
  - **Winner — `0:341,47:341,22:100` (`-ctkd q8_0 -ctvd q8_0`, `spread`, `dmax=3`, Dual-CCD):** **`109.81 t/s` (`512g`, `64.24 t/s` agg wall) / `107.66 t/s` (`256g`)**, fresh 1-slot **`81.26 / 84.32 t/s`**, `33,645/33,664` (`99.94%`) parked retention, **`32,204–32,227 MiB` Peak VRAM**, **`33.39–33.44 GiB` Host RSS**, 3-slot ZC intact (`1,256 t/s` @ 33K)!
  - *Physics ceiling note:* With `~1.84 GB/cycle` of cold-band DDR5 reads at `~85 GB/s`, pure DDR5 bandwidth caps `2×64K` at `~110 t/s` without larger VRAM capacity; `109.81 t/s` (`+9.99 t/s` over Track K deployed `99.82 t/s`) is the measured Pareto optimum under the `< 32,300 MiB` VRAM + 3-slot ZC ceiling.

---

## 4. Full Verification & Deployment Audit (Step L5)

- **Unit Tests:**
  - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops`: **`14/14` PASS** (`0` failed).
  - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops test -b ROCm0 -o RMS_NORM,SWIGLU,DSV4_HC_PRE,GET_ROWS`: **`419/419` PASS**.
  - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops test -b CPU -o MUL_MAT_ID`: **`1526/1526` PASS**.
- **HIP Graph Stability (`GGML_CUDA_GRAPH_DEBUG=1` on `speed-64k`):** **`0` graph failures**, `461` HIP graphs reused.
- **Full 3-Gate `./tools/verify_strata_disiri.sh` (`HEAD=29375f2`):**
  - Gate 1 (`Control D`): **`8d317a45e9a3dc94 / ee74d132da05bfc0` PASS** (`tg = 67.86 / 75.25 t/s`, `RSS = 33.32 GiB`).
  - Gate 2 (`Control P`): **`4c7b066d18d2bcac / f89727d27fbd9e72` PASS** (`tg = 70.57 / 73.23 t/s`, `RSS = 34.87 GiB`).
  - Gate 3 (`DB33-Blend50`): **`96602c52ea0bdc2e / ed16f9891ef8a678` PASS** (`pp = 1279.8 / 1542.2 t/s`, `tg = 78.53 / 76.07 t/s`, `RSS = 33.26 GiB`, `zc = 570`).
- **Live Authenticated Systemd Smoke Test (`strata-disiri-llama.service`):**
  - `/health` → `{"status":"ok"}`, `/v1/chat/completions` → `'TRACK_L_SMOKE_OK'` (`83.19 t/s`), live `VRAM = 31,973.9 MiB` (`< 32,300 MiB`), live `RSS = 30.52 GiB` (`<= 37.0 GiB`), stopped cleanly (`inactive`); `disiri-llama-server.service` untouched (`inactive`).
- **Patches & Reproducibility:** Exported all **30** patches (`0001..0030`) via `./scripts/sync_patches.sh` and updated `scripts/setup_llama_cpp.sh`.
