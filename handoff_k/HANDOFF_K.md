# STRATA-DISIRI Track K Handoff: Pushing `84–88+ t/s` Single-User Decode, `120+ t/s` `2×64K` Multi-Agent, Single-Split Pure-GPU MTP & Hardened `160K–256K` Long Context

**Date:** 2026-12-09  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `91 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` -> `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-j-80tps-256k`, HEAD `b353536`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `5e179da`, tag `strata-disiri-track-j`, 20 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_k/state_k.json`  
**Zero Downloads / Zero Repacks Required:** 100% local models & tools (`DB33-Blend50`, `MTP-shared-IQ4_NL-exps-Fused`, `MTP-shared-Q8_0`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `profiles/qwen38_125b_blend50_coding_merged8k.epf1`). *(Note: source `UD-IQ4_XS` GGUF was previously pruned for disk headroom; all Track K gains are pure C++/HIP/runtime wins on existing shards.)*

---

## Executive Context & Five Connected Workstreams

Track J (`b353536` / `5e179da`, 4 atomic C++ commits) delivered:
- **`fcca25a` (Patch 0017):** 100% bit-exact KV-only `draft-mtp::process()` fast path (`153 → 44` nodes), 8 lazy-allocated `ctx_dft` no-output graph/scheduler slots (`gf_res_dft_no_out[8]` / `sched_dft_no_out[8]`), and zero-VRAM, zero-quant-loss `Q6_K` vocab-shortlisted draft `lm_head` (`LLAMA_MTP_VOCAB_SHORTLIST=98304`, default `0`).
- **`7a675d9` (Patch 0018):** RDNA 4 HIP `ggml_hip_neg4_pos` replacing ~16-op emulated `__vcmpne4` + `__vsub4` with 5-op two's-complement negation in `vecdotq.cuh` (`+23.2%–27.9%` `IQ3_XXS`, `+23.6%–30.1%` `IQ3_S`).
- **`f5307e6` (Patch 0019):** 4-slot (`4 × 1 MiB`) HIP-Graph-safe per-context `src1_q8_1` activation cache in `mmvq.cu` / `ggml-cuda.cu`.
- **`5e179da` (Patch 0020):** Zen 5 AVX-512 cold-band multi-column kernels extended to `ny = 2..8` (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ4_NL`, `Q2_0`).

Measured Track J final baselines (`5e179da`, all 3-gate golden SHAs 100% bit-exact):
- **`speed-64k` (`1×64K`, 3-slot ZC, `shortlist=98304`, `--cache-ram 3072`):**
  - Synth (`962 / 7722 / 46757` ctx, 512g): `pp = 1,263.2 / 1,525.7 / 1,296.3 t/s`, `tg = 79.82 / 75.92 / 64.72 t/s` (`84.37 t/s` @ 256g), **`29,719 MiB` Peak VRAM** (**`~2,580 MiB` idle VRAM** below the `32,300 MiB` ceiling!), `33.3–36.0 GiB` RSS.
  - `eval_prod_suite.py` (6/6 PASS): **`72.69 t/s` avg / `80.10 t/s` peak** (`5_tool_calling`).
  - Exact 3-prompt raw coding eval: **`78.63 t/s` avg / `82.33 t/s` peak**.
  - Multi-repo `--cache-ram 3072` (3× `~32.5K` repos): warm TTFT **`1.81–2.40 s`** (`10.3–13.8×` faster, `93.7–93.8%` hit rate, `35.39 GiB` RSS, `0 KiB` swap).
- **`dual-2x64k` (`2×64K`, 3-slot ZC, `31,422 MiB` VRAM, `~878 MiB` idle VRAM, `33.68 GiB` RSS):**
  - Simultaneous 2-slot decode: **`98.75 t/s`** (512g after 42K park, `99.95%` cache retention) / **`112.97 t/s`** (256g).
- **`ctx-160k` (`1×163,840`, `q8_0/q8_0` target + draft, 3-slot ZC, `-ub 1024`, `ubd=64`):**
  - `pp = 1,225.6 / 1,467.6 / 1,235.2 / 835.0 t/s`, `tg = 78.40 / 72.03 / 65.46 / 40.29 t/s` @ `153,052` tokens, `33.53 GiB` RSS.
- **`ctx-256k` Native (`1×262,144`, `q4_0/q4_0` target + draft, 3-slot ZC, `-ub 1024`, `ubd=64`):**
  - `pp = 1,224.6 / 1,250.2 / 1,105.5 / 663.2 t/s` @ `210,928` tokens, `tg = 73.35 / 70.80 / 62.72 / 32.20 t/s`, `6/6` prod (`65.20 t/s`), `96K` (`32,144 MiB` VRAM) & `230K` (`32,570 MiB` VRAM, `22 MiB` free!) needle recall PASS.

Track J's diagnostic logs immediately exposed **five concrete, high-ROI bottlenecks** remaining on `5e179da`:
1. **`ctx_dft` STILL builds `splits = 2` (`ROCm_Host` split!) AND reserves `557.13 MiB` GPU compute at 256K:** Every `draft()` (`nodes = 157, splits = 2`) and `process()` (`nodes = 44, splits = 2`) call crosses a CPU-GPU split boundary and reserves `44.51 MiB` on `ROCm_Host` at 64K (`557.13 MiB` GPU + `35.13 MiB` Host at 256K!).
2. **`~2,580 MiB` idle VRAM on `speed-64k` (`~878 MiB` on `dual-2x64k`) while boundary layers (`blk.0, 1, 46, 47`) stall CPU `cold_out`:** `src/llama-graph.cpp:2623-2627` ALREADY supports per-layer `ffn_down_exps_warm != nullptr`, yet `init_dual_band_static_warm()` (`src/llama-model.cpp:2197`) only promotes uniformly across all 48 layers (`+96` GPU launches/step). Selective boundary-only promotion spends idle VRAM for only `~8` extra launches/step!
3. **`mmq-load-tiles.cuh` STILL uses 16-op emulated HIP `__vcmpne4` + `__vsub4` in ALL FIVE `IQ2`/`IQ3` prefill tile loaders:** Track J only accelerated decode `MMVQ` (`vecdotq.cuh`), leaving prefill `MMQ` (`IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`) on the slow emulated path!
4. **Post-Track-J kernel/fusion & draft-policy headroom:** We have not yet captured a post-Track-J `rocprofv3` trace on `5e179da`, tuned `draft_max` (`3` vs `4`) / `draft_p_min` with our faster `3.8 ms` draft, fused the shortlist `out_head + out_tail` concat, or attacked the top remaining un-fused `qwen4exp` micro-ops in `fusion.cu`.
5. **Deep-context (`230K–256K`) VRAM margin (`22 MiB` free at `230K`) & `f8_e4m3` KV opportunity:** `build-hip` already compiles `f8_e4m3-f8_e4m3` FlashAttention, and trimming `ctx_dft`'s `557 MiB` compute bloat + deep-prefill HIP-Graph hygiene will pull `230K–256K` safely `< 32,200 MiB` Peak VRAM.

Track K executes these cleanly across `K0 → K1 → K2 → K3 → K4 → K5`, promoting only verified net wins that preserve 100% bit-exact `Q8_0` golden SHA parity.

---

## Pre-Audited Files, Line Numbers & Exact Technical Mechanics

### Environment & Build Reminders (Verified in Track J)
- **CMake path:** `cmake` is inside the venv — always prefix `PATH="/home/asens/Projects/STRATA/.venv/bin:$PATH"` before `cmake --build /home/asens/Projects/STRATA/build-hip -j16`.
- **`test-moe-cache-ops`:** Always run with `HIP_VISIBLE_DEVICES=0` (otherwise `ROCm1` gfx1036 iGPU crashes because `build-hip` targets `gfx1201`).
- **`test-backend-ops`:** `IQ3_XXS`/`IQ3_S` perf cases are registered under `-o MUL_MAT` (correctness under both `-o MUL_MAT` and `-o MUL_MAT_ID`).

### Workstream 1 (`K1`) — Single-Split Pure-GPU MTP (`splits = 2 → 1`), Shortlist Optimization & `ctx_dft` Compute Bloat Fix
- **Verified evidence in `handoff_j/results/j3_hipgraph_check.server.log`:**
  - Lines `411-413, 423-425`: `ctx_dft` reserves `ROCm0 compute buffer size = 94.51 MiB`, `ROCm_Host compute buffer size = 44.51 MiB`, `nodes = 134/140, splits = 2`.
  - Lines `479-480, 504`: `draft()` runs `nodes = 157, splits = 2` and `process()` runs `nodes = 44, splits = 2`.
- **Pre-audited code targets:**
  - `src/models/qwen4exp.cpp:659-663`: `ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy)` (dummy recurrent input for a non-recurrent draft model) + `inp->tokens` / `inp->h` / `inp_attn` backend assignment in `ggml_backend_sched`! Audit which exact node(s) land on split 0 vs split 1 (run a 1-second `GGML_SCHED_DEBUG=2` or inspect `sched->splits` for `ctx_dft`) and pin/eliminate the host-side split so BOTH `process()` and `draft()` execute with **`splits = 1`** (100% pure-GPU single-split HIP Graph!).
  - `src/llama-context.cpp` (`sched_reserve` / `graph_reserve` for `ctx_dft` when `model.arch == LLM_ARCH_QWEN4EXP` / `embeddings_nextn_masked`):
    - Verified in `handoff_j/results/j4_needle_256k_q4.server.log:411-412`: at `256K` (`ubd = 64`), `ctx_dft` reserves **`557.13 MiB`** on `ROCm0` + `35.13 MiB` on `ROCm_Host`!
    - Because `draft-mtp::process()` is KV-only (`n_outputs == 0`, 44 nodes, no attention/MoE/logits!) and `draft-mtp::draft()` only ever runs `n_tokens = 1, n_outputs = 1`, `ctx_dft` NEVER needs a `n_tokens = ubd` full-attention + `248,320`-vocab logits + `512`-expert MoE compute reservation!
    - Reserving `ctx_dft` with `pp` using the KV-only path (`n_outputs = 0, n_tokens = ubd`) and `tg` using `n_tokens = 1, n_outputs = 1` should shrink `ctx_dft`'s `ROCm0 compute buffer` from `557 MiB → ~40–100 MiB` at `256K` (**saving `~450 MiB` VRAM!**) and `94.5 → ~20–30 MiB` at `64K`!
  - `src/models/qwen4exp.cpp:778-804` (shortlist `out_head` + `out_tail` + `ggml_concat`):
    - Profile whether `out_tail` (`288` rows `Q6_K`) + `ggml_concat` (`[98304] + [288]`) costs noticeable µs/step (2 extra kernel launches + a `394 KiB` GPU copy on every draft step). If `> 40 µs/call` (`> 120 µs/step`), test packing a tiny `~288`-row `output` tail view or zero-copy single-kernel shortlist / dual-row-range `mmvq` (keep only if net positive & clean!).
  - **MTP Draft Policy Sweep (`common/speculative.cpp` / CLI flags):**
    - Now that `draft()` is `~3.8 ms/call` (and faster at `splits = 1`), sweep `--spec-draft-n-max 3` vs `4` and `--spec-draft-p-min 0.0 / 0.05 / 0.10 / 0.15` on `speed-64k` (`bench_k.sh` + `eval_prod_suite.py` + 3-prompt raw coding eval).

### Workstream 2 (`K2`) — Selective Per-Layer / Boundary-Only Static Warm Promotion
- **Verified zero-graph-rewrite support:**
  - `src/llama-graph.cpp:2623-2627` ALREADY enables `use_static_warm` **independently per layer `il`** whenever `layer.ffn_down_exps_warm != nullptr && layer.ffn_exp_map_warm != nullptr && layer.ffn_exp_map_cold_tail != nullptr`!
  - `src/llama-model.cpp:2197-2360` (`llama_model_base::init_dual_band_static_warm`) currently iterates over all 48 `db_layers` with a single uniform `k_warm`.
- **Clean extension (~35 lines in `src/llama-model.cpp`):**
  - Add **`LLAMA_DUAL_BAND_STATIC_WARM_LAYERS`** (comma-separated layer indices/ranges, e.g. `0,1,46,47` or `0-2,45-47`) that filters `db_layers` before dividing `LLAMA_DUAL_BAND_STATIC_WARM_MIB` across ONLY those selected layers — AND/OR **`LLAMA_DUAL_BAND_STATIC_WARM_SPEC`** (explicit per-layer `layer:k` map, e.g. `0:140,1:100,46:100,47:170`, where each layer gets its own `k_warm[il]` clamped to `n_cold[il] - 1`!).
  - **Math check (`DB33-Blend50`, `341` cold experts/layer):**
    - Boundary layers `blk.0, 1, 46, 47` have `~1.19–1.66 MiB/expert` (`blk.47` is `566.11 / 341 = 1.66 MiB/expert`; `IQ3_XXS` layers are `407.93 / 341 = 1.20 MiB/expert`).
    - Promoting e.g. `128–170` hottest cold experts on each of the top 4–8 K0-profiled CPU-stalling layers spends **`~800–1,600 MiB`** of `speed-64k`'s **`2,580 MiB` idle VRAM** (staying `< 31,500 MiB` Peak VRAM with full 3-slot ZC!) while adding ONLY **`8–16` GPU `MUL_MAT_ID` launches/step** (vs `+96` for uniform all-48-layer promotion!).
    - Even on `dual-2x64k` (`31,422 MiB`, `~878 MiB` spare VRAM), promoting the top 4 boundary layers with `~450–600 MiB` budget stays `< 32,200 MiB` and directly attacks the CPU cold-band bottleneck during 2-slot simultaneous decode!
  - **Verification:** Default env vars unset (`0`/empty) -> 100% untouched `verify_strata_disiri.sh` golden SHAs! Also check whether promoted layers maintain exact/equivalent outputs on `eval_prod_suite.py` (6/6 PASS) and `bench_dual_slot.py` (`512g` & `256g`).

### Workstream 3 (`K3`) — RDNA 4 (`gfx1201`) Prefill `MMQ` Fast Sign Negation & `qwen4exp` Micro-Op Fusion
- **Pre-audited `MMQ` prefill targets (`ggml/src/ggml-cuda/mmq-load-tiles.cuh`):**
  - Lines `1176-1180`: `ggml_cuda_mmq_load_tiles_iq2_xxs` (`__vcmpne4` + `__vsub4`)
  - Lines `1241-1245`: `ggml_cuda_mmq_load_tiles_iq2_xs` (`__vcmpne4` + `__vsub4`)
  - Lines `1311-1315`: `ggml_cuda_mmq_load_tiles_iq2_s` (`__vcmpne4` + `__vsub4` on `signs_packed_8[l]`!)
  - Lines `1379-1383`: `ggml_cuda_mmq_load_tiles_iq3_xxs` (`__vcmpne4` + `__vsub4`)
  - Lines `1450-1454`: `ggml_cuda_mmq_load_tiles_iq3_s` (`__vcmpne4` + `__vsub4` on `signs_packed_8[l]`!)
  - **Action:** Hoist `ggml_hip_neg4_pos(uint32_t grid, uint32_t sign4)` from `vecdotq.cuh` to `common.cuh` (under `#ifdef GGML_USE_HIP`) and apply it in all 5 `MMQ` tile loaders in `mmq-load-tiles.cuh`. Double-check the bit mapping for `iq2_s` and `iq3_s` (note that `((signs_packed_8[l] & 0x03) << 7) | ((signs_packed_8[l] & 0x0C) << 21)` puts bit `0` in byte `0`? Wait — **VERIFY CAREFULLY!** `(0x01 << 7) = 0x80` (byte 0), `(0x02 << 7) = 0x100` (byte 1!), `(0x04 << 21) = 0x800000` (byte 2), `(0x08 << 21) = 0x1000000` (byte 3)! Yes — bit `j` of `signs_packed_8[l] & 0xF` controls byte `j` of `grid_pos[0]` (`j=0..3`), and bit `j` of `(signs_packed_8[l] >> 4) & 0xF` controls byte `j` of `grid_pos[1]`! Verify 100% with `test-backend-ops test -b ROCm0 -o MUL_MAT` and `MUL_MAT_ID` across all 5 types!).
  - Benchmark prefill (`n=64, 512, 1024, 2048`) via `test-backend-ops perf -b ROCm0 -o MUL_MAT` and end-to-end `pp` on `speed-64k` + `ctx-160k` + `ctx-256k`!
- **Post-Track-J `qwen4exp` Micro-Op Fusion (`ggml/src/ggml-cuda/fusion.cu`):**
  - Use K0's fresh `rocprofv3` kernel histogram (sorted by total `count × (active + launch_gap)`) to pick the top 1–2 highest-ROI un-fused `qwen4exp` chains (for example: `shexp` `sigmoid -> mul -> add`, `build_cvec`, `DeltaNet` elementwise prep, or extending `ggml_cuda_should_fuse_mul_mat_vec_q` / `RMSNorm + quantize_q8_1`).
  - Keep ONLY fusions that pass `test-backend-ops`, `test-moe-cache-ops` (14/14), `GGML_CUDA_GRAPH_DEBUG=1` (zero graph regressions!), and deliver measurable end-to-end decode speedup with bit-exact `Q8_0` golden SHAs.

### Workstream 4 (`K4`) — `160K–256K` Long-Context Hardening (`f8_e4m3` KV & Deep-Prefill VRAM Hygiene)
- **Already-compiled `f8_e4m3` FlashAttention (`build-hip`):**
  - Test `-ctk f8_e4m3 -ctv f8_e4m3 -ctkd f8_e4m3 -ctvd f8_e4m3` vs `q8_0/q8_0` on `ctx-160k` (`~6%` smaller KV than `q8_0`, potentially faster FA kernels on RDNA 4) and check `eval_prod_suite.py` + needle recall!
  - Check whether `ctx-256k` with `f8_e4m3/f8_e4m3` fits (with K1's `~450 MiB` `ctx_dft` compute savings) OR whether `q4_0/q4_0` remains the 256K champ now with **`~450–600 MiB` extra VRAM safety margin**!
- **Deep-Prefill VRAM Hygiene (`230K` peak was `32,570 MiB`, leaving only `22 MiB` free!):**
  - Audit the `+248 MiB` `unaccounted` VRAM growth between `96K` (`5,101 MiB`) and `230K` (`5,349 MiB`) in `j4_needle_256k_q4.server.log` vs `j4_needle_256k_226k.server.log` (check `ggml-cuda.cu:885-902` `cuda_graphs` retention during long prefill + HIP workspace / FA split-KV temporary buffers).
  - Verify K1 (`ctx_dft` compute fix) + any VRAM hygiene fix keeps **`ctx-256k` 230K needle recall strictly `< 32,200 MiB` Peak VRAM** (with `>= 400 MiB` free VRAM margin!), 3-slot ZC, `0` swap growth, and 100% needle recall PASS!

---

## Strict Guardrails

1. **GPU Exclusivity:** Use `--device ROCm0` / `HIP_VISIBLE_DEVICES=0` exclusively (never touch `ROCm1` gfx1036 iGPU).
2. **Untouched Legacy Service:** **NEVER** modify, stop, disable, or restart `disiri-llama-server.service` (`qwen4-opt18-rc1` Vulkan).
3. **Zero Lingering Processes:** Stop every temporary `llama-*` process between steps and before finishing; stop `strata-disiri-llama.service` after any live smoke test.
4. **Production Ceilings:**
   - **Host RSS `<= 37.0 GiB`** (zero swap growth).
   - **Peak VRAM `< 32,300 MiB`** on ALL production profiles (`speed-64k`, `dual-2x64k`, `ctx-160k`, AND `ctx-256k` @ `230K` depth!).
   - **`>= 25 GiB` free on `/`** at all times (`91 GiB` free at start).
5. **Zero Downloads:** Do **not** download any model files.
6. **Correctness & Parity Gate:**
   - Every C++ engine change MUST pass `test-backend-ops` (`ROCm0` + `CPU`), `HIP_VISIBLE_DEVICES=0 build-hip/bin/test-moe-cache-ops` (14/14), `GGML_CUDA_GRAPH_DEBUG=1` (zero HIP-Graph regressions), and full 3-gate `tools/verify_strata_disiri.sh` (**100% bit-exact `Q8_0` MTP golden SHAs** `96602c52ea0bdc2e` / `ed16f9891ef8a678` / `d383e6a4f092f2d0` intact!).
   - Any newly promoted runtime default (selective static warm, `draft_max`/`p_min`, `f8_e4m3` KV, etc.) MUST pass 6/6 `eval_prod_suite.py` + exact 3-prompt coding eval + `bench_dual_slot.py` (`dual-2x64k`) / `230K` needle recall (`ctx-256k`).
7. **Git & Secret Hygiene:** Commit atomic C++ patches on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-k`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, verify zero secrets in `git diff --cached`, and push `main` + tag `track-k-...` to `origin`.

---

## Ordered Execution Plan (`K0 -> K1 -> K2 -> K3 -> K4 -> K5`)

### Step K0 — Clean Host Sanity, Track J Baseline & Fresh Post-Track-J `rocprofv3` Trace
1. Confirm clean host state (`pgrep -af 'llama-'`, both services inactive, `>= 90 GiB` free on `/`) and run `/home/asens/Projects/STRATA/tools/verify_strata_disiri.sh --quick`.
2. Record baseline `k0_baseline_64k` via `handoff_k/bench_k.sh --label k0_baseline_64k --prompts "512 4096 24576"` (expected: `~79.8 / 75.9 / 64.7 t/s`, `29,719 MiB` Peak VRAM).
3. Capture a fresh **post-Track-J `rocprofv3 --kernel-trace`** on `5e179da` (`1×64K` single-user verify step + `2×64K` 2-slot verify step) AND a per-layer CPU `cold_out` vs GPU `hot_out` stall table (`il = 0..47`) so K1, K2, and K3 are 100% data-driven. Save summary to `handoff_k/results/k0_rocprof_summary.txt`.

---

### Step K1 — Single-Split Pure-GPU MTP (`ctx_dft` `splits = 2 → 1`), Compute-Buffer Slimming & Draft Policy Tuning
1. **Diagnose & Eliminate `ctx_dft` `splits = 2`:**
   - Inspect why `ctx_dft` creates 2 splits (`ROCm_Host compute buffer = 44.51 MiB`) in `src/models/qwen4exp.cpp:613-807` (`inp_hyb->get_recr()->s_copy`, `inp->tokens`, `inp->h`, or `inp_attn`).
   - Fix cleanly so BOTH `draft-mtp::process()` (`nodes = ~43`) and `draft-mtp::draft()` (`nodes = ~156`) run with **`splits = 1`** on `ROCm0` (`ROCm_Host compute buffer ~ 0 MiB`) and capture cleanly into a single-split HIP Graph!
2. **Eliminate `ctx_dft` `557 MiB` Compute-Buffer Bloat at `160K–256K`:**
   - Update `ctx_dft`'s `sched_reserve` / `graph_reserve` path so `pp` reserves using KV-only (`n_outputs = 0`) and `tg` reserves `n_tokens = 1, n_outputs = 1` (reclaiming `~300–450 MiB` VRAM on `ctx-160k`/`ctx-256k` and `~60+ MiB` on `speed-64k`!).
3. **Shortlist `out_head + out_tail` Audit & Draft Policy Sweep:**
   - Measure `out_tail` + `ggml_concat` cost in K0's trace; optimize if `> 40 µs/call`.
   - Sweep `--spec-draft-n-max 3` vs `4` and `--spec-draft-p-min 0.0 / 0.05 / 0.10 / 0.15` on `speed-64k` (`bench_k.sh` + `eval_prod_suite.py` + 3-prompt coding eval).
4. Verify `GGML_CUDA_GRAPH_DEBUG=1`, `test-moe-cache-ops` (14/14), and `verify_strata_disiri.sh --quick` (**bit-exact `Q8_0` golden SHAs**). Commit atomic patch on `strata-disiri`.

---

### Step K2 — Selective Per-Layer / Boundary-Only Static Warm Promotion
1. Extend `llama_model_base::init_dual_band_static_warm()` (`src/llama-model.cpp:2197-2360`) with:
   - `LLAMA_DUAL_BAND_STATIC_WARM_LAYERS` (comma-separated layers/ranges, e.g. `0,1,46,47`) to focus `LLAMA_DUAL_BAND_STATIC_WARM_MIB` ONLY on selected high-stall layers, AND
   - `LLAMA_DUAL_BAND_STATIC_WARM_SPEC` (explicit per-layer `il:k` map, e.g. `0:140,1:100,46:100,47:170`) for exact per-layer tuning driven by K0's per-layer stall table!
2. Sweep selective warm configs on:
   - **`speed-64k`:** spend `~800–1,800 MiB` of idle VRAM on the top 4–8 stalling layers (keep Peak VRAM `< 31,800 MiB`, 3-slot ZC intact!). Target **`82–85+ t/s`** synth and **`81–85+ t/s`** raw coding!
   - **`dual-2x64k`:** spend `~400–650 MiB` of idle VRAM on the top 4 stalling layers (keep Peak VRAM `< 32,200 MiB`, 3-slot ZC intact!). Run `handoff_h/bench_dual_slot.py` (`512g` & `256g`), targeting **`103–108 t/s` (512g) / `118–125+ t/s` (256g)**!
3. Verify default unset env passes `verify_strata_disiri.sh --quick` with **bit-exact `Q8_0` golden SHAs**, and promoted warm config passes 6/6 `eval_prod_suite.py` + `GGML_CUDA_GRAPH_DEBUG=1`. Commit atomic patch on `strata-disiri`.

---

### Step K3 — RDNA 4 (`gfx1201`) Prefill `MMQ` Fast Sign Negation & `qwen4exp` Micro-Op Fusion
1. **Port `ggml_hip_neg4_pos` to `mmq-load-tiles.cuh`:**
   - Move `ggml_hip_neg4_pos` to `ggml/src/ggml-cuda/common.cuh` (`#ifdef GGML_USE_HIP`) and replace emulated `__vcmpne4` + `__vsub4` in `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s` tile loaders (`mmq-load-tiles.cuh:1176-1454`).
   - Run `test-backend-ops test -b ROCm0 -o MUL_MAT` & `MUL_MAT_ID` across all 5 types + `test-backend-ops perf -b ROCm0 -o MUL_MAT` (`n=64, 512, 1024, 2048`), and benchmark end-to-end `pp` on `speed-64k` (`1,263 / 1,526 / 1,296 → ? t/s`).
2. **K0-Driven `qwen4exp` Micro-Op Fusion (`ggml/src/ggml-cuda/fusion.cu`):**
   - Implement the top 1–2 highest-ROI un-fused `qwen4exp` chains revealed by K0's `rocprofv3` kernel histogram (only keep if `test-backend-ops` + `test-moe-cache-ops` 14/14 + `GGML_CUDA_GRAPH_DEBUG=1` + bit-exact `Q8_0` golden SHAs + measurable net `tg` gain!).
3. Commit atomic patch(es) on `strata-disiri`.

---

### Step K4 — `160K–256K` Hardening (`f8_e4m3` KV Benchmark & Deep-Prefill `< 32,200 MiB` VRAM Hygiene)
1. **Benchmark `f8_e4m3` KV (`-ctk f8_e4m3 -ctv f8_e4m3 -ctkd f8_e4m3 -ctvd f8_e4m3`) on `ctx-160k`:**
   - Compare `pp`, `tg` (up to `153K`), Peak VRAM, and `eval_prod_suite.py` (6/6) vs `q8_0/q8_0`. Promote `f8_e4m3` ONLY if it decisively beats `q8_0` on speed/VRAM with 6/6 quality parity!
2. **Audit & Fix `ctx-256k` `230K` Deep-Prefill VRAM Margin:**
   - Re-run `handoff_j/bench_j4_needle_and_cache.py` (`230K` needle) after K1 (`ctx_dft` compute fix) + K3 (`MMQ` fast-neg prefill).
   - If `unaccounted` VRAM still climbs toward `32,300 MiB` during `230K` prefill, audit `ggml-cuda.cu:885-902` (`cuda_graphs` eviction / workspace release) and cap/prune cleanly so **`230K` needle recall runs strictly `< 32,200 MiB` Peak VRAM**, 3-slot ZC, `0` swap growth, and faster `pp`!

---

### Step K5 — Real-Workload Validation, Deployment, Patch Sync, Full 3-Gate Regression & GitHub Push
1. Run full end-to-end validation of the final Track K stack across all 4 production profiles:
   - `speed-64k`: `bench_k.sh` synth (`962/7722/46757`, `512g` & `256g`), `eval_prod_suite.py` (6/6 PASS), exact 3-prompt raw coding eval, `--cache-ram 3072` multi-repo warm TTFT check (`<= 37.0 GiB` RSS, `0` swap).
   - `dual-2x64k`: `handoff_h/bench_dual_slot.py` (`512g` & `256g`, `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0` swap).
   - `ctx-160k` & `ctx-256k`: `bench_k.sh` (`153K` / `211K`), `230K` needle recall (`< 32,300 MiB` Peak VRAM!), `eval_prod_suite.py` (6/6 PASS).
2. Update `scripts/launch_strata_disiri.sh` (add promoted selective static warm defaults per profile, `draft_max`/`p_min`, or `f8_e4m3` if promoted), `scripts/strata-disiri-llama.service`, `/home/asens/.config/systemd/user/strata-disiri-llama.service` (`daemon-reload`), and `scripts/switch_disiri_model.sh`. Run live authenticated systemd smoke test (`TRACK_K_SMOKE_OK`) and stop cleanly.
3. Tag `llama.cpp` `strata-disiri` as `strata-disiri-track-k`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, and pass full 3-gate `tools/verify_strata_disiri.sh` (**100% bit-exact `Q8_0` golden SHAs**) + `HIP_VISIBLE_DEVICES=0 build-hip/bin/test-moe-cache-ops` (`14/14`).
4. Write `/home/asens/Projects/STRATA/handoff_k/results/FINAL_REPORT_K.md`, update `handoff_k/state_k.json` and `README.md`.
5. Final audit: zero lingering `llama-*` processes, `disiri-llama-server.service` untouched (`inactive`), `strata-disiri-llama.service` inactive, `>= 25 GiB` free on `/`, zero secrets in `git diff --cached`; commit on `main`, create annotated tag `track-k-85tps-single-split-mtp`, and run `git push origin main --follow-tags`.
