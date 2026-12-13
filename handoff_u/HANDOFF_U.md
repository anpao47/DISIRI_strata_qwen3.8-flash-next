# STRATA-DISIRI Track U Handoff: Final GEMM/VRAM Floor Squeeze (`2.76 ms/c` rocBLAS/`mul_mat_q` Elimination + Global Warm Reinvestment) + Speculative Drafting Leap (Parallel Block-Diffusion `DFlash` Drafter `-1.1 GiB` VRAM & 100% On-Policy Mixed-KL `DistillS3` MTP)

**Date:** 2026-12-13  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3: CCD0 cores `0–7`, CCD1 cores `8–15`) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `79 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` → `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-t-dense-fusion-spec-beam-distill-s2`, HEAD `08cf824`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `7cb0139`, tag `strata-disiri-track-t`, 60 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_u/state_u.json`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_u/bench_u.sh` (plus `/home/asens/Projects/STRATA/handoff_s/run_s3_matrix.py`, `/home/asens/Projects/STRATA/handoff_t/bench_t2_2_ab.py`, `/home/asens/Projects/STRATA/handoff_d/eval_prod_suite.py`, `/home/asens/Projects/STRATA/handoff_d/d2_coding_audit.py`)  
**Local Assets Ready:** `DB33-Blend50-Fused` (`55 GiB`), `IQ3_S` (`78 GiB`), `MTP-shared-IQ4_NL-exps-Fused` (`1.5 GiB`, default `MTP_DISTILL=0`), `MTP-shared-IQ4_NL-exps-Fused-DistillR1` (`1.5 GiB`, `MTP_DISTILL=r1`), `MTP-shared-IQ4_NL-exps-Fused-DistillS1` (`1.5 GiB`, `MTP_DISTILL=s1`), `MTP-shared-IQ4_NL-exps-Fused-DistillS2` (`1.5 GiB`, `MTP_DISTILL=s2`), `MTP-shared-Q8_0` (`2.6 GiB`), `profiles/qwen38_125b_db33.imatrix` (`627 MiB`), `profiles/qwen38_125b_blend50_coding_merged8k.epf1`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `handoff_t/results/t1_rocprof_summary.txt`, `handoff_t/results/FINAL_REPORT_T.md`.

---

## Executive Context & Two Connected Pillars (`U1` Final Hardware Floor + `U2` Speculative Drafting Leap)

Track T (`08cf824` / `7cb0139`, 60 patches over `5e01c72`) completed the pre-track correctness hardening pass (`d55f4f0`, Patch `0058`), shipped bit-exact sibling dense `MMVQ` pair/triple fusion (`1a67456`, Patch `0059`, `-82` dispatches/cycle), unlocked RDNA 4 `MMVQ n <= 12` and tuned `mul_mat_vec_q_moe rpb=4/8` (`7cb0139`, Patch `0060`, slashing MoE kernel time `8.03 → 6.128 ms/c`, `-23.7%`), proved forked 2-branch speculative beam verification is a hardware NO-GO on RDNA 4 GDN+MoE (`n=10` verify costs `+38–40%` vs `+10.2%` acceptance gain), and shipped opt-in RoPE-jittered balanced `DistillS2` (`MTP_DISTILL=s2`, `103.29 t/s` on `t=0.6` raw coding `+5.05%`, `90.09 t/s` on `53K` repo-edit `+3.71%`).

Verified Track T production baselines (`7cb0139`, all 3-gate `verify_strata_disiri.sh` golden SHAs 100% bit-exact, all 6 profiles `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0.0 MiB` swap delta, `0` HIP-Graph failures):
- **Gate 1 / Gate 2 / Gate 3 (`verify_strata_disiri.sh`, 100% Bit-Exact):** Gate 1 **`81.21 / 91.20 t/s`**, Gate 2 **`84.09 / 88.61 t/s`**, Gate 3 **`95.85 / 93.48 t/s`** (`pp=1,356.2 / 1,672.9 t/s`, `33.16 GiB` RSS, `zc=570`).
- **`speed-64k` (`gwarm=2580`, `admax=1[2..6]`, `hngram=1`, `hchain=1`, `cache-ram=3072`):** **`115.19 / 108.92 / 116.13 t/s`** (`dmax=4 h=0`), `6/6` prod **`91.22 avg / 101.93 peak`** (**`91.73 / 101.69`** w/ `s1`), `101.14 t/s` raw greedy / **`103.29 t/s`** raw `t=0.6` (`s2`), `123.31 / 133.65 t/s` edit/multi-turn, `32,152.8 MiB` VRAM, `35.34 GiB` RSS.
- **`ctx-160k` (`gwarm=920`, `L47:341`):** `144.8K` pp **`1,260.5 t/s`** / `46.30 t/s` tg, needle PASS, `31,854.7 MiB` VRAM, `32.56 GiB` RSS.
- **`ctx-256k` (`gwarm=1000`, `0:64,47:341`):** `6/6` prod PASS (**`78.58 avg / 87.74 peak`**), `57K` repo-edit `90.72 t/s`, **`233.2K` needle PASS (`1,221.9 pp / 50.37 tg`)**, `31,850.7 MiB` VRAM, `33.89 GiB` RSS.
- **`dual-2x64k` (`gwarm=1350`):** combined 2-slot **`151.30 t/s`**, `37.8K` reuse `74.76 t/s`, `32,165.4 MiB` VRAM, `34.13 GiB` RSS.
- **`quad-4x32k` (`gwarm=870`, `L47:341`):** combined 4-slot **`169.23 t/s`** (wall `148.89`), `28.4K` reuse `84.39 t/s`, `32,157.4 MiB` VRAM, `33.59 GiB` RSS.
- **`dual-2x128k` (`gwarm=920`, `L47:341`):** combined 2-slot **`142.50 t/s`** (wall `128.64`), `97.8K` pp **`1,286.1 t/s`** / `72.21 t/s` tg (key PASS), `31,671.7 MiB` VRAM, `32.73 GiB` RSS.

Post-Track-T `rocprofv3` (`handoff_t/results/t1_rocprof_summary.txt`: `25.43 ms/c` GPU busy across `1,655.9` dispatches/cycle) exposes **two clear remaining frontiers** executed in order **`U1` (Bit-Exact GEMM/VRAM Floor Cleanup) → `U2` (Speculative Drafting Leap: `DFlash` Parallel Block-Diffusion Drafter & On-Policy Mixed-KL `DistillS3`)**:

---

## Pillar 1 — Workstream U1: Close the Last Visible GPU/VRAM Floor Gaps (`+4–8%` Bit-Exact, `0.0000` Target KLD)

From [t1_rocprof_summary.txt](file:///home/asens/Projects/STRATA/handoff_t/results/t1_rocprof_summary.txt):
- **`Cijk_Alik_Bljk_S_B_Bias_HA_S_SAV_UserArgs_MT6...` (rocBLAS SGEMM): `6.2` calls/c, `1.693 ms/c` (`6.65%` of GPU time!)**
- **`mul_mat_q<...>` (`MMQ` prefill tiles): `18.7` calls/c, `1.069 ms/c` (`4.20%` of GPU time!)**
- Together those `24.9` calls/c consume **`2.762 ms/c` (`10.85%` of all GPU busy time)** during steady-state `n=5` decode/verify!
- Meanwhile `mul_mat_vec_q` still fires `277.9/c` (`5.425 ms/c`) and `moe_weighted_reduction_f32` still carries `~2.4 ms/c` of CPU cold-band wait bubble on `speed-64k`.

### U1.1 — Eliminate Unintended `rocBLAS` (`1.693 ms/c`) & `mul_mat_q` (`1.069 ms/c`) Fallbacks During Decode/Verify
1. **Step U0 Exact Tensor Attribution First (`handoff_u/results/u0_gemm_vram_audit.txt`):**
   - Instrument one steady-state `speed-64k dmax=4` decode/verify cycle (via temporary debug env flag or `ggml_cuda_op_mul_mat` counter — never left noisy in default logs!) to print the exact `(op, src0->name, src0->type, ne00, ne01, ne11, path)` of EVERY node taking **`rocBLAS` (`cublas`)** or **`mul_mat_q` (`mmq` / `use_mmq_few`)** during `ne11 <= 12`.
   - Identify specifically:
     - Which `6.2/c` `F32`/`BF16` tensors hit rocBLAS (`Cijk_Alik...`) instead of `MMVF` (suspects: `BF16` `indexer.q_proj`/`indexer.k_proj`, `per_layer` projections, `attn_output`, `eh_proj`, or `F32` tensors with `ne11 > mmvf_max` / non-aligned dims / `BF16` lacking an RDNA 4 `MMVF` fast path!).
     - Which `18.7/c` quantized tensors hit `mul_mat_q` (`mmq`) instead of `MMVQ` (suspects: `use_mmq_few` in `ggml-cuda.cu:2296` firing for `Q6_K`/`Q8_0`/`IQ4_XS` at `ne11=5`, or `output.weight` `Q6_K`, or `Q4_0` draft shortlist `lm_head`!).
2. **Targeted Bit-Exact RDNA 4 Fixes (`mmvq.cu`, `mmvf.cu`, `ggml-cuda.cu`, `fusion.cu`):**
   - **BF16 / F32 `MMVF` Fast Path on RDNA 4:** If `BF16` tensors (`indexer.*`, etc.) fall into rocBLAS because `mmvf.cu` only dispatches `F32`/`F16`, add a clean `BF16` `MMVF` specialization (or unlock `ne11 <= 12` for those exact shapes) and verify `test-backend-ops -b ROCm0 -o MUL_MAT` passes `100%`!
   - **Re-evaluate `use_mmq_few` Thresholds on RDNA 4 (`gfx1201`)**: Measure `MMVQ` (with T1.3's `rpb` & `n<=12` unlock!) vs `MMQ` (`use_mmq_few`) head-to-head on each of the `18.7/c` offending shapes (`n=1..12`), keeping whichever is strictly faster and 100% bit-exact.
   - **Remaining Dense `MMVQ` Pair Fusions:** Check the top repeated same-`src1` `mul_mat_vec_q` pairs left in the `277.9/c` list (e.g., `hc_down + hc_inject` or `attn` / `gdn` siblings missed by T1.1) and fuse only where `rocprofv3` confirms a real wall-clock win and `!ggml_cuda_tensors_overlap` holds.
   - **Strict Gate:** Zero compiler warnings, `test-backend-ops -b ROCm0 -o MUL_MAT` & `MUL_MAT_ID` 100% PASS, Gate 1–3 golden SHAs **100% bit-exact** (`verify_strata_disiri.sh --quick`). Commit atomic patch on `strata-disiri`.

### U1.2 — Reclaim `~200–350 MiB` VRAM & Reinvest into `LLAMA_DUAL_BAND_GLOBAL_WARM_MIB`
1. **Step U0 Exact VRAM Breakdown (`u0_gemm_vram_audit.txt`):**
   - Capture exact per-buffer VRAM breakdown on `speed-64k` (`32,152.8 MiB / 32,624 MiB`): target weights, warm pool (`2,571 MiB`), 3-slot ZC staging (`3 × 458 = 1,374 MiB`), target compute buffer, `ctx_dft` weights (`1,457 MiB` + `135 MiB` Q4 shortlist), `ctx_dft` KV + compute buffer, HIP-Graph capture overhead, and `ROCm0` runtime overhead.
2. **Safe Zero-Quality-Loss VRAM Tightening (Only if >= 150 MiB cleanly reclaimed):**
   - Audit `ctx_tgt` compute buffer peaks during decode vs prefill (`sched_reserve`), `ctx_dft` `n_ctx` / `dwin` KV allocation (when `LLAMA_MTP_DRAFT_KV_WINDOW=4096` + `SINKS=256`, `ctx_dft` only ever reads `<= 4,352` KV cells, yet allocates a full `64K–256K` KV ring!), and duplicate staging allocations.
   - **High-leverage check:** On `ctx-160k` / `ctx-256k` / `dual-2x128k`, check how much VRAM `ctx_dft`'s layer-48 KV cache currently consumes (at `256K`, `1` layer × `2` KV heads × `256` head_dim × `2` (K+V) is modest, ~`140–280 MiB` in `q4_0`/`q8_0`/`f16`; check exact MiB in `llama_kv_cache` logs first!).
   - Reinvest every cleanly reclaimed `>= 100 MiB` into `LLAMA_DUAL_BAND_GLOBAL_WARM_MIB` (e.g., `2580 → 2780..2900 MiB` on `speed-64k`), keeping continuous peak VRAM strictly `< 32,300 MiB` (`>= 324 MiB` safety margin) and `0` HIP-Graph failures across all 6 profiles!
   - Run post-U1 `rocprofv3` summary -> save to `handoff_u/results/u1_rocprof_summary.txt` (delete raw trace CSVs immediately!).

---

## Pillar 2 — Workstream U2: Speculative Drafting Leap (`+10–25%` Real-World Decode, `0.0000` Target KLD)

Track T proved two critical scientific facts:
1. **Why parallel 2-branch target verification failed (T2.1):** On RDNA 4 hybrid GDN+MoE, doubling target verify batch `n=5 → n=10` costs `+38–40%` verify time (2× MoE matvecs + 2× GDN state updates), so only **single-chain** high-yield / low-latency drafting wins.
2. **Why sequential 1-layer MoE MTP drafting is now a major bottleneck:** Each verification cycle spends **`~5–7 ms`** running `4–6` sequential autoregressive MTP steps **AND** locks **`1,457 MiB` + `135 MiB` = `~1.6 GiB` VRAM** just for the 512-expert MTP block!

Track U attacks this with **two complementary, zero-target-KLD tracks**:

---

### U2.1 — Parallel Block-Diffusion Drafter (`DFlash`) for `Qwen3.8-Flash-Next` (`-1.1 GiB` VRAM + Single-Pass `d=8..16` Drafting!)

**PRE-AUDITED ENGINE READINESS (Already Native in `STRATA/llama.cpp`!):**
- `llama.cpp/src/models/qwen4exp.cpp:367–379, 530–534`: `qwen4exp` **ALREADY implements DFlash target feature extraction** (`res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc)` collapsing `hc=4` streams into `[2560, T]`)!
- `llama.cpp/src/models/dflash.cpp:1–637`: Full native **`LLM_ARCH_DFLASH`** model loader & graph builder, including:
  - Borrowing `token_embd.weight` and `output.weight` directly from `ctx_other` (target model) — **zero duplicate embedding/LM-head VRAM!**
  - Optional reduced draft vocab (`d2t` mapping) or full/shortlisted shared `output.weight`.
  - Optional **SWA Bounded Replay** (`attention.sliding_window` + `attention.sliding_window_pattern`) so draft KV VRAM stays tiny and `O(1)` even at `ctx-256k`!
- `llama.cpp/common/speculative.cpp:79, 993–1035`: Full native **`--spec-type draft-dflash`** (`COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH`) with **device-resident zero-copy target feature injection (`use_dev_features`, `LLAMA_DFLASH_DEV`)**!

**WHY DFLASH IS A DOUBLE MULTIPLIER ON DISIRI:**
1. **Latency win (`-4 to -5 ms/cycle`):** A compact **4–5 layer dense transformer DFlash drafter** (`n_embd=2560, n_head=20, n_head_kv=4, head_dim=128, n_ff=5120`, `block_size=8` or `12`, extracting 5 evenly spaced target layers `target_layers=[4, 14, 24, 34, 44]`) drafts **`7–11` tokens in ONE single parallel forward pass (`~1.5–2.2 ms`)** instead of `4–6` sequential MTP passes (`~5.5–7.0 ms`)!
2. **VRAM win (`-1,100 MiB` VRAM -> `+4–6` MORE full GPU warm layers!!):**
   - `5` dense layers × `~60M` params = `~300M` params + `fc` feature projection `[5*2560 -> 2560]` (`32.8M`) = **`~335M` params -> `~360 MiB` in `Q8_0`** (vs `1,457 MiB` `IQ4_NL` MoE MTP + `135 MiB` Q4 shortlist = **`-1,232 MiB` VRAM freed!!**).
   - Reinvesting `+1,100 MiB` into `LLAMA_DUAL_BAND_GLOBAL_WARM_MIB` (`2580 → ~3,680 MiB` on `speed-64k`, `1000 → ~2,100 MiB` on `ctx-256k`, `870 → ~1,970 MiB` on `quad-4x32k`) promotes **5–6 additional full cold layers onto R9700 GPU**, cutting target verify CPU `cold_out` stalls by another **`~1.5–2.5 ms/c`**!

**Step-by-Step Execution Plan for U2.1 (`DFlash`):**
1. **U2.1-A — Engine Smoke Test & Architecture Audit (`dflash.cpp` + `speculative.cpp`):**
   - Read `llama.cpp/src/models/dflash.cpp` (full graph builder: `fc`, `hidden_norm`, target KV injection cross-attention, block-diffusion bidirectional mask over `[id_last, <mask> * (block_size-1)]`, `rope_sections`, `mask_token_id` metadata key).
   - Verify `--spec-type draft-dflash` works end-to-end with `DB33-Blend50-Fused` (`qwen4exp`) using a synthetic tiny random-weight `dflash` GGUF first (check `use_dev_features`, `t_layer_inp` extraction on `qwen4exp`, `0` HIP-Graph failures, exact `t_layer_inp` parity vs PyTorch, and measure exact **raw `draft-dflash` forward-pass latency in ms** for `n_layer=4` vs `n_layer=5`, `block_size=8` vs `12` BEFORE spending GPU hours training!).
   - **Early Hardware Gate:** Measure `draft-dflash` single-pass latency (`<= 2.5 ms` for `block_size=8`) and verify `use_dev_features=true` + `0` HIP-Graph fails + exact `>= 1,000 MiB` VRAM savings vs MTP. If any engine wiring bug exists in `dflash.cpp` / `speculative.cpp` for `qwen4exp` (e.g., `dflash` + `IMRoPE` sections `[32, 0, 0, 0]`, `dflash` + `GPU_ARGMAX`, or `dflash` + `HYBRID_NGRAM`), fix cleanly in an atomic commit.
2. **U2.1-B — Isolated PyTorch ROCm 7.13 Setup & 100% On-Policy Feature Extraction (`/var/tmp/u2_work`):**
   - **CRITICAL STORAGE RULE:** NEVER put venv or shards in `/tmp` (30G RAM-backed `tmpfs`) and NEVER touch `.venv`! Create `/var/tmp/u2_work/venv` using `/home/asens/.hermes/tools/uv-0.13.5-linux-x64/uv` (`torch==2.9.1+rocm7.13.0rc2`, `rocm[libraries]==7.13.0rc2`, `numpy`, `pyyaml` from `https://rocm.prereleases.amd.com/whl/gfx120X-all/`). Enforce `>= 25 GiB` free on `/` at all times!
   - Build a **100% ON-POLICY, LEAK-FREE CORPUS** generated exclusively by `DB33-Blend50-Fused` on `quad-4x32k` (`~169 t/s` combined, zero off-policy `/usr/include` or stdlib files, zero overlap with `eval_prod_suite.py`, `d2_coding_audit.py`, `verify_strata_disiri.sh`, `bench_server.py`, `run_s3_matrix.py`):
     - **50% Greedy (`temp=0.0`) + 50% Sampled (`temp=0.6`, `top_p=0.95`)** rollouts (~`500–600` diverse rollouts total -> ~`300K–400K` tokens -> ~`30–35 min` on `quad-4x32k`):
       - **45%** `<think>` chat / algorithms / math / systems / JSON / tool-calling / debugging
       - **35%** raw `/completion` code & systems (C++, Python, Rust, Go, TypeScript, SQL, HIP/CUDA, Bash, CMake, unified diffs — zero chat template!)
       - **20%** multi-turn code-edit & `2K–6K` long-prefix on-policy continuations (real long-prefix prompts with on-policy completions!)
     - Save the generated rollout dataset cleanly (`on_policy_u2.json`) so **BOTH U2.1 (`DFlash`) AND U2.2 (`DistillS3`)** reuse the exact same high-quality 100% on-policy corpus!
   - Write a C++ extractor `/var/tmp/u2_work/extract_u2_data.cpp` linked against `build-hip/bin/libllama.so` that runs `DB33-Blend50-Fused` and extracts:
     - For **U2.1 (`DFlash`)**: per-row INT8-quantized `t_layer_inp` for the 5 target layers `[4, 14, 24, 34, 44]` (`5 × 2560 = 12,800` int8 bytes/token -> `~6.14 MB` per `T=480` window -> `2,048` windows = `12.6 GiB`!) + `h_tgt` (or exact top-1 / `output_hc` hidden `[2560]` in FP16 = `2.46 MB/window` -> total `~17.6 GiB` for `2,048` train + `128` val windows, leaving `~55+ GiB` free on `/`!).
     - Note: Storing `h_tgt` (`10,240` INT8) OR `teacher_head_h` (`2,560` FP16) directly lets PyTorch compute exact full-vocab teacher KL via `_ChunkedLMHeadKL` with zero disk bloat!
3. **U2.1-C — Pre-Step-0 Parity Gate + Training (`DFlash` Block-Diffusion Objective):**
   - Implement exact PyTorch FP32 `Qwen4ExpDFlash` matching `llama.cpp/src/models/dflash.cpp` bit-for-bit; verify **pre-step-0 parity** against `llama.cpp` at BOTH `pos_offset=0` AND `pos_offset=16384` (`>= 0.995` hidden cosine, `>= 98%` top-1 agreement) BEFORE training!
   - Train `Qwen4ExpDFlash` (`~335M` params, pure FP32 compute, explicit math attention, RoPE jitter `[0, 65536]`):
     - Standard DFlash parallel block-diffusion training: randomly sample anchor positions across each `T=480` window; condition cross-attention KV on the target features (`fc(concat(layer_inp[5]))`) up to each anchor; feed noisy block `[tok_anchor, <mask> * (B-1)]` (`B=8` or `12`); supervise all `B-1` masked positions simultaneously with **mixed Forward + Reverse KL (`0.5 FKL + 0.5 RKL`)** + **hard cross-entropy on target argmax (`0.15 CE`)** with exponentially decaying position weights `[1.0, 0.90, 0.80, 0.72, 0.65, 0.58, 0.52]`!
     - Log held-out val metrics (`acc[1..B-1]`, strict prefix `mean_len_d7` at both `native` and `+16384`) to `handoff_u/results/u2_1_dflash_train.json`.
   - Quantize to `Q8_0` via `libggml-base.so` `ggml_quantize_chunk`, export atomically to `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/dflash-Qwen3.8-Flash-Next-5L-Q8_0.gguf` (`~360 MiB`), and verify quantized held-out val parity!
4. **U2.1-D — Controlled 4-Suite Live A/B (`DFlash` + Reinvested `gwarm` vs Track U1 `IQ4_NL-Fused` MTP):**
   - Test BOTH:
     - `DFlash` at matched `gwarm=2580` (isolates pure drafter latency & acceptance gain), AND
     - `DFlash` with its reclaimed VRAM reinvested into `gwarm` (`~3,500–3,650 MiB` on `speed-64k`, `~2,000 MiB` on `ctx-256k`, `~1,850 MiB` on `quad-4x32k`, keeping `< 32,300 MiB` peak VRAM, `0` graph fails, `6/6` prod PASS, `233K` needle PASS!).
   - Save to `handoff_u/results/u2_1_dflash_ab.json`.
   - **Strict Promotion Gate:** Promote `DFlash` to default ONLY if it clears **`>= +8%` net `t/s` across ALL 4 suites** (`eval_prod_suite`, raw greedy, raw `t=0.6`, `ctx-256k` `53K` edit) with `0` regressions, `6/6` prod PASS, `233K` needle PASS, `< 32,300 MiB` VRAM, `0` graph fails; otherwise expose cleanly as opt-in `SPEC_TYPE=dflash` / `MTP_DISTILL=dflash`!

---

### U2.2 — 100% On-Policy Mixed Forward+Reverse KL `DistillS3` MTP (`mtp-...-DistillS3.gguf`)

Why run U2.2 (either as the primary MTP upgrade if `DFlash` hits a ceiling OR as a direct head-to-head comparison against `DFlash` using the exact same on-policy corpus):
- **Exact root-cause fix from Track T's `DistillS2` postmortem:**
  - `DistillS2` improved `raw_t06` (`+5.05%` to `103.29 t/s`) and `53K` repo-edit (`+3.71%`, `mean_len +1.344`), and achieved exact `+16384` RoPE invariance (`4.1285` == `4.1285`), **but** dipped `-2.67%` on greedy `eval_prod_suite` and `-1.97%` on raw greedy because ~35% of its training windows were off-policy `/usr/include` + Python stdlib files (not generated by `DB33`) + pure Forward KL (mode-covering, which flattens greedy argmax peaks).
- **`DistillS3` Exact Recipe (Fixing BOTH Causes):**
  1. **100% On-Policy `DB33-Blend50-Fused` Corpus (ZERO off-policy headers/stdlib):** Reuse U2.1's `50% greedy + 50% temp=0.6` on-policy rollouts (`2,048` train + `128` val windows @ `T=480`: 45% `<think>` chat/reasoning/JSON/tools, 35% raw `/completion` code/systems, 20% multi-turn & `2K–6K` real long-prefix).
  2. **Mixed Forward + Reverse KL (`0.50 FKL + 0.40 RKL + 0.10 Anchor_KL`)**:
     - Implement exact analytical `_ChunkedLMHeadMixedKL` in pure FP32 (computing `FKL = sum pt * (log pt - log ps)` AND `RKL = sum ps * (log ps - log pt)` in the same vocab-tiled pass! Exact gradient of RKL w.r.t. student logits `z_s`: `ps * (log_ps - log_pt - RKL)` — mode-seeking, sharpening top-1 greedy argmax agreement without collapsing `t=0.6` entropy!).
  3. **Higher Expressivity:** All 25 dense `blk.48` tensors (`88.93M`) + **rank-32 LoRA** on all 512 routed experts (`115.3M` LoRA params, still fits comfortably in `~22.5 GiB / 32 GiB` VRAM with Track T's split `forward_pre_router` / `forward_post_router` fixed-`top_idx` checkpointing!).
  4. **RoPE Jitter `[0, 65536]` on 60% of sequences** (retaining `DistillS2`'s exact `+16384` RoPE invariance).
  5. Export quantized `IQ4_NL`/`Q8_0` via `libggml-base.so` `ggml_quantize_chunk` to `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS3.gguf` (`1,457.48 MiB`).
  6. **Immediately delete `/var/tmp/u2_work`** after U2.1 & U2.2 exports and quantized val checks (reclaiming disk back to `>= 75 GiB` free on `/`)!
  7. Run controlled 4-suite live A/B (`baseline` vs `DistillS1` vs `DistillS2` vs `DistillS3` vs `DFlash`) via `handoff_t/bench_t2_2_ab.py` (extended for U2) -> save to `handoff_u/results/u2_2_distill_s3_ab.json`.
  8. **Strict Promotion Gate:** Promote `DistillS3` (or `DFlash`) to default ONLY if it clears **`>= +6%` net `t/s` (or `>= +0.25` `mean_len`) across ALL THREE of `eval_prod_suite`, raw greedy coding, and `ctx-256k` `53K` repo-edit with `0` regressions**; otherwise expose cleanly as opt-in `MTP_DISTILL=s3` (and `SPEC_TYPE=dflash` if applicable) while keeping `IQ4_NL-exps-Fused` as default.

---

## Step U3 — Full 6-Profile Hardened Matrix, Deployment, Patch Sync, Full Verification, Report & Push

1. **Full 6-Profile Hardened Matrix (`handoff_s/run_s3_matrix.py`, saving to `handoff_u/results/u3_6profile_matrix.json` without overwriting `s3_6profile_matrix.json`):**
   - Validate all 6 profiles (`speed-64k`, `ctx-160k`, `ctx-256k`, `dual-2x64k`, `quad-4x32k`, `dual-2x128k`) with `GGML_CUDA_GRAPH_DEBUG=1`.
   - Strict ceilings: continuous Peak VRAM `< 32,300 MiB`, Host RSS `<= 37.0 GiB`, `0.0 MiB` swap delta, `0` HIP-Graph failures, all quality booleans PASS (`6/6` prod, `145K` needle, `233K` needle, `98K` key).
2. **Deployment & Authenticated `systemd --user` Smoke Test:**
   - Update `scripts/launch_strata_disiri.sh` (add `MTP_DISTILL=s3` / `DFlash` support + updated Track U profile numbers/gwarm), `scripts/strata-disiri-llama.service`, copy to `/home/asens/.config/systemd/user/strata-disiri-llama.service`, update `scripts/switch_disiri_model.sh`, `systemctl --user daemon-reload`.
   - Start `strata-disiri-llama.service`, run authenticated `POST /v1/chat/completions` (`TRACK_U_SMOKE_OK`, NEVER print `/home/asens/.config/disiri-llama/api.key`!), confirm VRAM `< 32,300 MiB` & RSS `<= 37.0 GiB`, then stop cleanly (`inactive`).
3. **Patch Sync & Engine Tag:**
   - Tag `llama.cpp` `strata-disiri` HEAD as `strata-disiri-track-u`.
   - Run `./scripts/sync_patches.sh` and update patch count in `scripts/setup_llama_cpp.sh`.
4. **All Verification Gates:**
   - Offline audit + C++ sampler gate: `python3 /home/asens/Projects/astra_qwen3.8_flash/handoff_tuv/run_offline.py gate --repo /home/asens/Projects/STRATA --engine /home/asens/Projects/STRATA/llama.cpp`
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops` (`14/14` PASS)
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops` (`CPU`: `MUL_MAT_ID`, `ARGMAX`; `ROCm0`: `TOP_K`, `MUL_MAT`, `MUL_MAT_ID`, `SSM_CONV`, `GET_ROWS`, `ROPE`, `ARGMAX`, `FLASH_ATTN_EXT`)
   - **Full 3-gate bit-exact `./tools/verify_strata_disiri.sh`** (exact golden SHAs across Gates 1, 2, 3).
5. **Documentation, Hygiene & Push:**
   - Write `/home/asens/Projects/STRATA/handoff_u/results/FINAL_REPORT_U.md`, update `handoff_u/state_u.json` and `README.md`.
   - Verify: `0` running `llama-*` processes, both systemd services `inactive`, `>= 25 GiB` free on `/`, `/var/tmp/u2_work` and all raw CSVs/logs deleted, zero secrets or `.gguf`/`.imatrix`/`.bin`/`.csv`/`.pt` staged in `git diff --cached`.
   - Commit on `main`, create annotated tag `track-u-gemm-floor-dflash-distill-s3`, and run `git push origin main --follow-tags`.

---

## Non-Negotiable Safety & Hygiene Rules

1. **GPU Exclusivity:** Always `--device ROCm0` / `HIP_VISIBLE_DEVICES=0`; never touch `ROCm1`.
2. **Services & Process Safety:** Never modify, disable, or start `disiri-llama-server.service`. Leave both services `inactive` and `0` `llama-*` processes running when done. Never use `pkill -f` or `pkill -x llama-server`.
3. **Immutability:** Never modify or delete `DB33-Blend50-Fused`, `IQ3_S`, or existing `base`/`R1`/`S1`/`S2`/`Q8` MTP GGUFs. Never modify `.venv` (keep PyTorch strictly in `/var/tmp/u2_work/venv` and delete `/var/tmp/u2_work` after validation).
4. **Disk & Memory Ceilings:** Keep `>= 25 GiB` free on `/` at all times (never write shards/venv to `/tmp`, which is 30G RAM-backed `tmpfs`!). Continuous peak VRAM `< 32,300 MiB`, Host RSS `<= 37.0 GiB`, `0.0 MiB` swap growth, `0` HIP-Graph failures.
5. **Secrets & Repo Hygiene:** Never print or commit `/home/asens/.config/disiri-llama/api.key`. Never commit `.gguf`, `.imatrix`, `.bin`, `.csv`, `.pt`, or raw `.server.log` files.
6. **Zero-Regression Discipline:** Keep only verified wins that preserve `0.0000` target KLD and 100% bit-exact Gate 1–3 golden SHAs; cleanly revert any negative/flat experiment (just as Track T did for T1.2 and T2.1).
