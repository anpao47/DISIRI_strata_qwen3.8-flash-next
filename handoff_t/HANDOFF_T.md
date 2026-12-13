# STRATA-DISIRI Track T Handoff: Final Hardware Floor Squeeze (`34.23 → ~30 ms/c`: Dense Projection Fusion, Split-0/Host Boundary Cleanup & RDNA 4 MoE Occupancy) + Speculative Yield Multiplier (Hybrid GDN+QSA Forked Speculative Beam Verification, Device-Side Multi-Step MTP Loop & Generalist Default-Candidate `DistillS2` MTP)

**Date:** 2026-12-12  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3: CCD0 cores `0–7`, CCD1 cores `8–15`) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `84 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` → `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-s-full-mapped-global-warm-distill-s1`, HEAD `a37dc3e`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `fc09103`, tag `strata-disiri-track-s`, 57 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_t/state_t.json`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_t/bench_t.sh` (plus `/home/asens/Projects/STRATA/handoff_s/run_s3_matrix.py`, `/home/asens/Projects/STRATA/handoff_o/bench_multi_slot.py`, `/home/asens/Projects/STRATA/handoff_d/eval_prod_suite.py`, `/home/asens/Projects/STRATA/handoff_d/d2_coding_audit.py`)  
**Local Assets Ready:** `DB33-Blend50-Fused` (`55 GiB`), `IQ3_S` (`78 GiB`), `MTP-shared-IQ4_NL-exps-Fused` (`1.5 GiB`), `MTP-shared-IQ4_NL-exps-Fused-DistillR1` (`1.5 GiB`, opt-in `MTP_DISTILL=r1`), `MTP-shared-IQ4_NL-exps-Fused-DistillS1` (`1.5 GiB`, opt-in `MTP_DISTILL=s1`), `MTP-shared-Q8_0` (`2.6 GiB`), `profiles/qwen38_125b_db33.imatrix` (`627 MiB`), `profiles/qwen38_125b_blend50_coding_merged8k.epf1`, `profiles/qwen38_125b_coding_agentic.epf1`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `handoff_s/results/s1_rocprof_summary.txt`, `handoff_s/results/FINAL_REPORT_S.md`.

---

## Executive Context & Two Connected Pillars (`T1` Hardware Floor + `T2` Speculative Yield Multiplier)

Track S (`a37dc3e` / `fc09103`, 4 atomic commits `0054–0057`) pushed DISIRI's 125B stack close to the single-pass memory bandwidth floor of R9700 GDDR6 + DDR5-6000:
- **`f778e6c` (Patch 0054 — S1.1):** Single-launch `k_scatter_h2d_batch` (`__amd_rocclr_copyBuffer` `48.0 → 11.6/c`, `BGap` `2,823.7 → 0.0 µs`), device-resident MTP `h_nextn` (`LLAMA_MTP_DEV_DRAFT_H`), async PLE `madvise(MADV_WILLNEED)` readahead, AVX-512 sampling, `float4` GPU argmax, and target GPU greedy argmax (`t_tgt_argmax`).
- **`296669f` (Patch 0055 — S1.2):** Global bottleneck-weighted warm allocator (`LLAMA_DUAL_BAND_GLOBAL_WARM_MIB` + `blend50_coding_merged8k.epf1`, prioritizing full `L47:341` first for `-324 MiB` ZC staging savings) + opt-in between-turn `LLAMA_DUAL_BAND_ADAPTIVE_WARM=1`, cutting `moe_weighted_reduction_f32 BGap` `3.89 → 2.40 ms/c`.
- **`b6c0a6e` (Patch 0056 — S1.3):** 4 bit-exact third-wave RDNA 4 fusions (GDN `ssm_conv_state_f32` + `GET_ROWS_MULTI`, QSA 9-op `qsa_kpool_update_q8_0_kernel`, QSA `fwht_cuda_set_rows_q8_0`, `FILL -> TOP_K_MASK` / `LIGHTNING_INDEXER`), bringing `rocprofv3` steady-state cycle time to **`34.23 ms/c`** (`-4.17 ms/c`, `-10.9%`) and dispatches to **`1,687.3/c`** (`-155.0/c`).
- **`fc09103` (Patch 0057 — S2.1) + `DistillS1.gguf` (S2.2):** Seamless `LLAMA_MTP_HYBRID_CHAIN=1` n-gram+MTP bucket chaining + safe mtime corpus hot-reload + `tools/watch_ngram_corpus.py`, and production-scale self-distilled MTP (`DistillS1`, `-68.8%` val KL, `+0.4465` `mean_len_d6`, **`90.49 avg / 97.64 peak t/s`** `6/6` prod, opt-in `MTP_DISTILL=s1`).

Measured Track S production baselines (`fc09103`, all 3-gate `verify_strata_disiri.sh` golden SHAs 100% bit-exact, all 6 profiles `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0.0 MiB` swap delta, `0` HIP-Graph failures):
- **Gate 1 / Gate 2 / Gate 3 (`verify_strata_disiri.sh`, 100% Bit-Exact):** Gate 1 `79.73 / 89.68 t/s`, Gate 2 `83.53 / 87.58 t/s`, Gate 3 **`93.13 / 91.36 t/s`** (`pp=1,333.9 / 1,648.2 t/s`, `33.35 GiB` RSS, `zc=570`).
- **`speed-64k` (`gwarm=2580`, `admax=1[2..6]`, `hngram=1`, `hchain=1`, `cache-ram=3072`):** **`112.39 / 106.37 / 113.44 t/s`** (`dmax=4 h=0`), `6/6` prod **`89.78 avg / 99.29 peak`** (**`90.49 / 97.64`** w/ `MTP_DISTILL=s1`), **`146.17 t/s`** code edit, **`140.76 t/s`** multi-turn T2, `32,151.1 MiB` VRAM, `35.31 GiB` RSS.
- **`ctx-160k` (`gwarm=920`, `L47:341`):** `144.8K` pp **`1,263.0 t/s`**, needle PASS, `31,841.1 MiB` VRAM, `32.54 GiB` RSS.
- **`ctx-256k` (`gwarm=1000`, `0:64,47:341`):** `6/6` prod PASS (`76.41 / 84.74`), `57K` repo-edit **`92.76 t/s`**, **`233.2K` needle PASS (`1,224.6 pp`)**, `31,849.6 MiB` VRAM, `33.85 GiB` RSS.
- **`dual-2x64k` (`gwarm=1350`):** combined 2-slot **`151.06 t/s`** (`75.53+75.53`, wall `139.05`), `32,160.3 MiB` VRAM, `34.10 GiB` RSS.
- **`quad-4x32k` (`gwarm=870`, `L47:341`):** combined 4-slot **`163.93 t/s`** (wall `146.10`), `28.4K` reuse **`84.76 t/s`**, `32,155.2 MiB` VRAM, `33.56 GiB` RSS.
- **`dual-2x128k` (`gwarm=920`, `L47:341`):** combined 2-slot **`134.76 t/s`**, `97.8K` pp **`1,289.8 t/s`** (key PASS), `31,675.5 MiB` VRAM, `32.73 GiB` RSS.

Post-Track-S `rocprofv3` (`handoff_s/results/s1_rocprof_summary.txt`: **`34.23 ms/c`** = **`24.54 ms` GPU active** + **`6.17 ms` `<35 µs` gaps** + **`3.53 ms` `>=35 µs` stalls** across **`1,687.3` dispatches/c**) pinpoints the exact remaining two frontiers — executed in order **`T1` (Final Hardware Floor Squeeze) → `T2` (Speculative Yield Multiplier)** so T2 runs on T1's fastest floor and T2's multi-branch verification & `DistillS2` stack multiplicatively on top of T1:

---

### Pillar 1 — Workstream T1: Final Hardware Floor Squeeze (`34.23 → ~30.0–31.0 ms/c`, `+10–13%` Bit-Exact Across ALL 6 Profiles, `0.0000 KLD`)

#### T1.1 — Sibling Dense `MMVQ` Projection Fusions & Remaining `unary_gated_op` / `quantize_q8_1` Elimination (`-150 to -260` Dispatches/c, `-1.2 to -1.8 ms/c`)
From [s1_rocprof_summary.txt](file:///home/asens/Projects/STRATA/handoff_s/results/s1_rocprof_summary.txt):
- `mul_mat_vec_q`: **`420.4/c`**, **`10,516.7 µs` act + `1,330.8 µs` sgap = `11.85 ms/c` (34.6% of total cycle!)**
- `unary_gated_op_kernel`: **`82.0/c`**, **`432.0 µs/c`** (still unfused SwiGLU launches!)
- `quantize_q8_1<float>`: **`58.1/c`**, **`277.2 µs/c`** (remaining unseeded activation quantizations!)
- **Engineering Plan:**
  1. **Step T0 Audit First:** Dump the exact tensor names of all `420/c` `mul_mat_vec_q`, `82/c` `unary_gated_op_kernel`, and `58/c` `quantize_q8_1` nodes in one `speed-64k dmax=4` decode cycle (`handoff_t/results/t0_floor_audit.txt`).
  2. **Sibling Dense `MMVQ` Pair/Triple Fusion (`mmvq_pair` / `mmvq_triple` in `mmvq.cu` + `fusion.cu`):**
     - **GDN 36 layers (`src/models/qwen4exp.cpp:899–903`):** `wqkv` + `wqkv_gate` (`z`) share the exact same `input` (`q8_1`) activation (`36 × 2 = 72` launches → `36` launches, **`-36/c`**, reading `q8_1` activation once into registers/L1).
     - **QSA 12 layers (`src/models/qwen4exp.cpp:697–729`):** `wq` + `wk` + `wv` (when `wk`/`wv` share the exact same `cur` `q8_1` input and matching quant type or compatible dispatch) (`12 × 3 = 36` → `12` launches, **`-24/c`**).
     - **Shared Experts 48 layers (`ffn_gate_shexp` + `ffn_up_shexp` + `swiglu` -> `q8_1_cache`):** Verify why `82/c` `unary_gated_op_kernel` remain in `s1_rocprof_summary.txt`! If `mmvq_glu` is skipping `ffn_gate_shexp`/`ffn_up_shexp` (or `MoE` `gate_up` + `swiglu` on warm/hot splits due to `n_tokens` or view/reshape patterns), close the exact pattern gap in `fusion.cu` and seed `q8_1_cache` directly on the fused SwiGLU output (**`-48 to -96` dispatches/c**!).
     - **Remaining `58/c` `quantize_q8_1<float>`:** Seed `q8_1_cache` directly from the top remaining producers identified in T0 (e.g., GDN `rms_norm_mul_sigmoid` / QSA `flash_attn` reshape / MTP `eh_proj`).
  3. **Strict Bit-Exact & Safety Rules:**
     - Every new `fusion.cu` fusion MUST enforce `ggml_can_fuse_subgraph_ext`, `ggml_cuda_check_fusion_memory_ranges`, and explicit **`!ggml_cuda_tensors_overlap(...)`** leaf-aliasing guards.
     - Preserve exact floating-point reduction order (use `dsv4_exact_mul` barrier if needed) so **all 3 regression gates remain 100% bit-exact** and `test-backend-ops -b ROCm0 -o MUL_MAT` passes `100%`! Commit atomic patch on `strata-disiri`.

#### T1.2 — Split-0 PLE & Host Boundary Cleanup (`1.10 ms/c` `k_scatter_h2d_batch BGap`) + Device-Side Multi-Step MTP Loop (`-0.7 to -1.1 ms/c`)
From [s1_rocprof_summary.txt](file:///home/asens/Projects/STRATA/handoff_s/results/s1_rocprof_summary.txt):
- `k_scatter_h2d_batch`: **`9.0/c`**, `Act = 87.4 µs`, `SGap = 130.3 µs`, **`BGap = 1,102.0 µs` (`1.10 ms/c`)**!
- **Root Causes & Fixes:**
  1. **T0 Micro-Timer Breakdown of the `1.10 ms/c` `k_scatter_h2d_batch BGap`:** Measure the exact µs split across the `9` invocations per cycle (Target Split-1 after Split-0 CPU PLE, MTP `process()`, and the `4` MTP `draft()` steps `0..3`).
  2. **Overlap / Accelerate Split-0 CPU PLE `GET_ROWS` (`per_layer_token_embd=CPU`):** Inspect why Split-0 CPU PLE + `input_embed` still leaves a host stall before Split-1 `k_scatter_h2d_batch` despite S1.1's `MADV_WILLNEED`:
     - Vectorize the small `240`-row PLE lookup/scale on CPU (eliminate thread-pool wakeup overhead for 51 KB by executing inline on main thread or fast AVX-512 copy directly into mapped host staging!), AND overlap PLE pre-extraction for the drafted tokens with the final MTP draft step / target verify setup where safe!
  3. **Device-Side Multi-Step MTP Draft Handoff (`LLAMA_MTP_DEV_LOOP=1`, default ON when `LLAMA_MTP_GPU_ARGMAX=1` + `LLAMA_MTP_DEV_DRAFT_H=1`):**
     - Currently `common_speculative_impl_draft_mtp::draft()` performs `dmax` (`4..6`) separate host→GPU→host round-trips (`llama_decode(ctx_dft)` + `llama_synchronize` + 4B argmax D2H + host batch rebuild + `k_scatter_h2d_batch`) per verification cycle!
     - Eliminate per-step synchronous host waits during pure greedy MTP drafting: keep `argmax_token` on `ROCm0`, update `inp_tokens` / `inp_pos` / `k_idxs` on-device via a tiny 1-block `k_mtp_step_advance` kernel (feeding `h_nextn` + `argmax_token` directly into step `j+1`), and copy all `dmax` drafted token IDs + margins (`dmax × 8 B`) back to host in **ONE single D2H at the end of step `dmax-1`**!
     - Keep `early_stop_margin` and `hybrid_chain` cleanly compatible (syncing only when early-stop is configured or at step end).
- **Target:** Cut `k_scatter_h2d_batch BGap` from `1,102 µs` → `<= 250–350 µs` (`-0.75 to -0.85 ms/c`), `0` HIP-Graph failures, **100% bit-exact Gate 1–3 SHAs**. Commit atomic patch on `strata-disiri`.

#### T1.3 — RDNA 4 (`gfx1201`) `mul_mat_vec_q_moe` (`8.03 ms/c`) & `mul_mat_vec_q` Occupancy / `n=5..12` Audit (`-0.8 to -1.5 ms/c`)
From [s1_rocprof_summary.txt](file:///home/asens/Projects/STRATA/handoff_s/results/s1_rocprof_summary.txt) and `ggml/src/ggml-cuda/mmvq.cu:471–576`:
- `mul_mat_vec_q_moe` (`122.0/c`, **`7,267.9 µs` act + `763.0 µs` sgap = `8.03 ms/c`**) and `mul_mat_vec_q` (`420.4/c`, **`10.52 ms` act**) together represent **`72.5%` of all GPU active time**.
- **Specific Hypotheses to Benchmark on R9700 (`gfx1201`, 64 CUs, wave32):**
  1. **Unlock `MMVQ` `n = 9..12` for ALL Hot/Dense Quant Types on RDNA 4 (`mmvq.cu:471–480`):** Currently only `Q8_0` and `Q6_K` allow `ne11 <= 10` in `mmvq.cu` (`IQ4_XS`, `IQ4_NL`, `Q4_0`, `Q4_K` fall back to `mmq` above `n=8`!). Unlocking `ne11 <= 12` (or `<= 16`) for `Q8_0`/`Q6_K`/`IQ4_XS`/`IQ4_NL`/`Q4_0` is ALSO a prerequisite for **T2.1 Forked Speculative Beam Verification (`n = 8..12`)** and **`quad-4x32k`**!
  2. **RDNA 4 `mul_mat_vec_q_moe` `rows_per_block` / `nwarps` / LDS-`y` Caching Sweep (`n = 5, 6, 7, 8, 10, 12`):** Measure per-quant (`IQ4_XS`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`) microbenchmark latency & VGPR/LDS occupancy (`llvm-objdump` / `rocprofv3`) on `gfx1201`. Check whether `rows_per_block=2` vs `1` or `nwarps=2` vs `4` or prefetching `y` (`q8_1`) across active experts improves GDDR6 efficiency on R9700.
  3. **Check `mul_mat_vec_f_splitk_f32_kernel<5, 16, 64>` (`96.1/c`, `707.8 µs`) & `mul_mat_vec_f_pair_kernel<5, 256>` (`84.0/c`, `1,006.6 µs`):** Verify whether `hc_*_inject` (`splitk_f32`) can fuse directly into its adjacent consumer or tune `K_SPLITS` (`8` vs `16`) on `gfx1201` for `n=5..12`.
- **Target for T1 Total (T1.1 + T1.2 + T1.3):** Cycle wall time **`34.23 ms/c` → `~30.0–31.2 ms/c` (`-3.0 to -4.2 ms/c`, `-9% to -12%`)**, dispatches **`1,687 → ~1,400–1,500/c`**, lifting `speed-64k dmax=4 h=0` from `112.39 / 106.37 / 113.44` → **`~122–128 / 115–122 / 122–128 t/s`** and Gate 3 from `93.13 / 91.36` → **`~100–106 / 98–104 t/s`** (100% bit-exact!). Save post-T1 `rocprofv3` summary to `handoff_t/results/t1_rocprof_summary.txt` (delete raw CSVs!). Commit atomic patch on `strata-disiri`.

---

### Pillar 2 — Workstream T2: Speculative Yield Multiplier (`+25–45%` Real Decode `t/s`, `0.0000` Target KLD)

#### T2.1 — Hybrid GDN+QSA Forked Speculative Multi-Branch Verification (`LLAMA_MTP_SPEC_BRANCHES=2`)
**CRITICAL ARCHITECTURAL FACT (Pre-Audited in `src/models/qwen4exp.cpp:1305–1314`):**
- `Qwen3.8-Flash-Next` is a **hybrid 36 GDN (Gated Delta Net recurrent state) + 12 QSA (Sparse Full Attention)** architecture.
- In `build_layer_attn_linear()` (`qwen4exp.cpp:1314`), GDN enforces `GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs)` — **every token belongs to one of `n_seqs` equal-length sequences**, each evolving its own recurrent GDN state row (`state[head_v_dim, head_v_dim, num_v_heads, n_seqs]`).
- Therefore, **naive pure-Transformer arbitrary tree masks CANNOT run directly on GDN layers!**
- **HOWEVER, `llama_memory_hybrid` + `llama_memory_recurrent` ALREADY NATIVELY SUPPORT `n_seqs = 2` (Forked Speculative Beam Verification)!**
  - **How Forked Speculative Beam Verification works on `qwen4exp`:**
    1. **Drafting (`common/speculative.cpp`):** During MTP drafting (`draft-mtp`), inspect the top-2 logits + margin from `argmax_margin_f32` (already computed in `argmax.cu`!).
       - When all draft steps are high-confidence (`margin >= tau_fork`), emit a normal single linear chain (`n_seqs = 1, L = dmax`, zero overhead!).
       - When step `j` (`0 <= j < L-1`) has a low margin (`margin < tau_fork`, meaning the draft model is torn between top-1 token `a` and top-2 token `b`!), **fork a 2nd candidate chain** starting from token `b` at position `j` (total `B = 2` equal-length chains of length `L = 4` or `5`, sharing prefix `0..j-1` or rolling forward from the last verified token → `n_tokens = 2 × L = 8` or `10`!).
    2. **Target Verification (`tools/server/server-context.cpp` + `src/llama-memory-hybrid.cpp`):**
       - Copy the active sequence's prefix state to a reserved scratch `seq_id_branch` via `llama_memory_seq_cp(mem, seq_id, seq_id_branch, -1, -1)`:
         - For **QSA (12 attention layers):** `seq_cp` is **zero-copy metadata-only** (shares all existing prefix KV cells — `0 MiB` extra KV VRAM!).
         - For **GDN (36 recurrent layers):** `llama_memory_recurrent` needs only **1 extra scratch branch state row** (NOT a full 4-slot replay ring: **`~31 MiB` VRAM** for 1 scratch row of `R + S + P`, vs `125.49 MiB` for a full `4-rs_seq` replay slot — or check `n_seq_max = 2` with `rs_replay = true` on `seq 0` only!).
       - Run **ONE single batched `llama_decode(ctx_tgt)`** with `n_seqs = 2, n_seq_tokens = L` (`n_tokens = 8` or `10`, hitting our unlocked RDNA 4 `MMVQ`/`MMVF`/`MMVQ_MOE` `n <= 12` and Zen 5 `ny = 8` cold kernels — almost the **exact same `~32–34 ms` wall time** as `n = 5`!).
       - Compare accepted length on Branch 0 vs Branch 1 (under exact greedy argmax or exact rejection sampling using the shared root distribution — **100% mathematically lossless, `0.0000` KLD!**), commit the winning branch (`seq_keep` / `seq_cp` back to `seq_id` if Branch 1 won, `seq_rm` scratch branch), and advance `ctx_dft` cleanly!
    3. **Exact Guardrails:**
       - Strictly single-slot active guard (`n_active_gen == 1` AND `n_seq_max >= 2` or dedicated scratch branch allocated) so `dual-2x64k` / `quad-4x32k` / `dual-2x128k` concurrent multi-slot batches never explode `n_tokens > 16`.
       - Strictly discrete HIP-Graph shapes (`n_seqs=1 × L∈{2,4,6}` and `n_seqs=2 × L∈{4,5}` → `0` HIP-Graph failures!).
       - Opt-in flag `LLAMA_MTP_SPEC_BRANCHES=2` (default `1` so `verify_strata_disiri.sh` stays 100% bit-exact!).
       - **Go/No-Go Promotion Gate for `speed-64k`:** Promote `LLAMA_MTP_SPEC_BRANCHES=2` to `speed-64k` default **IF AND ONLY IF** it clears **`>= +12%` net decode `t/s`** on warmed `eval_prod_suite.py` (`6/6` PASS) AND greedy + `temp=0.6` coding with **exact greedy SHA parity** (same target tokens!), `< 32,300 MiB` VRAM, and `0` HIP-Graph failures! Commit atomic patch on `strata-disiri`.

#### T2.2 — `DistillS2` (RoPE-Jittered, Balanced Generalist Self-Distilled MTP — Default Promotion Candidate, `0.0000` Target KLD)
Track S2.2 (`handoff_s/results/s2_2_distill_s1_train.json`, `s2_2_distill_s1_ab_clean.json`) proved that self-distilling the 1-layer MTP head (25 dense `blk.48` tensors + rank-16 LoRA on all 512 routed MTP MoE experts, pure FP32 compute + analytical `_ChunkedLMHeadKL` avoiding ROCm 7.13rc2 `hipBLASLt` BF16 `BBS_BH` & AOTriton FP32 backward bugs) works massively:
- Held-out val (`128` seqs @ `T=480`, quantized `IQ4_NL+Q8_0`): `KL@k1` **`1.2518 → 0.3903 (-68.8%)`**, `mean_len_d6` **`3.7997 → 4.2462 (+0.4465, 3.44× R1)`**.
- Live warmed `6/6` `eval_prod_suite.py` (`<think>`): **`90.49 avg / 97.64 peak t/s`** (`+4.21%` vs base in clean A/B); chat `temp=0.6` coding **`92.01 t/s`**; edit/multi-turn **`122.99 / 129.68 t/s`**.
- **Exact Diagnosis of `DistillS1`'s Two Gaps (and How `DistillS2` Fixes Both):**
  1. **Gap 1 — `40K+` Long-Context Dip (`ctx-256k` `40K`: `77.80 → 72.39 t/s`):** `DistillS1` trained exclusively with `pos = 0..479`, so `blk.48`'s QSA attention weights adapted to small RoPE angles and drifted when queried at `pos > 480`!
     - **Fix:** Apply **randomized RoPE position-offset jitter** (`pos_offset` sampled log-uniformly across `[0, 65536]` per training sequence, plus `15%` real long-context `2K–8K` teacher-forced windows truncated/sliced from long prefixes) during PyTorch `Qwen4ExpMTP` forward/backward so MTP attention stays rock-solid across `0..256K`!
  2. **Gap 2 — Raw `/completion` Coding Dip (`95.85 → 92.34 t/s`, `-3.66%`):** `DistillS1`'s on-policy rollouts were heavily `<think>`-chat formatted, causing mild overfitting away from raw code completions.
     - **Fix:** Balance the `4,000–6,000` sequence dataset (`~2.0M–3.0M` tokens, zero eval leakage!) cleanly:
       - `40%` on-policy `<think>` chat / coding / reasoning / JSON / tool-calling rollouts from `DB33-Blend50-Fused`,
       - `40%` **raw `/completion` (non-chat)** on-policy rollouts + diverse multi-language code/systems/shell/C++/HIP/Python/Rust continuations,
       - `20%` multi-turn edit / long-prefix (`pos_offset > 4096`) slices.
     - Add **Base-MTP Anchor KL Regularization (`+λ · KL(p_S2 || p_base)` with `λ ≈ 0.05–0.10`)** + cosine LR decay (`lr_dense=1.0e-4`, `lr_lora=2.0e-4`, rank-16 LoRA on all 512 routed MTP experts) to prevent any out-of-distribution drift while keeping `k=1..6` EAGLE-3 gains!
- **Training Hygiene & Proven ROCm 7.13rc2 Recipe (MANDATORY — Do NOT Re-Hit S2.2 Bugs!):**
  - Spin up isolated `/tmp/mtp_train_venv` (`torch==2.9.1+rocm7.13.0rc2`; NEVER touch `.venv`!).
  - **Use pure FP32 compute** (`SSS` GEMMs, explicit math causal attention, analytical single-pass `_ChunkedLMHeadKL`, frozen base weights stored in BF16 and cast to FP32 per layer, router `top_idx`/`top_w` computed outside `torch.utils.checkpoint`!) — proven **0 crashes across 380 steps** (`~25.4 GiB` peak VRAM) vs ROCm 7.13rc2 `hipBLASLt` BF16 `BBS_BH` `hipErrorIllegalAddress` & AOTriton FP32 backward segfaults!
  - Verify pre-step-0 PyTorch parity vs `llama.cpp` (`>= 97.5%` top-1 agreement, `>= 0.995` `h_nextn` cosine) — and verify RoPE offset parity at `pos_offset = 16384`!
  - Keep temporary dataset shards strictly `< 18 GiB` (`>= 60 GiB` free on `/` at all times, hard floor `>= 25 GiB`).
  - **NEVER overwrite** `IQ4_NL-exps-Fused.gguf`, `DistillR1.gguf`, `DistillS1.gguf`, or `Q8_0.gguf`. Export to **`/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS2.gguf`** (`~1,457 MiB`). Delete `/tmp/mtp_train_venv` and temporary shards immediately after validation!
- **Strict Go/No-Go Default Promotion Gate for `DistillS2`:**
  - Run controlled warmed A/B (`baseline` vs `DistillS1` vs `DistillS2`) on ALL FOUR suites:
    1. `speed-64k` `eval_prod_suite.py` (`6/6` PASS, `<think>`),
    2. `speed-64k` raw `/completion` greedy + `temp=0.6` coding (`EVAL_PROMPTS`),
    3. `speed-64k` code edit + multi-turn `--cache-ram=3072`,
    4. `ctx-256k` (`gwarm=1000`) `40K+` long-ctx + `233K` needle PASS.
  - Promote `DistillS2.gguf` to **production default** in `scripts/launch_strata_disiri.sh` (keeping `MTP_DISTILL=0` rollback to original `IQ4_NL-exps-Fused`) **IF AND ONLY IF** it beats baseline (`>= +0.25` `mean_len` OR `>= +6%` net `t/s`) on **ALL THREE** of `eval_prod_suite.py`, raw `/completion` greedy coding, AND `ctx-256k` `40K+` long-ctx — with `6/6` PASS, `233K` needle PASS, `0` regressions, and `0.0000` target KLD! (Otherwise expose as `MTP_DISTILL=s2` opt-in alongside `s1`/`r1`.)

---

## Pre-Audited Code Anchors (`llama.cpp` HEAD `fc09103`, Tag `strata-disiri-track-s`)

### Environment & Build Reminders
- **CMake:** Always prefix `PATH="/home/asens/Projects/STRATA/.venv/bin:$PATH"` before `cmake --build /home/asens/Projects/STRATA/build-hip --target ... -j32`.
- **Python:** Always use `/home/asens/Projects/STRATA/.venv/bin/python` (Python 3.12.15 with `numpy`, `gguf`, ROCm SDK — `/usr/bin/python3` is 3.14.4). Never install PyTorch into `.venv`!
- **ROCm0 Exclusivity:** Always pass `HIP_VISIBLE_DEVICES=0` / `--device ROCm0` (never touch `ROCm1` gfx1036 iGPU).
- **Disk Budget (`84 GiB` free on `/`):** Original `DB33-Blend50-Fused` (`55 GiB`), `IQ3_S` (`78 GiB`), `IQ4_NL-exps-Fused.gguf` (`1.5 GiB`), `DistillR1.gguf` (`1.5 GiB`), `DistillS1.gguf` (`1.5 GiB`), and `Q8_0.gguf` (`2.6 GiB`) MUST NEVER be modified or deleted. Maintain `>= 25 GiB` free on `/` at all times.
- **Safety for `pkill`:** Always use `pkill -x llama-server` (never `pkill -f`).
- **Production `eval_prod_suite.py` Flags:** Always launch `llama-server` with `--jinja --reasoning-format deepseek --reasoning-budget 512`, and run 1 short warmup request before `eval_prod_suite.py` so cold HIP-Graph capture doesn't skew Task 1!

### Verified Line Anchors (`llama.cpp` `fc09103`)
- **T1.1 (Sibling Dense `MMVQ` Fusions + `unary_gated_op`/`quantize_q8_1`):**
  - `src/models/qwen4exp.cpp:268–338, 697–729, 882–904, 1452–1505` (QSA `wq`/`wk`/`wv`, GDN `wqkv`/`wqkv_gate`, shared experts `ffn_{gate,up,down}_shexp`)
  - `ggml/src/ggml-cuda/fusion.cu:205–230, 1103–1260, 2396–2630` (fusion dispatch, `q8_1_cache`, `mmvq_glu`, leaf-aliasing guards)
  - `ggml/src/ggml-cuda/mmvq.cu:272–325, 471–585` (`MMVQ_PARAMETERS_RDNA4`, `get_mmvq_mmid_max_batch_rdna4`, `calc_nwarps`, `mul_mat_vec_q` / `mul_mat_vec_q_moe`)
- **T1.2 (Split-0 PLE & Host Boundary + Device-Side MTP Loop):**
  - `ggml/src/ggml-cuda/ggml-cuda.cu:5020–5090` (`k_scatter_h2d_batch`)
  - `ggml/src/ggml-backend.cpp` (`ggml_backend_sched_compute_splits`, `GGML_SCHED_MAPPED_SPLIT`, Split-0 CPU PLE)
  - `src/llama-context.cpp:3360–3390` (`t_tgt_argmax`, `tgt_gpu_argmax_only`)
  - `common/speculative.cpp:2430–2545, 3030–3300` (`LLAMA_MTP_DEV_DRAFT_H`, `LLAMA_MTP_HYBRID_CHAIN`, `argmax_margin`, `draft()`)
- **T2.1 (Hybrid GDN+QSA Forked Speculative Beam Verification):**
  - `src/models/qwen4exp.cpp:1298–1435` (`build_layer_attn_linear`, `ubatch.n_tokens == n_seq_tokens * n_seqs`)
  - `src/llama-memory-recurrent.cpp:27–175, 202–315, 543–595` (`n_seq_max`, `rs_replay`, `seq_cp`, `seq_rm`, `find_slot`)
  - `src/llama-memory-hybrid.cpp:26–70` (`llama_memory_hybrid` `seq_cp` across QSA KV + GDN recurrent)
  - `ggml/src/ggml-cuda/argmax.cu` (`argmax_margin_f32` — extend to emit `top2_id` alongside `top1_id` + `margin`!)
  - `tools/server/server-context.cpp` (speculative verify loop & slot batch submission)
- **T2.2 (`DistillS2` Training):**
  - `src/models/qwen4exp.cpp:587–850` (1-layer MTP QSA+MoE architecture & `build_nextn` reference)
  - `handoff_s/results/s2_2_distill_s1_train.json` & `s2_2_distill_s1_ab_clean.json` (Track S2.2 baseline metrics & parity reference)

---

## Strict Guardrails

1. **GPU Exclusivity:** Use `--device ROCm0` / `HIP_VISIBLE_DEVICES=0` exclusively (never touch `ROCm1` gfx1036 iGPU).
2. **Untouched Legacy Service:** **NEVER** modify, disable, or start `disiri-llama-server.service` (legacy 35B Vulkan); leave both `disiri-llama-server.service` and `strata-disiri-llama.service` cleanly `inactive` when finished.
3. **Zero Lingering Processes:** Stop every temporary `llama-*` process between steps and before finishing; stop `strata-disiri-llama.service` after live smoke tests.
4. **Production Ceilings:**
   - **Host RSS `<= 37.0 GiB`** (zero swap growth).
   - **Peak VRAM `< 32,300 MiB`** on ALL 6 production profiles (`speed-64k`, `dual-2x64k`, `quad-4x32k`, `dual-2x128k`, `ctx-160k`, AND `ctx-256k` @ `233K` needle depth!).
   - **`>= 25 GiB` free on `/`** at all times (`84 GiB` free at start). Never modify or delete `DB33-Blend50-Fused`, `IQ3_S`, or original/R1/S1 `MTP` GGUFs.
   - **Zero Target Quality Regression (`0.0000 KLD`):** Target model weights stay 100% untouched; every T2 speculative/beam/distill change preserves exact target-model distribution (`6/6` `eval_prod_suite.py` + `233K` needle PASS + exact greedy parity), and every T1 kernel/scheduler change passes unit tests + bit-exact regression gates.
   - **Leaf-Aliasing Rule:** Any new `fusion.cu` multi-op fusion MUST check `!ggml_cuda_tensors_overlap(...)` whenever a fused consumer writes to a buffer that `ggml-alloc` could alias onto a freed `GGML_OP_NONE` leaf input!
5. **Correctness & Parity Gate:**
   - Every C++ engine change MUST pass `test-backend-ops` (`ROCm0` + `CPU` for all touched ops, including `MUL_MAT_ID` CPU, `TOP_K`, `MUL_MAT`, `SSM_CONV`, `GET_ROWS`, `ROPE`, `ARGMAX`, and `4,516/4,516` `FLASH_ATTN_EXT`), `HIP_VISIBLE_DEVICES=0 build-hip/bin/test-moe-cache-ops` (`14/14`), `GGML_CUDA_GRAPH_DEBUG=1` (`0` HIP-Graph failures), and **FULL 3-gate `tools/verify_strata_disiri.sh`** (**100% bit-exact `Q8_0` MTP golden SHAs**: Gate 1 `8d317a45e9a3dc94/ee74d132da05bfc0`, Gate 2 `4c7b066d18d2bcac/f89727d27fbd9e72`, Gate 3 `96602c52ea0bdc2e/ed16f9891ef8a678`!).
6. **Git & Secret Hygiene:** Commit atomic C++ patches on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-t`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, verify zero secrets and zero `.gguf`/`.imatrix`/`.bin`/`.csv`/venv binaries in `git diff --cached` (never print or commit `/home/asens/.config/disiri-llama/api.key`), and push `main` + tag `track-t-dense-fusion-spec-beam-distill-s2` to `origin`.

---

## Ordered Execution Plan (`T0 → T1 → T2 → T3`)

### Step T0 — Clean Host Sanity, Track S Quick Gate & Exact Floor Diagnostic Audit
1. Confirm clean host (`pgrep -a llama` empty, both systemd services `inactive`, `>= 80 GiB` free on `/`), verify `tools/verify_strata_disiri.sh --quick` passes on `fc09103` (`~93.1 / 91.4 t/s`, exact SHAs `96602c52ea0bdc2e / ed16f9891ef8a678`).
2. Audit exact node identities and timings on `speed-64k dmax=4` (`gwarm=2580`) for:
   - All `420/c` `mul_mat_vec_q`, `122/c` `mul_mat_vec_q_moe`, `82/c` `unary_gated_op_kernel`, and `58/c` `quantize_q8_1` dispatches,
   - Exact µs breakdown of all `9/c` `k_scatter_h2d_batch` invocations (`1,102 µs` `BGap`: Split-0 PLE vs MTP `process()` vs MTP `draft()` steps `0..3`).
   - Save findings to `handoff_t/results/t0_floor_audit.txt`.

### Step T1 — Final Hardware Floor Squeeze (`34.23 → ~30.0–31.2 ms/c`, 100% Bit-Exact)
1. **T1.1 (Sibling Dense `MMVQ` Projection Fusions + Remaining `unary_gated_op`/`quantize_q8_1`):**
   - Implement bit-exact sibling `mmvq_pair` / `mmvq_triple` (GDN `wqkv + wqkv_gate` 36L, QSA `wq + wk + wv` 12L), close remaining `unary_gated_op_kernel` (`82/c`) and `quantize_q8_1` (`58/c`) producer-seeding gaps (`!ggml_cuda_tensors_overlap` guarded!).
   - Verify `test-backend-ops -b ROCm0 -o MUL_MAT`, `GGML_CUDA_GRAPH_DEBUG=1` (`0` fails), and `verify_strata_disiri.sh --quick` (100% bit-exact!). Commit atomic patch on `strata-disiri`.
2. **T1.2 (Split-0 PLE & Host Boundary Cleanup + Device-Side Multi-Step MTP Loop):**
   - Eliminate Split-0 CPU PLE launch/stall overhead and chain greedy MTP draft steps on-device (`LLAMA_MTP_DEV_LOOP=1`, 1 final D2H instead of `dmax` host round-trips).
   - Verify `k_scatter_h2d_batch BGap` drop, `0` HIP-Graph fails, and `verify_strata_disiri.sh --quick` (100% bit-exact!). Commit atomic patch on `strata-disiri`.
3. **T1.3 (RDNA 4 `mul_mat_vec_q_moe` / `mul_mat_vec_q` Occupancy & `n=9..12` Unlock):**
   - Unlock `MMVQ` `n <= 12` for all hot/dense quant types (`IQ4_XS`, `IQ4_NL`, `Q4_0`, `Q4_K`, `Q8_0`, `Q6_K`) on `gfx1201`, sweep RDNA 4 `mul_mat_vec_q_moe` `rows_per_block`/`nwarps`/LDS-`y` tuning for `n=5..12`, and capture post-T1 `rocprofv3` summary to `handoff_t/results/t1_rocprof_summary.txt` (delete raw CSVs!).
   - Verify `test-backend-ops` (`ROCm0` `MUL_MAT`, `MUL_MAT_ID`) + `verify_strata_disiri.sh --quick` (100% bit-exact!). Commit atomic patch on `strata-disiri`.

### Step T2 — Speculative Yield Multiplier (`0.0000` Target KLD)
1. **T2.1 (Hybrid GDN+QSA Forked Speculative Multi-Branch Verification — `LLAMA_MTP_SPEC_BRANCHES=2`):**
   - Extend `argmax_margin_f32` (`argmax.cu` + CPU parity) to return `(top1_id, top2_id, margin)`.
   - Implement 2-branch forked speculative drafting in `common/speculative.cpp` (forking a 2nd equal-length candidate chain at the first low-margin step `< tau_fork`) + 1-row scratch recurrent branch verification in `tools/server/server-context.cpp` / `llama-memory-hybrid` (`n_seqs = 2, n_seq_tokens = L`, `0` extra QSA KV VRAM, `~31 MiB` scratch GDN row, `n_active_gen == 1` guarded, `0` HIP-Graph failures, exact greedy SHA parity!).
   - Benchmark on `speed-64k` (`eval_prod_suite.py` `6/6`, greedy + `temp=0.6` coding, code edit) and `ctx-256k`; save results to `handoff_t/results/t2_1_spec_beam_ab.json`. Apply strict Go/No-Go gate (`>= +12%` net `t/s` on BOTH prod & coding, exact greedy parity, `< 32,300 MiB` VRAM). Commit atomic patch on `strata-disiri`.
2. **T2.2 (`DistillS2` — RoPE-Jittered, Balanced Generalist Self-Distilled MTP):**
   - Spin up isolated `/tmp/mtp_train_venv` (PyTorch ROCm 7.13; pure FP32 compute + analytical `_ChunkedLMHeadKL` — NEVER touch `.venv`!).
   - Collect `4K–6K` balanced leak-free sequences (`40%` on-policy `<think>` chat + `40%` raw `/completion` code/systems + `20%` multi-turn/long-prefix, `< 18 GiB` temp disk, `>= 60 GiB` free on `/`).
   - Verify pre-step-0 PyTorch parity at `pos_offset = 0` AND `pos_offset = 16384`, train dense `blk.48` + rank-16 LoRA on all 512 routed MTP experts with randomized RoPE jitter `[0, 65536]`, EAGLE-3 `k=1..6`, and base-MTP anchor KL (`λ ≈ 0.05–0.10`).
   - Export `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS2.gguf`, immediately delete `/tmp/mtp_train_venv` & temporary shards, and run full 4-suite live A/B (`baseline` vs `DistillS1` vs `DistillS2`, saved to `handoff_t/results/t2_2_distill_s2_ab.json`).
   - Apply strict Go/No-Go gate (beats baseline on ALL THREE of `eval_prod_suite.py`, raw `/completion` greedy coding, AND `ctx-256k` `40K+` for default promotion; otherwise opt-in `MTP_DISTILL=s2`).

### Step T3 — Full 6-Profile Validation Matrix, Deployment, Patch Sync, 3-Gate Verification, Report & GitHub Push
1. Run full validation matrix across ALL 6 profiles (`speed-64k` + `DistillS2` + `spec-branches`, `ctx-160k`, `ctx-256k` incl. `233K` needle + `6/6` prod + `57K` repo edit, `dual-2x128k`, `dual-2x64k`, `quad-4x32k`) with `GGML_CUDA_GRAPH_DEBUG=1` (`0` fails, `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0.0 MiB` swap delta), saving to `handoff_t/results/t3_6profile_matrix.json`.
2. Update `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service`, `/home/asens/.config/systemd/user/strata-disiri-llama.service` (`systemctl --user daemon-reload`), and `scripts/switch_disiri_model.sh`. Run live authenticated systemd smoke test (`TRACK_T_SMOKE_OK`, live VRAM `< 32,300 MiB`, RSS `<= 37.0 GiB`), then stop cleanly (`inactive`).
3. Tag `llama.cpp` `strata-disiri` as `strata-disiri-track-t`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, and pass ALL verification gates:
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops` (`14/14`)
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops` (`CPU`: `MUL_MAT_ID`, `ARGMAX`; `ROCm0`: `TOP_K`, `MUL_MAT`, `SSM_CONV`, `GET_ROWS`, `ROPE`, `ARGMAX`, `FLASH_ATTN_EXT` `4,516/4,516`)
   - **FULL 3-gate `./tools/verify_strata_disiri.sh`** (**100% bit-exact golden SHAs across ALL 3 GATES!**)
4. Write `/home/asens/Projects/STRATA/handoff_t/results/FINAL_REPORT_T.md`, update `handoff_t/state_t.json` and `README.md`.
5. Final audit: zero lingering `llama-*` processes, `disiri-llama-server.service` untouched (`inactive`), `strata-disiri-llama.service` `inactive`, `>= 25 GiB` free on `/`, raw trace CSVs & `/tmp/mtp_train_venv` & temp shards deleted, zero secrets or `.gguf`/`.imatrix`/`.bin`/`.csv` binaries in `git diff --cached`; commit on `main`, create annotated tag `track-t-dense-fusion-spec-beam-distill-s2`, and run `git push origin main --follow-tags`.
