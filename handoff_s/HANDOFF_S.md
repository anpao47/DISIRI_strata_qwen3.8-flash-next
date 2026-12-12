# STRATA-DISIRI Track S Handoff: Full Zero-Copy Mapped Splits (`-2.82 ms/c`), Global Cross-Layer Warm Expert Pool (`-3.89 ms/c` Stall Attack), Third-Wave RDNA 4 Fusions, Hybrid N-Gram+MTP Chaining & Live Repo Corpus, and Production-Scale Self-Distilled MTP (`DistillS1`)

**Date:** 2026-12-11  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3: CCD0 cores `0–7`, CCD1 cores `8–15`) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `85 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` -> `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-r-mapped-split-distill-mtp-fusions`, HEAD `b15de95`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `a7e6c71`, tag `strata-disiri-track-r`, 53 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_s/state_s.json`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_s/bench_s.sh` (plus `/home/asens/Projects/STRATA/handoff_o/bench_multi_slot.py`, `/home/asens/Projects/STRATA/handoff_d/eval_prod_suite.py`, `/home/asens/Projects/STRATA/handoff_d/d2_coding_audit.py`)  
**Local Assets Ready:** `DB33-Blend50-Fused` (`55 GiB`), `IQ3_S` (`78 GiB`), `MTP-shared-IQ4_NL-exps-Fused` (`1.5 GiB`), `MTP-shared-IQ4_NL-exps-Fused-DistillR1` (`1.5 GiB`, opt-in `MTP_DISTILL=1`), `MTP-shared-Q8_0` (`2.6 GiB`), `profiles/qwen38_125b_db33.imatrix` (`627 MiB`), `profiles/qwen38_125b_blend50_coding_merged8k.epf1`, `profiles/qwen38_125b_coding_agentic.epf1`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `handoff_r/results/r3_rocprof_summary.txt`, `handoff_r/results/FINAL_REPORT_R.md`.

---

## Executive Context & Two Connected Pillars (`S1` Engine Floor + `S2` Speculative Yield Multiplier)

Track R (`b15de95` / `a7e6c71`, 3 atomic commits `0051–0053`) delivered:
- **`608671e` (Patch 0051 — R1.1):** Zero-copy mapped PCIe 5.0 Dual-Band split handoff (`GGML_SCHED_MAPPED_SPLIT=1`, default ON), eliminating 44/c `__amd_rocclr_copyBuffer` blits and `hipEventRecord/Synchronize` fences (`host_read_sync=0`, `mapped_h2d=4,180 / mapped_d2h=4,180`, `-2.02 ms/c`), plus reinvesting `ctx-256k` VRAM headroom into `LLAMA_DUAL_BAND_STATIC_WARM_SPEC="0:341,2:128"` (`+21.3%` 216K prefill `1,021 → 1,238 t/s`).
- **`17df4f3` (Patch 0052 — R2.1/R2.2):** Zero-malloc open-addressed `hybrid_flat_table` (`<= 8 MiB`), frequency-capped probe depth, incremental prefix-aware `begin()`, `SERVER_TASK_TYPE_SLOT_RESTORE` re-indexing across `--cache-ram`, and opt-in RAM-capped `LLAMA_MTP_HYBRID_NGRAM_CORPUS` (`ctx-256k` 53.6K edit **`76.37 → 89.79 t/s`, `+17.6%`**; `speed-64k` multi-turn cache-ram **`99.31 / 121.29 t/s`, `+24.2% / +47.8%`**). Plus R2.3 pilot self-distilled MTP (`DistillR1.gguf`, 260 seqs / 125K tok, `kl_k3 -52.1%`, **`+8.76%` greedy coding**, **`84.14 avg / 92.45 peak t/s` `6/6` prod**, opt-in `MTP_DISTILL=1`).
- **`a7e6c71` (Patch 0053 — R3):** Single-kernel bit-exact `dsv4_hc_pre_w_up_q8_0_f32<T>` (`T=1..16`, `q8_1_cache` `T<=16`, `dsv4_exact_mul` barrier, `!ggml_cuda_tensors_overlap` leaf-aliasing guarded), eliminating 100% of `scale_silu_f32_kernel` (`110/c → 0`) and `dsv4_hc_pre` (`109/c → 0`), cutting total dispatches **`2,104.3 → 1,842.3/c` (`-262.0/c`, `-12.5%`)** and steady-state cycle time **`41.54 → 38.40 ms/c` (`-3.14 ms/c`)**.

Measured Track R production baselines (`a7e6c71`, all 3-gate `verify_strata_disiri.sh` golden SHAs 100% bit-exact, all 6 profiles `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0` swap, `0` HIP-Graph failures):
- **Gate 3 `reg_db33_blend50_n3` (100% Bit-Exact):** **`89.26 / 87.47 t/s`** (`+7.93 / +8.70` vs Track Q), `pp=1,352.5 / 1,668.7 t/s`, `33.36 GiB` RSS, `zc=570`.
- **`speed-64k` (`warm=0,47,2,1`, `admax=1[2..6]`, `hngram=1[4..12]`, `cache-ram=3072`):** **`104.95 / 94.54 / 99.05 t/s`** (`dmax=4` bit-exact), `6/6` prod **`82.08 avg / 86.30 peak`** (**`84.14 / 92.45`** w/ `MTP_DISTILL=1`), **`99.31 / 121.29 t/s`** multi-turn cache-ram, `32,230.6 MiB` VRAM, `34.23 GiB` RSS.
- **`ctx-160k` (`q8_0/q8_0`, `warm=0:341`, `admax=1[2..6]`, `hngram=1`):** **`97.99 / 93.42 / 94.10 / 96.72 t/s`** (`h=0` bit-exact, `+7.62 t/s` @ 157K), `1,040.0 t/s` pp, `32,089.7 MiB` VRAM, `32.78 GiB` RSS.
- **`ctx-256k` (`q4_0/q4_0`, `warm=0:341,2:128`, `admax=1[2..6]`, `hngram=1`):** `6/6` prod **`84.45 avg / 98.54 peak t/s`**, **`233K` needle PASS (`81.30 t/s` @ `31,873.2 MiB`)**, **`89.79 t/s`** 53.6K repo edit (`+17.6%`), `32,094.5 MiB` peak VRAM, `33.78 GiB` RSS.
- **`dual-2x64k` (`q8_0/q8_0`, `warm=0,47,22:100`, `dmax=3`):** **`94.06 t/s`** 34K reuse (`99.99%` ret.), **`120.78 t/s`** combined (`+9.74`), `32,223.5 MiB` VRAM, `33.55 GiB` RSS.
- **`quad-4x32k` (`q8_0/q8_0`, `warm=0:256`, `dmax=2+q4_0`):** **`81.74 t/s`** 25K reuse (`99.98%` ret.), **`133.57 (4K) / 161.77 (1K) t/s`** combined (`+12.35`), `32,112.5 MiB` VRAM, `34.21 GiB` RSS.
- **`dual-2x128k` (`q4_0/q4_0`, `warm=0:341`, `dmax=3+q4_0`):** **`87.44 t/s`** 102K reuse (`100.0%` ret.), **`112.67 t/s`** combined (`+7.32`), `31,988.5 MiB` VRAM, `33.07 GiB` RSS.

Post-Track-R `rocprofv3` (`handoff_r/results/r3_rocprof_summary.txt`: **`38.38 ms/c`** = `25.22 ms` GPU active + **`6.73 ms` stalls `>=35 µs`** + **`6.43 ms` gaps `<35 µs`** across `1,842.3` dispatches/c) shows **exact remaining leverage in two complementary workstreams** — executed in order **`S1` (Pure Engine Wins) → `S2` (Speculative Yield Multiplier)** so that S2's large-scale on-policy rollout collection runs at S1's accelerated speed and final A/B benchmarks capture the full stacked gain:

---

### Pillar 1 — Workstream S1: Pure Engine Floor (`-4 to -6 ms/c` → `+11–18%` Across ALL 6 Profiles, `0.0000 KLD`, 100% Bit-Exact)

#### S1.1 — Eliminate the Remaining `48/c` `__amd_rocclr_copyBuffer` (`2.82 ms/c` `BGap`!)
From [r3_rocprof_summary.txt](file:///home/asens/Projects/STRATA/handoff_r/results/r3_rocprof_summary.txt):
- `__amd_rocclr_copyBuffer`: **`48.0/c`**, `Act = 110.4 µs`, `SGap = 266.3 µs`, **`BGap = 2,823.7 µs` (`2.82 ms/c`)**!
- **Step A (Exact Tensor Audit):** Instrument `ggml_backend_sched_compute_splits` (`ggml/src/ggml-backend.cpp:2780`) under `GGML_SCHED_PROFILE=1` for 1 decode cycle on `speed-64k dmax=4` to log the exact `(split_id, tensor_name, src_backend, dst_backend, nbytes, mapped_h2d, mapped_d2h)` of all remaining non-mapped copies (the `48/c` `__amd_rocclr_copyBuffer` calls — e.g. remaining `cold_in` / `hot_ids` / `PLE` / `MTP` H2D/D2H transfers that missed R1.1's `ggml_backend_sched_setup_mapped_splits` criteria).
- **Step B (Extend Zero-Copy Mapped PCIe 5.0 Handoff):**
  - Extend `ggml_backend_sched_setup_mapped_splits` (`ggml/src/ggml-backend.cpp:2243`) and the corresponding producer/consumer kernels (`dsv4-hc.cu`, `topk-moe.cu`, `getrows.cu`, `ggml-cuda.cu`) to cover every eligible remaining per-layer tiny split transfer (`<= 128 KB`), keeping strictly on the single compute stream (**NO secondary `d2h_stream`!** — remember Track Q2.3's `-5.5 t/s` AQL cross-queue stall lesson).
  - Verify why `BGap = 2.82 ms/c` sits directly before `__amd_rocclr_copyBuffer` (e.g. host submit gap or `mapped_d2h` spin interaction between split `i` and split `i+1` — inspect `spin=1685.9ms` vs `gpu_submit=1388.2ms` in `r3_rocprof_summary.txt`!). Overlap host split submission / eliminate redundant CPU waits where safe.
- **Verification & Target:** Cut `__amd_rocclr_copyBuffer` from `48/c` → `<= 8/c`, cut its `2.82 ms/c` `BGap` by `>= 60–80%` (`-1.5 to -2.5 ms/c`), `GGML_CUDA_GRAPH_DEBUG=1` (`0` fails), `14/14` `test-moe-cache-ops`, and **100% bit-exact Gate 1–3 golden SHAs**! Commit atomic patch on `strata-disiri`.

#### S1.2 — Global Cross-Layer Top-`K` Cold-Expert Warm Pool & Session-Adaptive Rebalancer (Attacking `3.89 ms/c` `moe_weighted_reduction` `BGap`)
From [r3_rocprof_summary.txt](file:///home/asens/Projects/STRATA/handoff_r/results/r3_rocprof_summary.txt):
- `moe_weighted_reduction_f32`: **`BGap = 3,893.5 µs` (`3.89 ms/c`)** waiting on CPU cold-band `MUL_MAT_ID` across the 44 non-warm layers.
- **Core Insight:** Today `speed-64k` dedicates `~2.2 GiB` VRAM to `LLAMA_DUAL_BAND_STATIC_WARM_SPEC="0:341,47:341,2:341,1:341"` — promoting *all 341* cold experts of 4 layers, including the bottom ~200 rarely-hit tail experts in layers `1` and `2`, while leaving the top 30–60 hottest cold experts in layers `3..46` on CPU DDR5!
- **Part A (Offline Miss-Rate Pareto Analysis + Global Cross-Layer `epf1` Allocation):**
  - Measure per-layer, per-expert cold-miss frequency on coding + `eval_prod_suite` + `216K` workloads (using `profiles/qwen38_125b_blend50_coding_merged8k.epf1` and/or a lightweight `LLAMA_DUAL_BAND_MISS_LOG` counter in `ggml-cpu` / `llama-context`).
  - Quantify the exact trade-off between **full-layer zero-split elimination** (`k = 341`, which removes 1 entire GPU↔CPU split + `~75 µs` handoff overhead AND shrinks the 3-slot ZC prefill staging buffer `-374 MiB` via direct-to-GPU loading!) vs **partial cross-layer top-`k` cold promotion** (`il:k` across all 48 layers via existing `LLAMA_DUAL_BAND_STATIC_WARM_SPEC`, or an automated `LLAMA_DUAL_BAND_GLOBAL_WARM_MIB=<N>` allocator driven by `.epf1` that greedily solves the knapsack of *full-layer split elimination* + *partial high-miss experts*!).
  - Test hybrid specs on `speed-64k`, `ctx-160k`, `ctx-256k`, `dual-2x64k`, `quad-4x32k`, and `dual-2x128k` under strict `< 32,300 MiB` VRAM ceiling!
- **Part B (Between-Turn Session-Adaptive Warm Swapper — Zero Runtime Graph Overhead!):**
  - Prototype opt-in `LLAMA_DUAL_BAND_ADAPTIVE_WARM=1` (default OFF for bit-exact gates): keep a fixed-size warm-expert VRAM pool per layer (so tensor shapes & HIP-Graph pointers NEVER change during decode!), track per-expert cold hit counts cheaply on CPU during decode, and **between requests / turns** (when the slot is idle, outside any HIP Graph) asynchronously DMA-swap newly hot session-local cold experts into the fixed GPU warm slots and update the tiny `ffn_exp_map_warm` / `ffn_exp_map_cold` index tables!
  - Verify: `0` extra VRAM, `0` HIP-Graph invalidations (`GGML_CUDA_GRAPH_DEBUG=1` `0` fails), exact greedy SHA parity (`0.0000 KLD` — same quantized `IQ3_S`/`IQ3_XXS`/`IQ2_S` expert weights, just evaluated on GPU vs CPU!), and measure cold-miss reduction on multi-turn coding/repo sessions!
- **Target:** Cut `moe_weighted_reduction_f32 BGap` from `3.89 ms/c` → `~2.2–2.8 ms/c` (`-1.0 to -1.7 ms/c`, `+2.5–5.0 t/s` across profiles). Commit atomic patch on `strata-disiri`.

#### S1.3 — Third-Wave RDNA 4 Kernel Fusions (`-150 to -250` Dispatches/c, `~0.8–1.4 ms/c`, 100% Bit-Exact)
Ranked directly from [r3_rocprof_summary.txt](file:///home/asens/Projects/STRATA/handoff_r/results/r3_rocprof_summary.txt) (`6.43 ms/c` remaining `<35 µs` launch gaps across `1,842.3` dispatches/c):
1. **GDN Prologue Chain (`36/c` each):**
   - **`k_get_rows_multi_copy` (`36/c`, `64.4 + 113.6 = 178 µs`) → `ssm_conv_state_f32` (`36/c`, `152.9 + 112.7 = 266 µs`):** Fold the state-row gather directly into `ssm_conv_state_f32` (`ggml/src/ggml-cuda/ssm-conv.cu` + `fusion.cu:2292–2444`), eliminating `36` launches/c and intermediate state copy traffic.
   - **`rms_norm_mul_rope_f32` (`36/c`, `210 µs`) + `fwht_cuda` (`48/c`, `211 µs`) / `l2_norm`:** Evaluate fusing adjacent GDN/QSA norm/rope/Hadamard steps where VGPR pressure stays low (`<= 64` VGPRs) and `test-backend-ops -b ROCm0 -o ROPE,SSM_CONV,GET_ROWS` passes 100%.
2. **Remaining Small-Op Launch Elimination:**
   - **`unary_gated_op_kernel(silu)` (`56/c`, `108.8 + 190.1 = 299 µs`)** + **`quantize_q8_1<float>` (`59/c`, `84.5 + 195.5 = 280 µs`)** + **`k_bin_bcast(op_add)` (`46/c`, `72.6 + 141.1 = 214 µs`)**:
     - Audit the exact 59 remaining `quantize_q8_1` producers (e.g., QSA `flash_attn` output, GDN output, `unary_gated_op`, MTP `eh_proj`) and seed `q8_1_cache` directly inside the highest-frequency producers (`-36..56` launches/c).
     - Audit the 46 remaining `k_bin_bcast(op_add)` and 56 `unary_gated_op(silu)` ops (e.g. shared-expert SwiGLU or residual adds) for safe producer/consumer fusion.
3. **Mandatory Safety Rules (from Track Q & Track R):**
   - Every new `fusion.cu` fusion MUST enforce `ggml_can_fuse_subgraph_ext`, `ggml_cuda_check_fusion_memory_ranges`, AND explicit **`!ggml_cuda_tensors_overlap(...)`** leaf-aliasing guards!
   - Preserve exact floating-point reduction order (use `dsv4_exact_mul` `asm("" : "+v"(r))` barrier where HIP `-ffp-contract=fast` would shift 1 ULP!) so **all 3 regression gates remain 100% bit-exact**!
- **Target for S1 total (S1.1 + S1.2 + S1.3):** Cycle wall time **`38.40 ms/c` → `~32.5–34.5 ms/c` (`-4.0 to -5.9 ms/c`)**, dispatches **`1,842 → ~1,580–1,680/c`**, lifting `speed-64k dmax=4` from `104.95 / 94.54 / 99.05` → **`~115–122 / 104–110 / 108–114 t/s`** and Gate 3 from `89.26 / 87.47` → **`~98–104 / 95–101 t/s`** (100% bit-exact!). Capture post-S1 `rocprofv3` summary to `handoff_s/results/s1_rocprof_summary.txt` (delete raw CSVs!).

---

### Pillar 2 — Workstream S2: Speculative Yield Multiplier (`+15% to +40%+` Real-World Decode, `0.0000` Target KLD)

#### S2.1 — Hybrid N-Gram + MTP Seamless Chaining & Live Workspace Corpus Watcher
1. **Seamless N-Gram → MTP Tail Chaining (`LLAMA_MTP_HYBRID_CHAIN=1`, default ON when `HYBRID_NGRAM=1`):**
   - Currently in `common/speculative.cpp:2005–2650`, when hybrid n-gram finds a match of length `L` (e.g., `L = 4` or `5` tokens at a symbol boundary, shorter than the target discrete bucket `6` or `12`), it either emits only `L` tokens OR falls back completely to pure MTP, leaving `6 - L` (or `12 - L`) free verification slots unused!
   - Implement **chained drafting**: emit the `L` matched n-gram tokens, advance `ctx_dft` cheaply through those `L` tokens (or feed the last matched token + cached hidden state / KV-only catch-up), and append `bucket - L` MTP-drafted tokens so every hybrid hit fills a clean HIP-Graph-friendly bucket (`6` or `12`) with zero extra HIP-Graph shapes!
   - Guard with per-request acceptance telemetry so chaining never degrades pure-MTP or verbatim-edit acceptance; verify `0` HIP-Graph failures and exact greedy SHA parity!
2. **Live Workspace / Repo Corpus Helper (`tools/watch_ngram_corpus.py`):**
   - Track R2.2 already built the RAM-capped (`<= 10–16 MiB`) `LLAMA_MTP_HYBRID_NGRAM_CORPUS=<path>` loader + separate corpus circuit breaker (`req_corp_hits/draft/acc`) inside `common/speculative.cpp`.
   - Build a clean, zero-dependency Python helper `tools/watch_ngram_corpus.py` that builds and incrementally refreshes a curated workspace corpus file from a target repo directory (respecting `.gitignore`, prioritizing recently modified source files `.cpp/.cu/.cuh/.h/.py/.rs/.ts/.sh/.md`, capped cleanly to `<= 4–8 MiB` UTF-8 text), plus optional SIGHUP / file-mtime hot-reload support in `common/speculative.cpp` (only re-reading between requests, never mid-generation, strictly RAM-capped `<= 16 MiB`!).
   - Benchmark cross-file refactoring, single-file editing, and multi-turn coding on `speed-64k` and `ctx-256k` (`target: 125–160+ t/s` sustained!). Commit atomic patch on `strata-disiri`.

#### S2.2 — Production-Scale Self-Distillation of the 1-Layer MTP Head (`DistillS1`, `0.0000` Target KLD)
Track R2.3 proved the entire end-to-end pipeline on DISIRI in ~15 minutes on just **260 tiny sequences (`125K` tokens)** — cutting `k=3` exposure-bias KL by **-52.1%** and delivering **`+8.76%` greedy coding** and **`+7.66%` warmed `eval_prod_suite.py`** (`84.14 avg / 92.45 peak t/s` post-R3) with `0` regressions on `ctx-256k`. It missed the strict `>= +8%` on BOTH default-promotion gate by just `0.34%` solely because of tiny dataset size (`125K` tokens) and frozen MTP MoE experts!

**Track S2.2 Scale-Up Plan (`DistillS1`):**
1. **Isolated Training Environment & Strict Disk Budget:**
   - Install PyTorch ROCm 7.13 in an **isolated temporary venv `/tmp/mtp_train_venv`** (NEVER touch `/home/asens/Projects/STRATA/.venv`!).
   - Monitor `/` free space continuously (**hard floor `>= 25 GiB`**; currently `85 GiB` free). Stream extracted teacher shards compactly (BF16 `h_trunk` + int32 top-16 ids + fp16 top-16 logits + fp16 full-vocab `logsumexp` — ~`10–12 KB/token` → `2M` tokens = `~20–24 GiB` if stored uncompressed, OR **`~3–5 GiB`** if using float16/int8 compressed `h_trunk` OR chunked streaming epochs of 500K tokens rotated on disk!). **Use chunked / quantized BF16-or-FP8 `h_trunk` storage so temporary dataset disk usage NEVER exceeds `15 GiB` (`>= 65 GiB` free on `/` at all times)!**
   - **NEVER overwrite** `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf`, `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, or `DistillR1.gguf`. Export the new candidate as **`/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS1.gguf`**.
2. **Step 1 — Large Diverse On-Policy Dataset (`3,000–5,000` sequences, `~1.5M–3.0M` tokens, ZERO eval leakage!):**
   - Strictly exclude all prompts/tasks from `eval_prod_suite.py`, `d2_coding_audit.py` `EVAL_PROMPTS`, and `verify_strata_disiri.sh`!
   - Collect a balanced mix directly from live S1-accelerated `DB33-Blend50-Fused` (`~50%` pure on-policy rollouts with `<think>` reasoning, coding, debugging, JSON/tool-calling, multi-turn Q&A + `~50%` diverse multi-language code/documentation teacher-forced chunks from local repos / synthetic prompts).
   - Reuse & extend R2.3's custom C++ teacher extractor (dumping `(tokens, h_trunk, full_logsumexp, top16_ids, top16_logits)` + `parity_seq0.bin`).
3. **Step 2 — Architecture & Loss Upgrades (Dense `blk.48` + LoRA/QAT MTP MoE Experts):**
   - Verify PyTorch `Qwen4ExpMTP` forward-pass parity (`>= 97.5%` top-1 agreement vs `llama.cpp`) before step 0.
   - Start from `DistillR1` (or clean `IQ4_NL-exps-Fused` base; A/B on held-out val!).
   - **Dense `blk.48` (25 tensors, `88.93M` params):** Full FP32 master weights, BF16 autocast, cosine LR schedule with warmup.
   - **MTP MoE Routed Experts (512 experts, `2.51B` params) — Low-Rank LoRA + QAT:** Attach compact rank-16/32 LoRA adapters (or straight-through `IQ4_NL` fake-quant QAT on the routed experts' gate/up/down projections) so the MTP MoE experts adapt to `DB33-Blend50-Fused`'s quantized hidden distribution without overfitting! Merge LoRA back into FP32 and re-quantize `blk.48.ffn_{gate_up,down}_exps` to `IQ4_NL` using `libggml-base.so` / `llama-quantize` (preserving `Q8_0`/`F32` on all 25 dense tensors!).
   - **Multi-Step EAGLE-3 Loss (`k = 1..6`):** Vectorized parallel rollout through `k=1..6` with progressively weighted full-vocab-normalized Top-16 Forward KL + `0.05` `h_nextn` cosine/L2 alignment (curing exposure bias across positions `2..6`!).
4. **Step 3 — Export, Cleanup & Rigorous Live A/B Validation:**
   - Export `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS1.gguf` (`~1,457 MiB`).
   - Delete `/tmp/mtp_train_venv` and all temporary teacher shards/checkpoints immediately once validated (`>= 80 GiB` free on `/`).
   - Run full warmed live `llama-server` A/B (`baseline` vs `DistillR1` vs `DistillS1`) on:
     - `speed-64k` `eval_prod_suite.py` (`6/6` PASS, greedy, warmed),
     - `speed-64k` greedy coding (`EVAL_PROMPTS`) & `temp=0.6` coding,
     - `speed-64k` code editing & multi-turn `--cache-ram=3072`,
     - `ctx-256k` (`warm=0:341,2:128`) short + 40K+ long-ctx + `233K` needle.
   - **Go/No-Go Default Promotion Gate:** Promote `DistillS1.gguf` to the **production default** in `scripts/launch_strata_disiri.sh` (with `MTP_DISTILL=0` rollback to original `IQ4_NL-exps-Fused`) **IF AND ONLY IF** it clears **`>= +0.40` mean accepted length OR `>= +10%` net decode `t/s` over baseline on BOTH greedy coding AND warmed `eval_prod_suite.py`**, with `6/6` PASS, `0` regressions on `ctx-256k`, and `0.0000` target KLD! (Otherwise expose as `MTP_DISTILL=s1` opt-in alongside `DistillR1`.) Note: `tools/verify_strata_disiri.sh` uses `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, which stays untouched and 100% bit-exact!

---

## Pre-Audited Code Anchors (`llama.cpp` HEAD `a7e6c71`, Tag `strata-disiri-track-r`)

### Environment & Build Reminders
- **CMake:** Always prefix `PATH="/home/asens/Projects/STRATA/.venv/bin:$PATH"` before `cmake --build /home/asens/Projects/STRATA/build-hip --target ... -j32`.
- **Python:** Always use `/home/asens/Projects/STRATA/.venv/bin/python` (Python 3.12.15 with `numpy`, `gguf`, ROCm SDK — `/usr/bin/python3` is 3.14.4). Never install PyTorch into `.venv`!
- **ROCm0 Exclusivity:** Always pass `HIP_VISIBLE_DEVICES=0` / `--device ROCm0` (never touch `ROCm1` gfx1036 iGPU).
- **Disk Budget (`85 GiB` free on `/`):** Original `DB33-Blend50-Fused` (`55 GiB`), `IQ3_S` (`78 GiB`), `mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused.gguf` (`1.5 GiB`), `DistillR1.gguf` (`1.5 GiB`), and `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (`2.6 GiB`) MUST NEVER be modified or deleted. Maintain `>= 25 GiB` free on `/` at all times.
- **Safety for `pkill`:** Always use `pkill -x llama-server` (never `pkill -f`).
- **Production `eval_prod_suite.py` Flags:** Always launch `llama-server` with `--jinja --reasoning-format deepseek --reasoning-budget 512`, and run 1 short warmup request before `eval_prod_suite.py` so cold HIP-Graph capture doesn't skew Task 1!

### Verified Line Anchors (`llama.cpp` `a7e6c71`)
- **S1.1 (Eliminate Remaining `48/c` `__amd_rocclr_copyBuffer`):**
  - `ggml/src/ggml-backend.cpp:1196–1220, 1317–1324, 2243–2595, 2718–3065` (`ggml_backend_sched_setup_mapped_splits`, `ggml_backend_sched_prefetch_inputs`, `ggml_backend_sched_compute_splits`, `GGML_SCHED_MAPPED_SPLIT`)
  - `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_backend_cuda_mapped_host_ptr`, `ggml_backend_cuda_set_mapped_d2h`)
  - `ggml/src/ggml-cuda/topk-moe.cu`, `ggml/src/ggml-cuda/dsv4-hc.cu`, `ggml/src/ggml-cuda/getrows.cu` (mapped D2H mirrors)
- **S1.2 (Global Cross-Layer Top-`K` Warm Pool & Session-Adaptive Rebalancer):**
  - `src/llama-model.cpp:1496, 1925–1965, 2576–2630, 3215` (`db_static_warm_spec`, `LLAMA_DUAL_BAND_STATIC_WARM_SPEC`, direct-to-GPU full-warm loading)
  - `src/models/qwen4exp.cpp:1467` (`build_moe_ffn` hot/warm/cold routing & `ffn_exp_map_{hot,warm,cold}`)
- **S1.3 (Third-Wave RDNA 4 Fusions):**
  - `ggml/src/ggml-cuda/fusion.cu:359, 1149–1175, 2270–2444, 2820, 3461, 3768–3845` (`rms_norm_mul_rope`, `ssm_conv_state`, `dsv4_hc_pre_w_up_q8_0`, `q8_1_cache`)
  - `ggml/src/ggml-cuda/ssm-conv.cu`, `ggml/src/ggml-cuda/getrows.cu`, `ggml/src/ggml-cuda/unary.cu`, `ggml/src/ggml-cuda/dsv4-hc.cu` (`dsv4_exact_mul` barrier pattern!)
  - `src/models/qwen4exp.cpp:283, 384–785, 1345–1365` (GDN `ssm_conv1d`, `build_hc_mix`, QSA/GDN norm+rope+fwht)
- **S2.1 (Hybrid N-Gram+MTP Chaining & Live Corpus Watcher):**
  - `common/speculative.cpp:1958–2460, 3753–4255` (`common_speculative_impl_draft_mtp`, `hybrid_flat_table`, `LLAMA_MTP_HYBRID_NGRAM_CORPUS`, `draft()`)
  - `tools/server/server-context.cpp` (`SERVER_TASK_TYPE_SLOT_RESTORE`, `save_slot_draft`, `load_slot_draft`)
- **S2.2 (Scaled Self-Distillation `DistillS1`):**
  - `src/models/qwen4exp.cpp:587–850` (1-layer MTP QSA+MoE architecture & `build_nextn` reference)
  - `handoff_r/results/r23_ab_summary.json` & `handoff_r/results/FINAL_REPORT_R.md` (R2.3 parity benchmark & hyperparameters reference)

---

## Strict Guardrails

1. **GPU Exclusivity:** Use `--device ROCm0` / `HIP_VISIBLE_DEVICES=0` exclusively (never touch `ROCm1` gfx1036 iGPU).
2. **Untouched Legacy Service:** **NEVER** modify, disable, or start `disiri-llama-server.service` (legacy 35B Vulkan); leave both `disiri-llama-server.service` and `strata-disiri-llama.service` cleanly `inactive` when finished.
3. **Zero Lingering Processes:** Stop every temporary `llama-*` process between steps and before finishing; stop `strata-disiri-llama.service` after live smoke tests.
4. **Production Ceilings:**
   - **Host RSS `<= 37.0 GiB`** (zero swap growth).
   - **Peak VRAM `< 32,300 MiB`** on ALL 6 production profiles (`speed-64k`, `dual-2x64k`, `quad-4x32k`, `dual-2x128k`, `ctx-160k`, AND `ctx-256k` @ `233K` needle depth!).
   - **`>= 25 GiB` free on `/`** at all times (`85 GiB` free at start). Never modify or delete `DB33-Blend50-Fused`, `IQ3_S`, or original/R1 `MTP` GGUFs.
   - **Zero Target Quality Regression (`0.0000 KLD`):** Target model weights stay 100% untouched; every S2 speculative/MTP change preserves exact target-model distribution (`6/6` `eval_prod_suite.py` + `233K` needle PASS + exact greedy parity), and every S1 kernel/scheduler change passes unit tests + bit-exact regression gates.
   - **Leaf-Aliasing Rule (from Track Q/R):** Any new `fusion.cu` multi-op fusion MUST check `!ggml_cuda_tensors_overlap(...)` whenever a fused consumer writes to a buffer that `ggml-alloc` could alias onto a freed `GGML_OP_NONE` leaf input!
5. **Correctness & Parity Gate:**
   - Every C++ engine change MUST pass `test-backend-ops` (`ROCm0` + `CPU` for all touched ops, including `MUL_MAT_ID` CPU, `TOP_K`, `MUL_MAT`, `SSM_CONV`, `GET_ROWS`, `ROPE`, `ARGMAX`, and `4,516/4,516` `FLASH_ATTN_EXT`), `HIP_VISIBLE_DEVICES=0 build-hip/bin/test-moe-cache-ops` (`14/14`), `GGML_CUDA_GRAPH_DEBUG=1` (`0` HIP-Graph failures), and **FULL 3-gate `tools/verify_strata_disiri.sh`** (**100% bit-exact `Q8_0` MTP golden SHAs**: Gate 1 `8d317a45e9a3dc94/ee74d132da05bfc0`, Gate 2 `4c7b066d18d2bcac/f89727d27fbd9e72`, Gate 3 `96602c52ea0bdc2e/ed16f9891ef8a678`!).
6. **Git & Secret Hygiene:** Commit atomic C++ patches on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-s`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, verify zero secrets and zero `.gguf`/`.imatrix`/`.bin`/`.csv`/venv binaries in `git diff --cached` (never print or commit `/home/asens/.config/disiri-llama/api.key`), and push `main` + tag `track-s-full-mapped-global-warm-distill-s1` to `origin`.

---

## Ordered Execution Plan (`S0 -> S1 -> S2 -> S3`)

### Step S0 — Clean Host Sanity, Track R Quick Gate & Remaining-Stall Diagnostic Audit
1. Confirm clean host (`pgrep -a llama` empty, both systemd services `inactive`, `>= 80 GiB` free on `/`), verify `tools/verify_strata_disiri.sh --quick` passes on `a7e6c71` (`~89.3 / 87.5 t/s`, exact SHAs `96602c52ea0bdc2e / ed16f9891ef8a678`).
2. Audit exact tensor identities of the `48/c` `__amd_rocclr_copyBuffer` calls (`2.82 ms/c` `BGap` in `handoff_r/results/r3_rocprof_summary.txt`) and dump per-layer cold-expert miss counts across `speed-64k` coding & `ctx-256k`. Save findings to `handoff_s/results/s0_stall_audit.txt`.

### Step S1 — Pure Engine Floor (`-4 to -6 ms/c`, 100% Bit-Exact)
1. **S1.1 (Eliminate Remaining `48/c` `__amd_rocclr_copyBuffer`):**
   - Extend `GGML_SCHED_MAPPED_SPLIT` in `ggml-backend.cpp` + `ggml-cuda` kernels to eliminate the remaining per-layer unmapped split copies (strictly single-stream, zero secondary `d2h_stream`).
   - Verify `rocprofv3` `__amd_rocclr_copyBuffer` count & `BGap` drop, `GGML_CUDA_GRAPH_DEBUG=1` (`0` fails), `14/14` `test-moe-cache-ops`, and `verify_strata_disiri.sh --quick` (100% bit-exact!). Commit atomic patch on `strata-disiri`.
2. **S1.2 (Global Cross-Layer Top-`K` Warm Pool & Session-Adaptive Warm Rebalancer):**
   - Implement global cross-layer `epf1`-guided warm allocation (`LLAMA_DUAL_BAND_GLOBAL_WARM_MIB` / refined per-profile `STATIC_WARM_SPEC`) AND evaluate opt-in between-turn `LLAMA_DUAL_BAND_ADAPTIVE_WARM=1` (fixed VRAM slots, zero runtime graph overhead, `0` HIP-Graph fails, `0.0000 KLD`).
   - Sweep safe specs across all 6 profiles (`< 32,300 MiB` peak VRAM on `speed-64k`, `ctx-160k`, `ctx-256k @ 233K`, `dual-2x64k`, `quad-4x32k`, `dual-2x128k`). Commit atomic patch on `strata-disiri`.
3. **S1.3 (Third-Wave RDNA 4 Kernel Fusions):**
   - Fuse GDN `k_get_rows_multi_copy -> ssm_conv_state_f32` (`-36`/c), evaluate `rms_norm_mul_rope + fwht/l2_norm`, and fold remaining `quantize_q8_1` (`59/c`) / `unary_gated_op(silu)` (`56/c`) / `k_bin_bcast(add)` (`46/c`) into adjacent producers (enforcing `!ggml_cuda_tensors_overlap` and bit-exact `dsv4_exact_mul` where needed).
   - Capture post-S1 `rocprofv3` comparison trace to `handoff_s/results/s1_rocprof_summary.txt` (delete raw trace CSVs!), verify `test-backend-ops` (`SSM_CONV`, `GET_ROWS`, `ROPE`, `MUL_MAT`) + `verify_strata_disiri.sh --quick` (100% bit-exact!). Commit atomic patch on `strata-disiri`.

### Step S2 — Speculative Yield Multiplier (`0.0000` Target KLD)
1. **S2.1 (Hybrid N-Gram + MTP Seamless Chaining & Live Workspace Corpus Watcher):**
   - Implement `LLAMA_MTP_HYBRID_CHAIN=1` in `common/speculative.cpp` (append MTP tokens onto short 3–5 tok n-gram matches to fill discrete HIP-Graph buckets `6` or `12`, keeping `ctx_dft` 100% synced, `0` HIP-Graph fails, exact greedy SHA parity).
   - Add `tools/watch_ngram_corpus.py` (git-aware repo corpus builder/watcher, `<= 8 MiB` UTF-8 cap) + safe between-request mtime reload for `LLAMA_MTP_HYBRID_NGRAM_CORPUS` (`<= 16 MiB` RAM cap).
   - Benchmark single-file edit, cross-file refactoring, and multi-turn coding on `speed-64k` & `ctx-256k`. Commit atomic patch on `strata-disiri`.
2. **S2.2 (Production-Scale Self-Distilled MTP — `DistillS1`):**
   - Spin up isolated `/tmp/mtp_train_venv` (PyTorch ROCm 7.13; never touch `.venv`; maintain `>= 25 GiB` free on `/`).
   - Collect `3K–5K` diverse on-policy `DB33-Blend50-Fused` + code sequences (`1.5M–3.0M` tokens, zero eval leakage, compressed/chunked `< 15 GiB` temp disk).
   - Verify pre-step-0 PyTorch parity vs `llama.cpp`, then train dense `blk.48` (`88.93M` params) + LoRA/QAT MTP routed experts (`512` experts) with vectorized EAGLE-3 `k=1..6` Top-16 Forward KL + `h_nextn` alignment.
   - Export & quantize to `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS1.gguf`, clean up `/tmp/mtp_train_venv` and temporary teacher shards immediately, and A/B test (`baseline` vs `DistillR1` vs `DistillS1`) on warmed `eval_prod_suite.py` (`6/6`), greedy & `temp=0.6` coding, code editing, and `ctx-256k`.
   - Apply strict Go/No-Go gate (`>= +0.40` mean_len OR `>= +10%` net decode on BOTH coding & `eval_prod_suite.py` for default promotion; otherwise expose as opt-in `MTP_DISTILL=s1`).

### Step S3 — Full 6-Profile Validation Matrix, Deployment, Patch Sync, 3-Gate Verification, Report & GitHub Push
1. Run full validation matrix across ALL 6 profiles (`speed-64k` + `DistillS1`, `ctx-160k`, `ctx-256k` incl. `233K` needle + `6/6` prod + 53.6K repo edit, `dual-2x128k`, `dual-2x64k`, `quad-4x32k`) with `GGML_CUDA_GRAPH_DEBUG=1` (`0` fails, `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0` swap), saving to `handoff_s/results/s3_6profile_matrix.json`.
2. Update `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service`, `/home/asens/.config/systemd/user/strata-disiri-llama.service` (`systemctl --user daemon-reload`), and `scripts/switch_disiri_model.sh`. Run live authenticated systemd smoke test (`TRACK_S_SMOKE_OK`, live VRAM `< 32,300 MiB`, RSS `<= 37.0 GiB`), then stop cleanly (`inactive`).
3. Tag `llama.cpp` `strata-disiri` as `strata-disiri-track-s`, run `./scripts/sync_patches.sh`, update `scripts/setup_llama_cpp.sh` patch count, and pass ALL verification gates:
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops` (`14/14`)
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops` (`CPU`: `MUL_MAT_ID`, `ARGMAX`; `ROCm0`: `TOP_K`, `MUL_MAT`, `SSM_CONV`, `GET_ROWS`, `ROPE`, `ARGMAX`, `FLASH_ATTN_EXT` `4,516/4,516`)
   - **FULL 3-gate `./tools/verify_strata_disiri.sh`** (**100% bit-exact golden SHAs across ALL 3 GATES!**)
4. Write `/home/asens/Projects/STRATA/handoff_s/results/FINAL_REPORT_S.md`, update `handoff_s/state_s.json` and `README.md`.
5. Final audit: zero lingering `llama-*` processes, `disiri-llama-server.service` untouched (`inactive`), `strata-disiri-llama.service` `inactive`, `>= 25 GiB` free on `/`, raw trace CSVs & `/tmp/mtp_train_venv` & temp shards deleted, zero secrets or `.gguf`/`.imatrix`/`.bin`/`.csv` binaries in `git diff --cached`; commit on `main`, create annotated tag `track-s-full-mapped-global-warm-distill-s1`, and run `git push origin main --follow-tags`.
