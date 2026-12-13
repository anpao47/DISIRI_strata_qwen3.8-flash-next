# STRATA-DISIRI Track V Handoff: Pure-Engine Roofline Polish (RDNA 4 Top-3 `MMVQ`/`MMVQ_MOE` + `13.17 ms/c` Bubble/`ADAPTIVE_WARM=1` Attack + Long-Context Polish) & Scaled-Up Speculative Drafting (`2M`-Token Zero-Regression `DistillS4` MTP + Cloud/Pretrained `DFlash` Importer)

**Date:** 2026-12-13  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3: CCD0 cores `0–7`, CCD1 cores `8–15`) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `75 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` → `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-u-gemm-floor-dflash-distill-s3`, HEAD `cf3d1b9`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `a455dee`, tag `strata-disiri-track-u`, **62 commits** over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_v/state_v.json`  
**Benchmark Harness:** `/home/asens/Projects/STRATA/handoff_v/bench_v.sh` (plus `/home/asens/Projects/STRATA/handoff_s/run_s3_matrix.py` with `S3_MATRIX_OUT`/`S3_MATRIX_LOG_DIR`, `/home/asens/Projects/STRATA/handoff_u/bench_u2_ab.py`, `/home/asens/Projects/STRATA/handoff_d/eval_prod_suite.py`, `/home/asens/Projects/STRATA/handoff_d/d2_coding_audit.py`)  
**Local Assets Ready:** `DB33-Blend50-Fused` (`55 GiB`), `IQ3_S` (`78 GiB`), `MTP-shared-IQ4_NL-exps-Fused` (`1.46 GiB`, default `MTP_DISTILL=0`), `DistillR1` (`1.46 GiB`, `r1`), `DistillS1` (`1.46 GiB`, `s1`), `DistillS2` (`1.46 GiB`, `s2`), `DistillS3` (`1.46 GiB`, `s3`), `dflash-Qwen3.8-Flash-Next-5L-Q8_0` (`323 MiB`, `dflash` / `SPEC_TYPE=draft-dflash`), `MTP-shared-Q8_0` (`2.6 GiB`), `profiles/qwen38_125b_db33.imatrix` (`627 MiB`), `profiles/qwen38_125b_blend50_coding_merged8k.epf1`, `.venv/bin/cmake`, `.venv/bin/rocprofv3`, `handoff_u/results/u1_rocprof_summary.txt`, `handoff_u/results/FINAL_REPORT_U.md`.

---

## Executive Context & Two Connected Workstreams (`V1` Pure-Engine Roofline Polish + `V2` Scaled-Up Speculative Drafting)

Track U (`cf3d1b9` / `a455dee`, 62 patches over `5e01c72`) proved that pure steady-state decode on `DB33-Blend50-Fused` already has **`0.00/c` rocBLAS** and **`1.00/c` `mul_mat_q`** (`blk.48.nextn.eh_proj`, `0.034 ms/c`), shipped dead MTP indexer KV skipping (`c239b66`, Patch `0061`) + safe `PROF_GLOBAL_WARM_MIB` reinvestment across all 6 profiles, wired `inp_out_ids` + vocab shortlist + GPU argmax into `dflash.cpp` (`a455dee`, Patch `0062`, cutting `5L block_size=8` latency **`3.26 → 1.77 ms/pass`** and saving **`1,240 MiB` VRAM**), and trained opt-in `DistillS3` (`MTP_DISTILL=s3`, **`90.34 t/s` `+4.81%`** on `53K` repo-edit, `91.19 t/s` on `6/6` prod) on `337K` on-policy tokens.

Verified Track U production baselines (`a455dee`, all 3-gate `verify_strata_disiri.sh` golden SHAs 100% bit-exact, all 7 matrix runs `< 32,300 MiB` VRAM, `<= 37.0 GiB` RSS, `0.0 MiB` swap delta, `0` HIP-Graph failures):
- **Gate 1 / Gate 2 / Gate 3 (`verify_strata_disiri.sh`, 100% Bit-Exact):** Gate 1 `76.23 / 81.36 t/s`, Gate 2 `83.85 / 88.26 t/s`, Gate 3 **`95.77 / 92.32 t/s`** (`pp=1,358.1 / 1,675.2 t/s`, `33.31 GiB` RSS, `zc=570`).
- **`speed-64k` (`gwarm=2640`, `admax=1[2..6]`, `hngram=1`, `hchain=1`, `cache-ram=3072`):** `6/6` prod **`94.38 avg / 110.52 peak`** (`91.77 / 100.23` w/ `s1`), `101.44 t/s` raw greedy / `98.37` (`103.70` w/ `s2`) raw `t=0.6`, `114.86 / 135.81 t/s` edit/multi-turn, `32,191.0 MiB` VRAM, `35.36 GiB` RSS.
- **`ctx-160k` (`gwarm=1200`):** `144.8K` pp **`1,260.9 t/s`** / **`46.63 t/s`** tg, needle PASS, `32,136.0 MiB` VRAM, `32.55 GiB` RSS.
- **`ctx-256k` (`gwarm=1350`):** `6/6` prod PASS (**`78.76 avg / 85.08 peak`**), `57K` repo-edit `85.34 t/s` (**`90.34 t/s` w/ `MTP_DISTILL=s3`**), **`233.2K` needle PASS (`1,222.5 pp / 50.61 tg`)**, `32,149.2 MiB` VRAM, `33.87 GiB` RSS.
- **`dual-2x64k` (`gwarm=1380`):** combined 2-slot **`145.07 t/s`**, `37.8K` reuse `73.73 t/s`, `32,165.1 MiB` VRAM, `34.13 GiB` RSS.
- **`quad-4x32k` (`gwarm=900`):** combined 4-slot **`171.27 t/s`** (wall **`152.29`**), `28.4K` reuse `83.48 t/s`, `32,122.4 MiB` VRAM, `33.59 GiB` RSS.
- **`dual-2x128k` (`gwarm=1350`):** combined 2-slot **`142.17 t/s`** (wall **`131.34`**), `97.8K` pp **`1,285.5 t/s`** / `55.31 t/s` tg (key PASS), `32,105.4 MiB` VRAM, `32.72 GiB` RSS.

Post-Track-U pure steady-state decode `rocprofv3` (`handoff_u/results/u1_rocprof_summary.txt`: `35.88 ms/c` wall, `22.71 ms/c` GPU busy = `63.3%` duty, `13.17 ms/c` host/bubble gap, `1,610.1` dispatches/c, `0.00/c` rocBLAS, `1.00/c` `mul_mat_q`) pinpoints **exactly** where every remaining millisecond lives:
1. **Top-3 GPU kernel families = `15.972 ms/c` (`70.3%` of all GPU busy time):**
   - `mul_mat_vec_q_moe<`: `122.0/c`, **`5.844 ms/c` (`25.73%`)**
   - `mul_mat_vec_q<`: `287.6/c`, **`5.555 ms/c` (`24.47%`)**
   - `mul_mat_vec_q_multi<`: `57.9/c`, **`4.573 ms/c` (`20.14%`)**
2. **Host / CPU-cold-tail / MTP-orchestration bubble = `13.17 ms/c` (`36.7%` of total wall time!)**
3. **Speculative acceptance headroom:** `DistillS3` lifted held-out `mean_len_d6` `4.01 → 4.36` and `53K` edit `+4.81%` from only `337K` tokens, showing strong scaling headroom if trained on a `~1.5M–2.5M`-token corpus with stronger anti-regression anchoring.

Track V attacks these in order: **`V0` (Roofline & Bubble Attribution) → `V1` (Pure-Engine Polish) → `V2` (Scaled-Up Speculative Drafting) → `V3` (Hardened Matrix, Smoke Test, Verification & Push)**.

---

## Step V0 — Clean Host Verification + Roofline & `13.17 ms/c` Bubble Attribution

1. Verify clean host state before any run:
   - `ROCm0` exclusive, `0` running `llama-*` processes, both `strata-disiri-llama.service` and `disiri-llama-server.service` `inactive`, `>= 25 GiB` free on `/`.
2. Capture a clean, structured roofline & bubble audit into **`handoff_v/results/v0_roofline_bubble_audit.txt`**:
   - **GPU Top-3 GEMM Roofline Audit:** For each distinct `(quant_type, ne00, ne01, ne11)` shape inside `mul_mat_vec_q_moe`, `mul_mat_vec_q`, and `mul_mat_vec_q_multi` during steady-state `speed-64k dmax=4` (`n=5` verify + `n=1` MTP draft), compute **effective GDDR6 bandwidth (GB/s vs R9700 `640 GB/s` peak)** and identify every shape running `< 70%` of memory bandwidth!
   - **Exact Breakdown of the `13.17 ms/c` Host/Bubble Gap:** Split the `13.17 ms/c` non-GPU-busy wall time into:
     - (a) CPU `cold_out` wait tail behind GPU `hot_out` (`moe_weighted_reduction_f32` BGap across the 47 split layers),
     - (b) sequential MTP draft host launch / `llama_process` / sampler / HIP-Graph replay gaps across `d=4..6` steps, and
     - (c) target verify graph submission / `k_scatter_h2d_batch` / sync overhead.
   - **Long-Context (`ctx-256k` @ `216K`, `dual-2x128k` @ `98K`) Kernel Split:** Capture a quick steady-state `rocprofv3` top-15 breakdown at `216K` depth (delete raw CSVs immediately!) to see how much of the `50.6–55.3 t/s` long-context cycle time is `flash_attn_ext` vs `lightning_indexer` vs `top_k` vs `MTP` vs `cold_out`.

---

## Pillar 1 — Workstream V1: Pure-Engine Roofline & Long-Context Polish (`+2–5%` Bit-Exact, `0.0000` Target KLD)

Keep **strictly** verified bit-exact wins (`test-backend-ops` 100% PASS, Gate 1–3 golden SHAs exact, `0` HIP-Graph fails, `< 32,300 MiB` VRAM); cleanly revert any flat or negative kernel experiment!

### V1.1 — RDNA 4 (`gfx1201`) Top-3 GEMM Roofline Polish (`mmvq.cu`, `fusion.cu`)
Target only shapes V0 proved are `< 70%` of R9700 GDDR6 bandwidth:
1. **`mul_mat_vec_q_multi` (`4.573 ms/c`, `57.9/c`) & `mul_mat_vec_q` (`5.555 ms/c`, `287.6/c`):**
   - Audit `rows_per_block` (`rpb=1, 2, 4`), `nwarps` (`2, 4`), and `Q8_1` `src1` shared-memory caching on RDNA 4 (`gfx1201`, Wave32, 64 CUs) for:
     - `Q4_0` MTP draft shortlist `lm_head` (`ne00=2560, ne01=98592, ne11=1`) — runs `4–6×/cycle`! Check if `Q4_0 n=1` `rpb=4/8` or `nwarps=2` improves GDDR6 saturation.
     - `Q6_K` target `output.weight` (`ne00=2560, ne01=248320, ne11=5`) and `Q6_K`/`Q8_0` `wqkv_z` / `attn_output` / `mul_mat_vec_q_multi` (`ne11=5`).
     - Any remaining unfused same-`src1` `mul_mat_vec_q` pairs on `qwen4exp` or `blk.48` MTP (e.g., `nextn.eh_proj`, `blk.48` `attn_q/k/v`, `shared_expert` `gate+up`) that pass `!ggml_cuda_tensors_overlap` and yield a verified wall-clock win.
2. **`mul_mat_vec_q_moe` (`5.844 ms/c`, `122.0/c`):**
   - Test targeted wave32 LDS/prefetch or `nwarps` refinements on `IQ4_XS` (`gate_up`, `down`) & `IQ4_NL` (MTP `blk.48` `n=1` `gate_up`/`down`) without disturbing T1.3's `rpb=4/8` win.
3. **Strict Gate:** `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops test -b ROCm0 -o MUL_MAT` & `MUL_MAT_ID` 100% PASS + `./tools/verify_strata_disiri.sh --quick` 100% bit-exact golden SHAs. Commit atomic patch only if verified net speedup (`>= +1.0%` on `bench_v.sh` / `speed-64k` or `quad-4x32k`).

### V1.2 — Attacking the `13.17 ms/c` Cold-Tail / Host Bubble & `ADAPTIVE_WARM=1` Production Hardening
1. **Harden & Benchmark Between-Turn `LLAMA_DUAL_BAND_ADAPTIVE_WARM=1`:**
   - Track S (`296669f`) already implemented `LLAMA_DUAL_BAND_ADAPTIVE_WARM=1` (between-turn hot/cold expert promotion within the existing `LLAMA_DUAL_BAND_GLOBAL_WARM_MIB` budget using zero extra VRAM), but it has never been benchmarked/validated end-to-end across multi-turn coding & long-context sessions!
   - Measure:
     - Between-turn swap latency (must be `< 20 ms`, zero request stall).
     - Multi-turn coding & `ctx-256k` `57K` repo-edit throughput delta (`ADAPTIVE_WARM=0` vs `ADAPTIVE_WARM=1`).
     - Correctness & safety: 100% greedy SHA parity, `0` VRAM creep across 20 consecutive turns, `0` HIP-Graph failures (verify HIP-Graph capture safety if expert map pointers/contents change!).
   - Fix any edge case cleanly in an atomic patch; promote to default on `speed-64k`/`ctx-256k` ONLY if it delivers a verified `>= +2%` multi-turn win with zero regressions and 100% greedy SHA parity (otherwise keep opt-in `ADAPTIVE_WARM=1` and document verified numbers).
2. **Sequential MTP Host/Graph Launch Gap Trim (Only if V0 proves `>= 1.5 ms/c` is host-side MTP overhead):**
   - Inspect `common_speculative_impl_draft_mtp::draft()` and `llama_context::decode()` for any remaining per-draft-step host work (heap allocs, redundant `ggml_backend_sched_reset` / `set_inputs`, or unnecessary synchronous waits when `LLAMA_MTP_GPU_ARGMAX=1` + `LLAMA_MTP_DEV_DRAFT_H=1` are active).
3. **Long-Context Polish (`ctx-256k` @ `216K` & `dual-2x128k` @ `98K`):**
   - Based on V0's `216K` `rocprofv3` profile, target the single largest long-context bottleneck (e.g., `flash_attn_ext` / `lightning_indexer` / `top_k` / `dual-2x128k` `gwarm` headroom) while maintaining `< 32,300 MiB` peak VRAM, `0` graph fails, and `233K` needle PASS.
4. Save post-V1 `rocprofv3` summary to **`handoff_v/results/v1_rocprof_summary.txt`** (delete all raw CSVs immediately!).

---

## Pillar 2 — Workstream V2: Scaled-Up Speculative Drafting (`0.0000` Target KLD)

Track U proved two decisive empirical facts:
1. **`DistillS3` (U2.2)** jumped held-out `mean_len_d6` **`4.0098 → 4.3555`** (`-42%` KL, exact `+16384` RoPE parity `4.3558`), recovered `eval_prod_suite` (`91.19` vs `91.16` base), won `raw_t06` (`98.93`, `ml +0.258`), and achieved the highest `ctx-256k` `53K` repo-edit throughput (**`90.34 t/s`, `+4.81%`, `ml=4.800`**) — from just **`337K` on-policy tokens** (`1,294` windows)! Its ONLY weakness was `-3.80%` on `raw_greedy` C++/Python/Rust completions due to small corpus size (`337K`), 1.5-epoch overfit (`lr_lora=3e-4`), weak `Anchor_KL=0.10`, and underrepresented raw greedy code headers/FIM.
2. **`DFlash` (U2.1)** achieved **`1.77 ms/pass`** and **`-1,240 MiB` VRAM** (`+6.8–8.0%` from VRAM reinvestment into `gwarm=3650/2000`), confirming the engine path is production-ready, while proving that single-GPU scratch-init training on `< 1M` tokens cannot rival a pretrained 1.5B MoE MTP (`mean_len 1.3–1.8` vs `4.5–5.1`).

### V2.1 — Scaled-Up Zero-Regression `DistillS4` MTP (`1.5M–2.5M` On-Policy Tokens, Stronger Anchor, Raw-Greedy Val Gate)
**CRITICAL STORAGE & ENVIRONMENT RULES (UNCHANGED):**
- **NEVER** modify `.venv`, and **NEVER** put venv/shards in `/tmp` (30G RAM-backed `tmpfs`)!
- Create isolated PyTorch ROCm 7.13 venv strictly in `/var/tmp/v2_work/venv` using `/home/asens/.hermes/tools/uv-0.13.5-linux-x64/uv` with `--index-strategy unsafe-best-match` (`torch==2.9.1+rocm7.13.0rc2`, `rocm[libraries]==7.13.0rc2`, `numpy`, `pyyaml` from `https://rocm.prereleases.amd.com/whl/gfx120X-all/`).
- Enforce **`>= 25 GiB` free on `/`** at ALL times! (For `~4,000` windows @ `T=480`: `h_nextn` INT8 `[4000, 480, 4, 2560]` = **`19.66 GiB`**; with `75 GiB` free on `/` minus `~4 GiB` venv = `~51 GiB` free — well above the `25 GiB` floor! Do NOT extract unused `dflash_feats.i8` during `DistillS4` to keep disk usage `< 24 GiB` total!)
- **Delete `/var/tmp/v2_work` IMMEDIATELY** right after quantized GGUF export & held-out val parity verification!

**Exact `DistillS4` Execution Plan:**
1. **Scaled 100% On-Policy, Leak-Free Corpus (`~1.5M–2.5M` tokens on `quad-4x32k` @ `171.3 t/s` -> `~2.5–3.5 hrs`):**
   - Zero off-policy `/usr/include` or stdlib files; zero prompt/substring overlap with `eval_prod_suite.py`, `d2_coding_audit.py`, `verify_strata_disiri.sh`, `bench_server.py`, `run_s3_matrix.py`, or `bench_u2_ab.py`!
   - **60% Greedy (`temp=0.0`) + 40% Sampled (`temp=0.6, top_p=0.95`)** across `~2,200–3,000` rollouts:
     - **40%** `<think>` chat / algorithms / math / systems / JSON / tool-calling / debugging
     - **45%** raw `/completion` & FIM code (C++20/17, Python, Rust, Go, TypeScript, HIP/CUDA, SQL, Bash, CMake, unified diffs — rich coverage of headers, class/struct/template definitions, and greedy continuation idioms to fix `DistillS3`'s `-3.80%` `raw_greedy` dip!)
     - **15%** `2K–6K` real long-prefix continuations & multi-turn code edits
   - Slice into **`~3,500–4,500` train windows** + **3 strictly held-out val splits** (`val_chat`, `val_raw_greedy`, `val_long16k`, ~64 windows each @ `T=480`) so we monitor `raw_greedy` acceptance separately during training!
2. **Fast Vectorized Training (`_FrozenIndexedBMM` `bfloat16` WMMA `chunk=128`, `~15.4 GiB` VRAM):**
   - Reuse Track U's verified `parity_probe` (`mp_dft.load_mtp = true`, `llama_model_borrow_shared_tensors`, `cp_dft.embeddings = false`, `llama_get_embeddings_nextn_ith`) — **must pass pre-step-0 parity at BOTH `pos_offset=0` AND `pos_offset=16384` (`h_cos >= 0.995`, `top1 >= 95%`) before step 0!**
   - Train all 25 dense `blk.48` tensors (`88.93M`) + **rank-32 LoRA** on all 512 routed experts (`115.34M`, `204.27M` total) with split fixed-`top_idx` checkpointing and exact pure-FP32 `_ChunkedLMHeadMixedKL`:
     - **Anti-Regression Loss:** **`0.45 FKL + 0.30 RKL + 0.25 Anchor_KL`** (2.5× stronger anchor than `DistillS3` to prevent drift on greedy code syntax!).
     - **Conservative Single-Epoch Schedule:** **`1.0` epoch** (`~450–550` opt steps @ `GRAD_ACCUM=8`, cosine decay, `dense_lr=8e-5`, `lora_lr=1.5e-4`, RoPE jitter `[0, 65536]` on `50%` of windows).
     - **Checkpoint Selection Rule:** Pick the checkpoint maximizing geometric mean of `mean_len_d6` across `(val_chat, val_raw_greedy, val_long16k)` subject to **ZERO regression on `val_raw_greedy`** vs step-0 baseline!
3. **Atomic Quantized Export, Immediate Cleanup & Controlled 4-Suite Live A/B:**
   - Merge LoRA into exact FP32 dequantized base weights (`dequant_gguf_tensor`), quantize to `IQ4_NL`/`Q8_0` via `libggml-base.so`, export atomically to `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ4_NL-exps-Fused-DistillS4.gguf` (`1,457.48 MiB`).
   - Verify quantized held-out val parity across all 3 val splits (`native` and `+16384`) -> save to **`handoff_v/results/v2_1_distill_s4_train.json`**.
   - **Immediately `rm -rf /var/tmp/v2_work`** and verify `df -h /` shows `>= 70 GiB` free!
   - Run controlled 4-suite live A/B (`baseline` vs `DistillS1` vs `DistillS2` vs `DistillS3` vs `DistillS4` -> **`handoff_v/results/v2_1_distill_s4_ab.json`**).
   - **Strict Promotion Gate:** Promote `DistillS4` to default ONLY if it clears **`>= +3%` net `t/s` across `eval_prod_suite`, `raw_greedy`, `raw_t06`, and `53K` repo-edit with ZERO regressions (`>= 0.0%` on every suite!)**; otherwise expose cleanly as opt-in `MTP_DISTILL=s4` in `scripts/launch_strata_disiri.sh` and keep `IQ4_NL-exps-Fused` (`MTP_DISTILL=0`) default.

### V2.2 — `DFlash` Pretrained/Cloud Importer & Hybrid N-Gram + DFlash Wiring
- Do **NOT** burn DISIRI GPU hours retraining scratch-init DFlash on `< 2M` tokens.
- Instead, ship two high-leverage, zero-risk enablers so any future pretrained/cloud-trained `Qwen4Exp`/`Qwen3.8` DFlash checkpoint works out-of-the-box at maximum speed:
  1. **`tools/export_dflash_gguf.py`:** Clean, self-contained converter/quantizer taking any PyTorch/safetensors `Qwen4ExpDFlash` checkpoint -> `dflash-*-Q8_0.gguf` (via `libggml-base.so` `ggml_quantize_chunk`, supporting `n_layer=4..8`, `block_size=8..16`, `target_layers`, SWA metadata) with built-in shape/schema validation.
  2. **Hybrid N-Gram Front-End on `draft-dflash` (Optional Engine Patch if clean & `0` overhead):** Check `common/speculative.cpp` to see if `LLAMA_MTP_HYBRID_NGRAM=1` (`hybrid_flat_table`) can cleanly short-circuit `draft-dflash` on exact prompt/edit matches (giving `120+ t/s` on repeated code edits even with DFlash active!) with `0` HIP-Graph fails and `0` impact on `draft-mtp`. Verify via `bench_v.sh` and revert if noisy/complex.

---

## Step V3 — Full 6-Profile Hardened Matrix, Deployment, Patch Sync, Full Verification, Report & Push

1. **Full 6-Profile Hardened Matrix (`handoff_s/run_s3_matrix.py` via `S3_MATRIX_OUT=handoff_v/results/v3_6profile_matrix.json S3_MATRIX_LOG_DIR=/var/tmp/v3_logs` — NEVER overwrite `s3` or `u3` matrices!):**
   - Validate all 7 runs (`speed-64k`, `speed-64k s1`, `ctx-160k`, `ctx-256k`, `dual-2x64k`, `quad-4x32k`, `dual-2x128k`) with `GGML_CUDA_GRAPH_DEBUG=1`.
   - Strict ceilings: Peak VRAM `< 32,300 MiB`, Host RSS `<= 37.0 GiB`, `0.0 MiB` swap delta, `0` HIP-Graph failures, all quality booleans PASS (`6/6` prod, `145K` needle, `233K` needle, `98K` key). Delete `/var/tmp/v3_logs` immediately after.
2. **Deployment & Authenticated `systemd --user` Smoke Test:**
   - Update `scripts/launch_strata_disiri.sh` (add `MTP_DISTILL=s4` + any verified Track V profile updates), `scripts/strata-disiri-llama.service`, copy to `/home/asens/.config/systemd/user/strata-disiri-llama.service`, update `scripts/switch_disiri_model.sh`, `systemctl --user daemon-reload`.
   - Start `strata-disiri-llama.service`, run authenticated `POST /v1/chat/completions` (`TRACK_V_SMOKE_OK`, **NEVER print `/home/asens/.config/disiri-llama/api.key`!**), confirm VRAM `< 32,300 MiB` & RSS `<= 37.0 GiB`, then stop cleanly (`inactive`).
3. **Patch Sync & Engine Tag (if any `llama.cpp` commits landed):**
   - Tag `llama.cpp` `strata-disiri` HEAD as `strata-disiri-track-v`.
   - Run `./scripts/sync_patches.sh` and update patch count in `scripts/setup_llama_cpp.sh`.
4. **All 4 Verification Gates:**
   - Offline audit + C++ sampler gate: `python3 /home/asens/Projects/astra_qwen3.8_flash/handoff_tuv/run_offline.py gate --repo /home/asens/Projects/STRATA --engine /home/asens/Projects/STRATA/llama.cpp`
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-moe-cache-ops` (`14/14` PASS)
   - `HIP_VISIBLE_DEVICES=0 ./build-hip/bin/test-backend-ops` (`CPU`: `MUL_MAT_ID`, `ARGMAX`; `ROCm0`: `TOP_K`, `MUL_MAT`, `MUL_MAT_ID`, `SSM_CONV`, `GET_ROWS`, `ROPE`, `ARGMAX`, `FLASH_ATTN_EXT`)
   - **Full 3-gate bit-exact `./tools/verify_strata_disiri.sh`** (exact golden SHAs across Gates 1, 2, 3).
5. **Documentation, Hygiene & Push:**
   - Write `/home/asens/Projects/STRATA/handoff_v/results/FINAL_REPORT_V.md`, update `handoff_v/state_v.json` and `README.md`.
   - Verify: `0` running `llama-*` processes, both systemd services `inactive`, `>= 25 GiB` free on `/`, `/var/tmp/v2_work` and all raw CSVs/logs deleted, zero secrets or `.gguf`/`.imatrix`/`.bin`/`.csv`/`.pt`/`.server.log` staged in `git diff --cached`.
   - Commit on `main`, create annotated tag `track-v-engine-polish-distill-s4`, and run `git push origin main --follow-tags`.

---

## Non-Negotiable Safety & Hygiene Rules

1. **GPU Exclusivity:** Always `--device ROCm0` / `HIP_VISIBLE_DEVICES=0`; never touch `ROCm1`.
2. **Services & Process Safety:** Never modify, disable, or start `disiri-llama-server.service`. Leave both services `inactive` and `0` `llama-*` processes running when done. Never use `pkill -f` or `pkill -x llama-server`.
3. **Immutability:** Never modify or delete `DB33-Blend50-Fused`, `IQ3_S`, or existing `base`/`R1`/`S1`/`S2`/`S3`/`Q8`/`DFlash` draft GGUFs. Never modify `.venv` (keep PyTorch strictly in `/var/tmp/v2_work/venv` and delete `/var/tmp/v2_work` after validation).
4. **Disk & Memory Ceilings:** Keep `>= 25 GiB` free on `/` at all times (never write shards/venv to `/tmp`, which is 30G RAM-backed `tmpfs`!). Continuous peak VRAM `< 32,300 MiB`, Host RSS `<= 37.0 GiB`, `0.0 MiB` swap growth, `0` HIP-Graph failures.
5. **Secrets & Repo Hygiene:** Never print or commit `/home/asens/.config/disiri-llama/api.key`. Never commit `.gguf`, `.imatrix`, `.bin`, `.csv`, `.pt`, or raw `.server.log` files.
6. **Zero-Regression Discipline:** Keep only verified wins that preserve `0.0000` target KLD and 100% bit-exact Gate 1–3 golden SHAs; cleanly revert any negative or flat experiment.
