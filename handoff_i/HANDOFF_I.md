# STRATA-DISIRI Track I Handoff: MTP Draft Quantization (`-1.2 GiB` VRAM & Faster Draft), `ROCm0` GPU Decode / HIP-Graph Audit & `2×64K` Multi-Agent Acceleration

**Date:** 2026-12-09  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512-VNNI/VBMI, dual-CCD 2×32 MiB L3) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `92 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` -> `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`, tag `track-h-cpu-ctx`, HEAD `d759274`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `0bdc3de`, tag `strata-disiri-track-h`, 15 commits over upstream `5e01c72` / `b13119`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_i/state_i.json`  
**Zero Downloads Required:** 100% local models & tools (`DB33-Blend50`, `MTP-shared-Q8_0`, `build-hip/bin/llama-quantize`, `.venv/bin/rocprofv3`).

---

## Executive Context & Three Connected Objectives

Track H (`d759274` / `0bdc3de`) solved the single-user CPU cold-band bottleneck: our bit-exact Zen 5 AVX-512BW/VNNI/VBMI + multi-column (`ny=2..4`) kernels brought CPU `cold_out` down to **`196 µs/layer` (`9.39 ms/step`)** — **already hidden** inside the GPU `hot_out + shexp` overlap window (`~210 µs/layer`) — lifting `DB33-Blend50` `1×64K` (`speed-64k`) to **`73.83 / 71.38 / 62.67 t/s`** synth, **`69.02–69.31 t/s`** on `eval_prod_suite.py` (6/6 PASS), and **`74.41 t/s`** on 3 held-out coding prompts, while proving `1×96K` (3-slot ZC), `1×128K` (2-slot ZC), and `2×64K` (`95.90 t/s` combined 2-slot decode, 2-slot ZC).

`GGML_SCHED_PROFILE=1` in Track H revealed the **exact remaining wall-time breakdown** of a `38.96 ms` MTP verify step on `speed-64k`:
- **GPU critical path (`Attention/DeltaNet + Router + hot_out/shexp`):** `~21.5 ms/step` (`~447 µs/layer`, **55%**)
- **CPU `cold_out` (16c 9950X):** `~9.4 ms/step` (`196 µs/layer`, hidden behind GPU overlap)
- **MTP draft (`3` draft steps on `MTP-shared-Q8_0`) + sampling:** `~7.3 ms/step` (**19%**)
- **HIP submit overhead:** `~0.56 ms/step` (**1.4%**)

Track I attacks **all three** remaining high-leverage opportunities:

1. **Part 1 — MTP Draft Expert Re-Quantization & Draft Graph Optimization (`I0 -> I1`):**
   - **Pre-audit discovery (100% verified on local GGUF):** `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (`2,647.04 MiB`, 32 tensors) spends **`2,550.00 MiB` (96.3%!)** on just **three** `Q8_0` MoE expert tensors (`blk.48.ffn_{gate,up,down}_exps.weight`, `850.00 MiB` each); all other 29 tensors (`attn_*`, `eh_proj`, `hc_*`, `shexp`, `indexer`, norms, router) total only **`97.04 MiB`**!
   - Re-quantizing **only** `blk.48.ffn_{gate,up,down}_exps.weight` (keeping all 29 dense/attention/HC/projection tensors untouched at `Q8_0`/`F32`/`BF16`) via `llama-quantize --allow-requantize --tensor-type`:
     - **`Q5_0` experts (`5.50 bpw`):** `2,647 → ~1,747 MiB` (**`-900 MiB` VRAM saved!**)
     - **`IQ4_NL` / `Q4_0` experts (`4.50 bpw`):** `2,647 → ~1,447 MiB` (**`-1,200 MiB` VRAM saved!!** Nearly **2× smaller GDDR6 reads** during every draft step!)
     - *(Note: `blk.48.ffn_down_exps.weight` has `ne[0] = 640`, which is divisible by `32` (`Q4_0`, `IQ4_NL`, `Q5_0`, `Q8_0`) and NOT `256` (`QK_K`), whereas `gate`/`up` have `ne[0] = 2560`, divisible by `256` (`IQ4_XS` / `Q4_K` / `Q5_K`)!)*
   - **Double payoff:**
     - **Speed:** Cutting draft expert bandwidth nearly in half targets **`-1.5 to -2.5 ms/step`** (`73.8 → ~77–79 t/s` single-user decode) if MTP acceptance remains within `<= 1%` of `Q8_0`.
     - **VRAM:** Reclaiming `~1,200 MiB` pushes **BOTH `1×128K` (`free_vram 2,278 → ~3,478 MiB`) AND `2×64K` (`free_vram 2,222 → ~3,422 MiB`) back into FULL 3-SLOT ZERO-COPY PREFILL (`> 2,466.3 MiB`)** with `~950–1,000 MiB` spare headroom — AND enables testing `1×160K` or `2×64K + static warm slice`!
   - Also audit the draft compute buffer mismatch warning (`ROCm0 compute buffer size of 103.0088 MiB, does not match expectation of 100.7579 MiB`) and `graph reallocs = 32..36` seen in Track H server logs.

2. **Part 2 — `ROCm0` GPU Decode Critical-Path & HIP Graph Audit (`I2`):**
   - Audit `GGML_CUDA_GRAPH_DEBUG=1` (`ggml/src/ggml-cuda/ggml-cuda.cu:3118-3625`) on both `DB33-Blend50` target decode (101 GPU splits/graph) and `MTP` draft decode:
     - Are HIP Graphs actually capturing and replaying on the 101 Dual-Band GPU splits, or resetting (`warmup reset`) / falling back because `n_tokens` oscillates (`1..4`), `graph reallocs` fire, or `[TAG_MUL_MAT_ID_CUDA_GRAPHS]` (`ggml_cuda_mul_mat_id_needs_sync`) triggers on any quant type (`IQ3_XXS`, `IQ4_XS`, `Q5_0`, `Q2_0`)?
     - Run `.venv/bin/rocprofv3` on a steady-state 256-token decode (`DB33-Blend50` `speed-64k`) to rank the exact top GPU kernels inside the `447 µs/layer` critical path (`DeltaNet` recurrence, `QSA` attention, `hot_out` `MMVQ`, `shexp`, `RMSNorm`, `RoPE`, copies/barriers).
   - Implement and benchmark the highest-ROI targeted GPU/HIP-Graph fix found by the audit (keep ONLY if it passes `test-backend-ops` / `test-moe-cache-ops` and delivers measurable `ms/step` decode reduction with exact parity / KLD `<= 0.001`).

3. **Part 3 — Multi-Agent `2×64K` Throughput Acceleration (`95.9 → 110+ t/s` Combined) (`I3`):**
   - Unlike `1×64K` (where CPU `cold_out` = `196 µs/layer` is already hidden), under **simultaneous 2-slot decode (`-np 2`, `n_tokens = 8`)**, CPU `cold_out` streams ~`2×` as many unique cold experts from DDR5 (`~370–400 µs/layer`) and **becomes the bottleneck again**!
   - With Part 1 reclaiming **`~1,200 MiB`** VRAM from MTP (`2×64K` `free_vram` jumps from `2,222 → ~3,422 MiB`, `956 MiB` above the `2,466.3 MiB` 3-slot ZC threshold!):
     1. Verify **`2×64K` regains full 3-slot ZC prefill** (`~1,480 t/s` prefill vs Track H's `1,340 t/s` 2-slot ZC).
     2. Sweep `LLAMA_DUAL_BAND_STATIC_WARM_MIB` (`0 / 512 / 768 / 896 MiB`) specifically under **simultaneous 2-slot 512-token decode** (`bench_dual_slot.py`) — testing whether moving `k_warm = 5..9` hottest cold experts onto GPU breaks the `-np 2` CPU DDR5 bottleneck while keeping 3-slot ZC and `< 32,300 MiB` peak VRAM!
     3. Also test **`1×128K` with 3-slot ZC** (and optionally **`1×160K`** if comfortably `< 32,300 MiB`).

---

## Exact Projected VRAM Budget with Re-Quantized MTP (`-1,200 MiB`)

Baseline `DB33-Blend50` + `MTP-shared-Q8_0` (`2,647.0 MiB`) vs `MTP-shared-IQ4_NL` / `Q4_0` experts (`~1,447.0 MiB`, **`-1,200 MiB`**):

| Profile (`DB33-Blend50`, `q8_0` target KV, `f16` draft KV, `ubd=256`) | Track H `free_vram` (`Q8_0` MTP) | Track H ZC Slots | Projected `free_vram` (`IQ4_NL/Q4_0` MTP) | Projected ZC Slots | Projected Peak VRAM (`< 32,300`) | Spare Headroom Above 3-Slot ZC |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: |
| **`speed-64k` (`1×64K`)** | `3,842 MiB` | 3-slot | **`~5,042 MiB`** | **3-slot ZC** | **`~29,795 MiB`** | **`+2,576 MiB`** |
| **`ctx-96k` (`1×96K`)** | `3,070 MiB` | 3-slot | **`~4,270 MiB`** | **3-slot ZC** | **`~30,580 MiB`** | **`+1,804 MiB`** |
| **`ctx-128k` (`1×128K`)** | `2,278 MiB` | 2-slot | **`~3,478 MiB`** | **3-slot ZC!!** | **`~31,440 MiB`** | **`+1,012 MiB`** |
| **`dual-2x64k` (`2×64K`)** | `2,222 MiB` | 2-slot | **`~3,422 MiB`** | **3-slot ZC!!** | **`~31,495 MiB`** | **`+956 MiB`** |
| **`dual-2x64k` + `warm=768 MiB`** | N/A | N/A | **`~2,672 MiB`** | **3-slot ZC!!** | **`~32,245 MiB`** | **`+206 MiB`** |

*(3-slot ZC threshold = `2,466.33 MiB`; 2-slot ZC threshold = `1,900.22 MiB`.)*

---

## Pre-Audited Files & Tooling Targets

1. **MTP Draft Model (`mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, `2,647.04 MiB`):**
   - `blk.48.ffn_gate_exps.weight`: `[2560, 640, 512]` `Q8_0` (`850.00 MiB`)
   - `blk.48.ffn_up_exps.weight`: `[2560, 640, 512]` `Q8_0` (`850.00 MiB`)
   - `blk.48.ffn_down_exps.weight`: `[640, 2560, 512]` `Q8_0` (`850.00 MiB`)
   - All other 29 tensors (`attn_q/k/v/output`, `nextn.eh_proj`, `hc_*`, `ffn_*_shexp`, `indexer.*`, norms, router): `97.04 MiB` total — **keep at original `Q8_0`/`F32`/`BF16` precision** so attention, routing, and residual projections stay 100% lossless!
   - Quantizer binary already built: `/home/asens/Projects/STRATA/build-hip/bin/llama-quantize`.
   - Write quantized MTP variants next to the existing MTP file under `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/` (keeping `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` untouched! Check `>= 25 GiB` disk free — each candidate is only `1.4–1.7 GiB`, remove losing candidates after I1).
2. **HIP Graphs & Draft Realloc Audit:**
   - `ggml/src/ggml-cuda/ggml-cuda.cu:3118-3625` (`GGML_CUDA_GRAPH_DEBUG`, `ggml_cuda_graph_check_compability`, `ggml_cuda_mul_mat_id_needs_sync`, `ggml_cuda_graph_update_required`, `ggml_cuda_graph_get_key`).
   - `src/llama-context.cpp:1221` (`compute buffer size of 103.0088 MiB, does not match expectation of 100.7579 MiB`) and `src/llama-context.cpp:5825` (`graph reallocs`).
   - Profiler binary: `/home/asens/Projects/STRATA/.venv/bin/rocprofv3`.
3. **2-Slot Concurrency + Static Warm Slice:**
   - `src/llama-model.cpp` (`init_dual_band_static_warm`) and `src/llama-graph.cpp:2606-2840` (`use_static_warm` in `build_moe_ffn`).
   - `handoff_h/bench_dual_slot.py` (supports `--park-tokens`, `--concurrent-tokens`, `--n-predict`, `--pid`, `--out`).

---

## Strict Guardrails

1. **GPU Exclusivity:** Use `--device ROCm0` exclusively.
2. **Untouched Legacy Service:** **NEVER** modify, stop, disable, or restart `disiri-llama-server.service` (`qwen4-opt18-rc1` Vulkan).
3. **Zero Lingering Processes:** Stop every temporary `llama-server` / `llama-perplexity` / `llama-bench` process between steps and before finishing; stop `strata-disiri-llama.service` after any smoke test.
4. **Production Ceilings:**
   - **Host RSS `<= 37.0 GiB`** (zero swap growth).
   - **Peak VRAM `< 32,300 MiB`** (explicitly record 3-slot vs 2-slot ZC).
   - **`>= 25 GiB` free on `/`** at all times (`92 GiB` free at start; delete rejected MTP quant test GGUFs before finishing).
5. **Zero Downloads:** Do **not** download any model files.
6. **Correctness & Determinism Gate:**
   - **Target output parity:** Changing MTP draft quantization MUST NOT alter greedy (`temp=0`) target outputs! Target verification is lossless speculative decoding, so `DB33-Blend50` MUST preserve **100% exact golden SHA-256 parity** (`96602c52ea0bdc2e` / `ed16f9891ef8a678` / `d383e6a4f092f2d0`) regardless of which MTP draft quant is used!
   - Any C++ engine change in I2/I3 MUST pass `test-backend-ops`, `test-moe-cache-ops` (14/14), and full 3-gate `verify_strata_disiri.sh` (`Q8_0` MTP golden SHAs intact).
7. **Git & Secret Hygiene:** Commit atomic C++ patches on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-i`, run `./scripts/sync_patches.sh`, verify zero secrets in `git diff --cached`, and push `main` + tag `track-i-mtp-gpu` to `origin`.

---

## Ordered Execution Plan (`I0 -> I1 -> I2 -> I3 -> I4 -> I5`)

### Step I0 — Host Sanity, Baseline Check & Quick `GGML_CUDA_GRAPH_DEBUG=1` Capture

1. Confirm clean host state (`pgrep -af 'llama-'`, both services inactive, `>= 90 GiB` free on `/`) and run `/home/asens/Projects/STRATA/tools/verify_strata_disiri.sh --quick`.
2. Run a 1-prompt diagnostic with `GGML_CUDA_GRAPH_DEBUG=1` on `DB33-Blend50` `1×64K` (`bench_i.sh --label i0_graph_diag --hip-graph-debug --prompts "512" --n-predict 256`) and inspect:
   - How many GPU splits successfully capture & replay HIP Graphs vs hit `disabling CUDA graphs` or `warmup reset`!
   - Why `graph reallocs = 32..36` occurs on every completion and why draft compute buffer grew `100.76 → 103.01 MiB`.

---

### Step I1 — Local MTP Draft Expert Re-Quantization Sweep (`Q8_0` vs `Q5_0` vs `IQ4_NL` vs `Q4_0` vs Mixed `IQ4_XS/IQ4_NL`)

1. Generate 3–4 local candidate MTP GGUFs from `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` using `/home/asens/Projects/STRATA/build-hip/bin/llama-quantize --allow-requantize` (keeping all 29 non-expert tensors at original `Q8_0`/`F32`/`BF16` via `--tensor-type`):
   - **Candidate A (`MTP-shared-Q5_0-exps`):** `--tensor-type "ffn_(gate|up|down)_exps=q5_0"` (`~1,747 MiB`, `-900 MiB`)
   - **Candidate B (`MTP-shared-IQ4_NL-exps`):** `--tensor-type "ffn_(gate|up|down)_exps=iq4_nl"` (`~1,447 MiB`, `-1,200 MiB`)
   - **Candidate C (`MTP-shared-Q4_0-exps`):** `--tensor-type "ffn_(gate|up|down)_exps=q4_0"` (`~1,447 MiB`, `-1,200 MiB`)
   - **Candidate D (`MTP-shared-IQ4_XS-IQ4_NL-exps`):** `--tensor-type "ffn_(gate|up)_exps=iq4_xs" --tensor-type "ffn_down_exps=iq4_nl"` (`~1,397 MiB`, `-1,250 MiB`)
   - *(Note: pass `Q8_0` as the base quant type to `llama-quantize` so all non-matching tensors remain untouched `Q8_0`/`F32`/`BF16`! Verify with a quick Python GGUF header inspection that only the 3 `ffn_*_exps.weight` tensors changed type!)*
   - *(Optional bonus test if `llama-quantize` doesn't fuse them: test fusing `blk.48.ffn_gate_exps` + `blk.48.ffn_up_exps` → `blk.48.ffn_gate_up_exps` via a tiny Python helper to save 1 `MUL_MAT_ID` launch per draft step!)*
2. Benchmark all candidates + `Q8_0` control on `DB33-Blend50` `1×64K` (`bench_i.sh --prompts "512 4096 24576"`):
   - Record **exact MTP acceptance rate** (`draft_accepted / draft_n`), **mean draft length**, **`ms / verify step`**, **decode t/s**, **Peak VRAM**, and **100% exact golden SHA-256 parity** (`96602c52ea0bdc2e` / `ed16f9891ef8a678` / `d383e6a4f092f2d0`)!
   - Also sweep `--draft-max 3` vs `4` on the fastest candidate (if draft latency drops `-2 to -3 ms/step`, `draft_max=4` may now beat `draft_max=3`!).
3. Select the winning MTP draft quant (maximizing decode t/s + VRAM reclamation while preserving exact SHA-256 parity and negligible acceptance loss) and remove losing test GGUF files to keep `/` clean.

---

### Step I2 — `ROCm0` GPU Decode Critical-Path & HIP-Graph Optimization

1. Using the I0 `GGML_CUDA_GRAPH_DEBUG=1` findings + a targeted `.venv/bin/rocprofv3 --kernel-trace` capture on steady-state `DB33-Blend50` decode (`speed-64k`), build an exact microsecond-per-layer GPU breakdown:
   - Total GPU kernel time vs inter-kernel launch gaps (`447 µs/layer` critical path)
   - Top 10 GPU kernels by cumulative decode time (`DeltaNet`, `QSA` FlashAttention, `hot_out` `MMVQ`, `shexp`, `RMSNorm`, `RoPE`, `get_rows`, `add`)
   - Whether HIP Graphs are active, disabled, or thrashing on target splits & draft splits
2. Fix the draft compute buffer mismatch (`100.76 → 103.01 MiB`) / `graph reallocs` if a clean root cause exists in `src/llama-context.cpp` / `ggml-cuda.cu`, and implement the top 1–2 highest-ROI GPU/HIP-Graph optimizations uncovered by `rocprofv3` (e.g., enabling/stabilizing HIP Graph capture across Dual-Band GPU splits, eliminating unnecessary graph reallocs, or optimizing the #1 `gfx1201` decode kernel).
3. Rebuild, verify `test-backend-ops` (`ROCm0` + `CPU`) and `test-moe-cache-ops` (14/14), and benchmark `bench_i.sh` (`1×64K`, `"512 4096 24576"`) to confirm net `ms/step` improvement with exact golden SHA-256 parity.

---

### Step I3 — Reclaimed-VRAM Long-Context (`1×128K` 3-Slot ZC) & `2×64K` Multi-Agent Acceleration

Using the winning I1 MTP draft quant + any kept I2 GPU optimization:

1. **`1×128K` with 3-Slot Zero-Copy Prefill (`-c 131072 -np 1`):**
   ```bash
   /home/asens/Projects/STRATA/handoff_i/bench_i.sh \
     --label i3_db33_1x128k_3slot --mtp "$WINNING_MTP" --ctx 131072 --parallel 1 \
     --prompts "512 4096 24576 65536"
   ```
   *(Verify **3-slot ZC** activates, Peak VRAM `< 32,300 MiB`, prefill jumps from `1,398 / 1,192 / 884` toward `1,480 / 1,245 / 950+ t/s`!)*
2. **`2×64K` with 3-Slot Zero-Copy Prefill (`-c 131072 -np 2 --no-kv-unified`):**
   ```bash
   /home/asens/Projects/STRATA/handoff_i/bench_i.sh \
     --label i3_db33_2x64k_3slot --mtp "$WINNING_MTP" --ctx 131072 --parallel 2 --no-kv-unified \
     --prompts "512 4096 24576"
   ```
3. **Simultaneous 2-Slot Static Warm VRAM Sweep (`bench_dual_slot.py` on `2×64K`):**
   - Run `handoff_h/bench_dual_slot.py` (`--park-tokens 40960 --concurrent-tokens 4096 --n-predict 512`) at:
     - `LLAMA_DUAL_BAND_STATIC_WARM_MIB=0` (3-slot ZC baseline)
     - `LLAMA_DUAL_BAND_STATIC_WARM_MIB=512` (3-slot ZC)
     - `LLAMA_DUAL_BAND_STATIC_WARM_MIB=768` (verify 3-slot ZC & `< 32,300 MiB` peak VRAM!)
   - Compare **combined simultaneous 2-slot decode t/s** (vs Track H's **`95.90 t/s`**), parked-session latency, MTP acceptance on both slots, Peak VRAM, Peak RSS, and SwapDelta!
   - *(Remember: only enable `LLAMA_DUAL_BAND_STATIC_WARM_MIB` inside `PROFILE=dual-2x64k` if it genuinely beats `warm=0` on combined 2-slot decode while staying `< 32,300 MiB` and preserving 3-slot ZC!)*

---

### Step I4 — Real-Workload Validation (`eval_prod_suite.py` + 3-Prompt Coding Eval)

1. Run `handoff_d/eval_prod_suite.py` (6/6 PASS) + exact `/completion` 3 held-out 640-token coding prompts (`eval_hip_uaf_debug`, `eval_agentic_ci_tools`, `eval_lruk_bash_bench`) on:
   - **`speed-64k`** (`1×64K`, winning MTP + I2)
   - **`dual-2x64k`** (`2×64K`, winning MTP + I2 + winning I3 warm setting)
2. **Promotion Decision Gates:**
   - Promote winning MTP quant (as default `MTP` in `launch_strata_disiri.sh` & `strata-disiri-llama.service`, keeping `MTP-shared-Q8_0` on disk as fallback) ONLY if it beats Track H (`73.83 / 71.38 / 62.67 t/s` synth, `69.02–69.31 t/s` prod 6/6, `74.41 t/s` coding) AND preserves 100% exact golden SHA-256 parity AND unlocks 3-slot ZC on `1×128K` and `2×64K` under `< 32,300 MiB` VRAM and `<= 37.0 GiB` RSS.

---

### Step I5 — Service Update, Patch Sync, Full Regression, Report & GitHub Push

1. Update `scripts/launch_strata_disiri.sh`, `scripts/strata-disiri-llama.service`, `/home/asens/.config/systemd/user/strata-disiri-llama.service` (`daemon-reload`), and `scripts/switch_disiri_model.sh` (add optional profile arg: `switch_disiri_model.sh 125b [speed-64k|ctx-96k|ctx-128k|dual-2x64k]`), run a live authenticated smoke test on `strata-disiri-llama.service`, and stop it cleanly.
2. If C++ patches were added in I2/I3: commit cleanly on `llama.cpp` branch `strata-disiri`, tag `strata-disiri-track-i`, run `/home/asens/Projects/STRATA/scripts/sync_patches.sh`, and update `scripts/setup_llama_cpp.sh` patch count.
3. Run `/home/asens/Projects/STRATA/tools/verify_strata_disiri.sh` (full 3-gate regression) and `HIP_VISIBLE_DEVICES=0 /home/asens/Projects/STRATA/build-hip/bin/test-moe-cache-ops` (14/14 PASS).
4. Write `/home/asens/Projects/STRATA/handoff_i/results/FINAL_REPORT_I.md`, update `handoff_i/state_i.json` and `README.md`.
5. Final audit: zero lingering `llama-*` processes, `disiri-llama-server.service` untouched (`inactive`), `strata-disiri-llama.service` inactive, `>= 25 GiB` free on `/` (losing test MTP GGUFs cleaned up), zero secrets in `git diff --cached`; commit on `main`, create annotated tag `track-i-mtp-gpu`, and push `git push origin main --follow-tags`.
