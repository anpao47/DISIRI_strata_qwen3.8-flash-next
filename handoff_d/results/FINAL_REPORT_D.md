# STRATA-DISIRI Track D Final Report: 125B Mixed-Precision Productionization, Domain Calibration & Release Sign-Off

**Date:** 2026-12-09  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read)  
**Engine:** `llama.cpp` branch `strata-disiri` HEAD `e3531f3` (tag `strata-disiri-track-c`, zero C++ regressions)  
**Production Model:** `/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB35-Fused-00001-of-00002.gguf` (`35% UD-IQ4_XS` hot VRAM + `65% GSQ-RCO-IQ3_S` cold `ROCm_Host`, `-74.9%` KLD vs `IQ3_S`) + `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`  
**Production Service:** `strata-disiri-llama.service` (`http://127.0.0.1:8080`, authenticated via `/home/asens/.config/disiri-llama/api.key`, `Conflicts=disiri-llama-server.service`; legacy `disiri-llama-server.service` untouched)

---

## Executive Summary

Track D transitioned DISIRI's flagship **125B Mixed-Precision Fused Dual-Band** stack (Option 5A) from synthetic 16K benchmarks to full daily production readiness across five sequential milestones (`D0 -> D1 -> D2 -> D3 -> D4 -> D5`):

1. **D0 (Full 3-Gate Regression Sign-Off):** Passed all 3 gates (`Control D n=3`, `Control P n=3`, `Option 5A Dual-Band n=3`) with **100% bit-for-bit greedy SHA-256 parity**, `570/570` 3-slot zero-copy prefill, and `32.58 GiB` Host RSS. Fixed a Track C script mismatch in `tools/verify_strata_disiri.sh` where Gates 1–2 ran `--draft-max 3` while asserting legacy `n_max=4` hashes.
2. **D1 (Long-Context & Concurrency Sizing):** Mapped the full `16K -> 32K -> 40K -> 48K -> 64K -> 128K` and `--parallel 1 / 2` VRAM/throughput envelope. Selected **`CTX=40960`, `PARALLEL=1`, `KV_TYPE=q8_0`** as the **production default winner**: 2.5× larger context than Track C while preserving **3-slot zero-copy prefetch** (`2,090/2,090` ZC), **Peak VRAM `32,230.5 MiB` (`< 32,300 MiB` headroom ceiling)**, **Host RSS `32.75 GiB` (`<= 37.0 GiB`)**, **`1,508.5 t/s`** 7.7K prefill (`1,335.4 t/s` @ 31.1K), **`74.96 t/s`** 962 decode (`63.68 t/s` @ 31.1K), and full `q8_0` KV parity. Also verified **`32K p=2 q8_0`** (`16K/slot × 2`, 3-slot ZC, `32,189 MiB` VRAM) as a drop-in 2-slot concurrent profile.
3. **D2 (Coding & Agentic EPF1 Audit — Zero Download):** Captured `5.81M` real coding/agentic decode expert activations (9 train / 3 held-out eval) and exported `profiles/qwen38_125b_coding_agentic.epf1`.
   - **Empirical Hybrid Verdict:** **Pure C3 (`HYBRID_CACHE_MIB=0`) beats C4 Hybrid (`1024 / 1536 MiB`)** by `+1.8 to +2.0 t/s` on held-out coding/agentic decode (`61.35` vs `59.34 / 59.59 t/s`), because C4 adds `~500 µs/layer` `dtoh+sync` overhead (`~17 s` total) and steals VRAM from prefetch slots. Production locks **`HYBRID_CACHE_MIB=0`**.
   - **Domain Shift Finding (`>= 3.0 pp` Gate Cleared):** On held-out coding/agentic decode at `K=179/512 (35%)`, `coding_agentic.epf1` hits **`86.03%`** vs **`74.61%`** for baked `merged8k.epf1` (**`+11.42 pp`**, cutting cold expert misses by `45%`). Per strict guardrail #5, no automatic model download was performed; an optional user-approved future re-pack recommendation is detailed in Section 3.
4. **D3 (Real-Workload OpenAI API Verification):** Passed **6/6** tasks (Python coding, HIP debugging, quantitative math, strict JSON, OpenAI tool calling, and 3-turn KV prefix reuse) with `0` loops, `0` unclosed `<think>` leaks, `61.84 t/s` avg real-task decode, **`67.45%` weighted MTP acceptance**, `-42.4%` Turn-3 prompt latency via context checkpoint restore (`851` cached tokens), `32.77 GiB` RSS, `32,073.5 MiB` VRAM, and `-8 KiB` swap delta. Surfaced and resolved two critical production settings: `--reasoning-budget 512` (prevents thinking exhaustion on `max_tokens=768` requests) and a 1-shot `~280`-token startup warmup (locks in **3-slot zero-copy** before short-prompt HIP graph capture consumes `~519 MiB`).
5. **D4 & D5 (Production `systemd --user` Unit, Switcher & Release):** Installed `strata-disiri-llama.service` (coexisting safely via `Conflicts=disiri-llama-server.service`), added `scripts/warmup_strata_disiri.sh` and `scripts/switch_disiri_model.sh`, passed live authenticated smoke tests (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `3 slots ... zerocopy = on` verified directly in `journalctl`, `VmRSS = 32.60–32.62 GiB`), left the service cleanly stopped with zero lingering GPU/RAM consumers, passed final `verify_strata_disiri.sh --quick`, and tagged `track-d-prod`.

---

## 1. Step D0 — Full 3-Gate Regression Sign-Off (`HEAD=e3531f3`)

| Gate | Mode / Config | 962 Prefill | 7,722 Prefill | 962 Decode | 7,722 Decode | Host RSS | Peak VRAM | Zero-Copy | Greedy SHA-256 (962 / 7722) | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |
| **Gate 1/3** | `reg_control_d_n3` (`22272 MiB`, `n=3`) | 726.64 t/s | 1,071.84 t/s | 69.35 t/s | 76.60 t/s | 33.88 GiB | 32,523.9 MiB | n/a (1-slot) | `8d317a45e9a3dc94` / `ee74d132da05bfc0` | **PASS** |
| **Gate 2/3** | `reg_control_p_n3` (`21504 MiB`, `n=3`) | 864.42 t/s | 1,298.61 t/s | 69.01 t/s | 71.81 t/s | 35.15 GiB | 32,466.3 MiB | 0 (2-slot) | `4c7b066d18d2bcac` / `f89727d27fbd9e72` | **PASS** |
| **Gate 3/3** | `reg_db35_5a_rocm_host_n3` (Option 5A, `n=3`) | **1,267.51 t/s** | **1,510.24 t/s** | **74.94 t/s** | **71.59 t/s** | **32.58 GiB** | **31,770.9 MiB** | **570 / 570** | `c6b1c79e3a24c62b` / `dbfb7e28c1f4b578` | **PASS** |

> **Fix Note:** In Track C, `tools/verify_strata_disiri.sh` was authored with `--draft-max 3` for Gates 1–2 while accidentally retaining the `n_max=4` SHA-256 constants (`e93e061b8b56d038` / `600bbd9ab9c32aec`). Cross-checking Track C's own archived `c0_mtp_d_n3_p00`, `c4_final_verify_d_n3`, and `c0_mtp_p_n3_p00` logs confirmed exact deterministic parity for `n_max=3` (`8d317a45e9a3dc94`/`ee74d132da05bfc0` and `4c7b066d18d2bcac`/`f89727d27fbd9e72`), and `verify_strata_disiri.sh` was updated accordingly.

---

## 2. Step D1 — Long-Context (`32K–128K`) & Concurrency (`--parallel 1 / 2`) Sizing Sweep

Option 5A (`ROCm0` model `24,080 MiB` + MTP `2,647 MiB` = `26,727 MiB` fixed weights; `-b 2048 -ub 2048`, `n_max=3`, `--load-mode none -lzm on`).  
3-slot zero-copy prefetch requires `free_vram >= 3 × 552.83 + 768 = 2,426.5 MiB` at initialization.

| Label | Ctx (Per Slot) | `p` | KV | Prefetch | Free VRAM (Init) | Peak VRAM (`<32,300`) | Host RSS (`<=37G`) | 962 pp | 7.7K pp (`>=1450`) | Long pp | 962 tg (`>=70`) | 7.7K tg | Long tg | Verdict |
| :--- | :--- | :-: | :-: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `baseline_16k` | 16K (16K) | 1 | `q8_0` | **3-slot ZC** | 3,090 MiB | **31,771 MiB** | 32.58 GiB | 1,267.5 | 1,510.2 | — | 74.94 | 71.59 | — | Baseline |
| `d1_ctx32k_p1_q8` | 32K (32K) | 1 | `q8_0` | **3-slot ZC** | 2,780 MiB | **32,083 MiB** | 32.71 GiB | 1,265.2 | 1,508.8 | 1,335.1 (31K) | 74.85 | 71.60 | 63.62 | PASS |
| **`d1_ctx40k_p1_q8`** | **40K (40K)** | **1** | **`q8_0`** | **3-slot ZC** | **2,630 MiB** | **32,231 MiB** | **32.75 GiB** | **1,266.1** | **1,508.5** | **1,335.4 (31K)** | **74.96** | **71.58** | **63.68** | **WINNER** |
| `d1_ctx48k_p1_q8` | 48K (48K) | 1 | `q8_0` | **3-slot ZC** | 2,470 MiB | 32,391 MiB | 32.79 GiB | 1,267.3 | 1,514.1 | 1,261.0 (47K) | 74.97 | 71.67 | 64.31 | VRAM +91 |
| `d1_ctx64k_p1_q8` | 64K (64K) | 1 | `q8_0` | 2-slot ZC | 2,156 MiB | 32,173 MiB | 32.87 GiB | 1,080.7 | 1,344.7 | 1,177.6 (47K) | 74.87 | 71.49 | 64.16 | 2-slot (-11% pp) |
| `d1_ctx64k_p1_q4` | 64K (64K) | 1 | `q4_0` | **3-slot ZC** | 2,569 MiB | 32,341 MiB | 32.89 GiB | 1,267.5 | 1,513.7 | 1,261.0 (47K) | 71.72 | 66.79 | 62.15 | VRAM +41; -4.8 tg |
| `d1_ctx128k_p1_q8` | 128K (128K) | 1 | `q8_0` | 1-slot off | 520 MiB | **OOM** | — | — | — | — | — | — | — | OOM |
| `d1_ctx128k_p1_q4` | 128K (128K) | 1 | `q4_0` | 1-slot off | 1,413 MiB | 32,389 MiB | 33.21 GiB | 948.2 | 1,317.3 | 1,137.4 (47K) | 72.08 | 66.73 | 62.13 | 1-slot; VRAM +89 |
| **`d1_ctx32k_p2_q8`** | **32K (16K×2)** | **2** | **`q8_0`** | **3-slot ZC** | **2,672 MiB** | **32,189 MiB** | **32.73 GiB** | **1,273.3** | **1,511.1** | — | **76.03** | **69.54** | — | **PASS (2-slot alt)** |
| `d1_ctx64k_p2_q8` | 64K (32K×2) | 2 | `q8_0` | 2-slot ZC | 2,062 MiB | 32,245 MiB | 32.99 GiB | 1,084.4 | 1,418.7 | 1,259.4 (31K) | 75.86 | 69.56 | 63.28 | 2-slot |
| `d1_ctx64k_p2_q4` | 64K (32K×2) | 2 | `q4_0` | **3-slot ZC** | 2,475 MiB | 32,502 MiB | 33.00 GiB | 1,269.2 | 1,513.4 | 1,338.6 (31K) | 72.18 | 65.82 | 66.71 | VRAM +202 |

### Key D1 Findings
- **Why `q8_0` beats `q4_0` KV:** While `q4_0` cuts main-model KV by `480 MiB` at 64K (restoring 3-slot ZC), it drops MTP draft acceptance by `-5 to -7 pp` (`70.7%/69.3% -> 65.7%/62.5%`), reducing decode throughput by `-3.2 to -4.8 t/s`, and still exceeds `32,300 MiB` peak VRAM once the 3rd prefetch slot (`553 MiB`) allocates. `q8_0` preserves exact greedy parity and peak decode speed.
- **Hybrid Recurrent KV Behavior:** Because `Qwen3.8-Flash-Next` uses hybrid linear-attention/SWA layers, `llama.cpp` automatically forces `kv_unified = false` and splits `n_ctx_slot = n_ctx / parallel` even without `--no-kv-unified`.
- **Production Winner (`40K p=1 q8_0`):** Maximizes single-session coding/agentic context (`40,960` tokens) while passing every VRAM (`32,231 < 32,300 MiB`), RSS (`32.75 <= 37.0 GiB`), 3-slot zero-copy, and throughput gate. Users requiring 2 simultaneous clients can override `CTX=32768 PARALLEL=2 NO_KV_UNIFIED=1` (`16K/slot × 2`, `32,189 MiB` VRAM, 3-slot ZC).

---

## 3. Step D2 — Coding & Agentic EPF1 Audit, Calibration & Hybrid Check (Zero Download)

Captured `MCT1` decode traces on local `IQ3_S` across 12 coding/agentic prompts (9 training prompts: Rust SPSC, HIP wave32 softmax, Python asyncio DAG, asyncio deadlock debug, hardened systemd/bash, JSON tool-call planning, PostgreSQL tuning, PCIe roofline math, Go security review -> `4,360,790` activations; 3 held-out eval prompts: HIP `hipStreamCallback` UAF debug, DevOps CI JSON tool-call loop, LRU-K Python + bash harness -> `1,450,070` activations). Exported `profiles/qwen38_125b_coding_agentic.epf1` and deleted all temporary `.mct1` traces.

### 3.1 Held-Out Coding & Agentic Decode Static Hit Rate

| Profile | Per-Layer `K=179/512` (35%, Option 5A) | Global `35%` | Per-Layer `K=230/512` (45%) | Global `45%` | Delta vs Baked (`35%` per-layer) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `qwen38_125b_merged8k.epf1` *(baked in Option 5A)* | 74.613% | 74.845% | 83.150% | 83.988% | baseline |
| **`qwen38_125b_coding_agentic.epf1` *(domain-matched)*** | **86.028%** | **86.511%** | **92.000%** | **92.522%** | **`+11.415 pp`** |
| `50/50 Blend` *(merged8k + coding_agentic)* | 83.426% | 84.035% | 90.331% | 90.829% | `+8.813 pp` |
| Oracle upper bound *(eval split)* | 90.250% | 91.003% | 95.180% | 95.770% | `+15.637 pp` |

- **Top-35% Per-Layer Expert Overlap (`merged8k` vs `coding_agentic`):** **`72.64%`** (`27.36%` of hot VRAM slots differ between general ChatML and coding/agentic traffic).

### 3.2 Option 5A Pure C3 vs C4 Hybrid on Held-Out Coding/Agentic Prompts (`CTX=40960`, `p=1`, `q8_0`)

| Mode | `HYBRID_CACHE_MIB` | Avg Prompt t/s | Avg Decode t/s | MTP Accept | Cold-Cache Hit% (`dtoh+sync`) | Peak RSS | Peak VRAM | Verdict |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :---: |
| **Pure C3 (`d2_opt5a_c3_pure`)** | **0 MiB** | 184.98 t/s | **61.35 t/s** | **55.25%** | n/a (**0 µs** sync) | **32.70 GiB** | **30,303 MiB** | **WINNER** |
| C4 Hybrid (`d2_opt5a_c4_h1024`) | 1,024 MiB | 188.23 t/s | 59.34 t/s (`-2.01`) | 50.37% | 32.72% (`486.5 µs/call`, 16.6s) | 32.78 GiB | 31,284 MiB | Slower |
| C4 Hybrid (`d2_opt5a_c4_h1536`) | 1,536 MiB | 189.41 t/s | 59.59 t/s (`-1.76`) | 49.74% | 41.51% (`500.5 µs/call`, 17.2s) | 32.79 GiB | 31,731 MiB | Slower |

- **Production Verdict:** Lock **`HYBRID_CACHE_MIB=0`**. Even with off-domain coding traffic (`74.6%` static hot hit rate), Pure C3's zero-sync Ryzen 9950X AVX-512 cold execution beats dynamic VRAM cold caching by **`+1.8 to +2.0 t/s`**, keeps VRAM `1.4 GiB` lower, and preserves 3-slot zero-copy prefill.
- **Bonus Stability Finding:** Under 9 diverse coding prompts, dynamic-cache `IQ3_S` RSS climbed from `32.1 -> 44.9 GiB` via mmap page-faulting, whereas Option 5A (`--load-mode none -lzm on`) held rock-solid flat at **`32.60 -> 32.70 GiB`** (`+0.10 GiB` total variance).

### 3.3 Optional User-Approved Future Re-Pack Recommendation (Gate Cleared: `+11.42 pp >= 3.0 pp`)

Because `qwen38_125b_coding_agentic.epf1` beats `merged8k.epf1` by **`+11.42 pp`** (`86.03%` vs `74.61%`, reducing cold expert misses on coding/agentic decode by **`45%`** from `25.4% -> 14.0%`), an optional future re-pack of Option 5A using a **50/50 blend (`83.43%` coding hit rate)** or **`qwen38_125b_coding_agentic.epf1` (`86.03%`)** is projected to:
- Lift real coding/agentic decode speed from **`~61.4 t/s` -> `~67–71 t/s`** (`+6 to +10 t/s`), and
- Further reduce coding/agentic KLD by routing `83–86%` (up from `74.6%`) of coding activations through `UD-IQ4_XS`.

> **Guardrail Compliance:** Per Track D Guardrail #5, **no model download was triggered**. If the user approves temporarily downloading the `60.42 GiB` `UD-IQ4_XS` shards on a future pass, `tools/pack_dual_band.py --fuse-gate-up` can re-pack Option 5A directly with `profiles/qwen38_125b_coding_agentic.epf1` (already saved in git) or a blended profile.

---

## 4. Step D3 — Real-Workload End-to-End API Verification (`eval_prod_suite.py`)

Configuration: Option 5A, `CTX=40960`, `PARALLEL=1`, `KV_TYPE=q8_0`, `HYBRID_CACHE_MIB=0`, `DRAFT_MAX=3`, `--jinja --reasoning-format deepseek --reasoning-budget 512 --slot-prompt-similarity 0.50 --cache-ram 0 --ctx-checkpoints 2`, with 1-shot `~280`-token startup warmup.

| Task | Result | `reasoning_content` | `<think>` Leak | Prompt (`cache_n`) | Decode t/s | MTP Accept (Mean Len) | Detail |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| `1_python_coding` | **PASS** | Yes | No | 79 (`42`) | 62.88 t/s | 80.5% (3.42) | `exec()` verified `[(1,7),(10,12)]` |
| `2_hip_debugging` | **PASS** | Yes | No | 91 (`42`) | 59.81 t/s | 54.0% (2.62) | 1,031-char MMQ padding root cause + fix |
| `3_math_reasoning` | **PASS** | Yes | No | 104 (`42`) | 60.62 t/s | 86.3% (3.59) | Exact `FINAL: 21480` |
| `4_strict_json` | **PASS** | Yes | No | 75 (`42`) | 64.14 t/s | 83.8% (3.51) | Strict JSON parsed cleanly |
| `5_tool_calling` | **PASS** | Yes | No | 364 (`0`) | 63.28 t/s | 77.1% (3.31) | `get_gpu_metrics({"host":"DISIRI","metrics":["vram","temp"]})` |
| `6_multiturn_kv_reuse` | **PASS** | Yes | No | 41 (`851`) | 60.30 t/s | 79.2% (3.38) | Recalled `STRATA-9700-OMEGA` + `8096` |

- **Overall:** **6/6 PASS**, avg real-task decode **`61.84 t/s`**, weighted MTP acceptance **`67.45%`** (`1,287 / 1,908`), **3-slot zero-copy (`285/285` ZC, `free_vram = 2,459 MiB`)**, post-suite `VmRSS = 32.77 GiB`, `VRAM = 32,073.5 MiB`, `SwapDelta = -8 KiB` (zero swap growth).
- **Multi-Turn Checkpoint Reuse:** Turn 1 (`812` tok) `966.58 ms` -> Turn 2 (`808` cached, `47` new) `584.96 ms` (`-39.5%`) -> Turn 3 (`851` cached, `41` new) `557.05 ms` (`-42.4%`).
- **Two Production Bugs Caught & Fixed During D3:**
  1. Without `--reasoning-budget`, Task 2 (`max_tokens=768`) spent all 768 tokens inside `<think>` leaving `content=""`. Setting **`--reasoning-budget 512`** fixed Task 2 cleanly (`1,031` chars) while preserving deep reasoning on all 6 tasks.
  2. When short prompts (`< 200` tokens) run before the first large prefill, HIP graph capture allocates `~519 MiB` VRAM first, causing lazy prefetch init to fall back from 3 slots to 2 slots (`2,111 MiB < 2,426.5 MiB`). Adding `scripts/warmup_strata_disiri.sh` (`ExecStartPost`, 1-shot `~385`-token warmup, `max_tokens=4`) guarantees **3-slot zero-copy** on every boot.

---

## 5. Step D4 — Production `systemd --user` Service & Operational Guide

### Delivered Files
- `scripts/strata-disiri-llama.service` (installed at `/home/asens/.config/systemd/user/strata-disiri-llama.service`)
- `scripts/launch_strata_disiri.sh` (updated with Track D defaults and env flags)
- `scripts/warmup_strata_disiri.sh` (`ExecStartPost` secret-safe 3-slot zero-copy warmup)
- `scripts/switch_disiri_model.sh` (safe `125b | 35b | status` CLI switcher)

### Live Authenticated Smoke Test Results
- **Legacy Service Verified Untouched:** `disiri-llama-server.service` remained `inactive` throughout Track D (`Conflicts=disiri-llama-server.service` guarantees mutual exclusion on port `8080` / GPU VRAM).
- **Startup + Warmup:** `strata-disiri-llama.service` loaded in ~35s, locked in **`3 slots x 552.83 MiB ... zerocopy = on, free_vram = 2459.0 MiB`** (confirmed directly in `journalctl --user -u strata-disiri-llama.service`), and completed warmup (`prompt_n=385, 199.7 t/s`).
- **Authenticated API Checks (using `/home/asens/.config/disiri-llama/api.key`):**
  - `GET /health` -> `{"status": "ok"}`
  - `GET /v1/models` -> `["Qwen3.8-Flash-Next-125B-DualBand-UD-IQ4XS-IQ3S"]`
  - `POST /v1/chat/completions` (`17 * 23`) -> `'391'`, `has_reasoning=True`, `61.79 t/s` (`92.3%` MTP acceptance)
- **Memory Footprint:** `VmRSS = 32.60–32.62 GiB` (`<= 37.0 GiB`), `VRAM = 31,982.9 / 32,624.0 MiB` (`< 32,300 MiB`), zero swap growth.
- **Clean Handoff State:** `strata-disiri-llama.service` was stopped after verification (zero lingering `llama-*` processes; GPU VRAM idle at `58 MiB`).

### Daily Operations Quick Reference
```bash
# Start the 125B Mixed-Precision Dual-Band production service (port 8080, authenticated)
systemctl --user start strata-disiri-llama.service
# or via the switcher (automatically stops 35B if active and waits for /health == ok):
/home/asens/Projects/STRATA/scripts/switch_disiri_model.sh 125b

# Check service status, GPU VRAM, and Host RAM
/home/asens/Projects/STRATA/scripts/switch_disiri_model.sh status

# Inspect live logs / verify 3-slot zero-copy prefetch
journalctl --user -u strata-disiri-llama.service -f

# Switch back to legacy 35B Vulkan service when needed
/home/asens/Projects/STRATA/scripts/switch_disiri_model.sh 35b

# Stop 125B service cleanly
systemctl --user stop strata-disiri-llama.service
```

---

## 6. Post-Change Sanity Verification & Release State

- Final regression sanity check (`./tools/verify_strata_disiri.sh --quick`): **PASS** (exact greedy SHA-256 `c6b1c79e3a24c62b` / `dbfb7e28c1f4b578`, `570/570` zero-copy, `<= 37 GiB` RSS).
- Clean workspace audit: zero lingering `llama-*` processes, `disiri-llama-server.service` untouched, `>= 91 GiB` free on `/` (`>= 25 GiB` guardrail), zero secrets / `.mct1` / `.log` / `.gguf` tracked in git.
- Repository synced to `https://github.com/anpao47/DISIRI_strata_qwen3.8-flash-next` on `main` with annotated tag **`track-d-prod`**.
