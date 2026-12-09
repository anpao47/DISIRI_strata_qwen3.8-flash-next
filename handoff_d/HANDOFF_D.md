# STRATA-DISIRI Track D Handoff: 125B Mixed-Precision Productionization, Domain Calibration & Release Sign-Off

**Date:** 2026-12-09  
**Host:** DISIRI — AMD Ryzen 9 9950X (16c/32t Zen 5 AVX-512) · AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB GDDR6, PCIe 5.0 x16) · 64 GiB DDR5-6000 EXPO I (`59.2 GiB` usable, `74.66 GB/s` read) · `92 GiB` free on `/`  
**Project Git Repo:** `/home/asens/Projects/STRATA` (`main` -> `git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`)  
**Engine Git Repo:** `/home/asens/Projects/STRATA/llama.cpp` (`strata-disiri` HEAD `e3531f3`, tag `strata-disiri-track-c`, 10 commits over upstream `218c576`; exported in `patches/llama.cpp/`)  
**State Snapshot:** `/home/asens/Projects/STRATA/handoff_d/state_d.json`

---

## Executive Context & Starting Baselines

Track C + Option 5A built and verified DISIRI's flagship **125B Mixed-Precision Fused Dual-Band** model:
- **Model File:** `/home/asens/Models/qwen3.8-flash-next-dualband-ud-iq4xs-iq3s/Qwen3.8-Flash-Next-UD-IQ4_XS-IQ3_S-DB35-Fused-00001-of-00002.gguf` (`54.30 GiB`, symlinked `-00002-of-00002.gguf` -> `26.82 GiB` `IQ4_NL` PLE)
- **Composition:** `35% UD-IQ4_XS` hot experts (`19.66 GiB`) + `4.17 GiB` dense trunk in `ROCm0` VRAM (`24,080 MiB`), `65% GSQ-RCO-IQ3_S` cold experts (`30.46 GiB`) in contiguous `ROCm_Host` (`hipHostMalloc`, `--load-mode none -lzm on`), lazy `mmap` PLE (`27,466 MiB` virtual / minimal RSS), `48/48` hot + `48/48` cold layers fused (`ffn_gate_up_exps[_cold]`).
- **MTP Draft:** `/home/asens/Models/qwen3.8-flash-next-iq3s/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (`--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.0`).
- **Verified Option 5A Baseline (`-c 16384`, `-b 2048 -ub 2048`, `-ctk q8_0 -ctv q8_0`, `--parallel 1`, `n_max=3`):**
  - **Quality (125B KLD vs full `UD-IQ4_XS` `PPL=5.5481`):** `PPL = 5.5178`, **`Mean KLD = 0.022655` (`-74.9%` vs `IQ3_S` `0.090165`)**, `Same top-1 = 94.22%`.
  - **Speed:** `1,267–1,273 t/s` (962 ctx) / **`1,509–1,518 t/s`** (7.7K ctx) prefill (`570/570` **3-slot zero-copy**, `3,090 MiB` free VRAM); **`74.67–75.00 t/s`** (962 ctx) / **`71.03–71.65 t/s`** (7.7K ctx) decode.
  - **Memory & Parity:** `32.58 GiB` Host RSS, `31,774 MiB` peak VRAM, exact greedy SHA-256 `c6b1c79e3a24c62b` / `dbfb7e28c1f4b578`.

### Goal of Track D
Transition the verified 125B Mixed-Precision stack from synthetic 16K benchmarks to **daily production readiness**, executing in strict optimal order:

`D0 (Full 3-Gate Sign-Off) -> D1 (Long-Context & Concurrency Sweep) -> D2 (Coding/Agentic EPF1 Audit & Calibration) -> D3 (Real-Workload API Suite) -> D4 (Production systemd Unit & Switcher) -> D5 (Final Report & GitHub Repo Sync)`

---

## Strict Guardrails

1. **GPU Exclusivity:** Use `--device ROCm0` exclusively.
2. **Untouched Legacy Service:** **NEVER** modify, stop, disable, or restart `disiri-llama-server.service` (`qwen4-opt18-rc1` Vulkan). Create the new service separately as `strata-disiri-llama.service`.
3. **Zero Lingering Processes:** Stop every temporary `llama-server` / `llama-perplexity` / `llama-bench` process before moving to the next step and before finishing.
4. **Memory & Disk Ceilings:** Maintain **Host RSS `<= 37.0 GiB`** (zero swap growth) and **`>= 25 GiB` free on `/`** at all times (`92 GiB` free at start).
5. **No Unapproved Large Downloads:** The `60.42 GiB` `UD-IQ4_XS` source shards were deleted after packing Option 5A. Do **not** re-download `UD-IQ4_XS` or any other multi-GB model without explicit user approval!
6. **Flag Compatibility Note:** Our `build-hip/bin/llama-server` supports `--alias`, `--api-key-file`, `--reasoning-format deepseek`, `--reasoning-budget`, `--slot-prompt-similarity`, `--cache-ram`, `--ctx-checkpoints`, `--no-kv-unified`, `--no-context-shift`, `--cache-reuse`, `--jinja`, and `--metrics`. It does **NOT** have `--spec-draft-longctx-pos` or `--spec-draft-longctx-n` (those were custom to the legacy Vulkan build).
7. **Keep GitHub Managed:** All durable script/config/doc/benchmark updates in `/home/asens/Projects/STRATA` must be committed cleanly to `main` and pushed to `origin/main` (`git@github.com:anpao47/DISIRI_strata_qwen3.8-flash-next.git`). If any `llama.cpp` C++ edits are made on `strata-disiri`, run `./scripts/sync_patches.sh` before committing.

---

## Ordered Execution Plan (`D0 -> D1 -> D2 -> D3 -> D4 -> D5`)

### Step D0 — Full 3-Gate Regression Sign-Off (Immutable Baseline)

**Why First:** Establishes a fresh full-suite green baseline across Dynamic Cache Control D, Control P, and Option 5A Mixed-Precision Dual-Band before touching any configs or tuning parameters.

**Command:**
```bash
/home/asens/Projects/STRATA/tools/verify_strata_disiri.sh
```

**Pass Gate:**
- All 3 gates print `[PASS]` and exit `0`:
  - `reg_control_d_n3`: exact SHA-256 `e93e061b8b56d038` / `e9ca984c07b3c09d`, `7.7K tg >= 70.0 t/s`, `RSS <= 37 GiB`
  - `reg_control_p_n3`: exact SHA-256 `600bbd9ab9c32aec` / `eba847c33e3c9101`, `7.7K pp >= 1,220 t/s`, `RSS <= 37 GiB`
  - `reg_db35_5a_rocm_host_n3`: exact SHA-256 `c6b1c79e3a24c62b` / `dbfb7e28c1f4b578`, `zc = 570`, `7.7K pp >= 1,440 t/s`, `962 tg >= 70.0 t/s`, `RSS <= 37 GiB`
- Record all 3 gate numbers in `handoff_d/state_d.json`.

---

### Step D1 — Long-Context (`32K / 64K / 128K`) & Concurrency (`--parallel 1 / 2`) Sizing Sweep

**Why Second:** Option 5A has `3,090 MiB` free VRAM at `-c 16384` (`q8_0` KV, `--parallel 1`). Determining the exact production KV budget first guarantees that D2, D3, and the `systemd` unit in D4 all run on the real production context & concurrency settings.

**Sweep Matrix (via `handoff_d/bench_d.sh`):**
Note: `Qwen3.8-Flash-Next` uses hybrid linear-attention / SWA layers, so KV cache grows much more slowly than dense transformers (`~255 MiB` at `16K` `q8_0`!). Verify exact KV buffer growth and whether **3-slot zero-copy prefill** (`3 × 552.8 MiB + 768 MiB margin = 2,426 MiB`) stays active at every tier!

1. **32K, `--parallel 1`, `q8_0` KV** (`--prompts "512 4096 16384"`):
   ```bash
   /home/asens/Projects/STRATA/handoff_d/bench_d.sh \
     --label d1_ctx32k_p1_q8 --ctx 32768 --parallel 1 --kv-type q8_0 --prompts "512 4096 16384"
   ```
2. **64K, `--parallel 1`, `q8_0` KV** (`--prompts "512 4096 24576"`):
   ```bash
   /home/asens/Projects/STRATA/handoff_d/bench_d.sh \
     --label d1_ctx64k_p1_q8 --ctx 65536 --parallel 1 --kv-type q8_0 --prompts "512 4096 24576"
   ```
3. **128K, `--parallel 1`, `q8_0` KV** (check if 3-slot zero-copy still fits; if 3-slot drops to 2-slot or OOMs, also test **`q4_0` KV**!):
   ```bash
   /home/asens/Projects/STRATA/handoff_d/bench_d.sh \
     --label d1_ctx128k_p1_q8 --ctx 131072 --parallel 1 --kv-type q8_0 --prompts "512 4096 24576"
   ```
   If `q8_0` loses 3-slot prefetch or nears VRAM ceiling, test:
   ```bash
   /home/asens/Projects/STRATA/handoff_d/bench_d.sh \
     --label d1_ctx128k_p1_q4 --ctx 131072 --parallel 1 --kv-type q4_0 --prompts "512 4096 24576"
   ```
4. **Concurrency (`--parallel 2`) at Best Context (`64K` or `128K` total, `--no-kv-unified` vs unified, `--cache-ram 0`, `--ctx-checkpoints 2`, `--slot-prompt-similarity 0.50`):**
   ```bash
   /home/asens/Projects/STRATA/handoff_d/bench_d.sh \
     --label d1_ctx64k_p2_q8 --ctx 65536 --parallel 2 --kv-type q8_0 --prompts "512 4096 16384" \
     -- --no-kv-unified --cache-ram 0 --ctx-checkpoints 2 --slot-prompt-similarity 0.50
   ```
   And if `128K` (`64K/slot × 2`) fits comfortably with 3-slot zero-copy:
   ```bash
   /home/asens/Projects/STRATA/handoff_d/bench_d.sh \
     --label d1_ctx128k_p2_q8 --ctx 131072 --parallel 2 --kv-type q8_0 --prompts "512 4096 24576" \
     -- --no-kv-unified --cache-ram 0 --ctx-checkpoints 2 --slot-prompt-similarity 0.50
   ```
5. **Optional `q4_0` KV KLD check** (only if `q4_0` KV is chosen over `q8_0` KV): verify `llama-perplexity --kl-divergence` (`eval_unseen_2k.txt`, 4 chunks) confirms `q4_0` KV adds negligible KLD (`< 0.005`) vs `q8_0` KV.

**Decision Rule for D1 Winner:**
Pick the largest context + concurrency configuration that:
- Keeps **3-slot zero-copy prefetch** active (`zerocopy = on`, `3 slots`),
- Keeps **Host RSS `<= 37.0 GiB`** (zero swap) and **Peak VRAM `< 32,300 MiB`** (safe headroom against fragmentation),
- Preserves `>= 1,450 t/s` 7.7K prefill and `>= 70 t/s` 962 decode.

---

### Step D2 — Domain-Matched Coding & Agentic EPF1 Audit / Calibration (Zero Download)

**Why Third:** Our current EPF1 profile (`profiles/qwen38_125b_merged8k.epf1`) was calibrated on general ChatML decode tokens. Before finalizing whether `HYBRID_CACHE_MIB` should be `0` or `1024–1536` for daily coding/agentic traffic (and whether a future re-pack is even worth considering), measure the **real coding/agentic expert routing distribution**.

**Procedure (100% Zero Download):**
1. **Capture Real Coding/Agentic `MCT1` Traces:**
   - Run the local `IQ3_S` model (with `--moe-cache-mib 22272`, `LLAMA_MOE_CACHE_TRACE=/home/asens/Projects/STRATA/handoff_d/tmp_trace_coding.mct1`) across a diverse 10–12 prompt coding & agentic decode suite (Rust/C++/Python implementation, debugging stack traces, shell/systemd engineering, strict JSON tool-calling, multi-step math/architecture reasoning — 512–768 decode tokens each, splitting ~75% train / ~25% held-out eval prompts!).
   - Clean up temporary `.mct1` files after exporting `.epf1` (remember `.gitignore` ignores `*.mct1`).
2. **Analyze Held-Out Hit Rates (`tools/profile_experts.py` + small Python comparison script):**
   - Export `profiles/qwen38_125b_coding_agentic.epf1` from the training split.
   - Compare **held-out coding/agentic decode hit rate** at `K = 179/512 (35%)` and `K = 230/512 (45%)`:
     - Current `profiles/qwen38_125b_merged8k.epf1` (already baked into Option 5A)
     - New `profiles/qwen38_125b_coding_agentic.epf1` (domain-matched)
     - 50/50 blended (`merged8k` + `coding_agentic`)
3. **Zero-Download Actionable Tests:**
   - **Test A (Option 5A + C4 Hybrid Off-Domain Check):** Benchmark Option 5A on the held-out coding/agentic prompts with:
     1. Pure C3 (`HYBRID_CACHE_MIB=0`, 3-slot zero-copy)
     2. C4 Hybrid (`HYBRID_CACHE_MIB=1024` and `1536`, passing `LLAMA_MOE_CACHE_PROFILE=profiles/qwen38_125b_coding_agentic.epf1` if supported or default hottest-first cold prewarm)
     - Determine empirically whether pure C3 or C4 Hybrid is faster on real coding/agentic decode!
   - **Decision Gate for Future Option 5A Re-Pack (Do NOT Download Automatically!):**
     - If `coding_agentic.epf1` beats `merged8k.epf1` by `< 3.0 pp` on held-out coding/agentic decode at `35%`, conclude that `merged8k.epf1` generalizes strongly and **no re-pack is needed**.
     - If the gap is `>= 3.0 pp`, record the exact measured delta and expected decode speedup in `FINAL_REPORT_D.md` and present an optional user-approved re-pack recommendation (never auto-downloading `UD-IQ4_XS`).

---

### Step D3 — Real-Workload End-to-End Quality, Tool-Calling & Multi-Turn Verification

**Why Fourth:** Proves that the winning D1 + D2 production server config handles real OpenAI client traffic cleanly (correctness, reasoning tags, JSON/tool schemas, multi-turn prefix reuse, and memory stability under sustained multi-request runs).

**Procedure:**
1. Launch `llama-server` with the exact winning D1 + D2 flags (`DUAL_BAND=1`, `--load-mode none -lzm on`, winning `-c`, `--parallel`, `-ctk/-ctv`, `--jinja`, `--reasoning-format deepseek`, `--slot-prompt-similarity 0.50`, `--metrics`, port `8096`).
2. Run the automated real-workload suite:
   ```bash
   /home/asens/Projects/STRATA/.venv/bin/python /home/asens/Projects/STRATA/handoff_d/eval_prod_suite.py \
     --url http://127.0.0.1:8096 \
     --out /home/asens/Projects/STRATA/handoff_d/results/d3_eval_prod_suite.json
   ```
3. **Pass Criteria:**
   - **6/6 tasks pass** (Python/C++ coding, bug diagnosis, math reasoning, strict JSON schema output, OpenAI function/tool-call payload parsing, and 3-turn multi-turn context retention).
   - `--reasoning-format deepseek` cleanly populates `reasoning_content` separate from final `content` (zero leaked unclosed `<think>` tags on normal outputs).
   - Multi-turn Turn 2/3 confirms prompt cache reuse (prompt eval time drops sharply vs Turn 1).
   - Zero NaNs, zero repetition loops, `Host RSS <= 37.0 GiB`, zero swap growth, sustained real-task decode `>= 60–70+ t/s` (report actual MTP acceptance on real tasks!).
4. Stop the temporary port-8096 server cleanly.

---

### Step D4 — Production `systemd --user` Service (`strata-disiri-llama.service`) & Model Switcher

**Why Fifth:** Packages the verified D1–D3 production configuration into an ergonomic, safe systemd service that coexists cleanly with the untouched `disiri-llama-server.service`.

**Deliverables to Create:**
1. **`/home/asens/Projects/STRATA/scripts/strata-disiri-llama.service`** (tracked in git) and installed copy at **`/home/asens/.config/systemd/user/strata-disiri-llama.service`**:
   - Mirrors `disiri-llama-server.service`'s production endpoint contract:
     - `--host 127.0.0.1 --port 8080`
     - `--api-key-file /home/asens/.config/disiri-llama/api.key`
     - `--alias Qwen3.8-Flash-Next-125B-DualBand-UD-IQ4XS-IQ3S`
     - `--jinja --reasoning-format deepseek --metrics`
     - `Conflicts=disiri-llama-server.service` (ensures port `8080` / GPU VRAM never collide if the user starts one while the other is running — without modifying `disiri-llama-server.service`!)
     - `ExecStart=/home/asens/Projects/STRATA/scripts/launch_strata_disiri.sh` with `Environment=` overrides for the winning D1/D2 production parameters (`DUAL_BAND=1`, `CTX=...`, `PARALLEL=...`, `KV_TYPE=...`, `DRAFT_MAX=3`, etc.) and `UMask=0077`, `Restart=on-failure`, `RestartSec=5`, `TimeoutStopSec=30`.
2. **`/home/asens/Projects/STRATA/scripts/switch_disiri_model.sh`**:
   - Clean CLI helper:
     - `./scripts/switch_disiri_model.sh 125b` -> stops `disiri-llama-server.service` if active, starts `strata-disiri-llama.service`, waits for `/health` == `ok`.
     - `./scripts/switch_disiri_model.sh 35b` -> stops `strata-disiri-llama.service` if active, starts `disiri-llama-server.service`, waits for `/health` == `ok`.
     - `./scripts/switch_disiri_model.sh status` -> prints active status of both services + GPU VRAM + Host RAM.
   - *(Note: During Track D execution, NEVER run `switch_disiri_model.sh 35b` or touch `disiri-llama-server.service`! Only test `systemctl --user start strata-disiri-llama.service` after verifying `disiri-llama-server.service` is `inactive`.)*
3. **Live Authenticated Service Smoke Test:**
   - Run `systemctl --user daemon-reload`.
   - Confirm `disiri-llama-server.service` is `inactive`.
   - Start `strata-disiri-llama.service`, wait for `/health` -> `200 ok`, verify authenticated `GET /v1/models` (using `/home/asens/.config/disiri-llama/api.key` without printing the key to logs/stdout!) and one authenticated `POST /v1/chat/completions` smoke request, verify `VmRSS <= 37 GiB` and `3 slots` zero-copy in `journalctl --user -u strata-disiri-llama.service`.
   - **Clean Handoff State:** Stop `strata-disiri-llama.service` after verification (leaving zero lingering GPU/RAM consumers) unless the user explicitly requested leaving it running, and report the exact 1-line start command (`systemctl --user start strata-disiri-llama.service` or `./scripts/switch_disiri_model.sh 125b`).

---

### Step D5 — Final Report, Launcher Sync & GitHub Repository Update

1. Update `/home/asens/Projects/STRATA/scripts/launch_strata_disiri.sh` with the winning D1/D2 production defaults (`CTX`, `PARALLEL`, `KV_TYPE`, optional `API_KEY_FILE`, `ALIAS`, `REASONING_FORMAT`, `SLOT_SIMILARITY`, `CACHE_RAM`, `CTX_CHECKPOINTS`, `NO_KV_UNIFIED`).
2. Save complete Track D report to `/home/asens/Projects/STRATA/handoff_d/results/FINAL_REPORT_D.md` (with full D0–D4 tables, long-context curves, coding/agentic EPF1 audit, real-workload results, and service operational guide).
3. Update `/home/asens/Projects/STRATA/handoff_d/state_d.json` and `/home/asens/Projects/STRATA/README.md`.
4. Run `/home/asens/Projects/STRATA/tools/verify_strata_disiri.sh --quick` as final post-change sanity check.
5. Verify zero lingering `llama-*` processes, `disiri-llama-server.service` untouched, and `>= 25 GiB` free on `/`.
6. If `llama.cpp` was modified, run `./scripts/sync_patches.sh`. Audit `git status` in `/home/asens/Projects/STRATA` (confirm zero secrets, zero `.api.key`, zero `.mct1`/`.log`/`.gguf`), commit cleanly on `main`, create annotated tag `track-d-prod`, and push `git push origin main --follow-tags` to `https://github.com/anpao47/DISIRI_strata_qwen3.8-flash-next`.
