#!/usr/bin/env bash
# Phase 0: Verify DISIRI DDR5 memory speed, PCIe 5.0 link, and real AVX-512 read bandwidth.
set -euo pipefail

OUT_DIR="/home/asens/Projects/STRATA/handoff/results/phase0"
mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/ddr5_check_$(date +%Y%m%d_%H%M%S).txt"

{
  echo "============================================================"
  echo "PHASE 0: DISIRI DDR5 SPEED & MEMORY BANDWIDTH VERIFICATION"
  echo "Date: $(date -Iseconds)"
  echo "============================================================"

  echo ""
  echo "--- 1. MEMORY & DIMM INFO (non-root checks) ---"
  free -h
  lshw -C memory 2>/dev/null | grep -E "description:|size:|clock:|width:|slot:" || true

  echo ""
  echo "--- 2. DMIDECODE (requires sudo; skipped if non-interactive) ---"
  if sudo -n dmidecode -t memory >/dev/null 2>&1; then
    sudo -n dmidecode -t memory | grep -E "Memory Device|Size:|Type:|Speed:|Configured Memory Speed:|Manufacturer:|Part Number:|Locator:"
  else
    echo "[INFO] Run interactively with sudo to inspect BIOS DIMM EXPO speed:"
    echo "       sudo dmidecode -t memory | grep -E 'Size:|Speed:|Configured Memory Speed:|Part Number:|Locator:'"
  fi

  echo ""
  echo "--- 3. GPU VRAM & PCIE LINK CHECK ---"
  for card in /sys/class/drm/card*/device; do
    if [[ -f "$card/mem_info_vram_total" ]]; then
      echo "Device: $card"
      echo "  VRAM Total: $(($(cat $card/mem_info_vram_total)/1024/1024)) MiB"
      echo "  VRAM Used:  $(($(cat $card/mem_info_vram_used)/1024/1024)) MiB"
      [[ -f "$card/current_link_speed" ]] && echo "  PCIe Link:  $(cat $card/current_link_speed) x$(cat $card/current_link_width) (Max: $(cat $card/max_link_speed) x$(cat $card/max_link_width))"
    fi
  done

  echo ""
  echo "--- 4. CPU TOPOLOGY (CCD / L3 CACHE) ---"
  lscpu | grep -E "Model name:|Core\(s\)|Thread\(s\)|L3 cache|NUMA"

  echo ""
  echo "--- 5. MULTI-THREADED DDR5 READ BANDWIDTH BENCHMARK (1 GiB array, AVX-512) ---"
  SRC="/tmp/disiri_mem_bw.cpp"
  BIN="/tmp/disiri_mem_bw"
  cat <<'EOF' > "$SRC"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <vector>

int main(int argc, char ** argv) {
    const int n_threads = argc > 1 ? std::atoi(argv[1]) : 16;
    const size_t bytes  = 1024ull * 1024ull * 1024ull; // 1 GiB (16x L3 cache)
    const size_t n      = bytes / sizeof(float);
    float * buf = nullptr;
    if (posix_memalign((void **) &buf, 64, bytes) != 0) {
        std::fprintf(stderr, "alloc failed\n");
        return 1;
    }
    omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        buf[i] = (float) (i & 255) * 0.001f;
    }

    double best_gbs = 0.0;
    volatile double sink = 0.0;
    for (int iter = 0; iter < 5; ++iter) {
        auto t0 = std::chrono::steady_clock::now();
        double sum = 0.0;
        #pragma omp parallel for reduction(+:sum) schedule(static)
        for (size_t i = 0; i < n; ++i) {
            sum += buf[i];
        }
        auto t1 = std::chrono::steady_clock::now();
        sink = sum;
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double gbs = (double) bytes / 1e9 / sec;
        if (gbs > best_gbs) best_gbs = gbs;
    }
    std::printf("  threads=%2d  best_read_bw = %6.2f GB/s  (sink=%.1f)\n", n_threads, best_gbs, (double) sink);
    std::free(buf);
    return 0;
}
EOF
  g++ -O3 -march=native -fopenmp "$SRC" -o "$BIN"
  echo "Default OS thread placement:"
  for T in 4 8 12 14 16 24 32; do
    "$BIN" "$T"
  done
  echo "OMP_PROC_BIND=close OMP_PLACES=cores:"
  for T in 8 12 14 16; do
    OMP_PROC_BIND=close OMP_PLACES=cores "$BIN" "$T"
  done
  echo "OMP_PROC_BIND=spread OMP_PLACES=cores:"
  for T in 8 12 14 16; do
    OMP_PROC_BIND=spread OMP_PLACES=cores "$BIN" "$T"
  done
  rm -f "$SRC" "$BIN"

  echo ""
  echo "--- INTERPRETATION GUIDE ---"
  echo "  ~55-65 GB/s peak read  -> Likely JEDEC DDR5-4800 (enable EXPO in BIOS for +15-25% CPU MoE gain!)"
  echo "  ~72-85 GB/s peak read  -> Healthy dual-channel DDR5-6000 EXPO on Ryzen 9 9950X"
} | tee "$LOG"

echo ""
echo "Saved Phase 0 report -> $LOG"
