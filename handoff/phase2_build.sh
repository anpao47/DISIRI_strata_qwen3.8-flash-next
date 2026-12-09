#!/usr/bin/env bash
# Build helper for Phase 1E (side-by-side GGML_CUDA_FORCE_MMQ=ON) and Phase 2 incremental HIP builds.
# Usage:
#   ./phase2_build.sh incremental   # Rebuild /home/asens/Projects/STRATA/build-hip after C++ edits
#   ./phase2_build.sh mmq           # Build /home/asens/Projects/STRATA/build-hip-mmq with FORCE_MMQ=ON
set -euo pipefail

MODE="${1:-incremental}"
ROOT="/home/asens/Projects/STRATA"
VENV="$ROOT/.venv"
ROCM_DEVEL="$VENV/lib/python3.12/site-packages/_rocm_sdk_devel"
ROCM_CORE="$VENV/lib/python3.12/site-packages/_rocm_sdk_core"
ROCM_LIBS="$VENV/lib/python3.12/site-packages/_rocm_sdk_libraries_gfx120X_all"

export PATH="$VENV/bin:$ROCM_DEVEL/bin:$ROCM_DEVEL/lib/llvm/bin:$PATH"
export ROCM_PATH="$ROCM_DEVEL"
export HIP_PATH="$ROCM_DEVEL"
export LD_LIBRARY_PATH="$ROCM_LIBS/lib:$ROCM_CORE/lib:$ROCM_DEVEL/lib:${LD_LIBRARY_PATH:-}"

case "$MODE" in
  incremental)
    cmake --build "$ROOT/build-hip" --target llama-server llama-completion llama-cli llama-bench -j "$(nproc)"
    "$ROOT/build-hip/bin/llama-cli" --list-devices
    ;;
  mmq)
    cmake -S "$ROOT/llama.cpp" -B "$ROOT/build-hip-mmq" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_HIP=ON \
      -DAMDGPU_TARGETS=gfx1201 \
      -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
      -DCMAKE_HIP_COMPILER="$ROCM_DEVEL/lib/llvm/bin/clang++" \
      -DCMAKE_PREFIX_PATH="$ROCM_DEVEL;$ROCM_CORE;$ROCM_LIBS" \
      -DGGML_NATIVE=ON \
      -DGGML_HIP_GRAPHS=ON \
      -DGGML_CUDA_FORCE_MMQ=ON \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=ON \
      -DCMAKE_BUILD_RPATH="$ROCM_LIBS/lib;$ROCM_CORE/lib;$ROCM_DEVEL/lib" \
      -DCMAKE_INSTALL_RPATH="$ROCM_LIBS/lib;$ROCM_CORE/lib;$ROCM_DEVEL/lib"
    cmake --build "$ROOT/build-hip-mmq" --target llama-server llama-completion llama-cli -j "$(nproc)"
    "$ROOT/build-hip-mmq/bin/llama-cli" --list-devices
    ;;
  *)
    echo "Usage: $0 [incremental|mmq]"
    exit 1
    ;;
esac
