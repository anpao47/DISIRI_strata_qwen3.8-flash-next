#!/usr/bin/env bash
# Reproducible bootstrap for the custom strata-disiri llama.cpp checkout (base 5e01c72 / b13119 + 70 patches).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$ROOT/llama.cpp}"
BASE_COMMIT="5e01c729d7460409158a8b3c7e97c2056106d4de"
PATCH_DIR="$ROOT/patches/llama.cpp"
FORCE_RESET="${FORCE_RESET:-0}"

if [[ ! -d "$LLAMA_DIR/.git" ]]; then
  echo "Cloning upstream ggml-org/llama.cpp -> $LLAMA_DIR ..."
  git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
elif [[ "$FORCE_RESET" != "1" ]]; then
  if [[ -n "$(git -C "$LLAMA_DIR" status --porcelain)" ]]; then
    echo "ERROR: $LLAMA_DIR has uncommitted changes. Commit/stash or set FORCE_RESET=1." >&2
    exit 1
  fi
  if git -C "$LLAMA_DIR" show-ref --verify --quiet refs/heads/strata-disiri; then
    echo "ERROR: branch 'strata-disiri' already exists in $LLAMA_DIR. Set FORCE_RESET=1 to reset and replay patches." >&2
    exit 1
  fi
fi

git -C "$LLAMA_DIR" fetch origin
git -C "$LLAMA_DIR" checkout -B strata-disiri "$BASE_COMMIT"
git -C "$LLAMA_DIR" am "$PATCH_DIR"/*.patch

echo ""
echo "Ready! Applied $(ls -1 "$PATCH_DIR"/*.patch | wc -l) patches on branch 'strata-disiri' at $(git -C "$LLAMA_DIR" rev-parse --short HEAD)."
echo ""
echo "Next step — build with userspace ROCm 7.13 HIP (gfx1201):"
echo "  ROCM_PREFIX=\$PWD/.venv/lib/python3.12/site-packages/_rocm_sdk_devel"
echo "  cmake -S \"$LLAMA_DIR\" -B \"$ROOT/build-hip\" -G Ninja \\"
echo "    -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_NATIVE=ON -DGGML_HIP_GRAPHS=ON \\"
echo "    -DCMAKE_PREFIX_PATH=\"\$ROCM_PREFIX\" -DCMAKE_HIP_COMPILER=\"\$ROCM_PREFIX/lib/llvm/bin/clang++\""
echo "  cmake --build \"$ROOT/build-hip\" --target llama-server llama-perplexity llama-quantize llama-bench -j"
