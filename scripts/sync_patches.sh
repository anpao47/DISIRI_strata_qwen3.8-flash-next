#!/usr/bin/env bash
# Re-export all commits on llama.cpp branch strata-disiri (since upstream base 5e01c72 / b13119) into patches/llama.cpp/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$ROOT/llama.cpp}"
BASE_COMMIT="5e01c72"
PATCH_DIR="$ROOT/patches/llama.cpp"

mkdir -p "$PATCH_DIR"
rm -f "$PATCH_DIR"/*.patch
git -C "$LLAMA_DIR" format-patch -o "$PATCH_DIR" "${BASE_COMMIT}..HEAD"
echo "Exported $(ls -1 "$PATCH_DIR"/*.patch | wc -l) patches from ${BASE_COMMIT}..$(git -C "$LLAMA_DIR" rev-parse --short HEAD) -> $PATCH_DIR"
