#!/usr/bin/env bash
# Re-export all commits on llama.cpp branch strata-disiri (since upstream base 5e01c72 / b13119) into patches/llama.cpp/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$ROOT/llama.cpp}"
BASE_COMMIT="5e01c729d7460409158a8b3c7e97c2056106d4de"
PATCH_DIR="$ROOT/patches/llama.cpp"

mkdir -p "$PATCH_DIR"
STAGE_DIR="$(mktemp -d "${PATCH_DIR}/.sync_stage.XXXXXX")"
trap 'rm -rf "$STAGE_DIR"' EXIT

git -C "$LLAMA_DIR" format-patch -o "$STAGE_DIR" "${BASE_COMMIT}..HEAD" >/dev/null
COUNT="$(find "$STAGE_DIR" -maxdepth 1 -name '*.patch' | wc -l)"
if [[ "$COUNT" -lt 1 ]]; then
  echo "ERROR: format-patch produced 0 patches from ${BASE_COMMIT}..HEAD; keeping existing $PATCH_DIR intact." >&2
  exit 1
fi

rm -f "$PATCH_DIR"/*.patch
mv "$STAGE_DIR"/*.patch "$PATCH_DIR"/
echo "Exported $COUNT patches from ${BASE_COMMIT:0:7}..$(git -C "$LLAMA_DIR" rev-parse --short HEAD) -> $PATCH_DIR"
