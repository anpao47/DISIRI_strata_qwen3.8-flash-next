#!/usr/bin/env python3
"""
Zero-dependency git-aware workspace corpus builder & live watcher for STRATA-DISIRI
hybrid N-Gram + MTP speculative decoding (LLAMA_MTP_HYBRID_NGRAM_CORPUS=<out>).

Prioritizes recently modified / actively edited source files in the target repository
up to a bounded UTF-8 size cap (default 4 MiB, max 8 MiB) and writes atomically via
temp file + os.replace so llama-server's between-request mtime hot-reload never sees
a partial write.

Usage:
  One-shot build:
    python3 tools/watch_ngram_corpus.py --repo /path/to/repo --out /tmp/strata_corpus.txt --once
  Live watcher (polls every 5s, rewrites only on mtime/size changes):
    python3 tools/watch_ngram_corpus.py --repo /path/to/repo --out /tmp/strata_corpus.txt --interval 5
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_EXTS = {
    ".cpp", ".c", ".cc", ".cxx", ".h", ".hpp", ".hh",
    ".cu", ".cuh", ".py", ".rs", ".go", ".ts", ".tsx",
    ".js", ".jsx", ".sh", ".md", ".json", ".toml", ".yaml", ".yml",
}

SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    "target", "dist", ".mypy_cache", ".pytest_cache",
}


def discover_files(repo: Path, max_file_bytes: int, exclude_paths: set[Path] | None = None) -> list[tuple[int, int, Path]]:
    """Return (priority_tier, mtime_ns, path) sorted by modified-first, then newest mtime."""
    dirty_rel: set[str] = set()
    tracked_rel: list[str] = []
    repo_resolved = repo.resolve()
    excl = exclude_paths or set()

    try:
        st = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if st.returncode == 0:
            for line in st.stdout.splitlines():
                if len(line) > 3:
                    rel = line[3:].strip()
                    if " -> " in rel:
                        rel = rel.split(" -> ", 1)[1].strip()
                    dirty_rel.add(rel)

        ls = subprocess.run(
            ["git", "-C", str(repo), "ls-files"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if ls.returncode == 0:
            tracked_rel = [l.strip() for l in ls.stdout.splitlines() if l.strip()]
    except Exception:
        tracked_rel = []

    candidates: list[tuple[int, int, Path]] = []
    seen: set[Path] = set()

    def consider(p: Path, is_dirty: bool) -> None:
        try:
            rp = p.resolve()
        except OSError:
            return
        if rp in seen or rp in excl:
            return
        try:
            rp.relative_to(repo_resolved)
        except ValueError:
            return
        seen.add(rp)
        if p.suffix.lower() not in DEFAULT_EXTS:
            return
        try:
            st = p.stat()
        except OSError:
            return
        if not os.path.isfile(p) or st.st_size <= 0 or st.st_size > max_file_bytes:
            return
        tier = 0 if is_dirty else 1
        candidates.append((tier, st.st_mtime_ns, p))

    if tracked_rel or dirty_rel:
        for rel in dirty_rel:
            consider(repo / rel, True)
        for rel in tracked_rel:
            consider(repo / rel, rel in dirty_rel)
    else:
        for dirpath, dirnames, filenames in os.walk(repo):
            dirnames[:] = [
                d for d in dirnames
                if d not in SKIP_DIRS and not d.startswith("build")
            ]
            for fn in filenames:
                consider(Path(dirpath) / fn, False)

    candidates.sort(key=lambda item: (item[0], -item[1], str(item[2])))
    return candidates


def build_corpus(repo: Path, out_path: Path, max_bytes: int, max_file_bytes: int, prev_sig: tuple | None) -> tuple[bool, tuple, int, int]:
    exclude_paths = {out_path.resolve()}
    files = discover_files(repo, max_file_bytes, exclude_paths=exclude_paths)
    selected: list[tuple[Path, int, int]] = []
    total_bytes = 0
    for _tier, mtime_ns, p in files:
        try:
            st = p.stat()
            sz = st.st_size
            mtime_ns = st.st_mtime_ns
        except OSError:
            continue
        if total_bytes + sz + 64 > max_bytes:
            if total_bytes >= max_bytes - 4096:
                break
            continue
        selected.append((p, sz, mtime_ns))
        total_bytes += sz + 64

    sig = tuple((str(p), sz, mt_ns) for p, sz, mt_ns in selected)
    if prev_sig is not None and sig == prev_sig and out_path.exists():
        return False, sig, len(selected), total_bytes

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + f".tmp.{os.getpid()}")

    written_bytes = 0
    written_files = 0
    with open(tmp_path, "wb") as out_f:
        for p, _sz, _mt in selected:
            try:
                data = p.read_bytes()
            except OSError:
                continue
            if b"\x00" in data:
                continue
            try:
                rel = p.relative_to(repo)
            except ValueError:
                rel = p
            header = f"\n\n/* FILE: {rel} */\n".encode("utf-8", errors="ignore")
            if written_bytes + len(header) + len(data) > max_bytes:
                break
            out_f.write(header)
            out_f.write(data)
            written_bytes += len(header) + len(data)
            written_files += 1

    os.replace(tmp_path, out_path)
    return True, sig, written_files, written_bytes


def main() -> int:
    ap = argparse.ArgumentParser(description="Git-aware workspace corpus builder/watcher for STRATA hybrid n-gram.")
    ap.add_argument("--repo", default=".", help="Repository / workspace directory to index")
    ap.add_argument("--out", required=True, help="Output concatenated UTF-8 corpus file path")
    ap.add_argument("--max-mib", type=float, default=4.0, help="Max UTF-8 output size in MiB (capped at 8.0 MiB)")
    ap.add_argument("--max-file-kib", type=int, default=256, help="Max individual file size in KiB")
    ap.add_argument("--interval", type=float, default=5.0, help="Watch poll interval in seconds")
    ap.add_argument("--once", action="store_true", help="Build corpus once and exit")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    out_path = Path(args.out).resolve()
    max_bytes = int(min(max(args.max_mib, 0.25), 8.0) * 1024 * 1024)
    max_file_bytes = int(max(args.max_file_kib, 4) * 1024)

    prev_sig = None
    while True:
        updated, prev_sig, n_files, n_bytes = build_corpus(repo, out_path, max_bytes, max_file_bytes, prev_sig)
        if updated:
            print(
                f"[watch_ngram_corpus] wrote {out_path} ({n_files} files, {n_bytes / (1024 * 1024):.2f} MiB, repo={repo})",
                flush=True,
            )
        if args.once:
            return 0
        time.sleep(max(args.interval, 1.0))


if __name__ == "__main__":
    sys.exit(main())
