#!/usr/bin/env bash
# Post-start warmup for strata-disiri-llama.service:
# Waits for /health == ok and issues a single ~280-token prefill warmup (max_tokens=4) so
# 3-slot zero-copy async prefill prefetch locks in BEFORE short-prompt HIP graph capture.
# Reads API_KEY_FILE directly in Python without ever printing the key to stdout/journal.
set -euo pipefail

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
API_KEY_FILE="${API_KEY_FILE:-/home/asens/.config/disiri-llama/api.key}"
TIMEOUT_S="${WARMUP_TIMEOUT_S:-180}"
PY="/home/asens/Projects/STRATA/.venv/bin/python"

exec "$PY" - "$HOST" "$PORT" "$API_KEY_FILE" "$TIMEOUT_S" <<'PYEOF'
import json, sys, time, urllib.request
from pathlib import Path

host, port, key_file, timeout_s = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4])
base = f"http://{host}:{port}"

t0 = time.monotonic()
while time.monotonic() - t0 < timeout_s:
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=2.0) as r:
            if r.status == 200 and json.loads(r.read().decode()).get("status") == "ok":
                break
    except Exception:
        pass
    time.sleep(0.5)
else:
    print(f"ERROR: llama-server on {base} did not report ok within {timeout_s:.0f}s", file=sys.stderr)
    sys.exit(1)

headers = {"Content-Type": "application/json"}
kf = Path(key_file)
if key_file and kf.is_file():
    for line in kf.read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            headers["Authorization"] = f"Bearer {s}"
            break

blob = "System warmup token sequence for deterministic 3-slot async prefill initialization. " * 22
payload = json.dumps({
    "messages": [{"role": "user", "content": blob + "Reply OK."}],
    "max_tokens": 4,
    "temperature": 0.0,
    "cache_prompt": False,
}).encode("utf-8")

req = urllib.request.Request(f"{base}/v1/chat/completions", data=payload, headers=headers, method="POST")
with urllib.request.urlopen(req, timeout=120.0) as r:
    data = json.loads(r.read().decode("utf-8"))
t = data.get("timings", {})
print(f"STRATA warmup ok: prompt_n={t.get('prompt_n')} ({t.get('prompt_per_second', 0):.1f} t/s), predicted_n={t.get('predicted_n')}")
PYEOF
