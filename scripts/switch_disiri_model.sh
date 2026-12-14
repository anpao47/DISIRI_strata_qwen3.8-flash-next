#!/usr/bin/env bash
# Safe CLI switcher between DISIRI's legacy 35B Vulkan service (disiri-llama-server.service)
# and the Track X 125B Mixed-Precision ROCm service (strata-disiri-llama.service).
#
# Usage:
#   ./scripts/switch_disiri_model.sh 125b [profile]  # Stop 35B if active, start 125B (speed-64k|ctx-96k|ctx-128k|ctx-160k|ctx-256k|dual-2x64k|quad-4x32k|dual-2x128k), wait for /health == ok
#   ./scripts/switch_disiri_model.sh 35b             # Stop 125B if active, start 35B Vulkan, wait for /health == ok
#   ./scripts/switch_disiri_model.sh status          # Show service states, active profile, GPU VRAM, and Host RAM
set -euo pipefail

SVC_125B="strata-disiri-llama.service"
SVC_35B="disiri-llama-server.service"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8080/health}"

wait_health() {
  local svc="$1"
  local timeout_s="${2:-180}"
  local i
  for i in $(seq 1 "$((timeout_s * 2))"); do
    if ! systemctl --user is-active --quiet "$svc"; then
      echo "ERROR: $svc is no longer active. Check: journalctl --user -u $svc -n 40" >&2
      return 1
    fi
    if curl -fsS --max-time 2 "$HEALTH_URL" 2>/dev/null | grep -q '"ok"'; then
      echo "READY: $svc is active and $HEALTH_URL returned ok."
      return 0
    fi
    sleep 0.5
  done
  echo "ERROR: Timed out waiting for $HEALTH_URL (${timeout_s}s)" >&2
  return 1
}

show_status() {
  local s125 s35 dropin eff_prof
  s125=$(systemctl --user is-active "$SVC_125B" 2>/dev/null || true)
  s35=$(systemctl --user is-active "$SVC_35B" 2>/dev/null || true)
  dropin="$HOME/.config/systemd/user/${SVC_125B}.d/profile.conf"
  eff_prof="speed-64k (default)"
  if [[ -f "$dropin" ]]; then
    local p
    p=$(sed -n 's/^Environment=PROFILE=//p' "$dropin" | tail -n 1)
    if [[ -n "$p" ]]; then
      eff_prof="$p (override)"
    fi
  fi
  echo "=== DISIRI LLM Services ==="
  printf "  %-32s %s\n" "$SVC_125B (125B ROCm0):" "${s125:-unknown}"
  printf "  %-32s %s\n" "  Configured 125B PROFILE:" "$eff_prof"
  printf "  %-32s %s\n" "$SVC_35B (35B Vulkan):" "${s35:-unknown}"

  if curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
    echo "  Endpoint $HEALTH_URL: $(curl -fsS --max-time 2 "$HEALTH_URL")"
  else
    echo "  Endpoint $HEALTH_URL: unreachable"
  fi

  echo "=== GPU VRAM ==="
  local card total used
  for card in /sys/class/drm/card*/device/mem_info_vram_total; do
    [[ -r "$card" ]] || continue
    total=$(cat "$card")
    if (( total > 1073741824 )); then
      used=$(cat "${card%total}used")
      printf "  %s: %.1f / %.1f MiB\n" "$(basename "$(dirname "$(dirname "$card")")")" \
        "$(awk -v u="$used" 'BEGIN{print u/1048576}')" \
        "$(awk -v t="$total" 'BEGIN{print t/1048576}')"
    fi
  done

  echo "=== Host RAM ==="
  free -h
}

case "${1:-status}" in
  125b)
    PROFILE_ARG="${2:-}"
    DROPIN_DIR="$HOME/.config/systemd/user/${SVC_125B}.d"
    DROPIN_FILE="$DROPIN_DIR/profile.conf"
    if [[ -n "$PROFILE_ARG" ]]; then
      case "$PROFILE_ARG" in
        speed-64k|ctx-96k|ctx-128k|ctx-160k|ctx-256k|dual-2x64k|quad-4x32k|dual-2x128k) ;;
        *)
          echo "ERROR: unknown profile '$PROFILE_ARG' (expected speed-64k, ctx-96k, ctx-128k, ctx-160k, ctx-256k, dual-2x64k, quad-4x32k, or dual-2x128k)" >&2
          exit 2
          ;;
      esac
      mkdir -p "$DROPIN_DIR"
      printf "[Service]\nEnvironment=PROFILE=%s\n" "$PROFILE_ARG" > "$DROPIN_FILE"
      systemctl --user daemon-reload
      echo "Configured $SVC_125B PROFILE=$PROFILE_ARG"
    else
      if [[ -f "$DROPIN_FILE" ]]; then
        rm -f "$DROPIN_FILE"
        systemctl --user daemon-reload
        echo "Cleared profile override; $SVC_125B reset to default PROFILE=speed-64k"
      fi
    fi
    if systemctl --user is-active --quiet "$SVC_35B"; then
      echo "Stopping $SVC_35B..."
      systemctl --user stop "$SVC_35B"
    fi
    if systemctl --user is-active --quiet "$SVC_125B"; then
      echo "Restarting $SVC_125B..."
      systemctl --user restart "$SVC_125B"
    else
      echo "Starting $SVC_125B..."
      systemctl --user start "$SVC_125B"
    fi
    wait_health "$SVC_125B" 180
    show_status
    ;;
  35b)
    if systemctl --user is-active --quiet "$SVC_125B"; then
      echo "Stopping $SVC_125B..."
      systemctl --user stop "$SVC_125B"
    fi
    echo "Starting $SVC_35B..."
    systemctl --user start "$SVC_35B"
    wait_health "$SVC_35B" 180
    show_status
    ;;
  status)
    show_status
    ;;
  -h|--help)
    sed -n '2,8p' "$0"
    ;;
  *)
    echo "Usage: $0 {125b [speed-64k|ctx-96k|ctx-128k|ctx-160k|ctx-256k|dual-2x64k|quad-4x32k|dual-2x128k]|35b|status}" >&2
    exit 2
    ;;
esac
