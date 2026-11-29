#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <worker1|worker2> [--delay <sec>] [--restart-delay <sec>]" >&2
  exit 1
fi

TARGET="$1"
shift
if [[ "$TARGET" != "worker1" && "$TARGET" != "worker2" ]]; then
  echo "Target must be 'worker1' or 'worker2', got '$TARGET'" >&2
  exit 1
fi

DELAY="0"
RESTART_DELAY="1.0"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --delay) DELAY="$2"; shift 2 ;;
    --restart-delay) RESTART_DELAY="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$REPO_ROOT/.run"
PID_FILE="$RUN_DIR/${TARGET}.pid"
EPOCH_FILE="$RUN_DIR/${TARGET}.epoch"

if [[ ! -f "$PID_FILE" ]]; then
  echo "No PID file found for $TARGET at $PID_FILE. Run scripts/start_workers.sh first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$RUN_DIR/cluster.env"

PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

if [[ "$DELAY" != "0" ]]; then
  echo "Waiting ${DELAY}s before injecting crash on $TARGET..."
  sleep "$DELAY"
fi

OLD_PID="$(cat "$PID_FILE")"
OLD_EPOCH="$(cat "$EPOCH_FILE")"
NEW_EPOCH=$((OLD_EPOCH + 1))

echo "[Fault Injection] Sending SIGKILL to $TARGET (PID=$OLD_PID, epoch=$OLD_EPOCH)..."
kill -9 "$OLD_PID" 2>/dev/null || true
sleep "$RESTART_DELAY"

EXTRA_ARGS=(--device "$DEVICE")
if [[ -n "$SPLIT_LAYER" ]]; then
  EXTRA_ARGS+=(--split-layer "$SPLIT_LAYER")
fi

cd "$REPO_ROOT"
echo "[Fault Injection] Restarting $TARGET with epoch=$NEW_EPOCH..."
if [[ "$TARGET" == "worker2" ]]; then
  "$PYTHON_BIN" -m workers.worker2 \
    --host "$W2_HOST" \
    --port "$W2_PORT" \
    --epoch "$NEW_EPOCH" \
    "${EXTRA_ARGS[@]}" \
    >> "$RUN_DIR/worker2.log" 2>&1 &
  NEW_PID=$!
else
  "$PYTHON_BIN" -m workers.worker1 \
    --host "$W1_HOST" \
    --port "$W1_PORT" \
    --worker2-addr "${W2_HOST}:${W2_PORT}" \
    --epoch "$NEW_EPOCH" \
    "${EXTRA_ARGS[@]}" \
    >> "$RUN_DIR/worker1.log" 2>&1 &
  NEW_PID=$!
fi

echo "$NEW_PID" > "$PID_FILE"
echo "$NEW_EPOCH" > "$EPOCH_FILE"
echo "[Fault Injection] $TARGET restarted (PID=$NEW_PID, epoch=$NEW_EPOCH)."
