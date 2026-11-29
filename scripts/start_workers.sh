#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$REPO_ROOT/.run"
mkdir -p "$RUN_DIR"

PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

W1_HOST="127.0.0.1"
W1_PORT="50051"
W2_HOST="127.0.0.1"
W2_PORT="50052"
SPLIT_LAYER=""
DEVICE="cpu"
W1_EPOCH="1"
W2_EPOCH="1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --w1-host) W1_HOST="$2"; shift 2 ;;
    --w1-port) W1_PORT="$2"; shift 2 ;;
    --w2-host) W2_HOST="$2"; shift 2 ;;
    --w2-port) W2_PORT="$2"; shift 2 ;;
    --split-layer) SPLIT_LAYER="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --w1-epoch) W1_EPOCH="$2"; shift 2 ;;
    --w2-epoch) W2_EPOCH="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

EXTRA_ARGS=(--device "$DEVICE")
if [[ -n "$SPLIT_LAYER" ]]; then
  EXTRA_ARGS+=(--split-layer "$SPLIT_LAYER")
fi

# Save launch metadata for inject_failure.sh
cat > "$RUN_DIR/cluster.env" <<EOF
W1_HOST="$W1_HOST"
W1_PORT="$W1_PORT"
W2_HOST="$W2_HOST"
W2_PORT="$W2_PORT"
SPLIT_LAYER="$SPLIT_LAYER"
DEVICE="$DEVICE"
EOF

cd "$REPO_ROOT"

echo "Starting Worker 2 on ${W2_HOST}:${W2_PORT} (epoch=${W2_EPOCH})..."
"$PYTHON_BIN" -m workers.worker2 \
  --host "$W2_HOST" \
  --port "$W2_PORT" \
  --epoch "$W2_EPOCH" \
  "${EXTRA_ARGS[@]}" \
  > "$RUN_DIR/worker2.log" 2>&1 &
W2_PID=$!
echo "$W2_PID" > "$RUN_DIR/worker2.pid"
echo "$W2_EPOCH" > "$RUN_DIR/worker2.epoch"

echo "Starting Worker 1 on ${W1_HOST}:${W1_PORT} -> ${W2_HOST}:${W2_PORT} (epoch=${W1_EPOCH})..."
"$PYTHON_BIN" -m workers.worker1 \
  --host "$W1_HOST" \
  --port "$W1_PORT" \
  --worker2-addr "${W2_HOST}:${W2_PORT}" \
  --epoch "$W1_EPOCH" \
  "${EXTRA_ARGS[@]}" \
  > "$RUN_DIR/worker1.log" 2>&1 &
W1_PID=$!
echo "$W1_PID" > "$RUN_DIR/worker1.pid"
echo "$W1_EPOCH" > "$RUN_DIR/worker1.epoch"

echo "Waiting for workers to pass HealthCheck..."
"$PYTHON_BIN" - "$W1_HOST:$W1_PORT" "$W2_HOST:$W2_PORT" <<'PY'
import asyncio, sys, time, grpc
from proto.generated import inference_pb2, inference_pb2_grpc

async def wait_ready(w1_addr: str, w2_addr: str, timeout_s: float = 60.0):
    deadline = time.monotonic() + timeout_s
    async with grpc.aio.insecure_channel(w1_addr) as c1, grpc.aio.insecure_channel(w2_addr) as c2:
        s1 = inference_pb2_grpc.Worker1ServiceStub(c1)
        s2 = inference_pb2_grpc.Worker2ServiceStub(c2)
        while time.monotonic() < deadline:
            try:
                h1 = await s1.HealthCheck(inference_pb2.HealthRequest(), timeout=1.0)
                h2 = await s2.HealthCheck(inference_pb2.HealthRequest(), timeout=1.0)
                if h1.ready and h2.ready:
                    print(f"Workers ready: W1(epoch={h1.worker_epoch}), W2(epoch={h2.worker_epoch})")
                    return
            except Exception:
                pass
            await asyncio.sleep(0.5)
    raise SystemExit("Timed out waiting for workers to become ready")

asyncio.run(wait_ready(sys.argv[1], sys.argv[2]))
PY
