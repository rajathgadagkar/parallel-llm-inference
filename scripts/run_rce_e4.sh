#!/usr/bin/env bash
# Run E4 (Two-Node Distributed gRPC Benchmark) inside a 2-node SLURM allocation on RCE.
#
# Usage (from inside an interactive 2-node salloc session):
#   salloc -N 2 --ntasks-per-node=1 --cpus-per-task=4 --time=00:25:00
#   ./scripts/run_rce_e4.sh --split-layer 3 --device cpu
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$REPO_ROOT/.run"
mkdir -p "$RUN_DIR" "$REPO_ROOT/results"

PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

SPLIT_LAYER="3"
DEVICE="cpu"
W1_PORT="50051"
W2_PORT="50052"
EXTRA_BENCH_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --split-layer) SPLIT_LAYER="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --w1-port) W1_PORT="$2"; shift 2 ;;
    --w2-port) W2_PORT="$2"; shift 2 ;;
    --quick) EXTRA_BENCH_ARGS+=(--quick); shift 1 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${SLURM_JOB_NODELIST:-}" ]]; then
  echo "ERROR: Not inside a SLURM allocation. Run:" >&2
  echo "  salloc -N 2 --ntasks-per-node=1 --cpus-per-task=4 --time=00:25:00" >&2
  exit 1
fi

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
if [[ ${#NODES[@]} -lt 2 ]]; then
  echo "ERROR: Need at least 2 allocated SLURM nodes, got ${#NODES[@]} (${NODES[*]})." >&2
  exit 1
fi

NODE1="${NODES[0]}"
NODE2="${NODES[1]}"
echo "[RCE E4] Allocated nodes: Worker1/Coordinator=$NODE1, Worker2=$NODE2 (split=$SPLIT_LAYER, device=$DEVICE)"

W2_PID=""
W1_PID=""
cleanup() {
  echo "[RCE E4] Cleaning up remote worker processes..."
  [[ -n "$W1_PID" ]] && kill "$W1_PID" 2>/dev/null || true
  [[ -n "$W2_PID" ]] && kill "$W2_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

cd "$REPO_ROOT"

echo "[RCE E4] Launching Worker 2 on $NODE2:$W2_PORT..."
srun --nodes=1 --ntasks=1 -w "$NODE2" --exclusive=user \
  "$PYTHON_BIN" -m workers.worker2 \
  --host 0.0.0.0 \
  --port "$W2_PORT" \
  --split-layer "$SPLIT_LAYER" \
  --device "$DEVICE" \
  --epoch 1 \
  > "$RUN_DIR/rce_worker2.log" 2>&1 &
W2_PID=$!

echo "[RCE E4] Launching Worker 1 on $NODE1:$W1_PORT -> $NODE2:$W2_PORT..."
srun --nodes=1 --ntasks=1 -w "$NODE1" --exclusive=user \
  "$PYTHON_BIN" -m workers.worker1 \
  --host 0.0.0.0 \
  --port "$W1_PORT" \
  --worker2-addr "${NODE2}:${W2_PORT}" \
  --split-layer "$SPLIT_LAYER" \
  --device "$DEVICE" \
  --epoch 1 \
  > "$RUN_DIR/rce_worker1.log" 2>&1 &
W1_PID=$!

echo "[RCE E4] Running Coordinator E4 benchmark from $NODE1..."
srun --nodes=1 --ntasks=1 -w "$NODE1" \
  "$PYTHON_BIN" experiments/run_benchmark.py \
  --e4-only \
  --worker1-addr "${NODE1}:${W1_PORT}" \
  --worker2-addr "${NODE2}:${W2_PORT}" \
  --split-layer "$SPLIT_LAYER" \
  --device "$DEVICE" \
  "${EXTRA_BENCH_ARGS[@]}"

echo "[RCE E4] Done! Results saved to results/e4_two_node_summary.csv"
