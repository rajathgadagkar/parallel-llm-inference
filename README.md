# Parallel LLM Inference

A two-worker pipeline-parallel inference serving engine for small pretrained decoder-only language models, focused on inter-process activation transfer, per-request KV-cache isolation, concurrent scheduling, backpressure, and fault recovery.

## Research Question

> **How effectively can a two-stage distributed inference pipeline improve aggregate LLM serving throughput under concurrent workloads, and what are the resulting costs in latency, communication, resource utilization, and fault recovery?**

Key questions this project investigates:
- Does partitioning a small causal LM across two processes improve throughput over single-process inference, and how does that change with concurrency?
- How should Transformer layers be balanced between Worker 1 (embeddings + early layers) and Worker 2 (remaining layers + layer norm + LM head)?
- How much overhead comes from activation serialization vs. returning full vocabulary logits?
- How can concurrent requests overlap across stages without corrupting KV caches or emitting duplicate/out-of-order tokens under worker failures?

## System Architecture

The system consists of a **Coordinator** and two independent **Worker** processes communicating over gRPC/TCP. Worker 1 streams hidden-state activations directly to Worker 2 rather than relaying intermediate tensors back through the coordinator, and releases its Stage 1 compute loop before awaiting Worker 2 so Stage 1 can immediately start the next queued request while Stage 2 executes.

```mermaid
flowchart LR
    Client["Client / Benchmark Driver"] -->|Prompt| Coord["Coordinator<br/>Tokenizer, Scheduler, Request State,<br/>Token Selection, Metrics"]
    Coord -->|Prompt / next token + metadata| W1["Worker 1<br/>Embeddings + Layers 0..k-1<br/>Local KV Cache"]
    W1 -->|Hidden-state activation + metadata| W2["Worker 2<br/>Layers k..L-1 + LayerNorm + LM Head<br/>Local KV Cache"]
    W2 -->|Logits or selected token ID| W1
    W1 -->|Step result + timings + bytes| Coord
    Coord -->|Generated text / tokens| Client
```

| Component | Responsibilities |
| --- | --- |
| **Coordinator** | Request IDs, tokenization, admission control, request state machine, ordered token commits, gRPC deadlines, epoch sync, retries/replay, CSV metrics |
| **Worker 1** | Token & position embeddings, initial Transformer layers, local KV cache, bounded queue, deduplication cache, activation serialization, non-blocking RPC to Worker 2 |
| **Worker 2** | Remaining Transformer layers, local KV cache, bounded queue, deduplication cache, final layer norm, LM head projection, logits or greedy next-token selection |

## Model & Partitioning

- **Default checkpoint**: `distilbert/distilgpt2` (88.2M parameters, 6 Transformer layers, hidden size 768, 12 attention heads, vocab size 50,257, max context 1,024 tokens, FP32).
- **Layer splits**: Supports configurable `split_layer` (`2+4`, `3+3`, `4+2`) via `config.yaml` or `--split-layer`.
- **Custom partition adapter**: `Stage1Partition` and `Stage2Partition` (`model/partition.py`) encapsulate `prefill`, `decode`, `forward`, `reset`, `clear`, and `evict_expired` instead of `model.generate()`, maintaining isolated per-`(request_id, attempt_id)` `DynamicCache` state.
- **Token-selection modes**:
  - **Mode A (`coordinator`)**: Worker 2 returns full vocabulary logits (~196 KiB in FP32 per step) and the coordinator runs greedy `argmax`.
  - **Mode B (`worker`)**: Worker 2 computes greedy `argmax` locally and returns only the selected token ID, cutting return logits payload to 0 bytes.

## Concurrency, Caching & Flow Control

- **Iteration-level pipelining**: Independent requests interleave across Worker 1 and Worker 2 so Worker 1 processes Request B while Worker 2 finishes Request A (verified in `tests/test_workers.py::test_offline_true_pipeline_overlap`).
- **AsyncIO + non-blocking execution**: Both workers run `grpc.aio` servers with bounded `asyncio.Queue` instances and offload blocking PyTorch forward passes to a `ThreadPoolExecutor`.
- **Per-request KV-cache isolation**: Each worker stores KV-cache state only for its own layers, keyed by `(request_id, attempt_id)`, with TTL eviction and explicit `ResetCache` cleanup upon request completion or recovery.
- **Bounded queues & backpressure**: Explicit queue limits at both workers (`STATUS_OVERLOADED`) and `max_concurrent_requests` admission control at the coordinator (`OverloadError`) prevent unbounded memory growth.

## Fault Tolerance & Recovery

The system provides **at-least-once RPC execution with idempotent worker handling and exactly-once ordered token commitment at the coordinator**.

Every pipeline RPC carries:
- `request_id` — unique inference request identifier
- `attempt_id` — current execution/replay attempt
- `step_id` — prefill (`0`), decode (`>= 1`), or replay (`-1`) step index
- `worker1_epoch` & `worker2_epoch` — independent active worker incarnations for stale-response fencing

```mermaid
stateDiagram-v2
    [*] --> CREATED
    CREATED --> PREFILLING
    PREFILLING --> ACTIVE: Prefill committed
    ACTIVE --> ACTIVE: Decode step committed
    PREFILLING --> REPLAYING: Worker failure / uncertain state
    ACTIVE --> REPLAYING: Worker failure / uncertain state
    REPLAYING --> ACTIVE: Caches rebuilt
    ACTIVE --> COMPLETED: EOS / max tokens
    REPLAYING --> FAILED: Retry budget exhausted
    ACTIVE --> FAILED: Retry budget exhausted
```

On worker crash (`SIGKILL`), timeout, or epoch mismatch:
1. Restart the failed worker with an incremented `--epoch` so stale in-flight RPCs are immediately rejected (`STATUS_STALE_EPOCH`).
2. Coordinator refreshes active worker epochs via `HealthCheck`, increments `attempt_id`, and calls `ResetCache` on **both** workers.
3. Coordinator replays `prompt + committed_tokens[:-1]` (suppressing replay output) to rebuild consistent KV caches across both workers.
4. Coordinator resumes decoding from the next uncommitted step, or transitions to `FAILED` if `max_retries` is exhausted.

## Implementation Status

| Phase | Milestone | Status |
| --- | --- | --- |
| **Phase 0** | Environment, hardware check, checkpoint verification | Complete |
| **Phase 1** | Single-process greedy baseline, config loader, tensor codec | Complete |
| **Phase 2** | In-process two-partition model + isolated KV caches + parity tests | Complete |
| **Phase 3** | Frozen Protobuf contract + independent `grpc.aio` Worker 1 & Worker 2 | Complete |
| **Phase 4** | Async Coordinator, bounded queues, backpressure, true pipeline overlap | Complete |
| **Phase 5** | Dual-worker epoch fencing, step deduplication, live `SIGKILL` recovery & scripts | Complete |
| **Phase 6** | E1/E2/E3 benchmarks, `2+4 / 3+3 / 4+2` split sweep, Mode A vs. B, plots | Complete |

## Verified Experimental Results

Measured on Apple Silicon ARM64 (8 CPU cores, macOS, Python 3.12.2, PyTorch 2.15.0, Transformers 5.24.1, gRPC 1.85.4, `distilbert/distilgpt2`, FP32, 24 generated tokens per request, loopback TCP). Full raw CSVs and environment metadata are generated in `results/`.

### Throughput & Latency Scaling (`3+3` Split)

| Concurrency | E1 Baseline (tok/s) | E3 gRPC Mode A (tok/s) | E3 gRPC Mode B (tok/s) | Speedup vs. E1 | Token Agreement |
| --- | --- | --- | --- | --- | --- |
| 1 | 39.12 | 30.45 | 30.29 | 0.77×–0.78× | 100% |
| 2 | 34.12 | 49.36 | 50.68 | **1.45×–1.49×** | 100% |
| 4 | 33.68 | 52.21 | 51.78 | **1.54×–1.55×** | 100% |

### Layer Partition Balance (`2+4` vs. `3+3` vs. `4+2`, Concurrency = 2, Mode B)

| Split (W1 + W2) | Stage 1 Compute | Stage 2 Compute | Stage 2 Queue Wait | p50 TPOT | Throughput |
| --- | --- | --- | --- | --- | --- |
| `2+4` | 8.08 ms | 25.52 ms | 12.85 ms | 53.45 ms | 37.52 tok/s |
| `3+3` | 11.38 ms | 17.96 ms | 4.76 ms | 36.74 ms | 50.68 tok/s |
| **`4+2`** | **15.27 ms** | **14.51 ms** | **0.78 ms** | **33.86 ms** | **54.51 tok/s** |

An equal layer count (`3+3`) leaves Worker 2 heavier due to `ln_f` and the 50,257-vocabulary `lm_head` projection. Moving one layer to Worker 1 (`4+2`) balances both stages within **0.76 ms**, cuts Stage 2 queue wait by **6.1×**, and delivers **1.60× higher throughput** than E1 Baseline (`34.12 tok/s`).

### Communication Overhead (Concurrency = 4, 24 Tokens)

- **Activation payload**: 482.3 KB (`482,304 B`)
- **RPC control bytes**: 18.6 KB (Mode A) / 17.6 KB (Mode B)
- **Returned logits payload**: **19.30 MB** (`19,298,688 B`, 40× larger than activations) in Mode A vs. **0 B** in Mode B (**97.5% reduction** in total transferred bytes)

### Live `SIGKILL` Fault Recovery

| Scenario | Status | Total Latency | Final Replay Time | Retries | Token Agreement |
| --- | --- | --- | --- | --- | --- |
| `no_failure` | `COMPLETED` | 0.90 s | 0.00 s | 0 | **True** |
| `worker2_sigkill_mid_decode` | `COMPLETED` | 11.03 s | 1.09 s | 10 | **True** |

## Repository Structure

```text
parallel-llm-inference/
├── coordinator/
│   ├── coordinator.py          # Async gRPC Coordinator, Mode A/B, epoch fencing, replay
│   ├── request_manager.py      # Request state machine, admission control, ordered commits
│   └── metrics.py              # TTFT/TPOT/throughput/byte aggregation & CSV export
├── workers/
│   ├── worker1.py              # Stage 1 gRPC server (bounded queue, dedup, non-blocking W2 RPC)
│   └── worker2.py              # Stage 2 gRPC server (bounded queue, dedup, Mode A/B)
├── model/
│   ├── baseline.py             # Single-process greedy baseline with CUDA/MPS sync
│   └── partition.py            # Stage1Partition & Stage2Partition with isolated DynamicCache
├── proto/
│   ├── inference.proto         # gRPC service & message schema
│   └── generated/              # Compiled protobuf/gRPC Python stubs
├── common/
│   ├── config.py               # Validated YAML config loader
│   └── serialization.py        # Contiguous tensor <-> raw bytes codec with validation
├── tests/                      # 40 automated tests (baseline, config, codec, partition, workers, coordinator, E2E)
├── experiments/
│   ├── run_benchmark.py        # E1/E2/E3 benchmark matrix + live SIGKILL recovery runner
│   └── plot_results.py         # Matplotlib figure generator (results/plots/)
├── scripts/
│   ├── gen_proto.py            # Compiles proto/inference.proto with package-relative imports
│   ├── start_workers.sh        # Launches independent Worker 1 & Worker 2 processes
│   ├── stop_workers.sh         # Cleanly stops both worker processes
│   └── inject_failure.sh       # Sends SIGKILL to a worker and restarts it with epoch+1
├── .github/workflows/ci.yml    # GitHub Actions CI (proto check + 40 pytest tests)
├── results/                    # Raw CSV outputs, environment.json, and plots (gitignored)
├── config.yaml
├── report.pdf                  # Final project report (Team 62)
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Setup Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Automated Test Suite (40 Tests)

```bash
.venv/bin/pytest -v
```

### 3. Launch Workers & Inject Live Failures

```bash
# Start Worker 1 (port 50051) and Worker 2 (port 50052)
./scripts/start_workers.sh --split-layer 4 --device cpu

# Simulate a live Worker 2 crash (SIGKILL) and epoch-incremented restart
./scripts/inject_failure.sh worker2 --delay 0.5 --restart-delay 1.0

# Stop both workers
./scripts/stop_workers.sh
```

### 4. Run Benchmarks & Generate Plots

```bash
# Quick smoke benchmark (~1-2 min)
.venv/bin/python experiments/run_benchmark.py --quick --include-recovery

# Full evaluation matrix (E1/E2/E3, 2+4 / 3+3 / 4+2 splits, Mode A/B, live SIGKILL recovery)
.venv/bin/python experiments/run_benchmark.py --include-recovery

# Generate all 5 Matplotlib plots in results/plots/
.venv/bin/python experiments/plot_results.py
```

### 5. Recompile Protobuf Stubs (if editing `proto/inference.proto`)

```bash
.venv/bin/python scripts/gen_proto.py
```

## Contributors

- **Rajath Gadagkar** — [rajathgadagkar@gmail.com](mailto:rajathgadagkar@gmail.com)
- **Sai Kiran** — [skn054@gmail.com](mailto:skn054@gmail.com)
