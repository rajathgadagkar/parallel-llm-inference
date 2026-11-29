"""Phase 6 Benchmark Suite: E1 (Baseline), E2 (In-Process Split), E3 (Loopback gRPC),
Mode A vs Mode B communication overhead, layer split balance, and live fault recovery.

Usage:
  # Fast smoke benchmark (~1-2 min on CPU):
  .venv/bin/python experiments/run_benchmark.py --quick

  # Full evaluation matrix:
  .venv/bin/python experiments/run_benchmark.py --include-recovery
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import csv
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import time

import grpc
import numpy as np
import torch
import transformers

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.config import load_config
from coordinator.coordinator import Coordinator
from model.baseline import BaselineInference
from model.partition import Stage1Partition, Stage2Partition
from proto.generated import inference_pb2, inference_pb2_grpc

PROMPTS = [
    "In distributed systems, fault tolerance and replication ensure that services remain available when",
    "Pipeline parallelism partitions neural network layers across independent processes so that concurrent requests",
    "Key-value caching accelerates autoregressive language model decoding by storing previously computed attention states",
    "Bounded request queues and explicit backpressure prevent cascading tail latency spikes under heavy load",
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _wait_for_workers(w1_addr: str, w2_addr: str, timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    async with (
        grpc.aio.insecure_channel(w1_addr) as c1,
        grpc.aio.insecure_channel(w2_addr) as c2,
    ):
        s1 = inference_pb2_grpc.Worker1ServiceStub(c1)
        s2 = inference_pb2_grpc.Worker2ServiceStub(c2)
        while time.monotonic() < deadline:
            try:
                h1 = await s1.HealthCheck(inference_pb2.HealthRequest(), timeout=1.0)
                h2 = await s2.HealthCheck(inference_pb2.HealthRequest(), timeout=1.0)
                if h1.ready and h2.ready:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.3)
    raise RuntimeError(f"Workers at {w1_addr} / {w2_addr} did not become ready within {timeout_s}s")


def _spawn_worker_process(
    module: str,
    host: str,
    port: int,
    split_layer: int,
    device: str,
    epoch: int = 1,
    worker2_addr: str | None = None,
) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        module,
        "--host",
        host,
        "--port",
        str(port),
        "--split-layer",
        str(split_layer),
        "--device",
        device,
        "--epoch",
        str(epoch),
    ]
    if worker2_addr is not None:
        cmd.extend(["--worker2-addr", worker2_addr])
    return subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _terminate_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2.0)


def _save_environment_metadata(results_dir: Path, cfg: dict, device: str) -> None:
    meta = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "grpc_version": grpc.__version__,
        "model_name": cfg["model"]["name"],
        "dtype": cfg["model"]["dtype"],
        "device": device,
        "cuda_available": torch.cuda.is_available(),
    }
    (results_dir / "environment.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def run_e1_baseline(
    baseline: BaselineInference,
    prompts: list[str],
    max_new_tokens: int,
) -> tuple[dict, dict[str, list[int]]]:
    """E1: Single-process reference baseline."""
    ref_tokens: dict[str, list[int]] = {}
    ttfts_ms: list[float] = []
    decode_ms: list[float] = []
    total_gen = 0

    wall_t0 = time.perf_counter()
    for p in prompts:
        res = baseline.generate_greedy(p, max_new_tokens=max_new_tokens, stop_on_eos=False)
        ref_tokens[p] = res["generated_ids"]
        ttfts_ms.append(res["ttft_s"] * 1000.0)
        decode_ms.extend(lat * 1000.0 for lat in res["decode_token_latencies_s"])
        total_gen += len(res["new_token_ids"])
    wall_s = time.perf_counter() - wall_t0

    row = {
        "experiment": "E1_baseline",
        "concurrency": len(prompts),
        "split_layer": 0,
        "selection_mode": "baseline",
        "max_new_tokens": max_new_tokens,
        "wall_time_s": round(wall_s, 6),
        "mean_ttft_ms": round(float(np.mean(ttfts_ms)), 3),
        "p50_tpot_ms": round(float(np.percentile(decode_ms, 50)), 3) if decode_ms else 0.0,
        "p95_tpot_ms": round(float(np.percentile(decode_ms, 95)), 3) if decode_ms else 0.0,
        "aggregate_tokens_per_sec": round(total_gen / wall_s, 3) if wall_s > 0 else 0.0,
        "requests_per_sec": round(len(prompts) / wall_s, 3) if wall_s > 0 else 0.0,
        "mean_stage1_compute_ms": 0.0,
        "mean_stage2_compute_ms": 0.0,
        "mean_stage1_queue_wait_ms": 0.0,
        "mean_stage2_queue_wait_ms": 0.0,
        "total_activation_bytes": 0,
        "total_rpc_control_bytes": 0,
        "total_logits_bytes": 0,
        "token_agreement_pct": 100.0,
    }
    return row, ref_tokens


def run_e2_in_process_split(
    cfg: dict,
    tokenizer,
    prompts: list[str],
    ref_tokens: dict[str, list[int]],
    split_layer: int,
    max_new_tokens: int,
    device: str,
) -> dict:
    """E2: Two model partitions in a single process (no gRPC/serialization)."""
    s1 = Stage1Partition(
        cfg["model"]["name"], split_layer=split_layer, device=device, dtype=cfg["model"]["dtype"]
    )
    s2 = Stage2Partition(
        cfg["model"]["name"], split_layer=split_layer, device=device, dtype=cfg["model"]["dtype"]
    )
    ttfts_ms: list[float] = []
    decode_ms: list[float] = []
    s1_ms_list: list[float] = []
    s2_ms_list: list[float] = []
    matches = 0
    total_gen = 0

    wall_t0 = time.perf_counter()
    for idx, p in enumerate(prompts):
        rid = f"e2-{idx}"
        inp = tokenizer(p, return_tensors="pt")["input_ids"]
        gen = inp[0].tolist()

        t_req = time.perf_counter()
        t0 = time.perf_counter()
        h = s1.prefill(rid, "att-1", inp)
        s1_ms_list.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        tok = s2.prefill(rid, "att-1", h, selection_mode="worker")
        s2_ms_list.append((time.perf_counter() - t1) * 1000.0)
        ttfts_ms.append((time.perf_counter() - t_req) * 1000.0)
        gen.append(int(tok))

        for step in range(1, max_new_tokens):
            t_step = time.perf_counter()
            t0 = time.perf_counter()
            h = s1.decode(rid, "att-1", tok)
            s1_ms_list.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            tok = s2.decode(rid, "att-1", h, selection_mode="worker")
            s2_ms_list.append((time.perf_counter() - t1) * 1000.0)
            decode_ms.append((time.perf_counter() - t_step) * 1000.0)
            gen.append(int(tok))

        s1.reset(rid)
        s2.reset(rid)
        total_gen += max_new_tokens
        if gen == ref_tokens[p]:
            matches += 1
    wall_s = time.perf_counter() - wall_t0

    return {
        "experiment": "E2_in_process_split",
        "concurrency": len(prompts),
        "split_layer": split_layer,
        "selection_mode": "worker",
        "max_new_tokens": max_new_tokens,
        "wall_time_s": round(wall_s, 6),
        "mean_ttft_ms": round(float(np.mean(ttfts_ms)), 3),
        "p50_tpot_ms": round(float(np.percentile(decode_ms, 50)), 3) if decode_ms else 0.0,
        "p95_tpot_ms": round(float(np.percentile(decode_ms, 95)), 3) if decode_ms else 0.0,
        "aggregate_tokens_per_sec": round(total_gen / wall_s, 3) if wall_s > 0 else 0.0,
        "requests_per_sec": round(len(prompts) / wall_s, 3) if wall_s > 0 else 0.0,
        "mean_stage1_compute_ms": round(float(np.mean(s1_ms_list)), 3),
        "mean_stage2_compute_ms": round(float(np.mean(s2_ms_list)), 3),
        "mean_stage1_queue_wait_ms": 0.0,
        "mean_stage2_queue_wait_ms": 0.0,
        "total_activation_bytes": 0,
        "total_rpc_control_bytes": 0,
        "total_logits_bytes": 0,
        "token_agreement_pct": round(100.0 * matches / len(prompts), 2),
    }


async def run_e3_grpc_batch(
    cfg: dict,
    tokenizer,
    prompts: list[str],
    ref_tokens: dict[str, list[int]],
    w1_port: int,
    w2_port: int,
    split_layer: int,
    selection_mode: str,
    max_new_tokens: int,
    w1_host: str = "127.0.0.1",
    w2_host: str = "127.0.0.1",
    experiment_prefix: str = "E3_grpc",
) -> dict:
    """E3/E4: Two independent gRPC worker processes (loopback or two-node network)."""
    run_cfg = copy.deepcopy(cfg)
    run_cfg["network"]["worker1_host"] = w1_host
    run_cfg["network"]["worker1_port"] = w1_port
    run_cfg["network"]["worker2_host"] = w2_host
    run_cfg["network"]["worker2_port"] = w2_port
    run_cfg["reliability"]["rpc_deadline_ms"] = 15000

    async with Coordinator(config=run_cfg, tokenizer=tokenizer) as coord:
        await coord.check_health()
        wall_t0 = time.perf_counter()
        outs = await coord.generate_batch(
            prompts,
            max_new_tokens=max_new_tokens,
            stop_on_eos=False,
            selection_mode=selection_mode,
        )
        wall_s = time.perf_counter() - wall_t0
        summary = coord.metrics.summary(wall_time_s=wall_s)

    matches = sum(
        1
        for p, out in zip(prompts, outs)
        if out["status"] == "COMPLETED" and out["generated_ids"] == ref_tokens[p]
    )
    return {
        "experiment": f"{experiment_prefix}_{selection_mode}",
        "concurrency": len(prompts),
        "split_layer": split_layer,
        "selection_mode": selection_mode,
        "max_new_tokens": max_new_tokens,
        "wall_time_s": round(wall_s, 6),
        "mean_ttft_ms": round(summary["mean_ttft_ms"], 3),
        "p50_tpot_ms": round(summary["p50_tpot_ms"], 3),
        "p95_tpot_ms": round(summary["p95_tpot_ms"], 3),
        "aggregate_tokens_per_sec": round(summary["aggregate_tokens_per_sec"], 3),
        "requests_per_sec": round(summary["requests_per_sec"], 3),
        "mean_stage1_compute_ms": round(summary["mean_stage1_compute_ms"], 3),
        "mean_stage2_compute_ms": round(summary["mean_stage2_compute_ms"], 3),
        "mean_stage1_queue_wait_ms": round(summary["mean_stage1_queue_wait_ms"], 3),
        "mean_stage2_queue_wait_ms": round(summary["mean_stage2_queue_wait_ms"], 3),
        "total_activation_bytes": summary["total_activation_bytes"],
        "total_rpc_control_bytes": summary["total_rpc_control_bytes"],
        "total_logits_bytes": summary["total_logits_bytes"],
        "token_agreement_pct": round(100.0 * matches / len(prompts), 2),
    }


async def run_live_recovery_experiment(
    cfg: dict,
    tokenizer,
    prompt: str,
    ref_ids: list[int],
    split_layer: int,
    max_new_tokens: int,
    device: str,
) -> list[dict]:
    """Kill Worker 2 mid-decode via SIGKILL, restart at epoch=2, measure recovery."""
    w1_port, w2_port = _free_port(), _free_port()
    w2_proc = _spawn_worker_process(
        "workers.worker2", "127.0.0.1", w2_port, split_layer, device, epoch=1
    )
    w1_proc = _spawn_worker_process(
        "workers.worker1",
        "127.0.0.1",
        w1_port,
        split_layer,
        device,
        epoch=1,
        worker2_addr=f"127.0.0.1:{w2_port}",
    )
    rows: list[dict] = []
    try:
        await _wait_for_workers(f"127.0.0.1:{w1_port}", f"127.0.0.1:{w2_port}")
        run_cfg = copy.deepcopy(cfg)
        run_cfg["network"]["worker1_host"] = "127.0.0.1"
        run_cfg["network"]["worker1_port"] = w1_port
        run_cfg["network"]["worker2_host"] = "127.0.0.1"
        run_cfg["network"]["worker2_port"] = w2_port
        run_cfg["reliability"]["rpc_deadline_ms"] = 10000
        run_cfg["reliability"]["max_retries"] = 12

        async with Coordinator(
            config=run_cfg, tokenizer=tokenizer, retry_backoff_s=1.0
        ) as coord:
            await coord.check_health()

            # 1. Clean run without failure
            clean = await coord.generate(
                prompt, max_new_tokens=max_new_tokens, stop_on_eos=False, selection_mode="worker"
            )
            rows.append(
                {
                    "scenario": "no_failure",
                    "status": clean["status"],
                    "total_time_s": round(clean["total_time_s"], 4),
                    "recovery_time_s": 0.0,
                    "retry_count": clean["retry_count"],
                    "token_agreement": clean["generated_ids"] == ref_ids,
                }
            )

            # 2. Live SIGKILL on Worker 2 after 3 committed tokens, then restart at epoch=2
            crash_event = asyncio.Event()
            orig_commit = coord.request_manager.commit_step

            def _hook(*args, **kwargs):
                rec = orig_commit(*args, **kwargs)
                if len(rec.committed_tokens) == 3 and not crash_event.is_set():
                    crash_event.set()
                return rec

            coord.request_manager.commit_step = _hook

            async def _kill_and_restart_w2():
                nonlocal w2_proc
                await crash_event.wait()
                os.kill(w2_proc.pid, signal.SIGKILL)
                w2_proc.wait(timeout=3.0)
                w2_proc = _spawn_worker_process(
                    "workers.worker2", "127.0.0.1", w2_port, split_layer, device, epoch=2
                )
                await _wait_for_workers(f"127.0.0.1:{w1_port}", f"127.0.0.1:{w2_port}")

            killer = asyncio.create_task(_kill_and_restart_w2())
            recovered = await coord.generate(
                prompt, max_new_tokens=max_new_tokens, stop_on_eos=False, selection_mode="worker"
            )
            await killer

            rows.append(
                {
                    "scenario": "worker2_sigkill_mid_decode",
                    "status": recovered["status"],
                    "total_time_s": round(recovered["total_time_s"], 4),
                    "recovery_time_s": round(recovered["recovery_time_s"], 4),
                    "retry_count": recovered["retry_count"],
                    "token_agreement": recovered["generated_ids"] == ref_ids,
                }
            )
    finally:
        _terminate_proc(w1_proc)
        _terminate_proc(w2_proc)

    return rows


def _parse_host_port(addr: str) -> tuple[str, int]:
    host, port_s = addr.rsplit(":", 1)
    return host, int(port_s)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Parallel LLM Inference benchmarks")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--quick", action="store_true", help="Run a fast smoke matrix")
    parser.add_argument("--include-recovery", action="store_true", help="Run live SIGKILL recovery")
    parser.add_argument("--e4-only", action="store_true", help="Benchmark external two-node workers")
    parser.add_argument("--worker1-addr", type=str, default="127.0.0.1:50051")
    parser.add_argument("--worker2-addr", type=str, default="127.0.0.1:50052")
    parser.add_argument("--split-layer", type=int, default=3)
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = REPO_ROOT / args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    _save_environment_metadata(results_dir, cfg, args.device)

    concurrencies = [1, 2, 4]
    max_new_tokens = 12 if args.quick else 24
    splits = [3] if args.quick else [2, 3, 4]
    modes = ["coordinator", "worker"]

    print(f"Loading baseline model ({cfg['model']['name']}) on {args.device}...")
    baseline = BaselineInference(
        model_name=cfg["model"]["name"], device=args.device, dtype=cfg["model"]["dtype"]
    )
    # Warm-up
    _ = baseline.generate_greedy(PROMPTS[0], max_new_tokens=4, stop_on_eos=False)

    summary_rows: list[dict] = []
    ref_tokens_all: dict[str, list[int]] = {}

    # E1: Baseline across concurrencies
    for c in concurrencies:
        batch = PROMPTS[:c]
        print(f"[E1 Baseline] concurrency={c}, max_new_tokens={max_new_tokens}...")
        row, refs = run_e1_baseline(baseline, batch, max_new_tokens)
        ref_tokens_all.update(refs)
        summary_rows.append(row)

    if args.e4_only:
        w1_host, w1_port = _parse_host_port(args.worker1_addr)
        w2_host, w2_port = _parse_host_port(args.worker2_addr)
        print(f"[E4 RCE] Waiting for workers at {args.worker1_addr} and {args.worker2_addr}...")
        asyncio.run(_wait_for_workers(args.worker1_addr, args.worker2_addr, timeout_s=120.0))
        asyncio.run(
            run_e3_grpc_batch(
                cfg,
                baseline.tokenizer,
                [PROMPTS[0]],
                ref_tokens_all,
                w1_port,
                w2_port,
                args.split_layer,
                "worker",
                4,
                w1_host=w1_host,
                w2_host=w2_host,
                experiment_prefix="E4_rce",
            )
        )
        for mode in modes:
            for c in concurrencies:
                batch = PROMPTS[:c]
                print(f"[E4 RCE] split={args.split_layer}, mode={mode}, concurrency={c}...")
                row = asyncio.run(
                    run_e3_grpc_batch(
                        cfg,
                        baseline.tokenizer,
                        batch,
                        ref_tokens_all,
                        w1_port,
                        w2_port,
                        args.split_layer,
                        mode,
                        max_new_tokens,
                        w1_host=w1_host,
                        w2_host=w2_host,
                        experiment_prefix="E4_rce",
                    )
                )
                summary_rows.append(row)
        e4_csv = results_dir / "e4_two_node_summary.csv"
        with open(e4_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Saved E4 two-node summary to {e4_csv}")
        return

    # E2: In-process split (split=3) across concurrencies
    for c in concurrencies:
        batch = PROMPTS[:c]
        print(f"[E2 In-Process Split] split=3, concurrency={c}...")
        summary_rows.append(
            run_e2_in_process_split(
                cfg, baseline.tokenizer, batch, ref_tokens_all, 3, max_new_tokens, args.device
            )
        )

    # E3: Independent gRPC worker processes
    for split in splits:
        w1_port, w2_port = _free_port(), _free_port()
        print(f"[E3 gRPC] Spawning Worker 1 & Worker 2 (split={split})...")
        w2_proc = _spawn_worker_process(
            "workers.worker2", "127.0.0.1", w2_port, split, args.device, epoch=1
        )
        w1_proc = _spawn_worker_process(
            "workers.worker1",
            "127.0.0.1",
            w1_port,
            split,
            args.device,
            epoch=1,
            worker2_addr=f"127.0.0.1:{w2_port}",
        )
        try:
            asyncio.run(_wait_for_workers(f"127.0.0.1:{w1_port}", f"127.0.0.1:{w2_port}"))
            # Warm-up RPC
            asyncio.run(
                run_e3_grpc_batch(
                    cfg, baseline.tokenizer, [PROMPTS[0]], ref_tokens_all, w1_port, w2_port, split, "worker", 4
                )
            )

            split_concurrencies = concurrencies if split == 3 else [2]
            split_modes = modes if split == 3 else ["worker"]
            for mode in split_modes:
                for c in split_concurrencies:
                    batch = PROMPTS[:c]
                    print(f"[E3 gRPC] split={split}, mode={mode}, concurrency={c}...")
                    row = asyncio.run(
                        run_e3_grpc_batch(
                            cfg,
                            baseline.tokenizer,
                            batch,
                            ref_tokens_all,
                            w1_port,
                            w2_port,
                            split,
                            mode,
                            max_new_tokens,
                        )
                    )
                    summary_rows.append(row)
        finally:
            _terminate_proc(w1_proc)
            _terminate_proc(w2_proc)

    summary_csv = results_dir / "benchmark_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved benchmark summary to {summary_csv}")

    if args.include_recovery:
        print("[Recovery] Running live Worker 2 SIGKILL + restart + replay benchmark...")
        rec_rows = asyncio.run(
            run_live_recovery_experiment(
                cfg,
                baseline.tokenizer,
                PROMPTS[0],
                ref_tokens_all[PROMPTS[0]],
                split_layer=3,
                max_new_tokens=max_new_tokens,
                device=args.device,
            )
        )
        rec_csv = results_dir / "recovery_results.csv"
        with open(rec_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rec_rows[0].keys()))
            writer.writeheader()
            writer.writerows(rec_rows)
        print(f"Saved recovery results to {rec_csv}")


if __name__ == "__main__":
    main()
