"""End-to-end loopback gRPC tests: Coordinator + Worker1Servicer + Worker2Servicer.

Verifies real socket RPC parity (Mode A & Mode B), 4-way concurrent pipelining,
and live mid-decode worker stop/restart with epoch bump and prompt+history replay.
"""

from __future__ import annotations

import asyncio
import copy
import socket
import grpc
import pytest
import torch

from common.config import load_config
from coordinator.coordinator import Coordinator
from model.baseline import BaselineInference
from proto.generated import inference_pb2_grpc
from workers.worker1 import Worker1Servicer
from workers.worker2 import Worker2Servicer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _start_worker2(cfg: dict, port: int, epoch: int = 1):
    srv = Worker2Servicer(
        model_name=cfg["model"]["name"],
        split_layer=cfg["model"]["split_layer"],
        dtype=cfg["model"]["dtype"],
        queue_size=cfg["scheduling"]["worker2_queue_size"],
        epoch=epoch,
    )
    server = grpc.aio.server(
        options=[
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ]
    )
    inference_pb2_grpc.add_Worker2ServiceServicer_to_server(srv, server)
    bound = server.add_insecure_port(f"127.0.0.1:{port}")
    assert bound == port, f"Failed to bind Worker 2 on 127.0.0.1:{port}"
    await server.start()
    srv.start_background_loop()
    return srv, server


async def _start_worker1(cfg: dict, port: int, w2_port: int, epoch: int = 1):
    srv = Worker1Servicer(
        worker2_addr=f"127.0.0.1:{w2_port}",
        model_name=cfg["model"]["name"],
        split_layer=cfg["model"]["split_layer"],
        dtype=cfg["model"]["dtype"],
        queue_size=cfg["scheduling"]["worker1_queue_size"],
        default_deadline_s=cfg["reliability"]["rpc_deadline_ms"] / 1000.0,
        epoch=epoch,
    )
    server = grpc.aio.server(
        options=[
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ]
    )
    inference_pb2_grpc.add_Worker1ServiceServicer_to_server(srv, server)
    bound = server.add_insecure_port(f"127.0.0.1:{port}")
    assert bound == port, f"Failed to bind Worker 1 on 127.0.0.1:{port}"
    await server.start()
    srv.start_background_loop()
    return srv, server


async def _stop_worker(srv, server):
    await srv.shutdown()
    await server.stop(grace=0.5)


def _make_cfg(base_cfg: dict, w1_port: int, w2_port: int) -> dict:
    c = copy.deepcopy(base_cfg)
    c["network"]["worker1_host"] = "127.0.0.1"
    c["network"]["worker1_port"] = w1_port
    c["network"]["worker2_host"] = "127.0.0.1"
    c["network"]["worker2_port"] = w2_port
    c["reliability"]["rpc_deadline_ms"] = 10000
    c["reliability"]["max_retries"] = 5
    return c


@pytest.fixture(scope="module")
def cfg():
    return load_config("config.yaml")


@pytest.fixture(scope="module")
def baseline(cfg):
    return BaselineInference(model_name=cfg["model"]["name"], dtype=cfg["model"]["dtype"])


@pytest.mark.parametrize("selection_mode", ["coordinator", "worker"])
def test_e2e_coordinator_grpc_mode_a_and_b_parity(cfg, baseline, selection_mode):
    prompt = "In distributed systems, fault tolerance ensures that"
    max_new_tokens = 10
    ref = baseline.generate_greedy(
        prompt, max_new_tokens=max_new_tokens, stop_on_eos=False, capture_logits=True
    )

    async def _run():
        w1_port, w2_port = _free_port(), _free_port()
        run_cfg = _make_cfg(cfg, w1_port, w2_port)
        w2_srv, w2_server = await _start_worker2(run_cfg, w2_port, epoch=1)
        w1_srv, w1_server = await _start_worker1(run_cfg, w1_port, w2_port, epoch=1)
        try:
            async with Coordinator(
                config=run_cfg, tokenizer=baseline.tokenizer, retry_backoff_s=0.05
            ) as coord:
                health = await coord.check_health()
                assert health["worker1"]["ready"] and health["worker2"]["ready"]

                out = await coord.generate(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    stop_on_eos=False,
                    capture_logits=(selection_mode == "coordinator"),
                    selection_mode=selection_mode,
                )
                assert out["status"] == "COMPLETED"
                assert out["generated_ids"] == ref["generated_ids"]
                assert out["total_activation_bytes"] > 0
                assert out["total_rpc_control_bytes"] > 0
                if selection_mode == "coordinator":
                    assert out["total_logits_bytes"] > 0
                    for got, exp in zip(out["logits_history"], ref["logits_history"]):
                        assert torch.allclose(got, exp, atol=1e-5)
                else:
                    assert out["total_logits_bytes"] == 0

                # Verify both worker KV caches were cleaned up after completion
                h_after = await coord.check_health()
                assert h_after["worker1"]["active_cache_entries"] == 0
                assert h_after["worker2"]["active_cache_entries"] == 0
        finally:
            await _stop_worker(w1_srv, w1_server)
            await _stop_worker(w2_srv, w2_server)

    asyncio.run(_run())


def test_e2e_coordinator_concurrent_4_requests_grpc(cfg, baseline):
    prompts = [
        "Pipeline parallelism divides transformer layers across",
        "Bounded queues and backpressure prevent overload by",
        "Key-value caching avoids recomputing attention over",
        "Epoch fencing rejects stale worker responses when",
    ]
    refs = [baseline.generate_greedy(p, max_new_tokens=8, stop_on_eos=False) for p in prompts]

    async def _run():
        w1_port, w2_port = _free_port(), _free_port()
        run_cfg = _make_cfg(cfg, w1_port, w2_port)
        w2_srv, w2_server = await _start_worker2(run_cfg, w2_port, epoch=1)
        w1_srv, w1_server = await _start_worker1(run_cfg, w1_port, w2_port, epoch=1)
        try:
            async with Coordinator(
                config=run_cfg, tokenizer=baseline.tokenizer, retry_backoff_s=0.05
            ) as coord:
                outs = await coord.generate_batch(
                    prompts, max_new_tokens=8, stop_on_eos=False, selection_mode="worker"
                )
                for out, ref in zip(outs, refs):
                    assert out["status"] == "COMPLETED"
                    assert out["generated_ids"] == ref["generated_ids"]

                summary = coord.metrics.summary()
                assert summary["completed_requests"] == 4
                assert summary["total_generated_tokens"] == 32
        finally:
            await _stop_worker(w1_srv, w1_server)
            await _stop_worker(w2_srv, w2_server)

    asyncio.run(_run())


def test_e2e_live_worker2_crash_restart_and_replay(cfg, baseline):
    """Stop Worker 2 mid-decode, restart it at epoch=2 with empty cache, verify exact recovery."""
    prompt = "Distributed inference recovery replays committed tokens so"
    max_new_tokens = 10
    ref = baseline.generate_greedy(prompt, max_new_tokens=max_new_tokens, stop_on_eos=False)

    async def _run():
        w1_port, w2_port = _free_port(), _free_port()
        run_cfg = _make_cfg(cfg, w1_port, w2_port)
        w2_srv, w2_server = await _start_worker2(run_cfg, w2_port, epoch=1)
        w1_srv, w1_server = await _start_worker1(run_cfg, w1_port, w2_port, epoch=1)

        restarted = False
        orig_commit = None

        try:
            async with Coordinator(
                config=run_cfg, tokenizer=baseline.tokenizer, retry_backoff_s=0.1
            ) as coord:
                await coord.check_health()

                # Trigger live Worker 2 stop + restart right after step 3 commits
                crash_event = asyncio.Event()
                orig_commit = coord.request_manager.commit_step

                def _hook_commit(*args, **kwargs):
                    rec = orig_commit(*args, **kwargs)
                    if len(rec.committed_tokens) == 3 and not crash_event.is_set():
                        crash_event.set()
                    return rec

                coord.request_manager.commit_step = _hook_commit

                async def _restart_worker2():
                    nonlocal w2_srv, w2_server, restarted
                    await crash_event.wait()
                    await _stop_worker(w2_srv, w2_server)
                    w2_srv, w2_server = await _start_worker2(run_cfg, w2_port, epoch=2)
                    restarted = True

                restart_task = asyncio.create_task(_restart_worker2())
                out = await coord.generate(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    stop_on_eos=False,
                    selection_mode="worker",
                )
                await restart_task

                assert restarted
                assert out["status"] == "COMPLETED"
                assert out["retry_count"] >= 1
                assert coord.worker2_epoch == 2
                assert out["generated_ids"] == ref["generated_ids"]
        finally:
            await _stop_worker(w1_srv, w1_server)
            await _stop_worker(w2_srv, w2_server)

    asyncio.run(_run())
