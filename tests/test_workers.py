import asyncio
import time
import grpc
import pytest

from common.config import load_config
from common.serialization import bytes_to_tensor
from model.baseline import BaselineInference
from proto.generated import inference_pb2, inference_pb2_grpc
from workers.worker1 import Worker1Servicer
from workers.worker2 import Worker2Servicer


@pytest.fixture(scope="module")
def cfg():
    return load_config("config.yaml")


@pytest.fixture(scope="module")
def baseline(cfg):
    return BaselineInference(
        model_name=cfg["model"]["name"],
        dtype=cfg["model"]["dtype"],
    )


async def _start_worker_pair(cfg, w1_q=16, w2_q=16):
    w2_servicer = Worker2Servicer(
        model_name=cfg["model"]["name"],
        split_layer=cfg["model"]["split_layer"],
        dtype=cfg["model"]["dtype"],
        queue_size=w2_q,
    )
    w2_server = grpc.aio.server()
    inference_pb2_grpc.add_Worker2ServiceServicer_to_server(w2_servicer, w2_server)
    w2_port = w2_server.add_insecure_port("127.0.0.1:0")
    await w2_server.start()
    w2_servicer.start_background_loop()

    w1_servicer = Worker1Servicer(
        worker2_addr=f"127.0.0.1:{w2_port}",
        model_name=cfg["model"]["name"],
        split_layer=cfg["model"]["split_layer"],
        dtype=cfg["model"]["dtype"],
        queue_size=w1_q,
    )
    w1_server = grpc.aio.server()
    inference_pb2_grpc.add_Worker1ServiceServicer_to_server(w1_servicer, w1_server)
    w1_port = w1_server.add_insecure_port("127.0.0.1:0")
    await w1_server.start()
    w1_servicer.start_background_loop()

    w1_chan = grpc.aio.insecure_channel(f"127.0.0.1:{w1_port}")
    w2_chan = grpc.aio.insecure_channel(f"127.0.0.1:{w2_port}")
    return (
        w1_servicer,
        w2_servicer,
        w1_server,
        w2_server,
        w1_chan,
        w2_chan,
        inference_pb2_grpc.Worker1ServiceStub(w1_chan),
        inference_pb2_grpc.Worker2ServiceStub(w2_chan),
    )


async def _stop_worker_pair(w1_servicer, w2_servicer, w1_server, w2_server, w1_chan, w2_chan):
    await w1_chan.close()
    await w2_chan.close()
    await w1_servicer.shutdown()
    await w2_servicer.shutdown()
    await w1_server.stop(grace=0.5)
    await w2_server.stop(grace=0.5)


def test_grpc_pipeline_mode_a_and_b_match_baseline(cfg, baseline):
    prompt = "In distributed systems, fault tolerance ensures that"
    max_new_tokens = 10
    ref = baseline.generate_greedy(prompt, max_new_tokens=max_new_tokens, stop_on_eos=False)
    prompt_ids = ref["prompt_ids"]

    async def _run():
        ctx = await _start_worker_pair(cfg)
        w1_srv, w2_srv, w1_s, w2_s, w1_c, w2_c, w1_stub, w2_stub = ctx
        try:
            for req_id, mode in [
                ("req-mode-a", inference_pb2.MODE_COORDINATOR_LOGITS),
                ("req-mode-b", inference_pb2.MODE_WORKER_TOKEN_ID),
            ]:
                gen = list(prompt_ids)
                # Step 0: Prefill
                resp = await w1_stub.RunPipelineStep(
                    inference_pb2.Stage1Request(
                        request_id=req_id,
                        attempt_id="att-1",
                        step_id=0,
                        worker1_epoch=1,
                        worker2_epoch=1,
                        input_ids=prompt_ids,
                        cache_position=0,
                        is_prefill=True,
                        selection_mode=mode,
                    ),
                    timeout=10.0,
                )
                assert resp.status == inference_pb2.STATUS_OK, resp.error_message
                assert resp.activation_payload_bytes > 0
                assert resp.rpc_control_bytes > 0
                assert resp.stage1_compute_ms > 0
                assert resp.stage2_compute_ms > 0

                if mode == inference_pb2.MODE_COORDINATOR_LOGITS:
                    logits = bytes_to_tensor(resp.logits_data, list(resp.tensor_shape), resp.dtype)
                    tok = int(logits.argmax(dim=-1).item())
                else:
                    assert resp.logits_data == b""
                    tok = int(resp.selected_token_id)
                gen.append(tok)

                # Decode steps
                for step in range(1, max_new_tokens):
                    resp = await w1_stub.RunPipelineStep(
                        inference_pb2.Stage1Request(
                            request_id=req_id,
                            attempt_id="att-1",
                            step_id=step,
                            worker1_epoch=1,
                            worker2_epoch=1,
                            input_ids=[tok],
                            cache_position=len(prompt_ids) + step - 1,
                            is_prefill=False,
                            selection_mode=mode,
                        ),
                        timeout=10.0,
                    )
                    assert resp.status == inference_pb2.STATUS_OK, resp.error_message
                    if mode == inference_pb2.MODE_COORDINATOR_LOGITS:
                        logits = bytes_to_tensor(resp.logits_data, list(resp.tensor_shape), resp.dtype)
                        tok = int(logits.argmax(dim=-1).item())
                    else:
                        tok = int(resp.selected_token_id)
                    gen.append(tok)

                assert gen == ref["generated_ids"]

                # HealthCheck shows 1 active entry, then ResetCache clears it
                h1 = await w1_stub.HealthCheck(inference_pb2.HealthRequest())
                h2 = await w2_stub.HealthCheck(inference_pb2.HealthRequest())
                assert h1.ready and h1.active_cache_entries == 1
                assert h2.ready and h2.active_cache_entries == 1

                rc1 = await w1_stub.ResetCache(
                    inference_pb2.ResetCacheRequest(request_id=req_id, attempt_id="att-1", worker_epoch=1)
                )
                rc2 = await w2_stub.ResetCache(
                    inference_pb2.ResetCacheRequest(request_id=req_id, attempt_id="att-1", worker_epoch=1)
                )
                assert rc1.status == inference_pb2.STATUS_OK and rc1.cleared_entries == 1
                assert rc2.status == inference_pb2.STATUS_OK and rc2.cleared_entries == 1
        finally:
            await _stop_worker_pair(w1_srv, w2_srv, w1_s, w2_s, w1_c, w2_c)

    asyncio.run(_run())


def test_independent_worker_epoch_fencing(cfg):
    async def _run():
        ctx = await _start_worker_pair(cfg)
        w1_srv, w2_srv, w1_s, w2_s, w1_c, w2_c, w1_stub, w2_stub = ctx
        try:
            # Advance ONLY Worker 2 epoch to 4
            rc2 = await w2_stub.ResetCache(
                inference_pb2.ResetCacheRequest(request_id="", worker_epoch=4)
            )
            assert rc2.status == inference_pb2.STATUS_OK

            # Worker 1 epoch=1 is fine, but Worker 2 epoch=2 < 4 must reject!
            resp = await w1_stub.RunPipelineStep(
                inference_pb2.Stage1Request(
                    request_id="ep-test",
                    attempt_id="att-1",
                    step_id=0,
                    worker1_epoch=1,
                    worker2_epoch=2,
                    input_ids=[10, 20],
                    cache_position=0,
                    is_prefill=True,
                ),
                timeout=10.0,
            )
            assert resp.status == inference_pb2.STATUS_STALE_EPOCH
            assert resp.worker1_epoch == 1
            assert resp.worker2_epoch == 4

            # Advance Worker 1 epoch to 3; stale worker1_epoch=1 rejects immediately on W1
            await w1_stub.ResetCache(inference_pb2.ResetCacheRequest(request_id="", worker_epoch=3))
            resp2 = await w1_stub.RunPipelineStep(
                inference_pb2.Stage1Request(
                    request_id="ep-test",
                    attempt_id="att-1",
                    step_id=0,
                    worker1_epoch=1,
                    worker2_epoch=4,
                    input_ids=[10, 20],
                    cache_position=0,
                    is_prefill=True,
                ),
                timeout=10.0,
            )
            assert resp2.status == inference_pb2.STATUS_STALE_EPOCH
            assert resp2.worker1_epoch == 3
        finally:
            await _stop_worker_pair(w1_srv, w2_srv, w1_s, w2_s, w1_c, w2_c)

    asyncio.run(_run())


def test_worker_bounded_queue_overload_rejection(cfg, monkeypatch):
    async def _run():
        ctx = await _start_worker_pair(cfg, w1_q=1, w2_q=16)
        w1_srv, w2_srv, w1_s, w2_s, w1_c, w2_c, w1_stub, _ = ctx
        try:
            orig_forward = w1_srv.engine.forward

            def slow_forward(*args, **kwargs):
                time.sleep(0.15)
                return orig_forward(*args, **kwargs)

            monkeypatch.setattr(w1_srv.engine, "forward", slow_forward)

            # Fire 5 concurrent bursts into a queue of maxsize=1
            coros = [
                w1_stub.RunPipelineStep(
                    inference_pb2.Stage1Request(
                        request_id=f"burst-{i}",
                        attempt_id="att-1",
                        step_id=0,
                        worker1_epoch=1,
                        worker2_epoch=1,
                        input_ids=[10, 20],
                        cache_position=0,
                        is_prefill=True,
                        selection_mode=inference_pb2.MODE_WORKER_TOKEN_ID,
                    ),
                    timeout=10.0,
                )
                for i in range(5)
            ]
            resps = await asyncio.gather(*coros)
            statuses = [r.status for r in resps]
            assert inference_pb2.STATUS_OVERLOADED in statuses
            assert inference_pb2.STATUS_OK in statuses
        finally:
            await _stop_worker_pair(w1_srv, w2_srv, w1_s, w2_s, w1_c, w2_c)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Fast offline gRPC worker tests (overlap, idempotency, startup epoch, cancel)
# ---------------------------------------------------------------------------

class _MockStageEngine:
    def __init__(self, is_stage1: bool, delay_s: float = 0.0):
        self.is_stage1 = is_stage1
        self.delay_s = delay_s
        self.caches: dict[tuple[str, str], list[int]] = {}
        self.events: list[tuple[str, str, float]] = []

    def active_entries(self) -> int:
        return len(self.caches)

    def clear(self) -> None:
        self.caches.clear()

    def reset(self, request_id: str, attempt_id: str | None = None) -> int:
        if attempt_id:
            return 1 if self.caches.pop((request_id, attempt_id), None) is not None else 0
        keys = [k for k in self.caches if k[0] == request_id]
        for k in keys:
            self.caches.pop(k, None)
        return len(keys)

    def evict_expired(self) -> int:
        return 0

    def forward(
        self,
        request_id: str,
        attempt_id: str,
        input_ids=None,
        hidden_states=None,
        expected_cache_pos: int | None = None,
        selection_mode: str = "coordinator",
    ):
        import torch

        inp = input_ids if self.is_stage1 else hidden_states
        self.events.append((request_id, "start", time.perf_counter()))
        if self.delay_s > 0:
            time.sleep(self.delay_s)

        key = (request_id, attempt_id)
        hist = self.caches.setdefault(key, [])
        if expected_cache_pos is not None and len(hist) != expected_cache_pos:
            raise ValueError(f"Cache mismatch: expected {expected_cache_pos}, got {len(hist)}")

        if self.is_stage1:
            tokens = inp[0].tolist()
            hist.extend(tokens)
            self.events.append((request_id, "end", time.perf_counter()))
            return torch.tensor([[[float(t), 1.0, 2.0, 3.0] for t in tokens]], dtype=torch.float32)

        seq_len = inp.shape[1]
        last_val = int(round(float(inp[0, -1, 0].item())))
        hist.extend([last_val] * seq_len)
        next_tok = (last_val + len(hist)) % 50
        self.events.append((request_id, "end", time.perf_counter()))
        if selection_mode == "worker":
            return next_tok
        logits = torch.full((1, 64), -10.0, dtype=torch.float32)
        logits[0, next_tok] = 10.0
        return logits


async def _start_mock_worker_pair(
    s1_delay_s: float = 0.0,
    s2_delay_s: float = 0.0,
    w1_epoch: int = 1,
    w2_epoch: int = 1,
):
    s1_engine = _MockStageEngine(is_stage1=True, delay_s=s1_delay_s)
    s2_engine = _MockStageEngine(is_stage1=False, delay_s=s2_delay_s)

    w2_servicer = Worker2Servicer(engine=s2_engine, epoch=w2_epoch, queue_size=16)
    w2_server = grpc.aio.server()
    inference_pb2_grpc.add_Worker2ServiceServicer_to_server(w2_servicer, w2_server)
    w2_port = w2_server.add_insecure_port("127.0.0.1:0")
    await w2_server.start()
    w2_servicer.start_background_loop()

    w1_servicer = Worker1Servicer(
        worker2_addr=f"127.0.0.1:{w2_port}",
        engine=s1_engine,
        epoch=w1_epoch,
        queue_size=16,
    )
    w1_server = grpc.aio.server()
    inference_pb2_grpc.add_Worker1ServiceServicer_to_server(w1_servicer, w1_server)
    w1_port = w1_server.add_insecure_port("127.0.0.1:0")
    await w1_server.start()
    w1_servicer.start_background_loop()

    w1_chan = grpc.aio.insecure_channel(f"127.0.0.1:{w1_port}")
    w2_chan = grpc.aio.insecure_channel(f"127.0.0.1:{w2_port}")
    return (
        s1_engine,
        s2_engine,
        w1_servicer,
        w2_servicer,
        w1_server,
        w2_server,
        w1_chan,
        w2_chan,
        inference_pb2_grpc.Worker1ServiceStub(w1_chan),
        inference_pb2_grpc.Worker2ServiceStub(w2_chan),
    )


def test_offline_true_pipeline_overlap():
    """Verify Stage 1 begins Request B while Stage 2 is still computing Request A."""

    async def _run():
        ctx = await _start_mock_worker_pair(s1_delay_s=0.05, s2_delay_s=0.25)
        s1_eng, s2_eng, w1_srv, w2_srv, w1_s, w2_s, w1_c, w2_c, w1_stub, _ = ctx
        try:
            req_a = inference_pb2.Stage1Request(
                request_id="req-A",
                attempt_id="att-1",
                step_id=0,
                worker1_epoch=1,
                worker2_epoch=1,
                input_ids=[1, 2],
                cache_position=0,
                is_prefill=True,
                selection_mode=inference_pb2.MODE_WORKER_TOKEN_ID,
            )
            req_b = inference_pb2.Stage1Request(
                request_id="req-B",
                attempt_id="att-1",
                step_id=0,
                worker1_epoch=1,
                worker2_epoch=1,
                input_ids=[3, 4],
                cache_position=0,
                is_prefill=True,
                selection_mode=inference_pb2.MODE_WORKER_TOKEN_ID,
            )
            r_a, r_b = await asyncio.gather(
                w1_stub.RunPipelineStep(req_a, timeout=5.0),
                w1_stub.RunPipelineStep(req_b, timeout=5.0),
            )
            assert r_a.status == inference_pb2.STATUS_OK
            assert r_b.status == inference_pb2.STATUS_OK

            # Stage 1 for req-B must finish BEFORE Stage 2 for req-A finishes
            s1_b_end = next(t for rid, ev, t in s1_eng.events if rid == "req-B" and ev == "end")
            s2_a_end = next(t for rid, ev, t in s2_eng.events if rid == "req-A" and ev == "end")
            assert s1_b_end < s2_a_end, "Stage 1 blocked waiting for Stage 2 instead of overlapping!"
        finally:
            await _stop_worker_pair(w1_srv, w2_srv, w1_s, w2_s, w1_c, w2_c)

    asyncio.run(_run())


def test_offline_idempotency_startup_epoch_and_cancel_safety():
    """Verify duplicate retries, conflicting payload rejection, startup epoch, and cancel safety."""

    async def _run():
        ctx = await _start_mock_worker_pair(s1_delay_s=0.05, s2_delay_s=0.05, w1_epoch=1, w2_epoch=5)
        s1_eng, s2_eng, w1_srv, w2_srv, w1_s, w2_s, w1_c, w2_c, w1_stub, _ = ctx
        try:
            # Startup epoch fencing: w2_epoch=3 < 5 rejects immediately
            stale_resp = await w1_stub.RunPipelineStep(
                inference_pb2.Stage1Request(
                    request_id="r-stale",
                    attempt_id="att-1",
                    step_id=0,
                    worker1_epoch=1,
                    worker2_epoch=3,
                    input_ids=[1, 2],
                    cache_position=0,
                    is_prefill=True,
                ),
                timeout=5.0,
            )
            assert stale_resp.status == inference_pb2.STATUS_STALE_EPOCH
            assert stale_resp.worker2_epoch == 5

            # Valid step 0
            req = inference_pb2.Stage1Request(
                request_id="r-dedup",
                attempt_id="att-1",
                step_id=0,
                worker1_epoch=1,
                worker2_epoch=5,
                input_ids=[10, 20],
                cache_position=0,
                is_prefill=True,
                selection_mode=inference_pb2.MODE_WORKER_TOKEN_ID,
            )
            first = await w1_stub.RunPipelineStep(req, timeout=5.0)
            assert first.status == inference_pb2.STATUS_OK

            # Exact duplicate returns identical token without advancing KV cache
            dup = await w1_stub.RunPipelineStep(req, timeout=5.0)
            assert dup.status == inference_pb2.STATUS_OK
            assert dup.selected_token_id == first.selected_token_id
            assert len(s1_eng.caches[("r-dedup", "att-1")]) == 2
            assert len(s2_eng.caches[("r-dedup", "att-1")]) == 2

            # Conflicting payload for the same step_id is rejected
            conflict = inference_pb2.Stage1Request(
                request_id="r-dedup",
                attempt_id="att-1",
                step_id=0,
                worker1_epoch=1,
                worker2_epoch=5,
                input_ids=[99, 88],
                cache_position=0,
                is_prefill=True,
                selection_mode=inference_pb2.MODE_WORKER_TOKEN_ID,
            )
            conflict_resp = await w1_stub.RunPipelineStep(conflict, timeout=5.0)
            assert conflict_resp.status == inference_pb2.STATUS_ERROR

            # Client timeout mid-forward must NOT crash _process_loop
            with pytest.raises(grpc.aio.AioRpcError):
                await w1_stub.RunPipelineStep(
                    inference_pb2.Stage1Request(
                        request_id="r-timeout",
                        attempt_id="att-1",
                        step_id=0,
                        worker1_epoch=1,
                        worker2_epoch=5,
                        input_ids=[5, 6],
                        cache_position=0,
                        is_prefill=True,
                        selection_mode=inference_pb2.MODE_WORKER_TOKEN_ID,
                    ),
                    timeout=0.01,
                )
            await asyncio.sleep(0.15)
            # Subsequent request succeeds cleanly
            after_cancel = await w1_stub.RunPipelineStep(
                inference_pb2.Stage1Request(
                    request_id="r-after-cancel",
                    attempt_id="att-1",
                    step_id=0,
                    worker1_epoch=1,
                    worker2_epoch=5,
                    input_ids=[7, 8],
                    cache_position=0,
                    is_prefill=True,
                    selection_mode=inference_pb2.MODE_WORKER_TOKEN_ID,
                ),
                timeout=5.0,
            )
            assert after_cancel.status == inference_pb2.STATUS_OK
        finally:
            await _stop_worker_pair(w1_srv, w2_srv, w1_s, w2_s, w1_c, w2_c)

    asyncio.run(_run())