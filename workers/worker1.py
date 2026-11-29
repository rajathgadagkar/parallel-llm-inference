import argparse
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import time
import grpc
import torch

from common.config import load_config
from common.serialization import tensor_to_bytes
from model.partition import Stage1Partition
from proto.generated import inference_pb2, inference_pb2_grpc


def _resolve_future(fut: asyncio.Future, value) -> None:
    if not fut.done():
        fut.set_result(value)


class Worker1Servicer(inference_pb2_grpc.Worker1ServiceServicer):
    def __init__(
        self,
        worker2_addr: str,
        model_name: str = "distilbert/distilgpt2",
        split_layer: int = 3,
        dtype: str = "float32",
        device: str = "cpu",
        ttl_seconds: float = 300.0,
        queue_size: int = 16,
        default_deadline_s: float = 5.0,
        exec_workers: int = 1,
        epoch: int = 1,
        max_dedup_entries: int = 256,
        engine: Stage1Partition | None = None,
    ):
        if epoch < 1:
            raise ValueError(f"epoch must be >= 1, got {epoch}")
        self.engine = (
            engine
            if engine is not None
            else Stage1Partition(
                model_name=model_name,
                split_layer=split_layer,
                device=device,
                dtype=dtype,
                ttl_seconds=ttl_seconds,
            )
        )
        self.worker2_addr = worker2_addr
        self.default_deadline_s = default_deadline_s
        self.current_epoch = epoch
        self._max_dedup_entries = max_dedup_entries
        # (request_id, attempt_id, step_id) -> (input_ids_tuple, cached Stage1Response)
        self._dedup_cache: OrderedDict[
            tuple[str, str, int], tuple[tuple[int, ...], inference_pb2.Stage1Response]
        ] = OrderedDict()

        self._queue: asyncio.Queue = asyncio.Queue(maxsize=queue_size)
        self._executor = ThreadPoolExecutor(max_workers=exec_workers)
        self._worker_task: asyncio.Task | None = None

        self.channel = grpc.aio.insecure_channel(
            worker2_addr,
            options=[
                ("grpc.max_send_message_length", 64 * 1024 * 1024),
                ("grpc.max_receive_message_length", 64 * 1024 * 1024),
                ("grpc.min_reconnect_backoff_ms", 100),
                ("grpc.max_reconnect_backoff_ms", 500),
            ],
        )
        self.w2_stub = inference_pb2_grpc.Worker2ServiceStub(self.channel)

    def start_background_loop(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._process_loop())

    async def shutdown(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None
        await self.channel.close()
        self._executor.shutdown(wait=False)

    def _record_dedup(
        self,
        dedup_key: tuple[str, str, int],
        fingerprint: tuple[int, ...],
        response: inference_pb2.Stage1Response,
    ) -> None:
        self._dedup_cache[dedup_key] = (fingerprint, response)
        self._dedup_cache.move_to_end(dedup_key)
        while len(self._dedup_cache) > self._max_dedup_entries:
            self._dedup_cache.popitem(last=False)

    def _clear_dedup(self, request_id: str = "", attempt_id: str = "") -> None:
        if not request_id:
            self._dedup_cache.clear()
            return
        to_delete = [
            k
            for k in self._dedup_cache
            if k[0] == request_id and (not attempt_id or k[1] == attempt_id)
        ]
        for k in to_delete:
            self._dedup_cache.pop(k, None)

    def _run_forward_sync(self, request):
        t0 = time.perf_counter()
        input_ids = torch.tensor([list(request.input_ids)], dtype=torch.long)
        hidden_states = self.engine.forward(
            request_id=request.request_id,
            attempt_id=request.attempt_id,
            input_ids=input_ids,
            expected_cache_pos=request.cache_position,
        )
        act_bytes, shape, dtype_str = tensor_to_bytes(hidden_states)
        compute_ms = (time.perf_counter() - t0) * 1000.0
        return act_bytes, shape, dtype_str, compute_ms

    async def _process_loop(self) -> None:
        """Executes ONLY Stage 1 compute so Stage 1 can immediately start the next request
        while previous requests concurrently await Worker 2 in RunPipelineStep."""
        loop = asyncio.get_running_loop()
        while True:
            request, enqueue_t, fut = await self._queue.get()
            try:
                queue_wait_ms = (time.perf_counter() - enqueue_t) * 1000.0
                if fut.done():
                    continue

                if request.worker1_epoch < self.current_epoch:
                    _resolve_future(
                        fut,
                        (
                            "error",
                            inference_pb2.Stage1Response(
                                request_id=request.request_id,
                                attempt_id=request.attempt_id,
                                step_id=request.step_id,
                                worker1_epoch=self.current_epoch,
                                worker2_epoch=request.worker2_epoch,
                                status=inference_pb2.STATUS_STALE_EPOCH,
                                error_message=(
                                    f"Stale Worker1 epoch {request.worker1_epoch} < "
                                    f"{self.current_epoch}"
                                ),
                                stage1_queue_wait_ms=queue_wait_ms,
                            ),
                        ),
                    )
                    continue

                try:
                    act_bytes, shape, dtype_str, s1_compute_ms = await loop.run_in_executor(
                        self._executor, self._run_forward_sync, request
                    )
                    _resolve_future(
                        fut,
                        ("ok", act_bytes, shape, dtype_str, s1_compute_ms, queue_wait_ms),
                    )
                except ValueError as e:
                    status = (
                        inference_pb2.STATUS_CACHE_MISMATCH
                        if "Cache mismatch" in str(e)
                        else inference_pb2.STATUS_ERROR
                    )
                    _resolve_future(
                        fut,
                        (
                            "error",
                            inference_pb2.Stage1Response(
                                request_id=request.request_id,
                                attempt_id=request.attempt_id,
                                step_id=request.step_id,
                                worker1_epoch=self.current_epoch,
                                worker2_epoch=request.worker2_epoch,
                                status=status,
                                error_message=str(e),
                                stage1_queue_wait_ms=queue_wait_ms,
                            ),
                        ),
                    )
                except Exception as e:
                    _resolve_future(
                        fut,
                        (
                            "error",
                            inference_pb2.Stage1Response(
                                request_id=request.request_id,
                                attempt_id=request.attempt_id,
                                step_id=request.step_id,
                                worker1_epoch=self.current_epoch,
                                worker2_epoch=request.worker2_epoch,
                                status=inference_pb2.STATUS_ERROR,
                                error_message=str(e),
                                stage1_queue_wait_ms=queue_wait_ms,
                            ),
                        ),
                    )
            finally:
                self._queue.task_done()

    async def RunPipelineStep(self, request, context):
        self.start_background_loop()
        if request.worker1_epoch < self.current_epoch:
            return inference_pb2.Stage1Response(
                request_id=request.request_id,
                attempt_id=request.attempt_id,
                step_id=request.step_id,
                worker1_epoch=self.current_epoch,
                worker2_epoch=request.worker2_epoch,
                status=inference_pb2.STATUS_STALE_EPOCH,
                error_message=f"Stale Worker1 epoch {request.worker1_epoch} < {self.current_epoch}",
            )
        if request.worker1_epoch > self.current_epoch:
            self.current_epoch = request.worker1_epoch

        if not request.input_ids:
            return inference_pb2.Stage1Response(
                request_id=request.request_id,
                attempt_id=request.attempt_id,
                step_id=request.step_id,
                worker1_epoch=self.current_epoch,
                worker2_epoch=request.worker2_epoch,
                status=inference_pb2.STATUS_ERROR,
                error_message="input_ids cannot be empty",
            )

        if request.is_prefill and request.cache_position != 0:
            return inference_pb2.Stage1Response(
                request_id=request.request_id,
                attempt_id=request.attempt_id,
                step_id=request.step_id,
                worker1_epoch=self.current_epoch,
                worker2_epoch=request.worker2_epoch,
                status=inference_pb2.STATUS_CACHE_MISMATCH,
                error_message=f"Prefill expects cache_position=0, got {request.cache_position}",
            )

        # Idempotent retry check before mutating Stage 1 KV cache
        dedup_key = (request.request_id, request.attempt_id, int(request.step_id))
        fingerprint = tuple(int(x) for x in request.input_ids)
        if dedup_key in self._dedup_cache:
            cached_fp, cached_resp = self._dedup_cache[dedup_key]
            if cached_fp == fingerprint:
                return cached_resp
            return inference_pb2.Stage1Response(
                request_id=request.request_id,
                attempt_id=request.attempt_id,
                step_id=request.step_id,
                worker1_epoch=self.current_epoch,
                worker2_epoch=request.worker2_epoch,
                status=inference_pb2.STATUS_ERROR,
                error_message=f"Conflicting input_ids for duplicate step {dedup_key}",
            )

        remaining = context.time_remaining()
        timeout_s = (
            min(remaining, self.default_deadline_s)
            if remaining is not None
            else self.default_deadline_s
        )
        timeout_s = max(timeout_s, 0.01)

        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        try:
            self._queue.put_nowait((request, time.perf_counter(), fut))
        except asyncio.QueueFull:
            return inference_pb2.Stage1Response(
                request_id=request.request_id,
                attempt_id=request.attempt_id,
                step_id=request.step_id,
                worker1_epoch=self.current_epoch,
                worker2_epoch=request.worker2_epoch,
                status=inference_pb2.STATUS_OVERLOADED,
                error_message="Worker 1 bounded queue full",
            )

        stage1_result = await fut
        if stage1_result[0] == "error":
            return stage1_result[1]

        _, act_bytes, shape, dtype_str, s1_compute_ms, queue_wait_ms = stage1_result

        # Forward activation to Worker 2 concurrently while _process_loop serves the next request
        w2_req = inference_pb2.Stage2Request(
            request_id=request.request_id,
            attempt_id=request.attempt_id,
            step_id=request.step_id,
            worker_epoch=request.worker2_epoch,
            tensor_shape=shape,
            dtype=dtype_str,
            activation_data=act_bytes,
            cache_position=request.cache_position,
            selection_mode=request.selection_mode,
        )

        act_payload_bytes = len(act_bytes)
        control_bytes = request.ByteSize() + (w2_req.ByteSize() - act_payload_bytes)

        remaining_after_s1 = context.time_remaining()
        w2_timeout_s = (
            min(remaining_after_s1, timeout_s) if remaining_after_s1 is not None else timeout_s
        )
        w2_timeout_s = max(w2_timeout_s, 0.01)

        try:
            w2_resp = await self.w2_stub.RunStage2(w2_req, timeout=w2_timeout_s)
            control_bytes += w2_resp.ByteSize() - len(w2_resp.logits_data)
            resp = inference_pb2.Stage1Response(
                request_id=w2_resp.request_id,
                attempt_id=w2_resp.attempt_id,
                step_id=w2_resp.step_id,
                worker1_epoch=self.current_epoch,
                worker2_epoch=w2_resp.worker_epoch,
                tensor_shape=w2_resp.tensor_shape,
                dtype=w2_resp.dtype,
                logits_data=w2_resp.logits_data,
                selected_token_id=w2_resp.selected_token_id,
                status=w2_resp.status,
                error_message=w2_resp.error_message,
                activation_payload_bytes=act_payload_bytes,
                rpc_control_bytes=control_bytes,
                stage1_compute_ms=s1_compute_ms,
                stage1_queue_wait_ms=queue_wait_ms,
                stage2_compute_ms=w2_resp.stage2_compute_ms,
                stage2_queue_wait_ms=w2_resp.stage2_queue_wait_ms,
            )
            if resp.status == inference_pb2.STATUS_OK:
                self._record_dedup(dedup_key, fingerprint, resp)
            return resp
        except grpc.aio.AioRpcError as e:
            return inference_pb2.Stage1Response(
                request_id=request.request_id,
                attempt_id=request.attempt_id,
                step_id=request.step_id,
                worker1_epoch=self.current_epoch,
                worker2_epoch=request.worker2_epoch,
                status=inference_pb2.STATUS_ERROR,
                error_message=f"Worker2 RPC error [{e.code()}]: {e.details()}",
                activation_payload_bytes=act_payload_bytes,
                rpc_control_bytes=control_bytes,
                stage1_compute_ms=s1_compute_ms,
                stage1_queue_wait_ms=queue_wait_ms,
            )

    async def ResetCache(self, request, context):
        if request.worker_epoch < self.current_epoch:
            return inference_pb2.ResetCacheResponse(
                status=inference_pb2.STATUS_STALE_EPOCH,
                error_message=f"Stale epoch {request.worker_epoch} < {self.current_epoch}",
                cleared_entries=0,
            )
        if request.worker_epoch > self.current_epoch:
            self.current_epoch = request.worker_epoch

        if request.request_id == "":
            cleared = self.engine.active_entries()
            self.engine.clear()
            self._clear_dedup()
        else:
            cleared = self.engine.reset(request.request_id, request.attempt_id or None)
            self._clear_dedup(request.request_id, request.attempt_id)

        return inference_pb2.ResetCacheResponse(
            status=inference_pb2.STATUS_OK,
            cleared_entries=cleared,
        )

    async def HealthCheck(self, request, context):
        self.engine.evict_expired()
        return inference_pb2.HealthResponse(
            ready=True,
            worker_epoch=self.current_epoch,
            active_cache_entries=self.engine.active_entries(),
        )


async def serve_async(
    host: str,
    port: int,
    worker2_addr: str,
    cfg: dict,
    queue_size: int | None = None,
    epoch: int = 1,
    split_layer: int | None = None,
    device: str = "cpu",
) -> None:
    effective_split = split_layer if split_layer is not None else cfg["model"]["split_layer"]
    servicer = Worker1Servicer(
        worker2_addr=worker2_addr,
        model_name=cfg["model"]["name"],
        split_layer=effective_split,
        dtype=cfg["model"]["dtype"],
        device=device,
        ttl_seconds=cfg["reliability"]["cache_ttl_seconds"],
        queue_size=queue_size or cfg["scheduling"]["worker1_queue_size"],
        default_deadline_s=cfg["reliability"]["rpc_deadline_ms"] / 1000.0,
        epoch=epoch,
    )
    server = grpc.aio.server(
        options=[
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ]
    )
    inference_pb2_grpc.add_Worker1ServiceServicer_to_server(servicer, server)
    server.add_insecure_port(f"{host}:{port}")
    await server.start()
    servicer.start_background_loop()
    print(
        f"[Worker 1] Listening on {host}:{port} -> Worker 2 at {worker2_addr} "
        f"(split_layer={effective_split}, epoch={epoch}, device={device})",
        flush=True,
    )
    try:
        await server.wait_for_termination()
    finally:
        await servicer.shutdown()
        await server.stop(grace=1.0)


def main():
    cfg = load_config("config.yaml")
    parser = argparse.ArgumentParser(description="Worker 1 gRPC Server (Stage 1)")
    parser.add_argument("--host", type=str, default=cfg["network"]["worker1_host"])
    parser.add_argument("--port", type=int, default=cfg["network"]["worker1_port"])
    parser.add_argument(
        "--worker2-addr",
        type=str,
        default=f"{cfg['network']['worker2_host']}:{cfg['network']['worker2_port']}",
    )
    parser.add_argument("--queue-size", type=int, default=None)
    parser.add_argument("--epoch", type=int, default=1)
    parser.add_argument("--split-layer", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    asyncio.run(
        serve_async(
            args.host,
            args.port,
            args.worker2_addr,
            cfg,
            queue_size=args.queue_size,
            epoch=args.epoch,
            split_layer=args.split_layer,
            device=args.device,
        )
    )


if __name__ == "__main__":
    main()
