import argparse
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import time
import grpc

from common.config import load_config
from common.serialization import bytes_to_tensor, tensor_to_bytes
from model.partition import Stage2Partition
from proto.generated import inference_pb2, inference_pb2_grpc


def _resolve_future(fut: asyncio.Future, value) -> None:
    if not fut.done():
        fut.set_result(value)


def _activation_fingerprint(request) -> tuple[tuple[int, ...], str, bytes]:
    digest = hashlib.blake2b(request.activation_data, digest_size=16).digest()
    return (tuple(int(d) for d in request.tensor_shape), request.dtype, digest)


class Worker2Servicer(inference_pb2_grpc.Worker2ServiceServicer):
    def __init__(
        self,
        model_name: str = "distilbert/distilgpt2",
        split_layer: int = 3,
        dtype: str = "float32",
        device: str = "cpu",
        ttl_seconds: float = 300.0,
        queue_size: int = 16,
        exec_workers: int = 1,
        epoch: int = 1,
        max_dedup_entries: int = 256,
        engine: Stage2Partition | None = None,
    ):
        if epoch < 1:
            raise ValueError(f"epoch must be >= 1, got {epoch}")
        self.engine = (
            engine
            if engine is not None
            else Stage2Partition(
                model_name=model_name,
                split_layer=split_layer,
                device=device,
                dtype=dtype,
                ttl_seconds=ttl_seconds,
            )
        )
        self.current_epoch = epoch
        self._max_dedup_entries = max_dedup_entries
        # (request_id, attempt_id, step_id) -> (activation_fingerprint, cached Stage2Response)
        self._dedup_cache: OrderedDict[
            tuple[str, str, int],
            tuple[tuple[tuple[int, ...], str, bytes], inference_pb2.Stage2Response],
        ] = OrderedDict()

        self._queue: asyncio.Queue = asyncio.Queue(maxsize=queue_size)
        self._executor = ThreadPoolExecutor(max_workers=exec_workers)
        self._worker_task: asyncio.Task | None = None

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
        self._executor.shutdown(wait=False)

    def _record_dedup(
        self,
        dedup_key: tuple[str, str, int],
        fingerprint: tuple[tuple[int, ...], str, bytes],
        response: inference_pb2.Stage2Response,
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
        hidden_states = bytes_to_tensor(
            request.activation_data,
            list(request.tensor_shape),
            request.dtype,
        )
        mode_str = (
            "worker"
            if request.selection_mode == inference_pb2.MODE_WORKER_TOKEN_ID
            else "coordinator"
        )
        result = self.engine.forward(
            request_id=request.request_id,
            attempt_id=request.attempt_id,
            hidden_states=hidden_states,
            expected_cache_pos=request.cache_position,
            selection_mode=mode_str,
        )
        compute_ms = (time.perf_counter() - t0) * 1000.0
        if mode_str == "worker":
            return None, [], "", int(result), compute_ms
        logits_bytes, shape, dtype_str = tensor_to_bytes(result)
        return logits_bytes, shape, dtype_str, 0, compute_ms

    async def _process_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            request, enqueue_t, fut = await self._queue.get()
            try:
                queue_wait_ms = (time.perf_counter() - enqueue_t) * 1000.0
                if fut.done():
                    continue

                if request.worker_epoch < self.current_epoch:
                    _resolve_future(
                        fut,
                        inference_pb2.Stage2Response(
                            request_id=request.request_id,
                            attempt_id=request.attempt_id,
                            step_id=request.step_id,
                            worker_epoch=self.current_epoch,
                            status=inference_pb2.STATUS_STALE_EPOCH,
                            error_message=f"Stale epoch {request.worker_epoch} < {self.current_epoch}",
                            stage2_queue_wait_ms=queue_wait_ms,
                        ),
                    )
                    continue

                dedup_key = (request.request_id, request.attempt_id, int(request.step_id))
                fingerprint = _activation_fingerprint(request)
                if dedup_key in self._dedup_cache:
                    cached_fp, cached_resp = self._dedup_cache[dedup_key]
                    if cached_fp == fingerprint:
                        _resolve_future(fut, cached_resp)
                    else:
                        _resolve_future(
                            fut,
                            inference_pb2.Stage2Response(
                                request_id=request.request_id,
                                attempt_id=request.attempt_id,
                                step_id=request.step_id,
                                worker_epoch=self.current_epoch,
                                status=inference_pb2.STATUS_ERROR,
                                error_message=f"Conflicting activation for duplicate step {dedup_key}",
                                stage2_queue_wait_ms=queue_wait_ms,
                            ),
                        )
                    continue

                try:
                    logits_bytes, shape, dtype_str, token_id, compute_ms = (
                        await loop.run_in_executor(
                            self._executor, self._run_forward_sync, request
                        )
                    )
                    resp = inference_pb2.Stage2Response(
                        request_id=request.request_id,
                        attempt_id=request.attempt_id,
                        step_id=request.step_id,
                        worker_epoch=self.current_epoch,
                        tensor_shape=shape,
                        dtype=dtype_str,
                        logits_data=logits_bytes or b"",
                        selected_token_id=token_id,
                        status=inference_pb2.STATUS_OK,
                        stage2_compute_ms=compute_ms,
                        stage2_queue_wait_ms=queue_wait_ms,
                    )
                    self._record_dedup(dedup_key, fingerprint, resp)
                    _resolve_future(fut, resp)
                except ValueError as e:
                    status = (
                        inference_pb2.STATUS_CACHE_MISMATCH
                        if "Cache mismatch" in str(e)
                        else inference_pb2.STATUS_ERROR
                    )
                    _resolve_future(
                        fut,
                        inference_pb2.Stage2Response(
                            request_id=request.request_id,
                            attempt_id=request.attempt_id,
                            step_id=request.step_id,
                            worker_epoch=self.current_epoch,
                            status=status,
                            error_message=str(e),
                            stage2_queue_wait_ms=queue_wait_ms,
                        ),
                    )
                except Exception as e:
                    _resolve_future(
                        fut,
                        inference_pb2.Stage2Response(
                            request_id=request.request_id,
                            attempt_id=request.attempt_id,
                            step_id=request.step_id,
                            worker_epoch=self.current_epoch,
                            status=inference_pb2.STATUS_ERROR,
                            error_message=str(e),
                            stage2_queue_wait_ms=queue_wait_ms,
                        ),
                    )
            finally:
                self._queue.task_done()

    async def RunStage2(self, request, context):
        self.start_background_loop()
        if request.worker_epoch < self.current_epoch:
            return inference_pb2.Stage2Response(
                request_id=request.request_id,
                attempt_id=request.attempt_id,
                step_id=request.step_id,
                worker_epoch=self.current_epoch,
                status=inference_pb2.STATUS_STALE_EPOCH,
                error_message=f"Stale epoch {request.worker_epoch} < {self.current_epoch}",
            )
        if request.worker_epoch > self.current_epoch:
            self.current_epoch = request.worker_epoch

        # Fast-path idempotent check before queueing
        dedup_key = (request.request_id, request.attempt_id, int(request.step_id))
        fingerprint = _activation_fingerprint(request)
        if dedup_key in self._dedup_cache:
            cached_fp, cached_resp = self._dedup_cache[dedup_key]
            if cached_fp == fingerprint:
                return cached_resp
            return inference_pb2.Stage2Response(
                request_id=request.request_id,
                attempt_id=request.attempt_id,
                step_id=request.step_id,
                worker_epoch=self.current_epoch,
                status=inference_pb2.STATUS_ERROR,
                error_message=f"Conflicting activation for duplicate step {dedup_key}",
            )

        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        try:
            self._queue.put_nowait((request, time.perf_counter(), fut))
        except asyncio.QueueFull:
            return inference_pb2.Stage2Response(
                request_id=request.request_id,
                attempt_id=request.attempt_id,
                step_id=request.step_id,
                worker_epoch=self.current_epoch,
                status=inference_pb2.STATUS_OVERLOADED,
                error_message="Worker 2 bounded queue full",
            )
        return await fut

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
    cfg: dict,
    queue_size: int | None = None,
    epoch: int = 1,
    split_layer: int | None = None,
    device: str = "cpu",
) -> None:
    effective_split = split_layer if split_layer is not None else cfg["model"]["split_layer"]
    servicer = Worker2Servicer(
        model_name=cfg["model"]["name"],
        split_layer=effective_split,
        dtype=cfg["model"]["dtype"],
        device=device,
        ttl_seconds=cfg["reliability"]["cache_ttl_seconds"],
        queue_size=queue_size or cfg["scheduling"]["worker2_queue_size"],
        epoch=epoch,
    )
    server = grpc.aio.server(
        options=[
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ]
    )
    inference_pb2_grpc.add_Worker2ServiceServicer_to_server(servicer, server)
    server.add_insecure_port(f"{host}:{port}")
    await server.start()
    servicer.start_background_loop()
    print(
        f"[Worker 2] Listening on {host}:{port} "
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
    parser = argparse.ArgumentParser(description="Worker 2 gRPC Server (Stage 2)")
    parser.add_argument("--host", type=str, default=cfg["network"]["worker2_host"])
    parser.add_argument("--port", type=int, default=cfg["network"]["worker2_port"])
    parser.add_argument("--queue-size", type=int, default=None)
    parser.add_argument("--epoch", type=int, default=1)
    parser.add_argument("--split-layer", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    asyncio.run(
        serve_async(
            args.host,
            args.port,
            cfg,
            queue_size=args.queue_size,
            epoch=args.epoch,
            split_layer=args.split_layer,
            device=args.device,
        )
    )


if __name__ == "__main__":
    main()
