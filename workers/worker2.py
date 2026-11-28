import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import time
import grpc

from common.config import load_config
from common.serialization import bytes_to_tensor, tensor_to_bytes
from model.partition import Stage2Partition
from proto.generated import inference_pb2, inference_pb2_grpc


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
    ):
        self.engine = Stage2Partition(
            model_name=model_name,
            split_layer=split_layer,
            device=device,
            dtype=dtype,
            ttl_seconds=ttl_seconds,
        )
        self.current_epoch = 1
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=queue_size)
        self._executor = ThreadPoolExecutor(max_workers=exec_workers)
        self._worker_task: asyncio.Task | None = None

    def start_background_loop(self) -> None:
        if self._worker_task is None:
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
                if fut.cancelled():
                    continue

                if request.worker_epoch < self.current_epoch:
                    fut.set_result(
                        inference_pb2.Stage2Response(
                            request_id=request.request_id,
                            attempt_id=request.attempt_id,
                            step_id=request.step_id,
                            worker_epoch=self.current_epoch,
                            status=inference_pb2.STATUS_STALE_EPOCH,
                            error_message=f"Stale epoch {request.worker_epoch} < {self.current_epoch}",
                            stage2_queue_wait_ms=queue_wait_ms,
                        )
                    )
                    continue

                try:
                    logits_bytes, shape, dtype_str, token_id, compute_ms = await loop.run_in_executor(
                        self._executor, self._run_forward_sync, request
                    )
                    fut.set_result(
                        inference_pb2.Stage2Response(
                            request_id=request.request_id,
                            attempt_id=request.attempt_id,
                            step_id=request.step_id,
                            worker_epoch=request.worker_epoch,
                            tensor_shape=shape,
                            dtype=dtype_str,
                            logits_data=logits_bytes or b"",
                            selected_token_id=token_id,
                            status=inference_pb2.STATUS_OK,
                            stage2_compute_ms=compute_ms,
                            stage2_queue_wait_ms=queue_wait_ms,
                        )
                    )
                except ValueError as e:
                    status = (
                        inference_pb2.STATUS_CACHE_MISMATCH
                        if "Cache mismatch" in str(e)
                        else inference_pb2.STATUS_ERROR
                    )
                    fut.set_result(
                        inference_pb2.Stage2Response(
                            request_id=request.request_id,
                            attempt_id=request.attempt_id,
                            step_id=request.step_id,
                            worker_epoch=request.worker_epoch,
                            status=status,
                            error_message=str(e),
                            stage2_queue_wait_ms=queue_wait_ms,
                        )
                    )
                except Exception as e:
                    fut.set_result(
                        inference_pb2.Stage2Response(
                            request_id=request.request_id,
                            attempt_id=request.attempt_id,
                            step_id=request.step_id,
                            worker_epoch=request.worker_epoch,
                            status=inference_pb2.STATUS_ERROR,
                            error_message=str(e),
                            stage2_queue_wait_ms=queue_wait_ms,
                        )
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
        else:
            cleared = self.engine.reset(request.request_id, request.attempt_id or None)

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


async def serve_async(host: str, port: int, cfg: dict, queue_size: int | None = None) -> None:
    servicer = Worker2Servicer(
        model_name=cfg["model"]["name"],
        split_layer=cfg["model"]["split_layer"],
        dtype=cfg["model"]["dtype"],
        ttl_seconds=cfg["reliability"]["cache_ttl_seconds"],
        queue_size=queue_size or cfg["scheduling"]["worker2_queue_size"],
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
    print(f"[Worker 2] Listening on {host}:{port} (split_layer={cfg['model']['split_layer']})", flush=True)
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
    args = parser.parse_args()
    asyncio.run(serve_async(args.host, args.port, cfg, queue_size=args.queue_size))


if __name__ == "__main__":
    main()