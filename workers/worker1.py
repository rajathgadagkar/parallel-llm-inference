import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import time
import grpc
import torch

from common.config import load_config
from common.serialization import tensor_to_bytes
from model.partition import Stage1Partition
from proto.generated import inference_pb2, inference_pb2_grpc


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
    ):
        self.engine = Stage1Partition(
            model_name=model_name,
            split_layer=split_layer,
            device=device,
            dtype=dtype,
            ttl_seconds=ttl_seconds,
        )
        self.worker2_addr = worker2_addr
        self.default_deadline_s = default_deadline_s
        self.current_epoch = 1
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
        await self.channel.close()
        self._executor.shutdown(wait=False)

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
        loop = asyncio.get_running_loop()
        while True:
            request, enqueue_t, timeout_s, fut = await self._queue.get()
            try:
                queue_wait_ms = (time.perf_counter() - enqueue_t) * 1000.0
                if fut.cancelled():
                    continue

                if request.worker1_epoch < self.current_epoch:
                    fut.set_result(
                        inference_pb2.Stage1Response(
                            request_id=request.request_id,
                            attempt_id=request.attempt_id,
                            step_id=request.step_id,
                            worker1_epoch=self.current_epoch,
                            worker2_epoch=request.worker2_epoch,
                            status=inference_pb2.STATUS_STALE_EPOCH,
                            error_message=f"Stale Worker1 epoch {request.worker1_epoch} < {self.current_epoch}",
                            stage1_queue_wait_ms=queue_wait_ms,
                        )
                    )
                    continue

                try:
                    act_bytes, shape, dtype_str, s1_compute_ms = await loop.run_in_executor(
                        self._executor, self._run_forward_sync, request
                    )
                except ValueError as e:
                    status = (
                        inference_pb2.STATUS_CACHE_MISMATCH
                        if "Cache mismatch" in str(e)
                        else inference_pb2.STATUS_ERROR
                    )
                    fut.set_result(
                        inference_pb2.Stage1Response(
                            request_id=request.request_id,
                            attempt_id=request.attempt_id,
                            step_id=request.step_id,
                            worker1_epoch=self.current_epoch,
                            worker2_epoch=request.worker2_epoch,
                            status=status,
                            error_message=str(e),
                            stage1_queue_wait_ms=queue_wait_ms,
                        )
                    )
                    continue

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

                try:
                    w2_resp = await self.w2_stub.RunStage2(w2_req, timeout=timeout_s)
                    control_bytes += w2_resp.ByteSize() - len(w2_resp.logits_data)
                    fut.set_result(
                        inference_pb2.Stage1Response(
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
                    )
                except grpc.aio.AioRpcError as e:
                    fut.set_result(
                        inference_pb2.Stage1Response(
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

        remaining = context.time_remaining()
        timeout_s = min(remaining, self.default_deadline_s) if remaining is not None else self.default_deadline_s
        timeout_s = max(timeout_s, 0.01)

        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        try:
            self._queue.put_nowait((request, time.perf_counter(), timeout_s, fut))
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


async def serve_async(
    host: str, port: int, worker2_addr: str, cfg: dict, queue_size: int | None = None
) -> None:
    servicer = Worker1Servicer(
        worker2_addr=worker2_addr,
        model_name=cfg["model"]["name"],
        split_layer=cfg["model"]["split_layer"],
        dtype=cfg["model"]["dtype"],
        ttl_seconds=cfg["reliability"]["cache_ttl_seconds"],
        queue_size=queue_size or cfg["scheduling"]["worker1_queue_size"],
        default_deadline_s=cfg["reliability"]["rpc_deadline_ms"] / 1000.0,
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
        f"(split_layer={cfg['model']['split_layer']})",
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
    args = parser.parse_args()
    asyncio.run(serve_async(args.host, args.port, args.worker2_addr, cfg, queue_size=args.queue_size))


if __name__ == "__main__":
    main()