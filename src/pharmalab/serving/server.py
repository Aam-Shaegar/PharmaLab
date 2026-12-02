import json
import logging
import os
import signal
from concurrent.futures import ThreadPoolExecutor

import grpc
from prometheus_client import start_http_server
from rdkit import rdBase
from threadpoolctl import threadpool_limits

from ..v1.inference_pb2_grpc import add_MolecularInferenceServicer_to_server
from .contracts import RELEASE_PATH, TRUST_FILE
from .grpc_service import InferenceService
from .inference_engine import InferenceEngine
from .metrics import LOADED
from .model_registry import RuntimeModelRegistry


def make_server(registry, address):
    server = grpc.server(
        ThreadPoolExecutor(max_workers=10),
        maximum_concurrent_rpcs=10,
        options=[
            ("grpc.max_receive_message_length", 256 * 1024),
            ("grpc.max_send_message_length", 4 * 1024 * 1024),
        ],
    )
    add_MolecularInferenceServicer_to_server(
        InferenceService(InferenceEngine(registry)), server
    )
    port = server.add_insecure_port(address)
    if not port:
        raise RuntimeError("Не удалось открыть адрес gRPC")
    LOADED.set(len(registry.models))
    return server, port


def main():
    import torch

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rdBase.DisableLog("rdApp.error")
    rdBase.DisableLog("rdApp.warning")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):
        registry = RuntimeModelRegistry(
            os.getenv("MODEL_RELEASE_DIR", RELEASE_PATH),
            os.getenv("MODEL_TRUST_FILE", TRUST_FILE),
        )
        server, port = make_server(
            registry, os.getenv("ML_GRPC_ADDRESS", "0.0.0.0:50051")
        )
        host, metrics_port = os.getenv("ML_METRICS_ADDRESS", "0.0.0.0:9091").rsplit(
            ":", 1
        )
        http, _ = start_http_server(int(metrics_port), addr=host)
        server.start()
        logging.getLogger("pharmalab.inference").info(
            json.dumps(
                {
                    "level": "INFO",
                    "service": "ml",
                    "event": "service_started",
                    "port": port,
                    "models": len(registry.models),
                }
            )
        )
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: server.stop(10))
        try:
            server.wait_for_termination()
        finally:
            http.shutdown()
            server.stop(10).wait()


if __name__ == "__main__":
    main()
