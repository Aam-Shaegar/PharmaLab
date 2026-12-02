import os
import sys

import grpc

from ..v1.inference_pb2 import ListModelsRequest
from ..v1.inference_pb2_grpc import MolecularInferenceStub


def main():
    address = os.getenv("ML_GRPC_ADDRESS", "127.0.0.1:50051")
    address = address.replace("0.0.0.0:", "127.0.0.1:").replace("[::]:", "[::1]:")
    with grpc.insecure_channel(address) as channel:
        try:
            catalog = MolecularInferenceStub(channel).ListModels(
                ListModelsRequest(), timeout=3
            )
        except grpc.RpcError:
            return 1
        return 0 if sum(m.state == "ACTIVE" for m in catalog.models) == 1 else 1


if __name__ == "__main__":
    sys.exit(main())
