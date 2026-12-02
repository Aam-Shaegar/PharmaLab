"""Client and server classes corresponding to protobuf-defined services."""

import grpc

from pharmalab.v1 import inference_pb2 as pharmalab_dot_v1_dot_inference__pb2

GRPC_GENERATED_VERSION = '1.86.0'
GRPC_VERSION = grpc.__version__
_version_not_supported = False

try:
    from grpc._utilities import first_version_is_lower
    _version_not_supported = first_version_is_lower(GRPC_VERSION, GRPC_GENERATED_VERSION)
except ImportError:
    _version_not_supported = True

if _version_not_supported:
    raise RuntimeError(
        f'The grpc package installed is at version {GRPC_VERSION},'
        + ' but the generated code in pharmalab/v1/inference_pb2_grpc.py depends on'
        + f' grpcio>={GRPC_GENERATED_VERSION}.'
        + f' Please upgrade your grpc module to grpcio>={GRPC_GENERATED_VERSION}'
        + f' or downgrade your generated code using grpcio-tools<={GRPC_VERSION}.'
    )


class MolecularInferenceStub:
    """Missing associated documentation comment in .proto file."""

    def __init__(self, channel):
        """Constructor.

        Args:
            channel: A grpc.Channel.
        """
        self.InspectMolecule = channel.unary_unary(
                '/pharmalab.v1.MolecularInference/InspectMolecule',
                request_serializer=pharmalab_dot_v1_dot_inference__pb2.InspectRequest.SerializeToString,
                response_deserializer=pharmalab_dot_v1_dot_inference__pb2.InspectResponse.FromString,
                _registered_method=True)
        self.Predict = channel.unary_unary(
                '/pharmalab.v1.MolecularInference/Predict',
                request_serializer=pharmalab_dot_v1_dot_inference__pb2.PredictRequest.SerializeToString,
                response_deserializer=pharmalab_dot_v1_dot_inference__pb2.PredictResponse.FromString,
                _registered_method=True)
        self.PredictBatch = channel.unary_unary(
                '/pharmalab.v1.MolecularInference/PredictBatch',
                request_serializer=pharmalab_dot_v1_dot_inference__pb2.BatchRequest.SerializeToString,
                response_deserializer=pharmalab_dot_v1_dot_inference__pb2.BatchResponse.FromString,
                _registered_method=True)
        self.FindSimilar = channel.unary_unary(
                '/pharmalab.v1.MolecularInference/FindSimilar',
                request_serializer=pharmalab_dot_v1_dot_inference__pb2.SimilarityRequest.SerializeToString,
                response_deserializer=pharmalab_dot_v1_dot_inference__pb2.SimilarityResponse.FromString,
                _registered_method=True)
        self.Explain = channel.unary_unary(
                '/pharmalab.v1.MolecularInference/Explain',
                request_serializer=pharmalab_dot_v1_dot_inference__pb2.ExplainRequest.SerializeToString,
                response_deserializer=pharmalab_dot_v1_dot_inference__pb2.ExplainResponse.FromString,
                _registered_method=True)
        self.ListModels = channel.unary_unary(
                '/pharmalab.v1.MolecularInference/ListModels',
                request_serializer=pharmalab_dot_v1_dot_inference__pb2.ListModelsRequest.SerializeToString,
                response_deserializer=pharmalab_dot_v1_dot_inference__pb2.ListModelsResponse.FromString,
                _registered_method=True)


class MolecularInferenceServicer:
    """Missing associated documentation comment in .proto file."""

    def InspectMolecule(self, request, context):
        """Missing associated documentation comment in .proto file."""
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details('Method not implemented!')
        raise NotImplementedError('Method not implemented!')

    def Predict(self, request, context):
        """Missing associated documentation comment in .proto file."""
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details('Method not implemented!')
        raise NotImplementedError('Method not implemented!')

    def PredictBatch(self, request, context):
        """Missing associated documentation comment in .proto file."""
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details('Method not implemented!')
        raise NotImplementedError('Method not implemented!')

    def FindSimilar(self, request, context):
        """Missing associated documentation comment in .proto file."""
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details('Method not implemented!')
        raise NotImplementedError('Method not implemented!')

    def Explain(self, request, context):
        """Missing associated documentation comment in .proto file."""
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details('Method not implemented!')
        raise NotImplementedError('Method not implemented!')

    def ListModels(self, request, context):
        """Missing associated documentation comment in .proto file."""
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details('Method not implemented!')
        raise NotImplementedError('Method not implemented!')


def add_MolecularInferenceServicer_to_server(servicer, server):
    rpc_method_handlers = {
            'InspectMolecule': grpc.unary_unary_rpc_method_handler(
                    servicer.InspectMolecule,
                    request_deserializer=pharmalab_dot_v1_dot_inference__pb2.InspectRequest.FromString,
                    response_serializer=pharmalab_dot_v1_dot_inference__pb2.InspectResponse.SerializeToString,
            ),
            'Predict': grpc.unary_unary_rpc_method_handler(
                    servicer.Predict,
                    request_deserializer=pharmalab_dot_v1_dot_inference__pb2.PredictRequest.FromString,
                    response_serializer=pharmalab_dot_v1_dot_inference__pb2.PredictResponse.SerializeToString,
            ),
            'PredictBatch': grpc.unary_unary_rpc_method_handler(
                    servicer.PredictBatch,
                    request_deserializer=pharmalab_dot_v1_dot_inference__pb2.BatchRequest.FromString,
                    response_serializer=pharmalab_dot_v1_dot_inference__pb2.BatchResponse.SerializeToString,
            ),
            'FindSimilar': grpc.unary_unary_rpc_method_handler(
                    servicer.FindSimilar,
                    request_deserializer=pharmalab_dot_v1_dot_inference__pb2.SimilarityRequest.FromString,
                    response_serializer=pharmalab_dot_v1_dot_inference__pb2.SimilarityResponse.SerializeToString,
            ),
            'Explain': grpc.unary_unary_rpc_method_handler(
                    servicer.Explain,
                    request_deserializer=pharmalab_dot_v1_dot_inference__pb2.ExplainRequest.FromString,
                    response_serializer=pharmalab_dot_v1_dot_inference__pb2.ExplainResponse.SerializeToString,
            ),
            'ListModels': grpc.unary_unary_rpc_method_handler(
                    servicer.ListModels,
                    request_deserializer=pharmalab_dot_v1_dot_inference__pb2.ListModelsRequest.FromString,
                    response_serializer=pharmalab_dot_v1_dot_inference__pb2.ListModelsResponse.SerializeToString,
            ),
    }
    generic_handler = grpc.method_handlers_generic_handler(
            'pharmalab.v1.MolecularInference', rpc_method_handlers)
    server.add_generic_rpc_handlers((generic_handler,))
    server.add_registered_method_handlers('pharmalab.v1.MolecularInference', rpc_method_handlers)


class MolecularInference:
    """Missing associated documentation comment in .proto file."""

    @staticmethod
    def InspectMolecule(request,
            target,
            options=(),
            channel_credentials=None,
            call_credentials=None,
            insecure=False,
            compression=None,
            wait_for_ready=None,
            timeout=None,
            metadata=None):
        return grpc.experimental.unary_unary(
            request,
            target,
            '/pharmalab.v1.MolecularInference/InspectMolecule',
            pharmalab_dot_v1_dot_inference__pb2.InspectRequest.SerializeToString,
            pharmalab_dot_v1_dot_inference__pb2.InspectResponse.FromString,
            options,
            channel_credentials,
            insecure,
            call_credentials,
            compression,
            wait_for_ready,
            timeout,
            metadata,
            _registered_method=True)

    @staticmethod
    def Predict(request,
            target,
            options=(),
            channel_credentials=None,
            call_credentials=None,
            insecure=False,
            compression=None,
            wait_for_ready=None,
            timeout=None,
            metadata=None):
        return grpc.experimental.unary_unary(
            request,
            target,
            '/pharmalab.v1.MolecularInference/Predict',
            pharmalab_dot_v1_dot_inference__pb2.PredictRequest.SerializeToString,
            pharmalab_dot_v1_dot_inference__pb2.PredictResponse.FromString,
            options,
            channel_credentials,
            insecure,
            call_credentials,
            compression,
            wait_for_ready,
            timeout,
            metadata,
            _registered_method=True)

    @staticmethod
    def PredictBatch(request,
            target,
            options=(),
            channel_credentials=None,
            call_credentials=None,
            insecure=False,
            compression=None,
            wait_for_ready=None,
            timeout=None,
            metadata=None):
        return grpc.experimental.unary_unary(
            request,
            target,
            '/pharmalab.v1.MolecularInference/PredictBatch',
            pharmalab_dot_v1_dot_inference__pb2.BatchRequest.SerializeToString,
            pharmalab_dot_v1_dot_inference__pb2.BatchResponse.FromString,
            options,
            channel_credentials,
            insecure,
            call_credentials,
            compression,
            wait_for_ready,
            timeout,
            metadata,
            _registered_method=True)

    @staticmethod
    def FindSimilar(request,
            target,
            options=(),
            channel_credentials=None,
            call_credentials=None,
            insecure=False,
            compression=None,
            wait_for_ready=None,
            timeout=None,
            metadata=None):
        return grpc.experimental.unary_unary(
            request,
            target,
            '/pharmalab.v1.MolecularInference/FindSimilar',
            pharmalab_dot_v1_dot_inference__pb2.SimilarityRequest.SerializeToString,
            pharmalab_dot_v1_dot_inference__pb2.SimilarityResponse.FromString,
            options,
            channel_credentials,
            insecure,
            call_credentials,
            compression,
            wait_for_ready,
            timeout,
            metadata,
            _registered_method=True)

    @staticmethod
    def Explain(request,
            target,
            options=(),
            channel_credentials=None,
            call_credentials=None,
            insecure=False,
            compression=None,
            wait_for_ready=None,
            timeout=None,
            metadata=None):
        return grpc.experimental.unary_unary(
            request,
            target,
            '/pharmalab.v1.MolecularInference/Explain',
            pharmalab_dot_v1_dot_inference__pb2.ExplainRequest.SerializeToString,
            pharmalab_dot_v1_dot_inference__pb2.ExplainResponse.FromString,
            options,
            channel_credentials,
            insecure,
            call_credentials,
            compression,
            wait_for_ready,
            timeout,
            metadata,
            _registered_method=True)

    @staticmethod
    def ListModels(request,
            target,
            options=(),
            channel_credentials=None,
            call_credentials=None,
            insecure=False,
            compression=None,
            wait_for_ready=None,
            timeout=None,
            metadata=None):
        return grpc.experimental.unary_unary(
            request,
            target,
            '/pharmalab.v1.MolecularInference/ListModels',
            pharmalab_dot_v1_dot_inference__pb2.ListModelsRequest.SerializeToString,
            pharmalab_dot_v1_dot_inference__pb2.ListModelsResponse.FromString,
            options,
            channel_credentials,
            insecure,
            call_credentials,
            compression,
            wait_for_ready,
            timeout,
            metadata,
            _registered_method=True)
