import json
import logging
import time
from contextlib import contextmanager
from threading import BoundedSemaphore

import grpc

from ..v1 import inference_pb2 as pb
from ..v1 import inference_pb2_grpc as rpc
from . import metrics
from .contracts import MAX_BATCH
from .errors import InvalidInput, ModelNotReady, UnknownModel, UnsupportedOperation
from .inference_engine import prepare


class InferenceService(rpc.MolecularInferenceServicer):
    def __init__(self, engine):
        self.engine = engine
        self.slots = BoundedSemaphore(2)
        self.batch_slot = BoundedSemaphore(1)

    @contextmanager
    def operation(self, context, method, request_id="", model=None):
        start = time.monotonic()
        concurrent = []
        status = "OK"
        try:
            if not context.is_active():
                deadline = context.time_remaining()
                code = (
                    grpc.StatusCode.DEADLINE_EXCEEDED
                    if deadline is not None and deadline <= 0
                    else grpc.StatusCode.CANCELLED
                )
                status = code.name
                context.abort(code, "Запрос отменён или истекло время ожидания")
            if method == "PredictBatch":
                if not self.batch_slot.acquire(blocking=False):
                    status = "RESOURCE_EXHAUSTED"
                    context.abort(
                        grpc.StatusCode.RESOURCE_EXHAUSTED, "Пакетный слот занят"
                    )
                concurrent.append(self.batch_slot)
            remaining = context.time_remaining()
            wait = 0.75 if remaining is None else min(0.75, max(0, remaining))
            if not self.slots.acquire(timeout=wait):
                code = grpc.StatusCode.RESOURCE_EXHAUSTED
                if remaining is not None and remaining <= wait:
                    code = grpc.StatusCode.DEADLINE_EXCEEDED
                elif not context.is_active():
                    code = grpc.StatusCode.CANCELLED
                status = code.name
                context.abort(code, "Истекло время ожидания вычислительного слота")
            concurrent.append(self.slots)
            if not context.is_active():
                raise RuntimeError("Отмена")
            with metrics.ACTIVE.track_inprogress():
                yield
                if not context.is_active():
                    raise RuntimeError("Отмена")
        except (
            InvalidInput,
            UnknownModel,
            ModelNotReady,
            UnsupportedOperation,
        ) as error:
            codes = {
                InvalidInput: grpc.StatusCode.INVALID_ARGUMENT,
                UnknownModel: grpc.StatusCode.NOT_FOUND,
                ModelNotReady: grpc.StatusCode.FAILED_PRECONDITION,
                UnsupportedOperation: grpc.StatusCode.UNIMPLEMENTED,
            }
            code = codes[type(error)]
            status = code.name
            context.abort(code, str(error))
        except Exception:
            if status != "OK":
                raise
            if not context.is_active():
                deadline = context.time_remaining()
                code = (
                    grpc.StatusCode.DEADLINE_EXCEEDED
                    if deadline is not None and deadline <= 0
                    else grpc.StatusCode.CANCELLED
                )
                status = code.name
                context.abort(code, "Запрос отменён или истекло время ожидания")
            status = "INTERNAL"
            context.abort(grpc.StatusCode.INTERNAL, "Ошибка вычисления")
        finally:
            for gate in reversed(concurrent):
                gate.release()
            elapsed = time.monotonic() - start
            metrics.DURATION.labels(method).observe(elapsed)
            if status != "OK":
                metrics.ERRORS.labels(status).inc()
            identifier = (
                request_id
                if len(request_id) <= 64
                and request_id.isascii()
                and all(c.isalnum() or c in "-_" for c in request_id)
                else ""
            )
            fields = {}
            if model is not None:
                key = (
                    (model.model_id, model.version)
                    if model.model_id
                    else self.engine.registry.active
                )
                if key in self.engine.registry.models:
                    fields = {"model_id": key[0], "model_version": key[1]}
            event = "rpc"
            if method in ("Predict", "PredictBatch"):
                event = (
                    "prediction_completed" if status == "OK" else "prediction_failed"
                )
            logging.getLogger("pharmalab.inference").info(
                json.dumps(
                    {
                        "level": "INFO",
                        "service": "ml",
                        "event": event,
                        **fields,
                        "operation": method,
                        "request_id": identifier,
                        "status": status,
                        "duration_ms": round(elapsed * 1000, 3),
                    }
                )
            )

    def ListModels(self, request, context):
        return pb.ListModelsResponse(models=self.engine.registry.list_models())

    def InspectMolecule(self, request, context):
        with self.operation(context, "InspectMolecule", request.request_id):
            return pb.InspectResponse(**prepare(request.smiles).inspect())

    def Predict(self, request, context):
        with self.operation(context, "Predict", request.request_id, request.model):
            return pb.PredictResponse(
                **self.engine.predict(
                    request.smiles,
                    request.property_id,
                    request.model.model_id,
                    request.model.version,
                    include_uncertainty=request.include_uncertainty,
                    include_similarity=request.include_similarity,
                    request_id=request.request_id,
                )
            )

    def PredictBatch(self, request, context):
        with self.operation(context, "PredictBatch", request.request_id, request.model):
            model = self.engine.resolve(
                request.property_id, request.model.model_id, request.model.version
            )
            if not 1 <= len(request.items) <= MAX_BATCH or any(
                not item.item_id for item in request.items
            ):
                raise InvalidInput("Нужны от 1 до 32 строк с идентификаторами")
            if len({item.item_id for item in request.items}) != len(request.items):
                raise InvalidInput("Идентификаторы строк должны быть уникальны")
            metrics.BATCH.observe(len(request.items))
            result = [pb.BatchResult(item_id=item.item_id) for item in request.items]
            molecules, positions = [], []
            for index, item in enumerate(request.items):
                if not context.is_active():
                    raise RuntimeError("Отмена")
                try:
                    molecules.append(prepare(item.smiles))
                    positions.append(index)
                except InvalidInput as error:
                    result[index].error.CopyFrom(
                        pb.ItemError(code="INVALID_SMILES", message=str(error))
                    )
                    metrics.ERRORS.labels("INVALID_ARGUMENT").inc()
            if molecules:
                predictions = self.engine.predict_many(
                    molecules,
                    model,
                    request.include_uncertainty,
                    request.include_similarity,
                    request.request_id,
                )
                for index, prediction in zip(positions, predictions, strict=True):
                    result[index].prediction.CopyFrom(pb.PredictResponse(**prediction))
            return pb.BatchResponse(results=result)

    def FindSimilar(self, request, context):
        with self.operation(context, "FindSimilar", request.request_id):
            model = self.engine.registry.get_model(
                request.model.model_id, request.model.version
            )
            return pb.SimilarityResponse(
                **self.engine.similar(request.smiles, model, request.limit or 5)
            )

    def Explain(self, request, context):
        with self.operation(context, "Explain", request.request_id):
            model = self.engine.registry.get_model(
                request.model.model_id, request.model.version
            )
            return pb.ExplainResponse(**self.engine.explain(request.smiles, model))
