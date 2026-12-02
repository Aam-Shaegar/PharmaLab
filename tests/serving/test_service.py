import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import grpc
import numpy as np
import pytest

from pharmalab.serving.chemistry import Molecule
from pharmalab.serving.errors import InvalidInput, InvalidRelease, UnknownModel
from pharmalab.serving.inference_engine import InferenceEngine, prepare
from pharmalab.serving.model_registry import (
    TRAINING_DATES_BY_MANIFEST,
    RuntimeModelRegistry,
)
from pharmalab.serving.server import make_server
from pharmalab.v1 import inference_pb2 as pb
from pharmalab.v1 import inference_pb2_grpc as rpc
from tests.serving.build_fixture import build_fixture


@pytest.fixture
def release(tmp_path, request):
    root, trust_file = tmp_path / "releases", tmp_path / "trust.json"
    folder = build_fixture(root, trust_file, trained_at=getattr(request, "param", None))
    return root, trust_file, folder


@pytest.fixture
def registry(release):
    root, lock, _ = release
    return RuntimeModelRegistry(root, lock)


@pytest.fixture
def client(registry):
    server, port = make_server(registry, "127.0.0.1:0")
    server.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
            yield rpc.MolecularInferenceStub(channel)
    finally:
        server.stop(0).wait()


@pytest.mark.parametrize(
    "value",
    [None, "", "  ", "*", "C(C)(C)(C)(C)C", "CCO ethanol", "C" * 4097, "C" * 513],
)
def test_bad_structure(value):
    with pytest.raises(InvalidInput):
        Molecule(value)


@pytest.mark.parametrize(
    ("smiles", "canonical"),
    [
        (" OCC ", "CCO"),
        ("[13CH4]", "[13CH4]"),
        ("[Na+].[Cl-]", "[Cl-].[Na+]"),
        ("N[C@@H](C)O", "C[C@H](N)O"),
    ],
)
def test_canonical_identity(smiles, canonical):
    assert Molecule(smiles).canonical == canonical


def test_repeated_features_share_computation():
    molecule = Molecule("CCO")
    assert molecule.features("combined") is molecule.features("combined")
    np.testing.assert_array_equal(
        molecule.features("combined")[:17], molecule.features("descriptors")
    )
    np.testing.assert_array_equal(
        molecule.features("combined")[17:], molecule.fingerprint
    )


@pytest.mark.parametrize(
    "tampering",
    ["weight", "manifest", "extra", "symlink", "path", "duplicates", "no active"],
)
def test_verify_before_model_load(release, tampering):
    root, lock, directory = release
    if tampering == "weight":
        (directory / "model.joblib").write_bytes(b"corrupt")
    elif tampering == "manifest":
        (directory / "manifest.json").write_text("{}")
    elif tampering == "extra":
        (directory / "unregistered").write_text("extra")
    elif tampering == "symlink":
        (directory / "another").symlink_to(directory / "model.joblib")
    else:
        catalog = json.loads(lock.read_bytes())
        if tampering == "path":
            catalog["models"][0]["directory"] = "../../other"
        elif tampering == "duplicates":
            catalog["models"].append(catalog["models"][0].copy())
        else:
            catalog["models"][0]["state"] = "AVAILABLE"
        lock.write_text(json.dumps(catalog))
    with pytest.raises(InvalidRelease):
        RuntimeModelRegistry(root, lock)


def test_pinned_model_resolution(registry):
    model = registry.get_model()
    assert model is registry.get_model("ci-regressor", "1.0.0")
    assert len(model.predict(["CCO"])) == 1
    registry.load_model("ci-regressor", "1.0.0")
    assert model is registry.get_model()
    with pytest.raises(UnknownModel):
        registry.get_model("ci-regressor", "0.9.0")
    with pytest.raises(InvalidInput):
        registry.get_model("", "1.0.0")


def test_catalog_inspect_and_derivatives(client):
    (model,) = client.ListModels(pb.ListModelsRequest(), timeout=3).models
    assert model.state == "ACTIVE" and len(model.manifest_hash) == 64
    assert model.artifact_size_bytes > 0
    assert not model.HasField("trained_at")
    response = client.InspectMolecule(pb.InspectRequest(smiles="OCC"), timeout=3)
    assert response.canonical_smiles == "CCO"
    assert response.atom_count == 3 and response.formula == "C2H6O"
    assert len(response.descriptors) == 17 and "<svg" in response.structure_svg
    assert response.structure_png.startswith(b"\x89PNG")
    prediction = client.Predict(
        pb.PredictRequest(smiles="CCO", include_uncertainty=True), timeout=3
    )
    assert prediction.prediction == pytest.approx((0.25 - 1 - 2 - 3 - 4) / 6)
    assert prediction.solubility_mol_l == pytest.approx(10**prediction.prediction)
    assert prediction.descriptors["MolWt"] == pytest.approx(46.069)
    assert not prediction.HasField("interval") and not prediction.HasField(
        "applicability"
    )
    assert "PREDICTION_INTERVAL_UNAVAILABLE" in prediction.warnings


@pytest.mark.parametrize("release", ["2026-12-02T03:12:07+03:00"], indirect=True)
def test_catalog_preserves_training_timestamp(release, client):
    (model,) = client.ListModels(pb.ListModelsRequest(), timeout=3).models
    assert model.trained_at == "2026-12-02T03:12:07+03:00"


def test_catalog_resolves_calendar_date_by_verified_manifest(
    registry, client, monkeypatch
):
    digest = registry.get_model().entry["manifest_sha256"]
    monkeypatch.setitem(TRAINING_DATES_BY_MANIFEST, digest, "2026-12-01")
    (model,) = client.ListModels(pb.ListModelsRequest(), timeout=3).models
    assert model.trained_at == "2026-12-01"


def test_batch_mixed_items_stable_order(client):
    response = client.PredictBatch(
        pb.BatchRequest(
            items=[
                pb.BatchItem(item_id="first", smiles="CCO"),
                pb.BatchItem(item_id="bad", smiles="C1"),
                pb.BatchItem(item_id="last", smiles="N"),
            ]
        ),
        timeout=3,
    )
    assert [(r.item_id, r.WhichOneof("outcome")) for r in response.results] == [
        ("first", "prediction"),
        ("bad", "error"),
        ("last", "prediction"),
    ]
    assert response.results[1].error.code == "INVALID_SMILES"


@pytest.mark.parametrize(
    ("method", "message", "code"),
    [
        ("Predict", pb.PredictRequest(smiles="bad"), grpc.StatusCode.INVALID_ARGUMENT),
        (
            "Predict",
            pb.PredictRequest(
                smiles="CO", model=pb.ModelRef(model_id="x", version="x")
            ),
            grpc.StatusCode.NOT_FOUND,
        ),
        (
            "Predict",
            pb.PredictRequest(smiles="CO", property_id="x"),
            grpc.StatusCode.NOT_FOUND,
        ),
        ("Explain", pb.ExplainRequest(smiles="CCO"), grpc.StatusCode.UNIMPLEMENTED),
        (
            "FindSimilar",
            pb.SimilarityRequest(smiles="CO", limit=21),
            grpc.StatusCode.INVALID_ARGUMENT,
        ),
        ("PredictBatch", pb.BatchRequest(), grpc.StatusCode.INVALID_ARGUMENT),
        (
            "PredictBatch",
            pb.BatchRequest(items=[pb.BatchItem(item_id="x", smiles="CCO")] * 2),
            grpc.StatusCode.INVALID_ARGUMENT,
        ),
        (
            "PredictBatch",
            pb.BatchRequest(
                items=[pb.BatchItem(item_id=str(i), smiles="C") for i in range(33)]
            ),
            grpc.StatusCode.INVALID_ARGUMENT,
        ),
    ],
)
def test_application_status_codes(client, method, message, code):
    with pytest.raises(grpc.RpcError) as caught:
        getattr(client, method)(message, timeout=3)
    assert caught.value.code() == code


def test_neighbors_only_from_reference(client):
    result = client.FindSimilar(pb.SimilarityRequest(smiles="OCC", limit=2), timeout=3)
    assert len(result.neighbors) == 2
    assert (
        result.neighbors[0].smiles == "CCO"
        and result.neighbors[0].measured_logs == 0.25
    )
    assert result.applicability.max_similarity == 1
    assert 0 < result.applicability.mean_top5_similarity < 1


@pytest.mark.parametrize(
    ("prediction", "warning"), [(450.0, True), (-400.0, True), (-2.0, False)]
)
def test_molar_concentration_range(registry, prediction, warning):
    class Constant:
        def predict(self, molecules):
            return np.full(len(molecules), prediction)

    model = replace(registry.get_model(), predictor=Constant())
    (result,) = InferenceEngine(registry).predict_many([prepare("CCO")], model)
    assert result["prediction"] == prediction
    assert ("solubility_mol_l" not in result) == warning


def test_reject_nonfinite_model(registry):
    class BadModel:
        def predict(self, molecules):
            return np.array([np.nan])

    model = replace(registry.get_model(), predictor=BadModel())
    with pytest.raises(ValueError):
        InferenceEngine(registry).predict_many([prepare("CCO")], model)


def test_concurrent_batches_reserve_interactive_slot(registry, client, monkeypatch):
    running = Event()
    release = Event()
    model = registry.get_model().predictor
    original = model.predict

    def hold_batch(molecules):
        if len(molecules) > 1:
            running.set()
            assert release.wait(5)
        return original(molecules)

    monkeypatch.setattr(model, "predict", hold_batch)
    request = pb.BatchRequest(
        items=[pb.BatchItem(item_id=str(i), smiles="CCO") for i in range(2)]
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(client.PredictBatch, request, timeout=8)
        try:
            assert running.wait(3)
            with pytest.raises(grpc.RpcError) as exceeded:
                client.PredictBatch(request, timeout=2)
            assert exceeded.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
            assert np.isfinite(
                client.Predict(pb.PredictRequest(smiles="C"), timeout=2).prediction
            )
        finally:
            release.set()
        assert len(first.result().results) == 2


def test_registered_model_is_distinct_from_unknown_model(release):
    from pharmalab.serving.errors import ModelNotReady

    root, lock, _ = release
    catalog = json.loads(lock.read_bytes())
    registered = {"model_id": "pending", "version": "1.0.0", "state": "REGISTERED"}
    catalog["models"].append(registered)
    lock.write_text(json.dumps(catalog))
    registry = RuntimeModelRegistry(root, lock)
    with pytest.raises(ModelNotReady):
        registry.get_model("pending", "1.0.0")


def test_schema_contract_checked_against_runtime(release):
    from pharmalab.split_files import sha256_path

    root, lock, directory = release
    schema = directory / "feature_schema.json"
    values = json.loads(schema.read_bytes())
    values["descriptors"].reverse()
    schema.write_text(json.dumps(values))
    manifest = directory / "manifest.json"
    data = json.loads(manifest.read_bytes())
    data["files"][schema.name] = sha256_path(schema)
    manifest.write_text(json.dumps(data))
    catalog = json.loads(lock.read_bytes())
    catalog["models"][0]["manifest_sha256"] = sha256_path(manifest)
    lock.write_text(json.dumps(catalog))
    with pytest.raises(InvalidRelease, match="кодировщика"):
        RuntimeModelRegistry(root, lock)


def test_interactive_burst_waits_for_a_free_slot(registry, client, monkeypatch):
    from threading import Barrier

    active = Barrier(3)
    release = Event()
    seen = []
    model = registry.get_model().predictor
    original = model.predict

    def hold_first_two(molecules):
        seen.append(molecules[0].canonical)
        if molecules[0].canonical == "CCO":
            active.wait(timeout=3)
            assert release.wait(3)
        return original(molecules)

    monkeypatch.setattr(model, "predict", hold_first_two)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = [
            pool.submit(client.Predict, pb.PredictRequest(smiles="CCO"), timeout=4)
            for _ in range(2)
        ]
        active.wait(timeout=3)
        queued = client.Predict.future(pb.PredictRequest(smiles="C"), timeout=2)
        try:
            with pytest.raises(grpc.RpcError) as expired:
                client.Predict(pb.PredictRequest(smiles="N"), timeout=0.05)
            assert expired.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
            with pytest.raises(grpc.FutureTimeoutError):
                queued.result(timeout=0.1)
        finally:
            release.set()
        for prediction in [*first, queued]:
            assert np.isfinite(prediction.result(timeout=2).prediction)
        assert "N" not in seen
