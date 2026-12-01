import json

from ..split_files import sha256_path


def verify_graph_source(root):
    processed = root / "data/processed"
    graph = json.loads((processed / "graph_manifest.json").read_bytes())
    split = json.loads((processed / "splits/hybrid_scaffold/manifest.json").read_bytes())
    if (graph["dataset_sha256"] != split["dataset_sha256"] or graph["graph_count"] != split["total_rows"]
            or graph["failed_graphs"] != 0 or graph["graph_features_sha256"] != sha256_path(root / "configs/graph_features.json")
            or graph["graphs_sha256"] != sha256_path(processed / "graphs.npz")):
        raise ValueError("Графовый архив не соответствует очищенным структурам, схеме или основному разбиению")


def verify_completed_folds(run):
    records = sorted(run.glob("**/cv/fold_*/metadata.json"))
    for path in records:
        meta = json.loads(path.read_bytes())
        outputs = meta["output_sha256"]
        if (not {"metrics.json", "predictions.csv", "model.pt", "model_config.json"}.issubset(outputs)
                or meta["training_scope"] != "cv_train_only" or meta["test_evaluated"] is not False):
            raise ValueError(f"Фолд не завершён по протоколу CV: {path.parent}")
        for name, digest in outputs.items():
            if sha256_path(path.with_name(name)) != digest:
                raise ValueError(f"Изменён сохранённый результат фолда {path.with_name(name)}")
