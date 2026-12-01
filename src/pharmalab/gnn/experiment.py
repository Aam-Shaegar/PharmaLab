import fcntl
import json
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch_geometric
from rdkit import rdBase

from ..dl.checkpoints import atomic_path, save_checkpoint
from ..dl.losses import get_loss_function
from ..dl.preprocessing import fit_preprocessor, transform_features
from ..dl.reproducibility import set_global_seed
from ..dl.source import ExperimentSource
from ..split_files import sha256_path
from .dataset import MolecularGraphDataset, create_dataloader
from .graph_store import GraphStore
from .models import build_model
from .trainer import fit_model, validate_one_epoch


ARCHITECTURES = ("gcn", "gine", "gatv2", "mpnn")
ABLATIONS = ("no_edges", "no_stereo", "mean_only", "sum_only", "no_residual")


def write_json(path, value):
    with atomic_path(path) as draft:
        draft.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_table(frame, path):
    with atomic_path(path) as draft:
        frame.to_csv(draft, index=False)


def model_options(config, architecture, depth, variant="full", backbone="gine"):
    return {"architecture": architecture, "depth": depth, "hidden_dim": config["hidden_dim"],
            "dropout": config["dropout"], "pooling": {"mean_only": "mean", "sum_only": "sum"}.get(variant, "mean_sum"),
            "residual": variant != "no_residual", "ablation": variant if variant in ("no_edges", "no_stereo") else "none",
            "backbone": backbone}


def implementation_digest():
    directory = Path(__file__).parent
    files = [directory / name for name in ("experiment.py", "trainer.py", "graph_builder.py", "dataset.py",
                                           "graph_store.py", "atom_features.py", "bond_features.py",
                                           "message_passing.py", "pooling.py")]
    files += sorted((directory / "models").glob("*.py"))
    files += [directory.parent / "dl" / name for name in ("trainer.py", "early_stopping.py", "checkpoints.py",
                                                           "losses.py", "preprocessing.py", "reproducibility.py")]
    digest = sha256()
    for path in files:
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


class GraphExperiment:
    def __init__(self, root, run_dir, config, device, resume=False):
        self.root, self.run_dir = Path(root), Path(run_dir)
        self.config, self.device, self.resume = config, device, resume
        self.source = ExperimentSource(self.root)
        self.train = self.source.training_arrays("descriptors")
        archive = self.source.processed / "graphs.npz"
        self.store = GraphStore.load(archive)
        self.schema = self.root / "configs/graph_features.json"
        self.provenance = {**self.source.provenance, "graphs_sha256": sha256_path(archive),
                           "graph_schema_sha256": sha256_path(self.schema),
                           "implementation_sha256": implementation_digest(),
                           "torch_version": str(torch.__version__), "pyg_version": torch_geometric.__version__,
                           "rdkit_version": rdBase.rdkitVersion}
        self.run_dir.mkdir(parents=True, exist_ok=True)
        record = {"config": config, "provenance": self.provenance, "device": str(device)}
        path = self.run_dir / "experiment.json"
        if path.exists() and json.loads(path.read_bytes()) != record:
            raise ValueError(f"Данные, версия или настройки обучения изменились для {self.run_dir}")
        write_json(path, record)

    def directory(self, options, variant):
        parent = self.run_dir / options["architecture"] if variant == "full" else self.run_dir / "ablation" / variant
        return parent / f"depth_{options['depth']}"

    def loader(self, arrays, positions, scaler, shuffle, seed):
        x, y, ids = (a[positions] for a in arrays)
        values = None if scaler is None else transform_features(x, scaler)
        ds = MolecularGraphDataset(self.store, ids, y, values)
        size = self.config["training"]["batch_size" if shuffle else "evaluation_batch_size"]
        return create_dataloader(ds, size, shuffle, seed)

    def fit(self, options, variant, fold, epochs=None):
        final = fold is None
        base = self.directory(options, variant)
        folder = base / "final" if final else base / "cv" / f"fold_{fold}"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._fit_locked(folder, options, variant, fold, epochs)

    def _fit_locked(self, folder, options, variant, fold, epochs):
        final = fold is None
        signature = {"provenance": self.provenance, "model": options, "config": self.config, "fold": fold,
                     "refit_epochs": epochs, "variant": variant}
        meta_path = folder / "metadata.json"
        if meta_path.exists():
            if not self.resume:
                raise FileExistsError(f"Обучение уже завершено в {folder}. Для продолжения укажите --resume")
            meta = json.loads(meta_path.read_bytes())
            if (meta["signature"] != signature or any(sha256_path(folder / name) != digest
                                                      for name, digest in meta["output_sha256"].items())):
                raise ValueError(f"Результаты или параметры обучения изменены в {folder}")
            return json.loads((folder / "metrics.json").read_bytes())
        train_x, _, train_ids = self.train
        if final:
            train_pos = np.arange(len(train_ids))
        else:
            train_pos, held_pos = self.source.folds[fold]
        seed = self.config["seed"]
        loader_seed = seed + (0 if final else fold)
        set_global_seed(seed)
        torch.set_num_threads(self.config["cpu_threads"])
        scaler = fit_preprocessor(train_x[train_pos], "descriptors") if options["architecture"] == "hybrid" else None
        train_loader = self.loader(self.train, train_pos, scaler, True, loader_seed)
        evaluate_loader, reference = None, None
        if not final:
            evaluate_loader = self.loader(self.train, held_pos, scaler, False, seed)
            reference = pd.Series(self.train[1][held_pos], index=train_ids[held_pos])
        model = build_model(**options)
        print(f"{folder.relative_to(self.run_dir)} | {len(train_pos)} Train", flush=True)
        result = fit_model(model, train_loader, evaluate_loader, self.config, self.device,
                           checkpoint_dir=folder, epochs=epochs, signature=signature, resume=self.resume,
                           target_by_id=reference)
        if final:
            val = self.source.validation("descriptors")
            evaluate_loader = self.loader((val.X, val.y, val.row_ids), np.arange(len(val.y)), scaler, False, seed)
            reference = pd.Series(val.y, index=val.row_ids)
        metric = validate_one_epoch(model, evaluate_loader, get_loss_function("huber", self.config["loss"]["delta"]),
                                    self.device, target_by_id=reference)
        ids, pred = metric.pop("row_ids"), metric.pop("predictions")
        if not np.array_equal(ids, reference.index):
            raise ValueError("Порядок прогнозов расходится с контрольными row_id")
        groups = self.source.rows["validation" if final else "train"].loc[ids, "structural_group_id"]
        predictions = pd.DataFrame({"row_id": ids, "y_true": reference.to_numpy(), "y_pred": pred,
                                    "structural_group_id": groups.to_numpy()})
        outputs = ["model.pt", "model_config.json", "graph_feature_schema.json", "training_history.csv",
                   "metrics.json", "predictions.csv"]
        if final:
            write_table(predictions, folder / "validation_predictions.csv")
            results, oof = self.fold_outputs(options, variant)
            write_table(results, folder / "cv_results.csv")
            write_table(oof, folder / "oof_predictions.csv")
            outputs += ["validation_predictions.csv", "cv_results.csv", "oof_predictions.csv"]
        if scaler is not None:
            with atomic_path(folder / "scaler.joblib") as draft:
                joblib.dump(scaler, draft)
            outputs.append("scaler.joblib")
        write_table(predictions, folder / "predictions.csv")
        write_table(pd.DataFrame(result["history"]), folder / "training_history.csv")
        save_checkpoint({k: v.detach().cpu() for k, v in model.state_dict().items()}, folder / "model.pt")
        write_json(folder / "model_config.json", options)
        with atomic_path(folder / "graph_feature_schema.json") as draft:
            draft.write_bytes(self.schema.read_bytes())
        metrics = {**metric, "macro_group_mae": float((reference - pred).abs().groupby(groups).mean().mean()),
                   "best_epoch": epochs if final else result["best_epoch"], "trained_epochs": len(result["history"]),
                   "train_seconds": result["fit_time_seconds"], "parameters": sum(p.numel() for p in model.parameters()),
                   "architecture": options["architecture"], "depth": options["depth"], "variant": variant, "fold": fold}
        write_json(folder / "metrics.json", metrics)
        write_json(meta_path, {"signature": signature, "training_scope": "train_only" if final else "cv_train_only",
                               "seed": seed, "loader_seed": loader_seed, "n_train": len(train_pos), "n_evaluated": len(ids),
                               "device": str(self.device), "node_dim": 52, "edge_dim": 14,
                               "parameters": metrics["parameters"], "test_evaluated": False,
                               "output_sha256": {name: sha256_path(folder / name) for name in outputs}})
        print(f"{folder.relative_to(self.run_dir)} | MAE {metrics['mae']:.5f} | {metrics['best_epoch']} epochs", flush=True)
        return metrics

    def fold_outputs(self, options, variant):
        scores, frames = [], []
        base = self.directory(options, variant) / "cv"
        for fold in range(len(self.source.folds)):
            path = base / f"fold_{fold}"
            scores.append(json.loads((path / "metrics.json").read_bytes()))
            frame = pd.read_csv(path / "predictions.csv")
            expected = self.train[2][self.source.folds[fold][1]]
            if not np.array_equal(frame.row_id, expected):
                raise ValueError("OOF-прогнозы расходятся с сохранённым фолдом")
            frames.append(frame.assign(fold=fold))
        oof = pd.concat(frames, ignore_index=True).sort_values("row_id")
        if not np.array_equal(oof.row_id, self.train[2]):
            raise ValueError("Не все обучающие графы получили один OOF-прогноз")
        return pd.DataFrame(scores), oof

    def cross_validate(self, options, variant="full"):
        return pd.DataFrame([self.fit(options, variant, fold) for fold in range(len(self.source.folds))])

    def best_depths(self, architectures):
        choices = {}
        for arch in architectures:
            candidates = []
            for depth in self.config["message_passing_depths"]:
                options = model_options(self.config, arch, depth)
                records, _ = self.fold_outputs(options, "full")
                candidates.append((records.mae.mean(), depth))
            choices[arch] = min(candidates)
        return choices

    def benchmark(self, architecture, depth, mode):
        families = ARCHITECTURES if architecture == "all" else (architecture,)
        depths = self.config["message_passing_depths"] if depth == "all" else [int(depth)]
        if mode in ("full", "cv"):
            for arch in families:
                if arch in ARCHITECTURES:
                    for layers in depths:
                        self.cross_validate(model_options(self.config, arch, layers))
            if architecture in ("all", "atom_pooling"):
                self.cross_validate(model_options(self.config, "atom_pooling", 3))
            if architecture in ("all", "hybrid"):
                choices = self.best_depths(ARCHITECTURES)
                best = min(choices, key=lambda arch: (choices[arch], arch))
                self.cross_validate(model_options(self.config, "hybrid", choices[best][1], backbone=best))
        if mode in ("full", "ablation"):
            choices = self.best_depths(ARCHITECTURES)
            best = min(choices, key=lambda arch: (choices[arch], arch))
            if mode == "full":
                for arch in (*ARCHITECTURES, "atom_pooling", "hybrid"):
                    layers = 3 if arch == "atom_pooling" else choices[best if arch == "hybrid" else arch][1]
                    options = model_options(self.config, arch, layers, backbone=best if arch == "hybrid" else "gine")
                    cv, _ = self.fold_outputs(options, "full")
                    self.fit(options, "full", None, int(cv.best_epoch.median()))
            else:
                edge = min(ARCHITECTURES[1:], key=lambda arch: (choices[arch], arch))
                layers = choices[edge][1]
                for variant in ABLATIONS:
                    self.cross_validate(model_options(self.config, edge, layers, variant), variant)
                if edge != best:
                    self.cross_validate(model_options(self.config, "hybrid", layers, backbone=edge), "graph_descriptors")
        rows = [json.loads(p.read_bytes()) for p in sorted(self.run_dir.glob("**/cv/fold_*/metrics.json"))
                if (p.parent / "metadata.json").is_file()]
        write_table(pd.DataFrame(rows), self.run_dir / "cv_results.csv")
