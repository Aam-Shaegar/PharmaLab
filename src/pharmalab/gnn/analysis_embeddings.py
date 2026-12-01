import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ..features import FEATURE_NAMES
from ..optimization.prediction_data import publish_directory
from ..split_files import sha256_path
from .dataset import MolecularGraphDataset, create_dataloader


def project_representations(train, validation, *, scale=False, seed=42):
    if scale:
        scaler = StandardScaler().fit(train)
        train, validation = scaler.transform(train), scaler.transform(validation)
    transform = PCA(n_components=2, svd_solver="randomized", iterated_power=7, random_state=seed)
    transform.fit(train)
    return transform.transform(train), transform.transform(validation), transform.explained_variance_ratio_


@torch.inference_mode()
def encode_dataset(model, dataset):
    model.eval()
    embeddings, predictions, ids = [], [], []
    for batch in create_dataloader(dataset, batch_size=128, shuffle=False, seed=42):
        embeddings.append(model.encode(batch).cpu().numpy())
        predictions.append(model(batch).flatten().cpu().numpy())
        ids.append(batch.row_id.flatten().cpu().numpy())
    z, y, indices = np.concatenate(embeddings), np.concatenate(predictions), np.concatenate(ids)
    if z.shape != (len(dataset), 256) or not np.isfinite(z).all() or not np.isfinite(y).all():
        raise ValueError("Графовый encoder должен вернуть 256 конечных компонент для каждой молекулы")
    return z, y, indices


def draw_projection(training, validation, labels, variance, name, path):
    figure = Figure(figsize=(13, 7.5), layout="constrained")
    axes = list(figure.subplots(2, 3).ravel())
    axes[-1].set_visible(False)
    properties = (
        ("LogS", "Экспериментальная растворимость", "LogS"),
        ("MolWt", "Молярная масса", "г/моль"),
        ("MolLogP", "Липофильность", "LogP"),
        ("structural_group_id", "Структурные группы", ""),
        ("absolute_error", "Абсолютная ошибка GNN", "LogS"),
    )
    for ax, (key, title, unit) in zip(axes, properties):
        ax.scatter(training[:, 0], training[:, 1], s=3, color="#ccd1d5", alpha=.35, rasterized=True)
        if key == "structural_group_id":
            groups = labels[key]
            multiple = groups.value_counts()
            featured = multiple[multiple > 1].sort_index().nlargest(6).index
            remaining = ~groups.isin(featured)
            ax.scatter(*validation[remaining].T, s=9, color="#909798", alpha=.5, label="Остальные")
            for g in featured:
                xy = validation[groups.eq(g)]
                ax.scatter(*xy.T, s=23, label=f"{g} (n={len(xy)})")
            ax.legend(fontsize=6, loc="best")
        else:
            points = ax.scatter(*validation.T, c=labels[key], s=8, cmap="viridis", alpha=.8, rasterized=True)
            figure.colorbar(points, ax=ax, shrink=.73, label=unit)
        ax.set(title=title, xlabel=f"PC1 ({variance[0]:.1%})", ylabel=f"PC2 ({variance[1]:.1%})")
    figure.suptitle(f"{name} · проекция Validation на компоненты Train")
    figure.savefig(path, dpi=150)


def embeddings_report(model, folder, inputs, reports):
    representations, metadata = {}, {}
    for partition in ("train", "validation"):
        if partition == "train":
            x, y, ids = inputs.source.training_arrays("descriptors")
            bits, target, bit_ids = inputs.source.training_arrays("morgan")
        else:
            desc = inputs.source.validation("descriptors")
            fp = inputs.source.validation("morgan")
            x, y, ids = desc.X, desc.y, desc.row_ids
            bits, target, bit_ids = fp.X, fp.y, fp.row_ids
        data = MolecularGraphDataset(inputs.store, ids, y)
        embeddings, pred, output_ids = encode_dataset(model, data)
        if (not np.array_equal(ids, output_ids) or not np.array_equal(ids, bit_ids)
                or not np.array_equal(target, y)):
            raise ValueError("Порядок графов расходится со строками дескрипторов или Morgan")
        rows = inputs.source.rows[partition].loc[ids]
        groups = rows.structural_group_id.to_numpy()
        if partition == "validation":
            inputs.check_predictions(folder / "validation_predictions.csv", ids, y, pred)
        representations[partition] = {"descriptors": x, "morgan": bits, "gnn": embeddings}
        metadata[partition] = pd.DataFrame({
            "row_id": ids, "structural_group_id": groups, "LogS": y, "prediction": pred,
            "absolute_error": np.abs(pred - y), "MolWt": x[:, FEATURE_NAMES.index("MolWt")],
            "MolLogP": x[:, FEATURE_NAMES.index("MolLogP")],
        })
    var_table = []
    with publish_directory(reports / "embeddings") as output:
        projections = {part: {} for part in representations}
        labels = metadata["validation"]
        for key, name in (("descriptors", "Дескрипторы"), ("morgan", "Morgan"), ("gnn", "GNN")):
            train_xy, val_xy, var = project_representations(
                representations["train"][key], representations["validation"][key], scale=key == "descriptors",
            )
            projections["train"][f"{key}_pca"] = train_xy
            projections["validation"][f"{key}_pca"] = val_xy
            var_table.append({"representation": key, "pc1_variance_ratio": var[0], "pc2_variance_ratio": var[1]})
            draw_projection(train_xy, val_xy, labels, var, name, output / f"{key}_pca.png")
        for part, features in representations.items():
            arrays = {name: metadata[part][name].to_numpy() for name in metadata[part]}
            np.savez_compressed(output / f"{part}_embeddings.npz", embeddings=features["gnn"], **arrays,
                                model_sha256=sha256_path(folder / "model.pt"), **projections[part])
        variance = pd.DataFrame(var_table)
        variance.to_csv(output / "explained_variance.csv", index=False)
        lines = [
            "# Представления молекул", "",
            f"Две главные компоненты рассчитаны по {len(metadata['train'])} молекулам Train. "
            f"Серым фоном показан Train, цветом — {len(labels)} молекул Validation. "
            f"Графовый encoder {model.architecture} выбран среди чистых GNN по CV MAE. "
            "Окраска по ошибке относится к одной и той же графовой модели на всех трёх рисунках.", "",
            "| Вход PCA | Доля дисперсии PC1 | Доля дисперсии PC2 | Суммарная доля |",
            "| --- | ---: | ---: | ---: |",
        ]
        for row in variance.itertuples():
            lines.append(f"| {row.representation} | {row.pc1_variance_ratio:.1%} | {row.pc2_variance_ratio:.1%} | "
                         f"{row.pc1_variance_ratio + row.pc2_variance_ratio:.1%} |")
        lines.extend(["", "Дескрипторы приведены к единичной дисперсии по Train из-за разных физических единиц. "
                      "Для битов и графовых embeddings использовано центрирование PCA. Качество регрессии измеряется "
                      "по ошибкам на исходной выборке. Двумерная проекция сохраняет только указанную долю дисперсии.",
                      "", f"В Validation представлены {labels.structural_group_id.nunique()} структурных групп. "
                      "Легенда выделяет до шести крупнейших повторяющихся групп. Идентификатор каждой структуры "
                      "сохранён вместе с её координатами.", ""])
        (output / "conclusions.md").write_text("\n".join(lines), encoding="utf-8")
