import numpy as np
import pandas as pd
import torch
from matplotlib import colormaps
from rdkit.Chem.Draw import rdMolDraw2D
from torch_geometric.data import Batch

from ..ml.artifacts import write_json
from ..optimization.prediction_data import publish_directory
from ..split_files import sha256_path
from .graph_builder import graph_molecule


def input_times_gradient(model, graph):
    model.eval()
    batch = Batch.from_data_list([graph])
    batch.x = batch.x.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        prediction = model(batch).reshape(())
        gradient, = torch.autograd.grad(prediction, batch.x)
        saliency = (batch.x * gradient).abs().sum(dim=1).detach()
    if not torch.isfinite(saliency).all() or not torch.isfinite(prediction).item():
        raise ValueError("Карта чувствительности или прогноз содержат неконечные значения")
    return float(prediction.detach()), saliency.cpu().numpy()


def select_examples(predictions, seed=42, count=10):
    rows = predictions.sort_index()
    if (len(rows) < 2 * count or count < 1 or not rows.index.is_unique
            or not np.isfinite(rows.absolute_error).all()):
        raise ValueError("Для двух непересекающихся выборок нужны уникальные конечные ошибки Validation")
    large = rows.absolute_error.nlargest(count).index
    pool = rows.index.difference(large)
    random = np.sort(np.random.default_rng(seed).choice(pool.to_numpy(), size=count, replace=False))
    return [(int(idx), "largest_error") for idx in large] + [(int(idx), "random") for idx in random]


def draw_sensitivity(mol, scores, path):
    top = float(np.max(scores))
    relative = scores / top if top > 0 else np.zeros_like(scores)
    palette = colormaps["YlOrRd"]
    colors = {i: tuple(float(c) for c in palette(.10 + .83 * float(s))[:3]) for i, s in enumerate(relative)}
    drawing = rdMolDraw2D.MolDraw2DCairo(650, 400)
    drawing.drawOptions().addAtomIndices = True
    drawing.DrawMolecule(mol, highlightAtoms=list(colors), highlightAtomColors=colors, highlightBonds=[])
    drawing.FinishDrawing()
    path.write_bytes(drawing.GetDrawingText())
    return relative


def explanations_report(model, folder, inputs, reports):
    validation = inputs.source.validation("descriptors")
    predictions = inputs.check_predictions(folder / "validation_predictions.csv", validation.row_ids, validation.y)
    rows = pd.read_csv(inputs.source.processed / "clean_dataset.csv",
                       usecols=["row_id", "ID", "raw_smiles", "canonical_smiles"]).set_index("row_id")
    if not rows.index.is_unique:
        raise ValueError("Повторяющийся row_id в исходных структурах")
    identity = sha256_path(folder / "model.pt")
    molecules, atoms = [], []
    with publish_directory(reports / "explainability") as output:
        for idx, kind in select_examples(predictions):
            row = rows.loc[idx]
            if row.canonical_smiles != inputs.source.rows["validation"].at[idx, "canonical_smiles"]:
                raise ValueError("Каноническая структура в clean_dataset расходится с Validation")
            graph = inputs.store.graph(idx)
            mol = graph_molecule(row.canonical_smiles)
            prediction, scores = input_times_gradient(model, graph)
            if (not np.isclose(predictions.at[idx, "y_pred"], prediction, rtol=1e-5, atol=1e-5)
                    or scores.shape != (mol.GetNumAtoms(),)):
                raise ValueError("Карта атомов расходится со структурой или сохранённым прогнозом")
            image = f"row_{idx}.png"
            normalized = draw_sensitivity(mol, scores, output / image)
            molecules.append({"row_id": idx, "ID": row.ID, "selection": kind, "raw_smiles": row.raw_smiles,
                              "canonical_smiles": row.canonical_smiles, "actual_logs": predictions.at[idx, "y_true"],
                              "predicted_logs": prediction, "absolute_error": predictions.at[idx, "absolute_error"],
                              "model_architecture": model.architecture, "model_sha256": identity, "image": image})
            for atom, raw, relative in zip(mol.GetAtoms(), scores, normalized, strict=True):
                atoms.append({"row_id": idx, "atom_index": atom.GetIdx(), "element": atom.GetSymbol(),
                              "input_times_gradient": float(raw), "within_molecule_relative_score": float(relative)})
        pd.DataFrame(molecules).to_csv(output / "molecules.csv", index=False)
        pd.DataFrame(atoms).to_csv(output / "atom_scores.csv", index=False)
        write_json(output / "method.json", {
            "method": "input_times_gradient", "aggregation": "sum(abs(x * gradient), axis=atom_features)",
            "model_sha256": identity, "seed": 42, "atom_indices": "RDKit order for canonical_smiles",
            "selection": "ten largest validation absolute errors; ten sampled without replacement from the remainder",
            "visual_normalization": "divide by maximum score in the molecule, all zeros when maximum is zero",
        })
        lines = [
            "# Чувствительность прогноза к атомным признакам", "",
            f"Для модели {model.architecture} рассчитаны карты 20 молекул Validation. В десяти случаях "
            "абсолютная ошибка максимальна, ещё десять выбраны случайно среди остальных с seed 42. "
            "В таблице атомов хранится сумма абсолютных произведений входных характеристик на градиент прогноза. "
            "Номера на рисунке соответствуют индексам атомов в канонической записи. Более тёмный цвет обозначает "
            "большую чувствительность внутри данной молекулы.", "",
            "Эти оценки зависят от масштаба признаков, локальной производной и обученных весов. Для one-hot "
            "кодировки они описывают непрерывное продолжение модели в точке дискретного входа. Присвоить "
            "атомам экспериментально измеримые вклады в растворимость по этим оценкам нельзя.", "",
            "GNNExplainer обучает маску рёбер или входных признаков для сохранения конкретного прогноза "
            "при ограничении размера маски. Такой поиск подграфа отвечает на другой вопрос, чем локальная "
            "чувствительность к значениям признаков атома. "
            "[Ying et al., NeurIPS 2019](https://papers.nips.cc/paper/2019/hash/d80b7040b773199015de6d3b4293c8ff-Abstract.html).",
            "",
        ]
        (output / "conclusions.md").write_text("\n".join(lines), encoding="utf-8")
