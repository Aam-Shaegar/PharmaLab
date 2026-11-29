from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from .fingerprints import calculate_fingerprint, tanimoto_similarity
from .molecules import canonical_smiles, parse_smiles


EXAMPLE_SMILES = (
    "OCC", "C1=CC=CC=C1", "CC(=O)[O-].[Na+]", "CC(=O)[O-]", "CC[NH3+]", "[NH3+]CC(=O)[O-]",
    "CC(=O)C", "C=C(O)C", "C[C@H](O)F", "[13CH4]", "[Na+].[Cl-]", "CCO.O",
)


def _measure(mol: Chem.Mol) -> dict:
    return {
        "canonical_smiles": canonical_smiles(mol),
        "formula": rdMolDescriptors.CalcMolFormula(mol, separateIsotopes=True),
        "mol_wt": Descriptors.MolWt(mol),
        "formal_charge": Chem.GetFormalCharge(mol),
        "num_fragments": len(Chem.GetMolFrags(mol)),
        "log_p": Descriptors.MolLogP(mol),
        "tpsa": Descriptors.TPSA(mol),
    }


def _conclusions(results: pd.DataFrame) -> str:
    changed = results["after_canonical_smiles"] != results["before_canonical_smiles"]
    counts = changed.groupby(results["operation"], sort=False).agg(["sum", "size"])
    cases = results.set_index(["raw_smiles", "operation"])
    salt = cases.loc[("CC(=O)[O-].[Na+]", "FragmentParent")]
    glycine = cases.loc[("[NH3+]CC(=O)[O-]", "Uncharger")]
    enol = cases.loc[("C=C(O)C", "CanonicalTautomer")]
    lines = [
        "# Влияние стандартизации на химическую форму",
        "",
        "Каждая операция применена к отдельной копии исходной структуры. "
        "Число изменений учитывает различия между каноническими изомерическими SMILES до и после операции.",
        "",
        "| Операция | Число структур | Изменено |",
        "| --- | ---: | ---: |",
        *[f"| {op} | {row['size']} | {row['sum']} |" for op, row in counts.iterrows()],
        "",
        f"Для ацетата натрия FragmentParent выделил `{salt.after_canonical_smiles}`. "
        f"Число компонентов изменилось с {salt.before_num_fragments} до {salt.after_num_fragments}, "
        f"молярная масса — с {salt.before_mol_wt:.3f} до {salt.after_mol_wt:.3f} г/моль. "
        "Измеренная растворимость соли относится к образцу, в состав которого входил натрий.",
        "",
        f"Uncharger преобразовал цвиттер-ион глицина из `{glycine.before_canonical_smiles}` "
        f"в `{glycine.after_canonical_smiles}`. Суммарный формальный заряд до и после равен "
        f"{glycine.after_formal_charge}. Проверка заряда отдельных атомов выявляет перераспределение протонов.",
        "",
        f"Для енола ацетона выбран таутомер `{enol.after_canonical_smiles}`. "
        f"Молекулярная формула {enol.before_formula} сохранилась, TPSA изменилась с "
        f"{enol.before_tpsa:.2f} до {enol.after_tpsa:.2f} Å². Коэффициент Танимото между "
        f"отпечатками Morgan двух форм равен {enol.tanimoto_similarity:.3f}. "
        "Положение равновесия в экспериментальном растворе зависит от условий измерения.",
        "",
        "При подготовке выборки для LogS используются изомерические канонические SMILES исходных форм. "
        "Удаление фрагмента, перенос протона и выбор таутомера в этом эксперименте служат для диагностики.",
    ]
    return "\n".join(lines) + "\n"


def run_experiments(directory: Path) -> None:
    operations = {
        "Cleanup": rdMolStandardize.Cleanup,
        "Normalize": rdMolStandardize.Normalize,
        "FragmentParent": rdMolStandardize.FragmentParent,
        "Uncharger": rdMolStandardize.Uncharger().uncharge,
        "CanonicalTautomer": rdMolStandardize.TautomerEnumerator().Canonicalize,
    }
    rows = []
    for smiles in EXAMPLE_SMILES:
        source = parse_smiles(smiles)
        before = _measure(source)
        fingerprint = calculate_fingerprint(source)
        for name, operation in operations.items():
            product = operation(Chem.Mol(source))
            Chem.SanitizeMol(product)
            rows.append({
                "raw_smiles": smiles,
                "operation": name,
                **{f"before_{key}": value for key, value in before.items()},
                **{f"after_{key}": value for key, value in _measure(product).items()},
                "tanimoto_similarity": tanimoto_similarity(fingerprint, calculate_fingerprint(product)),
            })
    results = pd.DataFrame(rows)
    directory.mkdir(parents=True, exist_ok=True)
    results.to_csv(directory / "standardization_experiments.csv", index=False)
    (directory / "standardization_conclusions.md").write_text(_conclusions(results), encoding="utf-8")
