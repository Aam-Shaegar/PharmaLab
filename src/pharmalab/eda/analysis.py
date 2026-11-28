import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..schema import DATASET_COLUMNS, DEFAULT_DATASET, PROJECT_ROOT
from ..validation import load_dataset
from .figures import write_figures
from .report import write_conclusions
from .statistics import (
    column_summary,
    correlations,
    duplicate_summary,
    finite_numeric,
    reliability_groups,
    target_statistics,
)


DEFAULT_REPORT = PROJECT_ROOT / "reports" / "eda"


def explore(path: Path, output: Path = DEFAULT_REPORT) -> None:
    data = load_dataset(path)
    missing = sorted(set(DATASET_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Отсутствуют столбцы AqSolDB: {', '.join(missing)}")

    target = finite_numeric(data["Solubility"])
    stats = target_statistics(target)
    columns = column_summary(data)
    repeats, smiles = duplicate_summary(data, target)
    groups = reliability_groups(data, target)
    matrices = correlations(data, target)

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        columns.to_csv(stage / "column_summary.csv")
        smiles.to_csv(stage / "duplicate_smiles.csv")
        groups.to_csv(stage / "reliability_groups.csv")
        (stage / "target_statistics.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        write_figures(stage / "figures", data, target, columns, groups, matrices)
        write_conclusions(stage / "conclusions.md", stats, columns, repeats, groups, matrices)
        (output / "figures").mkdir(exist_ok=True)
        for result in sorted(stage.rglob("*")):
            if result.is_file():
                result.replace(output / result.relative_to(stage))

    print(f"Размер таблицы: {data.shape[0]} строк, {data.shape[1]} столбцов")
    data.info()
    print("\nПервые пять записей")
    print(data.head().to_string(index=False))
    print("\nОписательная статистика числовых полей")
    print(data.describe().to_string())
    print("\nПропущенные значения по столбцам")
    print(columns["missing_count"].to_string())
    print(f"\nПовторные строки с идентичным исходным SMILES: {repeats['SMILES']}")
    for title, values in (
        ("Пять наибольших значений LogS", target.nlargest(5)),
        ("Пять наименьших значений LogS", target.nsmallest(5)),
    ):
        print(f"\n{title}")
        print(data.loc[values.dropna().index, ["ID", "Name", "SMILES", "Solubility"]].to_string(index=False))
    print("\nГруппы достоверности")
    print(groups.to_string())
    print(f"\nОтчёт: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Исследовательский анализ данных AqSolDB")
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT, help="Каталог результатов EDA")
    args = parser.parse_args()
    try:
        explore(args.csv, args.output)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Ошибка анализа {args.csv}: {exc}\n")
