import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype

from .schema import DATASET_COLUMNS, DEFAULT_DATASET, MANIFEST_PATH


def load_dataset(path: str | Path, *, expected_sha256: str | None = None) -> pd.DataFrame:
    with Path(path).open("rb") as source:
        if expected_sha256 is not None:
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
            if checksum != expected_sha256:
                raise ValueError(f"SHA-256 исходного CSV расходится с манифестом: {checksum}")
            source.seek(0)
        with io.TextIOWrapper(source, encoding="utf-8-sig", newline="") as text:
            header = next(csv.reader(text, strict=True), [])
            if not header or any(not name.strip() for name in header):
                raise ValueError("CSV содержит пустой заголовок")
            if len(header) != len(set(header)):
                raise ValueError("Имена столбцов CSV должны быть уникальны")
            text.seek(0)
            return pd.read_csv(text)


def validate_schema(df: pd.DataFrame) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_shape = manifest["expected_rows"], manifest["expected_columns"]
    if df.shape != expected_shape:
        raise ValueError(f"Размер таблицы {df.shape}, ожидалось {expected_shape}")
    if not df.columns.is_unique:
        raise ValueError("Имена столбцов должны быть уникальны")
    if tuple(df.columns) != DATASET_COLUMNS:
        missing = sorted(set(DATASET_COLUMNS).difference(df.columns))
        extra = sorted(set(df.columns).difference(DATASET_COLUMNS))
        raise ValueError(f"Нарушена схема AqSolDB или порядок столбцов. Пропущены {missing}, лишние {extra}")


def validate_target(df: pd.DataFrame) -> None:
    if "Solubility" not in df:
        raise ValueError("Отсутствует целевой столбец Solubility")
    values = df["Solubility"]
    if not is_numeric_dtype(values.dtype) or is_bool_dtype(values.dtype) or is_complex_dtype(values.dtype):
        raise ValueError("Solubility должен содержать действительные числа")
    if values.isna().any() or not np.isfinite(values).all():
        raise ValueError("Solubility содержит пропуски или бесконечные значения")


def main() -> None:
    parser = argparse.ArgumentParser(description="Проверка оригинального CSV AqSolDB")
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        df = load_dataset(args.path, expected_sha256=manifest["sha256"])
        validate_schema(df)
        validate_target(df)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(1, f"Ошибка проверки AqSolDB: {exc}\n")
    print(f"AqSolDB {manifest['version']}: {df.shape[0]} строк, {df.shape[1]} столбцов, SHA-256 совпадает")
