import argparse

from pharmalab.split_build import build_splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сформировать и проверить два разбиения AqSolDB")
    parser.add_argument("--initialize-lock", action="store_true",
                        help="Зафиксировать первые проверенные индексы при отсутствии контрольных сумм")
    args = parser.parse_args()
    try:
        results = build_splits(initialize_lock=args.initialize_lock)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Ошибка разбиения AqSolDB: {exc}\n")
    for method, result in results.items():
        print(f"{method}: train={result['train_rows']}, validation={result['validation_rows']}, test={result['test_rows']}")
