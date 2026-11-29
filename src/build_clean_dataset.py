import sys

from pharmalab.clean_build import build_clean_dataset


if __name__ == "__main__":
    try:
        manifest = build_clean_dataset()
    except (ValueError, OSError) as exc:
        sys.exit(f"Ошибка подготовки AqSolDB: {exc}")
    print(
        f"Исходных строк: {manifest['input_rows']}, сохранено: {manifest['kept_rows']}, "
        f"исключено: {manifest['excluded_rows']}, в карантине: {manifest['quarantined_rows']}"
    )
