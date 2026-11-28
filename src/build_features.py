import sys

from pharmalab.feature_build import build_features


if __name__ == "__main__":
    try:
        result = build_features()
    except (ValueError, OSError) as exc:
        sys.exit(f"Ошибка расчёта дескрипторов: {exc}")
    print(f"Обработано {result['total_rows']}, векторов {result['successful_rows']}, ошибок {result['failed_rows']}")
