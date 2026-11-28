import sys

from pharmalab.fingerprint_build import build_fingerprints


if __name__ == "__main__":
    try:
        manifest = build_fingerprints()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Ошибка расчёта отпечатков: {exc}")
    print(
        f"Исходных строк: {manifest['total_rows']}, "
        f"отпечатков Morgan: {manifest['successful_rows']}, ошибок: {manifest['failed_rows']}"
    )
