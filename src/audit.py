import argparse
import csv
import json
from pathlib import Path

from pharmalab.audit import audit
from pharmalab.schema import DEFAULT_DATASET

__all__ = ["audit"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Сводка по молекулярным структурам AqSolDB")
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()
    try:
        result = audit(args.csv)
    except (OSError, csv.Error, ValueError) as exc:
        parser.exit(1, f"Ошибка проверки {args.csv}: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
