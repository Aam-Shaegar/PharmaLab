import argparse
from pathlib import Path

from pharmalab.gnn.final_evaluation import evaluate_frozen, freeze_candidates
from pharmalab.schema import PROJECT_ROOT


def main(argv=None):
    parser = argparse.ArgumentParser(description="Фиксация кандидатов и итоговая оценка растворимости")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/final_evaluation.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--random-comparison", action="store_true")
    args = parser.parse_args(argv)
    if args.freeze:
        protocol = freeze_candidates(PROJECT_ROOT, args.config)
        print(f"Зафиксированы {len(protocol['candidate_artifacts'])} кандидатов. Основная модель {protocol['primary_model']}")
    elif args.random_comparison:
        from pharmalab.gnn.random_comparison import run_random_comparison
        run_random_comparison(PROJECT_ROOT, args.config)
    else:
        state = evaluate_frozen(PROJECT_ROOT, args.config)
        print(f"Test: {state['test_rows']} молекул, {state['evaluated_candidates']} зафиксированных моделей")


if __name__ == "__main__":
    main()
