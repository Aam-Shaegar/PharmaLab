import argparse
import json
from pathlib import Path

from pharmalab.dl.device import resolve_device
from pharmalab.gnn.experiment import ARCHITECTURES, GraphExperiment, write_json
from pharmalab.gnn.integrity import verify_completed_folds, verify_graph_source
from pharmalab.gnn.smoke import overfit_graphs, probe_operators
from pharmalab.schema import PROJECT_ROOT


def read_config(path):
    config = json.loads(path.read_bytes())
    fixed = {"allow_test_evaluation": False, "graph_schema_version": "1.0", "split_method": "hybrid_scaffold",
             "dtype": "float32", "node_dim": 52, "edge_dim": 14, "cv_folds": 3, "normalization": "layer_norm",
             "architectures": list(ARCHITECTURES), "message_passing_depths": [3, 5],
             "pooling": ["mean", "sum"], "residual_connections": True}
    if any(config.get(name) != value for name, value in fixed.items()) or config["allow_test_evaluation"] is not False:
        raise ValueError("Конфигурация расходится с протоколом графовых представлений и разбиения")
    if (config["optimizer"]["name"] != "adamw" or config["loss"]["name"] != "huber"
            or config["scheduler"]["name"] != "cosine_annealing" or config["early_stopping"]["monitor"] != "mae"
            or config["training"]["num_workers"] != 0):
        raise ValueError("Неподдерживаемые параметры обучения GNN")
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description="Сравнить графовые регрессоры водной растворимости")
    parser.add_argument("--architecture", choices=(*ARCHITECTURES, "atom_pooling", "hybrid", "all"), default="all")
    parser.add_argument("--depth", choices=("3", "5", "all"), default="all")
    parser.add_argument("--mode", choices=("smoke", "cv", "full", "ablation", "embeddings", "explain", "report"), required=True)
    parser.add_argument("--device", choices=("cpu", "mps"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/gnn.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts/gnn")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    config = read_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    device = resolve_device(args.device or config["device"])
    config["device"] = str(device)
    run = args.output_dir / f"v{config['experiment_version']}-{device}-seed{config['seed']}"
    if args.mode == "smoke" or device.type == "mps":
        try:
            operators = probe_operators(device, config["seed"])
        except (RuntimeError, NotImplementedError) as error:
            write_json(run / "operator_check.json", {"device": str(device), "passed": False, "error": str(error)})
            raise
        write_json(run / "operator_check.json", {"device": str(device), "passed": True, "operators": operators})
    if args.mode == "smoke":
        results = [overfit_graphs(arch, config["seed"]) for arch in ARCHITECTURES]
        write_json(run / "smoke.json", {"operators": operators, "overfit": results, "device": str(device)})
        print(json.dumps(results), flush=True)
        return
    verify_graph_source(PROJECT_ROOT)
    verify_completed_folds(run)
    if args.mode in ("embeddings", "explain", "report"):
        from pharmalab.gnn.analysis import run_analysis
        run_analysis(PROJECT_ROOT, run, PROJECT_ROOT / "reports/gnn", "full" if args.mode == "report" else args.mode)
        return
    if args.mode in ("full", "ablation") and (args.depth != "all" or args.architecture != "all"):
        parser.error("Полный эксперимент и абляции требуют всех семейств и обеих глубин")
    if args.architecture == "atom_pooling" and args.depth == "5":
        parser.error("Контрольная модель использует три блока")
    GraphExperiment(PROJECT_ROOT, run, config, device, args.resume).benchmark(args.architecture, args.depth, args.mode)
    if args.mode in ("full", "ablation"):
        from pharmalab.gnn.analysis import run_analysis
        section = "leaderboard" if args.mode == "full" else "ablation"
        run_analysis(PROJECT_ROOT, run, PROJECT_ROOT / "reports/gnn", section)


if __name__ == "__main__":
    main()
