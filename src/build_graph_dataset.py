import sys

from pharmalab.gnn.graph_build import build_graph_dataset


if __name__ == "__main__":
    try:
        manifest = build_graph_dataset()
    except (OSError, ValueError) as exc:
        sys.exit(f"Ошибка подготовки графов: {exc}")
    print(f"Построено {manifest['graph_count']} графов, всего {manifest['total_nodes']} атомов")
