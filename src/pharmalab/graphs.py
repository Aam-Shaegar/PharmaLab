from numbers import Integral

import numpy as np


def _is_index(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def build_adjacency_matrix(num_nodes: int, edges: list[tuple[int, int]]) -> np.ndarray:
    if not _is_index(num_nodes) or num_nodes < 0:
        raise ValueError("Число вершин должно быть целым и неотрицательным")
    matrix = np.zeros((num_nodes, num_nodes), dtype=np.int32)
    for start, end in edges:
        if not all(_is_index(i) and 0 <= i < num_nodes for i in (start, end)):
            raise ValueError(f"Индекс вершины за границами графа: {(start, end)}")
        if start == end:
            raise ValueError(f"Самопетля в вершине {start}")
        if matrix[start, end]:
            raise ValueError(f"Повторное ребро: {(start, end)}")
        matrix[start, end] = matrix[end, start] = 1
    return matrix


def _validate_adjacency(matrix: np.ndarray) -> None:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Матрица смежности должна быть квадратной")
    if not np.array_equal(matrix, matrix.T) or matrix.diagonal().any():
        raise ValueError("Ожидается симметричная матрица с нулевой диагональю")
    if not ((matrix == 0) | (matrix == 1)).all():
        raise ValueError("Значения бинарной матрицы должны быть 0 или 1")


def get_node_degrees(adjacency: np.ndarray) -> np.ndarray:
    _validate_adjacency(adjacency)
    return adjacency.sum(axis=1, dtype=np.int32)


def count_connected_components(adjacency: np.ndarray) -> int:
    _validate_adjacency(adjacency)
    visited = np.zeros(len(adjacency), dtype=bool)
    count = 0
    for node in range(len(visited)):
        if visited[node]:
            continue
        count += 1
        visited[node] = True
        stack = [node]
        while stack:
            current = stack.pop()
            neighbours = np.flatnonzero((adjacency[current] != 0) & ~visited)
            visited[neighbours] = True
            stack.extend(neighbours)
    return count
