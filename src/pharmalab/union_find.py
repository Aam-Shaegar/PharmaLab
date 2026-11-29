from numbers import Integral


class UnionFind:
    def __init__(self, size: int):
        if isinstance(size, bool) or not isinstance(size, Integral) or size < 0:
            raise ValueError("Размер должен быть целым неотрицательным числом")
        self._parents = list(range(size))
        self._sizes = [1] * size

    def find(self, x: int) -> int:
        if isinstance(x, bool) or not isinstance(x, Integral) or not 0 <= x < len(self._parents):
            raise ValueError(f"Индекс вне множества: {x!r}")
        while x != self._parents[x]:
            self._parents[x] = self._parents[self._parents[x]]
            x = self._parents[x]
        return x

    def union(self, x: int, y: int) -> bool:
        first, second = self.find(x), self.find(y)
        if first == second:
            return False
        if self._sizes[first] < self._sizes[second]:
            first, second = second, first
        self._parents[second] = first
        self._sizes[first] += self._sizes[second]
        return True

    def connected(self, x: int, y: int) -> bool:
        return self.find(x) == self.find(y)

    def get_components(self) -> list[list[int]]:
        groups = {}
        for i in range(len(self._parents)):
            groups.setdefault(self.find(i), []).append(i)
        return list(groups.values())
