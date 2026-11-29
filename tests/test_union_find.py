import pytest

from pharmalab.union_find import UnionFind


def test_initial_components_include_every_element():
    assert UnionFind(4).get_components() == [[0], [1], [2], [3]]
    assert UnionFind(0).get_components() == []


def test_union_returns_whether_components_changed():
    groups = UnionFind(3)
    assert groups.union(1, 2)
    assert not groups.union(2, 1)
    assert not groups.union(2, 2)


def test_transitive_links_preserve_singletons():
    groups = UnionFind(6)
    for a, b in [(3, 4), (1, 2), (2, 0)]:
        groups.union(a, b)
    assert groups.connected(0, 2)
    assert not groups.connected(1, 3)
    assert groups.get_components() == [[0, 1, 2], [3, 4], [5]]


@pytest.mark.parametrize("x", [-1, 3, 2.5, "2", True])
def test_bad_index_raises_value_error(x):
    groups = UnionFind(3)
    with pytest.raises(ValueError):
        groups.find(x)
    with pytest.raises(ValueError):
        groups.union(1, x)


@pytest.mark.parametrize("size", [-1, 1.0, True])
def test_invalid_size_is_rejected(size):
    with pytest.raises(ValueError):
        UnionFind(size)
