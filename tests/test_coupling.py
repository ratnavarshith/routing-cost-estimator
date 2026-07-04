"""Tests for CouplingData (distance caching + degree).

coupling.py is implemented in Phase 1, so these run now.
"""
import networkx as nx
import pytest

from rce.coupling import CouplingData, from_coupling_map


def _line(n: int) -> CouplingData:
    # Path graph 0-1-2-...-(n-1); qubits k apart are exactly distance k.
    return from_coupling_map([(i, i + 1) for i in range(n - 1)])


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_line_distance_equals_index_gap(k):
    cd = _line(6)
    assert cd.distance(0, k) == k


def test_distance_is_symmetric():
    cd = _line(5)
    assert cd.distance(1, 4) == cd.distance(4, 1)


def test_self_distance_is_zero():
    assert _line(3).distance(2, 2) == 0


def test_avg_degree_of_line():
    # Path graph on n nodes has n-1 edges -> avg degree 2(n-1)/n.
    cd = _line(5)
    assert cd.avg_degree == pytest.approx(2 * 4 / 5)


def test_disconnected_raises_no_path():
    cd = from_coupling_map([(0, 1), (2, 3)])  # two components
    with pytest.raises(nx.NetworkXNoPath):
        cd.distance(0, 3)


# --- shortest_path ---

def test_shortest_path_on_line_visits_every_qubit_in_order():
    cd = _line(6)
    assert cd.shortest_path(0, 4) == [0, 1, 2, 3, 4]


def test_shortest_path_length_matches_distance():
    cd = _line(6)
    for a, b in [(0, 5), (1, 4), (2, 2)]:
        assert len(cd.shortest_path(a, b)) - 1 == cd.distance(a, b)


def test_shortest_path_self_is_single_node():
    assert _line(4).shortest_path(2, 2) == [2]


def test_shortest_path_disconnected_raises_no_path():
    cd = from_coupling_map([(0, 1), (2, 3)])
    with pytest.raises(nx.NetworkXNoPath):
        cd.shortest_path(0, 3)
