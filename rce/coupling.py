"""Precomputed coupling-map structure for cheap, repeated distance queries.

A `CouplingData` wraps a backend's coupling map as an undirected NetworkX graph
and caches all-pairs shortest-path distances. The point is amortization: when we
rank many circuits against one backend (or one circuit against many backends),
the shortest-path computation runs once per coupling map, not once per query.

Distance 1 = adjacent = no routing needed. Distance d between two qubits means a
SABRE router must insert roughly d-1 swaps to bring them together — this is the
signal the DistanceSumHeuristic reads (see heuristics.py).
"""
from __future__ import annotations

import networkx as nx


class CouplingData:
    """Undirected coupling graph plus cached shortest-path distances.

    Construct via `from_backend` or `from_coupling_map` rather than directly.
    """

    def __init__(self, graph: nx.Graph):
        self.graph = graph
        self.n_physical = graph.number_of_nodes()
        # Lazily populated cache: node -> {node: distance}. Filled on first
        # distance() call for a given source via single-source BFS.
        self._dist_cache: dict[int, dict[int, int]] = {}
        # Separate cache for full paths (used by AmortizedHeuristic), kept
        # apart from _dist_cache so distance()-only callers don't pay for
        # storing path lists they never asked for.
        self._path_cache: dict[int, dict[int, list[int]]] = {}

    def distance(self, a: int, b: int) -> int:
        """Shortest-path (hop) distance between physical qubits a and b.

        Raises networkx.NetworkXNoPath if the coupling graph is disconnected and
        a, b lie in different components (should not happen for real backends).
        """
        if a == b:
            return 0
        row = self._dist_cache.get(a)
        if row is None:
            row = nx.single_source_shortest_path_length(self.graph, a)
            self._dist_cache[a] = row
        if b not in row:
            raise nx.NetworkXNoPath(
                f"No path between qubits {a} and {b} in the coupling graph."
            )
        return row[b]

    def shortest_path(self, a: int, b: int) -> list[int]:
        """A shortest path from a to b as a list of physical qubits [a, ..., b].

        `len(path) - 1` equals `distance(a, b)`. Used by AmortizedHeuristic to
        find which coupling-map edges a routed interaction would occupy, so it
        can detect when two interactions would share a swap corridor. Raises
        networkx.NetworkXNoPath under the same conditions as `distance`.
        """
        if a == b:
            return [a]
        row = self._path_cache.get(a)
        if row is None:
            row = nx.single_source_shortest_path(self.graph, a)
            self._path_cache[a] = row
        if b not in row:
            raise nx.NetworkXNoPath(
                f"No path between qubits {a} and {b} in the coupling graph."
            )
        return row[b]

    @property
    def avg_degree(self) -> float:
        """Mean node degree of the coupling graph (connectivity of the hardware)."""
        n = self.graph.number_of_nodes()
        if n == 0:
            return 0.0
        return 2.0 * self.graph.number_of_edges() / n


def from_coupling_map(cmap) -> CouplingData:
    """Build CouplingData from a Qiskit CouplingMap (or an iterable of edges).

    Accepts either a `qiskit.transpiler.CouplingMap` (uses `.get_edges()`) or a
    raw iterable of (a, b) pairs. Directionality is dropped — routing distance is
    symmetric.
    """
    g = nx.Graph()
    edges = cmap.get_edges() if hasattr(cmap, "get_edges") else cmap
    g.add_edges_from((int(a), int(b)) for a, b in edges)
    return CouplingData(g)


def from_backend(backend) -> CouplingData:
    """Build CouplingData from a Qiskit BackendV2 (reads `backend.coupling_map`)."""
    cmap = getattr(backend, "coupling_map", None)
    if cmap is None:
        raise ValueError(
            f"Backend {type(backend).__name__} exposes no coupling_map; "
            "cannot estimate routing (e.g. bare AerSimulator has all-to-all "
            "connectivity and needs no routing)."
        )
    return from_coupling_map(cmap)
