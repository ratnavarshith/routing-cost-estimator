"""RoutingCostEstimator AnalysisPass plus functional ranking shortcuts.

The AnalysisPass is the spec-mandated form: drop it into a PassManager and it
writes `property_set["predicted_routing_overhead"]`. But ranking many backends
by building a PassManager each time is wasteful, so `predict_overhead` and
`rank_backends` call the same heuristic directly — the pass and the functions
share one `CostHeuristic`.
"""
from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.converters import dag_to_circuit
from qiskit.transpiler.basepasses import AnalysisPass

from .coupling import CouplingData, from_backend, from_coupling_map
from .heuristics import CostHeuristic, DistanceSumHeuristic


def _as_coupling_data(backend_or_coupling) -> CouplingData:
    """Coerce a backend, CouplingMap, edge-iterable, or CouplingData to CouplingData."""
    if isinstance(backend_or_coupling, CouplingData):
        return backend_or_coupling
    if hasattr(backend_or_coupling, "coupling_map"):
        return from_backend(backend_or_coupling)
    return from_coupling_map(backend_or_coupling)


class RoutingCostEstimator(AnalysisPass):
    """AnalysisPass that annotates a DAG with a predicted routing overhead.

    After the pass runs, `property_set["predicted_routing_overhead"]` holds the
    heuristic's scalar prediction. Being an AnalysisPass it never mutates the DAG.
    """

    def __init__(self, coupling, heuristic: CostHeuristic | None = None):
        super().__init__()
        self.coupling = _as_coupling_data(coupling)
        self.heuristic = heuristic or DistanceSumHeuristic()

    def run(self, dag) -> None:
        circuit = dag_to_circuit(dag)
        self.property_set["predicted_routing_overhead"] = self.heuristic.predict(
            circuit, self.coupling
        )


def predict_overhead(
    circuit: QuantumCircuit,
    backend_or_coupling,
    heuristic: CostHeuristic | None = None,
) -> float:
    """Predicted routing_overhead for `circuit` on the given backend/coupling map.

    Functional shortcut over `heuristic.predict` — no PassManager required.
    """
    heuristic = heuristic or DistanceSumHeuristic()
    coupling = _as_coupling_data(backend_or_coupling)
    return heuristic.predict(circuit, coupling)


def rank_backends(
    circuit: QuantumCircuit,
    backends,
    heuristic: CostHeuristic | None = None,
) -> list[tuple[str, float]]:
    """Rank `backends` for `circuit` by predicted routing overhead, ascending.

    Returns (backend_name, predicted_overhead) pairs, cheapest routing first —
    the intended pre-flight use: pick a backend before paying for a full compile.
    Backend names come from `scxb.backends.backend_name`.
    """
    from scxb.backends import backend_name

    scored = [
        (backend_name(b), predict_overhead(circuit, b, heuristic))
        for b in backends
    ]
    return sorted(scored, key=lambda pair: pair[1])
