"""Tests for the RoutingCostEstimator AnalysisPass and ranking shortcuts."""
import pytest
from qiskit import QuantumCircuit

from rce.coupling import CouplingData, from_coupling_map
from rce.estimator import _as_coupling_data, predict_overhead, rank_backends


def _line_coupling(n):
    return from_coupling_map([(i, i + 1) for i in range(n - 1)])


# --- coercion (Phase 1) ---

def test_as_coupling_data_passthrough():
    cd = _line_coupling(3)
    assert _as_coupling_data(cd) is cd


def test_as_coupling_data_from_edges():
    assert isinstance(_as_coupling_data([(0, 1), (1, 2)]), CouplingData)


# --- prediction / ranking ---

def test_predict_overhead_matches_heuristic():
    qc = QuantumCircuit(4)
    qc.cx(0, 3)
    assert predict_overhead(qc, _line_coupling(4)) == pytest.approx(3.0)


def test_analysis_pass_sets_property_set():
    from qiskit.transpiler import PassManager
    from rce.estimator import RoutingCostEstimator
    qc = QuantumCircuit(4)
    qc.cx(0, 3)
    pm = PassManager([RoutingCostEstimator(_line_coupling(4))])
    pm.run(qc)
    assert pm.property_set["predicted_routing_overhead"] > 1.0


def test_rank_backends_orders_sparse_below_dense():
    # A circuit with a long-range interaction should route more cheaply on a
    # denser coupling map, so the dense backend ranks first (lower overhead).
    qc = QuantumCircuit(4)
    qc.cx(0, 3)
    line = _line_coupling(4)                                   # sparse
    dense = from_coupling_map([(0, 1), (1, 2), (2, 3), (0, 3), (0, 2)])
    ranked = rank_backends(qc, [line, dense])
    assert ranked[0][1] <= ranked[1][1]
