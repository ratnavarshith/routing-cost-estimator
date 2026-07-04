"""Tests for the ground-truth measurement."""
import pytest


def test_fixed_sabre_adjacent_circuit_has_no_overhead():
    # A nearest-neighbor circuit on a matching line coupling map needs no swaps,
    # so overhead_fixed == 1.0.
    from qiskit import QuantumCircuit
    from qiskit.transpiler import CouplingMap
    from rce.groundtruth import measure_fixed_sabre
    qc = QuantumCircuit(4)
    for i in range(3):
        qc.cx(i, i + 1)
    two_q_before, overhead = measure_fixed_sabre(qc, CouplingMap.from_line(4))
    assert two_q_before == 3
    assert overhead == pytest.approx(1.0)


def test_fixed_sabre_long_range_needs_swaps():
    from qiskit import QuantumCircuit
    from qiskit.transpiler import CouplingMap
    from rce.groundtruth import measure_fixed_sabre
    qc = QuantumCircuit(5)
    qc.cx(0, 4)  # distance 4 on a line -> routing must insert swaps
    _, overhead = measure_fixed_sabre(qc, CouplingMap.from_line(5))
    assert overhead > 1.0


def test_ground_truth_reports_layout_gap():
    from scxb.backends import load_backend
    from scxb.spec import make_circuit
    from rce.groundtruth import ground_truth
    spec = make_circuit("qaoa", 6, graph="complete")
    gt = ground_truth(spec, load_backend("fake_sherbrooke"))
    assert gt.layout_gap == pytest.approx(gt.overhead_fixed - gt.overhead_opt3)
