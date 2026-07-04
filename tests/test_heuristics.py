"""Tests for the cost heuristics."""
import pytest
from qiskit import QuantumCircuit

from rce.coupling import from_coupling_map
from rce.heuristics import (
    DistanceSumHeuristic,
    DensityHeuristic,
    NativeWeightedHeuristic,
    AmortizedHeuristic,
    iter_two_q_pairs,
    iter_two_q_ops,
)


def _line_coupling(n):
    return from_coupling_map([(i, i + 1) for i in range(n - 1)])


# --- iter_two_q_pairs (Phase 1) ---

def test_iter_two_q_pairs_extracts_cx_indices():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 2)
    qc.cx(1, 2)
    assert iter_two_q_pairs(qc) == [(0, 2), (1, 2)]


def test_iter_two_q_pairs_skips_1q_and_measure():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    assert iter_two_q_pairs(qc) == []


def test_iter_two_q_pairs_rejects_3q_gate():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    with pytest.raises(ValueError, match="2-qubit"):
        iter_two_q_pairs(qc)


# --- DistanceSum / Density ---

def test_adjacent_only_circuit_predicts_overhead_one():
    # A chain of nearest-neighbor CX gates on a line has every pair at distance 1,
    # so predicted overhead (mean distance) == 1.0 (no routing).
    qc = QuantumCircuit(4)
    for i in range(3):
        qc.cx(i, i + 1)
    assert DistanceSumHeuristic().predict(qc, _line_coupling(4)) == pytest.approx(1.0)


def test_long_range_pair_predicts_higher_overhead():
    # A single CX across the whole line sits at distance n-1 -> mean distance n-1.
    qc = QuantumCircuit(5)
    qc.cx(0, 4)
    assert DistanceSumHeuristic().predict(qc, _line_coupling(5)) == pytest.approx(4.0)


def test_complete_predicts_more_than_line_qaoa():
    from scxb.spec import make_circuit
    cp = _line_coupling(8)
    line = make_circuit("qaoa", 8, graph="line").circuit
    complete = make_circuit("qaoa", 8, graph="complete").circuit
    h = DistanceSumHeuristic()
    assert h.predict(complete, cp) > h.predict(line, cp)


def test_density_baseline_returns_finite_scalar():
    qc = QuantumCircuit(4)
    qc.cx(0, 3)
    assert DensityHeuristic().predict(qc, _line_coupling(4)) >= 0.0


# --- iter_two_q_ops ---

def test_iter_two_q_ops_includes_gate_name():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 2)
    qc.rzz(0.5, 1, 2)
    assert iter_two_q_ops(qc) == [("cx", 0, 2), ("rzz", 1, 2)]


def test_iter_two_q_ops_rejects_3q_gate():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    with pytest.raises(ValueError, match="2-qubit"):
        iter_two_q_ops(qc)


# --- NativeWeightedHeuristic ---
#
# NOTE: unlike the Amortized tests below, none of these need engineered
# distances — NativeWeighted never divides by the distance, so `1.0 +
# swap_native*(d-1)` is exact for any integer d within float64 range.

def test_native_weighted_unit_weights_equals_distance_sum_exactly():
    # swap_native=1.0, base_cost=1.0 collapses NativeWeighted's per-gate cost
    # to `1.0 + 1.0*(d-1) == d`, term for term the same value DistanceSum
    # computes. Checked with `==` (not approx) on three different circuits —
    # this is one of the three required exact boundary reductions.
    from scxb.spec import make_circuit

    ds = DistanceSumHeuristic()
    nw_unit = NativeWeightedHeuristic(swap_native=1.0, base_cost=lambda _: 1.0)

    adjacent = QuantumCircuit(4)
    for i in range(3):
        adjacent.cx(i, i + 1)
    assert ds.predict(adjacent, _line_coupling(4)) == nw_unit.predict(adjacent, _line_coupling(4))

    long_range = QuantumCircuit(5)
    long_range.cx(0, 4)
    assert ds.predict(long_range, _line_coupling(5)) == nw_unit.predict(long_range, _line_coupling(5))

    cp8 = _line_coupling(8)
    complete = make_circuit("qaoa", 8, graph="complete").circuit
    assert ds.predict(complete, cp8) == nw_unit.predict(complete, cp8)


def test_native_weighted_all_adjacent_equals_base_cost_exactly():
    # d=1 everywhere -> swap term is 0 -> predict == base_cost(name) exactly.
    all_cx = QuantumCircuit(4)
    for i in range(3):
        all_cx.cx(i, i + 1)
    assert NativeWeightedHeuristic().predict(all_cx, _line_coupling(4)) == 1.0

    all_rzz = QuantumCircuit(4)
    for i in range(3):
        all_rzz.rzz(0.5, i, i + 1)
    assert NativeWeightedHeuristic().predict(all_rzz, _line_coupling(4)) == 2.0


def test_native_weighted_single_long_range_cx_matches_formula_exactly():
    # One cx at distance d=4 on a line: predict == 1 + swap_native*(d-1).
    qc = QuantumCircuit(5)
    qc.cx(0, 4)
    predicted = NativeWeightedHeuristic(swap_native=3.0).predict(qc, _line_coupling(5))
    assert predicted == 1.0 + 3.0 * (4 - 1)  # == 10.0


def test_native_weighted_swap_native_is_monotonic():
    qc = QuantumCircuit(5)
    qc.cx(0, 4)
    cp = _line_coupling(5)
    lo = NativeWeightedHeuristic(swap_native=1.0).predict(qc, cp)
    hi = NativeWeightedHeuristic(swap_native=5.0).predict(qc, cp)
    assert hi > lo


# --- AmortizedHeuristic ---
#
# NOTE: these circuits are engineered so every interaction's distance is a
# power of two (2, 4, 8, ...). AmortizedHeuristic spreads (d-1) swap-units
# evenly across d edges (weight = (d-1)/d per edge), and only power-of-two d
# makes that weight an exact dyadic fraction (e.g. d=4 -> 0.75, d=8 -> 0.875)
# — otherwise (e.g. d=3 -> 2/3) floating-point rounding could make an `==`
# comparison flaky. This is purely a test-precision concern; the heuristic
# itself is defined for any d.

def test_amortized_swaps_matches_d_minus_1_with_no_sharing():
    # A single pair at distance d=4, alone: _amortized_swaps == d-1 exactly.
    cp = _line_coupling(5)
    amortized = AmortizedHeuristic()
    assert amortized._amortized_swaps({frozenset({0, 4})}, cp) == 3.0


def test_amortized_equals_native_weighted_with_no_shared_edges():
    # Single long-range interaction: no other pair to share a corridor with.
    qc = QuantumCircuit(5)
    qc.cx(0, 4)
    cp = _line_coupling(5)
    assert AmortizedHeuristic().predict(qc, cp) == NativeWeightedHeuristic().predict(qc, cp)


def test_amortized_equals_native_weighted_with_disjoint_corridors():
    # Two interactions at distance 4 each, on a 9-qubit line: (0,4) uses edges
    # 0-1..3-4, (4,8) uses edges 4-5..7-8 — no edge in common, so load <= 1
    # everywhere and the discount never engages.
    qc = QuantumCircuit(9)
    qc.cx(0, 4)
    qc.cx(4, 8)
    cp = _line_coupling(9)
    assert AmortizedHeuristic().predict(qc, cp) == NativeWeightedHeuristic().predict(qc, cp)


def test_amortized_unit_weights_no_sharing_equals_distance_sum_exactly():
    # The user's stated boundary: no overlap AND unit weights -> DistanceSum.
    qc = QuantumCircuit(9)
    qc.cx(0, 4)
    qc.cx(4, 8)
    cp = _line_coupling(9)
    amortized_unit = AmortizedHeuristic(swap_native=1.0, base_cost=lambda _: 1.0)
    assert amortized_unit.predict(qc, cp) == DistanceSumHeuristic().predict(qc, cp)


def test_amortized_rho_one_equals_native_weighted_on_overlapping_circuit():
    # (0,4) at d=4 and (0,8) at d=8 share edges 0-1,1-2,2-3,3-4 (path C nests
    # path A's prefix) -> genuine overlap, load > 1 on those 4 edges. rho=1
    # disables the discount everywhere (see AmortizedHeuristic._discount), so
    # this must still equal NativeWeighted exactly despite the overlap.
    qc = QuantumCircuit(9)
    qc.cx(0, 4)
    qc.cx(0, 8)
    cp = _line_coupling(9)
    assert (
        AmortizedHeuristic(rho=1.0).predict(qc, cp)
        == NativeWeightedHeuristic().predict(qc, cp)
    )


def test_amortized_overlap_active_discounts_below_native_weighted():
    # Same overlapping circuit as above, default rho=0.5: the discount must
    # engage (predict strictly less than NativeWeighted) but never discount
    # below the base-gate-cost floor (mean base_cost per occurrence, here 1.0
    # for all-cx).
    qc = QuantumCircuit(9)
    qc.cx(0, 4)
    qc.cx(0, 8)
    cp = _line_coupling(9)
    amortized = AmortizedHeuristic().predict(qc, cp)
    native_weighted = NativeWeightedHeuristic().predict(qc, cp)
    assert amortized < native_weighted
    assert amortized >= 1.0  # base cost floor: cx costs 1.0, never discounted below it
