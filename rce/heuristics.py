"""Predict routing_overhead (compiled_2q / original_2q) without transpiling.

Four heuristics: distance-sum, density (naive control), native-weighted (ECR
costs), amortized (shared swap corridors). Reductions pinned in tests.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

from qiskit import QuantumCircuit

from .coupling import CouplingData


def iter_two_q_pairs(circuit: QuantumCircuit) -> list[tuple[int, int]]:
    """Physical-qubit index pairs for every 2-qubit interaction in `circuit`.

    Under the fixed trivial layout, a circuit qubit's index *is* its physical
    qubit, so we return `circuit.find_bit(q).index` pairs directly. Barriers and
    measurements (num_qubits != 2) are skipped. Raises on any operation acting on
    more than two qubits, since the distance model is only defined for pairs.
    """
    pairs: list[tuple[int, int]] = []
    for inst in circuit.data:
        op = inst.operation
        nq = op.num_qubits
        if nq == 2:
            a, b = (circuit.find_bit(q).index for q in inst.qubits)
            pairs.append((a, b))
        elif nq > 2:
            raise ValueError(
                f"Operation {op.name!r} acts on {nq} qubits; the distance-sum "
                "model is defined only for 1- and 2-qubit gates. Decompose first."
            )
    return pairs


def iter_two_q_ops(circuit: QuantumCircuit) -> list[tuple[str, int, int]]:
    """Like `iter_two_q_pairs`, but also returns each gate's name.

    NativeWeightedHeuristic and AmortizedHeuristic need the gate name to look
    up its native decomposition cost (see `base_native`); DistanceSumHeuristic
    doesn't, so `iter_two_q_pairs` is left untouched as its own simpler helper.
    """
    ops: list[tuple[str, int, int]] = []
    for inst in circuit.data:
        op = inst.operation
        nq = op.num_qubits
        if nq == 2:
            a, b = (circuit.find_bit(q).index for q in inst.qubits)
            ops.append((op.name, a, b))
        elif nq > 2:
            raise ValueError(
                f"Operation {op.name!r} acts on {nq} qubits; the distance-sum "
                "model is defined only for 1- and 2-qubit gates. Decompose first."
            )
    return ops


SWAP_NATIVE_ECR = 3.0  # SWAP = 3x CX; each CX is locally equivalent to 1 ECR.

# Native ECR-equivalent cost of one occurrence of each 2Q gate, verified by
# transpiling each gate alone to basis_gates=['ecr','rz','sx','x'] at
# optimization_level=0 (no cancellation): cx/cz -> 1 ecr (locally equivalent),
# rzz/cp/crz/rzx -> 2 ecr, swap -> 3 ecr.
_BASE_NATIVE = {
    "cx": 1.0, "cz": 1.0, "ecr": 1.0,
    "rzz": 2.0, "cp": 2.0, "cphase": 2.0, "crz": 2.0, "rzx": 2.0,
    "swap": 3.0, "iswap": 2.0,
}
_DEFAULT_BASE = 2.0  # conservative default for unlisted 2Q gates: not 1.0,
                     # which would silently reproduce DistanceSum's optimistic
                     # assumption that every 2Q gate is already basis-native.


def base_native(gate_name: str) -> float:
    """Native ECR-equivalent cost of one occurrence of `gate_name`.

    See `_BASE_NATIVE` for the empirically measured values and `_DEFAULT_BASE`
    for the fallback used for gate names not in that table.
    """
    return _BASE_NATIVE.get(gate_name, _DEFAULT_BASE)


class CostHeuristic(ABC):
    """Predicts routing_overhead for a (circuit, coupling) pair. Stateless."""

    name: str = "abstract"

    @abstractmethod
    def predict(self, circuit: QuantumCircuit, coupling: CouplingData) -> float:
        """Return the predicted routing_overhead (a ratio, >= 1.0 in practice)."""
        raise NotImplementedError


class DistanceSumHeuristic(CostHeuristic):
    """Primary heuristic: predicted_overhead = mean coupling distance over 2Q gates."""

    name = "distance_sum"

    def raw_sum(self, circuit: QuantumCircuit, coupling: CouplingData) -> int:
        """Sum of coupling distances over all 2Q gates (predicted two_q_after).

        This absolute score is the right key for `rank_backends`: it grows with
        both circuit size and topological mismatch, matching total swap cost.
        """
        pairs = iter_two_q_pairs(circuit)
        return sum(coupling.distance(a, b) for a, b in pairs)

    def predict(self, circuit: QuantumCircuit, coupling: CouplingData) -> float:
        pairs = iter_two_q_pairs(circuit)
        if not pairs:
            return 0.0  # matches scxb: routing_overhead = 0.0 when two_q_before == 0
        total = sum(coupling.distance(a, b) for a, b in pairs)
        return total / len(pairs)


class DensityHeuristic(CostHeuristic):
    """Baseline: interaction-graph connectivity vs coupling-map connectivity.

    A distance-blind control: mean degree of the circuit's interaction graph
    divided by the coupling map's average degree, higher when the circuit is
    denser than the hardware can support. Must stay distance-agnostic so it's
    a fair naive baseline for DistanceSum to beat.
    """

    name = "density"

    def predict(self, circuit: QuantumCircuit, coupling: CouplingData) -> float:
        pairs = iter_two_q_pairs(circuit)
        if not pairs:
            return 0.0  # no 2q gates -> nothing to route

        # Dedupe repeated interactions into a simple graph: density asks "how
        # interconnected must the qubits be", not "how many gates are there".
        unique_edges = {frozenset(p) for p in pairs}
        interaction_avg_degree = 2 * len(unique_edges) / circuit.num_qubits

        if coupling.avg_degree == 0:
            return float("inf")
        return interaction_avg_degree / coupling.avg_degree


class NativeWeightedHeuristic(CostHeuristic):
    """Native-gate cost model: no amortization, just honest per-gate costs.

    predicted_overhead = mean over 2Q occurrences of
        base_cost(gate_name) + swap_native * (distance - 1)

    With swap_native=1.0 and base_cost=lambda _: 1.0 this collapses to
    DistanceSum term-for-term (see test_heuristics). That also means a global
    reweighting alone can't move Pearson r / Spearman rho — it's just an
    affine transform of DistanceSum's mean(d). Only per-gate cost heterogeneity
    within a circuit (cx at 1 next to rzz at 2) can move correlation.
    """

    name = "native_weighted"

    def __init__(
        self,
        swap_native: float = SWAP_NATIVE_ECR,
        base_cost: "Callable[[str], float]" = base_native,
    ):
        self.swap_native = swap_native
        self.base_cost = base_cost

    def predict(self, circuit: QuantumCircuit, coupling: CouplingData) -> float:
        ops = iter_two_q_ops(circuit)
        if not ops:
            return 0.0

        total = 0.0
        for name, a, b in ops:
            d = coupling.distance(a, b)
            total += self.base_cost(name) + self.swap_native * (d - 1)
        return total / len(ops)


class AmortizedHeuristic(CostHeuristic):
    """Native-gate cost model plus a structural discount for shared corridors.

    SABRE can route two nearby interactions through overlapping swap paths, so
    routing one can leave qubits already partway useful for the next. Each
    unique qubit pair spreads its (d-1) swap cost evenly across its
    shortest-path edges; edges shared by more than one pair get a concave
    discount above load 1.0 (rho=0.5 by default: an extra interaction on an
    already-used corridor costs about half of a fresh one).

    Corridors are charged once per distinct qubit pair, not per occurrence, so
    a circuit that reuses a pair across layers (e.g. QAOA) is modeled as SABRE
    keeping that pair adjacent after the first swap rather than re-routing it
    every time.

    With no overlapping paths this reduces to NativeWeighted; add unit weights
    and it reduces further to DistanceSum (see test_heuristics for the
    boundary circuits).
    """

    name = "amortized"

    def __init__(
        self,
        rho: float = 0.5,
        swap_native: float = SWAP_NATIVE_ECR,
        base_cost: "Callable[[str], float]" = base_native,
    ):
        self.rho = rho
        self.swap_native = swap_native
        self.base_cost = base_cost

    def _discount(self, load: float) -> float:
        if load <= 1.0:
            return load
        return 1.0 + self.rho * (load - 1.0)

    def _amortized_swaps(self, unique_pairs, coupling: CouplingData) -> float:
        """Discounted total swap-units, from shared-corridor edge loads."""
        edge_load: dict[frozenset, float] = {}
        for pair in unique_pairs:
            a, b = sorted(pair)  # deterministic path direction
            path = coupling.shortest_path(a, b)
            d = len(path) - 1
            if d <= 0:
                continue
            weight = (d - 1) / d
            if weight == 0:
                continue
            for i in range(d):
                edge = frozenset((path[i], path[i + 1]))
                edge_load[edge] = edge_load.get(edge, 0.0) + weight

        return sum(self._discount(load) for load in edge_load.values())

    def predict(self, circuit: QuantumCircuit, coupling: CouplingData) -> float:
        ops = iter_two_q_ops(circuit)
        if not ops:
            return 0.0

        base_total = sum(self.base_cost(name) for name, _, _ in ops)
        unique_pairs = {frozenset((a, b)) for _, a, b in ops}
        s_hat = self._amortized_swaps(unique_pairs, coupling)

        total = base_total + self.swap_native * s_hat
        return total / len(ops)
