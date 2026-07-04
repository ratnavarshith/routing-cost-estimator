"""Cost heuristics: predict routing overhead from graph structure alone.

A `CostHeuristic` maps a (circuit, coupling) pair to a predicted
`routing_overhead` (the ratio compiled-2Q / original-2Q that a real transpile
would produce), without running the transpiler.

Four heuristics:

  DistanceSumHeuristic (baseline #1 — do not modify, see Phase 5 plan)
      Under a FIXED trivial layout (logical qubit i -> physical qubit i), every
      2Q interaction sits at some coupling-graph distance d. Making a distance-d
      pair adjacent costs ~d-1 inserted swaps, and each swap is one extra 2Q op
      at the routing stage, so the routed cost of that interaction is
      1 + (d-1) = d. Summed over all 2Q gates that gives predicted_two_q_after;
      dividing by the 2Q count gives predicted_overhead = mean(d). Distance 1
      (adjacent) contributes 1 -> no overhead, exactly as intended.

  DensityHeuristic (baseline #2 — do not modify)
      Ignores actual distances. Compares interaction-graph connectivity to
      coupling-map connectivity as a single crude ratio. Included so the harness
      can show the distance-aware heuristic genuinely beats a naive one.

  NativeWeightedHeuristic (Phase 5)
      DistanceSum implicitly assumes every 2Q gate — including inserted SWAPs —
      costs exactly 1 native 2Q gate. On ECR-native hardware (no native cx or
      swap) that's wrong twice over: a SWAP decomposes to 3 native ECR gates,
      and non-CX-like interactions (RZZ, CP, ...) decompose to more than 1.
      Verified by transpiling each gate alone to an ECR basis at
      optimization_level=0 (no cancellation): cx/cz -> 1 ecr, rzz/cp/crz/rzx ->
      2 ecr, swap -> 3 ecr. NativeWeighted charges each interaction its real
      decomposition cost instead of a flat 1. It does NOT model SABRE's swap
      amortization — see AmortizedHeuristic for that. Because a *global* swap
      reweighting is an affine transform of DistanceSum's mean(d), Pearson r and
      Spearman rho are proven identical to DistanceSum's when base_cost is
      constant across all gates in a circuit; only per-gate base heterogeneity
      (e.g. a circuit mixing cx and rzz) can move correlation at all.

  AmortizedHeuristic (Phase 5, the structural one)
      SABRE reuses partially-built swap corridors: routing one interaction can
      leave qubits already useful for routing a second, nearby interaction, so
      the true swap count is usually *below* the naive sum of independent
      (d-1) costs. AmortizedHeuristic estimates this by routing every unique
      interacting qubit pair along its coupling-map shortest path, spreading
      that pair's (d-1) swap-units evenly across the path's d edges, and then
      discounting any coupling-map edge that ends up serving more than one
      pair's path (a concave discount past load 1.0 — see class docstring).
      With no overlapping paths this reduces EXACTLY to NativeWeighted; with
      unit weights and no overlap it reduces EXACTLY to DistanceSum.

Honesty note on the amortization discount: a corridor is only ever charged once
per DISTINCT qubit pair, so a circuit that reuses the same pair across several
gates (e.g. multi-layer QAOA) is modeled as SABRE keeping that pair adjacent
after the first swap rather than re-routing every layer. That's a deliberate
physical assumption, not an artifact — but it does mean the NativeWeighted
reduction only holds exactly for circuits with no repeated qubit pairs (see
tests/test_heuristics.py for the exact boundary circuits).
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

    A distance-blind control. One reasonable form: mean degree of the circuit's
    interaction graph divided by the coupling map's average degree — higher when
    the circuit is denser than the hardware can support. The exact form is a
    Phase 2 choice; it must remain distance-agnostic so it is a fair 'naive'
    baseline for DistanceSum to beat.
    """

    name = "density"

    def predict(self, circuit: QuantumCircuit, coupling: CouplingData) -> float:
        pairs = iter_two_q_pairs(circuit)
        if not pairs:
            return 0.0  # matches scxb: routing_overhead = 0.0 when two_q_before == 0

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

    `swap_native` and `base_cost` are injectable so the exact reduction to
    DistanceSumHeuristic is directly testable: with swap_native=1.0 and
    base_cost=lambda _: 1.0, this is bit-for-bit `1.0 + 1.0*(d-1) == d`, the
    same value DistanceSum computes for every interaction — so the two
    heuristics agree exactly, term for term (see tests/test_heuristics.py).
    That equivalence is also the reason a *global* reweighting alone cannot be
    expected to change Pearson r / Spearman rho: it's an affine transform of
    DistanceSum's mean(d). Only per-gate base heterogeneity within one circuit
    (e.g. cx costing 1 next to rzz costing 2) can move correlation at all.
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
            return 0.0  # matches scxb: routing_overhead = 0.0 when two_q_before == 0

        total = 0.0
        for name, a, b in ops:
            d = coupling.distance(a, b)
            total += self.base_cost(name) + self.swap_native * (d - 1)
        return total / len(ops)


class AmortizedHeuristic(CostHeuristic):
    """Native-gate cost model plus a structural discount for shared corridors.

    SABRE can route two nearby interactions through overlapping swap paths,
    reusing work: once qubits are partway moved together for one interaction,
    a second interaction along the same corridor may need fewer additional
    swaps than an independent (d-1) estimate assumes. This heuristic:

      1. Dedupes interactions to unique logical qubit PAIRS. A swap corridor
         is charged once per distinct pair, however many times that pair
         interacts (see the module honesty note on repeated pairs) — base
         gate cost, in contrast, is still charged once per OCCURRENCE.
      2. For each unique pair, takes its coupling-map shortest path (length d
         edges) and spreads its (d-1) swap-units evenly across the path's d
         edges: weight (d-1)/d per edge. (d=1: weight 0, no routing needed.)
      3. Accumulates `load(e)`, the total weight routed through each edge e
         across all unique pairs' paths.
      4. Applies a concave discount `g` to each edge's load before summing:
         no discount below load 1 (no overlap yet), `rho` marginal cost above
         it (rho=1 disables the discount; the default 0.5 encodes "an extra
         interaction sharing an already-used corridor costs about half as
         much as a fresh one" — see Phase 5 plan for the empirical anchor).
      5. predicted_overhead = [ sum(base_cost per occurrence) +
                                 swap_native * S_hat ] / n_occurrences,
         where S_hat = sum of the discounted per-edge loads.

    Boundary reductions (exact, see tests/test_heuristics.py):
      - No two pairs share a coupling-map edge -> every load <= 1 -> g is the
        identity everywhere -> S_hat = sum(d-1) over pairs -> equals
        NativeWeightedHeuristic exactly (same swap_native, same base_cost).
      - The above, plus swap_native=1.0 and base_cost=lambda _: 1.0 -> equals
        DistanceSumHeuristic exactly.
      - rho=1.0 -> the discount is never applied (g is the identity for any
        load) -> equals NativeWeightedHeuristic exactly, for any circuit whose
        2Q gates use pairwise-distinct qubit pairs (see module honesty note).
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
            return 0.0  # matches scxb: routing_overhead = 0.0 when two_q_before == 0

        base_total = sum(self.base_cost(name) for name, _, _ in ops)
        unique_pairs = {frozenset((a, b)) for _, a, b in ops}
        s_hat = self._amortized_swaps(unique_pairs, coupling)

        total = base_total + self.swap_native * s_hat
        return total / len(ops)
