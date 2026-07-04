"""Ground-truth routing overhead, measured two ways for one circuit.

overhead_fixed (PRIMARY) — the controlled, apples-to-apples target. We pin the
    identity layout the heuristic assumes (TrivialLayout), then run *only* SABRE
    routing (SabreSwap) on the heavy-hex coupling map and count inserted swaps.
    No smart layout, no gate optimization: what remains is pure routing cost
    under the same fixed layout the distance-sum sees.

    Critically, the count must be taken in the backend's *native* basis, not in
    whatever gates the circuit happened to arrive in. Heavy-hex backends (e.g.
    FakeSherbrooke) have no native `cx` or `swap` — only `ecr`. A `SabreSwap`
    pass alone leaves `SwapGate`/`RZZGate` un-decomposed, so counting them as
    "one 2Q op" each undercounts a SWAP that actually costs ~3 native ECR gates
    once translated. That mismatch was caught empirically: it made overhead_fixed
    come out *below* overhead_opt3, implying the naive trivial layout beats
    SABRE's own layout search — backwards, and purely a unit-counting artifact.
    Passing `basis_gates=backend.target.operation_names` fixes it by appending
    a `BasisTranslator` after `SabreSwap`, so both sides of the comparison count
    the same thing: native 2Q gates post-translation.

overhead_opt3 (SECONDARY) — the real Qiskit opt-3 SABRE transpile, which is free
    to pick a good layout and cancel gates. Recorded so the report can show the
    *layout-absorption gap*: how much overhead a smart layout removes that a
    fixed-layout heuristic can never predict.

Honesty note: TrivialLayout on heavy-hex maps the circuit onto physical qubits
0..n-1 — a specific sub-region of Sherbrooke. That particular region *is* the
fixed assumption being validated; a different pinned region would shift numbers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import (
    ApplyLayout,
    BasisTranslator,
    EnlargeWithAncilla,
    FullAncillaAllocation,
    SabreSwap,
    TrivialLayout,
)


def _count_2q(qc) -> int:
    return sum(1 for inst in qc.data if inst.operation.num_qubits == 2)


@dataclass
class GroundTruth:
    """Measured routing overhead for one circuit, both fixed and opt-3."""
    spec_name: str
    family: str
    n_qubits: int
    two_q_before: int
    overhead_fixed: float    # PRIMARY: trivial layout + SabreSwap, median over seeds
    overhead_opt3: float     # SECONDARY: real transpile opt-3
    layout_gap: float        # overhead_fixed - overhead_opt3 (what a smart layout saved)
    transpile_s: float       # full opt-3 wall time (for the wall-time ratio)


def measure_fixed_sabre(
    circuit,
    coupling_map,
    seeds: tuple[int, ...] = (0, 1, 2),
    basis_gates: "list[str] | None" = None,
) -> tuple[int, float]:
    """Routing overhead under TrivialLayout + SabreSwap, median over `seeds`.

    Returns (two_q_before, overhead_fixed). Builds a minimal PassManager:

        TrivialLayout(coupling_map)
        FullAncillaAllocation(coupling_map)
        EnlargeWithAncilla()
        ApplyLayout()
        SabreSwap(coupling_map, seed=s)
        BasisTranslator(..., basis_gates)   # only if basis_gates is given

    counts 2Q gates before and after, and takes the median overhead across seeds
    (SabreSwap is stochastic). Overhead is 0.0 when the circuit has no 2Q gates,
    matching the scxb convention.

    `basis_gates` should be the target backend's native operation names (e.g.
    `backend.target.operation_names`). Without it, inserted SWAPs and any
    non-native 2Q gates (RZZ, etc.) are counted as one op each, which is only
    meaningful for idealized cx-only circuits with no real backend basis. Real
    validation against a backend must pass `basis_gates` — see module docstring.
    """
    two_q_before = _count_2q(circuit)
    if two_q_before == 0:
        return 0, 0.0

    overheads = []
    for seed in seeds:
        passes = [
            TrivialLayout(coupling_map),
            FullAncillaAllocation(coupling_map),
            EnlargeWithAncilla(),
            ApplyLayout(),
            SabreSwap(coupling_map, seed=seed),
        ]
        if basis_gates is not None:
            passes.append(BasisTranslator(SessionEquivalenceLibrary, list(basis_gates)))
        routed = PassManager(passes).run(circuit)
        overheads.append(_count_2q(routed) / two_q_before)

    return two_q_before, float(np.median(overheads))


def measure_actual_swap_count(
    circuit,
    coupling_map,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> float:
    """Median number of SabreSwap-inserted SWAP gates, no basis translation.

    A diagnostic separate from `overhead_fixed`: it isolates the actual swap
    *count* SABRE needed, so it can be compared against the naive un-amortized
    prediction sum(d-1) (from DistanceSumHeuristic.raw_sum minus the 2Q gate
    count) to audit whether AmortizedHeuristic's fixed `rho` is a reasonable
    single number across circuit families, or overfit to one of them.
    """
    passes_no_translate = [
        TrivialLayout(coupling_map),
        FullAncillaAllocation(coupling_map),
        EnlargeWithAncilla(),
        ApplyLayout(),
    ]
    counts = []
    for seed in seeds:
        routed = PassManager(
            passes_no_translate + [SabreSwap(coupling_map, seed=seed)]
        ).run(circuit)
        counts.append(routed.count_ops().get("swap", 0))
    return float(np.median(counts))


def measure_opt3(spec, backend, seed: int = 0) -> tuple[float, float]:
    """Real opt-3 SABRE overhead and wall time. Returns (overhead_opt3, transpile_s).

    Reuses `scxb.compile.compile_qiskit(spec, backend, opt_level=3,
    layout_method="sabre", seed=seed, measure_fidelity=False)` and reads
    `.routing_overhead` and `.compile_s` off the CompileResult.
    """
    from scxb.compile import compile_qiskit

    result = compile_qiskit(
        spec,
        backend,
        opt_level=3,
        layout_method="sabre",
        seed=seed,
        measure_fidelity=False,
    )
    return result.routing_overhead, result.compile_s


def ground_truth(spec, backend) -> GroundTruth:
    """Full GroundTruth for one CircuitSpec on one backend (fixed + opt3 + gap)."""
    basis_gates = list(backend.target.operation_names) if hasattr(backend, "target") else None
    two_q_before, overhead_fixed = measure_fixed_sabre(
        spec.circuit, backend.coupling_map, basis_gates=basis_gates
    )
    overhead_opt3, transpile_s = measure_opt3(spec, backend)

    return GroundTruth(
        spec_name=spec.name,
        family=spec.family,
        n_qubits=spec.n_qubits,
        two_q_before=two_q_before,
        overhead_fixed=overhead_fixed,
        overhead_opt3=overhead_opt3,
        layout_gap=overhead_fixed - overhead_opt3,
        transpile_s=transpile_s,
    )
