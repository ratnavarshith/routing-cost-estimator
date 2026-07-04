"""RoutingCostEstimator: a fast, SABRE-free pre-flight estimate of routing overhead.

Public API:

    from rce import (
        CouplingData,                        # precomputed coupling-map distances
        CostHeuristic,                       # ABC
        DistanceSumHeuristic,                # baseline: mean coupling distance
        DensityHeuristic,                    # baseline: distance-agnostic control
        NativeWeightedHeuristic,             # + honest native-gate costs
        AmortizedHeuristic,                  # + shared swap-corridor discount
        RoutingCostEstimator,                # Qiskit AnalysisPass
        predict_overhead, rank_backends,     # functional shortcuts
    )

The estimator predicts `routing_overhead = two_q_after / two_q_before` for a
(circuit, coupling_map) pair *without* running the transpiler, so candidate
backends can be ranked before committing to a full compile. See README.md for
the validation methodology and the measured correlation against SABRE.
"""
from .coupling import CouplingData, from_backend, from_coupling_map
from .heuristics import (
    CostHeuristic,
    DistanceSumHeuristic,
    DensityHeuristic,
    NativeWeightedHeuristic,
    AmortizedHeuristic,
)
from .estimator import RoutingCostEstimator, predict_overhead, rank_backends

__all__ = [
    "CouplingData",
    "from_backend",
    "from_coupling_map",
    "CostHeuristic",
    "DistanceSumHeuristic",
    "DensityHeuristic",
    "NativeWeightedHeuristic",
    "AmortizedHeuristic",
    "RoutingCostEstimator",
    "predict_overhead",
    "rank_backends",
]
