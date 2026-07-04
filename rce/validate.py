"""Validation harness: does the heuristic actually predict SABRE overhead?

For every (heuristic, circuit) cell we record the prediction, the primary
ground truth (overhead_fixed), the secondary (overhead_opt3), the layout gap,
and both wall times. From those rows we report, per heuristic:

  - Pearson r and Spearman rho of predicted vs overhead_fixed  (the target claim)
  - calibration: mean signed residual, RMSE, fit slope/intercept (see
    `calibration` docstring — Pearson/Spearman are affine-invariant, so a
    heuristic can correlate perfectly while still being wrong in absolute
    scale; this is the only thing that can show a calibration fix)
  - mean layout-absorption gap                                 (how much a smart
                                                                 layout saves)
  - wall-time ratio: full transpile time / heuristic time      (the speedup)

Circuits are the canonical set from scxb.make_default_specs (QAOA line/ring/
complete/er + QFT + BV + Clifford) at n in {4, 6, 8}. Results persist to
JSON+CSV mirroring scxb.sweep.save_results.

`amortization_by_family` is a separate diagnostic (not part of ValidationRow):
it measures, per circuit, the ratio of SABRE's actual swap count to the naive
un-amortized sum(d-1) prediction, grouped by circuit family. That ratio is what
AmortizedHeuristic's single global `rho` is trying to approximate with one
number — if the ratio varies a lot across families, a fixed rho is a
compromise (it may fit dense circuits while overcorrecting sparse ones).
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import stats

from .coupling import from_backend
from .estimator import predict_overhead
from .groundtruth import ground_truth, measure_actual_swap_count
from .heuristics import (
    CostHeuristic,
    DistanceSumHeuristic,
    DensityHeuristic,
    NativeWeightedHeuristic,
    AmortizedHeuristic,
    iter_two_q_pairs,
)


@dataclass
class ValidationRow:
    """One (heuristic, circuit) validation cell."""
    heuristic: str
    spec_name: str
    family: str
    n_qubits: int
    predicted: float
    overhead_fixed: float    # PRIMARY ground truth
    overhead_opt3: float     # SECONDARY ground truth
    layout_gap: float        # overhead_fixed - overhead_opt3
    predict_s: float         # heuristic wall time
    transpile_s: float       # full opt-3 wall time


def run_validation(
    ns: tuple[int, ...] = (4, 6, 8),
    heuristics: tuple[CostHeuristic, ...] = (
        DistanceSumHeuristic(),
        DensityHeuristic(),
        NativeWeightedHeuristic(),
        AmortizedHeuristic(),
    ),
    backend_name: str = "fake_sherbrooke",
) -> list[ValidationRow]:
    """Run every heuristic against ground truth over the default circuit set.

    Ground truth (fixed + opt3) is computed once per circuit and reused across
    heuristics. Each heuristic prediction is timed for the wall-time ratio.
    """
    from scxb.backends import load_backend
    from scxb.sweep import make_default_specs

    backend = load_backend(backend_name)
    coupling = from_backend(backend)  # built once; distance cache amortizes below
    specs = [spec for n in ns for spec in make_default_specs(n)]

    rows: list[ValidationRow] = []
    for spec in specs:
        gt = ground_truth(spec, backend)
        for heuristic in heuristics:
            t0 = time.perf_counter()
            predicted = predict_overhead(spec.circuit, coupling, heuristic)
            predict_s = time.perf_counter() - t0
            rows.append(
                ValidationRow(
                    heuristic=heuristic.name,
                    spec_name=gt.spec_name,
                    family=gt.family,
                    n_qubits=gt.n_qubits,
                    predicted=predicted,
                    overhead_fixed=gt.overhead_fixed,
                    overhead_opt3=gt.overhead_opt3,
                    layout_gap=gt.layout_gap,
                    predict_s=predict_s,
                    transpile_s=gt.transpile_s,
                )
            )
    return rows


def correlations(rows: list[ValidationRow], heuristic_name: str) -> dict:
    """Pearson r and Spearman rho of predicted vs overhead_fixed for one heuristic.

    Uses scipy.stats.pearsonr / spearmanr (scipy ships transitively with qiskit).
    Returns {"pearson_r", "pearson_p", "spearman_r", "spearman_p", "n"}.
    """
    sub = [r for r in rows if r.heuristic == heuristic_name]
    predicted = [r.predicted for r in sub]
    actual = [r.overhead_fixed for r in sub]

    pearson_r, pearson_p = stats.pearsonr(predicted, actual)
    spearman_r, spearman_p = stats.spearmanr(predicted, actual)

    return {
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_r),
        "spearman_p": float(spearman_p),
        "n": len(sub),
    }


def calibration(rows: list[ValidationRow], heuristic_name: str) -> dict:
    """Absolute-scale accuracy for one heuristic: predicted vs overhead_fixed.

    Pearson r and Spearman rho are both invariant to affine rescaling of
    `predicted` (a*x+b for any a>0, b), so they cannot show whether a
    heuristic's absolute scale is right — only whether it ranks circuits
    correctly. This is what shows a calibration fix (e.g. NativeWeighted
    reweighting DistanceSum) even when correlation barely moves.

    residual_i = predicted_i - overhead_fixed_i

    Returns {"mean_signed_residual", "rmse", "fit_slope", "fit_intercept", "n"}.
    A perfectly calibrated heuristic has MSR=0, RMSE=0, slope=1, intercept=0.
    """
    sub = [r for r in rows if r.heuristic == heuristic_name]
    predicted = np.array([r.predicted for r in sub], dtype=float)
    actual = np.array([r.overhead_fixed for r in sub], dtype=float)
    residuals = predicted - actual
    slope, intercept = np.polyfit(predicted, actual, 1)

    return {
        "mean_signed_residual": float(np.mean(residuals)),
        "rmse": float(np.sqrt(np.mean(residuals**2))),
        "fit_slope": float(slope),
        "fit_intercept": float(intercept),
        "n": len(sub),
    }


def wall_time_ratio(rows: list[ValidationRow]) -> float:
    """Mean full-transpile time divided by mean heuristic time (the speedup)."""
    transpile_times = [r.transpile_s for r in rows]
    predict_times = [r.predict_s for r in rows]
    return float(np.mean(transpile_times) / np.mean(predict_times))


def save_results(rows: list[ValidationRow], output_dir: "str | Path") -> dict:
    """Persist rows to output_dir/results.{json,csv}. Mirrors scxb.sweep.save_results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "results.json"
    csv_path = output_dir / "results.csv"

    records = [asdict(r) for r in rows]
    json_path.write_text(json.dumps(records, indent=2))

    if records:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    return {"json": json_path, "csv": csv_path}


@dataclass
class AmortizationRow:
    """One circuit's actual-swaps vs naive-sum(d-1) comparison."""
    spec_name: str
    family: str
    n_qubits: int
    n_2q: int
    sigma_d_minus_1: float   # naive un-amortized swap prediction: sum(d-1)
    actual_swaps: float      # median actual SabreSwap count (no basis translation)
    ratio: float             # actual_swaps / sigma_d_minus_1 (amortization ratio)


def amortization_by_family(
    ns: tuple[int, ...] = (4, 6, 8),
    backend_name: str = "fake_sherbrooke",
) -> list[AmortizationRow]:
    """Per-circuit amortization ratio (actual swaps / naive sum(d-1)).

    A ratio of 1.0 means SABRE needed exactly as many swaps as the
    non-amortized DistanceSum model assumes (no sharing). A ratio well below 1
    means SABRE reused corridors heavily. Grouping these by family (via
    `amortization_ratio_by_family`) tells us whether AmortizedHeuristic's
    single global `rho` is a reasonable compromise or overfit to whichever
    family drove its calibration.

    Circuits with zero 2Q gates, or whose interactions are all already
    adjacent (sigma_d_minus_1 == 0), are skipped — the ratio is undefined
    there (nothing to amortize).
    """
    from scxb.backends import load_backend
    from scxb.sweep import make_default_specs

    backend = load_backend(backend_name)
    coupling = from_backend(backend)
    distance_sum = DistanceSumHeuristic()
    specs = [spec for n in ns for spec in make_default_specs(n)]

    rows: list[AmortizationRow] = []
    for spec in specs:
        n_2q = len(iter_two_q_pairs(spec.circuit))
        if n_2q == 0:
            continue
        sigma = distance_sum.raw_sum(spec.circuit, coupling) - n_2q  # sum(d-1)
        if sigma <= 0:
            continue  # every interaction already adjacent; nothing to amortize
        actual = measure_actual_swap_count(spec.circuit, backend.coupling_map)
        rows.append(
            AmortizationRow(
                spec_name=spec.name,
                family=spec.family,
                n_qubits=spec.n_qubits,
                n_2q=n_2q,
                sigma_d_minus_1=float(sigma),
                actual_swaps=actual,
                ratio=actual / sigma,
            )
        )
    return rows


def amortization_ratio_by_family(rows: list[AmortizationRow]) -> dict:
    """Mean/min/max amortization ratio per family, from `amortization_by_family` rows.

    If the mean ratio differs sharply across families, a single fixed `rho` in
    AmortizedHeuristic cannot fit all of them simultaneously — this makes that
    tradeoff visible rather than hiding it behind one aggregate number.
    """
    out: dict = {}
    for family in sorted({r.family for r in rows}):
        ratios = [r.ratio for r in rows if r.family == family]
        out[family] = {
            "mean_ratio": float(np.mean(ratios)),
            "min_ratio": float(np.min(ratios)),
            "max_ratio": float(np.max(ratios)),
            "n": len(ratios),
        }
    return out
