"""CLI: validate the routing-cost heuristics against SABRE ground truth.

Runs all four heuristics (DistanceSum, Density, NativeWeighted, Amortized) over
the default circuit set (QAOA line/ring/complete/er + QFT + BV + Clifford at
n in {4,6,8}), measures the primary (trivial+SabreSwap) and secondary (opt-3)
ground truth, writes results/, and prints per-heuristic Pearson/Spearman
correlation, calibration (mean signed residual, RMSE), the mean layout-
absorption gap, and the wall-time speedup. Also reports the per-family
amortization ratio (actual SABRE swaps / naive sum(d-1)) that motivates
AmortizedHeuristic's fixed `rho`.

Examples (PowerShell):

    # Full validation on FakeSherbrooke
    python -m examples.run_validation

    # Smaller/faster sweep on a generic linear backend
    python -m examples.run_validation --n-values 4 6 --backend generic
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rce.heuristics import (
    DistanceSumHeuristic,
    DensityHeuristic,
    NativeWeightedHeuristic,
    AmortizedHeuristic,
)
from rce.validate import (
    run_validation,
    correlations,
    calibration,
    wall_time_ratio,
    save_results,
    amortization_by_family,
    amortization_ratio_by_family,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Validate routing-cost heuristics against SABRE routing overhead."
    )
    p.add_argument(
        "--backend", default="fake_sherbrooke",
        help="Backend name passed to scxb.backends.load_backend. Default: fake_sherbrooke.",
    )
    p.add_argument(
        "--n-values", nargs="+", type=int, default=[4, 6, 8],
        help="Qubit counts to validate over.",
    )
    p.add_argument(
        "--output-dir", default="results",
        help="Directory for results.json, results.csv, and plots.",
    )
    p.add_argument(
        "--no-plots", action="store_true",
        help="Skip plot generation.",
    )
    p.add_argument(
        "--no-amortization-report", action="store_true",
        help="Skip the per-family amortization-ratio audit (re-transpiles each "
             "circuit an extra time; adds runtime without changing results/).",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)

    heuristics = (
        DistanceSumHeuristic(),
        DensityHeuristic(),
        NativeWeightedHeuristic(),
        AmortizedHeuristic(),
    )
    rows = run_validation(
        ns=tuple(args.n_values),
        heuristics=heuristics,
        backend_name=args.backend,
    )

    paths = save_results(rows, output_dir)
    print(f"saved {paths['json']}")
    print(f"saved {paths['csv']}")

    print(f"\nwall-time speedup (transpile / heuristic): {wall_time_ratio(rows):.1f}x\n")
    print(f"{'heuristic':16s}  {'pearson r':>10s}  {'spearman rho':>13s}  "
          f"{'MSR':>7s}  {'RMSE':>7s}  {'slope':>6s}")
    for h in heuristics:
        c = correlations(rows, h.name)
        cal = calibration(rows, h.name)
        print(
            f"{h.name:16s}  {c['pearson_r']:+10.3f}  {c['spearman_r']:+13.3f}  "
            f"{cal['mean_signed_residual']:+7.2f}  {cal['rmse']:7.2f}  "
            f"{cal['fit_slope']:6.2f}   (N={c['n']})"
        )

    if not args.no_amortization_report:
        print("\namortization ratio (actual SABRE swaps / naive sum(d-1)) by family:")
        amort_rows = amortization_by_family(
            ns=tuple(args.n_values), backend_name=args.backend
        )
        by_family = amortization_ratio_by_family(amort_rows)
        for family, stats in by_family.items():
            print(
                f"  {family:10s}  mean={stats['mean_ratio']:.2f}  "
                f"min={stats['min_ratio']:.2f}  max={stats['max_ratio']:.2f}  "
                f"(N={stats['n']})"
            )

    if not args.no_plots:
        try:
            from rce.plotting import generate_all
            for p in generate_all(rows, output_dir):
                print(f"saved {p}")
        except ImportError:
            print("(matplotlib/pandas not installed — plots skipped)")


if __name__ == "__main__":
    main()
