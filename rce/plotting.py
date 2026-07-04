"""Plots for the validation report.

  plot_predicted_vs_actual — the headline scatter: predicted overhead (x) vs
      overhead_fixed (y), one color per heuristic, each annotated with its
      Pearson r. A tight diagonal cloud is the claim made visible; DistanceSum
      should hug the trend line more tightly than the Density baseline.

  plot_correlation_bars — Pearson and Spearman per heuristic, side by side, so
      the "distance-aware beats naive" gap is legible at a glance.

  plot_calibration — mean signed residual and RMSE per heuristic. Correlation
      is invariant to affine rescaling of `predicted`, so it cannot show
      whether a heuristic's absolute scale is right (see NativeWeighted vs
      DistanceSum: same r, very different calibration). This plot can.

Mirrors the style of scxb/plotting.py (matplotlib + pandas, savefig dpi=150).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from .validate import correlations, calibration


def _heuristic_names(rows) -> list[str]:
    seen: dict[str, None] = {}
    for r in rows:
        seen.setdefault(r.heuristic, None)
    return list(seen)


def plot_predicted_vs_actual(rows, output_dir: "str | Path") -> "Path | None":
    """Scatter predicted vs overhead_fixed, colored by heuristic, annotated with r."""
    if not rows:
        return None

    names = _heuristic_names(rows)
    fig, ax = plt.subplots(figsize=(6, 6))

    lo = min(min(r.predicted, r.overhead_fixed) for r in rows)
    hi = max(max(r.predicted, r.overhead_fixed) for r in rows)
    ax.plot([lo, hi], [lo, hi], "--", color="gray", linewidth=0.8, label="y = x")

    for name in names:
        sub = [r for r in rows if r.heuristic == name]
        c = correlations(rows, name)
        ax.scatter(
            [r.predicted for r in sub],
            [r.overhead_fixed for r in sub],
            alpha=0.75,
            label=f"{name}  (r={c['pearson_r']:+.2f})",
        )

    ax.set_xlabel("predicted overhead")
    ax.set_ylabel("actual overhead (trivial layout + SabreSwap)")
    ax.set_title("Predicted vs actual routing overhead")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out = Path(output_dir) / "scatter.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_correlation_bars(rows, output_dir: "str | Path") -> "Path | None":
    """Grouped bar chart of Pearson and Spearman per heuristic."""
    if not rows:
        return None

    names = _heuristic_names(rows)
    pearson = [correlations(rows, name)["pearson_r"] for name in names]
    spearman = [correlations(rows, name)["spearman_r"] for name in names]

    x = range(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([i - width / 2 for i in x], pearson, width, label="Pearson r")
    ax.bar([i + width / 2 for i in x], spearman, width, label="Spearman rho")

    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("correlation with actual overhead")
    ax.set_title("Heuristic correlation: distance-aware vs naive baseline")
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()

    out = Path(output_dir) / "corr.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_calibration(rows, output_dir: "str | Path") -> "Path | None":
    """Bar chart of mean-signed-residual and RMSE per heuristic."""
    if not rows:
        return None

    names = _heuristic_names(rows)
    msr = [calibration(rows, name)["mean_signed_residual"] for name in names]
    rmse = [calibration(rows, name)["rmse"] for name in names]

    x = range(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([i - width / 2 for i in x], msr, width, label="mean signed residual")
    ax.bar([i + width / 2 for i in x], rmse, width, label="RMSE")

    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("overhead units (predicted - actual)")
    ax.set_title("Calibration: absolute-scale accuracy per heuristic")
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()

    out = Path(output_dir) / "calibration.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def generate_all(rows, output_dir: "str | Path") -> list[Path]:
    """Run all validation plots; return the files written."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for fn in (plot_predicted_vs_actual, plot_correlation_bars, plot_calibration):
        p = fn(rows, output_dir)
        if p is not None:
            paths.append(p)
    return paths
