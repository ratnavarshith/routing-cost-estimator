"""Tests for the validation harness and its persistence."""
import pytest


def test_correlations_perfect_when_predicted_equals_actual():
    from rce.validate import ValidationRow, correlations
    rows = [
        ValidationRow("distance_sum", f"c{i}", "qaoa", 4,
                      predicted=float(i), overhead_fixed=float(i),
                      overhead_opt3=1.0, layout_gap=float(i) - 1.0,
                      predict_s=1e-4, transpile_s=1.0)
        for i in range(1, 6)
    ]
    c = correlations(rows, "distance_sum")
    assert c["pearson_r"] == pytest.approx(1.0)
    assert c["spearman_r"] == pytest.approx(1.0)


def test_wall_time_ratio_is_speedup():
    from rce.validate import ValidationRow, wall_time_ratio
    rows = [
        ValidationRow("distance_sum", "c", "qaoa", 4, 1.0, 1.0, 1.0, 0.0,
                      predict_s=0.001, transpile_s=1.0)
    ]
    assert wall_time_ratio(rows) == pytest.approx(1000.0)


def test_run_validation_smoke():
    from rce.validate import run_validation
    from rce.heuristics import DistanceSumHeuristic
    rows = run_validation(ns=(4,), heuristics=(DistanceSumHeuristic(),),
                          backend_name="generic")
    assert rows and all(r.heuristic == "distance_sum" for r in rows)


def test_run_validation_smoke_all_four_heuristics():
    from rce.validate import run_validation
    rows = run_validation(ns=(4,), backend_name="generic")  # default = all four
    names = {r.heuristic for r in rows}
    assert names == {"distance_sum", "density", "native_weighted", "amortized"}


# --- calibration ---

def test_calibration_perfect_when_predicted_equals_actual():
    from rce.validate import ValidationRow, calibration
    rows = [
        ValidationRow("distance_sum", f"c{i}", "qaoa", 4,
                      predicted=float(i), overhead_fixed=float(i),
                      overhead_opt3=1.0, layout_gap=float(i) - 1.0,
                      predict_s=1e-4, transpile_s=1.0)
        for i in range(1, 6)
    ]
    c = calibration(rows, "distance_sum")
    assert c["mean_signed_residual"] == pytest.approx(0.0, abs=1e-9)
    assert c["rmse"] == pytest.approx(0.0, abs=1e-9)
    assert c["fit_slope"] == pytest.approx(1.0)
    assert c["fit_intercept"] == pytest.approx(0.0, abs=1e-9)


def test_calibration_detects_constant_overprediction():
    # predicted is always exactly 2.0 above actual -> MSR should be +2.0,
    # RMSE 2.0, slope 1 (still a perfect rank / perfect affine relationship),
    # intercept shifted by -2 relative to actual = predicted - 2.
    from rce.validate import ValidationRow, calibration
    rows = [
        ValidationRow("native_weighted", f"c{i}", "qaoa", 4,
                      predicted=float(i) + 2.0, overhead_fixed=float(i),
                      overhead_opt3=1.0, layout_gap=0.0,
                      predict_s=1e-4, transpile_s=1.0)
        for i in range(1, 6)
    ]
    c = calibration(rows, "native_weighted")
    assert c["mean_signed_residual"] == pytest.approx(2.0)
    assert c["rmse"] == pytest.approx(2.0)


# --- amortization_by_family ---

def test_amortization_by_family_smoke():
    from rce.validate import amortization_by_family, amortization_ratio_by_family
    rows = amortization_by_family(ns=(4,), backend_name="generic")
    assert rows
    by_family = amortization_ratio_by_family(rows)
    assert by_family
    for family, stats in by_family.items():
        assert stats["n"] > 0
        assert stats["min_ratio"] <= stats["mean_ratio"] <= stats["max_ratio"]
