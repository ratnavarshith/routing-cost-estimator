# routing-cost-estimator

A fast, **SABRE-free pre-flight estimate** of Qiskit routing overhead. Given a
circuit and a coupling map, it predicts

```
routing_overhead = two_q_after / two_q_before
```

*without* running the transpiler, so you can **rank candidate backends for a
circuit before paying for a full compile**.

The estimator is a graph-distance heuristic packaged as a Qiskit `AnalysisPass`
(`RoutingCostEstimator`), with thin functional shortcuts `predict_overhead` and
`rank_backends`.

## How it works

Under a **fixed trivial layout** (logical qubit `i` → physical qubit `i`), every
2-qubit interaction sits at some shortest-path distance `d` in the coupling
graph. Four heuristics build on that signal, each fixing a specific gap in the
one before it:

- **`DistanceSumHeuristic`**: a router must insert about `d − 1` swaps to
  bring a distance-`d` pair adjacent, and each swap is one extra 2Q gate, so
  the routed cost of that interaction is `1 + (d − 1) = d`. Averaged over all
  2Q gates: `predicted_overhead = mean(distance)` (distance 1 = adjacent = no
  routing). This silently assumes every 2Q gate, including every inserted
  SWAP, costs exactly 1 native gate, and that swaps never share work.
- **`DensityHeuristic`** is a distance-blind control that compares
  interaction-graph connectivity to coupling-map connectivity. It exists
  purely so the distance-aware heuristics have a naive baseline to beat.
- **`NativeWeightedHeuristic`**: DistanceSum's "1 native gate per unit" is
  wrong on ECR-native hardware. Verified empirically (transpile each gate
  alone to an ECR basis, `optimization_level=0`): `cx`/`cz` → 1 ECR, `rzz`/`cp`
  → 2 ECR, **`swap` → 3 ECR**. NativeWeighted charges each interaction its real
  decomposition cost and each swap its true 3-gate cost, but still assumes no
  swap-sharing between interactions.
- **`AmortizedHeuristic`**: SABRE can route two nearby interactions through
  overlapping paths, reusing partially-built corridors. This heuristic routes
  every unique interacting qubit pair along its coupling-map shortest path,
  spreads that pair's `(d−1)` swap-units evenly across the path's edges, and
  applies a concave discount to any coupling-map edge serving more than one
  pair (full cost below load 1.0, `rho`-discounted marginal cost above it;
  default `rho = 0.5`).

Both new heuristics have **exact** boundary reductions to the ones before them
(see `tests/test_heuristics.py`): with unit weights, NativeWeighted is
bit-for-bit identical to DistanceSum; with no overlapping swap paths, Amortized
is bit-for-bit identical to NativeWeighted; with both, Amortized is bit-for-bit
identical to DistanceSum. This matters analytically, not just as a sanity
check: a *global* reweighting (like NativeWeighted's swap factor) is an affine
transform of DistanceSum's `mean(d)`, and Pearson r / Spearman ρ are provably
invariant to affine rescaling, so reweighting alone can only move correlation
through per-gate cost *heterogeneity* within a circuit, never through a uniform
factor. In principle, only Amortized's non-affine, structural discount could
move correlation beyond that. In practice it doesn't, robustly. See the
rho-sensitivity check below. NativeWeighted's own correlation gain over
DistanceSum comes entirely from that per-gate heterogeneity (cx costing 1 ECR
next to rzz costing 2), not from any fitted parameter.

## Validation

Predictions are checked against real routing on **FakeSherbrooke** (127-qubit
heavy-hex), over the canonical circuit set (QAOA line/ring/complete/er, QFT, BV,
Clifford at `n ∈ {4, 6, 8}`, reused from `superstaq-cross-compiler-benchmark`):

- **Primary ground truth** uses *controlled* `TrivialLayout` + `SabreSwap` routing:
  the identity layout is pinned (matching the heuristic's assumption) and only
  SABRE routing runs, so the target is pure routing cost.
- **Secondary** is the real opt-3 SABRE transpile, recorded to report the
  **layout-absorption gap**: how much overhead a smart layout removes that a
  fixed-layout heuristic can never predict.

Reported per heuristic: **Pearson r** and **Spearman ρ** (predicted vs.
`overhead_fixed`), **calibration** (mean signed residual, RMSE, fit slope;
see below for why correlation alone can't show this), the mean layout gap, and the
**wall-time speedup** (transpile time / heuristic time).

Environment these numbers were reproduced in: `qiskit==2.5.2`,
`qiskit-ibm-runtime==0.49.0`. Verified deterministic across 3 consecutive runs
(identical r/ρ/N to the digit each time).

> **Target claim** (measured, FakeSherbrooke, N = 21, n ∈ {4, 6, 8}):
> *"DistanceSum predicts SABRE routing overhead at Pearson r = 0.887. A single,
> parameter-free fix, charging each 2Q gate its real native-ECR decomposition
> cost instead of assuming everything is 1 native gate, raises that to
> r = 0.918 and Spearman ρ = 0.930, and flips calibration from MSR = −2.17 to
> +1.00 (RMSE 2.33 → 1.47). A further structural swap-amortization discount
> (Amortized) edges NativeWeighted on both correlation (r = 0.960, ρ = 0.931)
> and calibration (RMSE → 0.52), but at the cost of a hand-set parameter
> (rho = 0.5) where NativeWeighted has none — see the rho-sensitivity check
> below. The naive density baseline manages only r = 0.295. All four
> heuristics run in a small fraction of the time a full transpile takes."*

### Four-heuristic results

| heuristic | Pearson r | Spearman ρ | MSR | RMSE | fit slope |
|---|---:|---:|---:|---:|---:|
| distance_sum | +0.887 | +0.886 | −2.17 | 2.33 | 1.63 |
| density | +0.295 | +0.395 | −3.01 | 3.35 | 0.56 |
| native_weighted | +0.918 | +0.930 | +1.00 | 1.47 | 0.60 |
| **amortized** | **+0.960** | **+0.931** | **−0.28** | **0.52** | **1.09** |

MSR = mean signed residual (`predicted − overhead_fixed`); RMSE and slope come
from the same calibration fit. **Amortized edges NativeWeighted on both
correlation metrics** on this run (r 0.960 vs 0.918, ρ 0.931 vs 0.930 — the ρ
gap is 0.001, essentially noise on a 21-circuit set) and on calibration (RMSE
1.47 → 0.52, MSR +1.00 → −0.28, slope 0.60 → 1.09, closer to the ideal
slope = 1). NativeWeighted is still the better *default* recommendation: it
is parameter-free, so its correlation number isn't contingent on `rho` having
landed somewhere reasonable. See below.

### Rho-sensitivity check: is amortization actually earning its correlation?

Amortized adds one free parameter, `rho`, on top of NativeWeighted's
parameter-free fix. On this run, the shipped default (`rho = 0.5`) edges
NativeWeighted on both metrics:

| predictor | Pearson r | Spearman ρ |
|---|---:|---:|
| native_weighted (no discount, zero free parameters) | +0.918 | +0.930 |
| amortized, `rho = 0.5` (shipped default) | **+0.960** | **+0.931** |

The Spearman gap (0.930 vs 0.931) is within noise for 21 circuits; the
Pearson gap (0.918 vs 0.960) is more visible but still comes from a constant
that was hand-set, not fit against this data. **NativeWeighted remains the
recommended default**: its correlation doesn't depend on `rho` having landed
somewhere reasonable, so it's the safer number to quote. Amortized's edge
here is real but should be read as "a plausible discount doesn't hurt and
may help a little," not as proof the structural model captures the right
mechanism.

**Caveat: the amortization ratio is not one number.** Per-family means on
this set (`actual SABRE swaps / naive Σ(d−1)`, via `amortization_by_family`):
bv mean=0.80 (min 0.70, max 1.00), clifford mean=0.67 (min 0.52, max 0.80),
qaoa mean=0.87 (min 0.52, max 1.00), qft mean=0.85 (min 0.60, max 1.17). The
qft range straddles 1.0 — SABRE sometimes needs *more* swaps than the naive
Σ(d−1) lower bound, not just fewer. `AmortizedHeuristic`'s fixed `rho = 0.5`
is a compromise across these regimes, not a per-family fit. That it edges
NativeWeighted on this 21-circuit set is a calibration statement about this
sample, not evidence the discount captures the right mechanism per circuit.

**Bottom line:** `NativeWeightedHeuristic` is the safer default — parameter-free,
so its correlation with SABRE overhead doesn't depend on a hand-tuned constant
landing well. `AmortizedHeuristic` is a reasonable secondary choice that edges
it on this run; treat that edge as noise-level rather than a settled result.

### Honesty notes

- The prediction is **layout-fixed**, for all four heuristics. Optimized-layout
  prediction is future work; the mean layout-absorption gap is **+1.89**
  (`overhead_fixed − overhead_opt3`, averaged over all 21 circuits, always ≥ 0):
  that's how much overhead a smart SABRE layout search removes that a
  fixed-layout heuristic can never predict, no matter how good its routing
  model is.
- **`AmortizedHeuristic`'s corridor-dedup rule has a specific scope**: a swap
  corridor is charged once per *distinct* qubit pair, however many times that
  pair interacts, modeling SABRE as keeping a pair adjacent after the first
  swap rather than re-routing every repeated gate. This is a deliberate
  physical assumption, not an artifact, but it does mean the exact reduction to
  `NativeWeightedHeuristic` only holds for circuits with no repeated qubit
  pairs (see the engineered boundary circuits in `tests/test_heuristics.py`).
- **DistanceSum: correlation, not calibration** (superseded by NativeWeighted/
  Amortized above, kept here for the record). On FakeSherbrooke (ECR-native, no
  native `swap`/`cx`), a single SWAP costs ~3 native 2Q gates after basis
  translation, but DistanceSum's `cost(d) = d` model assumes 1 gate per unit of
  distance. The scatter plot shows every DistanceSum point sitting
  *above* the `y = x` line as a result: a **relative**, not absolute,
  predictor of overhead on this hardware. This was caught empirically (see
  `groundtruth.py` docstring): an earlier version of the ground-truth
  measurement left inserted SWAPs
  un-decomposed, which silently inverted the layout gap's sign. Fixed by
  basis-translating the fixed-layout routing result to the backend's native
  gate set before counting, so both `overhead_fixed` and `overhead_opt3` count
  the same unit.
- SABRE also **amortizes** swaps across nearby gates, which further separates
  `mean(distance)` from the literal gate count, another reason we validate
  correlation, not calibration.
- Validated against Qiskit heavy-hex, where distance-based routing is the real
  mechanism, not the SuperstaQ / ECR-absorbed path.

## Install

Reuses the sibling package for circuits and backends, so install both editable
into the shared venv:

```bash
pip install -e ../superstaq-cross-compiler-benchmark
pip install -e .
```

## Usage

```python
from qiskit import QuantumCircuit
from rce import predict_overhead, rank_backends
from scxb.backends import load_backend

qc = QuantumCircuit(6)
qc.cx(0, 5)

backend = load_backend("fake_sherbrooke")
predict_overhead(qc, backend)              # -> predicted routing_overhead
rank_backends(qc, [backend_a, backend_b])  # -> [(name, overhead), ...] cheapest first
```

Full validation report:

```bash
python -m examples.run_validation                 # FakeSherbrooke, n in {4,6,8}
python -m examples.run_validation --backend generic --n-values 4 6
```

writes `results/results.{json,csv}`, `results/scatter.png`, `results/corr.png`,
`results/calibration.png`, and prints correlations, calibration, the
per-family amortization-ratio audit, and the wall-time speedup.

`scatter.png` plots predicted vs. actual overhead per heuristic (annotated with
Pearson r); `corr.png` bars Pearson r and Spearman ρ; `calibration.png` bars
mean signed residual and RMSE, the metric that shows a calibration fix even
when correlation barely moves.

`pytest -q` → 46 passed.
