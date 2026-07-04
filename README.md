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

> **Target claim** (measured, FakeSherbrooke, N = 21, n ∈ {4, 6, 8}):
> *"DistanceSum predicts SABRE routing overhead at Pearson r = 0.90. A single,
> parameter-free fix, charging each 2Q gate its real native-ECR decomposition
> cost instead of assuming everything is 1 native gate, raises that to
> r = 0.93 and Spearman ρ = 0.97, and flips calibration from MSR = −2.14 to
> +1.02 (RMSE 2.28 → 1.51). This is the headline result: **NativeWeighted**,
> no fitted constants. A further structural swap-amortization discount
> (Amortized) improves calibration substantially more (RMSE → 0.51) but does
> **not** robustly beat NativeWeighted on correlation, even with an oracle
> per-family fit of its one free parameter. See the rho-sensitivity check
> below. The naive density baseline manages only r = 0.34. All four
> heuristics run at ~500× lower compute than a full transpile."*

### Four-heuristic results

| heuristic | Pearson r | Spearman ρ | MSR | RMSE | fit slope |
|---|---:|---:|---:|---:|---:|
| distance_sum | +0.898 | +0.933 | −2.14 | 2.28 | 1.56 |
| density | +0.341 | +0.465 | −2.99 | 3.28 | 0.61 |
| **native_weighted** | **+0.927** | **+0.969** | +1.02 | 1.51 | 0.57 |
| amortized | +0.949 | +0.886 | **−0.26** | **0.51** | **1.01** |

MSR = mean signed residual (`predicted − overhead_fixed`); RMSE and slope come
from the same calibration fit. **NativeWeighted is the headline result**: one
parameter-free correction (real ECR gate counts, derived by transpiling each
gate alone to an ECR basis at `optimization_level=0`) recovers most of the
achievable ranking (Spearman ρ: 0.933 → 0.969, the best of all four heuristics)
and flips calibration from a large negative bias to a small positive one
(MSR −2.14 → +1.02). Amortized pushes calibration further (RMSE 1.51 → 0.51,
MSR → −0.26, slope → 1.01, all best-of-four) but its correlation numbers are
not a clean further win. See below.

### Rho-sensitivity check: is amortization actually earning its correlation?

Amortized adds one free parameter, `rho`, on top of NativeWeighted's
parameter-free fix. Before treating Amortized's r = 0.949 as a second result,
we checked whether `rho` is actually buying correlation, or just calibration:

| predictor | Pearson r | Spearman ρ |
|---|---:|---:|
| native_weighted (no discount, zero free parameters) | +0.927 | **+0.969** |
| amortized, `rho = 0.5` (shipped default) | **+0.949** | +0.886 |
| amortized, `rho` = oracle per-family fit\* | +0.941 | +0.933 |

\* each circuit's family (`bv`/`clifford`/`qaoa`/`qft`) scored with `rho` set
to *that family's own* measured amortization ratio (bv 0.79, clifford 0.69,
qaoa 0.87, qft 0.84), the best a per-family constant could possibly do, since
it's fit and evaluated on the same 21 circuits.

Even the oracle fit doesn't clearly beat NativeWeighted: it moves Pearson r by
only +0.014 over NativeWeighted, and *loses* to it on Spearman ρ (0.933 vs.
0.969), as does the shipped `rho = 0.5` (0.886 vs. 0.969). **Native-gate
weighting, not amortization, drives the correlation gain over DistanceSum.**
Amortized earns its place in this repo by cutting RMSE and centering MSR, not
by out-ranking NativeWeighted.

**Why a one-directional discount can't win on correlation.** The amortization
ratio (actual SABRE swaps ÷ naive Σ(d−1)) is two-signed across circuit *size*,
not just family. QFT makes this concrete:

| circuit | Σ(d−1) | actual swaps | ratio |
|---|---:|---:|---:|
| qft_n4 | 6.0 | 7.0 | **1.167** (SABRE used *more* swaps than the naive lower bound) |
| qft_n6 | 26.0 | 19.0 | 0.731 |
| qft_n8 | 68.0 | 43.0 | 0.632 (heavy genuine amortization) |

At n = 4, SABRE's greedy router *overshoots* Σ(d−1): a real effect (one
suboptimal local swap choice is a large fraction of a small circuit's total
swaps), not amortization running in reverse. At n = 8, it undershoots
heavily: real corridor-sharing. `AmortizedHeuristic`'s discount `g` is
structurally one-directional (`load ≤ 1` → unchanged, `load > 1` →
`rho`-weighted reduction), so it can only ever predict *savings*, never
excess. It cannot represent a ratio that crosses 1.0 as circuit size grows;
a single `rho` averages over that sign flip instead of modeling it.

**Caveat: the amortization ratio is not one number, and its sign isn't fixed
either.** Per-family means on this set (`actual SABRE swaps / naive Σ(d−1)`,
via `amortization_by_family`): bv 0.79, clifford 0.69, qaoa 0.87, qft 0.84;
min/max range 0.50–1.17 across all 21 circuits, straddling 1.0 for the reason
above. `AmortizedHeuristic`'s fixed `rho = 0.5` is a compromise between two
different physical regimes (small-circuit router overshoot vs. large-circuit
corridor sharing), not a per-family fit. That it still wins on aggregate RMSE
for this circuit set is a calibration statement, not evidence the discount
captures the right mechanism per circuit.

**Bottom line:** use `NativeWeightedHeuristic`. It is parameter-free, wins on
ranking, and fixes the worst of the calibration error. Treat
`AmortizedHeuristic` as an optional, caveated calibration refinement, not a
second correlation result.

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
  distance. The Phase 4 scatter plot showed every DistanceSum point sitting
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

## Status

All five phases are complete and passing (`pytest -q` → 46 passed):

- **Phase 1**: package scaffold, `CostHeuristic` ABC, `CouplingData`,
  2Q-interaction extractor.
- **Phase 2**: `DistanceSumHeuristic` / `DensityHeuristic` math,
  `RoutingCostEstimator` AnalysisPass, `rank_backends`.
- **Phase 3**: ground truth (`TrivialLayout+SabreSwap`, basis-translated to
  the target's native gates, vs. real opt-3), validation harness, correlations.
- **Phase 4**: `scatter.png` / `corr.png` plots; DistanceSum/Density results
  measured on FakeSherbrooke, n ∈ {4, 6, 8}, N = 21.
- **Phase 5**: `NativeWeightedHeuristic` (honest native-gate costs) and
  `AmortizedHeuristic` (shared swap-corridor discount), each with exact
  boundary reductions to the heuristic before it; `calibration()` and
  `amortization_by_family()` diagnostics; `calibration.png`. Result:
  **NativeWeighted is the headline**: one parameter-free correction reaches
  r = 0.927 / ρ = 0.969 and fixes calibration (MSR −2.14 → +1.02). Amortized
  is a caveated secondary result: it improves calibration further
  (RMSE → 0.51) but does not robustly beat NativeWeighted on correlation, even
  with an oracle per-family fit of its `rho`. The true amortization ratio is
  two-signed across circuit size (router overshoot at small n, genuine
  sharing at large n), which a single-direction discount can't capture. See
  the rho-sensitivity check above.
