# SDT handoff: apparent shade on unshaded PV systems

**First deliverable:** reproduce the false losses on simulated systems, isolate their source, and propose a correction for review. Start with the shipped basis and synthetic power. No PVDRDB access, Arizona model, or field calibration is needed.

Baseline: Solar Data Tools `1895ec4af067823d9fe0b9014c889036170133a6`, [shade.py](../solardatatools/algorithms/shade.py). The error occurs **on the transformed daylight grid**, before `undo_batch_process`. The separate [public API review](public-api-review.md) covers inverse resampling (SHADE-01) and reuse of stale fits (SHADE-03). Keep their scopes distinct. Construct a fresh `ShadeAnalysis` for each test.

## Evidence from known inputs

Full-day AC energy loss on the 568 dates common to all four fitted declination ranges in 2022–23:

| Synthetic array | Known loss | SDT estimate | Winter estimate | July estimate |
|---|---:|---:|---:|---:|
| South, 5 min | 0% | 23.6% | 36.0% | 7.6% |
| Equal east/west, 5 min | 0% | 29.4% | 44.8% | 17.7% |
| South with morning obstruction, 5 min | 2.1% | 19.6% | 31.5% | 7.2% |
| Same unshaded south AC, 15 min means | 0% | 63.9% | 69.4% | 57.7% |

Winter is January, February and December. The unshaded south fit covered −21° to +22° declination. Using all 730 days on the shaded array alone gives 2.4% known and 20.9% estimated loss. Adding the obstruction decreased estimated loss on common dates. Selection of clear days also changed, so this comparison does not isolate the optimization step.

## First check: the clear-sky basis sets a minimum energy

Run from the SDT root with NumPy. No solver is needed.

```python
from pathlib import Path
import numpy as np

p = Path("solardatatools/fixtures")
mu = np.loadtxt(p / "mu.txt")
Q = np.loadtxt(p / "Q.txt")[:, :6]
i = [0, 255, 1, 254, 24, 231]
w = np.linalg.solve(Q[i].T, Q.sum(axis=0))
np.testing.assert_allclose(Q[i].T @ w, Q.sum(axis=0), atol=1e-10, rtol=0)
assert np.all(w[2:] > 0)
b = mu.sum() - w @ mu[i]
print(b, b / 12, b / 4)  # 55.8021, 4.6502 h, 13.9505 h
```

For a clear-sky row $c=\mu+Qz$, the identity is $\mathbf{1}^T c=b+w^T c_I$. SDT fixes the first two selected entries (the endpoints) to zero. The remaining four entries and weights are nonnegative. Thus **every feasible clear-sky row sums to at least 55.8021** with this basis.

`batch_process` preserves the sum of power samples divided by estimated capacity. At interval length $h$ hours the bound is $55.8021h$ equivalent hours. The 15-minute control's largest observed row was only 33.11 (8.28 hours). Averaging three samples preserves energy but divides the sum by three; the basis stays fixed. This establishes a mismatch in the clear component, not a lower bound on shade itself: a signed residual is allowed.

At five minutes the minimum alone is insufficient. If $c$ reaches or exceeds the observed $y$ at indices 24 and 231, then $\mathbf{1}^T c\ge b+185.34y_{24}+200.62y_{231}$ (rounded coefficients). Across 44 unshaded south rows the unrounded bound averaged 109.6 against 88.3 observed and exceeded the observed sum in every row. Check this **conditional** mechanism: positive residual costs 19 per unit versus 0.3 for shade before smoothness penalties. The estimator can match early and late power by increasing both clear power and apparent shade.

## Reproduction without private data

The local sibling checkout has the original work under `../cvxopf/experiments/gridsfm_arizona/reconstruction/`. See `SDT_SHADE.md`, `sdt_controls.examples()` for the three five-minute arrays, `pv_orientation.output()`, `sdt_shade.fit_grid()`, and `sdt_shade_controls.py`. These files were local at handoff; the Arizona command-line runner requires private manifests. Reproduce independently in SDT as follows.

1. Generate 5-minute local interval starts from 2022-01-01 through 2023-12-31 in America/Phoenix (33.45°, −112.07°, 320 m). Use pvlib 0.15.0, Ineichen clear sky with Linke turbidity 3, Perez transposition with relative air mass and albedo 0.2, and 20° tilt. Set power to zero outside positive apparent elevation and GHI. Strip the timezone after simulation.
2. Use solar azimuth clockwise from north. For the obstructed 180° plane halve the direct plane-of-array beam when solar azimuth is below 180° and apparent elevation below 25°. Retain diffuse. Use the modified beam plus diffuse for SAPM `close_mount_glass_glass` cell temperature at 25°C ambient and 2 m/s wind. Apply physical IAM ($n=1.5$) to the beam only for DC production.
3. Per kW AC use PVWatts DC rating 1.166, temperature coefficient −0.00398/°C, `pvwatts_losses(shading=0)` with other defaults and PVWatts inverter `pdc0=1/0.96, eta_inv_nom=0.96`. Scale to 5 kW AC. Average the 90° and 270° outputs **after** separate inverter calculations. Average consecutive triples of unshaded south AC samples for the 15-minute case.
4. Use NumPy seed 42 and `DataHandler.run_pipeline` with kW, explicit sampling interval, `fix_shifts=False` and both solver options set to Clarabel. Retain SDT's clear flags, including clipped clear days. Save the capacity, daylight masks, selected dates and observed declination bins.
5. Assign the pair from `transform_data(power=8)` to `data_normalized, data_transformed`. Call `make_osd_problem()` with default weights (20, 1, 500, 0.3). Read the named variables `clear-sky`, `shade`, `residual` after solving. Baseline: Python 3.13.11, CVXPY 1.8.1, Clarabel 0.11.1 for preprocessing, MOSEK 11.2.2 with one thread for all four optimal fits. The initial Clarabel shade trial returned `optimal_inaccurate`.
6. Verify $y=c-s+r$ on observed bins and constraint violations within $10^{-6}$ normalized units. For each common date use the rounded Cooper declination row. Include fitted internal gaps; never extrapolate. Divide summed shade by summed clear energy across dates and grid points. Compare to one minus the ratio of shaded to unshaded AC energy on the same dates.

## Proposed investigation

- **Cadence:** hold clear days, capacity and daylight support fixed for paired 5- and 15-minute inputs, then repeat with normal preprocessing. Trace the sampling convention used to build `mu.txt`, `Q.txt` and `eigvals.txt`. Check a common energy scale for data, basis, penalties and reported kWh. Changing output units alone cannot change a loss ratio.
- **Five-minute shape:** on the same transformed inputs, compare basis-only projection, endpoint and nonnegativity constraints, declination concavity, and the full objective. Report the change in clear energy, residuals and inferred shade at each step. Keep the obstruction test so a zero-shade estimator cannot pass.
- **Decision:** agree on accuracy and cadence tolerances using known inputs before choosing a fix. Deliver a small reproducible study, a proposed regression test and a recommendation on basis, normalization or supported scope. Defer public API and default changes to review.

## Field context

In the Arizona comparison, 2022–23 fits supplied monthly hourly losses for 8,505 selected 2024 site-hours. Replacing the generic 3% DC allowance with SDT losses on otherwise unshaded AC increased mean absolute power error from 0.0553 to 0.1715 kW AC/kW DC. All 21 sites worsened, including all 19 five-minute sites. Mean winter/July ratio error went from +15.2% to −21.1%. These are prediction errors, not measurements of physical shade. Keep the site records private and the Arizona model unchanged. Reserve any field replay for a separately reviewed candidate.
