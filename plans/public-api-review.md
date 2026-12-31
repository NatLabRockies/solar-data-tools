# Public API review: proposed issues and corrections

- Date: 2026-10-21
- Review register: public tool
- Reviewed revision: `e1cd896e6bd86f2fb12bd4c588af4f3a64103e92` (`main` at review time)
- Branch when this plan was recorded: `cleanup`, at the same revision
- Last revised: 2026-12-30, Level 1 completion, DASK-01 closure and proposed Level 2 sequence
- Status: working document. Implementation requires issue-specific authorization.

## Purpose and authorization

This working document organizes the repository review by code location. Revise
findings and proposals as decisions and evidence develop, retaining issue IDs and
recording superseded dispositions where needed. It records reported defects,
their evidence, proposed corrections, and proposed verification. It is not an
approved implementation specification.

Writing this plan does **not** approve the proposed issues for edits or changes.
Work will proceed methodically, with substantial human input and issue-specific
direction. Agreement that an issue exists does not by itself authorize a
particular correction, experiment, or change to the public contract.

For each selected issue or explicitly bounded group:

1. Review the current source and the evidence below. Confirm, revise, reject, or
   defer the finding with the owner; do not assume the original diagnosis or
   proposed remedy is final.
2. Resolve the intended mathematical/API contract and compatibility implications.
   Identify the smallest correction and a focused verification procedure.
3. Obtain issue-specific authorization for the work to be performed. Record the
   approved scope, including any tests, numerical experiments, or dependency work.
4. Carry out only that scope, then present the resulting diff and verification
   evidence for human review. Preserve the distinction between an observed
   result, an inference, and an unresolved limitation.
5. Record the disposition and remaining questions before moving to another item.
   Approval for one item does not approve the rest of this document. Commits,
   publication, deployment, and live cloud operations require their own applicable
   authorization.

Section 9 records issue-specific authorizations and completed work. No
repository-wide execution schedule or release gate has been adopted; DH-08/DH-09
and CI-01 record bounded implementation sequences for pipeline refactoring and the
first CI work package. P1/P2 labels below preserve provisional materiality
assessments without establishing an implementation order or superseding owner
decisions. Design and performance proposals are identified separately from
demonstrated defects.

### Deferred issue follow-ups after PR #237

The November 16–17 issue triage identified the following work to revisit after
the current cleanup PR [#237](https://github.com/NatLabRockies/solar-data-tools/pull/237).
These entries preserve scope and sequencing decisions; they are **outside this
PR's implementation scope** and are not additional completion or release gates
for it. Recording them does not authorize implementation or merging another PR.

- **[#202 — Package layout](https://github.com/NatLabRockies/solar-data-tools/issues/202):**
  pursue a separate `src/` layout follow-up that preserves the four existing
  public import packages. Scope includes package discovery, generated version
  paths, coverage/docs configuration, resource paths, and verification of
  editable installs, installed wheels, and wheels built from source
  distributions. Consolidating the packages under one namespace is a separate,
  unresolved API-design decision requiring an agreed structure and migration
  policy for imports and saved objects; it is not implied by the layout move.
- **[#203 — Plotting axes](https://github.com/NatLabRockies/solar-data-tools/issues/203):**
  plan a follow-up PR building on completed DH-09. Add optional supplied axes
  for single-panel plots and a documented axes collection for multi-panel
  diagnostics, forwarding them through the handler and underlying renderers;
  include the standalone `plot_heatmap`. Replace reliance on current-axis
  state with explicit axes operations, define colorbar handling, and validate
  panel counts and required projections. Preserve default plot behavior and
  return conventions; caller-supplied figures retain caller control of sizing
  and layout. Include composition examples and focused checks for supplied-axis
  targeting, unchanged unrelated subplots, and no unintended new figures.
  No numerical-analysis changes are part of this follow-up.
- **[#218 — Pipeline prefilter](https://github.com/NatLabRockies/solar-data-tools/issues/218):**
  defer implementation until daily-mask alignment, propagation into downstream
  fits, and repeated-run/all-excluded behavior are specified. Distinguish
  operational outages from observations excluded only from fitting. Coordinate
  with LFA-05's fitting and loss-accounting contract, without adding the external
  prefilter API to that item's current scope. Combining a mask with final quality
  flags alone does not establish exclusion from upstream baseline fits.
- **[#233 — Archival artifacts](https://github.com/NatLabRockies/solar-data-tools/issues/233),
  existing [PR #236](https://github.com/NatLabRockies/solar-data-tools/pull/236):**
  revisit the contributor's PR after cleanup. The maintainer will handle the
  remaining touch-ups: add `prune archival` to `MANIFEST.in`, point the original
  `tests/fixtures/README.md` to the archive, and update notebook-path comments
  in `test_fit_tilt.py` and `test_fit_azimuth.py`. These are not additional work
  requested from the contributor. Recheck the PR against its then-current base
  before merging; no `.gitignore` change was identified in the bounded review.

Issue [#235](https://github.com/NatLabRockies/solar-data-tools/issues/235) remains
tracked within the current cleanup under TIME-02 and QUALITY-02; issue
[#238](https://github.com/NatLabRockies/solar-data-tools/issues/238) remains under
SD-07 and its SD-01 cross-reference. Neither is deferred by this section, and
their recorded verification requirements remain unchanged.

### Latest completion status (2026-12-30)

**37 of 75 issues are closed (49.3%).** Commit `34234c7` completed all ten
[Level 1 corrections](#consolidated-level-1-work-package). DASK-01 closed
separately after verification of the existing forwarding behavior. The
[three-level triage](#three-level-triage) covers the 38 remaining issues.

The next proposed package covers [outage detection](#next-consolidated-work-package)
in the order **OUT-02 → OUT-06 → OUT-05**. Implementation awaits separate
authorization. The [Level 2 sequence](#proposed-level-2-sequence) identifies
which later packages need owner decisions or coordination with Level 3.

| Completed work | Commit | Outcome |
| --- | --- | --- |
| Level 1 | `34234c7` | Ten corrections across solar diagnostics, outage prediction, Dask resource ownership, S3 enumeration and packaging. All passed independent public-tool review. |
| DASK-01 | `5c1808a` | Verified DH-07's forwarding of defaults and caller overrides through the delayed graph. No additional code change. |
| QUANT-01 | `054e2ef` | Quantile and observation heatmaps use the selected grid's sample count and initial bin. Six regression cases cover both grids. |
| SHADE-02 | `63d0608` | Deferred the corpus read until first use. Median import time fell from 2.56 to 1.75 s and peak memory from 428 to 255 MiB locally. |
| SHADE-03 | `5cdf434` | Reused the CVXPY formulation across weight changes, validated each fit and added 36 regression cases. |
| SHADE-01 | `62fcd1d` | Preserved component energy and additivity in clock-time reconstruction and aligned annotation eligibility across plots and exports. |
| SHADE-05 | `9161dfa` | Preserved the calendar and marked estimates outside the fitted declination range unavailable. |
| SHADE-04 | `7399fa4` | Removed the two clear-sky endpoint equalities and added six regression tests. Section 3 records the remaining estimation bias. |
| DIL-01 | `1895ec4` | Repeated heatmaps preserve both stored signals and the shared handler matrix. The commit includes regression tests for both grids. |
| CLEAR-01 | `7a1927f`, `9b50945` | Independent daylight-segment traceback, graded state costs by default, optional binary costs, and updated documentation and demo. |
| SD-01 annual scalar quantile smoother | `be2cf15` | One native CVXPY Fourier model across solvers. Density, clear-day, and sunrise/sunset callers use the named result. The shift and capacity migrations remain open. |

SENSOR-02 is complete on `cleanup` in `f3c3c45`. The committed diff matches
the independently reviewed hash. The final review found no remaining issues
and recorded 181 tests passed and two skipped. See Section 9.

SENSOR-01 is complete on `cleanup` in `723debd`. The committed diff and
new regression test match the independently reviewed hashes. The review
found no issues and recorded 172 tests passed and two skipped. See Section 9.

QUALITY-01 and QUALITY-03 are complete on `cleanup` in `856dbb9`.
The dataset quality score now returns the fraction of all day columns
that pass, counting unavailable days as failures. The revised QUALITY-01
checkpoint recorded 171 tests passed and two skipped. The API docstring
and user guide document the historical modal scorer's unit dependence
and show how to select the straight-ramp scorer. See Section 9.

QUALITY-02 is complete on `cleanup` in `8bdae17`. The committed diff and
new regression test file match the independently reviewed hashes. The
review recorded 152 tests passed, two skipped, and all 98 Oahu
day-and-cadence cases passing the new linearity check. The original data
from the reporter in #235 remains unavailable. See Section 9.

The bounded SD-07 workaround for the native constrained filter and clipping
caller was committed in `f6560a4`. The default quadratic CLARABEL path uses
`ignore_dpp=True`, preserves explicit caller compilation choices, and reports
effective options. The owner accepted the
clean checkpoint and confirmed the commit. All six committed files match the
independently reviewed checkpoint hashes.

Recorded verification is 134 tests passed with two skips on Python 3.13.11 /
CVXPY 1.8.1; all 27 focused tests also passed under each of CVXPY 1.7.5,
1.8.2, and 1.9.3. Independent public-tool review returned no findings on its
first pass, ran 50 tests with one skip, and passed the installed-wheel smoke
with verified wheel/source agreement. The commit-message/file-summary exchange
also completed. These checks were not rerun for this completion-record update.
Section 9 and SD-07 retain the detailed evidence and limitations.

The preceding `574b6ab` completed the first bounded SD-01 filter/clipping
checkpoint and CLIP-01's stale-fit correction. Other native models, upstream
sparse coefficient extraction, released-gfosd mitigation, and CLIP-02 remain
open. The SD-07 modeling/measurement requirements carry into subsequent native
checkpoints; the completed workaround does not close that broader scope.
DH-10 is complete in `6f266cc` after clean public-tool review.
Section 9 retains earlier pipeline, grid, and CI completions.

### Three-level triage

At `34234c7`, the 37 completed issues include the 26 closed at `054e2ef`,
ten Level 1 corrections and one Level 2 verification (DASK-01). The count
excludes the superseded SD-02 repair, includes QA-01 in the work under CI-01,
and keeps SD-01 and SD-07 open for their remaining work. Levels describe
the work and review needed for closure. P1 and P2 describe severity.

| Level | Work | Review | Open issues |
| --- | --- | --- | ---: |
| 1 | Straightforward correctness fixes with known expected results | Public tool | 0 |
| 2 | Substantial engineering with established requirements | Public tool, with mathematical verification where applicable | 21 |
| 3 | Scientific inquiry, model formulation or validation | Scientific and public tool | 17 |

| Code location | Open Level 2 issues | Open Level 3 issues |
| --- | --- | --- |
| Signal decompositions | SD-05, SD-06, SD-07 | SD-01, SD-03, SD-04 |
| Capacity, clipping and time shifts | — | CAP-02, CLIP-02, SHIFT-01 |
| Loss-factor analysis | LFA-01, LFA-02, LFA-03, LFA-04, LFA-05, LFA-07, LFA-08, LFA-10 | LFA-06, LFA-09 |
| Standalone soiling retirement | — | SOIL-01, SOIL-02, SOIL-03, SOIL-04 |
| Anomaly detection | OUT-02, OUT-06, OUT-05 | — |
| PV system profiling | — | PROF-01, PROF-02, PROF-03 |
| Dask and data plugs | S3-01 | — |
| Dependencies, distribution and licensing | PKG-01, LICENSE-01 | PKG-03 |
| CI, verification and documentation | CI-02, CI-03, QA-02, QA-03 | QA-04 |

### Proposed Level 2 sequence

The order below groups the 21 open Level 2 issues by their dependencies.
Each package requires separate direction. Where indicated, plan a single
build–review loop with sequential checkpoints and a combined review. Reserve
model changes and unresolved public contracts for owner review. Interleave
Level 3 work where a model decision affects the associated engineering.

| Order | Issues | Scope and review |
| --- | --- | --- |
| 1 | OUT-02 → OUT-06 → OUT-05 | One [consolidated outage package](#next-consolidated-work-package) with sequential public-tool reviews and an integrated fit and prediction check. |
| 2 | PKG-01, LICENSE-01 | Agree on the Python and NumPy 2.x support matrix, including the Dask extra. Then use one loop for compatibility fixes, provenance and notice verification, and inspection of the source distribution and wheel. |
| 3 | S3-01 | Agree on CSV columns, timestamp parsing and timezone handling with the owner. Then use one loop for both loaders and migration from the Cassandra-specific paths. |
| 4 | CI-02 | Review compatibility jobs and required-check behavior with the owner after the optional dependency contracts are settled. Coordinate licensed-solver comparisons with QA-04. |
| 5 | CI-03 | Review release revision, artifact and image identity separately with the owner before the next release using this path. Verify without publishing. |
| 6 | LFA-01, LFA-08 | One mathematically reviewed package for annual-rate conversion and both summaries of a supplied fitted trend. Coordinate the reporting span with LFA-05 and nonlinear fitting with LFA-09. |
| 7 | LFA-05 | Review the handler-to-LFA interface and Shapley accounting with the owner. Verify observation coverage, filled fitting energy, observed production and attribution together. |
| 8 | SD-05, SD-06, SD-07 | Review each native model migration with the owner. Extend the existing CVXPY implementations as needed, checking objective scaling, reusable solves and sparse compilation alongside the corresponding Level 3 model work. |
| 9 | LFA-03, LFA-04, LFA-10, LFA-02 | Once the native formulation and result interface are settled, review configuration, final-fit state, sampling limits and sensitivity reporting in one loop. Avoid rebuilding the sampler around the retiring `gfosd` implementation. |
| 10 | LFA-07 | Design repeated solves with LFA-06 and SD-06. Review equivalence to fresh builds with the owner before measuring time and memory on the completed sampling path. |
| Throughout | QA-02, QA-03 | Add installed-package checks, regression evidence and documentation with each relevant package. Audit remaining gaps at the end, including native saved-model and profiler behavior. |

Address SOIL-01 through SOIL-04 together when retiring standalone soiling
and validating its replacement under LFA-06. Keep all four issue IDs for
the original findings.

### Consolidated Level 1 work package

**Completed in `34234c7`, 2026-12-30.** All ten corrections passed individual
and combined independent public-tool review. No Level 1 issue was deferred.
Section 9 records suite results, installed-package checks and limitations.

| Issue | Verified outcome |
| --- | --- |
| SUN-01 | Opposite one-hour daily noon errors give an RMSE of one hour. Missing events exclude only the affected residuals. |
| DH-05 | Bundt medians align by month and day across years. February 29 is excluded and unobserved bins remain missing. |
| DH-06 | Bundt plotting requires prepared data, preserves DH-07's recorded daylight skip and accepts undated inputs with `aggregate=False`. |
| CAP-01 | The diagnostic reports in-sample MAE. Removing the unused random split preserved the capacity selector. |
| OUT-01 | Public `fit` passes only supported arguments to the three fitting stages. |
| OUT-04 | Each prediction replaces prior site data. Failed transforms leave no stale or partial prediction state. |
| OUT-03 | The fitted classifier receives the current prediction residuals and returns one label per supplied day. |
| DASK-02 | Caller-owned clients and clusters remain usable after success and failure. Dedicated-resource examples show caller cleanup. |
| S3-02 | Paginated listings retain full keys, an empty bucket yields an empty list and later-page errors propagate. |
| PKG-02 | Fresh editable and wheel installations with the Dask extra import the S3 plug without installing `boto3` separately. |

DASK-01 closed by verification of `5c1808a` during this review. It counts
once under Level 2. The Level 1 outage checks used supplied classifiers or
stage substitutes. The default ensemble remains within OUT-02.

### Decision-pass status and remaining specifications (2026-11-11)

The owner-question pass has resolved the major model, reporting, retirement,
and continuation choices identified in the initial review. The November 11
follow-up assessment exposes interactions and public callers that those
decisions did not fully specify. The earlier statement that no additional
policy questions remained was premature. Preserve the settled policies while
resolving these narrower questions. Independent daylight-segment classification
and the daily-energy fitting/accounting policies are now agreed, as are
retraining for saved-model migration, default NaN padding for partial days
in `make_2d`, and fixed-round fitting for explicit XGBoost classification.
These decisions are recorded at their owning locations. The planning assessment
itself closed no issues. Section 9 records subsequent implementation and review.
The remaining work needs concrete specifications and issue-specific review.
Empirical choices also require validation.

| Code location / issue | Remaining specification or decision | Public verification path |
| --- | --- | --- |
| `data_handler.py`, dilation — DH-02/DH-07 | Keep observed values, daylight bounds, and masks in the same clock frame; define usable-result dependency gates and preserve partial reports. | Nonzero clock correction through PV quantiles/Bundt and mask export; failed optional stages through handler/Dask reports. |
| Time transformations — TIME-01/TIME-02 | Completed in `e0a365d`. | Fractional-second and partial-day inputs through matrices, extra columns, mask export, profiler coordinates, and the midnight advisory. |
| Native decomposition — SD-01/SD-03/SD-05/SD-06 | Specify result fields, Fourier/penalty details, numerical tolerances, solver-option migration, and recurrence-compatible pooled support. | Pipeline solver pass-through and a recurring shift ending partway through a cycle, including its single fixed-support refit. |
| Capacity/time-shift selection — CAP-02/SHIFT-01 | Validate bounded endpoint extension, numerical constancy, screening, and the recurrence advisory; remove contradictory correction suppression. | Selection and plots share the verified reference, including zero error; accepted short-lived shifts survive correction application. |
| Clear-sky classification — CLEAR-01 | Completed in `7a1927f`, documented in `9b50945`. | `DataHandler.detect_clear_sky` checked against exhaustive paths on short segments and a measured-power fixture. |
| LFA accounting — LFA-05 | Carry the agreed observed-only accounting, filled fitting vector, partial-day factors, measured-zero handling, and positivity-based admission with existing quality/outage flags. | Equivalent W/Wh and kW/kWh inputs through the handler to fit masks, totals, and Shapley factors. |
| Native LFA/Dask — LFA-03/LFA-06/LFA-07, DH-07 | Validate the transferred soiling model, distinguish incomplete numerical screening from no soiling, retain accepted snapshots, and remove the Dask duration gate. | Short-record and failed-candidate/refinement cases through direct LFA and per-key Dask reports. |
| Shading — SHADE-01 | Closed after scientific and public-tool review. | Shared linear reconstruction preserves component energy and additivity. Heatmap, export and polar tests distinguish unassessed samples from negative detections. |
| Shading — SHADE-02 | Closed in `63d0608` after public-tool review. | Fresh processes skip the archive on import and default fitting. Direct access and class-specific PCA share one cached DataFrame. |
| Shading — SHADE-03 | Closed in `5cdf434` after public-tool review. | Repeated fits agree with fresh fits across weight changes and satisfy the analytical zero-shade condition. Failed refits invalidate earlier results. |
| Profiling — PROF-01/PROF-02/PROF-03 | Specify Fourier details and physical constraints, migrate the threshold solver, and separate daily-envelope from sample-incidence eligibility. | Default study path on the base install; direct and `estimate_all` orientation calls agree on masks without persistent mutation. |
| Native quantiles/saved models — PKG-03, QA-02 | Record independent fitting, rearrangement, interaction bases, coefficient evaluation, signed-time behavior, and the agreed retraining migration for legacy artifacts. | Unsorted levels and evaluation before/after the training origin in both consumers; installed-wheel save/load/predict. |
| Anomaly classifiers — OUT-02 | Apply the agreed configured-round XGBoost fit without early stopping; retain classifier validation data for scoring. | Every supported classifier's public fit path, with base-install and anomaly-extra coverage. |
| Package/distribution — PKG-01/QA-02/QA-04 | Establish compatible dependency bounds, installed-package behavior, numerical evidence, and migration. | Scoped wheel checks outside the checkout and independent numerical contract verification. |

Resolve the relevant specification before its dependent implementation.
Numerical experiments and source edits still require the issue-specific
direction stated above. Raise any newly exposed modeling or public-contract
choice with the owner; do not reopen a settled policy merely to choose a field
name or an empirical tolerance without supporting evidence.

## Evidence and scope

The original review used source inspection, call-path tracing, existing-test
inspection and algebraic counterexamples. It did not execute tests or numerical
solves, install dependencies, build distributions, measure performance or
operate cloud infrastructure. Individual dispositions and Section 9 record
subsequent implementation and verification.

The reviewed areas were the core pipeline and time transformations, decomposition
implementations, principal analysis algorithms, profiler and anomaly APIs, Dask
orchestration, packaging, documentation, and relevant tests. Archived notebooks,
live cloud behavior, published distribution contents, numerical robustness across
datasets, and empirical performance were not validated. This is not a complete
security audit or certification of every code path.

The review applied `review-registers` at the public-tool register and used
`cvx-signal-decomposition` for mathematical interpretation. The owner subsequently
specified native CVXPY implementations in this project and retirement of OSD;
section 2 records that direction. This does not introduce a `signaldecomp`
dependency. Specific formulations, conventions, and inferential claims remain
subject to explicit discussion.

The focused decomposition re-review also inspected local dependency source and
metadata (`spcqe` 0.3.0 and `sig-decomp` 0.3.2 in the `sdt-dev` environment), the
CVXPY DPP/solver documentation, and the reweighted-l1 reference cited below.
Dependency observations are version-specific. Reported solve counts follow from
the source; no timing or memory benchmark was performed.

The degradation alignment review checked the supplied RdTools review against
`../rdtools/rdtools/signal_decomposition.py`, especially
`extract_degradation_rate_log` and the public `degradation` return contract, at
RdTools revision `d414a758ea85ae60482a931eda3efc188c3980f3` (clean working tree at
inspection). This establishes the local reference implementation's extraction
convention, not released-package status, empirical equivalence of the two
decomposition models, or uncertainty coverage. No RdTools files were modified.

The follow-up public-API review was checked against the same repository revision.
Its additional findings and refinements are incorporated at the owning code
locations below. Verification consisted of source and existing-test inspection;
runtime checks were proposed at that stage.

Paths below are repository-relative. Line numbers refer to the reviewed revision
and are navigation aids; function names and issue IDs should remain the durable
references as code changes. Cross-references identify shared work, not duplicate
implementation requests.

## 1. Core data handling and time axes

### `solardatatools/data_handler.py`

#### DH-01 — Plotting an extra matrix mutates its stored values [P1]

- **Status:** complete. See the [completion record](#2026-11-11--dh-01-completed).
- **Location:** `DataHandler.plot_heatmap`, approximately lines 1674–1680.
- **Finding:** the extra-matrix branch aliases `self.extra_matrices[matrix]`, then
  applies `mat /= 1000` when plotting watts as kilowatts. Each call changes the
  stored scientific data again. The raw/filled branches already make copies.
- **Proposed correction:** use a copy or an out-of-place unit conversion. Preserve
  the source array regardless of which matrix is plotted.
- **Proposed verification:** plot the same extra matrix repeatedly and assert
  unchanged values and unchanged subsequent analysis. Coordinate with DIL-01.

#### DH-02 — Automatic time-shift retry mixes correction state from different runs [P1]

- **Status, 2026-11-11:** complete. See the
  [decision and completion record](#2026-11-11--dh-02-clock-frame-contract-approved).
- **Location:** `run_pipeline`, approximately lines 603–617;
  `auto_fix_time_shifts`, approximately lines 1413–1415. Related:
  `algorithms/time_shifts.py`, `apply_corrections` and `invert_corrections`.
- **Finding:** the first detection modifies `filled_data_matrix`. The periodic
  fallback then operates on that corrected matrix. If the first analysis is
  preferred, only `time_shift_analysis` is restored; the matrix and `time_shifts`
  flag retain the second call's state. Each stored correction is relative to its
  own input, so extra-column correction and mask inversion can use an inconsistent
  transformation.
- **Owner disposition, 2026-10-21:** remove the automatic periodic retry;
  exact 365-day clock-shift recurrence is explicitly opt-in. Test a diagnostic
  recommendation flag during implementation, without automatically changing
  the model or applying another correction (SHIFT-01).
- **Proposed correction:** run the explicitly selected model against the
  original input and adopt its analysis, corrected matrix, and flags together.
  This supersedes the earlier proposal to repair the automatic two-candidate
  selection path. Any explicitly requested comparison must use the same original
  input for each model.
- **Additional caller finding, 2026-11-11:** correction updates the filled
  matrix, and the final daytime fit uses that corrected matrix. `Dilation`
  defaults to the original raw matrix but uses the corrected sunrise/sunset
  boundaries. `PVQuantiles` uses that default, and `plot_bundt` explicitly
  requests `matrix="raw"`. Removing the automatic retry does not repair this
  coordinate mismatch. Require the signal, daylight bounds, and masks entering
  dilation to share one clock frame. Preserve original observed values and
  missingness; an explicitly identified corrected observed-data view is a
  proposed solution, rather than substituting filled data for observations or
  silently redefining the raw matrix.
- **Mask export finding, 2026-11-11:** `augment_data_frame` currently
  inverse-rolls every sub-daily mask when `time_shifts` is true. This is
  appropriate for a mask computed in the corrected clock frame. The
  `missing_values` mask is computed before relative clock correction, so
  exporting it through that same path would move its entries away from their
  observed timestamps. Use the input clock to determine whether to apply the
  inverse correction.
- **Proposed verification:** exercise recurrence off and explicitly enabled,
  verify that a recommendation cannot trigger a retry or alter corrected data,
  and check extra-column alignment and transformation/inverse-transformation
  consistency. Coordinate with SHIFT-01 and SD-03; support-index correctness
  remains distinct from consistent adoption of correction state.
  Carry a known nonzero correction through PV quantiles, Bundt plotting,
  dilation/undilation, and mask export; verify both coordinate alignment and
  preservation of the original observation mask.

#### DH-03 — Unit handling overrides explicit input and labels energy by magnitude [P2]

- **Status, 2026-11-11:** complete. See the
  [decision and completion record](#2026-11-11--dh-03-units-contract-approved).
- **Location:** `run_pipeline`, lines 432–434; `make_filled_data_matrix`, lines
  1127–1130; `plot_daily_energy`, approximately line 2057;
  `run_loss_factor_analysis` and `algorithms/loss_factor_analysis.py` reports.
- **Finding:** input declared as watts is relabeled kilowatts when the estimated
  capacity is at most 500, without numerical conversion. A 300 W signal can be
  reported as approximately 300 kW. Daily energy plotting chooses conversion by
  magnitude, while loss-factor output is labeled kWh even when the supplied energy
  is in Wh.
- **Owner decision, 2026-10-22:** remove magnitude-based unit inference entirely.
  Retain the existing `units="W"` default and honor the caller's selected units.
  Do not introduce an automatic-inference mode or relabel a signal based on its
  estimated capacity or energy magnitude.
- **Proposed correction:** carry declared units through capacity estimation,
  daily energy, plotting, and loss-factor reporting. Integration over hours maps
  W to Wh and kW to kWh; propagate that energy unit from the handler to LFA.
  Make the energy-unit contract explicit for direct LFA calls as well. Where a
  plot or report requests another supported display unit, convert numerical
  values from the recorded source unit and label the result consistently.
  Remove the 500-unit capacity heuristic and magnitude-triggered daily-energy
  conversion. Preserve stored scientific arrays when converting for display,
  and document the changed behavior for callers that relied on implicit
  relabeling.
- **Caller findings, 2026-11-11:** Dask collects the handler's `capacity`
  field, documented in kW, and merges LFA report fields keyed by `[kWh]`.
  Preserve or explicitly migrate these machine-readable fields. `plot_bundt`
  defaults to a kW label on the supplied power values, while LFA's waterfall
  uses a fixed Wh label. `plot_heatmap` has a separate, established explicit
  label override from DH-01. Coordinate report conversion with LFA-05, which
  owns removal of the unit-dependent near-zero fit cutoff.
- **Proposed verification:** supply the same physical signal in W and kW,
  including a small system, and compare capacity, energy, plots, and loss reports
  after conversion to common units. Cover omitted units using the W default,
  values on either side of the old magnitude thresholds, and explicit display
  conversions. Verify consistent energy units through the handler/LFA boundary
  and unchanged source arrays after reporting.

#### DH-04 — Replace automatic timezone correction with a midnight-production warning [P2; revised disposition]

- **Status, 2026-11-11:** complete. See the
  [decision and completion record](#2026-11-11--dh-04-advisory-contract-approved).
- **Locations:** `run_pipeline`, approximately lines 628–651; missing-value mask
  construction near line 435; extra-column processing near lines 659–679;
  `standardize_time_axis` in `time_axis_manipulation.py`, approximately lines
  137–192, and its caller around `data_handler.py:399–408`; pipeline reporting.
- **Finding:** the remaining-offset correction shifts the DataFrame along its
  chronological index but applies `np.roll(..., axis=0)` to each daily matrix.
  The latter wraps values within their original day instead of transferring
  them across midnight. The DataFrame path also applies `.fillna(0)` to missing
  values, while the previously constructed missing-observation mask is not
  shifted. Extra matrices subsequently generated from the DataFrame therefore
  need not align with the power matrices or their observation masks.
  Earlier preprocessing also infers an offset from average solar noon and
  shifts the index when its magnitude exceeds four hours. The final heuristic
  applies another offset when its magnitude exceeds one hour.
- **Owner direction, 2026-10-22:** replace automatic timezone correction with
  an advisory warning when significant power production near midnight suggests
  a substantial timezone misalignment. Apply this direction to both the initial
  preprocessing heuristic and the final pipeline heuristic. Do not shift
  timestamps or values to align inferred solar noon with clock noon.
- **Disposition and proposed correction:** supersede repair of the automatic
  offset transformation and the proposed choice between extending the date range
  and discarding boundary observations. Remove both automatic correction paths;
  retain a diagnostic for possible timezone problems based on meaningful
  midnight production. Specify and validate its near-midnight window, power
  threshold, and treatment of missing data during implementation; the existing
  solar-noon offset thresholds are not an adopted warning rule.
  The warning itself must leave timestamps, data, date range, and masks unchanged.
  Preserve ordinary timestamp standardization (TIME-01/TIME-02) and the separately
  requested relative clock-shift detection/correction (SD-01/SHIFT-01). Explicit
  utilities for caller-supplied timezone information are outside this retirement.
  Document retirement of `correct_tz`'s correction behavior and the former
  inferred-offset return/report fields in the migration guide. Expose the
  advisory result distinctly from an applied correction; it does not establish
  a particular timezone or offset.
- **Caller findings, 2026-11-11:** the previous `standardize_time_axis` export
  returned `(frame, inferred_offset)`, and the handler and profiler scripts
  passed `correct_tz`. Profiler partition inputs expose the option as a
  configuration field, and Dask consumes the handler report dictionary. The
  compatibility transition is recorded below. DH-02's observation-clock
  contract now applies without its interim timezone exception.
- **Grid follow-up:** TIME-01 specifies how the advisory will consume the
  accepted observation mask after one-use snapping is available. The completed
  DH-04 implementation uses its existing source-distance check until then.
- **Proposed verification:** shifted production profiles with and without
  meaningful midnight production, low-level noise, isolated anomalies, and
  missing midnight observations. Check warning behavior and unchanged timestamp,
  value, and mask alignment across all views, including extra columns and record
  boundaries. Verify that neither old correction path remains active and that
  the agreed relative clock-shift workflow is preserved. The initial heuristic
  was intended to avoid generation crossing midnight; evaluate downstream
  daytime extraction and daily analysis on such warned inputs rather than assume
  that a warning alone makes their results valid. This is separate from the
  candidate-state defect in DH-02 and timestamp snapping in TIME-01.

#### DH-05 — Bundt aggregation merges different calendar dates [P2, closed]

**Disposition, 2026-12-30.** Commit `34234c7` corrected
[`_prepare_bundt_data`](../solardatatools/plotting.py#L433). Previously the
helper also shifted nonleap March 1 onto February 28. It now excludes
February 29 and subtracts one from the day of year only after February in
leap years. Missing calendar bins remain missing. The
[public wrapper tests](../tests/solardatatools/test_data_handler_plotting.py)
check February 28, March 1 and December 31 in leap, nonleap and mixed records.

#### DH-06 — Bundt initialization fails on an unprocessed handler [P2, closed]

**Disposition, 2026-12-30.** Commit `34234c7` removed the implicit
preprocessing attempt from `DataHandler.plot_bundt`, implementing the
2026-10-22 decision. An absent or empty raw matrix or incomplete daily sunrise
and sunset estimates produce a prerequisite error directing the caller to
`run_pipeline`. Calendar aggregation also requires a date for each day.
An undated matrix can use `aggregate=False`.

The [plotting tests](../tests/solardatatools/test_data_handler_plotting.py)
cover fresh, partially prepared and usable handlers without starting a
pipeline from the plot. The [pipeline outcome tests](../tests/solardatatools/test_pipeline_outcomes.py)
confirm that an existing failed final daylight stage still results in a
recorded skip and a `None` return under DH-07.

#### DH-07 — Pipeline continuation loses numerical failure information [P2]

- **Status, 2026-11-13:** complete in
  `5c1808a0d1ed10c9ce90de1c4a861e79686585a5`. The final independent public-tool
  review reported no findings, including after the approved banner revision.
- **Locations at `4472044`:** `DataHandler.run_pipeline` and its private stages,
  lines 244–803; `report`, lines 805–929; `run_loss_factor_analysis`, lines
  954–1046; `detect_clear_sky`, lines 2201–2270; Dask per-key result collection
  in `sdt_dask/dask_tool/runner.py`, lines 85–175.
- **Finding:** the pipeline catches several stage failures and continues, but
  their outcomes are not consistently preserved in returned reports. A failed
  time-shift analysis sets `time_shifts=None`; `report()` converts this to
  `False`, losing the distinction from a successful no-shift result. The Dask
  wrapper primarily detects failure through exceptions and can leave its
  `run_pipeline error` field at `"No error"` after an internally handled stage
  failure. A completed call or `_ran_pipeline=True` does not establish that each
  requested analysis produced usable outputs.
- **Owner direction, 2026-11-11:** favor documented failures and continuation
  in pipeline applications, without requiring downstream users to configure
  special numerical-exception handling.
- **Proposed correction:** use the native failure-result contract in SD-01 and
  carry a small per-stage status record through `DataHandler` reports and Dask
  summaries. Preserve successful results and the explicitly agreed usable
  fallbacks. Continue stages whose required inputs are available; when a required
  upstream estimate is unavailable, record the dependent stage as skipped with
  its reason. Do not silently substitute a no-change finding, stale fit, or a
  different component model. Respect the configured dependencies: an optional
  input that was explicitly disabled does not become a required prerequisite.
  If time-shift correction has no usable fit, retain the pre-correction data and
  report correction failure; the remaining pipeline may use that data where its
  own prerequisites are satisfied. Keep numerical failure, a usable warned
  fallback, a successful negative finding, and an unrequested/skipped stage
  distinguishable. Reporting must retain available metrics even when another
  stage is unavailable. Record diagnostics independently of `verbose` printing.
- **Current-attempt lifetime, refactoring follow-up:** record each stage's
  outcome, reason, and elapsed time for the current attempt, while retaining
  arrays and analysis objects at their existing public locations. Establish the
  attempt before solver preflight or any early return: the current MOSEK check
  precedes attribute reset, so an early failure can expose a previous run's
  results even with `reset=True`. Settle `reset=False` explicitly, distinguishing
  reusable computation from results that belong to an earlier attempt. These
  outcome and reset changes belong to DH-07, separately from DH-08's extraction.
- **Approved contract, 2026-11-12:** publish a status, reason, and elapsed time
  for each independently failing pipeline analysis in the machine-readable
  handler and Dask reports. Distinguish success, usable warned fallback,
  failure, dependency skip, and unrequested work. Use `None` for unavailable
  findings and `False` for an assessed negative finding. Start a fresh result
  attempt before solver preflight with either reset setting. `reset=False`
  may reuse compatible computation, with previous fits and metrics excluded
  from the current attempt. The owner identified no workflow requiring a
  prior fit to be retained. Implement this contract under DH-07 after DH-09.
- **Reporting extraction, owner direction 2026-11-12:** coordinate separation
  of report construction and console formatting with this issue's outcome and
  partial-result changes. Retain `DataHandler.report` as the public wrapper;
  move supporting logic into ordinary functions in an internal reporting module,
  consuming explicit metrics and current-attempt outcomes. Keep state ownership
  and result lifetime in `DataHandler`. Console output and the machine-readable
  handler/Dask reports must use the same outcome interpretation, including
  unavailable findings and usable warned fallbacks. Perform this extraction
  with DH-07 so its reporting logic is changed once against the approved
  contract, separately from DH-08 and DH-09.
- **Concrete dependency gates, follow-up review:** the final daytime fit in
  `run_pipeline` (around line 653) is outside the earlier exception handlers;
  preserve partial reporting if it fails and skip consumers requiring its
  unavailable bounds. `run_loss_factor_analysis` must not dereference capacity
  labels when that option is disabled. `detect_clear_sky(loss_correction=True)`
  currently checks only object existence and reads positional factors; require
  a usable loss fit and named degradation/soiling factors in the appropriate
  coordinates. Check these gates through the public wrappers. Dask must retain
  partial metrics together with stage failures and applicability warnings;
  LFA-06 owns removal of its independent short-record gate.
- **Proposed verification:** inject stage-level numerical failures without live
  solver or cloud dependencies. Verify continuation of independent stages,
  explicit skipping of dependent stages, preservation of successful results,
  and partial reports with the failure reasons intact. Exercise time-shift
  failure with unchanged input data and no `False` substitution for its detection
  result. Verify that Dask records the partial outcome and continues other data
  keys without requiring a user-supplied exception handler. Include a successful
  run followed by a failed rerun, covering both an early preflight failure and
  an optional-stage failure, to exclude stale results from the reported outcome.
  Verify that extracted report construction and formatting preserve the same
  available metrics, statuses, and reasons across console, handler, and Dask
  outputs, including partial results and both reset settings.
- **Related:** SD-01/SD-06 define numerical failure results; SD-03/SD-04 define
  usable fallbacks; DH-02 owns correction-state consistency. This item does not
  authorize a new pipeline framework or execution of the proposed checks.

- **Approved decisions from the current-code review, 2026-11-12:**
  1. **Exception boundary.** Retain documented caller-facing input
     exceptions and capture their outcomes before re-raising. Record expected
     numerical failures and missing prerequisites in the attempt report.
     Adapt existing solvers and analysis classes at their current boundaries.
     Preserve any usable fallback with explicit provenance and integrate the
     native result contract when SD-01/SD-06 land.
  2. **Daylight and continuation.** The filling coverage check requires a
     provisional daylight mask even with `zero_night=False`. Keep
     that check, retain observation diagnostics and the raw heatmap, and skip
     analyses that require a usable filled matrix when preparation or filling
     cannot produce one. On final daylight failure, keep valid earlier results
     and align extra matrices on the accepted clock. Mark final bounds and
     daylight-dependent products unavailable, including extra-column quality
     scores. Provisional bounds have a different purpose and can be on a
     different clock. **Owner-approved fallback:** if clear-day selection
     fails and quality flags are usable, a requested clock fit may use its
     existing all-good-days selection. Preserve the clear-day failure in the
     report. Record a usable clock fit from that selection as a warned
     fallback, with the selection reason. If the fallback fit itself fails,
     record the clock fit failure.
  3. **Report compatibility.** Preserve metric keys and units and
     add a `stage outcomes` mapping to the handler report. Carry that mapping
     into the per-key Dask result and serialize it as JSON in CSV. Keep the
     legacy Dask error fields as summaries derived from the same outcomes.
     Return partial metrics even when some requested work fails, including
     when `run_pipeline` raises after publishing an attempt. Preserve the
     pre-run `report()` behavior and keep `verbose=False` quiet.
  4. **Optional downstream analyses.** Skip loss analysis when
     requested capacity labels are unavailable, and permit it with no labels
     when `use_capacity_change_labels=False`. With `loss_correction=True`,
     require a usable current loss fit with named, aligned degradation and
     soiling factors. Use a small named accessor at the current loss-model
     boundary pending LFA-06. Record the missing dependency and stop that
     analysis when the factors are unavailable. Retain the existing Dask
     duration gate until LFA-06, with the gate's reason visible in the report.
  5. **Rerun inputs and results.** Preserve source observations and
     explicit input preprocessing such as DST correction. Rebuild derived
     results for either reset setting. For raw-matrix construction, keep the
     supplied data as the source for each attempt so a previous range filter
     cannot affect a later run. Add no new reuse mechanism in this checkpoint.

#### DH-08 — Extract explicit pipeline stages while preserving established behavior [design proposal]

- **Status, 2026-11-12:** complete. The owner accepted and committed the
  independently reviewed extraction in `42dbfc020e65a3d3664dc6f927c81849b1d43724`.
  DH-09 is next in the pipeline sequence.
- **Locations:** `DataHandler.run_pipeline`, beginning at line 221 on
  `c4ce08e`, and its preparation, filling, scoring, clock-correction, and
  extra-column helpers in `data_handler.py`.
- **Rationale:** the method spans roughly 490 lines on that revision, including
  its signature and docstring. Analysis order is interleaved with solver setup,
  progress reporting, exception handling, and writes to shared state. Extract a
  short, explicit sequence of ordinary private methods, retaining `DataHandler`
  as the public interface. This is a maintainability proposal, not a new
  numerical model or a generic pipeline framework.
- **Proposed stage boundaries:**

  | Stage | Responsibility |
  | --- | --- |
  | Prepare observations | Select the power column, standardize and embed timestamps, apply value bounds, establish the day axis and observation mask, compute `capacity_estimate` from observations, and run DH-04's advisory before filling. Consume the shared grid established by TIME-01/02. |
  | Estimate provisional daylight and fill | Estimate daylight from observations, use it for requested nighttime filling, integrate daily energy, and assess whether the filled data are usable. |
  | Score days and run daily analyses | Preserve quality scoring, flagging, clear-day detection, clipping, dataset summary scoring, and capacity-change clustering in their established order, with their individual calls and prerequisites visible. |
  | Apply clock correction and refresh daylight | Keep DH-02's accepted correction and metadata together. Refresh daylight on the resulting clock, preserving the threshold selected by the provisional fit. |
  | Align extra columns | Embed extra columns on the shared grid and apply the accepted clock correction. Keep matrix availability distinct from quality scoring, which requires the final daylight mask. |

- **Behavior-preserving boundary:** retain the public signature and return
  value, option forwarding, stage order, public result locations, clock and unit
  conventions, and the behavior established by preceding fixes. In particular,
  the clock fit selects days using earlier quality and clear-day results; do
  not move it earlier or automatically rescore those quantities afterward.
  Preserve individual exception boundaries inside grouped stages rather than
  introducing one catch around all daily analyses. DH-07 owns intentional
  changes to failure propagation, dependency gates, partial results, extra-column
  availability after daylight failure, and reset semantics.
- **Separate clock-alignment correction:** PROF-03 tracks how the sub-daily
  clipping mask follows the clock of the data used for orientation. The fit
  may have used the pre-correction matrix or an already corrected matrix.
  Preserve the fitted classification and the DH-02 correction during
  extraction. The coordinate correction requires a separate implementation
  and nonzero-shift regression.
- **Explicit implementation sequence:** complete DH-04, then TIME-01/TIME-02,
  then DH-08's mechanical extraction, then DH-09's separate plotting extraction,
  then DH-07's behavioral changes with reporting extraction. This gives
  preparation a settled grid contract before extraction, including the
  advisory's use of accepted observations. Specify DH-07's stage outcomes and
  reset contract before DH-08 and implement those changes in a subsequent diff.
  DH-08 need not wait for the native decomposition rewrite; DH-07's integration
  must respect the result contracts owned by SD-01/SD-06. DH-05/DH-06 closed
  separately in `34234c7`. Document placement beside DH-07 reflects code
  location, not implementation order.
- **Proposed verification:** retain the clock-frame and units regressions and
  DH-04's raw heatmap regression after the wrapped-record daylight exit.
  Add a small deterministic orchestration check using stage substitutes to
  verify call order, forwarded options, and representative public outputs.
  Cover correction enabled and disabled and preservation of the provisional
  daylight threshold during refresh. Inject one caught optional-stage failure,
  such as a clipping failure, and compare the subsequent calls, diagnostics,
  and available public results with the accepted post-DH-04/TIME baseline.
  This check preserves the existing exception boundary and continuation path.
  DH-07 owns tests for intentionally changed failure and reset behavior, and
  PROF-03 owns the separate clipping-mask alignment regression.
- **Authorization:** addition of this proposal and sequencing note is a plan
  edit only. Implementation and its verification require issue-specific
  direction under the procedure above.

#### DH-09 — Extract plotting support while retaining the public handler methods [design proposal]

- **Status and sequence, 2026-11-12:** complete. The owner accepted and
  committed the independently reviewed changes in
  `447204446bd3b67a9f39f01b129c59a1e1a1afa8`. DH-07 follows with reporting
  extraction and the approved outcome and reset changes.
- **Locations:** `DataHandler.plot_*` in `solardatatools/data_handler.py`,
  `solardatatools/plotting.py`, and a private plotting module if needed to keep
  handler-specific support separate from the existing public plotting API.
- **Rationale:** the inspected handler contains 15 plotting methods totaling
  891 lines including docstrings, within a 2,754-line module. Rendering is a
  substantial separate responsibility. Extraction should clarify dependencies
  and permit focused plotting tests; it makes no solver-performance claim.
- **Proposed correction:** retain thin public `DataHandler.plot_*` methods
  that select the relevant observations or fitted results, resolve masks,
  dates, units, and existing prerequisites, and delegate plot construction.
  Use ordinary plotting functions with explicit arrays and metadata. Reuse
  existing plotting functions and algorithm-owned plots where appropriate.
  Avoid a mixin hierarchy or helpers that require the entire mutable handler
  merely to relocate existing code. Keep pipeline sequencing, initialization,
  and ownership of analysis state in `DataHandler`.
- **Behavior-preserving boundary:** retain public method signatures, return
  conventions, defaults, and established plot content. Preserve the selected
  observation/corrected clock, date axes, masks, units, and source-array
  immutability. Keep existing public plotting entry points available; internal
  extraction does not require a new public API. DH-05/DH-06 covered the separate
  Bundt calendar and prerequisite corrections, and PROF-03 owns clipping
  mask alignment. Do not fold those behavioral changes into this extraction.
  Moving the small score/flag/signal/mask container classes is outside this item.
- **Owner-approved display correction, 2026-11-12:** the seasonal density
  plot uses the thresholds recorded by quality flagging. If those thresholds
  are unset, it uses the existing 0.6 and 1.05 defaults. This changes the
  displayed bands for custom thresholds and preserves fitting and classification.
- **Proposed verification:** exercise public handler methods and the extracted
  rendering functions with representative prepared inputs under `Agg`. Cover
  raw, filled, and extra-matrix heatmaps, daily energy and its units, an
  algorithm-result plot, and Bundt rendering with satisfied prerequisites.
  Check returned figures, plotted values, dates, mask/flag selection, option
  forwarding, and unchanged source arrays. Retain existing clock, unit, and
  raw-heatmap-after-early-exit regressions. Use semantic plot assertions and
  focused headless rendering checks without requiring pixel-identical output.
- **Authorization:** continue with the behavior-preserving plotting extraction
  and its focused verification. The approved sequence places DH-07 afterward.

#### DH-10 — Report whether explicit DST correction changed the input [API enhancement]

- **Status and scope, 2026-11-18:** complete in `6f266cc` within cleanup PR #237,
  following [discussion #216](https://github.com/NatLabRockies/solar-data-tools/discussions/216).
  This bounded item covers `DataHandler.fix_dst()` only; it is not one of the
  deferred post-cleanup follow-ups above.
- **Location:** `solardatatools/data_handler.py`, `DataHandler.fix_dst`.
- **Previous behavior:** every successful call returned `None`, both
  when timestamps or rows change and when the operation leaves data unchanged.
  The private already-run flag records execution, not whether data changed.
  Bounded checks confirmed unchanged winter-only input, shifted summer input,
  removal of ambiguous/nonexistent transition rows, and unchanged repeat calls.
- **Contract:** return a Python `bool` indicating whether this call
  changed the stored input data. For the existing correction, determine that
  from the original and corrected timestamp indexes, including removed rows.
  Return `True` for shifted timestamps or removed rows and `False` for an
  unchanged first call or an already-performed no-op. A successful winter-only
  call still sets the already-run guard even when it returns `False`.
- **Behavior boundary:** preserve the existing timezone assumptions, timestamp
  conversion, transition-row handling, repeat-call guard/message, and exception
  behavior. A failure must not be reported as `False`. This item does not change
  correction algorithms, derived-state invalidation, or pipeline sequencing.
  DH-07's preservation of explicit DST preprocessing across reruns remains in
  force. Update the method documentation and user guide to explain that the
  result describes a change on this call, not detection of a DST problem.
- **Compatibility and exclusions:** existing callers that ignore the return
  value continue to work; callers testing for `None` will see the documented
  return-value change. Do not change `auto_fix_time_shifts()` or
  `fix_daylight_savings_with_known_tz()` here. The former's nonzero-correction
  flag differs from a per-call mutation result, and the latter already returns
  a DataFrame in its default mode. Other correction methods require separately
  agreed return contracts.
- **Verification cases:** assert Boolean type and values for winter-only,
  summer, spring-gap, fall-overlap, and repeated-call inputs; verify corrected
  timestamps, retained values, and removed rows against existing behavior.
  Include failure propagation without setting the successful-run guard and
  retain the existing pipeline-rerun regression. No numerical solves are needed
  for the focused return-value cases.
- **Authorization:** the owner opened DH-10 on November 18. The implementation
  and local verification are recorded in Section 9.

### `solardatatools/time_axis_manipulation.py`

#### Shared grid contract for TIME-01 and TIME-02

**Status:** TIME-01 and TIME-02 are complete. The owner approved the contract
on 2026-11-11 and accepted and committed the reviewed implementation on
2026-11-12 in `e0a365d21ee0fbb8d118a19f8c4cada22d38b72d`. The shared grid is
the baseline for DH-08's preparation stage.

**Cadence and clock**

- Store the nominal cadence $\Delta$ as one exact fixed duration at timestamp
  precision. Require $\Delta>0$ and $m=24\text{ hours}/\Delta$ to be an
  integer. Grid row $i$ is at local midnight plus $i\Delta$ for
  $i=0,\ldots,m-1$. Reject a calendar-dependent or non-tiling interval with an
  actionable error. Preserve `DataHandler.data_sampling` and the report's
  `sampling` in minutes, including fractional minutes. Use the exact duration
  and row count to construct coordinates.
- **Cadence precedence:** an explicit keyword-only
  `sampling_interval` in `standardize_time_axis`, `run_pipeline`, and
  `make_2d`, then fixed frequency metadata, then inference from the available
  timestamps. Accept fixed duration values such as `"500ms"` and `"90s"`.
  An explicit cadence sets the requested grid. Rows that cannot be placed on
  that grid follow the snapping or embedding rules of the entry point.
- **Inference policy:** use sorted, distinct, valid timestamps to
  identify a clear one-step spacing, allowing missing scans to produce larger
  gaps. For jittered records, require one dominant cluster of ordinary gaps
  and a uniquely supported exact cadence near that cluster. Test alignment to
  the midnight grid independently of the snapping tolerance. Half-interval
  snapping alone admits every timestamp on an unbounded grid and supplies no
  evidence for cadence. The initial inference uses a 2% one-step gap band,
  at least three gaps in that band and a strict majority of all positive gaps.
  Jittered candidates must have a median midnight-grid displacement no larger
  than one quarter of the cadence. Three consecutive nonnominal gaps within
  a range of 4% of their shortest gap indicate a possible alternate rate. If the evidence is
  sparse, ambiguous, or supports sustained competing spacings, ask for an
  explicit interval or for the caller to split the record. Regular omissions
  can look like a different scan rate, so inference does not recover an
  unobserved acquisition schedule.
- **Timezone input policy:** use local standard wall-clock time.
  Preserve wall-clock labels for naive and fixed-offset inputs. Require
  callers to resolve a known offset transition before processing an aware
  index that crosses it. Validate before dropping timezone metadata. Naive
  timestamps can contain undetectable clock conventions. The DH-04 advisory
  remains advisory and explicit timezone utilities remain available.

**Snapping and calendar extent**

- Snap each valid source row to its nearest arithmetic grid point once, using
  a nonnegative physical `snap_tolerance` with default $\Delta/2$. Accept
  equality at the configured limit. A halfway tie goes to the
  earlier grid point. For rows competing for one point, retain the closest
  whole row, using original source order for equal distances, including exact
  duplicate timestamps. Assign all columns from that row, even when one
  column is missing. Keep rejected rows available on the source table. Unmatched
  grid points are missing. Sorting for grid construction preserves the original
  row identity used for tie-breaking and export.
- **Extent:** standardize to complete calendar days covering the valid
  source timestamps and any accepted snapped targets. An accepted snap to
  midnight just after the final source date extends the grid by one calendar
  day. A source row gets only its nearest candidate. Absent and padded slots
  have no source-row assignment. Count missing timestamps among rejected rows.
  Surface unparseable timestamps or a record with no accepted observations as
  input errors.
- `make_2d` embeds already aligned timestamps. For a known cadence it can
  represent omitted aligned slots as NaN and pad partial calendar days. It
  rejects off-grid or duplicate rows and directs callers to
  `standardize_time_axis` for snapping. Retain the existing return forms and
  explicit `trim_start` and `trim_end` options. For compatibility,
  preserve the current removal of fully missing leading and trailing days for
  the selected column, and preserve interior empty days. Apply that day
  selection once and use its exact grid slice everywhere downstream. If
  trimming removes all days, return a matrix of shape $(m,0)$ with a matching
  empty day axis when requested. The pipeline must detect the empty selection
  before fitting.

**Provenance, consumers, and public compatibility**

- Keep a grid-to-source-row mapping independent of each column's missingness.
  A row may win a snap while its power value is missing. Compute the power
  missingness mask from the aligned raw matrix after range filtering. The
  midnight advisory uses finite values from accepted rows on that same grid,
  including accepted tolerance boundary snaps. Missing slots, rejected rows,
  and padding contribute no coverage. The later DH-02 permutation acts on the
  aligned matrix and its masks, with the observation grid and its source
  mapping retained.
- Use the selected grid for the power and extra-column matrices, mask export,
  sub-daily plot timestamps, daylight masks, solar-noon calculations, and
  profiler coordinates. Each matrix has exactly $m$ rows and one column per
  returned date. Sub-daily mask export reverses the applied DH-02 permutation
  only for corrected-clock masks, then attaches by winning source-row identity.
  Rows outside the selected range, rejected rows, and losing duplicates remain
  unlabeled in the source table. They do not receive another row's flag.
- **Public diagnostics:** preserve the default `(frame, 0)` result
  of `standardize_time_axis`. An opt-in `return_diagnostics=True` adds a third
  result with resolved cadence, rejection counts and reasons, and collision
  records identifying winning and discarded source rows and target timestamps.
  `DataHandler` retains diagnostics for each preparation attempt, independently
  of `verbose`. Add `timestamp rejection count` and `timestamp collision count`
  to the machine-readable report. Rejections count all unassigned input rows,
  including collision losers. Collisions count grid slots with competing rows.
  Both are counted before analysis-day selection. A verbose summary can show
  the counts without dumping all records.

**Verification before DH-08**

- Use a fractional-second case with a partial calendar day, an omitted scan,
  and a midnight collision. Verify source-row selection, exact matrix positions,
  shared extra-column alignment, inverse mask export, profiler row coordinates,
  and advisory coverage. Exercise an exact half-interval tie, a stricter override,
  and the final-midnight extent choice with explicit expected timestamps.
  Use deterministic stage substitutes where the check concerns coordinates.
- Use small separate fixtures for regular 5-second, 15-second, and 90-second
  data, jitter with missing scans, sustained competing spacings, and unsupported
  cadence or alignment. Compare direct `make_2d` padding and trimming and
  preserve ordinary integer-minute behavior. Use these checks and the existing
  clock-frame and raw heatmap regressions to establish the extraction baseline.

**Implementation and verification**

- Timestamp standardization now retains one winning source row per slot and
  reports the resolved duration and rejected rows. The handler uses the exact
  grid for observation and extra matrices, mask export and sub-daily plots.
  Daylight, solar-noon, and profiler coordinates use the shared row count.
- Against `2b915ca`, a five-minute omitted scan inherited a neighboring value,
  five-second standardization raised a zero-interval error, and a 24-hour
  record beginning at 06:00 returned one matrix column with two date labels.
- The focused run passed 38 tests in `sdt-dev` (Python 3.13.11,
  `MPLBACKEND=Agg`), including 13 new grid cases and existing handler,
  advisory, clock, units, profiler, quantile, and time-shift tests. The
  fractional-second cases verified source-row alignment using deterministic
  stage substitutes. The existing profiler fixture emitted a SciPy small-sample
  warning. Ruff and `git diff --check` passed.

#### TIME-01 — Timestamp snapping fills absent observations [P2]

- **Location:** `standardize_time_axis`, approximately lines 244–250.
- **Finding:** nearest-neighbor reindexing with `limit=1` and no temporal tolerance
  copies a neighboring value into an isolated omitted scan. The downstream
  missing-value mask then treats that value as observed, affecting quality scores
  and fits using the raw matrix.
- **Owner decision, 2026-10-22:** when distinct observations map to the same
  regular-grid timestamp, retain the observation closest in time and report the
  collision. Do not average the colliding observations. Preserve the selected
  source row consistently across columns, and report which observations were
  retained or discarded.
- **Tolerance decision, 2026-11-11:** use $\Delta/2$ as the default maximum
  timestamp displacement, where $\Delta$ is the nominal sampling interval, and
  allow a caller override. Express the tolerance in physical time and use the
  same $\Delta$ as grid construction (TIME-02). Validate the rule with timestamp
  jitter and different acquisition cadences before adoption.
- **Proposed correction:** distinguish timestamp snapping from imputation. Map
  each source observation to its nearest grid timestamp when its displacement
  is within the configured tolerance, including equality at the limit, and to
  at most one grid timestamp. Validate the supplied tolerance and report
  observations excluded by it. Resolve competing observations at a grid timestamp with the
  agreed closest-observation rule. These are separate requirements: collision
  resolution alone does not prevent reuse of one observation at several grid
  entries. Do not move a discarded collision candidate into a neighboring empty
  bin. Preserve unmatched grid entries as missing and retain the observation
  mask. For a source timestamp exactly midway between two grid timestamps, use
  the earlier grid timestamp as the proposed deterministic tie-breaker. For
  equally close observations competing for one grid timestamp, use source order
  as the proposed tie-breaker, consistent with the current first-occurrence
  treatment of exact duplicate timestamps. A tolerance override does not relax
  the one-use or collision rules. Document the tolerance and assess
  compatibility with existing irregular-timestamp inputs during implementation.
- **Midnight advisory integration:** use the shared grid's accepted observation
  mask and finite values after range filtering, before filling and relative
  clock correction. An accepted snap counts at its assigned grid timestamp,
  including a match at the tolerance limit. A caller override changes which
  snaps are accepted, and the advisory uses that same selection without a
  second distance check. Exclude unmatched bins, discarded collision rows,
  and partial-day padding. TIME-02 supplies the exact cadence and within-day
  coordinates for the existing DH-04 windows and coverage thresholds.
- **Proposed verification:** an exact grid with one omitted interior sample;
  bounded timestamp jitter; collisions with different distances and tied
  distances; leading/trailing gaps. Cover displacements below, at, and above an
  overridden tolerance, exact half-interval ties, and different physical sampling
  intervals, including sub-minute and nonintegral-minute cadences. Verify
  closest-row selection, collision
  reporting, deterministic ties, and that no source observation fills more than
  one grid entry. Check unmatched bins and the observation mask. Through
  `run_pipeline`, verify advisory coverage for an accepted exact half-interval
  tie near midnight and the same source observation rejected under a stricter
  override. Verify that padding and discarded collisions add no coverage.

#### TIME-02 — Sampling intervals are rounded or truncated inconsistently [P2]

- **Public issue follow-up, 2026-11-16:** the integer-minute sunrise/sunset
  conversion and ten-second cadence rounding reported in
  [issue #235](https://github.com/NatLabRockies/solar-data-tools/issues/235)
  are addressed by the completed TIME-01/TIME-02 work on
  [PR #237](https://github.com/NatLabRockies/solar-data-tools/pull/237).
  These are branch changes, not a claim about a released package. Exact grid
  handling does not establish the validity of every quality screen at that
  cadence; QUALITY-02 tracks the remaining linearity-screening concern.
- **Locations:** `standardize_time_axis`, approximately lines 195–203;
  `data_handler.py`, `make_data_matrix`, lines 1104–1107;
  `matrix_embedding.py`, exported `make_2d`, lines 39–46;
  `algorithms/sunrise_sunset_estimation.py`, lines 78–84 and 299–305.
- **Finding:** ten-second rounding maps a five-second interval to zero and a
  fifteen-second interval to twenty seconds. Integer-minute conversion in sunrise
  estimation maps thirty-second sampling to a zero step and ninety-second sampling
  to a grid with the wrong number of rows. `DataHandler` also truncates
  nonintegral-minute intervals. Use of `.seconds` loses the day component of an
  elapsed duration. `make_2d` also uses `.seconds`; its fallback truncates elapsed
  seconds, and both paths truncate the inferred number of samples per day.
- **Proposed correction:** retain a single physical interval $\Delta$, use total
  elapsed seconds, and construct within-day coordinates as
  $24\operatorname{arange}(m)/m$ for an $m$-row daily matrix. Define and explicitly
  validate unsupported grids rather than changing their cadence silently. For
  `make_2d`, validate the regular grid and integral samples-per-day requirement
  before reshaping; do not infer a different cadence by integer truncation.
- **Additional caller findings, 2026-11-11:** extra-column embedding in
  `DataHandler.run_pipeline` converts the interval to integer seconds, making
  a 0.5-second cadence `0s`. Mask export in `augment_data_frame` reconstructs
  its own minute-based index, and profiler hour-angle coordinates are generated
  separately from `data_sampling`. Propagate the exact interval and aligned
  grid through all three paths; validate row agreement rather than inferring
  it from independently rounded periods.
- **Incomplete-day finding:** direct `make_2d` reshapes
  contiguous values but obtains its day axis by calendar resampling. A regular
  24-hour record beginning at 06:00 can produce one matrix column and two dates.
- **Incomplete-day decision, 2026-11-11:** by default, pad missing time slots
  in the first and last calendar days with NaN. Preserve observations in their
  actual time-of-day rows and return one matching date per matrix column.
  Retain explicit trimming options; do not discard a partial day merely to
  make the array reshape succeed. Validate the supported cadence and grid
  alignment before embedding; padding does not authorize resampling or moving
  observations to different timestamps. It supplies missing entries, not
  zero-valued production or model-imputed observations.
- **Proposed verification:** sub-minute, nonintegral-minute, and ordinary
  five/fifteen-minute data; agreement among timestamps, matrix rows, daytime masks,
  and reported sampling. Include direct `make_2d` calls, fractional-second
  intervals, and rejection of unsupported grids. Preserve the distinction
  between daily model periods and sub-daily acquisition cadence.
  Exercise extra columns, mask export, and profiler angle coordinates on the
  same fractional-second grid. Include direct partial-day calls and verify
  values, missingness, time-of-day rows, and returned dates under both default
  padding and explicit trimming. A supported 24-hour record beginning at 06:00
  must span two dated columns, with NaN before its first sample and after its
  last sample, while retaining every observation in its proper row. Verify
  the midnight advisory's window sizes and coverage on the same exact grid.

### `solardatatools/matrix_embedding.py`

The exported `make_2d` cadence and reshape contract is tracked in TIME-02 with
the other physical-time conversions; no duplicate correction is intended here.

### `solardatatools/data_quality.py`

#### QUALITY-01 — The default dataset score is not the documented passing fraction [P2]

- **Status, 2026-11-24:** complete on `cleanup` in `856dbb9`. The revised
  checkpoint recorded 171 tests passed and two skipped. See Section 9.
- **Location:** `dataset_quality_score` and `make_density_scores`.
- **Finding:** with `good_days=None` and the default `use_advanced=True`, the
  previous function averaged continuous density-to-baseline ratios, which can
  exceed one. Its docstring specified the fraction of days passing the
  missing-data test.
- **Owner decision, 2026-10-22:** use the documented fraction of days passing
  the density check. `make_density_scores` provides continuous daily ratios.
- **Owner decision, 2026-11-24:** count unavailable days as failures and
  include them in the total number of days. Raise an error for an empty
  matrix or an advanced score without eligible baseline days or a usable fit.
  Use CLARABEL for both `dataset_quality_score` and `make_density_scores`
  when no solver is supplied. Both use the existing Fourier density model.
- **Implementation:** for $N>0$ days and Boolean pass indicators $g_t$,
  return $N^{-1}\sum_{t=1}^N g_t$ in all three call paths. The default check
  uses the existing strict density bounds of 0.6 and 1.05. In this mode,
  `threshold=0.2` selects the days used to fit the baseline. The simple mode
  applies `threshold` directly to each day's density. A supplied `good_days`
  argument must be a one-dimensional Boolean mask with one entry per day.
  Masked decisions count as failures. Both density paths use finite power
  observations for capacity and density calculations. The two advanced
  entry points share a baseline fit that excludes days with no finite readings.
  `DataHandler.score_data_set` averages `no_errors` flags, which combine
  density and linearity.
- **Verification:** analytical tests exercise both strict bounds,
  out-of-range ratios, unavailable days, simple thresholds, mask validation,
  and fit failures. A synthetic case exercises the default baseline fit
  through both density entry points.

#### QUALITY-02 — Linearity screening rejects one-second data [P2]

- **Status, 2026-11-24:** complete on `cleanup` in `8bdae17` after independent
  review. The review recorded 152 tests passed and two skipped. All 98 Oahu
  day-and-cadence scores passed the default linearity cutoff. The reporter's
  case remains open. See Section 9 for the diagnosis, data, and verification.
- **Public report:** [issue #235](https://github.com/NatLabRockies/solar-data-tools/issues/235)
  describes widespread linearity flags on one-second data after the reporter
  bypassed cadence rounding. TIME-02 covers the time-axis failures in the same
  report. The issue gives neither the input data nor a full pipeline call.
- **Scoring input:** keep using the filled power matrix, including samples
  inserted by SDT interpolation.
- **Selected rule (owner decision, 2026-11-20):** retain the nonzero-slope
  straight-ramp scorer. A ramp needs two anchors at least 30 seconds apart
  and at least two interior samples. Mark the eligible interior samples and
  score their combined share of estimated daylight, counting each slot
  once. Equal-anchor interpolation produces a flat fill and receives no
  flags from this check. A gap that crosses the 0.5%-of-capacity gate can
  be flagged over only part of its length.
- **Test budget (owner decision, 2026-11-20).** Use two seven-day windows at one-second cadence, or 1,209,600 grid slots in total. Use the existing July 25–31, 2010 Oahu AP3 window for diagnosis. Reserve the second week to check the explanation and any proposed scoring change.
- **Choice of second week.** Prefer a week from the reporter’s logger if available. Otherwise, choose a nonoverlapping Oahu AP3 week with a different mix of clear and variable days. Record the source and dates before changing the scoring rule. Examine its linearity results only after formulating the explanation or candidate fix on the first week.
- **Second week:** January 15–21, 2011 HST, Oahu AP3. Selected using nearby
  one-minute irradiance variability and added to the notebook after the
  July straight-ramp trials.
- **Oahu cadence checks (owner decision, 2026-11-20):** average the observed
  AP3 readings in W/m² over nonoverlapping intervals aligned to midnight.
  Use 1, 5, 10, 30, 60, 120, and 300 seconds. Run `DataHandler.run_pipeline`
  separately at each cadence, with its own capacity estimate, filling, density
  fit, linearity scores, and day flags. For each cadence, report the modal
  change, exact repeats, nonzero changes rounded to zero, and the elapsed
  lengths of consecutive modal pairs alongside the day flags. Check the
  response to a known daylight gap that SDT fills in a copy of a day.
  Review the results before selecting a change to the scoring rule.
- **Stopping rule.** Stop after two weeks if the second week supports the explanation from the first and the detector still identifies deliberate interpolation in the known-gap check. Expand the study only to answer a specific unresolved question. Multi-year runtime is a separate performance question.

#### QUALITY-03 — Equivalent power units can change historical linearity scores and flags [P2]

- **Status, 2026-11-24:** complete on `cleanup` in `856dbb9`. The API
  docstring and user guide document the unit dependence of the historical
  three-argument modal scorer, retained for reproducibility. They direct
  callers to the straight-ramp scorer with `sampling_interval` and
  `daylight_mask`.
- **Finding:** the modal scorer rounds adjacent differences to four decimal
  places in the input units. A step of `0.0001` in kW corresponds to `0.1` W,
  so unit conversion can change which differences count as repeats. On the
  same filled Oahu trace, W/m² and kW/m² gave different scores and differed at
  431 sample labels. See the paired baseline in Section 9.
- **Verification:** the production straight-ramp scorer gave identical
  one-second scores and masks in W/m² and kW/m² in both Oahu weeks. The
  focused regression suite checks equivalent W and kW inputs and preserves
  a fixture for the historical call. The compatibility disposition requires
  no further Oahu study.

### `solardatatools/sensor_identification.py`

#### SENSOR-01 — Temporal validation receives time-of-day-major ordering [P2]

- **Status, 2026-11-24:** complete on `cleanup` in `723debd` after
  independent review. See Section 9.
- **Location:** `SensorIdentification.__init__` and `SensorIdentification.identify`.
- **Finding:** two-dimensional Boolean indexing traversed the daily matrix
  in row-major order. All dates at one time of day preceded the next time
  of day, so `TimeSeriesSplit` could train on observations later than its
  validation observations.
- **Owner decision, 2026-11-24:** retain sample-level splits in timestamp
  order, including fold boundaries within a day. Include the sensor
  constructor's `np.alltrue` replacement from PKG-01 as a prerequisite.
- **Implementation:** flatten the common mask, response, and each sensor
  matrix with `order="F"` before indexing. The constructor uses `np.all`.
- **Verification:** a synthetic regression recovers timestamps with missing
  sensor readings and verifies strict chronology in all 12 folds:
  $\max t_{\mathrm{train}} < \min t_{\mathrm{validation}}$. It also checks
  the common retained observations, an intra-day boundary, and aligned
  regression inputs. See Section 9.

#### SENSOR-02 — Unavailable subsets and failed folds break sensor identification [P2]

- **Status, 2026-11-24:** complete on `cleanup` in `f3c3c45` after
  independent review. See Section 9.
- **Location:** `SensorIdentification.identify`.
- **Finding:** empty or undersized `no_errors`, `clear`, and `cloudy`
  subsets failed when the split iterator advanced. A failed fit appended
  scalar `np.inf` to the residual array list, which caused concatenation to fail.
- **Owner decision, 2026-10-22:** return rankings for usable subsets when another
  subset has insufficient data, and explicitly flag incomplete coverage.
  An unavailable clear or cloudy comparison does not invalidate the other
  successfully evaluated subset results.
- **Owner decision, 2026-11-24:** keep the planned validation folds and their
  held-out observations fixed for each subset. A sensor must complete every
  planned fold to qualify for that subset's ranking. Record failed folds
  and their reasons. Select a sole eligible sensor and flag incomplete
  coverage when another candidate is excluded. If no sensor qualifies, mark
  the subset unavailable. Set `consistent_answer` to `True` only when
  coverage is complete and all three selections agree. Use `False` for
  disagreement among available selections and `None` for incomplete coverage
  without observed disagreement.
- **Implementation:** refresh the candidate list and common observation mask
  on each call. Check split feasibility before fitting and generate one
  chronological fold schedule per usable subset. `results_table` retains its
  column names and contains scores for eligible sensor/subset pairs.
  `validation_coverage` reports subset availability, planned and completed
  coverage, and failure reasons. `coverage_complete` summarizes coverage
  across all subsets and candidates. `chosen_sensor` is a single key for
  complete agreement, a mapping of available subset selections otherwise,
  or `None` when no subset has a selection. The user guide documents
  the result attributes and migration behavior.
- **Verification:** synthetic regressions cover all-clear and all-cloudy
  records, too few common observations, failures in fitting and prediction,
  nonfinite predictions, sole eligibility, agreement and disagreement with
  incomplete coverage, and reruns after a sensor is added or no subset remains
  usable. The SENSOR-01 regression checks exact chronological partitions at
  the estimator calls.

## 2. Signal-decomposition implementations and dispatch

### Owner direction and mathematical decisions

**Direction recorded on 2026-10-21:** retire the OSD path and implement simple
signal decompositions natively in this project with CVXPY, allowing any
appropriate solver, including CLARABEL and MOSEK. The focus is code
simplification, correct factoring, IRL1, Tier-3 parameter selection, and efficient
re-solves. This direction supersedes proposals to repair or restore OSD/QSS
features. It does not authorize implementation of the proposals below.

**Solver decision, 2026-11-11:** use CLARABEL with its default settings as the
default across native decomposition entry points. Provide pass-through to CVXPY
for another appropriate solver and for solver-specific settings; preserve these
choices through the calling pipeline and repeated solves (SD-01/SD-06).

**Caller migration, follow-up review:** explicitly replace the competing
`DataHandler.run_pipeline` options `solver` and `solver_convex` with the agreed
solver/options pass-through contract. Its current MOSEK probe returns on failure
before resetting prior results; retire that probe and solver-dependent model
dispatch. Start each requested run with explicit current-run status, route
expected solve failures through DH-07, and prevent prior estimates from being
reported as results of a failed new run. The profiler's separate threshold
solve is covered in PROF-02. Verify public callers as well as low-level builders.

Solver selection should affect numerical solution of an agreed problem, rather
than select a different estimator. Simply routing every solver to the existing
`_cvx_*` functions would change the current default models and preserve defects.
Before implementation, specify each model's residual loss, component roles,
feasible sets, penalty normalization, physical time scale, and extraction rule.

The proposed common convention is

$$
y_t=x_t^{\mathrm{residual}}+\sum_{k=1}^K x_t^{(k)},\qquad t\in\mathcal{K},
$$

where the known set $\mathcal{K}$ contains the indices of the finite
observations admitted by the caller's mask.
**Owner clarification, 2026-11-11:** all components, including the residual, are
defined on the entire model index: $x^{(k)}\in\mathbf{R}^T$ for every component.
The mask restricts the consistency equality, not the domain of the component
signals. For the predefined residual costs used here, the residual entries
outside $\mathcal{K}$ minimize their separable cost at zero, so
$x_t^{\mathrm{residual}}=0$ for $t\notin\mathcal{K}$. This is part of the model
construction, not a choice to replace solved residual entries with missing
values. Return the full-grid components and retain the known-set mask
separately. The structural reconstruction
$\widehat y_t=\sum_{k=1}^K x_t^{(k)}$ is defined throughout the grid; outside
$\mathcal{K}$ it also equals the sum of all components and supplies the imputed
signal. Raw missing observations remain missing in the input record.
Downstream code should access components by role. **Owner decision, 2026-10-21:**
use a Fourier basis with physical annual period $P=365.2425$ days as the common
default for smooth annual components, with explicit model-specific exceptions.
Harmonic count and regularization remain model-specific. **Owner decision,
2026-10-22:** the scalar quantile smoother used by density and sunrise/sunset
estimation supports annual Fourier mode only; retire its nonperiodic mode.
The owner has specified the level allocation: for time shifts, the Fourier
seasonal component carries the offset and serves as the solar-noon estimator;
for capacity changes, the PWC component carries the offset and serves as the
local-capacity estimator. **Owner decision, 2026-10-21:** set the first time-shift
PWC segment to zero. With $c$ the clock-shift component, impose $c_0=0$ on the
model grid; the Fourier offset gives the solar-noon level in that initial clock
regime. Removing a Fourier DC column and centering a component over a finite
record are different normalization conventions. Express periods relative to the
physical sample interval $\Delta$.

**Additional owner decisions, 2026-10-21:** retain exact 365-day recurrence of the
clock-shift component as an explicitly opt-in model assumption, default off,
independently of the Fourier seasonal period. Remove the automatic periodic
retry and test a recommendation flag during implementation; a recommendation
does not enable recurrence. Use IRL1 as the standard step-selection procedure
for both time shifts and capacity changes, followed by one convex fixed-support
refit for each estimator. Retain and document the existing model-specific
residual losses and normalization; broader model updates are future work.
Previously accepted design changes remain explicit exceptions to preservation
of the existing models. Retain $\epsilon=0.1$ in each estimator's existing units,
with tolerance-based IRL1 stopping and a hard iteration cap. For capacity, select
refit support from final IRL1 jumps exceeding 0.001 log units and form labels
after refitting. **Owner scope clarification, 2026-10-21:** preserve the capacity
selector's design; it is the archetype for the skill's Tier-3 discussion.
Capacity remains subject to focused review, without a sweeping selection
redesign. Update time-shift parameter selection to a Tier-3 rule using that
archetype, with validation before adoption. These decisions do not authorize
implementation. The provisional IRL1 defaults agreed on 2026-11-11 are one
ordinary-l1 initialization, up to twenty reweighted solves, and a relative merit
decrease tolerance of $10^{-4}$; SD-04 specifies the test and required validation.
The minimum meaningful clock jump is five minutes ($1/12$
hour), replacing the existing three-minute pooled support cutoff. Screen
time-shift candidates at no more than ten clock changes per year, using the
record-wide annualized count; this is a proposed domain bound to validate at
implementation time. Also require at least a 2% improvement in in-sample squared
residual error relative to a constant-shift fit, subject to validation. Choose
the smallest weight satisfying these screens. If no candidate qualifies, or
the constant-shift reference fit has zero residual error, return the constant
shift component: $c=0$ under the agreed reference, with no relative correction.
Round applied corrections
directly to the nearest sample by default, retaining whole-hour
rounding as an explicit option (SHIFT-01). The proposed abstention machinery,
stability-based ranking framework, and refitting of every distinct candidate
support are withdrawn. Retain the agreed single fixed-support refit after
selection for each estimator. All algorithm changes require thorough testing
at implementation time; the specification decisions here do not establish
validated performance or authorize execution now.
A cleaner breaking public API is permitted, with an explicit migration guide;
the low-level native decomposition functions will return one lightweight result
object with named components and diagnostics. Exact entry points and field names
remain to be specified before implementation.

**Owner decision, 2026-10-22:** when IRL1 reaches its iteration cap after
successful convex subproblem solves, continue from the last iterate through
selection and refitting, explicitly reporting iteration-limit termination.
This is not convergence and does not authorize using a failed solve's values
(SD-04).
If a later reweighted solve fails numerically after a successful fit, retain
the last successful iterate for that candidate and continue through selection
and refitting, reporting failed-refinement termination. Failure of the initial
fit leaves no usable candidate. These outcomes remain distinct from convergence
and iteration-limit termination. If the selected fixed-support refit fails,
return the selected IRL1 estimate and explicitly flag the failed refit (SD-03).
Weight searches continue over usable candidates after numerical initial-fit
failures, reporting the omitted weights. A missing required reference or a search
with no usable candidate is a numerical failure, not a no-change finding.

### `solardatatools/signal_decompositions.py`

#### SD-01 — Solver dispatch changes the estimator and discards options [P2]

- **Locations:** time-shift dispatch around lines 84–122 and the native annual
  quantile entry point `tl1_l2d2p365`. Related:
  `_cvx_signal_decompositions.py:221–224`, `algorithms/time_shifts.py:73–78`, and
  QSS branches in `data_handler.py:1362–1410`.
- **Finding:** solver dispatch still changes the time-shift model. The table
  also records the seasonal-quantile and clipping branches before migration.

  | Estimator | CLARABEL/default OSD path | MOSEK/CVXPY path |
  | --- | --- | --- |
  | Time shifts | Three-harmonic annual Fourier component and ordinary TV | Smooth 365-periodic vector and five IRL1 passes |
  | Seasonal quantile (legacy) | Three-harmonic Fourier component with an unpenalized offset, regardless of `yearly_periodic` | Squared second-difference penalty with weight 500, with exact 365-periodicity when `yearly_periodic=True` and the record exceeds 365 samples |
  | Clipping CDF (historical, fixed in `574b6ab`) | Used supplied `w0` and `w1` | Discarded supplied `w0` and `w1` |

  Dispatch also forces `sum_card=False`. The capacity implementation replaces
  other solver choices with CLARABEL despite its convex formulation.
- **Time-shift compatibility record:** in the current CVXPY formulation,
  `s_seas` is 365-periodic whenever the horizon exceeds 365 samples,
  independently of `yearly_periodic`. Setting that argument additionally
  constrains the shift component `s_hat` to be 365-periodic. The fixed-support
  CVXPY branch retains both constraints. The OSD discovery branch can impose
  shift periodicity, but its fixed-support basis branch drops that constraint.
  The seasonal component is periodic in both OSD branches. Thus
  `yearly_periodic=False` in the time-shift API does not disable seasonality;
  the seasonal-quantile API uses the same name for a different component.
- **Scalar-quantile decision, 2026-10-22:** retain annual Fourier seasonality
  as the only mode of the scalar quantile smoother (`tl1_l2d2p365` and its
  replacement). Retire the nonperiodic second-difference smoothing option and
  its periodicity toggle. Use $P=365.2425$ days with the agreed physical-time
  convention, configurable quantile loss, and documented estimator-specific
  harmonic/regularization settings. Solver choice must not restore the retired
  vector smoother or change the annual model. This decision is specific to the
  scalar quantile estimator; the opt-in 365-day recurrence constraint on the
  clock-shift component remains supported.
  Document the removal of `yearly_periodic=False` from this quantile API in
  the migration guide. If a compatibility wrapper is retained, it must explicitly
  reject the retired nonperiodic request rather than silently fit an annual
  model. Migrate callers and tests to the annual-only contract.
- **Scalar-quantile Fourier formulation, 2026-11-24.** The daily-grid baseline
  for the annual model is the previous default path in `tl1_l2d2p365`. It called
  `_osd_tl1_l2d2p365`, which constructed `SumQuantile(tau=tau, weight=w0)` and
  `Fourier(3, T, 365.2425, weight=1e-3)`. Let $T$ be the full grid length,
  $p=365.2425$ the legacy period in samples, and $t=0,\ldots,T-1$. On the daily
  grid $p=P/\Delta$ with $P=365.2425$ days and $\Delta=1$ day. The seasonal
  component $x_1=B\theta$ is defined on the full grid by

  $$
  x_{1,t}=a_0+\sum_{k=1}^3
  \left(a_k\cos\frac{2\pi k t}{p}+b_k\sin\frac{2\pi k t}{p}\right),
  \qquad \theta=(a_0,a_1,b_1,a_2,b_2,a_3,b_3)\in\mathbf{R}^7.
  $$

  The leading column of $B$ is all ones. Its coefficient $a_0$ is a freely
  fitted offset with zero penalty. With $\gamma=10^{-3}$, `gfosd` builds

  $$
  D=\frac{2\pi\gamma}{\sqrt p}\operatorname{diag}(0,1,1,2,2,3,3).
  $$

  `Basis._make_P` squares the diagonal entries to form the coefficient block
  $D^T D$. `Problem._solve_cvx` multiplies the quadratic form by $1/2$, giving
  the exact seasonal penalty

  $$
  \frac12\|D\theta\|_2^2
  =\frac{2\pi^2\gamma^2}{p}\sum_{k=1}^3 k^2(a_k^2+b_k^2).
  $$

  The cosine and sine coefficients share a weight within each harmonic. These
  quadratic weights are in the ratio $1:4:9$ across harmonics. The factor
  $\gamma$ is inside $D$, so the objective uses $\gamma^2$. The full problem is

  $$
  \begin{array}{ll}
  \text{minimize}_{x_0,\theta} &
  w_0\displaystyle\sum_{t=0}^{T-1}\rho_\tau(x_{0,t})
  +\tfrac12\|D\theta\|_2^2 \\
  \text{subject to} & y_t=x_{0,t}+(B\theta)_t,\qquad t\in\mathcal K,
  \end{array}
  \qquad \rho_\tau(r)=\tfrac12|r|+(\tau-\tfrac12)r.
  $$

  Both components are in $\mathbf{R}^T$. The residual loss is an unnormalized
  sum with public defaults $w_0=1$ and $\tau=0.75$. The native quantile smoother's
  public parameter domain is finite $w_0>0$ and $0<\tau<1$. On this domain,
  the residual cost is uniquely minimized at $x_{0,t}=0$ for each
  $t\notin\mathcal K$.
  At $w_0=0$ the residual cost vanishes and the data leave the fitted offset
  undetermined. At $\tau=0$ or $\tau=1$ the loss is one-sided and each residual
  entry outside $\mathcal K$ has a half-line of minimizers.

  The previous `gfosd` path intersected `use_ixs` with the non-NaN entries and
  defaulted to all non-NaN entries. The native model uses the finite-observation
  convention above and returns both components throughout the grid.

  The source trace follows the inspected `sig-decomp` 0.3.2 installation.
  `gfosd/components/utilities.py` defines the basis and diagonal weights,
  `gfosd/components/basis_constraints.py` builds the coefficient block, and
  `gfosd/problem.py` supplies the mask and objective prefactor.
- **Owner decision, 2026-10-21:** retain exact 365-day shift recurrence as an
  explicitly opt-in option in the native model, default off. Keep its meaning
  distinct from the 365.2425-day Fourier seasonal default. Remove the pipeline's
  automatic periodic retry; test a recommendation flag without enabling the
  constraint automatically (SHIFT-01 and DH-02). Preserve the constraint during
  any fixed-support refit when requested; public naming and behavior on grids
  without an integral 365-day lag remain to be specified.
- **Component-role decision, 2026-10-21:** the time-shift Fourier component
  includes the constant offset and is the solar-noon estimate; the PWC component
  represents clock shifts relative to its first segment, fixed at zero. This
  differs from current extraction, which treats `s1` as an absolute clock time
  and `s2` as a seasonal deviation. Translate downstream reference selection,
  plots, and diagnostics to the agreed roles. Any retained seasonal RMS
  diagnostic, including one considered for the proposed recommendation flag,
  must measure seasonal variation after removing the Fourier offset. Retire the
  RMS-triggered automatic retry in `DataHandler.run_pipeline`.
  For capacity, retain the level in the PWC component and the existing Fourier
  basis without a DC term; the linear trend remains anchored at its first value.
- **Reference-level decision, 2026-10-21:** use $c_0=0$ during discovery and
  refitting, so the first fitted PWC segment is zero. The Fourier constant term
  carries the offset without a shrinkage penalty on that level. This supersedes
  the current first-level/nearest-noon fallback for relative clock correction.
  Before rounding and conversion to samples, the relative correction is $-c_t$
  hours. Timezone checking is advisory under DH-04 and must not shift the data
  again or redefine the reported relative PWC reference.
- **API decision, 2026-10-21:** a cleaner breaking public API is permitted, with
  an explicit migration guide. Preservation of old signatures, tuple positions,
  or `return_all` behavior is not a requirement. Specify the replacement entry
  points and results, then document old-to-new calls, component meanings,
  solver/options handling, and dispositions of obsolete OSD-specific arguments.
  Acceptance of this design direction does not authorize source changes.
- **Solver/default decision, 2026-11-11:** default to CLARABEL using its default
  settings. Allow callers to select another appropriate solver and pass
  solver-specific settings through to CVXPY. Retire the restricted
  MOSEK/CLARABEL dispatch and its silent solver substitution; solver selection
  must not change the formulation. Document the default and pass-through calls
  in the migration guide, including how higher-level analysis and pipeline
  entry points forward those settings. Do not introduce package-specific
  tolerance or iteration-limit overrides as hidden defaults.
- **Result-object decision, 2026-10-22:** each low-level native decomposition
  function returns one lightweight result object containing components identified
  by role and the applicable solve diagnostics. Replace positional component
  tuples and `return_all` variants with this common convention. Include the
  accepted solver status and warnings, numerical-check outcomes, and, where
  applicable, IRL1 termination and fixed-support refit/fallback information.
  Distinguish stages that were not performed from successful stages. Consumers
  must be able to identify the returned estimate and its qualifications without
  interpreting backend-specific tuple positions or inspecting a CVXPY problem.
  Specify concrete role/field names and old-to-new access examples in the
  migration guide. This decision concerns the low-level decomposition functions;
  it does not require replacing every higher-level analysis class with a new API.
- **Failure-result decision, 2026-11-11:** an expected numerical failure with no
  accepted fit returns a result carrying explicit failure status and diagnostics,
  with component estimates unavailable. It must not require downstream callers
  to catch a dedicated numerical-solve exception. Do not fabricate zero or NaN
  component arrays to stand in for a nonexistent fit. A retained accepted fit
  under SD-03/SD-04 remains a usable result with its warning and provenance.
  Distinguish availability of a fit from the individual solver and refinement
  outcomes. The full-grid component contract below applies whenever an accepted
  fit is returned. Document these outcomes and their use in pipelines in the
  migration guide; DH-07 covers stage propagation and partial reporting.
- **Component-domain clarification, 2026-11-11:** return every component over
  the full time index, including the residual with its model-implied zeros
  outside $\mathcal{K}$ for the predefined residual costs. Include $\mathcal{K}$ in the
  result as the admitted-observation mask. The proposal to insert NaNs into the
  returned residual outside $\mathcal{K}$ is withdrawn. Preserve the structural
  reconstruction over the full grid and distinguish it from the original data
  and its missing entries. Fit-error summaries must respect their specified
  observation domain and normalization; a zero residual outside $\mathcal{K}$ does
  not make that index an observation.
- **Proposed correction:** use one agreed native CVXPY formulation per estimator,
  pass solver selection/options through to CVXPY, and preserve the meaning of
  public weights. Remove duplicate dispatch, solver-dependent search grids, and
  QSS/cardinality orchestration. Define retirement behavior for obsolete public
  arguments; do not silently restore a dead backend or substitute another solver.
  Retire the inconsistent `return_all` contracts in favor of the agreed result
  object and document the migration.
  Record every retained argument's meaning for each estimator: the observation
  domain selected by `signal`/`use_ixs`, the component and normalization controlled
  by each weight, the clock-shift component constrained by the retained
  recurrence option (distinct from the retired quantile toggle), the support
  convention in `transition_locs`, and the returned component roles. Distinguish
  these model arguments from solver/options/verbosity. Preserve the agreed
  component constraints during fixed-support refitting; changes to argument
  meanings and retired arguments must be explicit in the agreed API and its
  migration guide.
- **Proposed verification:** check objectives, constraints, masks, and parameter
  effects through public entry points. Compare solver results on the same
  mathematical problem, allowing for numerical tolerance and nonuniqueness.
  Verify role-based access and consistent diagnostic semantics across estimators
  and solvers, including qualified acceptance and retained-estimate fallbacks.
  Verify a numerical failure result with no component estimate, readable failure
  diagnostics, and no special exception-catching requirement at the public API.
  Verify full-grid component arrays, residual zeros outside $\mathcal{K}$ to the
  applicable numerical accuracy, consistency on $\mathcal{K}$, and reconstruction
  through internal gaps and excluded endpoints. Include finite held-out entries
  as well as missing input values; neither changes the full-grid component
  domain. Preserve the mask and raw-data missingness through extraction.
  Check periodicity of the shift and seasonal components separately with the
  flag enabled and disabled, both during discovery and fixed-support refitting;
  historical backend differences are not the new contract. For the scalar
  quantile smoother, verify annual Fourier behavior for every supported solver,
  explicit retirement of the nonperiodic option, and the density, clear-day,
  and sunrise/sunset callers against the agreed model. Do not preserve the old
  nonperiodic numerical fixtures as requirements of the replacement.
- **Reference:** [CVXPY solver selection and options](https://www.cvxpy.org/tutorial/solvers/index.html).

##### SD-01 checkpoint — annual scalar quantile smoother

- **Completion status, 2026-11-24:** the annual scalar quantile checkpoint is
  complete and committed in `be2cf15`.
- **Construction:** `solardatatools/_tl1_l2d2p365.py` uses the specified
  daily-grid Fourier objective. It eliminates residual entries outside
  $\mathcal K$ at their unique minimum and restores those zeros in the
  full-grid result. The solver sees a consistency equality on the admitted
  observations. The maximum absolute linking error is checked against
  $10^{-6}\max(1,\max_{t\in\mathcal K}|y_t|)$.
  NumPy masks on the signal and the Boolean selector exclude hidden values.
  For numerical conditioning, translate the free intercept by the admitted
  sample quantile when the translated values are finite. Use zero otherwise.
  Divide both objective terms by $\min(1,\sqrt{w_0})$.
  Report the seasonal values and objective in the
  original units. For identical admitted values, recover the unique
  zero-cost fit after backend acceptance. Both the residual and harmonic
  costs vanish at the observed constant, and the nonzero harmonic weights
  rule out any other zero-cost fit.
  When the admitted fitted values leave harmonic directions undetermined,
  subtract the first admitted basis row to eliminate the offset. Find the
  minimum-norm harmonic vector in the weighted coordinates subject to those
  fitted contrasts, and recover the offset from the anchored value. Evaluate
  the objective on the recovered fit. Reject it if the objective exceeds
  that of the feasible constant at the translation value by more than
  $w_0|\mathcal K|$ times the linking tolerance. This allowance uses the
  Lipschitz bound of one for the pinball loss.
- **Public API:** `tl1_l2d2p365` returns a `DecompositionResult` with the
  `seasonal` and `residual` roles. Select other CVXPY backends with
  `solver` and pass settings through `solver_options`. The migration
  guide in the Signal Decompositions reference covers the removed
  `return_all` and `yearly_periodic` keywords and the available diagnostics.
  Density, clear-day, and sunrise/sunset callers use the named seasonal
  result. Pipeline solver selection continues through `solver_convex`.
  Accepted inaccurate fits carry warnings in the relevant stage outcomes.
- **Daylight integration:** a training split requires at least two usable days
  for each boundary. A single-day record can receive a full-data fit at a
  threshold with both boundaries observed. A new attempt clears the prior
  daylight estimates before fitting.
  When a provisional boundary has no admitted observations, DH-07 records
  the unavailable daylight estimate and skips filling. Observation diagnostics,
  the raw heatmap, and the timezone advisory remain available.

##### SD-01 first checkpoint — constrained filter and clipping

- **Completion status, 2026-11-16:** committed in `574b6ab`; the bounded
  filter/clipping checkpoint is complete. The implementation and verification
  record below applies to this checkpoint, not the other SD-01 models.
- **Scope decision, 2026-11-13:** the owner selected `l2_l1d2_constrained`, its
  clipping caller, and the analytic wheel check as the first native checkpoint.
  The owner approved retaining the public name and import path with the
  breaking result migration, and allowing zero weights when the fitted trend
  is determined. Time shifts and capacity will have separate checkpoints
  coordinated with SD-03, SD-04, SD-05, and their selection rules.
- **Objective:** minimize $w_0\|x_0\|_2^2+w_1\|D^2x_1\|_1$ over the
  full-grid residual $x_0$ and trend $x_1$. The consistency constraint
  $x_{0,t}+x_{1,t}=y_t$ applies for $t\in\mathcal{K}$. The trend endpoints
  are $x_{1,0}=0$ and $x_{1,T-1}=1$. Use defaults $w_0=1$ and $w_1=5$ for
  every solver. The legacy
  MOSEK path ignored both public weights and used an effective ratio of 10.
  Use `w1=10` with `w0=1` to request that ratio explicitly. The endpoint
  constraints impose neither monotonicity nor bounds on the interior.
- **Entry point and inputs:** keep the import and name
  `solardatatools.signal_decompositions.l2_l1d2_constrained` and replace its
  signature with `(signal, *, w0=1, w1=5, use_ixs=None, solver="CLARABEL",
  solver_options=None, verbose=False)`. Admit finite samples selected by the
  optional same-shape Boolean mask. Require a real one-dimensional input with
  at least three entries and finite nonnegative weights with at least one
  positive weight. A valid grid with no admitted samples returns a no-data
  result without a solve. With `w0=0` and `w1>0`, the anchors and curvature
  penalty give the affine ramp. With `w1=0`, unobserved interior values are
  undetermined. Permit zero when all interior samples are admitted and reject
  it otherwise. Endpoint anchors apply even when observations at those indices
  are excluded.
- **Returned snapshot:** use `DecompositionResult` and `SolveDiagnostics` as
  the common public types for native models. Expose `observation_mask`,
  `has_fit`, and `components` keyed by `residual` and `trend`. Both arrays span
  the model grid. The residual is $y-x_1$ on the known set. Elsewhere it
  minimizes the squared residual cost at zero for $w_0>0$. When $w_0=0$,
  the result chooses zero for the undetermined entries.
  `trend` is the fitted curve used by clipping and for imputation. Return
  `components=None` on failure. Diagnostics expose `solver`, `solver_options`,
  `solver_status`, `objective_value`, `constraint_errors`, `warnings`, and
  `failure_reason`. Status and objective are `None` when unavailable.
  Constraint errors are keyed by constraint name. This model reports
  `linking` and `endpoint` as maxima in the original signal units when
  those errors can be evaluated. Report the backend status verbatim when
  it is available.
  Earlier snapshots stay independent of later solves. The migration guide
  maps the old fitted tuple element to `components["trend"]` and the old
  objective access to `diagnostics.objective_value`. Retire `return_all` and
  backend-problem exposure for this filter.
- **Solve and acceptance:** use CLARABEL with its default settings and forward
  explicitly supplied CVXPY solver options. Resolve `solver=None` to CLARABEL.
  Reject conflicting entries for `solver` or `verbose` and controls that change
  solver selection or model class, such as `solver_path`, `gp`, and `qcp`.
  Invalid inputs, an unavailable requested solver, and identifiable invalid
  options raise configuration errors. Some CVXPY adapters use `SolverError`
  for both setup errors and numerical failures. Preserve the backend error
  message when the cause cannot be classified reliably. For `optimal` and
  `optimal_inaccurate`, require
  finite component values and objective, maximum linking error no larger
  than $10^{-6}\max(1,\|y_{\mathcal{K}}\|_\infty)$, and each endpoint error no larger
  than $10^{-6}$ in the fixed 0–1 scale. These are post-solve thresholds,
  independent of the solver settings. Keep `optimal_inaccurate` visible and
  attach a warning when accepted. Other solver statuses, a numerical
  `SolverError`, or failed feasibility checks return an unavailable fit with
  diagnostics. No automatic retry or solver substitution is proposed.
- **SD-06 boundary and clipping:** model-specific implementation names follow
  the decomposition convention used by the public functions. The private
  module is `_l2_l1d2_constrained` and its workspace is
  `_L2L1D2ConstrainedWorkspace`. The public call returns a detached snapshot.
  The detector retains a DPP problem for a fixed grid and known set, updating
  the known values and weights on each call. CVXPY indexes both components
  on the known set in the consistency constraint. A change in the grid
  length or known set rebuilds the problem. A change
  of solver options must not inherit native solver settings from the previous
  fit. This addresses CLIP-01 without a public workspace API. Forward solver
  settings through direct clipping calls and `DataHandler.clipping_check`,
  whose direct-call default changes from OSQP to CLARABEL. Keep the pipeline's
  existing `solver_convex` route for this checkpoint. Keep current
  clipping thresholds and point-mass rules. Clear prior fitted CDF, flags,
  and masks if the new attempt fails. `DataHandler` records the clipping
  failure reason or an accepted inaccurate-fit warning through DH-07.
- **Verification:** migrate the existing filter regression and analytic ramp
  wheel check to the named result. Test weight effects against a small
  reference objective, masked gaps and endpoints, alternate-solver option
  forwarding, and accepted/rejected statuses. Compare a reused detector with
  a fresh detector on the changed CDF and weight. Verify failed repeat fits
  clear prior clipping outputs and propagate through the pipeline report.
  A standalone DPP CVXPY probe on the legacy 200-point fixture reproduced the
  CLARABEL fit to a mean absolute difference of $2.5\times10^{-7}$. Default
  OSQP returned `user_limit` despite small feasibility errors on that fixture.
- **Verification data:** retain the existing public regression input
  `tests/fixtures/signal_decompositions/test_l2_l1d2_default_input.json` and
  historical fit/objective in `test_l2_l1d2_default_output.json` in the same
  directory. The input is a 200-point normalized piecewise-linear signal with
  five slope changes and additive Gaussian noise (standard deviation 0.05,
  NumPy seed 12). Its generator is `test_signal_decompositions_data.ipynb`.
  The old private MOSEK output uses the same construction with `w1=10` and
  is historical comparison data. Keep the public reference at `w1=5`.
  The existing `DataHandler` clipping regression uses `ac_power_01` from
  `tests/fixtures/data_transforms/timeseries.csv` (31,298 rows, April 9 through
  October 18, 2015) and the two scoring CSVs `clipping_1.csv` and
  `clipping_2.csv` in `tests/fixtures/scoring/`. Keep the wheel's generated
  21-point unit ramp. Use short explicit arrays for analytic weight and mask
  tests, including `[0, 0.9, 1]` for weight sensitivity and
  `[0, 0.8, NaN, 0.6, 1]` for missing and held-out samples. Use deterministic
  generated CDFs for repeated-fit and failure cases. Preserve checked-in
  fixture values during the result migration.
- **Clipping baseline interpretation:** the owner identified the lower
  detected level as spurious on the PV fixture. The current detector flags
  19 days near the upper candidate (99.98% of the overall maximum) and four
  near the lower candidate (96.18%). The four lower-candidate days barely
  clear the 0.10 daily near-maximum energy threshold (scores about 0.100–0.103).
  Use the fixture to verify that the native filter integrates with clipping.
  Treat the lower candidate as a false-positive example for a separate review
  of point-mass support and clipping-day selection.
- **Implementation and verification:** the public filter now uses one native
  CVXPY model. Clipping refits when data or weights change and keeps returned
  results independent of the reusable workspace. Serialization preserves
  the results and reconstructs the workspace on the next fit. On the PV
  fixture, the before and after runs had identical clipping scores, candidate
  locations, 23 flagged days, and 798 flagged samples. The maximum absolute
  difference between fitted CDFs was $4.94\times10^{-5}$. Native CLARABEL
  returned `optimal_inaccurate` with linking and endpoint errors of
  $1.30\times10^{-13}$ and $7.06\times10^{-13}$. The pipeline accepted the
  fit and reported the warning. The lower false positive remains a separate
  follow-up under CLIP-02. The earlier checkpoint passed 119 local base tests
  with two skips, Twine checks for the sdist and wheel, and an isolated
  installed-wheel smoke check. After correcting the known-set construction,
  the final checkpoint passed 121 local base tests with two skips. Independent
  review passed 52 focused tests with one skip, eight additional numerical
  cases under CLARABEL and OSQP, and the exact rebuilt wheel's isolated smoke
  check. MOSEK was unavailable. These are prior implementation/review results;
  no tests were rerun for the November 16 plan-only status update.
- **Memory follow-up:** SD-07 uses this migrated filter and its clipping caller
  as the first bounded memory-verification target. Its `sum_squares` residual
  penalty avoids gfosd's explicit unannotated quadratic-form construction;
  the November 17 measurements below cover first compilation and repeated
  solves. They expose a separate dense parameter-coefficient extraction in
  CVXPY 1.8.1, so sparse compilation is not yet established.
  This follow-up does not change the accepted model or the separate CLIP-02
  disposition.

### `solardatatools/_osd_signal_decompositions.py`

#### SD-02 — OSD breakpoint repair superseded by backend retirement

- **Disposition:** retain the defect as evidence and a native regression case;
  do not schedule an independent OSD repair. Retirement is covered by SD-01 and
  PKG-03. Direct loss-factor use is covered by LFA-06.
- **Location:** `_osd_l2_l1d1_l2d2p365`, approximately lines 106–115. Caller:
  `algorithms/time_shifts.py`, approximately lines 125–135.
- **Finding:** `TimeShift` supplies indices of `np.diff(s1)`: Python index $j$
  denotes $x_{j+1}-x_j$. The basis treats $j$ as a segment boundary before sample
  $j$. For `[12, 12, 13, 13]`, transition index `1` yields segments `[0:1]` and
  `[1:4]`, instead of `[0:2]` and `[2:4]`. This can correct the day preceding a
  clock change. The CVXPY branch uses the difference-index convention.
- **Native contract to preserve:** a difference index $j$ permits the jump
  between samples $j$ and $j+1$; a segment-boundary representation must use
  `j + 1`. SD-03 and QA-04 cover first, interior, and last allowable transitions
  in the replacement. Tests need not preserve both implementations.

### `solardatatools/_cvx_signal_decompositions.py`

#### SD-03 — Fixed-breakpoint polishing changes the residual loss and repeats unchanged solves [P2]

- **Owner decision, 2026-10-21:** after support selection, perform one convex
  fixed-support refit for both time shifts and capacity changes. Remove the
  jump penalty, impose $(Dc)_i=0$ outside the selected support $J$, and retain
  the residual loss, other penalties, and structural constraints. For empty
  $J$, the PWC component is constant under the chosen level convention.
- **Refit-failure decision, 2026-10-22:** if the selected fixed-support refit
  fails numerically, return the selected IRL1 estimate and explicitly flag that
  the refit failed. Retain the candidate's accepted component values before
  attempting the refit; failed solver output must not replace them. This is a
  penalized, unrefitted estimate: jump shrinkage remains, and its differences may
  include small jumps excluded from the selected support $J$. Keep $J$ as a
  support-selection diagnostic without claiming that the returned estimate
  satisfies the refit constraints. Preserve the candidate's IRL1 termination
  diagnostics separately from the failed-refit flag.
- **Capacity-support decision, 2026-10-21:** use
  $J=\{i: |(Dc^{\mathrm{IRL1}})_i|>10^{-3}\}$ in log-capacity units, retaining
  the existing numerical jump tolerance. Form capacity labels from the refitted
  component, or from the returned IRL1 component under the explicit refit-failure
  fallback above. The 0.05-wide label bins and the existing 0.075 candidate-screening
  threshold are distinct from this support definition. Preserve the capacity
  screening design; CAP-02 is a focused review of its reference and fallback
  semantics. Refit the selected support once rather than adding a refit for
  every candidate. Refitting does not validate the selected support.
- **Time-shift-support decision, 2026-10-21:** retain the existing pooling of
  adjacent first differences and accept pooled jumps of magnitude at least
  five minutes ($1/12$ hour), replacing the current 0.05-hour cutoff. Apply this
  threshold in physical hours before rounding corrections; coordinate the
  minimum meaningful jump criterion in SHIFT-01 with this support definition.
- **Recurrence interaction, follow-up review:** ordinary linear-index pooling
  is not sufficient when exact 365-day recurrence is requested. On a 367-day
  grid, let $d=Dc$ have $d_0=d_1=d_{365}=0.1$ and $d_{364}=-0.2$ hours, all
  other entries zero. This is compatible with recurrence. Pooling adjacent
  differences at each group's last index retains $J=\{1,365\}$, with both
  pooled magnitudes exceeding five minutes. In the refit, $d_0=0$ forces
  $d_{365}=0$ by recurrence; closure of the first cycle then forces $d_1=0$.
  The refit succeeds but erases every shift. Specify phase-aware support
  selection for recurring mode, including cycle boundaries and partial final
  cycles, so the intended selected nonconstant structure remains representable.
  Merely replicating an already pooled support modulo 365 is not an established
  correction. Retain one final refit and the physical jump threshold; this
  resolves the interaction without changing the opt-in recurrence policy.
- **Location:** `_cvx_l2_l1d1_l2d2p365`, approximately lines 97–130.
- **Finding:** the unrestricted-breakpoint problem uses $\|r\|_2^2$, while the
  fixed-breakpoint branch uses $\|r\|_2$. The seasonal penalty is retained, so this
  changes the estimator and regularization tradeoff; it is not a monotone
  transformation of the complete objective. Documentation describes squared
  residuals. The fixed-support branch is still solved five times, although its
  objective no longer uses the updated IRL1 weights.
- **Proposed correction:** separate support discovery, IRL1 refinement, and
  fixed-support refitting. Preserve the residual loss and other component
  penalties and structural constraints during the refit, replacing only the
  sparsity penalty with fixed support constraints. This includes the agreed
  component-specific periodicity recorded in SD-01. Solve that convex refit
  once. Apply the difference-index convention retained in SD-02.
  Downstream labels, correction arrays, and plots must consistently use the
  returned set of components and expose whether it is refitted or the IRL1
  fallback. Do not combine a failed refit's partial values with retained
  candidate components or silently project the candidate onto $J$.
- **Proposed verification:** compare the assembled fixed-breakpoint problem with
  its agreed objective, feasible support, and solve count, rather than only a
  historical output fixture. Cover both estimators, including empty support,
  and form final correction/capacity outputs from the refitted components on
  success. Exercise numerical refit failure and verify exact retention of the
  selected IRL1 estimate, propagation of the failure flag, and consistent
  downstream outputs. Include a candidate with subthreshold jumps outside $J$
  to distinguish the fallback from a successful fixed-support refit.
  Include the recurring counterexample and a partial final cycle through the
  public time-shift call, checking recovered support and applied corrections,
  not only successful convex termination.

#### SD-04 — IRL1 needs explicit scaling, initialization, and termination

- **Owner decision, 2026-10-21:** IRL1 is the standard procedure for step
  selection in both time-shift and capacity-change estimation. Its use in these
  two estimators is settled, as is one subsequent fixed-support refit (SD-03).
  Retain $\epsilon=0.1$ in hours for time shifts and in log-capacity units for
  capacity. Replace fixed solve counts with tolerance-based stopping on the
  fixed log-sum merit function and a hard iteration cap. Provisional numerical
  defaults are specified below. Capacity support is defined
  in SD-03; retain existing model-specific loss normalization (SD-05). This
  procedure is distinct from the soiling selection and two interval-weighted
  refinement solves in LFA-06; SOIL-04 records retirement of the legacy
  standalone procedure.
- **Iteration-limit decision, 2026-10-22:** if the convex subproblems solve
  successfully but IRL1 reaches its cap before meeting the stopping tolerance,
  use the last iterate and continue through candidate selection and the selected
  fixed-support refit. Explicitly report that the cap was reached, with an
  iteration-limit warning and termination information. Do not classify this
  outcome as convergence or discard the candidate solely because of the cap.
  A subsequent successful convex refit does not change the recorded IRL1
  termination reason. Failed subproblem solves remain a separate case.
- **Failed-refinement decision, 2026-10-22:** if the initial fit succeeds but a
  later reweighted solve fails numerically, stop that candidate's IRL1 loop and
  retain its last successful iterate for selection and the selected fixed-support
  refit. Report the failed solve and the retained iteration explicitly; do not
  report convergence or an iteration-limit termination. A successful final
  refit does not erase the failed-refinement diagnostic. Failure of the initial
  fit leaves no usable candidate. This numerical-failure policy does not suppress
  invalid configuration or programming errors.
- **Candidate-search decision, 2026-10-22:** continue time-shift and capacity
  weight searches over usable candidates when some initial fits fail numerically.
  Record each failed weight and failure reason, exclude it from screening, and
  select the smallest qualifying weight among the usable candidates. Report that
  the evaluated path is incomplete; do not insert zero errors, zero jumps, or
  stale components for failed weights. A candidate retained after a later IRL1
  refinement failure remains usable under the preceding decision, with its own
  diagnostic. The required reference fit must also be usable. If it is
  unavailable, or the search has no usable candidate, report unsuccessful
  selection with the specific reason rather than infer no changes. Distinguish
  numerical fit failures from exhaustion of the bounded endpoint extension
  specified in CAP-02/SHIFT-01. Preserve the agreed no-qualifying-candidate
  fallback when screening usable fits with a valid reference, and preserve the
  time-shift zero-reference-error fallback without requiring an unnecessary
  candidate sweep. This policy does not change the screening criteria.
- **Locations:** time-shift loop around lines 88–130; capacity reweighting around
  lines 228–236. Related: SOIL-04.
- **Finding:** time shifts use an initial l1 solve followed by four reweighted
  solves; capacity uses an initial solve followed by one reweighted solve. The
  reciprocal updates have the standard IRL1 form. A fixed iteration budget is a
  truncated heuristic, not evidence of convergence or correct support. The same
  numerical `eps=0.1` has different meanings in hours and log capacity. Updates
  consume `.value` without checking status and finite numerical values.
- **Proposed mathematical contract:** let $z$ collect the model variables, let
  $D$ select and difference the component being regularized, and let $f$ contain
  the remaining convex objective. For fixed $\lambda>0$, $\epsilon>0$, and convex
  feasible set $\mathcal C$, use

  $$
  w_i^{(k)}=\frac{1}{\epsilon+|(Dz^{(k)})_i|},\qquad
  z^{(k+1)}\in\mathop{\rm argmin}_{z\in\mathcal C}
  \left(f(z)+\lambda\sum_i w_i^{(k)}|(Dz)_i|\right).
  $$

  This is a majorization–minimization step for

  $$
  F(z)=f(z)+\lambda\sum_i
  \log\left(1+\frac{|(Dz)_i|}{\epsilon}\right).
  $$

  The subproblems are convex; the overall procedure is nonconvex. First
  differences promote steps and second differences promote changes in slope.
  The ordinary-l1 initialization is distinct from the subsequent merit function;
  it is not a guarantee of correct support recovery after any fixed number of
  passes.
- **Provisional numerical defaults, owner decision 2026-11-11:** for each weight
  candidate in both estimators, initialize once with ordinary l1 (unit adaptive
  weights), then allow at most twenty reweighted solve attempts. The
  initialization and the selected final fixed-support refit do not count toward
  that cap. Retain $\epsilon=0.1$ and the agreed model-specific loss/penalty
  normalization. Let $F_k=F(z^{(k)})$ be the independently evaluated fixed merit
  at accepted iterate $k$, with $z^{(0)}$ the ordinary-l1 initialization. For
  $F_k>0$, the provisional stopping test is

  $$
  0\leq F_k-F_{k+1}\leq\tau F_k,\qquad \tau=10^{-4}.
  $$

  An accepted iterate with exactly zero merit stops immediately, including at
  initialization; the agreed merit is nonnegative. No absolute stopping term is
  added to this provisional test. A merit increase does not satisfy the test and
  must not be reported as convergence. Make the relative tolerance and iteration
  cap configurable. These are starting values for numerical and runtime
  validation before adoption, not validated production defaults. Record the
  effective settings and actual initialization/reweighting counts in diagnostics.
- **Merit-increase decision, owner decision 2026-11-11:** if an otherwise
  numerically acceptable convex solve produces a trial merit
  $\widehat F_{k+1}$ with $\widehat F_{k+1}-F_k$ exceeding the allowed numerical
  tolerance, reject that step and stop reweighting. Retain $z^{(k)}$ for candidate
  selection and the selected fixed-support refit, and issue an explicit warning.
  Record merit-increase termination separately from tolerance termination,
  iteration-limit termination, and a failed convex solve. Preserve the rejected
  solve's status, numerical-check results, and both merit values as diagnostics;
  its component values must not replace the retained estimate or update the
  adaptive weights. The rejected solve counts toward the reweighting cap.
- **Provisional merit-increase allowance, owner decision 2026-11-11:** for
  $F_k>0$, use the configurable relative allowance $\eta F_k$, with
  $\eta=10^{-6}$ and no absolute term. Reject and terminate as above when

  $$
  \widehat F_{k+1}-F_k>\eta F_k.
  $$

  A smaller positive increase, including equality at the allowance, may be
  accepted after the other numerical checks pass; record it and continue
  reweighting within the cap. It does not satisfy the convergence test. An
  accepted nonincreasing trial is evaluated against the separate stopping
  tolerance $\tau=10^{-4}$. Exactly zero merit retains the immediate-stop rule,
  so no division or numerical floor is needed at zero. Record the effective
  allowance in diagnostics. Validate this provisional value jointly with the
  stopping tolerance and cap before adoption. Keep support/component stability
  as a validation check; the provisional stopping rule is merit-based. Neither
  a merit increase nor reaching the hard cap is convergence.
- **Proposed correction:** specify component units, difference scaling,
  initialization, $\epsilon$, iteration limit, and stopping criteria. Validate
  solve status and finite values before updating weights or publishing results.
  Record progress in the fixed merit function $F$; successive weighted-surrogate
  objective values are not directly comparable. Retain a copy of each accepted
  iterate and its diagnostics before the next solve can overwrite variable
  values. Recovery must use that candidate's last accepted fit, never failed
  solver output or values left over from another weight, mask, or estimation
  run. Build once and update parameters as described in SD-06.
- **Proposed verification:** independently evaluate $F$ and its decrease within
  numerical tolerance, check the number of initial/reweighted solves, and inspect
  component/support stability. Cover zero merit, decreases on either side of
  the relative threshold, and increases that must not trigger convergence.
  Cover increases below, at, and above $\eta F_k$, including acceptance and
  continued iteration for allowed increases. Check the relative tests under
  common positive rescaling of the entire merit function.
  For a trial merit increase exceeding numerical tolerance, verify rejection,
  termination without another reweighted solve, exact preservation of the
  preceding iterate, no weight update from rejected components, and reporting
  through selection/refitting. Distinguish the rejected convex solve's status from the
  status of the returned estimate.
  Verify one initialization and at most twenty reweighted attempts at the
  provisional default, with the fixed-support refit counted separately. Compare
  the proposed stopping/increase tolerances with tighter tolerances and larger
  caps on representative
  time-shift and capacity cases, measuring component/support changes, selected
  weights, cap frequency, and runtime before adopting defaults. Exercise cap
  termination and verify that the last
  successful iterate remains available for selection/refitting, with the cap
  reported through the final result. Distinguish that case from tolerance
  termination and a failed subproblem solve. Exercise a failed refinement after
  successful iterations and verify exact retention of the last accepted fit,
  no weight update from failed output, and persistence of the failure diagnostic
  through selection/refitting. An initial-fit failure must not expose values from
  an earlier candidate or run. Exercise mixed successful/failed weight paths,
  selection over the usable subset, no usable candidates, and an unusable
  required reference. Distinguish numerical search failure from a valid
  no-qualifying-candidate fallback and verify reported omitted weights.
  Successful convex solves do not establish global
  optimality of $F$ or physical correctness of the decomposition.
- **Reference:** [Candès, Wakin, and Boyd, Enhancing Sparsity by Reweighted l1 Minimization](https://web.stanford.edu/~boyd/papers/pdf/rwl1.pdf).

#### SD-05 — Retain and document model-specific normalization and weight semantics

- **Location:** `make_l1_pwc_smoothper_trend_problem`, approximately lines 249–287.
- **Finding:** the residual is averaged by $T$, TV by $T-1$, the Fourier penalty
  is a coefficient-space squared norm, and trend regularization is $w_4T\beta^2$.
  Their relative meaning depends on horizon and observation coverage. In the
  inspected `spcqe` 0.3.0, `make_regularization_matrix` scales its matrix linearly
  with `w3`; the subsequent squared norm therefore introduces `w3**2`.
- **Owner decision, 2026-10-21:** retain the existing model choices and document
  them explicitly; normalization changes and broader model updates are future
  work. For time shifts, retain $\sum_{t\in\mathcal{K}} r_t^2$. For capacity, retain
  $T^{-1}\sum_{t\in\mathcal{K}}|r_t|$, with $T$ the full grid length, not the number
  of admitted observations. Retain the existing structural-penalty scaling and
  effective weight meanings unless a separate change is explicitly agreed.
  These conventions are not inherently invalid; mask- or horizon-dependent
  effects must be documented rather than silently removed by rescaling.
- **Factoring boundary:** removing redundant variables or factoring a fixed
  regularization matrix is permissible as a proposal for algebraic simplification,
  but must preserve the objective. In particular, if the current matrix is
  $W=w_3R$, its cost is $w_3^2\|R\theta\|_2^2$; replacing the coefficient by
  $w_3$ would change the model. No common observation-count normalization or
  reinterpretation of public weights is adopted by this refactor.
  Replacing the `spcqe` Fourier helpers with native helpers under PKG-03 must
  preserve these matrix and weight semantics.
- **Level convention:** the PWC term carries the local-capacity offset; retain
  the seasonal basis without a DC term and the trend anchored at zero initially.
  A finite partial-record mean of the nonconstant Fourier terms need not vanish.
- **Proposed simplification:** represent seasonality as $B\theta$ and the linear
  trend as $\beta t$, avoiding redundant length-$T$ variables and defining
  equalities. Retain the agreed intercept and slope constraints.
- **Proposed verification:** algebraic equivalence for reductions, objective-level
  weight checks, and the agreed behavior across record lengths and masks.

#### SD-06 — Reusable native problem construction [design/performance proposal]

- **Locations:** `_cvx_signal_decompositions.py` builders and their callers in
  time shifts, capacity, clipping, sunrise/sunset, and loss-factor analysis;
  the native quantile fitting used by PVQuantiles and anomaly detection (PKG-03).
- **Proposed organization:** keep model formulas explicit and share only small
  helpers for masks, Fourier construction, solve validation, and IRL1. A workspace
  containing the CVXPY `Problem`, parameters, and expressions keyed by component
  role is sufficient; a new component hierarchy or solver-dispatch framework is
  not proposed. The owner permits a cleaner breaking API with a migration guide
  (SD-01). Add a compatibility wrapper only where the agreed interface design
  gives it a concrete purpose.
- **Solve-configuration contract, 2026-11-11:** use the explicit CLARABEL
  default and CVXPY pass-through in SD-01, rather than a solver-specific adapter
  framework. Preserve caller-supplied solve options through construction,
  parameter updates, candidate sweeps and extensions, IRL1, fixed-support
  refits, and sensitivity draws. Inner helpers must not overwrite those options
  or silently substitute another solver. Specify a single, unambiguous route
  for solver selection and keyword arguments, with clear handling of conflicting
  settings; do not discard unfamiliar solver-specific options via a narrow
  package allowlist. Keep the chosen solver and supplied settings available in
  diagnostics. Default solver settings are distinct from the package's
  post-solve acceptance checks and the IRL1 stopping rules. Unsupported solver
  configurations are configuration problems, not evidence about the fitted
  components; retain the existing distinction between invalid configuration and
  expected numerical failure. Preserve the forwarding verified under DASK-01
  and coordinate resolved configuration preservation with LFA-03.
- **Result lifetime:** the lightweight public result in SD-01 represents the
  returned fit, separately from the reusable CVXPY workspace. Later parameter
  updates or solves must not alter an earlier result's component values or
  diagnostics. Preserve the accepted values needed for the agreed IRL1 and
  refit fallbacks without introducing a second modeling framework.
- **Solver-status decision, 2026-10-22:** accept an `optimal_inaccurate` result
  when its values are finite and numerical feasibility checks pass, retaining
  the original status and an explicit warning. Do not relabel it `optimal`.
  Apply common solve validation before using component values, updating IRL1
  weights, or including a sensitivity draw in statistics. Check the returned
  components and objective for finiteness and evaluate the model constraints
  against documented, appropriately scaled tolerances. A nonfinite value or a
  failed feasibility check makes the solve unusable even when its status is
  otherwise accepted; apply the failure policy for the affected stage
  (SD-03, SD-04, LFA-06, or LFA-10). Numerical tolerances remain to be specified
  and validated during implementation. Record status and check results, and
  carry the qualification into reporting for estimates that use an accepted
  inaccurate solution. Passing feasibility checks does not establish exact
  optimality. Keep convex-solver status distinct from IRL1 termination and
  fixed-support refit outcome.
- **Numerical failure propagation:** translate expected solver failures and
  rejected numerical results into the common failure result when no accepted
  fit remains. Preserve the attempted solver status, failure reason, and any
  available numerical diagnostics even when failure occurs before a status is
  returned. Weight searches and sensitivity sampling inspect the result and
  continue under their agreed omission/budget rules; they must not depend on
  user-configured exception handlers. Apply the existing retained-fit policies
  before declaring a fit unavailable. This policy concerns expected numerical
  failures; it does not require suppressing invalid configuration or programming
  errors with a blanket exception handler. Keep the helper small and share its
  result semantics with the pipeline integration in DH-07.
- **DPP contract:** build once for fixed dimensions and structural choices. For
  IRL1, compute $a_i=\lambda/(\epsilon+|(Dz^{\mathrm{prev}})_i|)$ outside CVXPY,
  store it in one nonnegative `Parameter`, and use `a @ abs(D @ z)`. Multiplying
  independently parameterized $\lambda$ and reciprocal weights inside CVXPY
  violates DPP. Weights outside the absolute value also permit fixed epigraph
  constraints with changing objective coefficients. Verify reusable formulations
  with `problem.is_dcp(dpp=True)`.
- **Data and mask updates:** define components by their full-grid costs
  and feasible sets. The known set $\mathcal{K}$ selects the rows of the
  consistency equality. Use finite observed values in the data parameter.
  A positively weighted squared residual is minimized at zero outside
  $\mathcal{K}$. The constrained filter rebuilds its problem when the
  known set changes. Retain the model-specific loss normalization (SD-05).
- **Reuse limits:** DPP caches canonicalization. Solver warm starts and numerical
  factorization reuse are separate, solver-dependent benefits; a changing mask
  can change matrices and prevent factorization reuse. Rebuild for structural or
  dimensional changes. Reset the initial IRL1 weights for each structural
  candidate unless continuation is explicitly part of the algorithm; otherwise
  the sweep order becomes an unrecorded modeling choice.
  SD-07 separately addresses dense materialization during curvature checks and
  compilation. Reuse and DPP do not bound the first compilation's peak memory.
- **Source-derived opportunities:**

  | Operation | Current repeated work | Proposed reduction |
  | --- | --- | --- |
  | Time-shift search through the CVXPY branch | 11 candidates plus full-data fit, each with five builds/solves: 60 total; 65 with polish | Reuse a graph across candidates and IRL1 subproblems; use the agreed full observation mask for the final estimate and refit its selected support once |
  | Capacity search | 13 candidates plus selected refit: 14 builds and 28 solves | Reuse the graph and retain the selected IRL1 candidate; perform the newly agreed single fixed-support refit for the final estimate |
  | Ordinary sunrise/sunset threshold search | Up to 44 solves for 21 valid candidates plus final fits, without true-time diagnostics | Reuse the seasonal-quantile graph across data, mask, and quantile updates |
  | Loss-factor sampling | Model/dictionary reconstruction and attribution on every draw | Replace the soiling dictionary with the direct formulation, reuse fixed structures, and compute only required sampled quantities; see LFA-06/LFA-07 |

  Counts assume the indicated source branches complete. They are not timings or
  predictions of speedup. A future benchmark should distinguish construction,
  canonicalization, solver time, and extraction, after correctness is established.
- **Proposed verification:** updated-parameter results agree with freshly built
  instances of the same problem, and previously returned results remain unchanged
  after a subsequent solve. Discarded/stale results cannot survive a failed
  solve as if newly fitted. Distinguish the explicitly retained successful
  candidate iterate under SD-04 from residual solver state after failure.
  Cover `optimal_inaccurate` results that pass validation and retain their
  warning, as well as nonfinite or infeasible returned values that must be
  rejected. Verify that the accepted status and numerical diagnostics survive
  extraction and reporting without being replaced by an unqualified success.
  Coordinate with CLIP-01 and QA-04. SHADE-03 records the completed
  weight-update and result-lifetime checks for shade analysis.
- **References:** [CVXPY DPP](https://www.cvxpy.org/tutorial/dpp/index.html),
  [CVXPY warm starts](https://www.cvxpy.org/tutorial/solvers/index.html#warm-start).

#### SD-07 — Preserve sparse structure through quadratic modeling and compilation [performance defect and verification proposal]

- **Status, 2026-11-18:** the bounded native-filter/clipping workaround is
  complete in `f6560a4`, following a clean first-pass public-tool review and
  owner acceptance. The committed files match the reviewed checkpoint hashes.
  The earlier verification and canonicalization/version comparison established
  the rationale: the quadratic DPP path requests a quadratic-size dense array;
  `ignore_dpp=True` removes the observed conversion and passes the agreed checks.
  The scoped default preserves explicit caller choices and reports effective
  options. Conic results include numerical failures and a resource stop.
  Other models, upstream sparse extraction, and released-code mitigation remain
  open. Dependency declarations are unchanged; this is a bounded completion.
- **Initial protocol:** use fresh, sequential subprocesses at 200, 1,000,
  and 5,000 grid points for the native filter. Exercise the public clipping
  path at its actual 5,000-point CDF resolution, including repeated fits.
  Stop a subprocess at 1 GiB sampled RSS, 60 CPU seconds, or 120 wall
  seconds. Stop the sequence if a limit is reached. Sample RSS every 10 ms
  and also record the kernel process high-water mark. Record imports as a
  baseline, then construction, first curvature check, canonicalization,
  numerical solution, and repeated solves. Sampled phase peaks can miss
  shorter allocations. Run timings without allocation tracing separately from sparse
  allocation tracing. Compare the native objective and feasibility against a
  direct same-model CVXPY reference using `rtol=1e-5, atol=1e-7` for the
  objective, the filter's existing feasibility tolerances, and `atol=1e-4`
  for the fitted curve. Report a tolerance failure explicitly.
  Record local versions and the source revision with every result. Keep the
  reproducible measurement script and raw outputs as local workspace artifacts.
- **Measured environment and cases:** repository `a474f9e` (native source from
  the committed SD-01 checkpoint), macOS arm64, Python 3.13, CVXPY 1.8.1,
  SciPy 1.17.0, NumPy 2.4.2, Clarabel 0.11.1, sig-decomp 0.3.2, and
  psutil 7.2.2; CLARABEL with empty solver options. The deterministic filter
  cases use all-known curves at the three sizes above. Clipping cases use a
  synthetic 96-by-193 daily-profile matrix and
  `tests/fixtures/data_transforms/timeseries.csv` (`ac_power_01`). For this
  direct clipping experiment, the fixture is explicitly DST-corrected,
  standardized, embedded as 288-by-193, and zero-filled at missing entries;
  no quality-day mask is supplied. This preparation differs from the full
  PV pipeline, so its detection counts are not a pipeline before/after test.
- **Observed memory and timings:** post-import RSS ranged from 377 to 399 MiB
  in the timing cases. Kernel process high-water marks through native fits
  (before the fresh reference) were 430, 419, and 488 MiB for the 200-,
  1,000-, and 5,000-point filters; corresponding increases above current
  post-import RSS were 37, 21, and 103 MiB. The first two peaks include import
  transients and are not model-only allocation measurements. Synthetic and
  fixture clipping peaks were 494 and 485 MiB, increases of 102 and 108 MiB.
  First filter canonicalization took 0.0062, 0.0087, and 0.0185 seconds;
  numerical solution took 0.0025, 0.0548, and 0.0759 seconds. Synthetic and
  fixture first clipping fits took 0.146 and 0.127 seconds; repeated fits
  took 0.102 and 0.137 seconds, with cached compilation below 0.001 seconds.
  These are single local observations. The largest sampled peak among the
  completed timing and confirmed trace cases, including fresh references,
  was 540.31 MiB. No completed case reached an RSS, CPU, or wall-time limit.
- **Remaining allocation, independently observed:** allocation traces at
  1,000 and 5,000 points identify CVXPY 1.8.1
  `utilities/coeff_extractor.py:110`,
  `c = param_coeffs[:-1, :].toarray()`. The respective sparse inputs have
  shapes 999-by-1,003 (999 nonzeros) and 4,999-by-5,003 (4,999 nonzeros),
  requesting 8,015,976 and 200,079,976 dense bytes (7.64 and 190.81 MiB).
  Fixture clipping makes the same 5,000-point request. This is a different
  allocation from the legacy PSD-check path below. The observed shape for
  this all-known model is $(T-1)\times(T+3)$, so sparse final matrices and
  acceptable sampled RSS do not establish sparse intermediate compilation.
  Cached native re-solves caused no further observed sparse-to-dense request
  of at least 1 MiB. Requested array storage and resident process memory are
  distinct quantities; exact physical residency was not established.
- **Numerical evidence:** objective, linking/endpoint feasibility, fitted-curve
  reference comparisons, changed-data/weight re-solves, and previous-result
  snapshot checks all passed at the prespecified tolerances. Maximum fitted
  curve difference in the timing cases was $2.17\times10^{-5}$. The fixture
  retains `optimal_inaccurate` and its warning; first-fit linking and endpoint
  errors were $1.30\times10^{-13}$ and $7.06\times10^{-13}$. At 5,000 points,
  the final sparse QP has 14,998 scalar variables, 5,000 nonzeros in `P`, and
  49,986 in `A`; these counts do not describe intermediate storage.
- **Evidence artifacts:** the reproducible script, report, per-phase events,
  RSS samples, stacks, stderr, and source/fixture hashes are retained locally
  under `/Users/bmeyers/.codex/visualizations/2026/11/11/01a1ccd3-3ac8-7911-b0b3-304224adb346/sd07-memory-20261117/`;
  see `README.md`, `verified-results/`, and `confirmed-traces/`. An initial
  harness-only CVXPY unpacking error and deliberate 128 MiB allocation-guard
  stop are retained too. Completed confirmed traces permit up to 256 MiB per
  observed conversion under the unchanged process resource limits. Tracing is
  temporary instrumentation in disposable subprocesses, not an SDT patch.
- **Comparison scope (completed below):** compare supported canonicalization paths and
  applicable dependency versions under the same bounds and numerical checks,
  then agree a remedy for this parameter-coefficient allocation. Preserve the
  model, public option forwarding, and solver semantics. No new default,
  dependency change, or released-code mitigation is selected by these results.
- **Authorized comparison protocol, 2026-11-17:** the owner approved that
  comparison and requested a recommendation before production edits. Compare
  the native quadratic-objective path with `use_quad_obj=False` conic
  canonicalization using CVXPY 1.7.5 (Python 3.10 compatibility boundary),
  local 1.8.1, maintenance patch 1.8.2, and current release 1.9.3. Install
  comparison packages only in isolated local artifact directories, retaining
  the existing numerical libraries and CLARABEL version. Use the existing
  deterministic filter at 200, 1,000, and 5,000 points and the same directly
  prepared 5,000-point fixture clipping case. Measure timings separately from
  sparse conversion tracing at 1,000/5,000 points and fixture clipping. Retain
  the 1 GiB sampled RSS, 60 CPU-second, 120 wall-second per-process limits,
  10 ms sampling, and 256 MiB per-conversion trace guard; stop measurements on
  a resource-limit event. Bound the full measurement sequence to ten minutes.
  Preserve the previous numerical acceptance tolerances, retain status and
  warning differences, and compare objectives, curves, and clipping decisions
  across paths/versions. Record failures without loosening tolerances. Check
  reuse and result snapshots, and include bounded missing-data and zero-weight
  contract checks. This authorizes experiments and plan/artifact updates;
  production code, dependency declarations, and defaults remain unchanged.
- **Comparison resource stop and bounded continuation:** CVXPY 1.8.1's conic
  path at 5,000 filter points crossed the 1 GiB RSS stop during first
  canonicalization, before numerical solution; the monitor observed 1,094.88
  MiB and killed the process. The initial sequence stopped as specified.
  Continue with conic execution restricted to 200/1,000-point filters across
  the four versions, retaining full-size quadratic/filter/clipping cases.
  Do not repeat 5,000-point conic compilation or clipping under these limits.
  Keep all limits and numerical tolerances unchanged, with a fresh ten-minute
  budget for the reduced continuation. This bounds the remaining comparison;
  it does not establish that newer conic paths fail at the untested size.
- **Additional bounded quadratic comparison:** because default conic compilation
  reached the resource stop and its 1,000-point objective comparison failed the
  agreed tolerance, also test `ignore_dpp=True` on the unchanged quadratic model
  across the selected versions. This measures a prospective workaround through
  existing public CVXPY option forwarding, including repeated-fit compilation
  costs; it does not select a new default. Use the same cases, limits, and
  tolerances, with a separate ten-minute measurement budget.
- **Comparison results:** 76 completed cases cover CVXPY 1.7.5, 1.8.1,
  1.8.2, and 1.9.3. The quadratic DPP path makes the same 190.81 MiB dense
  parameter-coefficient conversion at 5,000 points on all four versions, so
  an upgrade alone does not remove it. At 1,000 points, conic first-fit
  objectives differ from the quadratic baseline by $3.17\times10^{-6}$ and
  trends by $1.107\times10^{-4}$, exceeding the prespecified objective and
  curve tolerances on every version. Changed-data conic objective comparisons
  also fail. Feasibility passes; these are numerical-accuracy differences under
  the fixed settings, not changes to the mathematical model. No tolerances
  were relaxed. Full-size conic cases on the other versions remain untested
  after the recorded resource stop. All completed cases stayed below the
  process limits; their largest sampled peak was 608.25 MiB.
- **Workaround evidence:** all four quadratic `ignore_dpp=True` variants pass
  reference, missing-data, zero-weight, no-data, reuse, and snapshot checks.
  All 64 saved-result comparisons against the 1.8.1 quadratic DPP baseline
  pass: maximum objective difference $2.34\times10^{-13}$, maximum trend
  difference $1.80\times10^{-12}$; the 16 clipping-result comparisons preserve
  point-mass levels, day flags, and sample masks exactly. First fixture fits
  retain `optimal_inaccurate` and their warnings; repeated fits return
  `optimal`, consistently across both quadratic routes. None of the 12
  workaround traces shows a sparse-to-dense request of at least 1 MiB.
  Final sparse QP dimensions/nonzero counts are unchanged. This removes the
  observed conversion without establishing universal linear memory scaling.
- **Measured tradeoff:** in CVXPY 1.8.1, 5,000-point native filter kernel peaks
  before the fresh reference are 503 MiB with DPP and 428 MiB with it disabled;
  increases above post-import RSS are 92 and 30 MiB. Same-data filter re-solves
  take 0.0781 versus 0.0878 seconds. Fixture clipping peaks are 512 versus
  434 MiB, and repeats take 0.1441 versus 0.1550 seconds. Across versions,
  repeated 5,000-point filter fits take about 0.073–0.078 seconds with DPP and
  0.087–0.088 seconds without it. These single observations quantify paying
  compilation on each call while retaining expression/solver reuse; they are
  not general performance guarantees.
- **Approved scoped remedy, implemented:** keep quadratic canonicalization
  and CLARABEL numerical defaults; make `ignore_dpp=True` a model-specific
  default for this filter's default quadratic CLARABEL path. Preserve explicit
  caller choices: explicit `ignore_dpp` wins; absent it, `enforce_dpp=True`
  retains DPP; explicit conic selection retains its requested path. Preserve
  CVXPY's rejection of explicitly conflicting flags. Record effective options
  in existing diagnostics and document recompilation separately from reusable
  workspace/result ownership. Validate other solver paths before extending the
  workaround to them. Add bounded allocation and public-caller regressions,
  rather than an OOM test. Pursue sparse coefficient extraction upstream as the
  longer-term fix; no global monkeypatch or minimum-version bump is recommended
  for an allocation still present in 1.9.3. The owner approved this scoped
  implementation on November 17, with focused regressions and independent
  public-tool review required. Released gfosd/PSD-check mitigation remains separate.
- **Comparison artifacts and compatibility limits:** script, metadata/install
  logs, isolated packages, arrays, traces, measurements, resource-stop record,
  and source hashes are under
  `/Users/bmeyers/.codex/visualizations/2026/11/11/01a1ccd3-3ac8-7911-b0b3-304224adb346/sd07-canonicalization-20261117/`;
  see `README.md` and `comparison-summary.json`. NumPy 2.4.2, SciPy 1.17.0,
  and Clarabel 0.11.1 are fixed; 1.9.3 has isolated additional required
  dependencies. All executions use Python 3.13.11. Version 1.7.5 supports
  Python 3.10 by package metadata, but this was not a Python 3.10 execution
  test; the other compared releases require Python >=3.11. The shared project
  environment is unchanged. No independent review was performed for this
  experiment-only checkpoint.
- **Locations:** the legacy gfosd CVXPY path in `sig-decomp` 0.3.2,
  `gfosd/problem.py::_solve_cvx`; CVXPY's quadratic-form curvature checks and
  `utilities.linalg.is_diagonal`; native SDT builders organized under SD-06.
  The first native verification target is `_l2_l1d2_constrained.py` and its
  clipping caller, followed by the remaining model-specific migrations.
- **Reported evidence:** [SDT issue #238](https://github.com/NatLabRockies/solar-data-tools/issues/238)
  reports about 5.62 GB of additional peak RSS for the clipping filter's
  5,000-point CDF, and a long-record pipeline peak reduced from about 38 GB to
  1.5 GB with approximately a threefold speedup after avoiding the dense check.
  Those are the reporter's measurements, not independently reproduced results
  from this review. The reported environment includes SDT 2.1.5, sig-decomp
  0.3.2, and CVXPY 1.9.3. A displayed 0.00 GB increase is rounded sampled RSS,
  not evidence of zero allocation.
- **Source-confirmed mechanism, 2026-11-16:** gfosd constructs
  `quad_form(x, P)` from a sparse matrix without declaring its known curvature.
  CVXPY's sparse `is_diagonal` implementation materializes the off-diagonal
  matrix with `toarray()`. This code is present in the inspected local CVXPY
  1.8.1 installation and the published 1.9.3 source. When this check is reached,
  the dense array requires $O(N^2)$ storage, with additional comparison
  temporaries, where $N$ is the stacked optimization-variable dimension rather
  than the raw acquisition sample count. Exposure depends on the curvature-check
  path and dependency versions. The concavity query also matters: checking
  whether $P\preceq0$ tests $-P$ for positive semidefiniteness and can reach the
  dense path even when $P\succeq0$ is cheaply certified.
- **Native modeling requirement:** express a known squared-norm penalty
  $\|Lx\|_2^2$ directly with `sum_squares(L @ x)` and retain sparse operators
  where the model supplies them, rather than unnecessarily forming
  $P=L^T L$. When an explicit quadratic form is appropriate, use `psd_wrap(P)`
  or `assume_PSD=True` only with a construction establishing $P\succeq0$ and
  validated parameter domains, including nonnegative penalty weights. These
  annotations assert curvature; they do not project or repair an indefinite
  matrix. Preserve all agreed costs, constraints, normalization, and solver
  options. Native CVXPY and DPP alone do not establish sparse compilation, and
  avoiding this allocation does not guarantee linear memory use by the solver.
- **Released-code mitigation, separate disposition:** assess a narrowly scoped
  gfosd PSD annotation or an upstream sparse-aware CVXPY correction and an
  appropriate dependency release for affected users. Verify the applicable
  construction and versions before recommending either fix. This compatibility
  decision does not restore OSD as SDT's modeling direction or require delaying
  native migration. A global runtime monkeypatch is not the proposed supported
  SDT solution. Upstream edits, dependency changes, and releases require their
  own implementation scope.
- **Sequence and boundaries:** begin with bounded memory verification of the
  already migrated SD-01 constrained filter and clipping path, then apply the
  requirement during subsequent native-model checkpoints. Keep this distinct
  from SD-06's repeated-construction optimization and LFA's soiling-dictionary
  replacement. Do not reopen accepted model choices or change clipping
  thresholds to reduce memory. Decide any released-code mitigation separately.
- **Proposed verification:** use deterministic inputs at increasing, bounded
  sizes in fresh processes. Specify memory/time limits before running; do not
  reproduce the largest reported allocation solely to confirm the diagnosis.
  Record dependency versions, solver/options, model dimensions and sparse
  nonzero counts, absolute peak RSS and baseline-relative increase, and the
  measurement method/resolution. Distinguish construction, curvature checking
  and canonicalization, numerical solution, and repeated solves; evaluate the
  first compilation separately from cached re-solves. Check that the affected
  sparse path avoids unnecessary dense materialization and compare objectives,
  feasibility, and relevant fitted quantities against the same mathematical
  model. Include the actual 5,000-point clipping case only within the agreed
  resource budget. Do not require bitwise identity for nonunique optima or claim
  a universal speedup from one record. Coordinate numerical checks with QA-04;
  any CI regression should be bounded and should not depend on reproducing an
  out-of-memory termination.
- **References:** [CVXPY 1.9.3 linear-algebra utilities](https://github.com/cvxpy/cvxpy/blob/v1.9.3/cvxpy/utilities/linalg.py),
  [CVXPY 1.9.3 quadratic-form implementation](https://github.com/cvxpy/cvxpy/blob/v1.9.3/cvxpy/atoms/quad_form.py).

## 3. Analysis algorithms

### `solardatatools/algorithms/capacity_change.py`

#### CAP-01 — Reported holdout error is training error [P2, closed]

**Disposition, 2026-12-30.** Commit `34234c7` removed the unused random split
from `CapacityChange.optimize_weight`. Both former masks contained the same
observations. The sweep now reports the in-sample mean absolute residual in
`train_error` and plots it relative to its maximum over the grid. The first
slot of the five-tuple, `holdout_error` and `test_error` are all `None`.
A fixed weight leaves `train_error` unset.

The [capacity tests](../tests/solardatatools/test_capacity_change.py) cover
the masks, metric, plot, fixed-weight behavior and structural screening.
Independent comparisons on two 366-day records preserved the selected
weights, fitted components and labels. CAP-02 remains open for reference
endpoint verification.

#### CAP-02 — Check the constant-component endpoint of the capacity weight grid [focused review]

- **Owner scope clarification, 2026-10-21:** the capacity detector is the
  intended Tier-3 archetype. Preserve its component-informed screening and
  selection of the smallest weight satisfying the criteria. Review concrete
  implementation or reporting defects without introducing a new selection
  framework or sweeping changes to the thresholds.
- **Location:** `optimize_weight`, approximately lines 165–181; label extraction
  around lines 99–103.
- **Existing design:** screen candidates using fit improvement, jump count,
  and minimum jump amplitude, then choose the smallest qualifying weight.
  Current thresholds are a fit-error ratio at most 0.98, strictly fewer than
  five detected jumps, and minimum detected jump magnitude at least 0.075 log
  units. The minimum jump magnitude is the principal structural criterion
  identified in the source comments. These component checks implement the
  intended Tier-3 approach; reconstruction error is one screening condition.
- **Corrected mathematical interpretation:** the TV penalty has a finite
  critical weight above which the capacity component is constant. An explicit
  constant-component constraint is not necessary to obtain this solution. The
  present implementation assumes that the chosen grid reaches this regime
  without calculating or checking the threshold. The owner expects its upper
  endpoint is already sufficient. No failure of that assumption has been
  demonstrated; this item is a bounded verification opportunity, not evidence
  that the selector or its capacity labels are incorrect.
- **Cheap certificate for a convex subproblem:** retain the current scaling

  $$
  \frac{1}{T}\sum_{t\in\mathcal{K}}|r_t|
  +\frac{w_2}{T-1}\sum_{i=0}^{T-2}a_i|(Dc)_i|
  +g(\theta,\beta),\qquad a_i>0.
  $$

  For a constant-capacity optimum, let $p$ be a residual-loss subgradient that
  satisfies the remaining stationarity conditions. Then $p_t=0$ off $\mathcal{K}$,
  $|p_t|\leq 1/T$, and $\mathbf 1^T p=0$ because the capacity level is free.
  The first-difference KKT condition gives the sufficient weight

  $$
  \overline w_2=(T-1)\max_{0\leq i<T-1}
  \frac{\left|\sum_{t=0}^{i}p_t\right|}{a_i}.
  $$

  It takes linear time to evaluate once a suitable dual certificate is available.
  With absolute residual loss, certificates can be nonunique, so an arbitrary
  certificate provides a sufficient threshold, not necessarily the smallest
  critical weight. A conservative bound requiring no solve follows by replacing
  the numerator with $\min(n_i,m-n_i)/T$, where $m=|\mathcal{K}|$ and $n_i$ counts
  admitted observations through index $i$. With full observation and $a_i=1$,
  this gives $(T-1)\lfloor T/2\rfloor/T$. Such a bound can be loose; failing to
  exceed it does not establish that the current grid endpoint is insufficient.
  These certificates concern fixed positive IRL1 weights; account for the
  actual initialization and weight updates when using them for the full routine.
- **Endpoint decision, 2026-11-11:** automatic capacity and time-shift weight
  searches must verify that the upper endpoint yields a constant step
  component. Retain the existing grid when it is sufficient; extend its upper
  range only if needed, with a bounded extension and the added weights reported.
  This establishes the reference for the 2% fit-improvement screen without
  changing the component screening criteria or smallest-qualifying-weight rule.
- **Proposed endpoint procedure:** inspect the accepted upper-endpoint fit
  using a documented, validated numerical constancy tolerance. Check the
  component's variation over the full model grid; absence of jumps above the
  physical screening threshold or equality of reported labels is not a
  constancy certificate. If the component is constant, reuse that fit and its
  diagnostics. An applicable dual certificate from that accepted solve may
  supplement the check without another fit; computing the exact critical
  weight is not required by this decision. Otherwise, evaluate larger weights
  within a specified extension budget and stop once a usable constant-component
  reference is established. The extension rule, budget, and numerical tolerance
  remain implementation specifications to validate. Each added weight follows
  the same IRL1 initialization/reset, acceptance, screening, and diagnostic
  rules as the original candidates. Report the original grid, added weights,
  reference weight, constancy check, and extension termination.
- **Reference-error contract:** use the residual error of the accepted
  constant-component reference, evaluated with the same observation mask and
  model settings as the candidates. The current capacity source uses
  `max(train_r)`; do not assume this equals the verified endpoint's error,
  particularly along a nonconvex IRL1 path. Bind the denominator to the verified
  reference explicitly. Preserve the existing residual metric and 2% criterion.
  For an accepted constant reference with zero residual error, use the
  constant-component fallback: no candidate can improve a nonnegative error
  below zero. Do not divide by zero. Make `plot_weight_optimization` use this
  same verified reference instead of independently normalizing by the largest
  recorded error; display the zero-error case without a misleading ratio.
  The comment's "no more than five" wording should also be reconciled with the
  retained implemented strict jump-count bound.
- **Numerical search failures:** apply SD-04's decision to continue over usable
  candidates and report failed weights. Verify that the intended reference and
  fallback estimate are usable; omitting a failed endpoint must not silently
  substitute a fit with a different reference meaning or imply no capacity
  changes. A failed numerical solve does not establish that its weight is too
  small. If bounded extension ends without a usable constant reference, return
  an unsuccessful selection result with that reason and retain available
  candidate diagnostics. Do not report the no-change fallback in this case.
  This is failure handling for the existing selection design.
- **Proposed verification:** compare the certificate with the onset of constant
  capacity on representative cases, using the actual mask, normalization, and
  IRL1 weights. Distinguish mathematical threshold conditions from numerical
  solver tolerances. Verify that a sufficient existing endpoint causes no
  extension, an insufficient one triggers bounded extension, added weights
  obey the normal candidate rules, and reference error comes from the verified
  constant fit even when it is not the largest recorded residual error. Cover
  small differences with material cumulative drift, failed endpoint solves,
  and exhausted extension budgets without a false no-change finding. This
  derivation is algebraic; no solves have been run.
  Check zero reference error and agreement between selection diagnostics and
  the public weight plot.
- **Support/label boundary:** SD-03 now fixes capacity refit support at final
  IRL1 jumps exceeding 0.001 log units, with labels formed after refitting.
  If the refit fails, form labels from the returned IRL1 component and preserve
  the explicit failed-refit diagnostic, as specified in SD-03.
  Specify candidate selection separately from this numerical support extraction.
- **Related:** SD-04 owns the agreed IRL1 changes, SD-05 preserves objective
  normalization, and SD-06 owns reuse of the selected full-data candidate.
  These accepted changes remain separate from the preserved selection design.

### `solardatatools/algorithms/clear_sky_detection.py`

#### CLEAR-01 — Dynamic programming does not recover a minimum-cost path [P1]

- **Completion:** `7a1927f` implements independent daylight-segment traceback
  through `DataHandler.detect_clear_sky`. Graded costs are the default.
  `state_cost="binary"` retains the historical costs used in the example below.
  See `9b50945` for documentation and the demo, and Section 9 for verification.
- **Original finding:** `ClearSkyDetection.find_optimal_path` selected the
  minimizer of each prefix cost independently and omitted traceback from the
  terminal minimum. With `sig=[0,1,1]`, unit quantile estimates, and the
  historical binary defaults, the emission losses are

  $$
  L=\begin{bmatrix}0&1&1\\1&0&0\end{bmatrix}.
  $$

  The old sequence $(0,0,1)$ costs $5$, while $(1,1,1)$ costs $1$.
- **Correction:** retain predecessor states and backtrack from a terminal
  minimizer within each contiguous daylight segment.
- **Public-wrapper finding, 2026-11-11:** `DataHandler.detect_clear_sky`
  optimized first and then overwrote nighttime states with zero. In the
  example above, overwriting the first entry of the optimal path gives
  $(0,1,1)$ at cost $4$ under the historical continuous objective, although
  the forced-night feasible path $(0,0,0)$ costs $2$. Traceback alone would
  have left this error in the wrapper.
- **Owner decision, 2026-11-11:** optimize each contiguous daylight segment
  independently. Exclude nighttime from the transition model and report it as
  non-clear. Do not impose transitions across night or enter/leave penalties
  to an artificial nighttime state. Each daylight segment has its own terminal
  minimization and traceback. This supersedes continuous forced-night
  optimization as a proposed alternative; post-hoc editing of a continuous
  unconstrained optimum is not the selected objective.
- **Owner decision, 2026-11-24:** any minimum-cost path is acceptable. Use
  state 0 to break ties between predecessors and between terminal states.
  Keep the wrapper's quantile and loss-correction prerequisites. Use supplied
  quantiles to verify the all-night case.
- **Verification:** wrapper tests compare short binary sequences with
  exhaustive enumeration, including ties and asymmetric transition costs.
  They cover independent daylight segments, a one-sample segment, nighttime
  outputs, and an all-night mask.

### `solardatatools/algorithms/clipping.py`

#### CLIP-01 — Reusing the detector reuses a stale fitted CDF [P2]

- **Status, 2026-11-16:** complete in `574b6ab`, the SD-01 constrained-filter
  checkpoint. A repeat fit matches a fresh detector given the same data and
  weight. A failed repeat leaves clipping results unavailable.
- **Location:** `pointmass_detection`, approximately lines 138–144.
- **Finding:** later calls replace `self.y_param` and `self.weight` but do not
  recompute `self.y_hat`. These assignments do not update and solve an optimization
  problem. Detection can therefore use the old fit while exposing a new empirical
  CDF.
- **Proposed correction:** retain actual data/weight parameters and the CVXPY
  problem, update them, solve, and replace the extracted CDF. Rebuild when the
  problem dimensions or structural choices change. SD-06 covers the workspace;
  SD-01 covers the public weights currently dropped by the MOSEK route.
- **Proposed verification:** compare a reused detector on a second dataset/weight
  with a fresh detector on that same dataset/weight.

#### CLIP-02 — The detector reports a weakly supported lower clipping level

- **Evidence from the PV fixture:** the detector reports a lower candidate at
  96.18% of the overall maximum. Four nearby days barely clear the daily
  near-maximum energy threshold. The owner identified this candidate as a
  false positive. The upper candidate at 99.98% is supported by 19 flagged
  days. Both candidates reproduce after the native filter migration.
- **Follow-up:** review the evidence required to report a clipping level,
  including cases with one supported level and cases with multiple supported
  levels. Keep the fixture as an example for that review.

### `solardatatools/algorithms/dilation.py`

#### DIL-01 — Heatmap unit conversion mutates stored signals [P1]

- **Completion, 2026-12-03:** `1895ec4` converts watts to kilowatts out of
  place in `Dilation.plot_heatmap`, consistent with DH-01.
- **Original finding:** in-place division of reshaped views repeatedly scaled
  the stored signal and could also modify the handler matrix through shared
  storage.
- **Verification:** `test_dilation_heatmap_preserves_watt_values` plots twice
  in each space and checks displayed values, kW labels, both stored signals,
  and the shared handler matrix. Section 9 records the downstream checks.

### `solardatatools/algorithms/loss_factor_analysis.py`

#### LFA-01 — Annual-rate input and output maps are inconsistent [P2]

- **Locations:** fixed-rate construction near line 516; rate extraction near
  lines 204–207; final fit after Monte Carlo estimation.
- **Finding:** construction sets daily log slope
  $\beta=r/(100\cdot365)$, but extraction returns

  $$
  \widehat r=100\bigl(1-\exp(-365\beta)\bigr).
  $$

  Thus `deg_rate=-10` returns approximately $-10.517\%$/yr. For the linear model,
  the Monte Carlo median is also transformed when imposed in the final fit.
- **Scope distinction:** correcting this annual-rate conversion is separate from
  replacing the current median of overlapping annual changes with an endpoint
  chord. They agree for a linear log trend after consistent annualization, but
  generally differ for a nonlinear trend. LFA-08 owns the agreed estimand
  change; LFA-09 owns its interaction with the nonlinear tail and fixed-rate API.
- **Conversion contract and annualization decision, 2026-10-22:** use
  $P=365.2425$ days per year consistently. With $\beta$ the log slope per day,
  use the exact inverse maps

  $$
  \beta=\frac{\operatorname{log1p}(r/100)}{P},\qquad
  r=100\operatorname{expm1}(P\beta).
  $$

  Require finite $r>-100\%$, with negative values denoting decline. This year
  length matches the seasonal model and the inspected RdTools log-rate
  extractor. For sample spacing $\Delta$ days, a coefficient expressed per
  sample is $\Delta\beta$. Use the same documented constant in fixed-rate
  construction, overall-chord extraction, the median annual-change comparison,
  sampling summaries, and reporting.
- **Proposed verification:** fixed-rate round trips, a known exponential trend,
  flat and near-zero rates, and invalid-domain inputs. Verify that the chord and
  annualized 365-day-lag comparison agree for a linear log trend using the same
  $P=365.2425$. Preservation of a selected
  rate by the existing fixed-rate mechanism is a requirement for
  `deg_type="linear"`. Under the decision in LFA-09, nonlinear models reject
  fixed-rate input; verify that rejection and the freely fitted nonlinear path.

#### LFA-02 — Sensitivity percentiles are labeled as confidence bounds [P2]

- **Locations:** sampler near lines 135–140; plot near lines 390–392; report text
  in `data_handler.py`.
- **Finding:** the sampler varies quantile level, soiling stiffness, and retained
  observations. Its empirical percentiles describe sensitivity under those
  perturbations. Stabilization of the percentiles does not establish nominal
  confidence coverage.
- **Proposed correction:** label the output as a central 95% parameter/subsample
  sensitivity interval and document the perturbation distribution. Separate
  structural sensitivity analysis from uncertainty analysis conditional on a
  selected model, retaining component-level outputs for inspection.
  **Owner decision, 2026-10-22:** replace random soiling-stiffness perturbations
  with the RdTools component-based selection and post-selection refinement
  workflow (LFA-06), validated under SDT's retained quantile loss. Preserve SDT's
  quantile configuration and observation subsampling. Select the soiling model
  and weight once at the configured quantile and base observation mask, and hold
  that selection fixed across draws. Report the resulting sensitivity as
  conditional on that selection; it does not include variability from repeating
  the selection procedure.
  Changing rate extraction to a chord does not turn these percentiles
  into calibrated confidence bounds. A confidence claim requires a separately
  justified and calibrated inferential procedure; developing that procedure is
  a separate scope decision. RdTools alignment does not by itself adopt its
  resampling procedure or establish coverage for this model.
  Under LFA-04's headline-rate decision, report these percentiles with the
  separately named sensitivity median; do not relabel them as confidence bounds
  for the final-fit headline rate, or shift them to be centered on that rate.
  Update the ambiguous legacy `degradation_rate_lb`/`degradation_rate_ub`
  presentation and document the replacement sensitivity-result access.
- **Proposed verification:** consistent terminology in reports, plots, docstrings,
  and user guidance. Do not treat a wording correction as validation of coverage.

#### LFA-03 — Monte Carlo reconstruction loses resolved configuration [P2]

- **Locations:** `__init__`, approximately line 59; sampling problem construction,
  approximately lines 146–156.
- **Finding:** `user_settings` contains only supplied `kwargs`, but sampling
  indexes defaulted names unconditionally. Direct use
  `LossFactorAnalysis(y).estimate_degradation_rate()` raises a missing-key error.
  The `DataHandler` route supplies these defaults and avoids that specific failure.
  Sampling also drops an explicitly supplied `weight_deg_nonlinear`.
- **Proposed correction:** retain a complete resolved configuration and override
  only the intended sampled parameters. Ensure temporary observation-mask changes
  are restored on failure. Preserve SDT's quantile loss configuration throughout
  soiling selection, refinement, sampling, and final fitting; keep sampled
  quantile levels distinct from the configured final-fit level. Track the
  selected soiling model/weight explicitly rather than inheriting stale state
  or continuing the removed random stiffness draws (LFA-06/LFA-07).
  Reset adaptive interval weights for each draw before its uniform-L1 fit and
  two refinements; numerical warm starts must not carry another draw's penalty
  weights into this estimator.
- **Proposed verification:** direct default construction, explicit nonlinear
  settings, and failure-path restoration of the original mask/configuration.
- **Related:** LFA-10 defines sampling-budget validation and termination results;
  retain that resolved configuration with the model settings.

#### LFA-04 — Repeated uncertainty estimation fixes the previous rate [P2]

- **Location:** implicit Monte Carlo rate inheritance in `make_problem`,
  approximately lines 483–486.
- **Finding:** a second estimation call inherits the previous Monte Carlo rate
  during each sample, fixing linear degradation rather than estimating it. The
  rate-mapping discrepancy in LFA-01 can compound the effect.
- **Final-linear-fit decision, 2026-11-11:** after sensitivity sampling
  stabilizes, or exhausts its budget with at least twenty successful draws,
  when no user-supplied fixed rate takes precedence, fix the final full-data
  linear degradation rate to the median of that run's sampled endpoint-chord
  rates. For successful sampled rates $r^{(j)}$, set
  $$
  r_{\mathrm{final}}=\operatorname{median}_j r^{(j)},\qquad
  \beta_{\mathrm{final}}=
  \frac{\operatorname{log1p}(r_{\mathrm{final}}/100)}{365.2425}.
  $$
  Apply this constraint explicitly in the final-fit phase, using the base
  observation mask and configured final-fit quantile. Each sensitivity draw
  estimates its linear rate freely; neither this run's summary nor a previous
  run's fitted rate may constrain those draws. Retain the selected soiling
  model/weight and final refinement workflow from LFA-06. Keep the sampled
  summary separately recorded even though the final linear rate is constrained
  to agree with it. Nonlinear final fits remain free under their agreed model
  constraints and do not receive the sampled median as fixed-rate input.
  Insufficient diagnostic samples under LFA-10 must not be silently promoted
  to a completed sensitivity summary by this rule.
- **Budget-exhaustion decision, 2026-11-11:** with at least twenty successful
  draws, use the sampled median for the final linear fit even if sampling reaches
  its budget before the statistics stabilize. Retain the computed sensitivity
  percentiles and explicitly report budget exhaustion and lack of stabilization.
  Carry that qualification into the final fitted-rate and loss reports; a
  successful constrained final fit does not establish stabilization of the
  sampled summary. Do not exceed the budget or change to a freely estimated
  final rate solely because stabilization was not reached.
- **Incomplete-sensitivity decision, 2026-11-11:** if fewer than twenty
  successful draws are available and no fixed rate was supplied, attempt the
  final full-data fit with a freely estimated linear degradation rate. Retain
  the incomplete sensitivity status, successful/failed attempt counts, and
  collected diagnostic samples. Do not constrain the fit to their provisional
  median or inherit a rate from an earlier run. Restore the base observation
  mask, configured quantile, and selected soiling model/weight as for the usual
  final fit. This applies also when no sensitivity draw succeeds, provided the
  required base configuration and model selection are available; missing
  prerequisites still follow DH-07's stage-continuation contract.
  A successful final fit may supply loss attribution and its fitted rate,
  explicitly identified as freely estimated after incomplete sensitivity.
  That success does not complete the sensitivity analysis or create its normal
  summary/bounds. If the final fit also fails, retain both stages' diagnostics
  and the samples already collected, with final losses unavailable.
- **Resolved linear final-fit outcomes, absent a supplied fixed rate:**

  | Sensitivity outcome | Final linear rate | Sensitivity reporting |
  | --- | --- | --- |
  | At least twenty successful draws; stabilized | Fixed to sampled median | Summary with stabilization recorded |
  | At least twenty successful draws; budget exhausted before stabilization | Fixed to sampled median | Median and percentiles retained; explicit budget-exhausted/not-stabilized warning |
  | Fewer than twenty successful draws | Freely estimated on the full data | Incomplete diagnostic result; no normal sensitivity summary |

  These outcomes preserve the separate final-fit success/failure status and
  LFA-02's sensitivity interpretation; neither sample count nor stabilization
  establishes confidence coverage.
- **Headline-rate decision, 2026-11-11:** the headline `degradation_rate` is
  the accepted final fit's overall endpoint-chord rate under LFA-08, including
  its agreed reporting interval, annualization, and nonlinear cumulative-minimum
  reporting transform. Report the median across sensitivity draws and its
  percentiles separately. Also keep the final fit's median annual-change
  comparison separately named; it is not the sensitivity median. For nonlinear
  fits, these quantities can differ and must not overwrite each other. For a
  linear final fit constrained to the sampled median, verify their agreement
  without collapsing the separate results or their provenance. If no accepted
  final fit is available, mark the headline unavailable and retain any available
  sensitivity summary in its own result; do not silently substitute that summary
  or an earlier run's headline. Apply this reporting contract to the analysis
  result, DataHandler summaries, plots, and migration guidance.
- **Proposed correction:** separate the sampling/estimation phase from the final
  fit. Pass the agreed final linear rate explicitly rather than inferring it
  from mutable object history in the problem builder. Only the linear model
  may impose a chosen fixed rate; the nonlinear final fit remains free under
  its model constraints, as decided in LFA-09. Remove implicit inheritance of
  a Monte Carlo summary as a nonlinear `deg_rate` input.
  Keep the Monte Carlo rate summary and the final
  fitted rate as distinct results so one cannot silently overwrite the other.
  Record whether the final rate was constrained or freely estimated. Document
  repeated-call semantics explicitly and map any retained `degradation_rate`
  attribute to the final-fit headline defined above. Distinguish the median across
  Monte Carlo chord estimates from the within-fit median annual-change
  comparison retained in LFA-08.
- **Proposed verification:** compare repeated estimation with a fresh instance
  under controlled random inputs; inspect which components are fixed in each
  phase. Verify that successful linear draws estimate rates freely, the final
  linear fit uses the median of the current run's sampled annual rates with the
  exact inverse conversion, and extraction recovers that imposed rate to
  numerical accuracy. Check explicit caller-rate precedence, restored base
  masks and quantile settings, and rejection of an implicit summary constraint
  in the nonlinear path. Final loss estimation must preserve the recorded
  Monte Carlo summary and expose any distinct final fitted rate; unsuccessful
  final fitting must not erase a valid sampled summary. For zero, one, and
  nineteen successful draws, verify a free-rate final-fit attempt, restoration
  of base settings, and persistent incomplete-sensitivity reporting whether
  that final fit succeeds or fails. For at least twenty successful draws, cover
  both stabilization and budget exhaustion without stabilization; both use the
  sampled median, and the latter retains its warning and sensitivity percentiles
  through final fitting and reporting. Verify that the final fit
  does not become another sensitivity sample or change the recorded draw counts.
  Include a nonlinear case with distinct final-fit chord, sensitivity median,
  and within-fit median annual change; verify that all are retained with their
  correct labels and that the headline is the final-fit chord. Verify an
  unavailable headline after final-fit failure without loss of a usable
  sensitivity summary or reuse of a stale headline.

#### LFA-05 — Input dtypes, observation masks, and label indexing are inconsistent [P2]

- **Locations:** constructor around lines 47–56; energy totals around line 209;
  capacity-label basis around lines 537–540; `model_wrapper` around lines
  560–574 and `attribute_losses` around lines 620–653.
- **Findings:**
  - Integer energy is preserved in `log_energy`, which cannot safely represent
    NaNs or real logarithms.
  - Missing energy passes `~is_zero` and enters totals, invalidating attribution.
  - Documented integer outage flags are complemented before Boolean conversion:
    `0/1` becomes `-1/-2`, both truthy, so exclusion is ineffective.
  - The same `use_ixs` mask controls fitting, energy totals, and the binary outage
    factor. Consequently, finite positive energy on a flagged day is dropped
    from both totals and the final Shapley-model production.
  - Integer capacity labels are used directly as basis-column indices despite
    allocation by the number of unique labels; labels such as `{1,2}` fail.
  - `DataHandler.make_filled_data_matrix` integrates filled power into
    `daily_signals.energy`, which `run_loss_factor_analysis` passes to LFA.
    That vector alone does not identify measured production, filled values,
    or observation coverage. The whole-day gap policy cannot be enforced
    reliably without this provenance at the public boundary.
  - The absolute near-zero test `np.isclose(energy_data, 0, atol=0.1)` changes
    admission under a unit conversion: 50 Wh is admitted while the equivalent
    0.05 kWh is classified as zero. This is separate from the dtype defect.
- **Partial-day accounting decision, 2026-11-11:** accounted daily production
  is the integral of reported finite power samples, with missing sampling
  intervals contributing zero. Keep energy integrated from filled power as a
  distinct, labeled estimate. Preserve the original missingness and coverage;
  assigning zero for accounting does not turn a missing sample into a measured
  zero. Use the declared interval/integration weights and units consistently
  through clock correction and daily aggregation. This extends the existing
  gap-as-zero convention to partially observed days.
- **Fitting-input decision, 2026-11-11:** retain energy integrated from filled
  power for fitting on days admitted by the existing quality/outage flags.
  Represent this fitting vector separately from observed-only accounted energy,
  and retain observation coverage. Do not introduce artificial downward fit
  deviations by assigning zero to missing intervals in an otherwise admitted
  day. Flagged positive days remain excluded from fitting but included in
  accounting as previously agreed.
- **Partial-day factor decision, 2026-11-11:** on an admitted partial day with
  positive filled energy, let $E_t^{\mathrm{obs}}$ be observed-only accounted
  energy, $E_t^{\mathrm{fill}}>0$ the filled fitting energy, and $q_t>0$ fitted
  production before weather and outages. Use

  $$
  o_t=\frac{E_t^{\mathrm{obs}}}{E_t^{\mathrm{fill}}},\qquad
  w_t=\frac{E_t^{\mathrm{fill}}}{q_t}.
  $$

  Thus $q_to_tw_t=E_t^{\mathrm{obs}}$. Filling must preserve reported
  nonnegative samples and add only nonnegative production at missing entries,
  giving $0\leq E_t^{\mathrm{obs}}\leq E_t^{\mathrm{fill}}$ and
  $0\leq o_t\leq1$. The deficit assigned to missing intervals enters the
  outage factor; the filled-energy discrepancy remains in the weather/residual
  factor. This is the agreed accounting convention, not evidence that the
  missing production was physically zero. Flagged days retain their separate
  bounded-outage rule below, and fully missing days retain $o_t=0$, $w_t=1$.
- **Measured-zero decision, 2026-11-11:** exclude a genuinely measured-zero
  day from the log fit and use $o_t=0$, $w_t=1$, even without an outage flag.
  Preserve its measured-zero status separately from missing measurements.
  This makes the zero-production treatment explicit without inferring that
  absent measurements are observed zeros.
- **Admission decision, 2026-11-11:** remove the unit-dependent `0.1`
  near-zero cutoff. Admit finite, strictly positive fitting energy subject to
  the existing quality/outage flags; exclude exact zeros from the log fit.
  Do not introduce another low-energy threshold in this correction. An
  additional physical threshold would require a separate model specification.
  Positive reported production remains in accounting regardless of fit
  admission, preserving the flagged-positive-energy rule.
- **Owner accounting clarification, 2026-10-22:** preserve the convention of
  treating missing-energy gaps as energy not produced relative to the modeled
  baseline and including those gaps in the outage factor for Shapley attribution.
  Keep the baseline on those dates; use zero accounted production there. This
  is a third convention, distinct from omitting missing dates from accounting or
  substituting model-imputed production. It does not supply zero-valued
  observations to the log-domain fit.
- **Flagged-production decision, 2026-10-22:** retain finite positive reported
  energy in totals even when `outage_flags=True`, while excluding that day from
  fitting. The zero-production accounting convention applies to missing energy;
  an outage flag does not override an available positive energy measurement.
  Preserve the measured value and the flag as separate inputs.
- **Attribution contract:** encode each missing date with outage factor
  $o_t=0$ when that factor is active in the Shapley model. Retain the existing
  allocation of interactions among factors; do not add the gap's entire baseline
  deficit to the outage attribution after the Shapley calculation. Distinguish
  missing measurements from measured zeros in the input masks and document that
  the outage bucket includes unobserved production assigned zero by convention.
  This accounting assumption does not establish that a physical outage occurred.
  The degradation-rate reporting span in LFA-08 is unchanged.
- **Flagged-day factor decision, 2026-10-22:** adopt a bounded outage factor
  with excess production assigned to the weather/residual factor. For a flagged
  day with finite reported energy $E_t\geq0$, let $q_t>0$ be fitted production
  before weather and outages, and define the factors below. At the handler
  boundary, $E_t$ means the observed-only accounted energy specified above,
  not the filled fitting vector.

  $$
  u_t=E_t/q_t,\qquad o_t=\min\{1,u_t\},\qquad
  w_t=\max\{1,u_t\}.
  $$

  Thus $q_to_tw_t=E_t$: shortfalls enter the outage factor, and production above
  $q_t$ enters the weather/residual factor. For missing energy use $o_t=0$ and
  $w_t=1$, retaining the modeled baseline. This supersedes the proposed unbounded
  outage ratio with neutral weather. Clipping that ratio while keeping weather
  neutral would fail to reproduce reported energy.
  Construct the accounting factors from the final fit and hold them fixed
  across Shapley coalitions. With nonnegative multiplicative factors and
  $0\leq o_t\leq1$, the outage marginal contributions are nonpositive under the
  existing signed-energy convention; excess production cannot create an outage
  gain. Preserve the usual allocation of interactions and Shapley additivity.
- **Interpretation:** this is a post-fit accounting convention. Flagged days
  remain excluded from fitting. Given $q_t$, reported production identifies only
  the product $o_tw_t$; assigning all flagged-day shortfall to the outage factor
  does not separate physical outage losses from unobserved weather effects.
  The weather/residual factor retains its residual interpretation.
- **Proposed correction:** normalize energy to floating point, define the finite
  positive observation domain, convert outage flags to Boolean, and map labels to
  contiguous internal indices. Keep the log-fit observation mask, missing-data
  mask, and outage-accounting factor explicit. Missing measurements are excluded
  from fitting but receive the owner's zero-production accounting treatment;
  preserve their missing status in the source data. Temporary subsampling
  exclusions must not become outages. Include positive reported energy on
  outage-flagged dates in the accounting domain without admitting those dates
  to the fit, using the agreed bounded outage and residual-excess construction.
- **Physical input domain, owner clarification, 2026-10-22:** negative daily
  production is nonphysical for the PV system considered here and indicates a
  serious data-validity problem addressed by upstream SDT checks and processing.
  It is not an unresolved loss-accounting choice. Withdraw the proposed option
  to reinterpret negative production as missing energy or an outage. Any check
  at the direct LFA API boundary should expose a violation of this input domain;
  it does not introduce a new accounting convention or replace upstream checks.
- **Proposed verification:** integer energy, NaN gaps, measured zeros,
  integer flags, and noncontiguous labels; check totals and attribution identities.
  Verify that gaps retain their modeled baseline, contribute zero accounted
  production through the outage factor, and never enter logarithms or contaminate
  totals with NaNs. Check Shapley additivity including factor interactions, and
  independence of outage accounting from temporary fitting-mask perturbations.
  Verify that positive energy on flagged dates is retained in totals, excluded
  from fitting, and reproduced by the combined attribution factors. Include
  flagged-day cases $E_t=0$, $0<E_t<q_t$, $E_t=q_t$, and $E_t>q_t$; verify the
  factor bounds, neutral weather on missing dates, and nonpositive outage
  attribution under the signed-energy convention. The sum of attributions must
  match the resulting accounted-energy change relative to baseline, including
  cases with excess production.
  Trace finite observations, filled values, missing intervals, and coverage
  from a public `DataHandler` call to the fit mask and accounting factors.
  Include partial days, entirely missing days, unflagged measured zeros, and
  flagged positive days. Equivalent W/Wh and kW/kWh inputs must yield the same
  admitted mask and dimensionless factors, with energy totals and attributions
  related by the declared unit conversion.
  Include positive values on both sides of the retired `0.1` cutoff in each
  unit system, together with exact zero, to verify positivity-based admission
  without accidental reintroduction of an absolute numerical threshold.
  For admitted partial days verify both energy vectors, the filling invariant,
  bounded outage factors, and exact reconstruction of observed-only energy.
  Temporary sensitivity exclusions must not change measured coverage or be
  reclassified as outages. The residual factor still depends on the fitted $q_t$.

#### LFA-06 — Replace OSD with native CVXPY and the direct RdTools soiling formulation [model/refactoring decision]

- **Locations:** imports at lines 21–23; `make_problem`, approximately lines
  447–552; custom `SetEqual` at lines 743–756; extraction around lines 199–207.
- **Finding:** this module uses `gfosd` directly, independently of the public
  decomposition dispatch. Removing `_osd_signal_decompositions.py` would leave
  its `Problem`, component classes, and custom `GraphComponent` in use.
- **Supported-interface decision, 2026-11-11:** retire the existing standalone
  soiling algorithm and direct users to the main loss-factor analysis. Withdraw
  the earlier requirement to retain a thin standalone soiling interface. Keep
  soiling model construction,
  selection/refinement, and extraction in the native LFA implementation, without
  a second estimator or separately maintained standalone defaults. SOIL-01
  through SOIL-04 record the agreed retirement and migration direction for the legacy
  API. LFA's configurable quantile loss and default $\tau=0.9$ remain unchanged;
  the question about a new standalone quantile default is withdrawn.
- **Short-record decision, 2026-11-11:** for records shorter than one year,
  warn and attempt the explicitly configured LFA model. Retain warning-and-
  continuation rather than imposing a new one-year prerequisite. Record the
  applicability warning in the returned diagnostics and reports, independently
  of verbose printing. Do not silently remove seasonality, degradation, or other
  configured components based on record length; in particular, do not import
  the retiring standalone algorithm's automatic seasonal-removal branch.
  Ordinary input/configuration requirements and solve-acceptance checks still
  apply. A successful short-record fit does not establish reliable separation
  of its components. Validate usable record lengths and observation coverage
  under the configured model; one year is a warning boundary, not an empirical
  guarantee of identifiability.
- **Dask caller correction, follow-up review:** `sdt_dask/dask_tool/runner.py`
  (around line 114) skips loss analysis whenever `num_days <= 365`, independently
  of LFA's behavior. Remove this duration-only gate so the agreed configured
  fit is attempted, with the applicability warning propagated to the per-key
  report. A genuine missing prerequisite may still cause a recorded skip;
  record length alone is not such a prerequisite. Coordinate DH-07 so warnings,
  attempted-fit failures, and available partial metrics remain distinguishable.
- **Proposed correction:** formulate the residual quantile loss, Fourier baseline,
  degradation, capacity-label effects, and constrained soiling term directly in
  CVXPY. Use expressions keyed by role rather than reversing a positional array.
  Express linear degradation as $\beta t$; fixed components can be constants or
  parameters instead of custom graph classes. Apply the conversion contract
  from LFA-01, the selected estimand from LFA-08, and the nonlinear/fixed-rate
  decisions from LFA-09 consistently during estimation and final fitting.
- **Quantile-loss requirement, 2026-10-22:** SDT retains its quantile loss and
  configuration. Preserve the configured `tau` (currently defaulting to 0.9),
  the existing loss normalization, and the current Monte Carlo quantile-level
  perturbation (uniform on 0.85–0.95), unless separately revised. The soiling
  workflow must operate within that SDT formulation; validate or recalibrate
  transferred regularization weights and screening thresholds under this loss.
  RdTools' default residual-loss configuration is not adopted.
- **Soiling-model decision, 2026-10-22:** adopt the direct, lower-memory RdTools
  convention in loss-factor analysis, replacing the sawtooth dictionary with a
  nonpositive log-soiling signal $s\in\mathbf{R}^N$. With $D$ the first-difference
  operator and $(u)_-=\max(-u,0)$ elementwise, the base convex formulation is

  $$
  s\leq0,\qquad
  \phi_s(s)=\lambda_d\|(Ds)_-\|_2+\lambda_v\|s\|_1,
  \qquad \lambda_d,\lambda_v\geq0.
  $$

  The downward-increment penalty is an unsquared Euclidean norm. Construct the
  signal, differences, and penalties directly in CVXPY, eliminating the dense
  sawtooth-dictionary construction and its basis coefficients. This is an
  accepted model change requiring appropriate testing, not an algebraically
  equivalent port of the dictionary prior. Retain the agreed residual and other
  component specifications; map or recalibrate weights against those objective
  normalizations rather than copying old dictionary-stiffness values.
- **Soiling-workflow decision, 2026-10-22:** adopt RdTools' component-based
  weight selection followed by two cleaning-interval IRL1 refinement solves,
  with validation in the SDT loss-factor model. This replaces random
  soiling-stiffness perturbations. Apply the following sequence:

  1. Solve the uniform-L1 regularization path and evaluate soiling-component
     materiality, recovery frequency, and agreement with neighboring weights.
  2. Select the smallest qualifying weight among usable, evaluated candidates.
     If an adequately evaluated path has no qualifying candidate, fit the
     structural no-soiling model ($s=0$). Apply the numerical-search distinction
     below before interpreting a missing qualification as no soiling.
  3. For a selected soiling model, keep detection and the downward-increment
     weight fixed and perform two convex refinements of the magnitude penalty.
     Recompute cleaning intervals and interval weights from the preceding
     soiling estimate for each refinement. No-soiling results skip refinement.

- **RdTools reference and validation baseline:** the inspected builder
  in `../rdtools/rdtools/signal_decomposition.py` (around lines 219–243, revision
  `d414a758ea85ae60482a931eda3efc188c3980f3`) uses this base penalty, with uniform
  magnitude weights initially. `_solve_soiling_path`, `_soiling_candidate_metrics`,
  `_soiling_interval_value_weights`, and `_refine_soiling_irl1` specify the
  reference workflow (around lines 375–568). The reference uses nine log-spaced
  downward weights from $10^{-3.5}$ to $10^{-1.5}$ and magnitude coefficient
  $10^{-5.8}$. Interior candidates require 75th-percentile log-soiling depth at
  least 0.0075, at most 30 recoveries/year, neighboring-path normalized RMS
  differences at most 0.75, and centered correlations at least 0.90. Recovery
  boundaries are upward log increments of at least 0.005. These values provide
  the starting reference for LFA validation; their adequacy under SDT's quantile
  loss is not established by validation in RdTools.
- **Numerical-search distinction, follow-up review:** qualification uses
  neighboring fits. A failed candidate or neighbor can make a screen
  unavailable rather than false. Continue with usable candidates and record
  failed weights and unavailable comparisons. A no-soiling conclusion requires
  enough valid screening evidence to reject the required candidate set;
  unavailable comparisons are not rejections. Specify this completeness check
  before implementation. If the path establishes neither a qualifying choice
  nor a valid no-soiling outcome, return a recorded selection failure and apply
  the normal dependency/continuation rules, rather than silently fixing $s=0$.
  This addresses numerical failures, not a new statistical abstention policy
  or a redesign of the agreed component-based selector.
- **Refinement contract:** for each inferred cleaning interval $\mathcal I$,
  use magnitude weights

  $$
  a_i^{(k)}=
  \frac{\epsilon}{Q_{0.75}(|s^{(k)}_{\mathcal I}|)+\epsilon},
  \qquad i\in\mathcal I,
  $$

  with RdTools' reference $\epsilon=0.01$ in log units. Replace only the magnitude
  term by $\lambda_v\sum_i a_i^{(k)}|s_i|$ for each of the two refinement solves.
  Keep the quantile loss and its level for that fit, other components, constraints,
  and selected downward weight fixed. Record completed refinements and any
  failures; retain the entire last accepted component snapshot, weights, and
  diagnostics if a refinement fails. The inspected RdTools recovery resets
  weights and solves again; do not make SDT's fallback depend on that additional
  solve succeeding. Snapshot accepted values before each attempt and never
  combine failed-solve values with components from an earlier fit. These are
  fixed post-selection refinement
  steps, distinct from the convergence-based step-selection IRL1 in SD-04.
- **Sampling decision, 2026-10-22:** perform soiling selection once per
  estimation run, at SDT's configured quantile and base observation mask. Hold
  the selected soiling/no-soiling model and regularization coefficients fixed
  across all quantile/subsample sensitivity draws. For each draw with soiling,
  start from a uniform-L1 fit at the selected coefficients, then perform the
  two interval-weighted refinements using that draw's preceding fitted signal.
  Adaptive interval weights are recomputed within each draw; they are not the
  fixed selected regularization coefficient. A selected no-soiling model stays
  at $s=0$ in every draw and skips refinement. Select afresh for an independent
  estimation run; do not reuse a previous run's selection implicitly. Preserve
  SDT's quantile/subsample procedure and the reporting interval in LFA-08.
- **Proposed verification:** compare the assembled native formulation with its
  agreed mathematical specification, component roles, observation domain, and
  rate-extraction contract. Exercise known soiling accumulation and recovery,
  no-soiling cases, missing observations, and confounding with degradation or
  capacity changes; inspect component recovery and the reported loss attribution.
  Verify selection on uniform-L1 candidates, no-soiling fallback, the interval
  weight formula, exactly two successful refinement solves when neither fails,
  failure reporting, and preservation of SDT's quantile settings. Validate the
  path range and screening thresholds under SDT's loss and normalization.
  Inject failed candidates and neighbors to distinguish unavailable screening
  from an evaluated no-soiling outcome. Exercise refinement failure and verify
  exact retention of all accepted components without an extra recovery solve.
  Verify one selection path per estimation run, fixed model membership and
  selected coefficients across draws, per-draw reset of interval weights, and
  fresh selection on a subsequent independent estimation run.
  Include short records with explicit component configurations: verify the
  applicability warning, attempted fitting without automatic component removal,
  and unchanged numerical failure reporting. Assess component recovery and
  sensitivity to observation coverage rather than treating successful construction
  as short-record validation. Preserve LFA-08's unavailable annual-change
  comparison when the reporting interval contains no complete lag pair.
  Exercise the same short-record policy through the Dask per-key path, including
  usable fits, numerical failures, and genuine prerequisite skips; duration
  must not prevent the requested attempt.
  Verify DCP/DPP and parameterized re-solves against fresh builds of the same
  formulation. Historical dictionary outputs need not match after this model
  change. Measure peak memory and construction/canonicalization/solve time on
  representative record lengths, including the removed dictionary allocation,
  before claiming an achieved performance improvement. Resolve LFA-03 through
  LFA-05 before interpreting sampled distributions. Coordinate dependency
  retirement with PKG-03.

#### LFA-07 — Sampling repeats construction and unnecessary attribution [performance proposal]

- **Locations:** sampling loop around lines 132–167; `estimate_losses` around
  lines 199–235; dictionary construction around lines 759–780.
- **Finding:** every draw rebuilds the problem and fixed dictionaries and calls
  full loss estimation, including Shapley attribution, although the retained
  sampled quantity is the degradation rate.
- **Proposed correction:** construct fixed-grid Fourier and capacity matrices
  and the direct soiling expressions once; remove the sawtooth dictionary under
  LFA-06. Parameterize the changing quantile, agreed soiling penalty coefficients,
  refinement weights, and observation mask, using combined coefficients where
  necessary to preserve DPP. Replace the old random dictionary-stiffness draws
  with the adopted selection/refinement workflow. Run selection once on the base
  data, then reuse the selected model and coefficients across draws (LFA-06).
  Each selected-soiling draw has a uniform-L1 fit and two refinement solves;
  a no-soiling draw has only its no-soiling fit. Preserve SDT's quantile
  configuration and reset per-draw adaptive interval weights.
  Extract the degradation quantity directly during sampling, using the
  common estimand and reporting interval specified in LFA-08. Perform final
  attribution after selecting the final model, unless a separately specified
  analysis actually requires attribution distributions. Keep sampling parameters
  distinct from the final fit's configuration, including fixed-rate settings
  only for linear models, and retain the separate summary and fitted-rate
  results specified in LFA-04. After stabilization or budget exhaustion with at
  least twenty successful draws and no overriding caller rate, explicitly fix
  the final linear rate to that run's sampled median under LFA-04; retain any
  lack-of-stabilization warning and do not propagate the rate constraint back
  into sampling solves.
  Respect the sampling budget and report the termination reason specified in
  LFA-10; parameterized reuse must not change those public semantics.
- **Proposed verification:** sampled estimates agree with fresh builds under
  controlled perturbations; final attribution is unchanged for the same selected
  model. Measure peak memory and construction, canonicalization, solving, and
  attribution time separately during authorized implementation validation.

#### LFA-08 — Use the endpoint chord for the overall rate and retain median annual change for comparison [estimand decision]

- **Locations:** `estimate_losses`, approximately lines 204–207; degradation
  reports and sampling outputs. Reference: `../rdtools/rdtools/signal_decomposition.py`,
  `extract_degradation_rate_log` around lines 810–895 and public rate selection
  around lines 2009–2015 at the RdTools revision recorded above.
- **Owner decision, 2026-10-22:** adopt the compound endpoint chord of the fitted
  log degradation component as the reported overall degradation rate, following
  the direction toward a unified approach with RdTools. Retain median annual
  change as a separately labeled comparison estimate. The forced flat tail is
  removed under the separate decision in LFA-09. Use the first-to-last
  admitted-observation span as the default reporting interval, fixed before
  Monte Carlo subsampling. Use $P=365.2425$ days for annualization and retain the
  365-day comparison lag with the $P/365$ log-change adjustment. Nonlinear models
  reject fixed-rate input under LFA-09; these design decisions do not authorize
  source changes.
- **Headline reporting, 2026-11-11:** apply this overall-rate extractor to the
  accepted final fit for the headline `degradation_rate`, as decided in LFA-04.
  A median across sensitivity-draw chord rates is a separate reported quantity;
  it does not replace the final-fit headline when the two differ. Retain the
  within-fit median annual-change comparison below as a third, distinct result.
- **Postprocessing decision, 2026-10-22:** adopt cumulative-minimum
  postprocessing for nonlinear monotone degradation before rate extraction.
  For the fitted log trend $\ell$, form the reporting curve

  $$
  \widetilde\ell_i=\min_{0\leq j\leq i}\ell_j.
  $$

  Use the full-model-grid convention of the inspected RdTools extractor, then
  evaluate both rate summaries over the agreed reporting interval $[a,b]$.
  Apply the same procedure to each successful sensitivity draw and the final
  nonlinear fit. For the linear model set $\widetilde\ell=\ell$; do not impose
  monotonicity through this postprocessing on a linear model that permits gains.
  Retain the solver's fitted trend and distinguish it from this reporting curve.
  This decision changes rate extraction, not the fitted decomposition or its
  Shapley factors. Label any displayed postprocessed curve accordingly and
  retain diagnostics for its difference from the fitted curve. Validate solve
  status, finiteness, and numerical feasibility before extraction; cumulative
  minima do not turn an unsuccessful solve into a valid fit.
- **Overall estimand:** let $d_i>0$ be the fitted degradation factor,
  $\ell_i=\log d_i$, $\Delta>0$ the sample interval in days, and $P=365.2425$
  days per year. For declared endpoint indices $a<b$, with duration
  $H=(b-a)\Delta$, use the reporting curve defined above and report

  $$
  r_{\mathrm{overall}}(a,b)
  =100\operatorname{expm1}\left(\frac{P}{H}
  (\widetilde\ell_b-\widetilde\ell_a)\right).
  $$

  When both grid endpoints are admitted in a daily record of $N\geq2$ samples,
  $a=0$, $b=N-1$, and $\Delta=1$,
  this is $100\operatorname{expm1}(P[\widetilde\ell_{N-1}-\widetilde\ell_0]/(N-1))$.
  The duration is $N-1$ daily intervals, not $N$ days. A linear log trend reduces
  to the rate in LFA-01. The inspected RdTools implementation uses the
  algebraically equivalent `exp(slope * T) - 1`, with `T` in samples per year;
  here `T` corresponds to $P/\Delta$. `expm1` is the proposed numerically stable
  evaluation, not a different estimand.
- **Comparison estimate, retained by owner decision:** compute median annual
  change from the same reporting curve and declared reporting
  interval $[a,b]$, with a distinct name and label in outputs and reports. For
  a positive integer lag of $L$ samples, the annualized comparison is

  $$
  r_{\mathrm{annual,med}}
  =\operatorname{median}_{a\leq i\leq b-L}
  \left\{100\operatorname{expm1}\left(
  \frac{P}{L\Delta}(\widetilde\ell_{i+L}-\widetilde\ell_i)\right)\right\}.
  $$

  **Owner decision, 2026-10-22:** retain the 365-day lag ($L=365$ on the daily
  grid) and annualize each log change with the factor $P/365$, using
  $P=365.2425$ days. Changing only the denominator in the current percentage differences
  does not implement the chord. For nonlinear trends these two summaries can
  intentionally differ; neither should silently retain the other's label or
  overwrite its value. If the declared interval contains no complete lag pair,
  report the comparison as unavailable while retaining a valid overall chord.
- **Reporting-domain decision, 2026-10-22:** use the span from the first to the
  last admitted observation. Let $\mathcal{K}_{\mathrm{base}}$ be the finite
  observations admitted by the fit's base mask before Monte Carlo subsampling;
  set $a=\min\mathcal{K}_{\mathrm{base}}$ and $b=\max\mathcal{K}_{\mathrm{base}}$.
  Require $a<b$ and finite fitted values used by the reporting transform. Both
  summaries use the reporting curve over $[a,b]$, rather than raw measurements;
  missing observations within the interval do not shorten its elapsed duration.
  The model may still extend over the full grid, but leading or trailing grid
  points outside the admitted-observation span do not extend the reporting
  duration or supply additional annual-change pairs. With the full-grid
  cumulative minimum, a leading fitted value can affect the reporting curve
  inside $[a,b]$ if the raw fitted trend has an upward numerical excursion;
  document and test that consequence of the postprocessing convention.
  Record the endpoint dates and duration, and hold them fixed across all
  parameter/subsample draws for that estimation run, even when a draw omits
  an endpoint observation. Recompute the base span for a new estimation run
  with different admitted observations. The former 90% cutoff does not define
  a reporting boundary after the tail removal in LFA-09.
- **Cross-package boundary:** agreement of extraction on the same fitted log
  trajectory does not imply agreement of fitted trajectories from different
  losses, structural priors, or masks. The cumulative-minimum convention is now
  explicitly adopted for nonlinear rate reporting. Compare packages on the same
  transformed curve and reporting interval; no runtime dependency on RdTools is
  introduced merely to share that convention.
- **Proposed verification:** check both extractors against common reference
  trajectories: a known exponential trend, a flat trend, and a nonlinear trend
  where median annual change and chord intentionally differ. Verify invariance
  of extraction under $d\mapsto c d$ for $c>0$, durations other than an integer
  number of years, and explicit missing-endpoint/invalid-endpoint handling. Use
  analytic expected values rather than only agreement between implementations.
  Verify that both summaries are retained and labeled separately, use the same
  reporting curve and declared interval, and handle an interval too short for
  the annual-change comparison. Check unchanged output for an already monotone
  trend, the cumulative minimum of a known upward numerical excursion, and
  retention of the original fitted trend. Include a leading inadmissible grid
  segment when checking the full-grid cumulative-minimum convention. Check
  exclusion of leading/trailing grid points from the reporting duration,
  preservation of duration across internal gaps, and fixed endpoint
  dates across subsampling, including draws that omit endpoint observations.
  Combine with LFA-01 round trips and LFA-04
  repeated-estimation checks.

#### LFA-09 — Remove the forced flat tail and reject nonlinear fixed-rate input [model/API decision]

- **Location:** `make_problem`, approximately lines 483–534; final model
  construction after Monte Carlo estimation.
- **Finding:** for $m=\lfloor0.9N\rfloor$, the nonlinear basis forces the fitted
  trend to be constant from index $m-1$ through $N-1$. A full-record chord
  includes this imposed plateau in its duration. For the illustrative log trend
  $\ell_i=\beta\Delta\min(i,m-1)$, that chord is

  $$
  100\operatorname{expm1}\left(P\beta\frac{m-1}{N-1}\right).
  $$

  The reported quantity therefore depends directly on the tail assumption.
  This is an algebraic illustration, not a numerical result. In addition, the
  nonlinear branch currently ignores `deg_rate`; only the linear branch uses
  the existing fixed-rate mechanism.
- **Tail decision, 2026-10-22:** remove the forced flat tail. Represent the
  nonlinear log degradation trend over the full model grid, retaining its
  non-increasing constraint, squared second-difference smoothness penalty, and
  existing initial-value anchor. Remove the reduced basis that repeats the
  value at the 90% cutoff through the end of the record. This is an explicit
  model change, separate from the conversion repair in LFA-01 and extraction
  change in LFA-08. Rate extraction uses the admitted-observation span specified
  in LFA-08, independently of the full grid used for fitting.
- **RdTools alignment checked, 2026-10-22:** at revision
  `d414a758ea85ae60482a931eda3efc188c3980f3`, the unmodified
  `../rdtools/rdtools/signal_decomposition.py` implements `trend_type='monotone'`
  with `diff(x2) <= 0` and a squared second-difference penalty in `make_problem`
  (around lines 203–210). Its optional end-drop penalty is disabled by the
  `lam_end=0.0` default in the builder and public `degradation` entry point.
  Thus the agreed trend shape and smoothness family match that default monotone
  formulation. This does not assert identical weights, component-level offsets,
  residual losses, or fitted decompositions across packages.
- **Fixed-rate decision, 2026-10-22:** reject any supplied non-`None` `deg_rate`
  when `deg_type="nonlinear"`, with a clear argument error before solving.
  Nonlinear estimation with `deg_rate=None` remains supported. The final
  nonlinear fit is free under the agreed monotonicity, smoothness, and anchor
  constraints; its endpoint chord is extracted after fitting. Do not implicitly
  pass a Monte Carlo summary into `deg_rate` when constructing that final fit.
  Retain the summary and the final fitted rate separately (LFA-04). Document
  rejection of this formerly ignored input in the migration guide.
- **Proposed verification:** use an agreed trajectory that continues declining
  in the final 10% to verify removal of the forced plateau and preservation of
  monotonicity, the initial anchor, and the smoothness penalty over the full
  model grid. Verify the selected reporting interval. For linear models, verify
  exact rate preservation; for nonlinear models, verify rejection of supplied
  fixed rates and successful construction with `deg_rate=None`, including after
  Monte Carlo sampling and on repeated estimation. Keep Monte Carlo summaries
  and final fitted rates distinct and prevent inheritance of a prior fitted
  rate during repeated estimation.

#### LFA-10 — The sampling limit is exceeded and termination is not distinguished [P2]

- **Location:** `estimate_degradation_rate`, approximately lines 168–196.
- **Finding:** the loop requires twenty draws before checking `max_samples`,
  then checks `counter > max_samples`. If draws otherwise succeed,
  `max_samples=1` permits twenty draws; limits of at least twenty can be exceeded
  by one when stabilization has not occurred. Returned sampling metadata does
  not distinguish stabilization from budget exhaustion.
- **Owner decision, 2026-10-22:** allow positive budgets below twenty for
  diagnostic runs, with results explicitly marked incomplete. Do not reject
  such budgets or exceed them to satisfy the usual minimum draw count.
- **Failed-draw decision, 2026-10-22:** count every attempted sensitivity draw
  toward `max_samples`, including a numerical failure that prevents a valid fit.
  Record the failure, exclude it from statistics, and continue within the
  remaining attempt budget. Do not launch replacement draws beyond that budget.
- **Final-fit continuation decision, 2026-11-11:** fewer than twenty successful
  draws leave sensitivity incomplete, but do not by themselves prevent final
  loss estimation. With no supplied fixed rate, attempt the free-rate full-data
  linear fit specified in LFA-04. Report its outcome separately from sensitivity
  completeness; retain all draw diagnostics and do not promote provisional
  running statistics to a normal summary. This final fit is not an additional
  sensitivity draw and does not alter the sampling budget or counts.
- **Budget-exhaustion decision, 2026-11-11:** if the budget ends with at least
  twenty successful draws before stabilization, retain the sampled median and
  computed sensitivity percentiles with an explicit budget-exhausted and
  not-stabilized warning. Use that median in the final linear fit under LFA-04,
  absent an overriding caller rate. Do not relabel this termination as
  stabilized, exceed the budget, or discard the available sensitivity summary
  merely because its stopping criterion was not met.
- **Proposed correction:** validate a positive integer budget and enforce its
  bound before starting another attempt. Track attempted, successful, and failed
  draw counts separately, with failure reasons and sampled settings retained.
  Retain twenty successful draws as the
  minimum for the normal sampling summary and stabilization checks. With fewer
  draws, return the collected samples and an explicit incomplete-result status;
  any displayed running statistics are provisional diagnostics, not the normal
  summary. Report successful draw count and termination reason, and distinguish
  insufficient draws from budget exhaustion after the minimum was reached but
  before stabilization. Preserve LFA-04's separation of sampled summaries from
  fitted rates; an incomplete diagnostic result must not masquerade as a completed
  summary or silently inherit a previous run's estimate.
  Failed attempts do not enter the minimum successful-draw count, running
  quantiles, or stabilization window; repeated failures cannot count as unchanged
  statistics and trigger stabilization. Restore the base observation mask and
  configuration after each attempt (LFA-03), and never reuse stale solver values
  as a successful draw. If no draw succeeds, return the failure record and an
  incomplete result without fabricated numerical summaries.
  This continuation policy concerns numerical draw failures, not suppression of
  invalid configuration or programming errors. A valid preceding fit retained
  under LFA-06's reported refinement fallback is distinct from a draw with no
  valid fit; preserve the refinement diagnostics. The budget counts sensitivity
  draws, not each convex solve within selection or refinement (LFA-07).
  Stabilization and the twenty-draw minimum remain numerical procedure rules,
  not evidence of confidence coverage (LFA-02).
- **Proposed verification:** controlled sequences with budgets below, at, and
  above twenty; stabilization at the budget boundary; a sequence that never
  stabilizes; and failed draws under the selected policy. Assert both counts
  and reported reasons. Verify that a one-draw budget yields at most one draw,
  retains its diagnostic output, and reports incomplete results without a normal
  summary or stabilization claim. Verify the nineteen/twenty-draw boundary and
  fresh diagnostic state after an earlier full run. Include intermittent and
  all-failed draws; verify that attempted = successful + failed, attempted never
  exceeds the budget, only successful draws enter statistics, and failures
  cannot trigger stabilization or contaminate the next draw's state. For a
  budget-exhausted run with at least twenty successes and no stabilization,
  verify retained percentiles, the median-constrained final linear rate, and
  persistent warning/termination metadata. Coordinate
  configuration/restoration with LFA-03 and construction/solve accounting with
  LFA-07.

### `solardatatools/algorithms/quantile_estimation.py`

**Owner decision, 2026-10-22:** move the required `spcqe` quantile functionality
into native CVXPY code in SDT, shared with anomaly detection. PKG-03 records the
implementation boundary, required fitting/transform behavior, dependency
retirement, and verification. QUANT-01 closed separately.

#### QUANT-01 — Original-grid plotting uses the dilated-grid reshape [P2, closed]

**Disposition, 2026-12-30.** Commit `054e2ef` corrected
[`PVQuantiles.plot_all_quantiles`](../solardatatools/algorithms/quantile_estimation.py#L104).
Previously, `dilated=False` selected the original arrays but dropped their
first sample and reshaped them using the dilated resolution.

On the original sampling grid, the plot now keeps every sample and uses
`dilation_object.nvals_ori` rows. The default dilated view skips the initial
midnight-to-sunrise bin and uses `nvals_dil` rows. Both views use one column
per day on the corrected clock. A single panel function plots both fitted
quantiles and observations. The signal title identifies the selected grid.
Section 9 records the regression cases and independent review. Estimation,
quantile-level assignment during fitting, undilation and Bundt plots were
unchanged.

### `solardatatools/algorithms/shade.py`

#### SHADE-01 — Resampling applies energy normalization to incompatible components [P2, closed]

**Disposition, 2026-12-29.** The accepted [shade implementation](../solardatatools/algorithms/shade.py)
applies one linear map to clear sky, shade and signed residual, then computes
shade fractions on the corrected clock. The SHADE-04 fit, basis and objective
are unchanged. Section 9 records the scientific and public-tool reviews.

**Original failure.** At `9161dfa`, `undo_batch_process` interpolated each
component and divided by its interpolated sum to restore the source sum.
A zero component produced $0/0$. Signed components could vanish or become
unstable under cancellation. Applying the same normalization to a constant
20% shade fraction on 256 samples gave 35.6% on 144 daylight samples,
crossing the default 25% detection threshold.

**Reconstruction.** For $M$ source cells of width one on $[0,M]$ and
$n$ retained daylight samples, each entry of $R\in\mathbf{R}^{n\times M}$
is the length of overlap between a target interval and a source cell.
The outer boundaries stay at $0$ and $M$.

- For $n=1$, the single target sample receives the entire sum.
- For $1<n\le M$, place samples at
  $t_j=1/2+j(M-1)/(n-1)$ for $j=0,\ldots,n-1$ and cut at the midpoints
  of consecutive samples. These locations match the endpoint convention
  in `batch_process`. Equal grids give the identity.
- For $n>M$, cut at $jM/n$. Equal-width intervals preserve a flat profile
  through the round trip and prevent amplification at the first and last
  samples.

For $n>0$, the target intervals partition each source cell. Thus $R\geq0$,
$\mathbf{1}_n^T R=\mathbf{1}_M^T$ and

$$
R(c-s+e)=Rc-Rs+Re.
$$

For a positive interpolated sum, the forward transform preserves the
capacity-normalized sample sum.
After restoring capacity, the integration weight on **both** grids is the
native interval $\Delta t$ in hours. For a component $x$ in kW, daily
energy in kWh is $\Delta t\,\mathbf{1}_n^T Rx=\Delta t\,\mathbf{1}_M^T x$.
No division by a component sum is needed.

**Coverage.** `daily_coverage` retains the SHADE-05 fitted-row rule.
`reconstruction_coverage` selects common dates for clock-time energy
totals. An empty daylight mask contributes no fit observations. On a
fitted date with no daylight slots, all estimates are zero if all three
profiles are identically zero. Otherwise all estimates are unavailable,
including when a nonzero residual sums to zero. Neither case has eligible
annotations. `undo_batch_process` rejects missing mask entries.

**Annotations.** `shade_fraction` is $(Rs)_t/(Rc)_t$ on the corrected
clock of `filled_data_matrix`. Eligible samples require daylight, finite
reconstructed shade and clear power, and positive clear power at least
2% of estimated capacity. Other fractions are NaN. `unrolled_shade`
remains a diagnostic on the transformed grid.

The heatmap and polar plot use the same inclusive cutoff (default 25%).
Export of `shade_detect` to both handler data frames reverses time shifts
and preserves unassessed samples as missing. The polar plot groups
measured power and flags on a common angular grid for clear days. Each
mean uses its own available observations. A bin is marked when more than
half its assessed samples meet the cutoff, even if measured power is
missing in that bin.

**Scientific evidence.** The local `studies/shade-01/` study compared
reconstruction methods with the six SHADE-04 free-endpoint fits and masks
held fixed. A separate round trip used all 730 dates per synthetic system
and skipped fitting and aggregation. The table reports the share of AC
energy shifted between intervals, $\sum|\hat p-p|/(2\sum p)$, pooled over
those dates. The factor of two counts each transfer once.

| Synthetic system | Historical (`9161dfa`) | Equal-width cuts | Midpoint cuts |
| --- | ---: | ---: | ---: |
| South, 5 min | 0.0041% | 0.1949% | 0.0171% |
| Equal east/west, 5 min | 0.0044% | 0.1664% | 0.0200% |
| Morning obstruction, 5 min | 0.0262% | 0.2146% | 0.0467% |
| South, 15 min | 0.0099% | 1.0468% | 0.0470% |

The historical nonlinear inverse gave the closest AC round trip. Among
the two linear maps, midpoint cuts reduced error in all four cases.
At 15 minutes, switching from equal-width to midpoint cuts reduced RMS
error from 1.435% to 0.086% of capacity. The summed absolute error at the
first and last samples fell from 0.100% to 0.013% of total AC energy.

Across the six fits and 5,344 covered system-days, midpoint cuts shifted
0.0151–0.0251% of fitted net energy relative to `9161dfa`. The change in
net power reached 0.55% of capacity. At 15 minutes, 2.03% of fitted
**shade** energy moved between intervals. A small redistribution of net
energy alone cannot establish annotation stability. The revised map
preserved zero residuals on all 206 system-days where the historical
inverse produced 17,619 undefined daylight values.

**Limits.** The six fits covered downsampling from 256 entries to 38–169
daylight samples. For a flat signal sampled at 40 points, the round trip
with midpoint cuts returns 58.9% of the original endpoint value. The
tested PV profiles taper toward the edges. The comparison measures
compatibility with the forward transform and continuity with earlier
results. The physical losses at the two measured sites remain unknown.
General calibration and strongly truncated profiles remain open.

#### SHADE-02 — Basic package import eagerly loads the shading corpus [P2, closed]

**Disposition, 2026-12-30.** At `304a9e2`, a plain `import solardatatools`
reached the shade module through `DataHandler`, `data_filling` and
`solardatatools.algorithms`. Each fresh process parsed a 167,780,005-byte
CSV inside `transformed_data_corpus.zip` and retained 33,241 profiles of
256 samples each. Ordinary shade fits use the separately packaged basis.

Commit `63d0608` defers the read in [shade.py](../solardatatools/algorithms/shade.py)
until the first call to `make_class_parameters()` or direct access to
`shade.DATA_CORPUS`. Both paths share one DataFrame per process after a
successful read. Named and wildcard imports that request `DATA_CORPUS`
also load it. The archive stays in the distribution. The PCA calculation,
packaged basis, estimator and reconstruction are unchanged.

**Import measurements.** The first two result columns give medians from
three fresh processes per version in the source checkout on macOS arm64
with Python 3.13.11 and pandas 3.0.0. Timing covered
`import solardatatools`. Resident memory is process RSS immediately after
import. Peak memory is the process high-water mark through import.
The independent reviewer ran one fresh process per revision.

| Metric | Before (`304a9e2`) | After (`63d0608`) | Independent before | Independent after |
| --- | ---: | ---: | ---: | ---: |
| Import time | 2.56 s | 1.75 s | 2.695 s | 1.700 s |
| Resident memory after import | 399 MiB | 253 MiB | — | — |
| Peak memory through import | 428 MiB | 255 MiB | 426.6 MiB | 255.2 MiB |
| Corpus reads during import | 1 | 0 | 1 | 0 |

The original CSV read alone took a median 0.89 s. These local measurements
describe startup. Processes that request the corpus still pay the loading
cost on first use and retain it in memory. Section 9 records the compatibility
and numerical checks.

#### SHADE-03 — Repeated runs ignore changed model settings [P2, closed]

**Disposition, 2026-12-30.** At `62fcd1d`, `ShadeAnalysis.run()` skipped
construction and solving once `has_run` was true. A sweep on one instance
could therefore report the first fit at every weight, giving false evidence
of insensitivity to regularization. On the March regression fixture, raising
$w_4$ from 0.3 to 2 left peak shade at 0.00934 of capacity. A fresh fit at
$w_4=2$ gave $1.26\times10^{-12}$. Commit `5cdf434` corrects repeated fits
without changing the estimator or the SHADE-01 reconstruction.
Earlier sweeps that reused one instance need to be rerun. The SHADE-04
endpoint comparisons used fresh instances and avoid this defect.

**Analytical zero-shade check.** On observed bins the model requires
$y=c-s+r$, with shade $s\geq0$ and signed residual $r$. For any feasible
fit, replacing $(r,s)$ by $(r-s,0)$ preserves that equality and all
clear-sky constraints. The residual loss
$\rho(u)=0.5|u|+0.45u$ has minimum slope $-0.05$, so
$\rho(r-s)-\rho(r)\leq0.05s$ entrywise. Write $\phi_3(s)$ for the sum
of squared second differences of shade along both axes. For nonnegative
weights, the change in the full objective satisfies

$$
J(r-s,c,0)-J(r,c,s)
\leq (0.05w_1-w_4)\sum_{i,j}s_{ij}-w_3\phi_3(s).
$$

Thus **every optimum has zero shade when $w_4>0.05w_1$**. Any nonzero
shade would admit a strict improvement. At $w_1=20$ the sufficient
condition is $w_4>1$. The bound alone does not force zero shade at equality
or predict a positive loss below the threshold.

**Synthetic sweep.** Using the five-minute Phoenix morning-obstruction
inputs from `studies/shade-04/`, one analysis instance and one CVXPY
problem, CLARABEL returned `optimal` on all three calls with
$(w_1,w_2,w_3)=(20,1,500)$. Loss is total reconstructed shade energy
divided by total reconstructed clear-sky energy over all 730 covered dates.

| Call | $w_4$ | Estimated loss | Maximum constraint violation in normalized units |
| --- | ---: | ---: | ---: |
| Initial fit | 0.3 | 3.510683% | $5.40\times10^{-9}$ |
| Above the zero-shade threshold | 2 | 0.00000025% | $6.18\times10^{-8}$ |
| Return to the initial weights | 0.3 | 3.510683% | $5.40\times10^{-9}$ |

The final shade array matched the first exactly. SHADE-04 reports 3.52%
on the 568 dates shared across four systems. This sweep tests sensitivity
to the requested weights and recovery of the original fit. The remaining
calibration bias documented under SHADE-04 is unresolved.

**Repeated-fit contract.** The [implementation](../solardatatools/algorithms/shade.py)
refreshes the data, masks and capacity normalization on every call. Four
nonnegative CVXPY parameters allow reuse under disciplined parametrized
programming (DPP). Fixing the spectral scaling matrix for each basis and
omitting its zero rows preserves the squared norm. Changes to transformed
observations, their support, grid, basis or spectrum rebuild the problem.
Each call uses the requested solver with warm starts disabled. The historical
`osd_problem` attribute holds the live problem. Previously returned component
and estimate arrays retain their values.

**Acceptance.** `has_run` becomes true only after validation and reconstruction.
The solver status must be `optimal` or `optimal_inaccurate`, with finite
objective and variable values. The maximum constraint violation must be at
most $10^{-6}\max(1,\max_{i,j}|y_{ij}|)$, where the inner maximum uses
observed, capacity-normalized power. An accepted `optimal_inaccurate` result
retains its status and carries a warning. A failed attempt clears the estimates
and annual report. Annual reporting then requires an explicit successful
retry. Section 9 records the additional public-tool checks.

#### SHADE-04 — Apparent shade on unshaded PV systems [P1, closed]

**Disposition, 2026-12-29.** Scientific review passed. The accepted change
to `ShadeAnalysis.make_osd_problem` removes only `x2[:, 0] == 0` and
`x2[:, -1] == 0`. The basis, objective, weights, remaining constraints,
forward transform and public signatures are unchanged. Section 9 records
the regression checks and public API review.

**Why the endpoints matter.** `batch_process` interpolates between the first
and last samples retained by the daylight mask. Both can have positive
power. Of 33,241 profiles in the shipped corpus, 32,938 have two positive
endpoints and only nine have two zero endpoints. Fixing both to zero
restricts the entire profile through its six basis coefficients.

For one declination row,
write $c=\mu+Qz$, where $Q\in\mathbf{R}^{256\times 6}$ contains the first
six columns of the shipped basis. In zero-based array coordinates, take
$I=(0,255,1,254,24,231)$ and let $Q_I$ consist of those rows in that order.
Solving $Q_I^T w=Q^T\mathbf{1}$ gives

$$
\mathbf{1}^T c=b+w^T c_I,\qquad
b=\mathbf{1}^T\mu-w^T\mu_I\simeq55.8021.
$$

In the historical formulation the first two terms of $w^T c_I$ vanish
and the other four are nonnegative. This gives a lower bound of 55.8021.
The independent reviewer also minimized $\mathbf{1}^T c$ subject to
$c=\mu+Qz$ and $c\geq0$. The minimum row sum was **55.8133** with the
two endpoint equalities and **0.1724** without them.

For a positive resampled sum, `batch_process` preserves the daily sum of
capacity-normalized samples. Multiplying by the sampling interval in hours
gives equivalent full-power hours. Averaging triples preserves energy and
divides the sample sum by three. The historical bound corresponds to 4.65 h
at five minutes and 13.95 h at fifteen minutes. The largest observed
fifteen-minute row summed to 33.11 (8.28 h). The bound applies to clear
production alone. The signed residual $r$ in $y=c-s+r$ on observed bins
allows zero shade even when clear production exceeds observations.

**Synthetic controls.** The local `studies/shade-04/` study reproduced the
Phoenix 2022–23 controls at `1895ec4`. Each comparison used the same
transformed observations, `power=8` and weights $(20,1,500,0.3)$ with a
fresh analysis per fit. Estimated loss is total fitted shade divided by
total fitted clear energy on the daylight grid before inverse resampling.
Each of the 568 common dates contributes its rounded Cooper declination
row, including fitted internal gaps, without extrapolation. Known loss
compares simulated AC energy with the unobstructed system on those dates.

| Synthetic system | Known loss | Historical | Revised |
| --- | ---: | ---: | ---: |
| South, 5 min | 0% | 23.63% | 1.88% |
| Equal east/west, 5 min | 0% | 29.40% | 1.60% |
| South with morning obstruction, 5 min | 2.12% | 19.64% | 3.52% |
| South, 15 min means of the same AC series | 0% | 63.93% | 1.63% |

**Independent verification.** All four revised CLARABEL fits returned
`optimal` and reproduced the saved MOSEK loss estimates to the precision
shown. Maximum constraint violation was below $10^{-8}$. Independent
reconstruction of the saved objectives agreed within $1.2\times10^{-8}$
relative error.

**Remaining bias.** The revised fits still assign 1.60–1.88% loss to
unshaded systems and overestimate the obstruction by 1.40 percentage points.
The obstruction also changes clear-day selection. Only the comparison of
endpoint settings within each system holds the transformed input fixed.
General calibration accuracy remains open.

**Measured controls.** Weighting each fitted row by its number of selected
clear days gave 25.64% historical and 8.57% revised loss for the classic
example (518 days), and 21.60% and 4.00% for the minor example (574 days).
Neither site has an unshaded reference. These comparisons characterize
fitted behavior. Physical losses are unknown.

#### SHADE-05 — Reconstruction fails for dates outside the fitted declination range [P1, closed]

**Original failure.** At both `1895ec4` and `7399fa4`, the five-minute
Phoenix south control produced an optimal fit. Reconstruction and shade
annotation then failed on the first date without a matching declination
row. Assigning an empty `(0, 256)` selection to a `(256,)` column raised
`ValueError`. The annual energy calculation extrapolated beyond the same
fitted range.

**Accepted boundary convention, 2026-12-29.** A date is covered when its
Cooper declination, rounded to the nearest degree as in `transform_data`,
has a fitted row. This includes rows between observed declinations with
no clear-day observations of their own. The same rule governs daily
reconstruction, annotations and annual model values.

- **Daily reconstruction.** `ShadeAnalysis.daily_coverage` returns `None`
  until all three fitted components are available, then a Boolean mask
  aligned with `dh.day_index`. The full calendar is preserved. Uncovered
  dates have all-NaN columns for clear sky, shade, net power and residual.
  SHADE-01 adds `reconstruction_coverage` for selecting the same dates for
  both energy totals when a fitted date has no daylight samples.
- **Annual energy.** `analyze_yearly_energy` interpolates linearly at the
  unrounded angle between fitted rows. An angle just outside the grid
  that rounds to an endpoint receives that endpoint's value. All other
  out-of-range dates have missing model values. The 365-day index and
  empirical clear-day series are preserved.
- **Annotations.** Uncovered dates have no heatmap detections and are
  excluded from polar averages. `DataHandler.augment_data_frame` preserves
  masked Boolean flags through clock correction and source-row mapping.
  In both data frames, missing `shade_detect` flags distinguish unavailable
  dates from assessed dates with no detected shade.

SHADE-01 specifies component resampling and fraction eligibility within
covered dates. The SHADE-04 estimator is unchanged. SHADE-03 specifies
how each refit refreshes coverage and invalidates previous results.

### `solardatatools/algorithms/soiling.py`

**Owner decision, 2026-11-11:** retire the existing, separately implemented
standalone soiling algorithm and direct users to the main loss-factor analysis.
This supersedes the 2026-10-22 direction to provide a thin standalone interface.
Withdraw the standalone quantile-default question. LFA retains its configurable
quantile loss and default $\tau=0.9$.

**Agreed disposition; implementation pending:** retire `SoilingAnalysis`, `soiling_seperation`, and
`soiling_seperation_old` as separate public analysis entry points, and migrate
users to LFA's soiling component and selection/refinement workflow. Coordinate
removal of their exports in `solardatatools/algorithms/__init__.py` with callers,
examples, and API documentation. Do not require a replacement standalone
wrapper. The findings below remain evidence for retirement, migration, and
verification of the corresponding LFA behavior, rather than instructions to
repair and retain the additive estimator. Document changes in component units,
correction factors, defaults, and obsolete arguments. Explain that the old
standalone default was $\tau=0.85$ and that LFA accepts an explicitly configured
quantile, including 0.85; the same numerical quantile does not make the old
additive and new log-domain estimators equivalent. Agreement on retirement is
a planning decision, not authorization to remove source or public exports now.

#### SOIL-01 — An additive loss is applied as a fractional correction [P2]

- **Locations:** `SoilingAnalysis.run`, approximately lines 46–49; decomposition
  consistency constraint near line 151.
- **Finding:** the fitted model is $y=b+s+r$, with $b$ the seasonal-plus-degradation
  baseline and $s\leq0$ additive in normalized energy units. Dividing power by
  $1+s$ is inconsistent with that model. For $b=0.5$, $s=-0.1$, and $r=0$, the
  result is $0.4/0.9$, rather than the clean baseline $0.5$.
- **Disposition and proposed correction:** retire the standalone additive
  correction and document extraction from the log-soiling model in LFA-06.
  If $s_t\leq0$
  is its fitted log-soiling component, the multiplicative soiling factor is
  $\exp(s_t)$ and removing that factor gives

  $$
  p_{\mathrm{corrected}}(\tau)=p(\tau)\exp(-s_t),
  \qquad \tau\text{ in day }t.
  $$

  Apply the daily factor consistently to subdaily power. This removes only the
  fitted soiling factor; it preserves the other fitted factors and residual
  variation in the observed signal. Distinguish the log component, the soiling
  factor, and its inverse correction multiplier in results and plots. Preserve
  source arrays, zeros, and missing values when producing corrected arrays;
  update labels and configuration mapping for the changed model.
- **Proposed verification:** exercise the migration example using LFA's fitted
  soiling component, with explicit data, mask, and resolved settings. Verify the
  multiplicative correction against known log-soiling
  under a varying baseline, retention of other factors and residual variation,
  and finite factor extraction. Equality with the old additive fit is not required.

#### SOIL-02 — The advertised asymmetric slope penalty is symmetric [P2]

- **Location:** `soiling_seperation`, approximately lines 140–145.
- **Finding:** with $D$ the first-difference operator, the implemented term is

  $$
  0.9\sum_i(Ds)_i^+ +(1-0.1)\sum_i(Ds)_i^-
  =0.9\|Ds\|_1.
  $$

  Equal positive and negative increments therefore have equal cost.
- **Disposition:** supersede repair of the additive model's slope coefficients.
  Use LFA-06's direct log-soiling penalty: an unsquared L2 norm of downward first
  differences and an L1 magnitude term, with the agreed interval-weighted
  refinements. Do not carry the old symmetric term into the LFA formulation.
- **Proposed verification:** verify the downward-increment and magnitude terms
  separately against the LFA-06 specification. There is no requirement to
  construct a replacement standalone interface for this verification.

#### SOIL-03 — Short-record handling removes the constant baseline [P2]

- **Location:** `soiling_seperation`, approximately lines 150–163.
- **Finding:** for fewer than $0.75(365)$ samples, `s2 == 0` disables the entire
  seasonal component, including its constant level. With $T=100$, $y_t=1$,
  degradation disabled, and default positive weights, the remaining constraints
  and losses yield zero soiling, unit residual, and zero denoised signal. The
  positive constant baseline has nowhere else to enter the reconstruction.
- **Disposition and proposed correction:** retire the standalone seasonal-vector
  construction and its short-record branch. In the supported LFA model, preserve
  the baseline level when seasonal variation is disabled; do not translate
  `s2 == 0` into removal of that level during migration. Under the owner's
  2026-11-11 decision in LFA-06, short records produce an applicability warning
  and an attempted fit of the explicitly configured model, without automatic
  seasonal removal or a new one-year prerequisite. Retirement of the old path
  does not validate short-record soiling/degradation separation.
- **Proposed verification:** the constant-signal counterexample and a short
  record with a known baseline and loss; inspect components and reconstruction.
  This counterexample is algebraic evidence, not a completed numerical test.

#### SOIL-04 — Difference order and IRL1 scaling need an explicit definition

- **Location:** `soiling_seperation`, docstring around line 98, objective around
  line 138, and reweighting around lines 165–169.
- **Finding:** the docstring describes sparse first differences, while the
  reweighted penalty acts on second differences. The update is

  $$
  \frac{1}{0.01+100|(D_2s)_i|}
  =\frac{0.01}{10^{-4}+|(D_2s)_i|}.
  $$

  It therefore includes both an effective $\epsilon=10^{-4}$ and a penalty
  rescaling. This is a standard reciprocal form after accounting for scale;
  the inconsistency concerns its stated meaning and initialization contract.
- **Disposition and proposed correction:** retire the standalone second-
  difference reweighting loop. Use LFA-06's component-based selection and
  two cleaning-interval magnitude refinements. Their reference $\epsilon=0.01$
  is in log-soiling units; do not reuse the old effective $10^{-4}$ scale or
  apply SD-04's time-shift/capacity stopping rule to this separate procedure.
  Reuse the native parameterized model and solver/status handling (SD-06 and
  LFA-07). Retire the duplicate additive implementations, including
  `soiling_seperation_old`, with explicit migration to LFA. The previous proposal
  to retain compatibility entry points is not a requirement.
- **Proposed verification:** verify LFA path selection, no-soiling fallback,
  refinement counts and interval weights, reset behavior, and solver-option
  propagation. Coordinate with SOIL-01 through SOIL-03 to verify extraction and
  baseline behavior; do not preserve the retired second-difference objective
  through historical fixtures.

### `solardatatools/algorithms/sunrise_sunset_estimation.py`

#### SUN-01 — Solar-noon RMSE is computed from aggregate bias [P2, closed]

**Disposition, 2026-12-30.** Commit `34234c7` corrected
`SunriseSunset.calculate_errors`. The daily noon residual is the average
of the sunrise and sunset residuals for that day. Each measured or estimated
noon comparison requires both events in that series and the reference.
Individual event metrics retain their own valid observations. A metric
with no valid residuals returns NaN. The [regression tests](../tests/solardatatools/test_sunrise_sunset_estimation.py)
verify that daily noon errors of $+1$ and $-1$ hours give an RMSE of one
hour and cover missing events. TIME-02 addressed the sampling grid separately.

The threshold search in `run_optimizer` (approximately lines 184–293) is also a
caller of the reusable seasonal-quantile model proposed in SD-06. Retain its
final full-data fit and distinguish this observation-extraction threshold from
the Tier-3 structural weights discussed in SHIFT-01 and CAP-02. The time-shift
selection critique does not invalidate capacity's component-based screening or
every reconstruction holdout calculation.

### `solardatatools/algorithms/time_shifts.py`

#### SHIFT-01 — Reconstruction holdout does not identify the shift component [P2]

- **Owner scope clarification, 2026-10-21:** update time-shift detection to
  Tier-3 parameter selection, using the existing capacity selector as the
  archetype. Specify a simple component-informed screening rule and validate it
  before adoption. Capacity selection itself is preserved apart from focused
  reviewed corrections. The skill's instruction to judge the component does
  not prescribe abstention machinery, stability-based ranking, or refitting
  every candidate support; those proposed extensions are withdrawn.
- **Location:** `optimize_w1`, approximately lines 201–272; transition extraction
  around lines 120–135 and correction rounding around lines 158–181.
- **Finding:** the selection rule uses reconstruction holdout-error changes to
  choose a structural penalty. Jump counts, total variation, and seasonal RMS are
  calculated but do not enter that rule. Competing allocations between shift and
  seasonal components can have similar reconstruction error, so a score minimum
  or discontinuity does not establish the physical shift structure.
- **Proposed correction:** follow the capacity selector's pattern: evaluate a
  short weight grid, screen the recovered clock-shift component for meaningful
  jump amplitudes and a plausible number of jumps, and choose the smallest
  weight satisfying the agreed criteria. Use the agreed 2% in-sample
  fit-improvement screen alongside the component criteria; reconstruction
  holdout error does not determine the structural weight. The three screening
  criteria and fallback are specified below. Perform the agreed single
  fixed-support refit after selection.
- **Minimum-jump decision, 2026-10-21:** use five minutes ($1/12$ hour) as the
  minimum detectable clock shift. Use this physical threshold for meaningful
  jumps in candidate screening and for pooled support extraction, replacing
  the existing 0.05-hour (three-minute) support cutoff. Evaluate magnitudes
  before correction rounding. This specifies the acceptance threshold; actual
  detection performance remains subject to validation.
- **Jump-frequency decision, 2026-10-21:** use at most ten clock changes per
  year as the proposed candidate-screening bound, using the existing record-wide
  annualization convention. Very large counts indicate a likely decomposition
  failure. This is a domain screening rule, not an additional constraint on the
  convex subproblems. The owner regards ten as a likely safe bound; establish
  its adequacy through thorough testing at implementation time.
- **Fit-improvement decision, 2026-10-21:** require at least a 2% reduction in
  in-sample squared residual error relative to the constant-shift fit, subject
  to validation. For candidate weight $\lambda$, use
  $E_\lambda=\sum_{t\in\mathcal{K}}(y_t-c_t^{(\lambda)}-s_t^{(\lambda)})^2$ and
  accept this screen when $E_\lambda\leq0.98E_{\mathrm{const}}$, for positive
  reference error $E_{\mathrm{const}}$. Both errors use the same admitted
  observations and seasonal model. This compares residual loss, not the full
  regularized objective, using the IRL1 candidates before the single selected
  fixed-support refit. The reference can come from a sufficiently large grid
  weight yielding a constant shift component; it does not require a separate
  estimator. For zero reference error, use the constant-shift fallback below.
  This fit screen supplements the component criteria and does not replace them.
- **Endpoint decision, 2026-11-11:** apply CAP-02's endpoint verification and
  bounded upper-range extension to the automatic time-shift search. Keep the
  original grid if its endpoint is sufficient. Check numerical constancy over
  the full grid, not merely absence of pooled jumps exceeding five minutes.
  With the first-segment anchor, a constant shift component is zero within the
  numerical tolerance. Reuse the verified fit as the reference and report any
  added weights and extension termination. Preserve the agreed model, masks,
  recurrence option, candidate screens, and single selected-support refit.
- **Fallback decision, 2026-10-21:** if no candidate passes all three screens,
  return a constant shift component. Use the same outcome when the constant-shift
  reference fit has zero residual error. With the first segment fixed at zero,
  the result is $c=0$, empty jump support, and no relative clock correction.
  Retain the fitted solar-noon component. The empty-support refit follows SD-03;
  an already available equivalent constant-shift fit can be reused.
- **Numerical search failures, 2026-10-22:** continue over usable candidates and
  report failed weights as specified in SD-04. The preceding no-change fallback
  applies to screening usable fits against a usable reference. An unavailable
  reference or a search with no usable candidate is unsuccessful selection,
  not evidence for $c=0$. Distinguish a numerical fit failure from exhaustion
  of the bounded extension without a constant reference. The zero-error-reference
  fallback remains valid when its accepted constant-shift fit is available.
- **Correction-rounding decision, 2026-10-21:** round applied corrections
  directly to the nearest sample by default; retain whole-hour rounding as an
  explicit option. Apply this default consistently in `TimeShift.run`,
  `run_pipeline`, and `auto_fix_time_shifts`, which currently default to
  `round_shifts_to_hour=True`, and document the change in the migration guide.
  The five-minute detection threshold applies to the fitted component before
  rounding. The input cadence limits the resolution of the applied correction;
  retain the distinction between fitted shifts and applied corrections in
  outputs and documentation.
- **Conflicting correction suppression, follow-up review:** `TimeShift.run`
  (around lines 175–177) sets every correction to zero when the mean absolute
  sample roll is below 0.01. An accepted one-sample correction on one day of
  a record longer than 100 days is erased by this rule, irrespective of its
  physical magnitude. Retire that record-average suppression so the agreed
  selection and rounding determine the applied correction. Preserve the
  distinction between a detected shift that rounds to zero at the acquisition
  cadence and a shift suppressed by an unrelated duration-dependent rule.
  Verify a qualifying short-lived shift through public correction application
  on a long record, including nearest-sample and optional whole-hour rounding.
- **Recurrence decision, 2026-10-21:** retain exact 365-day recurrence of the
  shift component as explicitly opt-in, default off. Remove the automatic retry
  currently triggered by seasonal RMS exceeding 0.25 hours, which can enable
  recurrence even when `periodic_detector=False` was supplied. The recurrence
  assumption is distinct from annual seasonality and does not represent a
  general calendar-based clock-change rule. The accepted 365.2425-day Fourier
  seasonal default does not change the shift recurrence.
- **Recommendation-flag direction, 2026-10-21:** test a flag recommending that
  the user consider the recurrence option. It is advisory and must not enable
  recurrence, rerun correction, or alter the fitted result automatically. The
  trigger and its usefulness remain to be evaluated during implementation;
  the existing 0.25-hour seasonal-RMS threshold is not a validated flag rule.
  If seasonal RMS is used, remove the Fourier offset as specified in SD-01.
- **Reference-level decision, 2026-10-21:** set the first PWC segment to zero
  and interpret the Fourier component as solar noon in that initial clock
  regime. Retire the current nearest-noon fallback from relative correction
  extraction; coordinate the component-role and diagnostic translations in
  SD-01 with the advisory-only timezone checking in DH-04.
- **Proposed verification:** representative known shifts and confounded
  seasonal/shift examples, inspecting both components and the final rounded
  corrections. Include jumps below, at, and above five minutes and the effect
  of the agreed rounding policy at different input cadences. Include cases
  below, at, and above ten changes per year, with different record lengths,
  missing observations, and seasonal confounding. Verify the 2% residual-error
  comparison, its constant-shift reference, and zero-reference-error handling.
  Verify the no-qualifying-candidate fallback returns $c=0$ and leaves relative
  clock alignment unchanged. Verify that recurrence is off unless explicitly
  requested. Evaluate the recommendation flag on recurring and nonrecurring
  shifts and seasonal confounding, including false recommendations; verify that
  the flag leaves the selected model and corrections unchanged. Review whether
  the screening criteria select the
  intended component shapes. Coordinate support/refit semantics with SD-03,
  IRL1 with SD-04, and adoption of corrected data with DH-02.

## 4. Anomaly detection

### Next consolidated work package

**Planned, 2026-12-30.** OUT-02, OUT-06 and OUT-05 form the next Level 2
package. The proposed procedure below applies only after separate owner
authorization. No implementation or review loop has started for this package.

Use one builder and one independent public-tool reviewer. Work through
these three checkpoints in order, resolving in-scope findings at each step
before continuing. A material change to a model or public contract requires
owner direction. Record any such deferral with evidence and continue with
independent work where possible. Routine corrections within the agreed
scope can proceed without an owner handoff between items.

1. **OUT-02 — Classifier selection and fitting.** Exercise every advertised
   classifier through an actual fit. Check the base installation and the
   optional anomaly extra, including the default ensemble and fixed-round
   XGBoost fit. Use data with enough training observations and features for
   the existing 57-component PCA models. Defer any change to the PCA dimension
   or classifier specification for separate review.
2. **OUT-06 — Regression weights.** Check generated and explicit weights
   against the resolved feature and basis ordering. Compare fit-time overrides
   and repeated fits with fresh construction at the same dimensions.
3. **OUT-05 — Partition dates and masks.** Check both shuffle modes on sites
   with different date ranges and interior exclusions. Compare splitting
   before and after dilation by date and value, including each original
   handler's mask coordinates.

**Combined review.** Exercise the public split, dilation, fit and prediction
path on distinguishable training and prediction days. Repeat prediction on
a different set of days and verify alignment of dates, residuals and labels.
Preserve OUT-01, OUT-04 and OUT-03. Retain the current quantile estimator
until PKG-03. Include the relevant QA-02 and QA-03 checks, the full suite,
optional dependency results, skips and limitations in one consolidated review.
After a clean result, present one proposed commit message and file-by-file
summary for owner review.

### `anomalydetector/detector_model.py`

#### OUT-01 — Public `fit` forwards an unsupported argument [P1, closed]

**Disposition, 2026-12-30.** Commit `34234c7` stopped forwarding `client` to
`fit_quantiles`. Public `fit` retains the unused parameter for compatibility.
[Stage checks](../tests/anomalydetector/test_OutagePipeline.py) verify the
arguments passed to each fitting stage. Independent verification with a
supplied logistic regression classifier matched the three direct stage calls.

#### OUT-02 — Classifier selection disables or misnames supported models [P1]

- **Locations:** constructor dispatch, approximately lines 96–187;
  `pyproject.toml` optional dependencies and anomaly installation documentation.
- **Finding:** an `else` belongs only to the last of several independent `if`
  statements, overwriting most selected estimators, including the default
  ensemble and SVM, with `None`. The PCA+QDA and PCA+logisticRegression branches
  reference incorrectly named local variables instead. The default ensemble and
  explicit XGBoost selection also require `xgboost`, which is absent from the
  declared dependencies.
- **Owner decision:** provide XGBoost through an optional anomaly extra and
  retain the ensemble default.
- **Additional fitting defect, follow-up review:** the explicit XGBoost
  constructor enables `early_stopping_rounds=10`, but `fit_residuals` supplies
  no evaluation set. The inspected local XGBoost 3.0.0 callback requires at
  least one validation dataset for early stopping; the supplied assessment
  reports the same check in 3.0.2. Dependency declaration and constructor
  dispatch alone therefore do not establish a working fit path.
- **XGBoost fitting decision, 2026-11-11:** remove early stopping from the
  explicit XGBoost branch and train for its configured `n_estimators`
  (currently 100 boosting rounds). Retain the classifier validation split for
  scoring; it does not select the stopping iteration. No additional stopping
  split is introduced. Preserve the optional anomaly-extra and ensemble-default
  decisions above.
- **Proposed correction:** use mutually exclusive dispatch or a constructor
  mapping, assign each constructed estimator consistently, and reject unknown
  names. Declare `xgboost` in `solar-data-tools[anomaly]` and document that the
  default ensemble requires this extra. Keep its import conditional on selecting
  a classifier that needs it. Without the dependency, ensemble and XGBoost
  selection must give a clear error identifying the required extra; do not
  silently substitute another classifier or change the ensemble membership.
  Apply the agreed fixed-round XGBoost fitting configuration and document the
  training and classifier-validation roles.
- **Proposed verification:** instantiate every advertised selection and exercise
  its residual-fitting path; cover a caller-supplied estimator and unknown names.
  Verify that the base installation can import the anomaly API and use
  classifiers that do not require XGBoost, that missing-extra errors are explicit,
  and that installing the anomaly extra supports the default ensemble and
  explicit XGBoost paths. Coordinate installed-package checks with QA-02.
  Exercise an actual fit, not merely construction, and verify the configured
  boosting-round count and the documented roles of training and classifier
  validation observations. Validation data must not enter classifier training
  or determine a stopping iteration.

#### OUT-03 — Prediction classifies training residuals [P1, closed]

**Disposition, 2026-12-30.** Commit `34234c7` changed `predict_residuals`
to transform and classify `residuals_test` from the current prediction.
The [regression tests](../tests/anomalydetector/test_OutagePipeline.py)
check residual values, preprocessing inputs and one label per prediction
day. Independent checks reproduced the labels with the stored training
residuals removed.

#### OUT-04 — First prediction writes into uninitialized storage [P2, closed]

**Disposition, 2026-12-30.** In `34234c7`, `predict_quantiles` clears
previous prediction state and stores a new dictionary only after every
site transform succeeds. [Regression tests](../tests/anomalydetector/test_OutagePipeline.py)
cover first and repeated calls, replacement of site data and failure during
a transform. Independent review also verified a successful retry.

#### OUT-06 — Fitting overrides leave dimension-dependent regression weights stale [P2]

- **Locations:** constructor defaults near lines 87–90; `fit_linear`,
  approximately lines 337–355; `utils.py`, `weighted_ridge_regression`.
- **Finding:** default weights are constructed for the initial lag count and
  basis dimension. `fit_linear(nlag=..., num_basis=...)` changes the design
  matrix but retains the old weights unless replacements are supplied. The
  augmented regression can then combine matrices with incompatible column counts.
- **Proposed correction:** resolve the feature/basis layout before constructing
  its default weights. Distinguish generated defaults from caller-supplied
  weights; validate explicit weights against the resolved coefficient count
  and ordering rather than silently replacing or resizing them. For $S$ sites,
  lag count $q$, and $B$ basis functions, the current design has
  $p=B((S-1)(2q+1)+1)$ coefficients. Validate the supported dimensions and the
  finite, nonnegative weight domain required by the regression formulation.
- **Proposed verification:** override each dimension alone and together, repeat
  fitting with changed dimensions, and supply matching and mismatched explicit
  weights. Compare a fit-time override with fresh construction at the same
  resolved configuration.

### `anomalydetector/multidata_handler.py` and `anomalydetector/utils.py`

#### OUT-05 — Split ordering and mask coordinates violate reconstruction assumptions [P2]

- **Locations:** `train_test_split`, approximately lines 244–277; `dilate`,
  approximately lines 99–105; `common_days`, `full_signal`, and
  `reconstruct_signal` in `utils.py`.
- **Findings:** randomized membership is retained in random chronological order,
  but reconstruction uses the first date as the origin and the last date as the
  extent. Earlier dates produce negative offsets; an interior maximum date can
  exceed the allocated array. Independently, the split uses indices into the
  common-day array to slice masks expressed in each raw handler's day coordinates.
  The resulting shortened masks are stored alongside the original full raw
  handlers. Subsequent dilation applies those masks to full-length matrices,
  which fails even with `shuffle=False`; sorting alone does not repair this.
- **Proposed correction:** randomize membership, then sort each partition
  chronologically and apply that ordering to every associated array. Retain
  full-length partition masks in each original handler's day coordinates,
  marking the raw positions corresponding to the selected common dates. Require
  each handler's masked dates to equal the partition's `common_days` in order;
  its raw-mask length need not equal the number of selected days. Preserve the
  parent object's masks and arrays.
- **Proposed verification:** use handlers with different date extents, excluded
  interior days, and distinct date/value sentinels. Exercise both shuffle modes
  and both split-then-dilate and dilate-then-split paths. Compare selected dates,
  values, mask lengths, and reconstruction, not only output shapes.
- **Related:** PKG-01 owns NumPy API compatibility in outage stages.

## 5. PV system profiling

### `pvsystemprofiler/algorithms/performance_model_estimation.py`

#### PROF-01 — Replace invalid annual-vector constructions with constrained Fourier components [P2]

- **Location:** `find_fit_costheta`, approximately lines 37–41.
- **Finding:** first differences are formed for singleton solstice-symmetry groups
  (including day 172 in a single year). The unconditional annual-lag equality
  also creates empty expressions for $T\leq365$.
- **Owner decision, 2026-11-11:** use Fourier representations with physical
  constraints for both smooth annual terms, with period $P=365.2425$ days, and
  validate the changes. Preserve the incidence term's solstice symmetry and
  both terms' nonpositivity. This supersedes the proposed repairs to the
  singleton and annual-lag equalities: retire those vector constructions.
- **Proposed formulation:** write the log-incidence component as
  $g=B_{\mathrm{sym}}a$, using a cosine basis about a fixed solstice phase, and
  the other annual log component as $s=B_{\mathrm{ann}}b$, using a sine/cosine
  basis. Include a constant coefficient in each annual component; do not import
  the capacity model's zero-DC convention into these nonpositive components.
  Evaluate both on physical elapsed time with the common annual period;
  enforce $g_t\leq0$ and $s_t\leq0$ over the entire model grid. Specify the
  solstice phase and calendar convention explicitly; a day-of-year reset must
  not introduce discontinuities into a representation with a fractional-year
  period. This proposal does not introduce a fitted phase parameter.
  Retain the unpenalized affine log trend and the current squared residual
  loss and normalization. All components remain defined on the full grid,
  with consistency imposed on admitted observations and the predefined
  residual zero outside that set, as specified in SD-01/SD-06.
- **Specifications to validate:** harmonic counts, solstice phase convention,
  and the regularization of the two annual components, including the resulting
  allocation of level between those components and the affine trend.
  The current second-difference and magnitude penalties can be applied to the
  evaluated Fourier components as a starting proposal. Do not silently equate
  those penalties with an unweighted coefficient norm or assume that their
  existing weights remain appropriate. A truncated basis and the physical
  annual period change the admissible curves; this is an explicit model change,
  not an output-equivalent repair. Coordinate the time-index and result
  contracts with PROF-02/PROF-03 and the native decomposition API.
- **Proposed verification:** cover partial-year, one-year, and multiyear
  records, leap/calendar boundaries, and missing observations. Check annual
  period, solstice symmetry, and full-grid nonpositivity; eliminate the empty
  difference/equality constructions. Assess component separation and downstream
  tilt/azimuth recovery using controlled geometry and representative records,
  including sensitivity to harmonic counts and regularization. Check compatible
  solver results and masked-data behavior under SD-06/QA-04. Define the
  statistically supported data regime; successful construction or a small
  residual alone does not establish orientation identifiability.

### `pvsystemprofiler/tilt_azimuth_study.py`

#### PROF-02 — Study initialization and decomposition calls violate the current contract [P2]

- **Locations:** constructor, approximately lines 97–100; `run`, approximately
  lines 170–172; downstream
  `algorithms/angle_of_incidence/curve_fitting.py`, approximately line 26.
- **Findings:** the constructor captures `filled_data_matrix` before implicitly
  running preprocessing. For an initially unprocessed handler, the study's
  stored `data_matrix` remains `None` after the handler is populated.
  `find_fit_costheta` is also called without required `doy`. Merely adding
  that argument is insufficient: the caller subsequently uses the returned
  one-dimensional envelope where a two-dimensional normalized data matrix is
  required.
- **Default-path solver finding, follow-up review:** when no explicit daytime
  threshold is supplied, the study's filtering path calls
  `algorithms/tilt_azimuth/daytime_threshold_quantile.py`, whose quantile solve
  hard-codes MOSEK and uses a vector with 365-day constraints. Bring this caller
  under the agreed native annual-Fourier and CLARABEL/default-options contract,
  preserving or explicitly specifying its loss normalization and physical
  constraints. A corrected constructor and main orientation builder would
  otherwise leave an undeclared MOSEK requirement on the default public path.
- **Owner decision:** require an already preprocessed `DataHandler` when
  constructing `TiltAzimuthStudy`; retire its automatic `run_pipeline` call.
- **Proposed correction:** check that the required processed matrix, day index,
  and clear-day flags are available and aligned before capturing the study's
  inputs. An unprocessed or incomplete handler must produce a clear prerequisite
  error directing the caller to run `run_pipeline` explicitly with the desired
  settings; `_ran_pipeline` alone is insufficient evidence of usable state.
  Update examples and migration guidance to show preprocessing before study
  construction. Update both arguments and interpretation of decomposition
  return values, consistent with the current `ConfigurationEstimator` call.
- **Proposed verification:** unprocessed and incomplete handlers fail clearly
  without launching preprocessing or mutating handler state. A prepared handler
  supports the public constructor-to-`run` path with supplied location. Verify
  the captured matrix and metadata and the array passed to incidence fitting,
  not only successful return.
  Include the default threshold-estimation path in the base installation,
  without MOSEK, and verify solver/options pass-through when explicitly supplied.

### `pvsystemprofiler/tilt_azimuth_study.py` and `pvsystemprofiler/estimator.py`

#### PROF-03 — Documented day selectors do not match their implementations [P2]

- **Locations:** `TiltAzimuthStudy.__init__`, approximately lines 60–95;
  `ConfigurationEstimator.estimate_orientation`, `estimate_all`, and
  `_cal_orientation_helper`, approximately lines 136–222.
- **Finding:** the study documents a numeric `[first day, last day]` range, but
  its constructor dispatch handles only `None`, `"full_year"`, and `"manual"`.
  A numeric list leaves `day_range_dict` uninitialized, while the `"manual"`
  branch stores that string as the interval. Conversely, the estimator
  documents `"all"`, `"clear"`, and `"cloudy"` selectors but compares day numbers
  with the first two characters of the supplied string as if they were numeric
  endpoints.
- **Owner decision:** use eligible clear-day observations across the full record
  in both orientation-estimation APIs. Retire the extra day selectors, including
  calendar intervals and all/cloudy modes.
- **Proposed correction:** remove `day_range` / `day_interval` selection and the
  study's seasonal-range sweeps. Preserve the applicable clear-day, daytime,
  clipping, and data-quality eligibility checks; using the full record does not
  admit every observation. Update signatures, examples, and docstrings, with an
  explicit migration for the retired named and numeric selector forms. Any
  compatibility entry point must identify an unsupported legacy request rather
  than silently ignore it. The earlier proposal to define interval inclusion,
  wrapping, and leap-day semantics is superseded by selector retirement.
- **Eligibility/state finding, follow-up review:** initialization excludes
  clipped days from the daily envelope, but `estimate_all` replaces `self.days`
  with clear-day flags alone and retains that changed mask on the reused
  estimator. Specify separate daily-envelope and sample-incidence masks:
  clipping can invalidate a day's maximum for the envelope while leaving
  other unclipped samples eligible for incidence fitting. Preserve the
  applicable quality checks for each quantity; full-record clear-day selection
  does not make their eligibility identical. Construct per-call masks without
  mutating the handler's flags or leaving a changed shared mask behind.
- **Separate clipping-mask alignment:** the pipeline normally fits clipping on
  the pre-correction filled matrix. A lazy fit in `find_clipped_times` or an
  explicit rerun of `clipping_check` can use the corrected matrix. Associate the
  fit's mask with the observation grid and sample permutation actually used.
  For a usable fit on the same grid, let $Q$ map the observation clock to the
  fit's clock and let $P$ be the current accepted DH-02 permutation. Use
  $P Q^{-1} M_{\mathrm{clip,fit}}$ for the mask on the current clock, retaining
  the original fit mask so repeated calls do not compound the transform.
  A pre-correction fit has $Q=I$. A fit on the current clock has $Q=P$ and
  requires no remapping. Handle unavailable or stale fits under DH-07. Keep
  this correction separate from selector retirement and DH-08 extraction.
- **Proposed verification:** inspect the actual selected dates and final masks
  through both public APIs on multiyear records, including leap dates. Verify
  that eligible clear-day observations throughout the record can enter the fit,
  that the other eligibility checks remain effective, and that no former
  seasonal restriction remains. Cover explicit handling of retired selector
  arguments; a call that returns successfully is insufficient evidence of
  correct observation selection.
  Compare direct orientation estimation with `estimate_all` and repeated calls,
  including a day with some clipped samples. Verify the envelope mask and final
  incidence mask separately, together with preservation of caller-owned flags.
  For the separate mask correction, use a known nonzero shift and check the
  exact sample positions after a pre-correction fit and a lazy or rerun fit
  on the corrected matrix. Repeat mask retrieval to check that the mapping is
  applied only when needed. Cover replacing the correction on the same grid
  while retaining a usable fit.

### `pvsystemprofiler/ground_truth_estimator.py`

The `np.float` failure and its suppression by a broad exception handler are
tracked under PKG-01. No duplicate implementation item is intended here.

## 6. Dask orchestration and data plugs

### `sdt_dask/dask_tool/runner.py`

#### DASK-01 — Verify forwarding of caller pipeline options [P1, closed]

**Disposition, 2026-12-30.** Closed by verification. DH-07 commit `5c1808a`
already changed [task construction](../sdt_dask/dask_tool/runner.py#L174)
to merge `fix_shifts=True` and `verbose=False` with caller overrides and
[forward the result](../sdt_dask/dask_tool/runner.py#L111) to
`DataHandler.run_pipeline`. No forwarding change was needed in `34234c7`.

The builder exercised two keys per configuration in the synchronous delayed
graph. Independent review exercised three keys across three configurations.
The recording pipeline received exactly the expected defaults and overrides
for the power column, solvers, thresholds, correction options and verbosity.
No pipeline ran during graph construction. This verifies forwarding of the
current options. SD-06 retains responsibility for future solver-option changes.

#### DASK-02 — Result collection shuts down caller-owned infrastructure [P2, closed]

**Disposition, 2026-12-30.** Commit `34234c7` removed the unconditional
`client.shutdown()` from `Runner.get_result`. The caller manages both the
client and cluster on success and failure. The [migration guidance](../sdt_dask/README.md#client-and-cluster-ownership)
and local, Azure and Fargate examples show cleanup for dedicated resources.
Shared resources remain under their owner's control.

[Recording-client tests](../tests/sdt_dask/test_runner_outcomes.py) cover
success and failures in submission, result retrieval, CSV writing and report
exit. A local in-process cluster accepted subsequent work after successful
runs, task failure and CSV failure. Cloud cleanup examples were checked
with substitutes.

### `sdt_dask/dataplugs/S3Bucket_plug.py` and `sdt_dask/dataplugs/csv_plug.py`

#### S3-01 — CSV parsing does not implement the documented schema [P2]

- **Locations:** `_clean_data`, near line 49; `get_data` documentation near lines
  57–59; the related `LocalFiles.make_time_series` option and `_clean_data` in
  `csv_plug.py`; `sdt_dask/dataplugs/README.md` and Dask loader examples.
- **Finding:** a documented timestamp/power CSV is unconditionally sent through
  `make_time_series` with Cassandra-schema defaults (`ts`, `meas_val_f`,
  `meas_name`, `site`, `sensor`) and a default UTC−8 shift. Ordinary CSV input fails
  or receives an unintended time conversion.
- **Owner decision:** retire Cassandra-specific parsing from `S3Bucket`, the S3
  data plug used by the Dask runner. Support the documented timestamp/power CSV
  format; the earlier proposal to retain Cassandra parsing as an option is
  superseded.
- **Proposed correction:** replace the unconditional `make_time_series` call
  with explicit timestamp-column parsing and return a datetime-indexed power
  DataFrame suitable for the runner. Remove the Cassandra pivot and implicit
  UTC−8 shift. Specify accepted timestamp/timezone forms; any timezone conversion
  must be explicitly requested rather than inferred from the storage format.
  Update the loader documentation and examples, and provide migration guidance
  for legacy exports: convert them to the supported CSV format before ingestion
  or use a caller-supplied data plug. Reject unsupported schemas clearly rather
  than silently reinterpreting their columns. Apply the same simplification to
  the companion `LocalFiles` loader: retire its optional `make_time_series`
  path and Cassandra-specific description while preserving ordinary local CSV
  loading. Include that removed option in migration guidance. This cleanup
  concerns the built-in Dask data plugs; it does not propose removing the
  separately exported core `make_time_series` utility.
- **Proposed verification:** conventional timestamp/power CSV with explicit
  column configuration, exact timestamp and value preservation, no implicit
  eight-hour shift, and clear rejection of the retired Cassandra schema. Use
  stubbed S3 reads and local CSV fixtures; verify ordinary `LocalFiles` use and
  explicit handling of its retired option. No live cloud access is required.

### `sdt_dask/dataplugs/S3Bucket_plug.py`

#### S3-02 — Key enumeration stops after one response page [P2, closed]

**Disposition, 2026-12-30.** Commit `34234c7` replaced a single listing call
with the [`list_objects_v2` paginator](https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/list_objects_v2.html)
in `S3Bucket._pull_keys`. It returns full keys in listing order and handles
pages without `Contents`. [Stubbed tests](../tests/sdt_dask/test_s3_bucket.py)
check 1,001 keys, continuation tokens, an empty bucket and propagation of a
later-page error. PKG-02 supplied the dependency. S3-01 remains open for CSV
parsing and timezone semantics.

## 7. Dependencies, distribution, and licensing

### `pyproject.toml` and affected NumPy call sites

#### PKG-01 — Shipped NumPy API usage is internally incompatible [P2]

- **Locations:** `solardatatools/sensor_identification.py:43`;
  `anomalydetector/detector_model.py:372` and other `np.concat` calls;
  `pvsystemprofiler/ground_truth_estimator.py:15–19,97–107`;
  NumPy dependency and Dask extra in `pyproject.toml`, and associated Docker pins.
- **Finding:** `np.alltrue` was removed in NumPy 2, `np.concat` was added in NumPy
  2, and `np.float` was removed in NumPy 1.24. Selecting one NumPy version cannot
  make all these paths work. The KML path suppresses the resulting exception and
  returns NaN summaries for valid polygons.
- **Owner decision, 2026-10-22:** require NumPy 2.x for the refactored package;
  do not retain NumPy 1.26 support. Exact version bounds remain subject to
  validation with the supported Python and dependency combinations.
- **Revised disposition:** `np.concat` is valid in the selected NumPy major
  version and no longer constitutes a compatibility defect. Replacing it with
  `np.concatenate` is not required by this issue. The sensor constructor's
  `np.alltrue` replacement was committed with SENSOR-01 in `723debd`.
  Calls to the remaining removed APIs still require correction.
- **Proposed correction:** use `np.all` and `float`; narrow KML exception handling
  and report when no usable polygons remain. Declare the validated NumPy 2.x
  range and document retirement of 1.x support. Reconcile the Dask extra's
  `numpy==2.0` pin and associated Docker requirements with the supported Python
  and dependency combinations, rather than assume that one exact NumPy release
  covers the entire advertised Python range. Align installation documentation,
  CI environments, and migration guidance with the resulting support matrix.
- **Proposed verification:** sensor construction, outage residual operations,
  and valid KML parsing under the declared NumPy 2.x boundaries. Verify resolution
  and representative imports for the base package and Dask extra on supported
  Python combinations. Confirm that package metadata enforces the chosen range;
  no NumPy 1.x compatibility suite is required. Fresh environments and dependency
  changes remain proposed work requiring scoped authorization.
- **References:** [NumPy 2 migration guide](https://numpy.org/doc/2.0/numpy_2_0_migration_guide.html),
  [NumPy 2 additions](https://numpy.org/doc/2.0/release/2.0.0-notes.html#array-api-compatible-functions-aliases),
  [NumPy 1.24 expired deprecations](https://numpy.org/doc/1.24/release/1.24.0-notes.html#expired-deprecations).

#### PKG-02 — The documented Dask extra omits an S3 import dependency [P2, closed]

**Disposition, 2026-12-30.** Commit `34234c7` added `boto3` to the
[Dask extra](../pyproject.toml) and updated the installation instructions.
The [Dockerfile](../docker/Dockerfile) resolves its existing
`boto3==1.34.131` pin in the same installation as the Dask dependencies
so the resolver can account for the shared `botocore` requirement.

Fresh Python 3.12 editable and wheel installations imported the S3 plug
and runner outside the checkout without a separate `boto3` installation.
Both passed `pip check` and the 11 Dask tests. Section 9 records the
packaging limits. PKG-01 and CI-03 remain open.

#### PKG-03 — Native quantile functionality replaces spcqe alongside OSD retirement [refactoring decision]

- **Locations:** `pyproject.toml:33–37`; `_osd_signal_decompositions.py`;
  `algorithms/loss_factor_analysis.py`; `spcqe` imports in
  `_cvx_signal_decompositions.py`, `algorithms/quantile_estimation.py`, and
  `anomalydetector/detector_model.py`.
- **Finding:** removing the dispatch implementation alone leaves direct `gfosd`
  use in loss-factor analysis. Removing only the direct `sig-decomp` and `qss`
  requirements also leaves a dependency path through the inspected local
  `spcqe` 0.3.0: its metadata requires `sig-decomp`, and its solver imports include
  `gfosd`. Quantile estimation and anomaly detection use more of `spcqe` than
  the Fourier matrix helpers used by the capacity model.
- **Owner decision, 2026-10-22:** move the required quantile functionality into
  native CVXPY code inside SDT. Replace the `spcqe` dependency rather than wait
  for an upstream OSD-free release. This decision covers functionality used by
  this repository, not reproduction of the complete upstream package API.
- **Required functionality from current call sites:**
  - `PVQuantiles.estimate_quantiles` uses periodic quantile fitting with daily
    and annual Fourier terms, configured harmonic counts and regularization,
    `standing_wave=[True, False]`, `trend=False`, sequential fitting, and
    extraction of the fitted quantile matrix. Retain its dilation/undilation
    interfaces and explicit quantile ordering.
  - `OutagePipeline.fit_quantiles`, `predict_quantiles`, and `test_quantiles`
    additionally use the fitted quantile transform, including `extrapolate="solar"`
    and evaluation at explicit time indices relative to the training origin.
    Plotting also reads the fitted quantile matrix. Moving only the fitting
    optimization would leave these required transform and evaluation paths
    unresolved.
  - The capacity model uses `make_basis_matrix` and
    `make_regularization_matrix`. Supply the needed native Fourier and
    regularization helpers while preserving SD-05's level convention and
    effective weight scaling.
- **Upstream source baseline, inspected 2026-11-11:** the local `spcqe` 0.3.0
  implementation in `sdt-dev` establishes the following behavior; these are
  contracts to specify, not an instruction to redesign the quantile estimator.
  - `solve_cvx_sequential` solves the requested quantiles independently and
    sorts fitted values within each time row afterward. It does not impose
    coupled noncrossing constraints in that mode.
  - The Fourier/standing-wave basis includes pairwise products between the
    period-specific bases, including daily-by-annual interactions. Replacing
    it with additive daily and annual terms alone would change the model.
  - The estimator fits on standardized values by default, inverse-transforms
    the fitted quantiles, and least-squares refits basis coefficients to the
    sorted curves. Explicit-time prediction evaluates those coefficients and
    sorts the resulting rows. Stored fitted curves and explicit-time evaluation
    on the training grid need not coincide after that coefficient projection.
    Record both paths and their use by each SDT consumer before replacement.
- **Ordering and signed-time defects:** `PVQuantiles.estimate_quantiles`
  assigns sorted output columns to levels in caller order; unsorted requested
  levels can therefore be mislabeled. Canonicalize level/column associations
  explicitly. An anomaly test partition can begin before the training origin,
  yielding negative offsets from `full_signal`. Upstream explicit-time
  evaluation indexes an extended basis array, so some negative offsets wrap
  into its end instead of evaluating earlier physical times. Evaluate the
  native basis at signed time coordinates relative to the fixed training
  origin; do not silently move that origin or use negative array indexing as
  extrapolation. Preserve the intended daily and annual phases on either side.
- **Proposed correction:** use one shared native implementation for PV quantiles
  and anomaly detection, with the small-helper organization in SD-06. Preserve
  the current mathematical fitting and transformation semantics except for
  explicitly agreed changes; dependency removal does not authorize a new
  quantile estimator. Complete the specification of loss/regularization
  normalization, sequential fitting and rearrangement, coefficient projection,
  transform interpolation and tail extrapolation, and tied-quantile handling
  using the source baseline above. A joint noncrossing fit is not a consequence
  of dependency removal and would require a separate model proposal.
  Apply the agreed annual period $P=365.2425$ in dilated coordinates; document
  the correction from the current call sites' `365.24225` multiplier. Preserve
  observation masks and calendar origins across fitting and later evaluation.
  Support appropriate CVXPY solvers and reusable parameterized problems; no
  solver selection may silently select another quantile model.
  Coordinate SD-01 and LFA-06 with removal of `spcqe`, `sig-decomp`, and `qss`
  dependencies and obsolete imports. Verify the resolved dependency graph.
  Document replacements for exposed `spq_object`/`spqs` objects and obsolete
  configuration in the migration guide. Retain applicable attribution/licenses
  for any incorporated upstream code. Update API pages, examples, `CLAUDE.md`,
  and solver guidance when the implementation changes.
- **Saved-model migration decision, 2026-11-11:** the public module-level `save`/`load`
  functions in `anomalydetector/detector_model.py` (around line 888) serialize
  whole fitted pipelines, including `spcqe` instances. Existing artifacts
  therefore depend on the old modules and their fitted-state semantics.
  Require retraining for the native SDT version; retain the old environments
  for existing artifacts. Document this migration and explicit artifact/version
  provenance.
  Do not promise automatic cross-version unpickling or retain the obsolete
  runtime dependency solely to imply compatibility. An artifact converter is
  outside the agreed port; proposing one later would require separate scope
  and validation.
- **Proposed verification:** inspect resolved metadata and imports for the agreed
  distribution, then exercise the native decomposition, loss-factor, quantile,
  and anomaly entry points in an authorized installed-package check. Preserve
  optional MOSEK installation and support for other appropriate CVXPY solvers.
  Independently check native objectives and basis/weight semantics against the
  recorded specifications, using reference-output comparisons only as additional
  evidence. Cover multiple quantile levels, masks/gaps, daily and annual phases,
  transform interpolation/extrapolation, and later evaluation at the training
  calendar origin. Check both consumers against the same native implementation,
  fresh builds versus parameter updates, and the complete anomaly fit/predict
  lifecycle. Preserve the completed QUANT-01 plotting behavior during
  migration and track anomaly corrections at their owning locations.
  Include unsorted requested quantiles, interaction-basis terms, row sorting
  and coefficient projection, and evaluation before and after the training
  origin. Compare stored-curve and explicit-time paths according to the specified
  contract. Through the installed public outage API, fit, save, load, and
  predict with a new native artifact; check prediction values, masks, and
  provenance. Legacy-artifact handling must follow the agreed migration policy.

### `solardatatools/circular_statistics.py`, `third-party-licenses/`, and packaging metadata

#### LICENSE-01 — Incorporated Astropy code lacks its upstream redistribution notice [P2]

- **Locations:** `circular_statistics.py:17–18`; `third-party-licenses/LICENSE`;
  license inclusion in distribution metadata.
- **Finding:** the source identifies incorporated Astropy BSD-3 code, but the
  repository review did not find the corresponding upstream copyright/license
  notice. The existing third-party license file contains SLAC's notice.
- **Proposed correction:** establish the incorporated source's provenance and
  restore its applicable notice/license, preserving source attribution. Configure
  inclusion in both source and wheel distributions.
- **Proposed verification:** inspect built archive contents for the applicable
  upstream notice; do not infer inclusion merely from its presence in the checkout.
- **Reference:** [Astropy upstream license](https://raw.githubusercontent.com/astropy/astropy/main/LICENSE.rst).

## 8. Verification and documentation follow-through

These items distinguish defects in verification configuration from evidence that
has not yet been collected. They are not additional authorization to run builds,
tests, installations, or experiments.

### `.github/workflows/test.yml`

#### QA-01 — Coverage targets a nonexistent source directory

- **Location:** approximately line 60, `--cov=src`.
- **Finding:** the repository contains four top-level packages and no `src`
  directory. The configured target does not establish their coverage.
- **Proposed correction:** measure the actual packages and detect a no-data
  coverage result. Do not update a published coverage percentage without a
  corresponding measurement.
  Target `solardatatools`, `pvsystemprofiler`, `anomalydetector`, and `sdt_dask`
  explicitly. Collect coverage on one designated Python matrix entry and run
  the same tests without coverage instrumentation on the remaining entries.
  Retain the coverage report as an artifact. Do not introduce an arbitrary
  aggregate coverage threshold or imply that collection supplies missing tests.
- **Proposed verification:** inspect the coverage report's measured files and
  ensure all intended packages are represented. Confirm that missing collection
  is detected and that artifact retention works. Implement this correction in
  the first work package, CI-01.

### `.github/workflows/lint.yml`, `test.yml`, and `test-build.yml`

#### CI-01 — First CI work package: correct coverage, reduce setup overhead, and verify built wheels [design/verification proposal]

- **Status, 2026-11-13:** reviewed and committed in
  `29fa9f514447cc6a4f37d7d3e377c1886cfa084a`. Section 9 records the hosted PR
  results and the remaining runtime checks.
- **Pre-CI-01 configuration:** lint installed the entire SDT dependency tree
  through `.[dev]`, installed pre-commit again, and created a temporary branch
  for the local `no-commit-to-branch` hook. It triggered on pushes and pull requests,
  duplicating lint work for ordinary updates to an open same-repository PR.
  The test job installed uv through an unversioned shell installer without a
  persistent dependency cache. The three workflows had no explicit concurrency
  cancellation. `test-build.yml` built distributions without installing them.
- **Observed Actions baseline, 2026-11-13:** the `cleanup` PR and push each
  ran lint for `5c1808a`. The PR `lint` job took 62 seconds, including 40
  seconds installing SDT. Across three prior successful `cleanup` PR test
  runs, the existing `run-tests (3.10)` through `run-tests (3.13)` jobs took
  74–162 seconds of job time, with 52–136 seconds in the test step. Use job
  time for timeout decisions. The latest `build-pypi` job failed at `Install
  Twine and Build`, as did the previous `cleanup` build. All four matrix jobs
  on `5c1808a` failed at `Run Unit Tests`. Public metadata exposed the failing
  steps but detailed logs required authentication. See the implementation
  checkpoint in Section 9 for the local diagnosis. [Lint run](https://github.com/NatLabRockies/solar-data-tools/actions/runs/43505181180) ·
  [Tests run](https://github.com/NatLabRockies/solar-data-tools/actions/runs/43505181258) ·
  [Test Build run](https://github.com/NatLabRockies/solar-data-tools/actions/runs/43505181320)
- **Check names and protection:** preserve `lint`, `run-tests (<version>)`,
  and `build-pypi`. Public `main` metadata reports an enabled protection rule
  with status-check enforcement off and no visible rulesets. The detailed
  required-check endpoint required authentication. The public `test`
  environment metadata reports no protection rules or branch policy.
- **Bounded scope:**
  - Implement QA-01's actual-package coverage collection on one matrix entry.
    Preserve the Linux Python 3.10–3.13 test matrix and the existing test suite;
    reducing supported-version coverage is outside this package.
  - Make lint install only pre-commit, letting the pinned hooks provide Ruff
    and other hook dependencies. Cache hook environments with keys that reflect
    Python and `.pre-commit-config.yaml`. Skip `no-commit-to-branch` in CI and
    remove the temporary-branch workaround; retain the hook for local use.
  - Limit lint's push trigger to `main`, retaining PR and manual triggers.
    Keep tests and build checks active on draft PRs. Add workflow-specific,
    PR/ref-specific concurrency groups that cancel superseded verification
    runs without canceling unrelated PRs or workflows. Release jobs are excluded.
  - Use a versioned `setup-uv` action and explicit uv version with dependency
    caching in test setup. Key/invalidate caches against the relevant dependency
    inputs and interpreter/platform. No lockfile or dependency-manager migration
    is required. Record resolved dependency versions for diagnosis.
  - Extend the existing build check to build sdist and wheel, run `twine check`,
    and install the exact built wheel into a fresh isolated environment with its
    base dependencies. Run the four agreed smoke checks below on Linux with
    Python 3.12 in the existing build job, using a standalone script outside the
    checkout and no development extras. Keep broader numerical validation and
    known package defects with their existing QA/PKG issues.
    Use the selected interpreter without `sudo`, and retain the distributions
    as artifacts. This is the initial installed-wheel check under QA-02, not
    completion of all its integration work.
  - Set `MPLBACKEND=Agg` explicitly, add bounded job timeouts, and retain test
    reports on test failure when available. Record pytest durations and setup
    timings to inform later optimization. Select timeout values from observed
    runs with margin rather than truncating legitimate numerical tests.
- **Installed-wheel smoke checks (owner accepted 2026-11-12):** run with
  `MPLBACKEND=Agg`, generated inputs, and installed package resources. Verify
  import origins so the checkout cannot satisfy a missing wheel module.

  1. **Distribution identity and imports:** import `solardatatools`,
     `pvsystemprofiler`, `anomalydetector`, and `sdt_dask`; verify that their
     origins belong to the installed distribution and lie outside the checkout.
     Check that `solardatatools.__version__` matches the installed distribution
     metadata and run a dependency-consistency check. The `sdt_dask` root import
     checks package presence; optional functionality remains under CI-02.
  2. **Packaged resources:** load `clear_PCA.txt`, `Q.txt`, `eigvals.txt`,
     `mu.txt`, and `transformed_data_corpus.zip` from the installed
     `solardatatools/fixtures` directory. Verify readable, nonempty contents
     without exact numerical fixture or hash comparisons. No shading solve is
     required.
  3. **Transforms and headless rendering:** generate two complete days of
     15-minute observations, including one explicit NaN value while retaining
     its timestamp. Exercise public `standardize_time_axis` and `make_2d` calls;
     assert a `(96, 2)` matrix, the corresponding two dates, and preservation of
     values and missingness. Construct `DataHandler(raw_data_matrix=matrix)`,
     render its raw heatmap with `scale_to_kw=False`, save a nonempty PNG, and
     close the figure. Use a complete, aligned grid so this check does not depend
     on TIME-01/TIME-02's new snapping behavior or require a pipeline run.
  4. **One solver-backed public call:** call
     `solardatatools.signal_decompositions.l2_l1d2_constrained` with
     `solver="CLARABEL"` on the 21-point ramp \(y_i=i/20\),
     \(i=0,\ldots,20\). The ramp satisfies the fixed endpoints and has zero
     residual and second-difference penalties, giving the analytic solution
     \(\hat y=y\). Check output shape, finiteness, and agreement with the ramp;
     provisionally use an absolute tolerance of \(10^{-4}\), confirmed during
     implementation. Preserve this analytic case through the native refactor
     using its public interface; do not freeze private OSD objects or legacy
     tuple positions as part of the smoke contract.

  Full pipeline coverage, optional extras, and broader numerical comparisons
  remain with the existing suite and QA-02/QA-04.
- **Explicit sequence:** schedule this as a separate early CI checkpoint,
  before relying on CI for the broader native-decomposition changes. It does
  not depend on TIME-01/TIME-02 or DH-08 and does not alter their agreed sequence;
  do not fold CI edits into an active time-grid or algorithm implementation diff.
  Within the authorized CI checkpoint: inspect current checks and timings;
  correct coverage and isolate lint setup; add caching and cancellation; then
  extend and validate the installed-wheel job. Review the resulting workflows
  together before treating the package as complete.
- **Proposed verification:** validate workflow syntax and action configuration;
  run the existing tests across the retained matrix and the complete configured
  pre-commit hooks apart from the explicitly skipped local branch restriction.
  Exercise cold and warm cache paths, report/artifact collection, and an
  out-of-checkout wheel check. Inspect PR events to confirm lint is not duplicated
  and a superseded run is canceled without affecting another PR. Verify ordinary
  PR checks need no MOSEK or AWS credentials. Inspect required-check names before
  changing triggers; changing branch protection is separately scoped. Attribute
  any measured savings to setup, lint, coverage, or test execution rather than
  assuming caching or concurrency makes individual numerical solves faster.
- **Exclusions:** no numerical-model changes, fixture replacement, test-matrix
  reduction, cross-platform expansion, optional-extra dependency repair,
  path-based skipping, licensed-solver infrastructure, publication changes, or
  live Dask/cloud execution. Distribution failures that expose package defects
  belong to their owning PKG/QA items; do not conceal them by importing source
  files from the checkout.
- **References:** [uv GitHub Actions integration](https://docs.astral.sh/uv/guides/integration/github/)
  and [GitHub concurrency controls](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency).

- **Owner-approved implementation decisions, 2026-11-13:**
  1. Diagnose the existing matrix failure before assessing CI-01's effect.
     Repair a workflow-caused failure in CI-01. Route a reproduced package
     or test regression to a separate fix under its owning issue. Preserve
     the current suite and its assertions.
  2. Collect coverage on Python 3.12. Keep all four package targets and
     detect empty collection. Keep the base-install matrix. The Dask runner
     tests skip without the optional extra, so the report covers only Dask
     code exercised by that environment. Optional-extra coverage remains in
     CI-02.
  3. Remove the dormant AWS/MOSEK provisioning steps and the unused `test`
     environment binding from the ordinary PR job. Keep licensed-solver and
     release workflows outside this checkpoint.
  4. Start with 10-minute lint and 15-minute test and wheel-build job
     timeouts. Verify the margins on hosted cold-cache runs, including the
     new wheel installation. Preserve job names and retain pytest JUnit
     output, coverage, and the built distributions as applicable.

#### CI-02 — Extend compatibility checks and avoid unnecessary numerical runs [follow-up proposal]

- **Sequence:** follow CI-01's measured baseline. Keep the current Python matrix
  initially; use timing and compatibility evidence before proposing changes.
- **Proposed scope:** add a small macOS installed-package check on one supported
  Python version rather than multiplying the entire OS/Python matrix. Exercise
  optional extras in separate jobs as PKG-01 and OUT-02 resolve their supported
  dependency contracts. Include the S3 import verified under PKG-02.
  Keep ordinary PR validation independent of licensed
  solvers; put MOSEK validation in a separate explicitly invoked job with its
  required installation, license configuration, and QA-04 numerical comparisons.
  The dormant AWS/license steps in `test.yml` do not establish that coverage.
- **Conditional execution:** consider skipping numerical jobs for changes
  limited to the plan or documentation while still running applicable lint and
  documentation checks. Specify a conservative changed-file rule and preserve
  an always-completing required check; path-filtering an entire required workflow
  can leave its check pending. Workflow, dependency, source, test, and fixture
  changes must trigger their applicable verification. Confirm repository check
  requirements before adopting this optimization.
  The final required check must inspect its dependencies' outcomes and fail
  when an applicable job fails, is canceled, or unexpectedly skips. Only the
  specified documentation/plan exemption permits numerical jobs to be skipped
  while the final check succeeds. Check completion alone is insufficient.
- **Proposed verification:** test code, dependency, workflow, documentation-only,
  and plan-only change cases; verify intentional skips are reported and required
  checks complete with the correct outcome. Include a deliberately failing
  dependency, a canceled applicable job, and an unexpected skip; each must
  prevent a successful final required check. Verify that the intended
  documentation/plan exemption permits success when the remaining applicable
  checks pass. Verify the macOS check imports the installed wheel and the
  extras jobs exercise their advertised public paths. Do not treat a missing
  license or an unexecuted compatibility job as a successful test.
- **References:** [GitHub workflow filtering](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#onpull_requestpull_request_targetpathspaths-ignore)
  and [required-check failure and skip behavior](https://docs.github.com/en/pull-requests/how-tos/merge-and-close-pull-requests/troubleshooting-required-status-checks#handling-skipped-but-required-checks).

### `.github/workflows/build.yml`, `publish-image.yaml`, and `docker/Dockerfile`

#### CI-03 — Bind published distributions and Docker images to the verified release [release-correctness proposal]

- **Finding:** the Docker workflow follows a successful PyPI publication, but
  the Dockerfile installs unversioned `solar-data-tools[dask]` from PyPI and
  publishes only `latest`. The image is not explicitly tied to the release that
  triggered it. The `workflow_run` checkout also defaults to the default branch,
  so the Docker build definition can differ from the triggering release.
  The release build also uses `sudo pip` / `sudo python3` and
  repeats build steps separately from the PR build check.
- **Proposed correction:** select the triggering release revision explicitly
  and build the image using either its verified wheel or an exact published
  version. Check out the Dockerfile and build context at that release revision.
  When using workflow artifacts, download them from the triggering
  `github.event.workflow_run.id` and verify their release revision and package
  version. Publish a versioned image tag alongside `latest`, with the package
  version recorded and checked. Use the selected Python without `sudo` in the
  release build. Apply the distribution validation established in CI-01 to the
  release artifacts and publish those same validated artifacts. Preserve the
  existing PyPI trusted-publishing mechanism.
- **Sequence and verification:** address before the next release that uses this
  publication path, after the CI-01 distribution check is established. Validate
  checkout revision, artifact run ID, and package-version agreement, including
  when the default branch has advanced since the release. Validate the Docker
  build locally or in a nonpublishing job, including its Dask dependency
  resolution. Coordinate the Docker and extras pins with PKG-01 and preserve
  PKG-02's joint dependency resolution. Actual PyPI or Docker Hub publication and credential
  changes require their own authorization; this plan entry does not trigger them.
- **Reference:** [GitHub `workflow_run` revision and artifact semantics](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_run).

### Distribution validation

#### QA-02 — Complete installed-wheel verification

- **Evidence to date:** PKG-02 verified the Dask extra, S3 and runner imports
  and all 11 Dask tests outside the checkout. The reviewed wheel came from
  a Git-backed source tree. Section 9 records a separate missing-fixture
  observation for a plain source copy.
- **CI integration:** CI-01 supplies the first automated build, metadata, and
  installed-wheel checks. CI-02 adds compatibility/extras checks as their
  contracts are resolved. The broader public-flow, asset, license, and native
  model-artifact verification below remains open until separately completed.
- **Proposed verification:** when authorized, install the built wheel in an
  isolated environment, run outside the checkout, and exercise representative
  imports, packaged resources, optional extras, and license contents. Coordinate
  with PKG-01, OUT-02 and LICENSE-01. Include SHADE-02's deferred loading
  behavior in the installed-wheel checks.
  Include PKG-03's fitted outage-model save/load/predict lifecycle with the
  native quantile implementation, and PROF-02's default threshold-estimation
  path on the base installation. Source-checkout imports and constructor-only
  checks do not exercise these contracts.

### `tests/` and public documentation

#### QA-03 — Focused contract coverage is missing for the reported failures

- Level 1 covered fitting-stage arguments, prediction state and residuals.
  The [next outage package](#next-consolidated-work-package) covers classifier
  selection, dimension changes, the exported split and the integrated lifecycle.
- Include numerical failure-result propagation, independent-stage continuation,
  dependency skips, and partial `DataHandler`/Dask reports (DH-07). A returning
  pipeline call must not be treated as evidence that every stage succeeded.
- DH-05/DH-06 added public wrapper checks for calendar aggregation and
  preprocessing prerequisites and verified the failed-daylight skip. Include
  explicit preprocessing prerequisites and full-record clear-day eligibility
  checks for profiling (PROF-02/PROF-03), and
  unavailable-subset/failed-fold results for sensor identification (SENSOR-02).
- Historical numerical fixtures do not independently establish objective
  semantics, observation-mask preservation, unit invariance, correct state
  transformations, or plotting purity. The follow-up checks include timezone
  warning behavior and preservation of alignment across views (DH-04),
  raw-handler mask coordinates after splitting
  (OUT-05), dimension-changing regression overrides (OUT-06), quality-score
  semantics (QUALITY-01), and zero/signed shading components (SHADE-01).
  The SHADE-01 regressions are complete. Section 9 records their results.
- DH-07 added [Dask runner tests](../tests/sdt_dask/test_runner_outcomes.py).
  DASK-01, DASK-02 and S3-02 verified forwarding, resource ownership and
  pagination locally. S3-01 still needs schema and timezone checks for both
  loaders with local fixtures and stubbed S3 reads.
- The proposed checks attached to each issue are the starting point for an
  approved verification scope, not a request for exhaustive testing or replacement
  of all existing fixtures.
- Update user-facing documentation alongside any approved contract change:
  units/cadence, solver-option support, uncertainty terminology, minimum data
  duration, optional dependencies, S3 schema/timezone handling, cluster
  ownership, orientation-selector retirement, and sampling-budget/termination
  semantics (LFA-10).
  Resolve the intended behavior before revising examples.

### `tests/solardatatools/test_signal_decompositions.py`, `test_cvx_signal_decompositions.py`, and algorithm tests

#### QA-04 — Native decomposition verification must establish mathematical contracts

- **Evidence gap:** the existing decomposition tests largely compare stored
  numerical outputs. They do not establish that solver selection preserves the
  model, that parameter updates trigger correct re-solves, or that structural
  choices recover the intended components. Tests mentioning cardinality or
  alternate backends can preserve obsolete behavior even when those options are
  silently ignored.
- **Proposed verification scope:**
  - Compare objective values and feasibility for the same convex formulation
    across CLARABEL, MOSEK when available, and other solvers within the agreed
    support scope. Do not require identical nonunique component solutions.
  - Verify that an omitted solver selects CLARABEL without hidden solver-setting
    overrides, and that explicit solver selection and solver-specific options
    reach every applicable solve unchanged. Cover repeated solves, refinement,
    candidate search, sensitivity sampling, and higher-level pipeline calls.
  - Check public weight effects, observation exclusion, finite data handling,
    role-based extraction, and solver-status handling independently of fixtures.
  - Verify DCP/DPP for reusable builders and compare updated-parameter solves
    with fresh constructions of the same model, including changing masks.
  - Evaluate the fixed IRL1 merit function independently, check decrease within
    numerical tolerance, and verify initialization/reset behavior across a
    weight path. Do not infer support correctness from subproblem termination.
  - Check first/interior/last breakpoint indices, empty-support/constant-component
    behavior, and retention of the residual loss during one fixed-support refit.
    An extra null-model solve is needed only where the agreed selector requires it.
  - Verify constant-reference endpoint checks and bounded weight extension for
    capacity and time shifts, including reference-error provenance and failure
    outcomes, as specified in CAP-02/SHIFT-01.
  - Include the short-record soiling baseline case and repeated clipping
    fits. SHADE-03 covers repeated shading fits. Review representative
    structural ambiguities at the component level,
    including the actual time corrections and capacity labels produced.
  - Verify the degradation conversion, chosen chord estimand, reporting interval,
    and nonlinear fixed-rate/tail policies in LFA-01, LFA-08, and LFA-09. Use
    analytic reference trajectories shared with the RdTools comparison, retain
    separately named annual-change diagnostics, and preserve distinct Monte Carlo
    and final fitted-rate results across repeated calls (LFA-04).
- **Compatibility decision:** historical fixtures may remain useful evidence,
  but accepting changed outputs requires an agreed model change. Replacing
  fixture values is not independent validation. Remove tests that exist solely
  to preserve retired OSD/QSS behavior after defining public retirement semantics.
- **Performance evidence:** the source-derived counts in SD-06 identify repeated
  work, not measured savings. Benchmark the agreed models only after correctness
  checks, recording graph construction/canonicalization separately from solving.
  SD-07 adds bounded first-compilation and repeated-solve memory verification,
  with source-confirmed allocation paths distinguished from externally reported
  RSS and timing measurements. Check preservation of the mathematical model
  alongside memory behavior; passing DCP/DPP checks does not establish the latter.

## 9. Issue decision and completion record

Active issues and corrections remain **proposed; implementation unapproved**
unless an issue-specific record below states otherwise. SD-02's standalone OSD
repair is superseded by the recorded retirement direction; its indexing example
remains relevant to the replacement. Use the following record for a selected
item, adding entries only as decisions are made. The status of one issue does
not alter another issue's authorization.

```text
Issue ID(s):
Date and current revision:
Owner disposition: pending / accepted / revised / rejected / deferred
Agreed mathematical or API contract:
Authorized work and boundaries:
Open questions:
Changes made, if authorized:
Verification actually performed and results:
Remaining limitations:
Human review outcome:
```

Completion of an individual item requires the agreed correction (if any), the
agreed evidence, and human review. Rejected or deferred findings remain recorded
with their rationale rather than being silently removed. Closing an item or
finishing this plan does not certify excluded behavior or a higher assurance
register.

### 2026-10-21 — Focused decomposition review incorporated

- **Owner direction:** native CVXPY implementations in this project; retire OSD;
  support appropriate solvers including CLARABEL and MOSEK; emphasize
  simplification, IRL1, Tier-3 selection, and reusable parameterized problems.
- **Plan disposition:** revise SD-01 and SD-03, supersede the standalone SD-02
  repair, and incorporate the location-specific findings and proposals from the
  focused re-review. Mathematical choices such as the seasonal representation,
  penalty normalization, and structural selection rules remain open.
- **Authorized work completed:** creation and subsequent revision of this working
  plan. The reviews used source inspection and algebraic reasoning. No package
  implementation, test execution, numerical solve, benchmark, build, dependency,
  or infrastructure change is recorded as completed here.
- **Implementation boundary:** issue-specific direction and substantial human
  input remain required. Updating this document does not approve its proposed
  corrections or verification work.

### 2026-10-21 — Degradation-rate alignment with RdTools incorporated

- **Owner direction:** move toward a unified degradation-rate approach with the
  adjacent RdTools project. The supplied review was checked against both local
  sources; the RdTools revision and inspection limits are recorded above.
- **Plan disposition:** narrow LFA-01 to consistent annual-rate conversion and
  add LFA-08 for the proposed compound endpoint chord as the overall rate. Median
  annual change may remain as a separately named diagnostic. The proposed common
  year is 365.2425 days. Record the estimand and reporting-domain choice before
  implementation; this plan update does not itself finalize those choices.
- **Open decisions:** the nonlinear flat-tail assumption, reporting interval and
  missing-endpoint policy, nonlinear fixed-rate behavior, and public exposure of
  Monte Carlo summaries versus final fitted rates. LFA-09 and the revised LFA-04
  make these separate from the conversion fix. LFA-02 sensitivity terminology and
  LFA-03/LFA-04 repeatability corrections remain applicable.
- **Work completed:** plan revision and read-only source comparison. No source
  edits in either package, test execution, or numerical solves were performed
  for this update. Implementation and verification remain subject to
  issue-specific direction and substantial human input.

### 2026-10-21 — Follow-up public-API review incorporated

- **Evidence:** checked the supplied review against the recorded repository
  revision and the relevant existing tests. Findings are based on source
  inspection, not completed runtime reproductions.
- **New issues:** DH-04 for final timezone-correction consistency; DH-05/DH-06
  for Bundt calendar aggregation and initialization; QUALITY-01 for the dataset
  score contract; SENSOR-02 for unavailable subsets and failed folds; OUT-06
  for dimension-dependent regression weights; PROF-03 for day selectors; and
  LFA-10 for the sampling-budget and termination contract.
- **Refinements:** extend TIME-02 to exported `make_2d`, OUT-05 to original
  handler mask coordinates, SHADE-01 to zero and signed components, and PROF-02
  to initially unprocessed handlers. Strengthen SD-01/SD-03 with component-level
  argument meanings and preservation of structural constraints during refitting.
  Cross-reference LFA-10 from LFA-03/LFA-07 and expand QA-03 accordingly.
- **Disposition:** retain these as proposed issues and corrections, with API and
  modeling choices identified explicitly. Existing degradation-rate alignment
  proposals remain intact. Only this working document was edited; no package
  source, tests, dependencies, or sibling-project files were changed, and no
  tests, numerical solves, installations, or builds were run for this update.
  Implementation continues to require issue-specific direction and substantial
  human input.

### 2026-10-21 — First decomposition design decisions recorded

- **Issue IDs:** SD-01, SD-04, SD-05, and SHIFT-01; related refitting work in SD-03.
- **Owner disposition:** accept Fourier seasonality with physical period
  $P=365.2425$ days as the common default, allowing explicit model-specific
  exceptions. Harmonic counts, regularization, and intercept allocation remain
  to be specified.
- **Owner disposition:** retain exact 365-day recurrence of the clock-shift
  component as an explicit optional model assumption, separate from seasonal
  periodicity. Selection policy and public compatibility details remain open.
- **Owner disposition:** use IRL1 as the standard step-selection procedure for
  both time shifts and capacity changes. The convex-subproblem/nonconvex-procedure
  distinction in SD-04 remains part of the mathematical specification.
- **Remaining questions:** objective and penalty normalization, seasonal level
  allocation, harmonic count/regularization, IRL1 initialization and smoothing
  scale, stopping criteria, structural-weight/support selection, fixed-support
  refitting, and public API compatibility.
- **Authorized work and outcome:** record these design choices in the working
  plan and continue resolving questions. No implementation, tests, numerical
  solves, or dependency changes were authorized or performed by this exchange.

### 2026-10-21 — Component roles, retained normalization, and refitting agreed

- **Issue IDs:** SD-01, SD-03 through SD-06, and SHIFT-01; downstream time-shift
  diagnostics in `DataHandler` and capacity-component extraction are affected.
- **Owner disposition:** for time shifts, the Fourier seasonal component carries
  the offset and is the solar-noon estimator. For capacity changes, the PWC
  component carries the offset and is the local-capacity estimator. The remaining
  time-shift reference-level convention must be resolved explicitly.
- **Owner disposition:** retain existing model choices and document them;
  broader model updates are future work. In particular, preserve the current
  residual loss families and normalization rather than adopting a new common
  scaling convention. This does not rescind the explicit design choices already
  accepted in this record.
- **Owner disposition:** use one convex fixed-support refit for both time shifts
  and capacity changes, removing the jump penalty while retaining the remaining
  objective and constraints. Support selection remains to be specified.
- **Integration consequences:** translate time-shift extraction and diagnostics
  that assume an absolute PWC level or a zero-offset seasonal deviation. Record
  the extra capacity refit in reuse/performance planning. Preserve effective
  penalty coefficients during algebraic factoring, including existing squared
  weight dependence.
- **Authorized work and outcome:** only the working plan was revised. No source
  edits, tests, numerical solves, or dependency changes were authorized or
  performed by this exchange.

### 2026-10-21 — Time-shift reference and breaking API direction agreed

- **Issue IDs:** SD-01, SD-03, SD-06, and SHIFT-01; DH-04 remains a separate
  overall timezone-correction issue.
- **Owner disposition:** set the first time-shift PWC segment to zero. The
  Fourier component carries the solar-noon offset relative to that initial
  clock regime. This replaces the previous reference-clock heuristic for
  relative corrections and applies during discovery and fixed-support refitting.
- **Owner disposition:** allow a cleaner breaking public API with an explicit
  migration guide. Specify replacement calls, outputs and component roles,
  solver options, and retirement of obsolete arguments before implementation.
- **Remaining questions:** IRL1 numerical policy, jump-support selection,
  structural-parameter selection, and concrete API/result design. Broader
  unapproved model changes remain future work.
- **Authorized work and outcome:** only this working document was edited.
  No source changes, tests, numerical solves, or dependency work were authorized
  or performed by this exchange.

### 2026-10-21 — IRL1 stopping, capacity support, and Tier-3 design scope agreed

- **Issue IDs:** SD-03/SD-04, CAP-01/CAP-02, and SHIFT-01.
- **Owner disposition:** retain each estimator's existing $\epsilon=0.1$ and
  use tolerance-based stopping on the fixed IRL1 log-sum merit function with a
  hard iteration cap. Specify the test, tolerances, cap, and termination reporting
  before implementation.
- **Owner disposition:** define capacity support by final IRL1 first differences
  exceeding 0.001 log units; use that support for the convex refit and form
  capacity labels afterward. Label bins and physical/model-selection thresholds
  have separate meanings.
- **Scope interpretation subsequently corrected:** this entry originally
  extended replacement selection design to both estimators. The owner clarified
  that capacity selection is the intended archetype and should be preserved;
  the replacement Tier-3 design applies to time shifts. The clarification below
  supersedes that broader interpretation.
- **Authorized work and outcome:** record decisions and continue specification.
  Only this working plan was edited. Required future validation is not an
  authorization to run tests or experiments now; no code, dependency, or
  numerical-execution changes were made.

### 2026-10-21 — Tier-3 scope corrected to follow the capacity archetype

- **Owner clarification:** the capacity change detector is well designed and
  supplies the archetype for the skill's Tier-3 discussion. It may be reviewed
  for focused issues; sweeping selection changes are outside the requested scope.
  Time-shift detection is the estimator requiring an update to Tier-3 selection.
- **Plan correction:** retain capacity's component-based screening and smallest
  qualifying-weight choice. Narrow CAP-01 to metric naming and unused split
  cleanup, and CAP-02 to the reference/fallback description and behavior. Use
  this design as the starting point for time-shift screening, with its physical
  thresholds still requiring owner input and validation.
- **Withdrawn proposals:** the new abstention/ambiguity machinery, stability as
  a primary selection framework, and a separate refit of every candidate support.
  None was adopted. The earlier single final fixed-support refit, IRL1 numerical
  decisions, component roles, and API migration direction remain in effect.
- **Evidence:** reread the skill's Tier-3 guidance and inspected the capacity
  screening code. The skill calls for judging the component rather than tuning
  its structural parameter by reconstruction holdout error. The withdrawn
  framework was an additional proposal, not a requirement of that guidance.
- **Authorized work and outcome:** only the working plan was corrected. No
  source changes, tests, numerical solves, installations, or builds were performed.

### 2026-10-21 — Finite TV threshold and capacity-grid assumption clarified

- **Owner correction:** there is a finite critical TV weight above which the
  capacity component has no changes. The current implementation does not
  calculate the threshold and assumes its weight grid extends far enough; the
  owner expects that it does.
- **Plan correction:** CAP-02 now concerns checking or certifying that endpoint,
  not requiring a separately constrained no-change model. No inadequate grid
  endpoint has been demonstrated. Record the KKT certificate and a conservative
  inexpensive bound with the current objective normalization; their numerical
  verification and any implementation remain future, issue-specific work.
- **Scope:** preserve the capacity selector and the previously agreed algorithmic
  changes. Only this working document was revised; no tests or numerical solves
  were performed.

### 2026-10-21 — Minimum detectable clock shift and correction rounding specified

- **Owner decision:** five minutes ($1/12$ hour) is the minimum detectable clock
  shift. Record this in SHIFT-01 and SD-03 for meaningful-jump screening and
  pooled support extraction, superseding the existing three-minute cutoff.
- **Owner decision:** default to nearest-sample correction rounding and keep
  whole-hour rounding optional. Apply the default consistently across public
  entry points and document it in the migration guide. Detection uses the
  unrounded fitted component; the applied correction is limited by sample
  cadence.
- **Scope:** only this working plan was edited. No source changes, tests, or
  numerical solves were performed.

### 2026-10-21 — Clock-change frequency bound specified for validation

- **Owner direction:** very large clock-change counts usually indicate a
  problem. Use ten changes per year as a proposed safe screening bound in
  SHIFT-01, subject to thorough testing at implementation time.
- **Validation scope:** all algorithm changes require thorough implementation
  testing. Recording the proposed bound does not establish its adequacy or
  authorize implementation or test execution in this planning discussion.
- **Scope:** only this working plan was edited; no code changes or numerical
  experiments were performed.

### 2026-10-21 — Time-shift fit-improvement screen and fallback agreed

- **Owner decision:** use a 2% minimum in-sample fit-improvement screen relative
  to a constant-shift fit, measured with the existing squared residual loss and
  subject to validation. Together with the five-minute minimum jump and the
  proposed ten-changes-per-year bound, this defines the candidate screens for
  choosing the smallest qualifying weight.
- **Owner decision:** if no candidate qualifies, return a constant shift
  component, hence $c=0$ and no relative clock correction under the agreed
  first-segment reference. Apply the same fallback when the constant-shift
  reference fit has zero residual error.
- **Scope:** only this working plan was edited. No implementation or numerical
  validation was performed.

### 2026-10-21 — Shift recurrence made opt-in; recommendation flag proposed

- **Owner decision:** exact 365-day clock-shift recurrence is explicitly opt-in,
  default off. Remove the automatic periodic retry in the pipeline. Revise
  DH-02 accordingly instead of preserving and repairing that retry path.
- **Owner direction:** test a recommendation flag during implementation. The
  flag advises consideration of recurrence without enabling it automatically;
  its trigger and effectiveness require evaluation. Any seasonal-RMS diagnostic
  must exclude the Fourier offset.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — IRL1 iteration-limit behavior agreed

- **Owner decision:** when successful convex solves reach the IRL1 iteration
  cap without meeting the stopping tolerance, use the last iterate through
  selection/refitting and report that the cap was reached. Preserve this
  termination information in the final result; do not report convergence.
- **Remaining numerical specification:** stopping tolerances, the cap value,
  iteration counting, and treatment of numerical merit increases still require
  specification and implementation-time validation.
- **Scope:** only this working plan was edited. No code changes, tests, or
  numerical experiments were performed.

### 2026-10-22 — Degradation endpoint chord adopted; median comparison retained

- **Owner decision:** report the compound endpoint chord as the overall
  degradation rate and retain median annual change as a separately labeled
  comparison. Compute both from the same fitted component and reporting interval;
  their difference for nonlinear trajectories is meaningful, not an extraction
  inconsistency.
- **Related decisions:** the separate decisions below remove the forced flat
  tail, select the admitted-observation span for rate reporting, reject fixed-rate
  input for nonlinear models, and set the common annualization convention.
  Changing the estimand is distinct from repairing the inverse rate conversion
  in LFA-01.
- **Scope:** only this working plan was edited. No source changes, tests, or
  numerical experiments were performed.

### 2026-10-22 — Nonlinear degradation tail constraint removed from the design

- **Owner decision:** remove the forced flat tail while retaining monotonicity
  and smoothness. Preserve the existing initial-value anchor; the nonlinear
  trend extends over the full grid. The reporting interval is specified in the
  subsequent decision below; the later fixed-rate decision rejects that input
  for nonlinear models.
- **Source check:** the current RdTools monotone trend uses a non-increasing
  constraint and squared second-difference penalty, with its optional end-drop
  penalty off by default. Record that component-level alignment in LFA-09;
  agreement of complete fitted decompositions is not implied.
- **Scope:** only this working plan was edited. The RdTools source was inspected
  read-only. No code changes, tests, or numerical experiments were performed.

### 2026-10-22 — Degradation reporting interval specified

- **Owner decision:** use the first-to-last admitted-observation span for
  degradation-rate reporting. Determine its endpoints from the base fit mask
  before Monte Carlo subsampling and hold them fixed across draws.
- **Extraction contract:** both the overall chord and median annual-change
  comparison use fitted trend values over that span. Leading/trailing grid
  points outside the span are excluded; internal gaps retain their elapsed time.
  Report the interval and duration explicitly.
- **Scope:** only this working plan was edited. No source changes, tests, or
  numerical experiments were performed.

### 2026-10-22 — Nonlinear fixed-rate input rejected

- **Owner decision:** reject supplied fixed-rate input for nonlinear degradation
  models. Continue to support freely fitted nonlinear trends with `deg_rate=None`.
- **Final-fit consequence:** a Monte Carlo summary must not be implicitly
  supplied as a fixed rate to the final nonlinear fit. Preserve the summary and
  final fitted chord as distinct results, alongside the separate within-fit
  median annual-change comparison.
- **Scope:** only this working plan was edited. No source changes, tests, or
  numerical experiments were performed.

### 2026-10-22 — Degradation annualization convention agreed

- **Owner decision:** use $P=365.2425$ days consistently in fixed-rate
  conversion and degradation-rate extraction and reporting. Retain the
  median comparison's 365-day lag, annualizing each log change by $P/365$
  before conversion to a percentage change.
- **Consistency:** apply the same convention to the overall chord, the median
  annual-change comparison, and all Monte Carlo rate draws and summaries.
  Agreement of these summaries for linear log trends is a verification case;
  nonlinear summaries can legitimately differ.
- **Scope:** only this working plan was edited. No source changes, tests, or
  numerical experiments were performed.

### 2026-10-22 — Direct RdTools soiling formulation adopted for loss-factor analysis

- **Owner decision:** adopt the improved, lower-memory RdTools soiling convention
  with appropriate testing. Replace the sawtooth dictionary with a nonpositive
  log-soiling signal, an unsquared L2 penalty on downward increments, and an L1
  magnitude penalty, as specified in LFA-06.
- **Validation:** evaluate component recovery and attribution, parameterized
  solve reuse, and measured peak memory and runtime at implementation time.
  This is a model change; equality with dictionary-model outputs is not required.
- **Subsequent decision:** adopt RdTools' associated component-based weight
  selection and post-selection IRL1 refinement in place of random stiffness
  perturbations, preserving SDT's quantile loss. Select once per estimation run
  and hold the model and selected weight fixed across Monte Carlo draws.
- **Scope:** only this working plan was edited. RdTools source was inspected
  read-only; no implementation, tests, or memory/runtime experiments were run.

### 2026-10-22 — RdTools soiling workflow adopted with SDT quantile loss preserved

- **Owner decision:** adopt RdTools' component-based soiling weight selection
  and two cleaning-interval IRL1 refinement solves, with LFA validation, in place
  of random soiling-stiffness perturbations.
- **Owner requirement:** retain the quantile loss configuration in SDT. Preserve
  its configured quantile level, loss normalization, and existing quantile-level
  perturbations; validate transferred soiling weights and screening criteria
  under that loss.
- **Subsequent decision:** run soiling selection once and hold the selected
  model and weight fixed across sensitivity draws. The two post-selection
  refinements remain part of each selected-soiling draw.
- **Scope:** only this working plan was edited. Source inspection was read-only;
  no implementation, tests, or numerical experiments were performed.

### 2026-10-22 — Soiling selection held fixed across sensitivity draws

- **Owner decision:** select the soiling model and weight once at the configured
  quantile and base observation mask, then hold them fixed across the run's
  sensitivity draws. Repeat the two refinement solves within each draw that
  includes soiling, recomputing its interval weights from its own fitted signal.
- **Integration:** retain SDT's quantile/subsample sensitivity procedure. The
  resulting summaries are conditional on the selected model and weight. A new
  independent estimation run performs fresh selection; problem reuse must not
  introduce stale selection or adaptive weights.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Missing-energy outage-accounting convention clarified

- **Owner clarification:** the established treatment counts missing-energy gaps
  as energy not produced relative to baseline and includes them in the outage
  factor used for Shapley attribution. Preserve that convention in LFA-05.
- **Separation of roles:** retain baseline energy on gap dates and account for
  zero production there, while excluding missing observations from the log fit.
  Preserve the distinction between missing and measured-zero inputs and the
  existing Shapley allocation of interactions. Document the accounting meaning
  of the outage bucket; temporary sampling exclusions are not physical gaps.
- **Scope:** only this working plan was edited. No source changes, tests, or
  numerical experiments were performed.

### 2026-10-22 — Positive production retained on outage-flagged days

- **Owner decision:** retain positive reported energy in totals for days marked
  with an outage flag, while excluding those dates from fitting. Keep this
  separate from the missing-energy convention, which accounts for zero
  production on genuinely unobserved dates.
- **Attribution consequence:** replace binary deletion for partially productive
  flagged dates with a factor construction that reproduces their retained
  production and preserves Shapley additivity. The subsequent decision below
  resolves the factor construction and treatment of ratios above one in LFA-05.
- **Scope:** only this working plan was edited. No source changes, tests, or
  numerical experiments were performed.

### 2026-10-22 — Bounded outage factors with residual excess production

- **Owner decision:** on flagged days use $o_t=\min\{1,E_t/q_t\}$ and
  $w_t=\max\{1,E_t/q_t\}$, where $q_t>0$ is fitted production before weather
  and outages. Retain $o_t=0$, $w_t=1$ on missing days.
- **Accounting:** the combined factors reproduce reported production, preserve
  Shapley additivity, and keep outage contributions nonpositive. Shortfalls on
  flagged dates enter the outage factor by convention; this does not identify
  their physical cause. Flagged observations remain excluded from fitting.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Negative production is a data-validity failure

- **Owner clarification:** negative daily production is nonphysical in this
  application and belongs to upstream SDT data validation and processing.
  Remove its treatment from the open accounting questions in LFA-05; the
  suggested conversion to missing energy or outage accounting is withdrawn.
- **Scope:** only this working plan was edited. No implementation or tests
  were performed.

### 2026-10-22 — Standalone soiling shares the native LFA formulation

- **Owner decision:** share the agreed native LFA formulation and soiling
  selection/refinement workflow through a thin standalone interface, retaining
  SDT's quantile loss.
- **Disposition:** SOIL-01 through SOIL-04 now specify replacement of the
  separate additive estimator. Use the multiplicative factor extracted from
  log-soiling for correction, share model construction and solve logic, and
  document the model/API migration. Separate repairs of the old slope penalty
  and second-difference IRL1 loop are superseded.
- **Subsequent clarification, 2026-11-11:** LFA is the supported soiling
  interface. The thin-standalone-interface requirement in this entry is
  superseded by the retirement/migration proposal at SOIL-01 through SOIL-04.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Required quantile functionality moves into SDT

- **Owner decision:** move the required `spcqe` functionality into native CVXPY
  code in SDT, replacing the dependency. The proposed upstream-release path is
  superseded.
- **Disposition:** PKG-03 now includes shared periodic quantile fitting and
  transformation for PVQuantiles and anomaly detection, native Fourier helpers
  for capacity, and removal of the remaining dependency path to OSD. Preserve
  model and weight semantics except where changes are already agreed, and
  document the public-object and configuration migration.
- **Scope:** only this working plan was edited. Call sites were inspected
  read-only; no implementation, tests, or numerical experiments were performed.

### 2026-10-22 — Explicit unit handling adopted

- **Owner decision:** remove magnitude-based unit inference; honor supplied
  units and retain the existing W default.
- **Disposition:** DH-03 now specifies unit propagation to daily energy and
  loss accounting, and numerical conversion at requested display boundaries.
  No automatic-inference mode is retained.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Closest observation retained for timestamp collisions

- **Owner decision:** when observations collide during timestamp snapping,
  retain the observation closest to the grid timestamp and report the collision.
- **Disposition:** TIME-01 separates collision resolution from the requirement
  that each source observation populate at most one grid entry. Preserve empty
  bins as missing and verify the selected source row and observation mask.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Timezone warnings replace automatic offset correction

- **Owner direction:** provide a warning when significant production near
  midnight suggests the timezone is substantially wrong, replacing automatic
  timezone adjustment.
- **Disposition:** DH-04 now retires both inferred timezone-correction paths
  and specifies an advisory diagnostic. The proposed boundary-extension versus
  truncation choice is superseded. Preserve separately requested relative
  clock-shift correction and explicit timezone utilities; update migration and
  reporting guidance accordingly.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Bundt plotting requires explicit preprocessing

- **Owner decision:** require preprocessing before `plot_bundt`; do not launch
  it automatically from the plotting method.
- **Disposition:** DH-06 specifies explicit prerequisite checks and a clear
  error directing the caller to `run_pipeline`, including for incomplete
  analysis state.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Dataset quality uses the documented passing fraction

- **Owner decision:** the standalone `dataset_quality_score` reports the
  documented fraction of passing days. Continuous density ratios remain daily
  diagnostics.
- **Disposition:** QUALITY-01 now specifies Boolean aggregation and separates
  baseline-fitting thresholds from daily acceptance criteria. Preserve the
  handler's existing overall-quality definition based on `no_errors` flags.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Sensor identification retains usable subset rankings

- **Owner decision:** return rankings for usable subsets and flag incomplete
  coverage when another subset lacks sufficient validation data.
- **Disposition:** SENSOR-02 preserves available results without claiming
  agreement across untested conditions. Report observed disagreement and
  incomplete coverage distinctly.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Small degradation-sampling budgets remain available

- **Owner decision:** allow smaller diagnostic sampling runs with incomplete
  results, rather than reject budgets below twenty.
- **Disposition:** LFA-10 enforces the requested maximum, returns the collected
  diagnostic draws, and distinguishes insufficient draws from a normal summary
  and from stabilization. The minimum cannot cause the budget to be exceeded.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Failed sensitivity draws consume the attempt budget

- **Owner decision:** record numerical failures, count them toward `max_samples`,
  exclude them from statistics, and continue within the remaining budget.
- **Disposition:** LFA-10 distinguishes attempted, successful, and failed draws.
  Only successful draws enter the summary and stabilization checks; exhausted
  budgets return the collected results with the appropriate completion status.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Cumulative-minimum postprocessing adopted for nonlinear rates

- **Owner decision:** adopt cumulative-minimum postprocessing for nonlinear
  degradation-rate extraction, following the inspected RdTools convention.
- **Disposition:** LFA-08 applies it to both the overall chord and median annual
  change, in sensitivity draws and final reporting. Retain the raw fitted trend
  separately, keep the agreed reporting interval, and distinguish the reporting
  transformation from a change to the fitted decomposition or loss accounting.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Scalar quantile smoothing retains annual Fourier mode only

- **Owner decision:** retire the scalar quantile smoother's nonperiodic option
  and support annual Fourier mode only.
- **Disposition:** SD-01 now specifies one annual model across solvers and an
  explicit migration for the removed periodicity toggle. This does not retire
  the separate opt-in recurrence assumption for clock shifts.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Orientation estimation uses full-record clear-day eligibility

- **Owner decision:** use eligible clear days across the full record and retire
  the extra selectors in both orientation-estimation APIs.
- **Disposition:** PROF-03 replaces calendar-range and all/cloudy selector
  repairs with their explicit retirement. Preserve applicable observation
  eligibility checks, remove seasonal-range sweeps, and document the migration.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — XGBoost remains optional and the ensemble remains the default

- **Owner decision:** provide XGBoost through an optional anomaly extra while
  retaining the ensemble default.
- **Disposition:** OUT-02 specifies the extra, conditional imports, and clear
  installation errors for classifiers that require it. Preserve classifier
  choices and ensemble membership, and verify the base and extra installations.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — TiltAzimuthStudy requires explicit preprocessing

- **Owner decision:** require an already preprocessed `DataHandler` rather than
  automatically invoking `run_pipeline` during study construction.
- **Disposition:** PROF-02 specifies prerequisite checks, a clear error for
  unprocessed or incomplete state, and migration guidance. Retain the separate
  corrections to the decomposition call and use of its outputs.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Dask CSV ingestion retires Cassandra-specific parsing

- **Owner decision:** retire the Cassandra-specific path after confirming that
  S3-01 concerns input loading for the Dask runner.
- **Disposition:** S3-01 now specifies timestamp/power CSV input, removal of the
  Cassandra pivot and implicit UTC−8 shift, and migration of legacy exports.
  The proposed optional Cassandra mode is superseded. The related cleanup also
  covers the companion `LocalFiles` Cassandra option; ordinary local CSV loading
  remains supported.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Failed IRL1 refinements retain the last successful iterate

- **Owner decision:** for time-shift and capacity IRL1, retain the last successful
  iterate after a numerical refinement failure and report the failure. An initial
  fit failure leaves no usable candidate.
- **Disposition:** SD-04 specifies retention within the same candidate, continued
  selection/refitting, and separate failed-refinement termination. SD-06
  distinguishes this deliberate recovery from accidental reuse of stale solver
  values. Failed solver output must never supply the retained estimate.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Failed fixed-support refits return the selected IRL1 estimate

- **Owner decision:** return the selected IRL1 estimate if the final
  fixed-support refit fails, and flag that failure.
- **Disposition:** SD-03 preserves the penalized candidate and distinguishes it
  from a successful fixed-support refit. Labels, corrections, and plots use the
  returned components consistently; selected support and IRL1 termination remain
  separate diagnostics. CAP-02 records the corresponding label fallback.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Inaccurate optimal solves receive qualified acceptance

- **Owner decision:** accept `optimal_inaccurate` with numerical checks and an
  explicit warning.
- **Disposition:** SD-06 requires finite values and passing numerical feasibility
  checks, retains the solver status, and propagates the qualification with
  accepted estimates. Unusable results follow the relevant stage's failure
  policy; feasibility alone is not an optimality certificate.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Dask cleanup remains with the caller

- **Owner decision:** the caller manages cleanup; `Runner` never shuts down the
  supplied cluster.
- **Disposition:** DASK-02 preserves the supplied client and cluster on success
  and failure, removes the proposed runner shutdown option, and assigns explicit
  cleanup to caller code in examples and migration guidance.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Native decomposition functions return one result object

- **Owner decision:** return one lightweight object with named components and
  diagnostics from each low-level native decomposition function.
- **Disposition:** SD-01 replaces positional tuples and `return_all` variants
  with consistent role-based access and explicit solve/refinement outcomes.
  SD-06 separates returned result values from the mutable, reusable solver
  workspace. Exact names and migration examples remain implementation
  specifications to settle before source changes.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — Weight searches continue over usable candidates

- **Owner decision:** continue time-shift and capacity selection over usable
  candidates and report failed weights.
- **Disposition:** SD-04 excludes numerically failed initial fits from screening
  and records incomplete paths. CAP-02 and SHIFT-01 require usable references
  and distinguish numerical failure from the existing no-qualifying-candidate
  fallback. No screening thresholds or ranking rules are replaced.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-10-22 — The refactored package requires NumPy 2.x

- **Owner decision:** require NumPy 2.x and retire NumPy 1.x support.
- **Disposition:** PKG-01 retains the removed-API corrections and withdraws
  `np.concat` as a compatibility defect under the chosen target. Validate exact
  bounds and align the base package, Dask extra, Docker requirements, CI, and
  migration documentation with supported Python/dependency combinations.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Provisional IRL1 numerical defaults specified

- **Owner decision:** use one ordinary-l1 initialization, at most twenty
  reweighted solves, and a relative fixed-merit decrease tolerance of $10^{-4}$
  as configurable starting values, with validation before adoption. Exactly
  zero merit stops immediately; increases are not convergence.
- **Disposition:** SD-04 records the stopping inequality, solve-count convention,
  and numerical/runtime comparisons needed to evaluate these defaults.
  Treatment of numerical merit increases remains to be specified separately.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — IRL1 rejects excessive merit increases

- **Owner decision:** reject a step whose fixed log-sum merit increase exceeds
  numerical tolerance, stop reweighting, retain the preceding iterate, and
  report the increase.
- **Disposition:** SD-04 defines a separate merit-increase termination outcome
  while retaining the candidate for selection/refitting. The rejected solve's
  status and merit values remain diagnostic information. The numerical allowance
  for merit increases remains to be specified and validated.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Provisional IRL1 merit-increase allowance specified

- **Owner decision:** use a configurable relative allowance of $10^{-6}$ times
  the preceding merit, with no absolute term, subject to validation.
- **Disposition:** SD-04 accepts and records smaller positive increases without
  declaring convergence, rejects larger increases under the preceding decision,
  and evaluates the allowance alongside the $10^{-4}$ stopping tolerance and
  twenty-reweighting cap before adoption.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Full-grid component construction clarified

- **Owner clarification:** every component is defined over the entire time
  index. For the predefined residual costs, the residual is zero outside the
  known-set support; this is an aspect of the method's construction.
- **Disposition:** the common mathematical convention, SD-01 result contract,
  and SD-06 masking/parameterization guidance now state this invariant. Withdraw
  the proposed NaN residual output. Preserve the input mask and raw missingness
  separately from the full-grid component estimates and imputed signal.
- **Source check:** the skill's `src/signaldecomp/decompose.py` applies the
  residual cost to the full-length residual and masks the consistency equality;
  its predefined costs in `data_fidelity.py` are separable and minimized at zero.
  This confirms the construction without introducing a runtime `signaldecomp`
  dependency or changing SDT's agreed loss normalization.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Timestamp snapping defaults to half the sampling interval

- **Owner decision:** use a default tolerance of $\Delta/2$ and allow a caller
  override.
- **Disposition:** TIME-01 records the physical-time tolerance and retains the
  agreed one-use and closest-collision rules. Tie handling remains a documented
  implementation proposal; jitter, tolerance boundaries, and cadence cases are
  included in the verification scope.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Numerical failures support pipeline continuation

- **Owner direction:** favor documented failure and continuation over requiring
  downstream pipelines to catch a special numerical exception. Preserve failure
  information in reports during continuation.
- **Disposition:** SD-01/SD-06 use a failure result when no accepted fit exists;
  the exception-first proposal is withdrawn. Usable retained-fit fallbacks remain
  unchanged. Added DH-07 for the source-backed loss of failure information in
  handler/Dask reports and the proposed per-stage continuation contract.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Orientation decomposition uses constrained Fourier terms

- **Owner decision:** use Fourier representations with physical constraints
  for both annual terms in `find_fit_costheta`, and validate the changes.
- **Disposition:** PROF-01 adopts the common 365.2425-day period while retaining
  solstice symmetry for the incidence term and full-grid nonpositivity for both
  annual terms. Retire the earlier singleton/annual-lag equality repairs with
  the vector constructions they would have patched. Harmonic counts, phase,
  and regularization remain specifications to validate;
  verification includes downstream tilt/azimuth recovery.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Shading reconstruction uses a shared conservative map

- **Owner decision:** adopt a shared linear, energy-conserving resampling map
  for clear sky, shade, and residual, with validation.
- **Disposition:** SHADE-01 specifies common component mapping, additive
  reconstruction, and conservation under explicit integration weights. Retain
  the existing fitted model initially and verify daylight-grid/corpus
  compatibility. Dimensionless shading fractions remain a separate
  specification; the decision does not authorize a model or corpus redesign.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Shading fractions use resampled components

- **Owner decision:** calculate original-grid shading fractions as resampled
  shade divided by resampled clear sky.
- **Disposition:** SHADE-01 uses that ratio for heatmap and polar annotations,
  restricted to adequate clear-sky levels. The proposal to interpolate the
  normalized-grid fraction is superseded. Verification includes proportional
  components and varying profiles that distinguish the two procedures.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Automatic weight searches verify their constant reference

- **Owner decision:** verify the upper endpoint and extend the weight range
  only if needed, with a bounded extension, for capacity and time-shift searches.
- **Disposition:** CAP-02/SHIFT-01 retain sufficient existing grids and specify
  reporting of added weights and the accepted constant-component reference.
  Use that reference's residual error for the 2% screen; distinguish numerical
  constancy from meaningful-jump thresholds. Preserve the existing component
  criteria and report unsuccessful selection if the bounded procedure cannot
  establish a usable reference. No failure of the existing capacity endpoint
  has been demonstrated.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — CLARABEL defaults and CVXPY pass-through agreed

- **Owner decision:** use CLARABEL with its default settings as the default;
  allow pass-through to CVXPY for other solvers and solver-specific settings.
- **Disposition:** SD-01/SD-06 specify the default, option forwarding through
  all applicable solve stages, and retirement of silent solver substitution.
  Keep solve configuration separate from model selection, numerical acceptance,
  and IRL1 termination. Include migration examples and forwarding verification.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Final linear loss fitting uses the sampled median rate

- **Owner decision:** after a completed sensitivity run and absent an overriding
  caller-supplied fixed rate, fix the final full-data linear degradation fit to
  the median of the sampled endpoint-chord rates.
- **Disposition:** LFA-04 makes this an explicit final-phase constraint using
  LFA-01's exact annual-rate conversion. Keep draw rates freely estimated,
  restore the base mask and configured quantile for final fitting, and retain
  the sampled summary separately. LFA-07 follows the same phase distinction;
  nonlinear final fits remain unconstrained by the sampled summary.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Incomplete sensitivity permits a free-rate final fit

- **Owner decision:** with fewer than twenty successful sensitivity draws and
  no supplied fixed rate, attempt a full-data fit with a freely estimated
  linear rate and flag sensitivity as incomplete.
- **Disposition:** LFA-04/LFA-10 separate the final-fit outcome from sensitivity
  completeness. A successful fit can provide loss attribution and a labeled
  freely estimated rate without creating a completed sensitivity summary.
  Preserve samples and failure diagnostics, restore the base model settings,
  and keep the final fit outside the sensitivity-draw budget and counts.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Unstabilized sampling retains its median after twenty successes

- **Owner decision:** when the sampling budget is exhausted with at least
  twenty successful draws, use the sampled median for the final linear fit
  and flag lack of stabilization.
- **Disposition:** LFA-04/LFA-10 retain the sensitivity percentiles and explicit
  budget-exhausted/not-stabilized warning. LFA-07 preserves that qualification
  during final fitting. The free-rate fallback remains specific to fewer than
  twenty successful draws; a consolidated outcome table distinguishes the
  three cases without changing the sampling budget or nonlinear model.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Supported soiling analysis is the main LFA

- **Owner clarification:** the supported soiling analysis is the main
  loss-factor analysis; a standalone soiling analysis may not survive.
- **Disposition:** remove the requirement for a thin standalone wrapper from
  LFA-06 and SOIL-01 through SOIL-04. Propose retirement of the legacy standalone
  entry points and their exports, with migration to LFA. Retain the defect
  evidence and applicable mathematical verification without requiring a second
  public estimator. Withdraw the standalone quantile-default question; LFA's
  existing configurable quantile loss and default remain in effect.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed; public API removal remains proposed.

### 2026-11-11 — Standalone soiling retirement confirmed

- **Owner decision:** retire the existing standalone soiling algorithm and
  direct users to LFA.
- **Disposition:** LFA-06 and SOIL-01 through SOIL-04 now record retirement as
  the agreed direction, superseding the earlier tentative retirement proposal
  and thin-wrapper requirement. Migrate the standalone public entry points,
  exports, examples, and documentation to LFA, with explicit changed-model and
  component-extraction guidance. Preserve the legacy findings as evidence;
  implementing their separate repairs is no longer the planned work.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed. Source removal requires issue-specific
  implementation direction.

### 2026-11-11 — The final-fit rate is the reporting headline

- **Owner decision:** use the final-fit rate as the headline degradation rate.
- **Disposition:** LFA-04/LFA-08 bind `degradation_rate` to the accepted final
  fit's overall endpoint chord under the agreed reporting transform. Retain
  the sensitivity median and percentiles separately from the headline and from
  the within-fit median annual-change comparison. LFA-02 clarifies the
  sensitivity labels and legacy bound-attribute migration. An unavailable final
  fit leaves the headline unavailable without discarding a valid sensitivity
  summary.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Short-record LFA warns and attempts the configured model

- **Owner decision:** warn and attempt the configured LFA model on records
  shorter than one year.
- **Disposition:** LFA-06/SOIL-03 retain warning-and-continuation with a recorded
  applicability warning, without adopting the retiring standalone algorithm's
  automatic removal of seasonality. Validate component recovery and usable
  record lengths; retain ordinary configuration and numerical acceptance checks.
- **Decision-pass assessment:** the major owner-level choices identified in
  this review are now recorded. The remaining specification and evidence work
  is consolidated near the beginning of this document by code location. This
  assessment does not mark the issues implemented, validate the algorithms, or
  authorize source changes or experiments.
- **Scope:** only this working plan was edited. No implementation, tests, or
  numerical experiments were performed.

### 2026-11-11 — Follow-up assessment exposes interactions and public callers

- **Review disposition:** incorporate the recurrence/pooling and clear-sky
  counterexamples, clock-coordinate mismatch in dilation, Dask duration gate,
  LFA provenance and numerical-search gaps, and quantile evaluation/artifact
  contracts into their existing issue entries. Add the related cadence,
  eligibility, dependency-gate, plotting, and XGBoost fitting findings at their
  owning locations. Retain all 62 issue IDs and settled model policies.
- **Evidence:** current local source, local upstream dependency source, and
  algebraic reasoning support these additions. Runtime, component-recovery,
  performance, and installed-wheel verification remain proposed.
- **Planning correction:** the earlier question-pass closure was premature.
  The remaining-specifications table now names the public verification paths
  and distinguishes remaining choices from already agreed policies.
- **Owner decisions in this follow-up:** optimize clear-sky paths independently
  within contiguous daylight segments; account for observed production with
  missing sampling intervals contributing zero; retain filled daily energy
  for fitting on days admitted by the existing quality/outage flags. Keep the
  energy vectors, coverage, and accounting assumptions explicit.
- **Further owner decision:** for an admitted partial day use
  $o_t=E_t^{\mathrm{obs}}/E_t^{\mathrm{fill}}$ and
  $w_t=E_t^{\mathrm{fill}}/q_t$, with positive denominators and filling that
  preserves nonnegative observed samples. Keep the previously agreed flagged-
  and fully missing-day rules.
- **Measured-zero decision:** exclude genuinely measured-zero days from the
  log fit and use $o_t=0$, $w_t=1$, while retaining their distinct input status.
- **Admission decision:** remove the unit-dependent `0.1` near-zero cutoff;
  use finite, strictly positive fitting energy and the existing quality/outage
  flags. Keep positive reported production in accounting independently of
  fit admission; no additional low-energy threshold is adopted.
- **Saved-model migration decision:** require retraining for the native SDT
  version and retain old environments for existing saved outage models.
  Document the incompatibility and artifact provenance; no converter or
  automatic cross-version loading is included in the agreed port.
- **Incomplete-day decision:** `make_2d` pads partial calendar days with NaN
  by default, preserving time-of-day positions and one date per output column.
  Retain explicit trimming and the supported cadence/grid-alignment checks.
- **XGBoost fitting decision:** train the explicit XGBoost classifier for its
  configured boosting-round count without early stopping. Retain the classifier
  validation split for scoring; no separate stopping split is introduced.
- **Scope:** only this working plan was edited. No implementation, tests,
  numerical solves, installs, builds, or experiments were performed. New
  proposals and validation plans still require issue-specific direction.

### 2026-11-11 — DH-01 completed

- **Owner disposition:** accepted and committed on `cleanup` in
  `dacc3037ea6068253ff7e5d769f472a28b84e774`.
- **Agreed contract:** plotting leaves the stored matrix intact. The existing
  W-to-kW scaling conditions and explicit `units` override apply.
- **Authorized work and changes:** use out-of-place division in
  `DataHandler.plot_heatmap` and add one regression for repeated extra-matrix
  plots. Both plots show the expected kW values and label, and the stored watt
  values and missing entry are preserved.
- **Verification:** the initial regression reproduced double scaling on the
  second plot before the fix. The final run of
  `pytest -v tests/solardatatools/test_data_handler.py` passed both tests with
  Python 3.13.11 in `sdt-dev` and `MPLBACKEND=Agg`. `git diff --check` passed.
- **Review and remaining scope:** independent public-tool review inspected the
  diff and plotting call path and reported no findings. The reviewer did not
  rerun the tests. The owner accepted the result. DIL-01 was separate and
  subsequently closed in `1895ec4`.

### 2026-11-11 — DH-02 clock frame contract approved

- **Owner disposition:** remove the automatic recurrence retry and adopt the
  caller-selected analysis, applied correction, and status together.
- **Agreed contract:** `raw_data_matrix` and `boolean_masks.missing_values`
  stay on the standardized observation clock before relative correction.
  Apply the accepted sample permutation $P$ to observed values and NaNs
  together for dilation. Use daylight bounds on that same corrected clock.
  Undilation returns to the regular sampling grid on the corrected clock.
  Document that `sig_original` and `quantiles_original` refer to the regular
  grid, and allow fitted quantiles to remain defined across observation gaps.
- **Mask export:** `augment_data_frame(..., input_clock="corrected")` applies
  $P^{-1}$ to a corrected-clock sub-daily mask before export. Pass
  `input_clock="observation"` for an observation-clock mask such as
  `boolean_masks.missing_values`. Daily masks are indexed by date.
- **Authorized scope:** implement DH-02, add focused regression tests, and
  obtain independent public-tool review. The interim observation-clock
  guarantee applies with `correct_tz=False`. DH-04 owns retirement of the
  legacy timezone correction that can also roll `raw_data_matrix`. SHIFT-01
  owns evaluation of the recurrence recommendation.
- **Changes made:** run the selected recurrence mode without an automatic
  retry. Adopt the analysis and the applied permutation together. Dilation
  uses `corrected_observed_matrix` for observed data, and sub-daily mask
  export accepts the agreed `input_clock` keyword. The user guide documents
  the public clock frames and the interim timezone limitation.
- **Verification:** the initial two pipeline cases reproduced automatic
  retries against `1b24f87799db6c45126c5eda1f3955506ed0047f`. With the fix,
  they check the applied permutation, including raw data and missingness,
  extra columns, daylight, dilation/Bundt and quantile outputs, and mask
  export for both input clocks. A third regression checks explicit refitting
  on the same input and retention of the accepted result if a refit fails.
  The focused run passed all eight tests across clock frames, DataHandler,
  time shifts, quantile/dilation, and Bundt plotting in `sdt-dev` (Python
  3.13.11, `MPLBACKEND=Agg`). Ruff and `git diff --check` passed.
- **Verification scope:** the clock-frame regressions inject the shift and
  selected fits to verify coordinate transformations. The existing time-shift
  and quantile/dilation fixtures exercise the numerical estimators.
- **Completion:** the independent public-tool review inspected all six files
  and reported no findings. All three new regressions passed independently,
  and `git diff --check` passed. The owner accepted and committed the work on
  `cleanup` in `73dd2cf82e82f9278464e5912503bec520905b47`.

### 2026-11-11 — DH-03 units contract approved

- **Owner disposition:** retain `run_pipeline(units="W")` and honor the
  declared units without magnitude-based inference. Store capacity in the
  input unit. Integration over hours maps W to Wh and kW to kWh.
- **Reports:** keep the handler's `capacity` field in kW and the LFA
  `[kWh]` report fields in kWh, including when consumed by Dask. Convert
  explicitly at reporting boundaries. Direct `LossFactorAnalysis` accepts
  `energy_units="Wh"` and defaults to `"kWh"`. Its energy arrays and loss
  attributes use the declared input unit.
- **Plots:** default daily energy and the LFA waterfall to their stored
  energy units and convert for an explicit Wh or kWh request. For electrical
  power, Bundt plots default to kW and convert values to the requested W or
  kW. Preserve the heatmap's explicit label override from DH-01.
- **Custom labels:** retain other declared labels for signal analysis and
  plotting. Report the daily integral in the input unit multiplied by hours.
  For these labels the machine-readable electrical capacity is unavailable,
  and LFA requires declared electrical units.
- **Authorized scope:** implement the approved unit handling, add focused
  regressions, and obtain independent public-tool review. LFA-05 owns the
  near-zero fit cutoff. W/kW comparisons for DH-03 use energies admitted in
  both units to isolate conversion and reporting.
- **Changes made:** removed capacity- and energy-magnitude inference. Propagate
  the declared energy unit into LFA, convert stable report fields at output,
  and scale daily-energy, waterfall, and Bundt display values out of place.
  The user guide documents the explicit kW migration and custom-label behavior.
- **Verification:** the two W/kW pipeline regressions reproduced the capacity
  relabeling and daily-plot conversion defects against `73dd2cf`. The focused
  run passed all twelve tests across units, clock frames, DataHandler,
  quantile/dilation, and Bundt plotting in `sdt-dev` (Python 3.13.11,
  `MPLBACKEND=Agg`). Ruff checks and `git diff --check` passed. The unit tests
  inject loss results to verify conversion and reporting independently of the
  LFA numerical estimator.
- **Completion:** the independent public-tool review inspected all eight files,
  independently passed the five new regressions, and reported no findings.
  The owner accepted and committed the work on `cleanup` in
  `c4ce08ed56e0ffad533132f8a10426ea9863d162`. The near-zero fit cutoff remains
  under LFA-05.

### 2026-11-11 — DH-04 advisory contract approved

- **Owner disposition:** replace both automatic timezone shifts with a
  nonmutating advisory. Retain explicit timezone utilities, ordinary
  standardization, and caller-requested relative clock correction.
- **Advisory rule:** evaluate standardized observations before filling and
  relative correction. For each interior midnight use the preceding
  `[23:00, 24:00)` and following `[00:00, 01:00)` windows. Require at least
  half the expected samples in each window to be finite. Flag possible
  misalignment if at least one observed value in either window exceeds 5% of
  the record-wide 95th percentile of finite positive observations on at least
  three eligible midnights and at least 10% of eligible midnights. Treat fewer
  than three eligible midnights or an unavailable positive reference as an
  unassessed check. For timestamped inputs, count only source observations
  mapped strictly within half a sampling interval of the grid timestamp.
  This keeps nearest-neighbor copies from supplying diagnostic coverage while
  leaving the standardized grid unchanged. The thresholds are initial defaults.
- **Reporting:** expose the advisory separately as `True`, `False`, or `None`
  for detected production, no evidence under the rule, or an unassessed
  check. Emit an advisory warning for `True`, including in quiet runs. The
  result indicates possible timezone misalignment and supplies no offset.
- **Compatibility transition:** accept explicit `correct_tz=True` and
  `correct_tz=False` as deprecated no-ops. Keep `standardize_time_axis`'s
  `(frame, 0)` return and the handler's legacy correction attribute and
  report field at zero. Retain profiler configuration inputs during the
  transition. Remove the interim timezone exception from DH-02's public
  observation-clock contract.
- **Authorized scope:** implement the advisory and compatibility transition,
  add focused regressions and assess downstream behavior on warned data,
  then obtain independent public-tool review. Daylight-model changes and
  general partial-report handling remain separate.
- **Owner verification priority:** retain the raw heatmap when unusual data
  prevent a usable daylight fit. Verify that the plot renders the observations
  and gaps on the unchanged observation clock after that pipeline exit.
- **Changes made:** retired both timezone adjustments and moved the advisory
  to the handler's observation stage. The legacy arguments, return value,
  and correction fields retain their compatibility forms. The user guide
  documents the warning, migration, and raw-heatmap diagnostic.
- **Verification:** two public regressions reproduced the earlier and later
  timezone shifts against `c4ce08e`. The final scoped run passed 24 tests in
  `sdt-dev` (Python 3.13.11, `MPLBACKEND=Agg`) across the nine new advisory
  cases, standardization, the handler, relative shifts, units, and profiling.
  Ruff and `git diff --check` passed.
- **Downstream observations:** the intermittent-crossing case warned and
  produced daylight estimates and daily integrals. The consistently wrapped
  case warned and exited after finding no usable daylight observations. Its
  advisory and raw heatmap remained available. The heatmap showed the original
  observation-grid values and gaps with the default kW display scaling. These
  cases verify diagnostic access and alignment rather than daylight-estimator
  validity on wrapped production profiles.
- **Completion:** the independent public-tool review inspected the implementation,
  documentation, and regressions, passed all nine advisory cases, and reported
  no findings. The owner accepted and committed the implementation on `cleanup`
  in `4baeb509681a7f8049c77195b836d06e19fbde65`. The separate plan commit
  `2b915ca53731e6196fdbe89b15ccf6516dba099f` records the decisions and verification.

### 2026-11-11 — DH-08 proposal and bounded sequencing recorded

- **Owner direction:** add the pipeline refactoring proposal beside DH-07 and
  record the explicit implementation sequence: DH-04, TIME-01/TIME-02, DH-08,
  then DH-07's behavioral changes. Specify DH-07's outcome/reset contract before
  extraction; DH-05/DH-06 remain independently scheduled.
- **Scope:** preserve established behavior during extraction into private
  stages. Keep failure/reset changes in DH-07 and the clipping-mask coordinate
  correction separate. The native decomposition rewrite is not a prerequisite
  for extraction.
- **Authorization:** edit this plan only. This entry authorizes no source-code
  changes or execution of proposed verification.

### 2026-11-11 — CI improvements and first work package recorded

- **Owner direction:** add the reviewed CI improvements to the working plan,
  with the first work package clearly scoped and sequenced. Edit the plan only.
- **First package:** CI-01 coordinates QA-01 coverage repair, lightweight lint
  setup, caching and superseded-run cancellation, and QA-02's initial isolated
  wheel check. Retain the existing Python matrix and tests; add headless plotting,
  bounded runtimes, and diagnostic artifacts. Schedule a separate early CI
  checkpoint before broader native-decomposition work, without interleaving it
  with the active time-grid implementation or changing DH-08's dependency order.
- **Follow-up:** CI-02 owns measured compatibility expansion and conditional
  execution. CI-03 owns exact-release distribution/image binding before the next
  release using that path. Broader numerical and installed-package validation
  remains with QA-02/QA-04 and the relevant implementation issues.
- **Evidence and authorization:** findings came from workflow, package, Docker,
  and test-source inspection plus official tooling documentation. No Actions
  timing study, CI run, branch-protection inspection, or release operation was
  performed. Recording these packages authorizes no workflow or source changes,
  environment installation, test execution, or publication.

### 2026-11-12 — CI review clarifications accepted

- **Owner direction:** accept the CI review feedback and update this plan.
- **CI-01:** select concrete installed-wheel smoke checks before writing the
  workflow; retain broader numerical validation and package repairs under
  their existing issues.
- **CI-02:** require the final check to propagate applicable-job failures,
  cancellations, and unexpected skips. Verify those outcomes as well as the
  intended documentation/plan exemption.
- **CI-03:** bind the Docker build context to the triggering release revision
  and workflow artifacts to the triggering run ID, with revision/version
  agreement checked even when the default branch has advanced.
- **Authorization and verification:** this update changes the plan only.
  Workflow and source implementation, CI execution, publication, and credential
  changes require separate authorization. The review used current local
  sources and official tooling documentation; Actions timings and repository
  protection settings remain unverified.

### 2026-11-12 — TIME-01 and TIME-02 completed, DH-08 opened

- **Completion:** the independent public-tool review passed all 13 grid tests
  and reported no findings. The owner accepted and committed both fixes on
  `cleanup` in `e0a365d21ee0fbb8d118a19f8c4cada22d38b72d`.
- **Accepted behavior:** the shared grid preserves exact cadence, partial
  days, missing slots, and the identity of the winning source row. Timestamp
  rejection and collision counts are available in machine-readable reports.
  The commit also adds the public `plot_heatmap` helper and two reproducible
  user-guide examples.
- **Next implementation item:** DH-08 extracts private stages from
  `DataHandler.run_pipeline` while preserving the accepted behavior,
  including the raw heatmap after a daylight-related early exit. DH-07's
  outcome and reset behavior is scheduled for a subsequent change.
- **Decisions before extraction:** specify DH-07's reporting granularity and
  unavailable-result semantics, and decide what `reset=False` may reuse.
  Proposed defaults are one outcome per independently failing analysis, with
  a status, reason, and elapsed time in the handler and Dask reports. Use
  `None` for an unavailable result and reserve `False` for an assessed negative
  result. Start a fresh result attempt before solver preflight for either reset
  setting, with `reset=False` permitting reuse of compatible computation.
- **Authorization:** this entry records completion and opens DH-08 for
  specification. Source changes and verification require issue-specific
  direction.

### 2026-11-12 — DH-07 contract approved and DH-08 authorized

- **DH-07 decision:** report the outcome of each independently failing
  analysis with status, reason, and elapsed time. Preserve `False` for an
  assessed negative finding and use `None` when the finding is unavailable.
  Start a fresh result attempt before preflight for both reset settings.
  `reset=False` may reuse compatible computation. The owner identified no
  existing workflow requiring an earlier fit to be retained.
- **DH-08 authorization:** extract ordinary private pipeline stages, verify
  call order, option forwarding, and continuation behavior with focused tests,
  and run the independent public-tool review. DH-07 implementation follows in
  its own change.

### 2026-11-12 — CI-01 installed-wheel smoke checks accepted

- **Owner direction:** use the four proposed checks and update CI-01; no
  implementation yet.
- **Agreed checks:** distribution identity/imports and dependency consistency;
  packaged-resource loading; public time transforms and headless rendering;
  and one small CLARABEL-backed public solve with an analytic ramp solution.
- **Execution contract:** use the exact built wheel with base dependencies in
  a fresh isolated Linux/Python 3.12 environment in the existing build job.
  Run outside the checkout, verify import origins, and use generated inputs and
  installed resources. Retain the existing test matrix and separate broader
  numerical and optional-extra validation.
- **Authorization:** this records the smoke-check specification only. No
  workflow, source, or test implementation, environment installation, or CI
  execution is authorized by this update.

### 2026-11-12 — Plotting and reporting extraction scoped

- **Owner direction:** add plotting extraction as a separate plan item after
  DH-08 and coordinate reporting extraction with DH-07. Update the plan only;
  no implementation yet.
- **DH-09:** retain thin public handler plotting methods and move rendering
  into ordinary functions with explicit inputs. Preserve established behavior
  and keep the existing plotting correctness issues separately scoped.
- **DH-07:** extract report construction and formatting with the approved
  outcome/reset work, sharing outcome interpretation across console, handler,
  and Dask reports while keeping state ownership in `DataHandler`.
- **Sequence and authorization:** DH-09 follows DH-08 as a separate checkpoint;
  DH-07 follows with its behavioral and reporting changes. This does not reopen
  or expand the reviewed DH-08 implementation, authorize source/test changes,
  or authorize execution of the proposed checks.

### 2026-11-12 — DH-08 completed and DH-09 opened

- **Completion:** the owner accepted and committed DH-08 on `cleanup` in
  `42dbfc020e65a3d3664dc6f927c81849b1d43724`. The independent public-tool
  review reported no findings, passed 14 targeted tests, and matched the
  expanded stage bodies to the baseline pipeline. The focused builder run
  passed 37 tests, including both orchestration cases.
- **Next:** continue with DH-09's plotting extraction as a separate checkpoint.
  DH-07 follows with the approved behavioral changes and reporting extraction.
- **DH-09 implementation checkpoint:** shared rendering and Bundt plot data
  preparation live in private functions in `plotting.py`. The capacity-change,
  time-shift, and clipping diagnostics live with their algorithms. The two
  time-shift views share rendering while retaining their axes and styles.
  `data_handler.py` dropped from 2,754 to 2,447 lines and retains the public
  plotting methods, prerequisites, and input selection.
- **DH-09 verification:** 53 focused tests passed under `Agg`, including 15
  plotting cases. All 14 behavior-preserving plotting cases also passed with
  the pre-extraction handler and time-shift algorithm. The custom-threshold
  density case exercises the approved display correction. The
  earlier consolidated checkpoint matched plotted data and labels for 14
  additional baseline configurations and retained all 15 public plotting
  signatures. Ruff and `git diff --check` passed. Joblib reported a local
  physical-core detection warning and used the logical-core count.

### 2026-11-12 — DH-09 completed and DH-07 confirmed next

- **Completion:** the owner accepted and committed DH-09 on `cleanup` in
  `447204446bd3b67a9f39f01b129c59a1e1a1afa8`. The final independent public-tool
  review reported no findings and passed 20 plotting and units tests. The
  focused builder run passed 53 tests. The approved density-band display
  correction is included in the commit.
- **Next:** DH-07 implements current-attempt stage outcomes, dependency-aware
  continuation, reset semantics, and partial results. Extract report
  construction and formatting in the same checkpoint so console, handler,
  and Dask reports use the same outcome interpretation.

### 2026-11-12 — DH-07 opened for contract review

- **Baseline:** reviewed `4472044` against the approved DH-07 contract.
  The issue entry records open decisions on exceptions, daylight and clock
  dependencies, report compatibility, optional analyses, and rerun inputs.
- **Owner decision:** after clear-day selection fails, use the existing
  all-good-days selection for a requested clock fit when quality flags remain
  usable. Report the clear-day failure and qualify any accepted clock fit as
  a warned fallback.
- **Scope:** plan review and decisions before source or test edits.

### 2026-11-12 — DH-07 implementation authorized

- **Owner decision:** use the proposed exception, dependency, reporting, optional
  analysis, and rerun defaults. Use all good days for clock fitting after a
  clear-day failure when quality flags remain usable, with a reported fallback.
- **Scope:** implement the contract with focused tests and independent
  public-tool review. LFA-06 owns removal of the Dask duration gate.
- **Implementation checkpoint:** each pipeline attempt starts before preflight
  and rebuilds derived state. Machine-readable reports retain available metrics
  and stage outcomes. The Dask summary uses the same outcome meanings and
  writes them as JSON in CSV. The handler preserves aligned extra matrices
  after a failed final daylight refresh, and limits daylight-dependent work
  to attempts with usable final bounds.
- **Profiler dependency:** handler setup records a skip when a requested
  optimized mode needs unavailable final bounds. Explicit solar-noon and
  daylight modes that derive their inputs from the matrix can still run when
  their required data and day flags are available.
- **Verification checkpoint:** `pytest -v tests` passed 106 tests with two
  skips on Python 3.13.11. All three Dask tests passed separately on Python
  3.12.11 with the synchronous scheduler, including CSV JSON round-tripping
  and continuation after a per-key failure. Ruff and `git diff --check`
  passed. No live cluster or solver license was needed for failure injection.

### 2026-11-13 — DH-07 completed and CI-01 opened

- **Completion:** the owner committed DH-07 on `cleanup` in
  `5c1808a0d1ed10c9ce90de1c4a861e79686585a5` following a clean independent
  public-tool review. The final banner retains the author credit and
  acknowledges DOE CMEI/IESO Agreement 34368. All 13 pipeline-outcome tests
  passed locally and independently after that revision. The pre-banner
  repository and separate Dask results are recorded above.
- **Next:** CI-01 is open as the separate verification checkpoint before
  broader native decomposition work. The workflow review records the
  existing hosted failures and proposed implementation decisions. No workflow
  or test edits were made for this review.

### 2026-11-13 — CI-01 workflow implementation

- **Diagnosis before workflow edits:** the prior pytest command on a fresh
  Python 3.12 base install passed 107 tests with two skips, then exited 1
  because `pytest-github-report` accessed `CollectReport.duration` while
  summarizing the skipped Dask module. The previous `--cov=src` target also
  collected no coverage. The detailed hosted tracebacks were unavailable,
  including for the build tooling install failure.
- **Implementation:** pytest writes JUnit directly. Python 3.12 reports on
  all four source directories and rejects empty collection or an absent
  package. Unexecuted Dask files appear as uncovered in the base report.
  Lint installs pre-commit alone, with cached hook environments. The test
  matrix uses versioned uv and dependency caching. The verification workflows
  cancel superseded runs in their own PR or ref groups. The build job checks
  and retains both distributions, then exercises the exact wheel in a fresh
  environment outside the checkout.
- **Local verification:** on Python 3.12, 107 tests passed with two skips.
  JUnit recorded both skips. Coverage reported all four directories, and
  the workflow guard rejected empty collection and an omitted package.
  `actionlint`, the configured pre-commit hooks apart from the local branch
  restriction, and `git diff --check` passed. Both distributions passed
  `twine check`, and the out-of-checkout wheel smoke passed with base
  dependencies.
### 2026-11-13 — CI-01 committed and checked on PR #237

- **Completion:** the owner committed the clean public-tool checkpoint in
  `29fa9f514447cc6a4f37d7d3e377c1886cfa084a`. All four local macOS base-install
  runs passed 107 tests with two skips each. The independent review also
  passed the exact final wheel's isolated smoke check.
- **Hosted Linux baseline:** the first attempt of all three workflows passed
  on [PR #237](https://github.com/NatLabRockies/solar-data-tools/pull/237).
  `lint` took 34 seconds, compared with 62 seconds on the previous PR baseline.
  This commit produced one PR lint run and no push-triggered duplicate.
  [Lint run](https://github.com/NatLabRockies/solar-data-tools/actions/runs/43533890988)
- **Tests and diagnostics:** Python 3.10, 3.11, 3.12, and 3.13 jobs took 115,
  71, 133, and 96 seconds, respectively, and each uploaded its `test-results`
  artifact. The Python 3.12 coverage step and four-package guard passed. The
  public artifact inventory confirmed upload. Downloading the XML or reading
  the full hosted logs requires authentication.
  [Tests run](https://github.com/NatLabRockies/solar-data-tools/actions/runs/43533891087)
- **Distribution check:** `build-pypi` took 83 seconds, including 39 seconds
  for the fresh wheel install and isolated smoke. The Twine check and
  distribution artifact upload passed. The observed job times were within
  the 10-minute lint and 15-minute test/build limits.
  [Test Build run](https://github.com/NatLabRockies/solar-data-tools/actions/runs/43533891073)
- **Remaining hosted observations:** Actions lists a saved pre-commit cache
  and four uv caches created during these jobs. Verify warm restores and
  superseded-run cancellation on subsequent PR activity. The passing run
  confirms normal artifact uploads. Retention after a failing test still
  awaits a hosted failure with diagnostics available.
- **Next implementation review:** open SD-01 for the native decomposition
  result and solver pass-through contract. A proposed first slice is the
  constrained filter, `l2_l1d2_constrained`, with its clipping caller and the
  existing analytic wheel check. Resolve the result fields, migration, and
  scope before editing source. CI-02 is the next CI work package and can use
  the hosted baseline as optional-extra contracts are resolved.

### 2026-11-16 — Native constrained-filter checkpoint completion recorded

- **Completion:** `574b6ab` commits the first bounded SD-01 checkpoint:
  `l2_l1d2_constrained`, its clipping caller, result/diagnostic types, solver
  pass-through, reusable workspace, migration documentation, and tests.
  CLIP-01's stale-fit correction is included. The checkpoint's implementation
  and verification evidence remains recorded under SD-01 above.
- **Remaining:** the other native models and their selection rules are not
  complete. CLIP-02 remains a separate scientific investigation; SD-07 adds
  memory verification without changing the accepted filter model. This status
  update records the existing commit and does not authorize a next code change.

### 2026-11-16 — SD-07 sparse-compilation memory proposal recorded

- **Owner direction:** add the memory issue to the working plan and obtain a
  review of the plan change from `sdt-review`.
- **Disposition:** record SDT issue #238 under SD-07, immediately after SD-06,
  with cross-references from the migrated constrained-filter checkpoint and
  QA-04. Start the proposed verification with that native filter; carry the
  sparse-modeling requirement into subsequent migrations. Any mitigation for
  affected released versions remains a separately scoped compatibility decision.
- **Evidence:** source inspection confirmed the allocation path in local
  gfosd/sig-decomp 0.3.2 and CVXPY 1.8.1 and in the published CVXPY 1.9.3 source.
  The issue's memory and speedup measurements have not been independently
  reproduced. No memory experiment or numerical solve was run for this entry.
- **Authorization:** edit this plan and request its review only. This entry
  authorizes no source/dependency edits, benchmark execution, or release action.
- **Independent plan reviews, 2026-11-16:** `sdt-review` returned no findings
  at both the public-tool and scientific registers for the same unchanged
  proposal. The reviews checked source support, quadratic scaling, PSD
  assumptions, evidence attribution, scope, and the proposed validation.
  These were source and analytical reviews, not empirical validation of the
  reported memory reduction or speedup. Exact benchmark settings and comparison
  tolerances remain implementation-stage specifications. No solves or memory
  benchmarks were run; this paragraph records the completed reviews only.

### 2026-11-16 — Issue #235 remaining quality-screening work recorded

- **Owner direction:** draft a brief response identifying PR #237, then update
  this plan and obtain an independent review of the update.
- **Disposition:** link the two completed coordinate fixes from TIME-02 and
  add QUALITY-02 under `data_quality.py` for cadence- and unit-dependent
  linearity screening. The remaining work is planned within PR #237; it is
  not implemented by this entry.
- **Evidence and limits:** source inspection confirms fixed-decimal rounding
  of raw power increments. The reporter's one-second dataset has not been
  inspected or reproduced, and no numerical tests were run for this update.
  Exact-grid support and valid high-frequency quality screening are separate
  claims. The screening specification and empirical validation remain open.
- **Authorization:** edit this plan and request review only; no source edits,
  numerical experiments, commits, or GitHub posting are part of this update.
- **Independent plan review:** `sdt-review` found no issues with QUALITY-02 at
  the public-tool or scientific register. Its completion-status finding was
  resolved by distinguishing the earlier 119-test run from the final 121-test
  run and recording the independent 52-test review, additional numerical
  cases, rebuilt-wheel smoke check, and MOSEK limitation. The recheck returned
  no remaining findings at either register. No tests or experiments were run
  for these plan reviews; this is not validation of a replacement screen.

### 2026-11-17 — Discussion #216 bounded DST return-value scope recorded

- **Owner direction:** add the `fix_dst()` return-value change to the current
  cleanup plan and draft a response to Mark explaining the scope.
- **Disposition:** DH-10 plans a Boolean indicating actual input changes during
  the current call, including timestamp shifts and row removal. A successful
  no-op returns `False`; failures retain exception behavior. Broader changes to
  other correction methods remain outside this item.
- **Evidence:** source/caller inspection and four small input checks established
  current behavior. Existing tests cover preservation of explicit DST correction
  across pipeline reruns but do not assert the proposed Boolean contract.
- **Authorization and status:** plan edit and response draft only. No source or
  test changes, commit, or discussion posting are part of this update.

### 2026-11-17 — SD-07 first bounded memory verification

- **Owner direction:** open SD-07, beginning with bounded memory verification
  of the migrated filter and clipping path. This supersedes the November 16
  plan-only benchmark restriction for this bounded checkpoint.
- **Scope performed:** record limits and numerical acceptance before execution;
  measure fresh native-filter processes at 200, 1,000, and 5,000 points and the
  public clipping caller's 5,000-point CDF on deterministic and existing fixture
  inputs. Separate construction, curvature/canonicalization, numerical solving,
  and reuse; retain allocation traces and same-model numerical comparisons.
- **Disposition:** the numerical checks passed within process limits, with the
  fixture's `optimal_inaccurate` warning retained. A separate quadratic-size
  dense conversion remains in CVXPY 1.8.1's parameter-coefficient extraction:
  200,079,976 requested bytes at 5,000 grid points. SD-07 remains open. These
  results do not reproduce the reporter's legacy peak or establish a universal
  speedup, sparse intermediate compilation, or a complete native migration.
- **Changes and boundary:** this checkpoint changes the plan and creates local
  reproducibility artifacts only. No production source, tests, dependencies,
  solver defaults, model choices, or clipping thresholds were changed. No
  independent review, commit, or external publication was performed. The next
  proposed checkpoint is a bounded comparison to choose a remedy for the
  observed intermediate allocation; released-code mitigation remains separate.

### 2026-11-17 — SD-07 bounded canonicalization/version comparison

- **Owner direction:** compare quadratic and conic canonicalization and
  applicable CVXPY versions, preserve the model/public contract, record results,
  and recommend a remedy before production edits.
- **Scope performed:** isolated CVXPY 1.7.5/1.8.1/1.8.2/1.9.3 comparison with
  fixed NumPy/SciPy/CLARABEL, fresh sequential processes, separate timing and
  allocation traces, and unchanged numerical/resource limits. The initial
  5,000-point conic compilation hit the 1 GiB RSS stop on 1.8.1; the sequence
  stopped. The reduced continuation bounded conic cases to 200/1,000 points.
  An additional unchanged-quadratic `ignore_dpp=True` comparison measured the
  existing option-forwarding workaround. No limit or tolerance was relaxed.
- **Results:** the quadratic DPP allocation persists in all four versions.
  Conic results miss objective/curve acceptance at 1,000 points. All four
  quadratic DPP-disabled variants pass, preserve clipping decisions, and remove
  the observed large conversion. The 76 completed comparison cases and the
  separate stopped case are retained with source/fixture hashes, raw samples,
  arrays, diagnostics, and reproducible scripts. SD-07 above records the
  numerical differences, memory/timing tradeoff, and untested cases.
- **Recommendation:** retain the quadratic model and numerical defaults; use
  a filter-specific `ignore_dpp=True` default on the validated CLARABEL path,
  with explicit caller compilation choices authoritative and effective options
  reported. Document recompilation and add bounded public-caller/allocation
  regressions. Pursue sparse coefficient extraction upstream; neither a blanket
  conic switch nor a CVXPY version bump is supported as the remedy here.
- **Boundary:** the recommendation is pending implementation approval. This
  checkpoint edits the plan and local experiment artifacts only. Production
  source/tests, dependency declarations, and defaults are unchanged; the shared
  environment is unchanged. No independent review, commit, or external posting
  was performed. SD-07 and released-code mitigation remain open.

### 2026-11-17 — SD-07 scoped workaround authorized

- **Owner direction:** implement the proposed workaround, preserve explicit
  caller options, record decisions, add focused regressions, and run the
  build-review loop with `sdt-review` until clean under the public-tool register.
- **Implementation contract:** inject `ignore_dpp=True` only for the default
  quadratic CLARABEL path when the caller has not supplied `ignore_dpp`,
  requested `enforce_dpp=True`, or selected `use_quad_obj=False`. Explicit
  values, including conflicting explicit flags, pass through unchanged;
  CVXPY retains its configuration-error behavior. Other solvers' defaults are
  unchanged. Copy caller mappings and record effective options in existing
  diagnostics, including no-fit results. Preserve mathematical costs,
  constraints, weights, masks, results, and CLARABEL numerical settings.
- **Reuse and verification:** retain the expression workspace and independent
  snapshots, documenting repeated canonicalization separately from DPP caching.
  Test public filter/clipping calls with a bounded sparse-conversion guard
  rejecting oversized requests before allocation, plus option precedence,
  caller-mapping immutability, and repeated configuration changes. No OOM test
  or blanket memory-scaling claim is authorized. Review and verification
  outcomes will be recorded before the owner handoff; no commit is authorized.
- **Implementation and local verification:** the workspace applies the scoped
  default without changing its mathematical expressions; the public docstring
  and reference explain effective options, caller precedence, and recompilation.
  Focused regressions cover configuration forwarding/errors, caller mapping
  immutability, configuration changes on a reused workspace, and public filter
  and actual 5,000-point clipping calls guarded against sparse-to-dense requests
  of at least 4 MiB. The guard rejects requests before allocation and has a
  positive control. The installed-wheel smoke also checks the effective default.
  The full suite passed 134 tests with two skips on Python 3.13.11/CVXPY 1.8.1;
  all 27 focused tests additionally passed under isolated CVXPY 1.7.5, 1.8.2,
  and 1.9.3. Ruff 0.9.6 checks/format and `git diff --check` passed. MOSEK and
  native Python 3.10 execution were not part of this local verification.
- **Installed artifact check:** a clean VCS-aware snapshot with this source
  diff produced a wheel whose filter/wrapper bytes match the checkout. The
  isolated-interpreter smoke passed outside the checkout, importing all four
  packages and checking packaged resources, transforms/plotting, and the new
  effective filter option. The diagnostic wheel uses synthetic version
  `0.0.0+sd07` and SHA-256
  `0c48d01e6a4b43d3fc8f585084fea368711b9986a4ee12f732db1549b6390047`;
  it was installed into an artifact target using existing numerical dependencies,
  not a fresh dependency-resolution environment. A prior Git-less snapshot
  omitted SCM-discovered resources; the corrected VCS-aware build supersedes
  that harness failure. Evidence is retained under the local visualization
  artifact root in `sd07-implementation-20261117/`.
- **Review gate:** `sdt-review` is the independent reviewer for the authorized
  public-tool loop. It returned no findings on the first pass and completed
  the commit-message/file-summary exchange for the unchanged checkpoint.
  Independent verification passed 50 tests with one skip and the installed-wheel
  smoke; the reviewer verified wheel/source byte agreement, the wheel hash,
  all six checkpoint hashes, and `git diff --check`. It inspected the retained
  comparison and per-version test evidence without rerunning the full study or
  the other three version suites. The loop performed no staging or commit;
  subsequent owner acceptance and commit are recorded below.

### 2026-11-18 — SD-07 workaround completion recorded

- **Owner direction:** the owner accepted the clean checkpoint, confirmed the
  commit, and requested this completion record plus a next-task recommendation.
- **Completion:** `f6560a43f77dee75f479b5db7c118ae29fd56d97` commits the
  scoped native constrained-filter/clipping workaround, option-precedence and
  allocation regressions, diagnostics/documentation, installed-wheel assertion,
  and preceding SD-07 evidence/decision records. All six committed files match
  the independent review's checkpoint hashes; the worktree was clean before
  this plan-only update.
- **Verification and review:** the recorded builder result is 134 passed with
  two skips, with 27 focused tests passing under each additional CVXPY version
  1.7.5/1.8.2/1.9.3. `sdt-review` returned an explicit first-pass clean result
  under the public-tool register, independently passed 50 tests with one skip,
  and passed the installed-wheel smoke with verified source/wheel agreement.
  The required commit-message and file-summary handoff completed. Existing
  MOSEK, native Python 3.10, fresh dependency-resolution, and benchmark-replication
  limitations remain; no tests or numerical experiments were rerun here.
- **Remaining SD-07 scope:** apply sparse-modeling and bounded verification
  requirements to subsequent native migrations. Upstream sparse coefficient
  extraction and mitigation for released gfosd remain separate open work;
  explicit DPP/conic choices retain their documented tradeoffs. This entry
  completes the accepted workaround, not every item under SD-07 or SD-01.
- **Next recommended task:** open DH-10's specified `DataHandler.fix_dst()`
  Boolean return contract. It is a small independent public-API change with
  focused timestamp/row-preservation and repeat/failure checks, and requires
  no numerical fitting. The larger native time-shift/capacity checkpoints still
  need their coordinated SD-03/SD-04/SD-05/selection specifications. This
  recommendation does not authorize DH-10 implementation. No source files,
  tests, or other issue scopes are changed by this completion record.

### 2026-11-18 — DH-10 opened and implemented

- **Owner direction:** open DH-10 following the SD-07 workaround checkpoint.
- **Implementation:** `DataHandler.fix_dst()` compares the timestamp indexes
  before and after its existing correction and returns a Python Boolean.
  Shifted timestamps or removed rows give `True`. Unchanged inputs and repeat
  calls give `False`. A successful first call sets the repeat guard even if
  the index stays the same. A conversion failure propagates before either the
  stored input or guard is updated. The method docstring and user guide describe
  the per-call result.
- **Verification:** regressions cover winter and summer timestamps, a spring gap,
  row removal alone during the fall overlap, repeat calls, and propagation of a
  conversion error followed by a successful retry. The pipeline rerun regression
  verifies that an actual summer timestamp correction survives both runs.
  The local suite passed 139 tests with two skips. Ruff and `git diff --check`
  passed.
- **Independent review and completion:** `sdt-review` returned no findings
  under the public-tool register, independently passed 20 focused tests, and
  verified the five file hashes and full diff hash. The owner accepted the
  reviewed change and committed it as `6f266cc`. These tests were not rerun to
  record completion.

### 2026-11-19 — Oahu baseline for QUALITY-02 and QUALITY-03

- **Input:** the owner approved the [Oahu Solar Measurement Grid](https://data.nlr.gov/submissions/11)
  as an independent measured input for [issue #235](https://github.com/NatLabRockies/solar-data-tools/issues/235).
  The fixed window was AP3 global horizontal irradiance (field 17, instrument
  211), July 25–31, 2010, in Hawaii Standard Time. The July ZIP and study files
  are local under the ignored `studies/quality-02-oahu/` directory. The
  reporter's original input was unavailable.
- **Method:** at `6f266cc`, run `DataHandler.run_pipeline` with a one-second
  grid and default filling and scoring. Use the original values in W/m² and
  divide by 1,000 for kW/m². The input floor is −5 W/m² in both runs. The
  86,400-by-7 filled matrices agreed after rescaling to within
  `1.14e-13 W/m²`. Timestamp rejection and collision counts were zero.
  Rescoring the W/m² filled matrix divided by 1,000, with the same density
  fit and a scaled capacity estimate, exactly matched the kW/m² pipeline's
  scores, linearity decisions, and sample mask.
- **High-frequency rejection (QUALITY-02):** all seven days passed density
  and failed linearity at the default 0.1 cutoff in both units. The input had
  zero missing slots within estimated daylight on all seven days. Daily
  scoring and flagging completed. Downstream capacity-change fitting failed
  in both runs with zero usable days. In the study notebook, the most common
  rounded change was zero on every day. On July 27, 23,170 of the 23,184 pairs
  counted as zero in W/m² were exact repeats of recorded values. This describes
  the observed failure on Oahu. The dependence on cadence and the cause of
  the reporter's exact case remain open.
- **Unit sensitivity (QUALITY-03):** scores ranged from 0.2633 to 0.5145 in
  W/m² and from 0.2649 to 0.5181 in kW/m². The largest paired difference was
  0.00357. Of 604,800 sample slots, the inferred infill masks flagged 149,370
  in W/m² and 149,801 in kW/m², differing at 431 slots. Both runs made the
  same daily quality decisions.
- **Reproduction:** run `PYTHONPATH=. python -u studies/quality-02-oahu/baseline.py
  --output studies/quality-02-oahu/baseline.json` from the checkout root with
  the project environment active. For a fresh rerun, choose a new output
  filename. The study README records the download URL, checksum, and full
  command. Two successful runs gave identical daily results. The JSON and
  `baseline.masks.npz` retain the daily results and sample masks. Production
  source was untouched.

### 2026-11-20 — QUALITY-02 July diagnosis and held-out week

- **Cadence:** the [Oahu marimo notebook](../studies/quality-02-oahu/oahu_linearity.py)
  runs the pipeline on midnight-aligned averages of the July AP3 observations
  at 1, 5, 10, 30, 60, 120, and 300 seconds. Each run estimates capacity,
  fills missing samples, and computes density and linearity at that cadence.
  This supersedes the earlier comparisons with the one-second fit held fixed.
  All seven days passed density at every cadence. Zero passed linearity at
  one second, five passed with 5-second averages, and all passed at each
  tested cadence from 10 seconds through 5 minutes. At 5 minutes, the scores
  ranged from about 0.00665 to 0.00673 against the 0.1 cutoff. Filling,
  daily scoring, and flagging succeeded at every cadence. The downstream
  clipping stage emitted a solver accuracy warning at 10 seconds.
- **Cause on Oahu:** across all seven days, 112,389 of the 112,435 one-second
  pairs at the zero mode were exact repeats. Rounding nonzero changes to zero
  accounted for the other 46. For the 10:00 HST five-minute gap on July 27,
  SDT filled all 300 removed samples and the scorer flagged zero of them. The
  day still failed with 29,693 flags outside the gap. A complete smooth
  synthetic day passed, and rounding the same trace to whole W/m² caused it
  to fail. A 90-minute gap in the smooth synthetic trace made its fill slope
  the mode and all 5,400 inserted samples were flagged. With the same gap in
  the quantized version, zero stayed the mode and zero inserted samples were
  flagged. The notebook shows the gap locations, scores, and masks at each
  tested duration.
- **Ramp duration sensitivity:** the notebook tests exact interpolation
  with a floating-point tolerance. For July 27 at one second, a 30-second
  minimum anchor span recovers both the 30-second and 5-minute gaps, for
  0.777% of daylight flagged with zero samples flagged outside the gaps.
  A 1-minute minimum keeps the 5-minute gap. At 5-minute cadence, a gap
  of two samples qualifies through a 15-minute anchor span. In the synthetic
  hourly case, the two-hour gap qualifies through a three-hour anchor span
  and contributes 16.67% of the 12-hour daylight window. Requiring two
  interior samples excludes the single-sample gap at both coarse cadences.
- **Initial seven-day trial at 30 seconds:** run the one-second pipeline on the
  recorded week and on a copy with 30 seconds removed at 10:05 and
  5 minutes removed at 14:00 HST each day. Score each run's filled trace
  using its estimated daylight duration. The exact-ramp prototype flagged
  zero samples as recorded and all 2,310 inserted samples across the 14
  gaps, with zero flags elsewhere. Daylight scores with gaps ranged from
  0.776% to 0.818%. The denominator included the gaps. The July 27 result
  was 330 flagged seconds out of 42,476 daylight seconds (0.7769%).
- **Sampled July outages:** use four seeded draws each for one, two, and
  three outages per day, for 84 modified days. Sample nonoverlapping
  daylight gaps with lengths from 15 seconds to 90 minutes. Run the
  one-second pipeline on each modified input and score flagged seconds as a
  percentage of the run's estimated daylight seconds, including the gaps.
  The prototype recovered all 148 gaps of 30 seconds or longer, skipped all
  20 gaps of 15 seconds, and flagged zero recorded or outside-gap samples.
  Scores exceeded the proposed 10% cutoff in 21 trials and reached 25.43%.
  The estimated daylight duration changed by at most 39 seconds. Using the
  recorded daylight durations gives the same cutoff decisions. The
  notebook shows the sampled scores and the seconds behind each fraction.
- **Straight-ramp scores by cadence:** repeat the original recorded-week
  sweep with the 30-second minimum span and two-interior-sample rule, using
  each run's filled power matrix, capacity, and daylight estimate. Of the
  49 day-cadence scores, 46 were zero. The three nonzero scores were 25
  flagged seconds on July 29 at 5 seconds and 20 flagged seconds each on
  July 28 and 30 at 10 seconds. The maximum was 0.0598% of daylight. All 49
  scores were below the proposed 10% cutoff.
- **Paired scorer views:** use one method selector for the recorded-day
  and gap-test sections. Both views compare the sample masks on the same
  filled trace. The cadence plot reports flagged daylight time divided by
  estimated daylight time for either method. The current SDT native
  day score is available in the diagnostics. Both methods use the same
  84 sampled July outage trials.
- **January source:** [Oahu Solar Measurement Grid](https://data.nlr.gov/submissions/11),
  AP3 GHI (field 17, instrument 211), January 15–21, 2011 HST. The
  [January archive](https://midcdmz.nlr.gov/oahu_archive/rawdata/Oahu_GHI/201101.zip)
  is stored as `studies/quality-02-oahu/downloads/201101.zip` with SHA-256
  `ee9113d74b28f2e4185b25e65f396c81324cefe480bf5eec6eb4a2740238e89a`.
  All seven files have 54,001 consecutive AP3 readings from 05:00:00 to
  20:00:00 HST, with no missing values or values below the study's −5 W/m²
  floor. See the study README for the variability screen.
- **Two-week notebook:** process each contiguous week independently at every
  cadence and concatenate the daily outputs for display. The selectors cover
  all 14 dates. The sampled-gap comparison contains 168 modified days per
  method. The July unit baseline and sampled-gap results were reproduced
  after adding the January data.
- **January gap recovery with the nonzero-slope rule:** four fills had
  equal measured anchors and the straight-ramp scorer skipped
  them. Four other fills crossed the 0.5%-of-capacity gate. Samples below
  the gate break the candidate ramp. Only eligible interior samples are
  flagged. All eight affected trials kept their 10% daily decision.

  | January date | Outages | Draw | Start (HST) | Removed (s) | Flagged (s) | Limiting condition |
  | --- | ---: | ---: | --- | ---: | ---: | --- |
  | 15 | 2 | 2 | 17:59:19 | 900 | 803 | Capacity gate |
  | 16 | 3 | 4 | 16:45:28 | 5,400 | 5,234 | Capacity gate |
  | 18 | 3 | 3 | 16:11:38 | 30 | 0 | Equal anchors |
  | 19 | 2 | 3 | 07:41:41 | 60 | 0 | Equal anchors |
  | 20 | 1 | 2 | 17:18:54 | 3,600 | 3,575 | Capacity gate |
  | 20 | 3 | 2 | 12:17:29 | 30 | 0 | Equal anchors |
  | 21 | 1 | 3 | 17:26:29 | 60 | 0 | Equal anchors |
  | 21 | 3 | 1 | 18:08:48 | 900 | 540 | Capacity gate |

  The flat-inclusive comparison recovered the four equal-anchor fills.
  It also put two recorded January days over the 10% cutoff at one second
  and one recorded January day over the cutoff at five seconds. The
  nonzero-slope scorer kept all recorded day-cadence scores below 0.06%.
  A filled trace alone leaves the origin of a flat segment ambiguous. The
  owner selected the nonzero-slope rule for implementation and retained
  flat inclusion as a notebook comparison.
- **Notebook comparator:** the historical three-argument scoring call
  supplies the modal-difference reference. The study keeps the reference
  pipeline scores and eligibility in a separate table, with each method's
  own score and linearity decision in the comparison.

### 2026-11-23 — QUALITY-02 source implementation and verification

- **Pipeline:** score the filled matrix against the provisional daylight
  estimate already used for filling. The score divides the number of
  flagged ramp interiors by the number of daylight samples. The infill
  and denominator masks use the observation clock. Daily flagging still
  uses the default 10% cutoff. Days without a score fail the linearity
  check and are omitted from quality clustering.
- **Recorded Oahu data:** the production mask matched the study detector
  with either provisional or final daylight on all 98 day-and-cadence
  combinations. Production scores peaked at 0.059916% in July and
  0.048031% in January. W/m² and kW/m² gave identical scores and flags at
  one second in both weeks.
- **Gap replay:** ran the first seeded two-outage draw of each week through
  the production pipeline at one second. Each run flagged 20,910 of 20,925
  removed seconds, with no flags outside the gaps. Each missed one
  15-second outage and put one day at or above the 10% cutoff.
- **Review follow-up:** SDT interpolates lower-precision floating-point
  observations in double precision. The filled matrix retains the resulting
  straight ramps, and the raw matrix preserves the stored readings. A paired
  test with six 15-minute gaps on the same one-second readings recovered all
  5,400 seconds and gave the same daily decision in both precisions.
  The detector also uses at least double precision. On a fully observed
  piecewise-linear day with values representable in both precisions,
  changing the stored dtype or the interpolation option left the score and
  masks identical. Rounding before SDT receives the data can obscure a
  ramp's exact shape.
  Unavailable days leave clustering thresholds and labels for scored days
  unchanged. A call to the linearity getter after failed filling preserves
  the failed stage and unset scores.
- **Regression suite:** 152 passed and 2 skipped. Tests cover scores across
  disjoint ramps, flat fills, minimum duration and interior counts, and the
  provisional daylight mask. The preexisting modal score fixture still
  exercises the historical three-argument call.

### 2026-11-24 — QUALITY-02 completion

- **Completion:** the owner confirmed commit `8bdae17` on `cleanup` and a
  clean working tree. The committed diff and new regression test file match
  the independently reviewed hashes. The review recorded 152 tests passed,
  two skipped, and all 98 Oahu day-and-cadence cases passing the new check.

### 2026-11-24 — QUALITY-03 completion

- **Completion:** `856dbb9` on `cleanup` documents that converting units can
  change the three-argument modal scorer's scores and sample mask. The API
  docstring and user guide direct callers to the straight-ramp API. The
  historical call remains available for reproducibility.
- **Evidence:** the one-second W/m² and kW/m² comparisons in both recorded
  Oahu weeks agreed for the production scorer. Its synthetic W/kW comparison
  and the historical compatibility fixture provide regression coverage.

### 2026-11-24 — QUALITY-01 completion

- **Completion:** `856dbb9` on `cleanup` contains the revised dataset quality
  score, its regression tests, and user guide documentation.
- **Aggregation:** count passing density flags over all day columns. The
  advanced check uses the existing strict acceptance bounds. The simple
  check uses the caller's daily density threshold, and a supplied Boolean
  mask provides the pass decisions directly.
- **Unavailable data:** an unavailable day contributes to the denominator
  as a failure. An empty matrix or an advanced score without eligible days
  or a usable fit raises an error. Solver exceptions propagate.
- **Default fit:** the new end-to-end test exposed `solver=None` reaching
  gfosd and raising before fitting. The owner approved CLARABEL as the
  shared default for both density entry points. The existing Fourier fit
  and explicit solver options remain available.
- **Verification:** 166 tests passed and two skipped in the full suite on
  Python 3.13 with CVXPY 1.8.1 for the first checkpoint. Independent review
  reproduced three edge cases involving baseline fit eligibility, nonfinite
  readings, and masked decisions. The revision adds regressions for all three.
  The full suite for the revised checkpoint passed with 171 tests and two
  skips in the same environment.

### 2026-11-24 — SENSOR-01 completion

- **Completion:** the owner committed SENSOR-01 in `723debd` on `cleanup`.
  The committed diff for the two modified files and the added test file
  match their respective independent-review hashes. The working tree was
  clean before this completion update.
- **Scope:** chronological sample-level validation, with fold boundaries
  allowed within a day. The owner authorized the constructor's `np.alltrue`
  replacement because NumPy 2.4.2 blocks construction before validation.
- **Regression:** six days at six-hour cadence, two sensors with different
  missing samples, and two folds for each sensor and each day filter. With
  the constructor fixed and the original traversal, one fold trained through
  January 5 at 00:00 and validated from January 2 at 06:00. The corrected
  traversal passed all 12 partition checks and the checks for shared sample
  coverage and predictor/response alignment.
- **Verification:** the builder and independent reviewer each reported
  172 tests passed and two skipped. The builder used Python 3.13.11,
  NumPy 2.4.2, scikit-learn 1.8.0, and CVXPY 1.8.1. Ruff lint, Ruff
  format, and `git diff --check` passed. The reviewer found no issues.

### 2026-11-24 — SENSOR-02 completion

- **Completion:** the owner committed SENSOR-02 in `f3c3c45` on `cleanup`.
  The full four-file diff matches the SHA-256 hash of the independently
  reviewed checkpoint. The working tree was clean before this update.
- **Owner decision:** require each eligible sensor to complete every
  planned fold for its subset. Select a sole eligible sensor and flag
  incomplete coverage. Agreement among available selections is undetermined
  when coverage is incomplete. Report observed disagreement separately.
- **Implementation:** keep each subset's validation timestamps fixed and
  retain complete scores from eligible candidates. Report insufficient sample
  counts, successful fold and observation counts, and fold failure reasons.
  Document the selection and coverage attributes in the user guide.
- **First-pass review:** adding a candidate with two missing readings left
  the original identifier's common sample count at 24. The regression now
  checks that a rerun uses the same 22 common samples, rankings, and coverage
  as a fresh identifier. The user guide identifies the finite validation
  metrics required for eligibility and explains undefined correlation.
- **Verification:** the builder and independent reviewer each reported
  181 tests passed and two skipped, including all ten sensor identification
  tests. The builder used Python 3.13.11, NumPy 2.4.2, scikit-learn 1.8.0,
  and CVXPY 1.8.1. Ruff lint, Ruff format, and `git diff --check` passed.
  The final review found no remaining issues.

### 2026-11-24 — CLEAR-01 implementation authorized

- **Scope:** pass the daylight mask into classification and trace back a
  minimum-cost path in each contiguous daylight segment. Use state 0 to break
  ties and report nighttime as non-clear. Keep the existing quantile and
  loss-correction prerequisites.
- **Acceptance:** exercise `DataHandler.detect_clear_sky` with supplied
  quantiles and compare against exhaustive enumeration on short daylight
  segments, including ties, asymmetric transition costs, one daylight
  sample, and an all-night mask. Check that changing one segment leaves
  another segment's labels unchanged.
- **Implementation checkpoint:** all 18 wrapper cases passed, including 120
  binary signals of lengths one through four across four transition-cost
  pairs. The reported three-sample example now returns `(1, 1, 1)` at cost
  1. Two direct-constructor regressions verify that string masks and masked
  entries raise a `ValueError`. The full suite passed with 220 tests and one
  skip for unavailable Dask on Python 3.13.11.

### 2026-12-02 — Graded clear-sky state costs authorized

- **Owner decision:** make graded state costs the default, with crossovers at
  0.85 and 1.10 of the fitted reference and transition costs of 2.0 to enter
  clear and 0.5 to leave it. Keep `state_cost="binary"` available with the
  previous binary thresholds and transition defaults. Both modes use the
  CLEAR-01 daylight-segment traceback.
- **Graded costs:** the clear cost is piecewise linear in relative power, with
  a minimum of zero at the fitted reference and cost 0.5 at both crossovers.
  The non-clear cost is the positive part of one minus the clear cost.
  Nonfinite observations or references and nonpositive references use binary
  costs.
- **Crossover ties:** evaluate graded costs in at least double precision.
  A sample equal to the crossover power in the inputs' common floating
  precision receives exactly 0.5 in both states. Regression tests check both
  crossovers and their immediate neighbors in float32 and float64.
- **Fixture:** record three days of normalized measured power, a fixed fitted
  reference, the daylight mask, and the expected labels. The fixture omits
  calendar timestamps and equipment identifiers. The public-wrapper check
  compares all labels and distinguishes the modes at identical settings.
- **Verification:** the fixture contains 864 samples and distinguishes the
  two state costs at 15 samples with equal thresholds and transition costs.
  The graded paths match an independent minimum-cost calculation. The full
  suite passed with 231 tests and one skip for unavailable Dask.

### 2026-12-28 — Completion record through `1895ec4`

- **SD-01, 2026-11-24:** `be2cf15` completed the annual scalar quantile
  smoother and migrated its callers. Section 2 records the mathematical
  contract, numerical checks, and remaining solver-dispatch work.
- **CLEAR-01, 2026-12-02–03:** `7a1927f` completed the traceback and graded
  costs described above. The focused review passed all 31 classifier cases.
  `9b50945` documented corrected-clock labels and both cost models in the
  user guide, reference, and demo using the bundled measured-power fixture.
- **DIL-01, 2026-12-03:** the source and ignore-rule changes in `1895ec4`
  match the independently reviewed diff. The local measured-data study
  passed all 16 checks, including re-dilation and undilation after repeated
  plots. The commit also added a tracked regression for each plotting space.
  A subsequent check of the committed plotting module passed all 17 tests,
  including both new cases.

### 2026-12-28 — SHADE-04 investigation proposed

- **Owner direction:** record apparent shade on unshaded systems separately
  from inverse resampling (SHADE-01) and fit reuse (SHADE-03). Prioritize
  the synthetic investigation and establish the forward energy convention
  before implementing SHADE-01.
- **Evidence and scope:** Section 3 distinguishes the independently checked
  basis bound from the reported synthetic fits. This update authorizes only
  the plan edit. Experiments and implementation await separate direction.

### 2026-12-29 — SHADE-04 closed after scientific review

- **Owner decision.** Following the local study, the owner authorized
  removal of the two clear-sky endpoint equalities and regression coverage
  for four synthetic controls and two measured examples. The scientific
  review passed and the owner committed the correction in `7399fa4`.
- **Regression coverage.** All six [shade tests](../tests/solardatatools/test_shade.py)
  failed against the historical formulation and passed with the correction.
  They use CLARABEL on three adjacent declination profiles per case to
  isolate the decomposition. The reviewer verified both CSVs against the
  source snapshots to the documented rounding precision and independently
  calculated 3.4105% known obstruction loss for the 36-day regression window.
  The 568-date comparison in Section 3 uses the full fitted grids.
- **Redistribution.** The owner authorized public release of the measured
  examples with anonymization. The [measured fixture](../tests/fixtures/shade/README.md)
  contains clear-day averages normalized by each record's apparent capacity
  (95th percentile of valid AC readings). It omits site IDs, dates, raw
  readings and absolute capacities. The original files and study snapshots
  remain local.
- **Verification.** The implementation run recorded 239 tests passed and
  one skip for unavailable Dask. Ruff lint and format checks passed.
  The independent reviewer ran the six focused tests and four synthetic
  pipeline cases. The review found no regression attributable to SHADE-04.
- **Public API review.** On both `1895ec4` and the revised working tree, the
  five-minute south fit succeeded, then `ShadeAnalysis.run()` failed during
  reconstruction on dates outside the fitted range. The other three public
  runs completed. SHADE-05 addresses this pre-existing reconstruction defect.

### 2026-12-29 — SHADE-05 closed after review

- **Owner decision.** The owner approved the rounded-declination rule in
  Section 3 and the regression tests, then committed the revised correction
  in `9161dfa`.
- **Scientific review passed.** The independent CLARABEL run of the
  2022–23 Phoenix south control retained all 730 dates. Of 568 covered
  dates, 28 fell just outside the $-21^\circ$ to $+22^\circ$ interpolation
  range and rounded to an endpoint. All four estimates were unavailable
  on the remaining 162 dates. Reconstructed loss was 1.87762%, compared
  with 1.87761% on the saved daylight grid. Annual interpolation, heatmap
  and polar checks passed. At that revision each handler data frame contained
  46,656 missing shade flags (162 days at 288 samples per day). SHADE-01
  also masks unassessed intervals within covered dates.
- **Public API review.** Masked daily and subdaily exports passed checks
  in both clock frames and with MultiIndex columns. The reviewer found one
  P3 issue. After a failed solve, `daily_coverage` reported seven of nine
  dates covered because transformation had already assigned the grid.
  The correction requires all fitted components before reporting coverage.
  A [deterministic solver failure test](../tests/solardatatools/test_shade_coverage.py)
  reproduced the finding and passed after the correction.
- **Implementation checks.** All four Phoenix controls completed through
  the public pipeline. The east/west and fifteen-minute south runs retained
  70 and 118 dates respectively in internal gaps. The
  [clock alignment test](../tests/solardatatools/test_clock_frames.py)
  checks shifted flags, missing samples and a discarded duplicate source row.
- **Verification.** The independent review recorded 32 focused tests and
  245 full-suite tests passing before the P3 revision. The revised checkpoint
  passed 29 focused tests and 246 full-suite tests. Both full runs skipped
  one optional Dask test. Ruff lint, formatting and diff checks passed.

### 2026-12-29 — SHADE-01 closed after scientific and public-tool review

**Owner decision.** The owner approved the midpoint-cut map and annotation
eligibility work, then selected equal-width overlap for upsampling after
the first public-tool review. Commit `62fcd1d` contains the reviewed
changes based on `9161dfa`. SHADE-03 covers repeated fits separately.

**Scientific review passed for downsampling.** The independent reviewer
constructed the overlap matrices in integer coordinates and reproduced the
four synthetic round trips and all six fixed-fit comparisons in Section 3.
The largest daily component energy discrepancy was $2.2\times10^{-14}$ kWh.
The final package replay matched the study's component estimates within
$10^{-14}$ of capacity across all 5,344 covered system-days. Eligibility
and detection flags agreed with independent calculations on those dates.

**First public-tool review.** All 258 tests passed with one optional Dask
skip. The reviewer identified two P2 and two P3 findings. The owner
authorized all four corrections and regression tests.

| Finding | Resolution and verification |
| --- | --- |
| P2 · Upsampling amplified endpoints | At one minute, a 1.5% input became 2.86% of capacity and crossed the 2% eligibility cutoff. Equal-width overlap restored it to 1.504%. At one second the endpoint fell from 127.8% to 1.506%. Regressions cover sampling intervals of 60, 10 and 1 seconds. |
| P2 · Missing power hid polar detections | A missing measurement removed an eligible detection at 56° elevation and 184° azimuth. Grouping both signals on the union of angle bins with separate denominators preserved the detection and its position. |
| P3 · Clock description | The `shade_fraction` docstring identifies the corrected clock. Regression checks verify that export reverses shifts for both flags and eligibility while the fraction matrix stays aligned with filled power. |
| P3 · Missing daylight mask entries | `undo_batch_process` validates the mask before Boolean conversion. The reviewer verified rejection of NaN, masked values, nullable Boolean missing values and `None`. |

**Final public-tool review passed with no findings.** The reviewer confirmed
all four corrections and checked 119 reconstruction geometries against
independent overlap calculations
(maximum weight discrepancy $3.42\times10^{-14}$). All 48 standalone
polar-transform configurations matched `9161dfa` exactly. Checks also
covered sparse and absent eligibility, missing background power, repeated
plots, MultiIndex columns, clock correction and the standalone polar cache.
The reviewer reproduced a pre-existing polar plotting limitation with
pandas nullable numeric dtypes on both revisions. It remains outside SHADE-01.

**Verification.** The [resampling tests](../tests/solardatatools/test_shade_resampling.py)
cover geometry, units, daily energy, additivity, zero and cancelling
profiles, and ratios after mapping. The [coverage tests](../tests/solardatatools/test_shade_coverage.py)
cover empty daylight masks, heatmaps, data-frame export and polar bins.
Both the implementation and independent review runs passed 265 tests with
one skip for unavailable Dask. Ruff lint, formatting and `git diff --check`
passed. The four source and test files match the final reviewed hashes.

### 2026-12-30 — SHADE-03 closed after public-tool review

**Owner decision.** The owner approved a reusable parameterized formulation
and regression tests, including the analytical zero-shade case in Section 3.
Commit `5cdf434` on `cleanup` contains the two reviewed files. Their SHA-256
hashes match the clean review against `62fcd1d`.

**First public-tool review.** The independent reviewer reproduced the
original objective and compared four weight configurations. The largest
absolute discrepancy in fitted shade was $8.3\times10^{-15}$. The reviewer
confirmed DPP compliance, problem reuse, the zero-shade threshold, recovery
of the initial fit and preservation of earlier arrays. The suite passed
291 tests with one optional Dask skip. Three P2 findings remained.

| Finding | Resolution and independent verification |
| --- | --- |
| Stale exported detections | On the March fixture, 252 detections persisted in both handler data frames after a refit with zero detections and a subsequent failed solve. A refit by the last exporter now marks its flags missing until the next explicit export. Checks covered successful and failed refits, flat and MultiIndex columns and two analyses sharing a handler. |
| Annual report mixed inputs from different fits | Replacing the matrix reduced mean empirical energy from 7.086 to 0.709 kWh while modeled energy stayed at 7.085 kWh. The accepted fit now retains clear-day totals indexed by day of year and the sampling interval. The reviewer verified alignment on a two-year record and with a supplied matrix. |
| Invalid apparent capacity | A NaN capacity produced a nominally successful fit with entirely nonfinite clear-sky values. A negative capacity produced negative clear-sky power. Construction and refitting now require a finite, strictly positive scalar. The reviewer verified rejection and recovery on a valid retry. |

**Final public-tool review passed with no findings.** The reviewer
independently retested all three corrections. CLARABEL and OSQP refits
matched fresh instances. An SCS result exceeded the feasibility tolerance
and was rejected. A subsequent CLARABEL fit succeeded. The implementation
checks also covered switching between MOSEK and CLARABEL. MOSEK was
unavailable in the independent review environment.

**Verification.** The [36 regression cases](../tests/solardatatools/test_shade_refit.py)
cover all four weights, structural and input changes, result lifetime,
annual reporting, detection exports, validation and recovery. Both final
suite runs passed 301 tests with one skip for unavailable Dask. The reviewer
promoted runtime warnings to errors. Ruff lint, formatting and
`git diff --check` passed. SHADE-02 covers corpus loading separately.
The broader SD-06 work remains open.

### 2026-12-30 — SHADE-02 closed after public-tool review

**Owner decision.** The owner approved loading the corpus on first use,
preserving direct access to `shade.DATA_CORPUS` and adding regression tests.
Commit `63d0608` on `cleanup` contains the two files reviewed against
`304a9e2`. Both SHA-256 hashes match the reviewed versions.

**The first public-tool review found no issues.** The independent reviewer
verified that package import and default shade fitting left the archive
unopened and confirmed the import improvements in Section 3.
All 25 previously exported names remained available. Five concurrent
requests shared one successful read and one DataFrame. A simulated initial
read failure left the loader able to retry successfully.

**Numerical verification.** The reviewer obtained identical PCA means,
eigenvalues and eigenvectors before and after the change for the full
corpus and two filtered selections. The [four regression cases](../tests/solardatatools/test_shade_corpus.py)
exercise both first-use paths in fresh processes and independently check
the mean, leading eigenvalues and orthonormal eigenpairs for the full
corpus and a south-facing subset. The eigenpair checks allow either sign
for each eigenvector.

**Checks and limits.** The implementation and independent review runs each
passed 305 tests with one skip for unavailable Dask. Ruff lint, formatting
and `git diff --check` passed. Installed-wheel verification was not repeated.

### 2026-12-30 — QUANT-01 closed after public-tool review

**Completion.** Commit `054e2ef` on `cleanup` matches the two reviewed file
hashes and the binary diff reviewed against `15646e4`. The independent
public-tool review found no issues on the first pass.

**Regression evidence.** Before the fix, the three original-grid cases
failed on the reshape and the three dilated cases passed. The final
[six cases](../tests/solardatatools/test_data_handler_plotting.py#L107)
passed with 24 original and 11 dilated samples per day over three days.
They check panel order, titles, mesh dimensions, values and missing
observations with finite fitted values for one, two and three levels,
including two levels stored in descending order.

**End-to-end checks.** Both runs used the 366-day measured-power fixture
with 288 original samples per day. The builder checked three fitted levels
at 21 dilated samples per day. The independent reviewer checked four at
17 dilated samples per day and repeated the original view after plotting
the dilated view. The displayed samples and missing values matched the
stored arrays on both grids, and plotting preserved the arrays.

**Checks and limits.** Each local suite run passed 311 tests with one skip
for unavailable `dask.distributed`. Plot checks used Python 3.13.11,
Matplotlib 3.10.8, seaborn 0.13.2 and Agg. Ruff lint, formatting and
`git diff --check` passed. PKG-03 remains open.

### 2026-12-30 — Three-level triage and Level 1 scope agreed

The owner agreed to the [three-level triage](#three-level-triage) and a
[single Level 1 work package](#consolidated-level-1-work-package) with
ten proposed corrections and a separate verification of DASK-01. That
initial decision covered planning only.

### 2026-12-30 — Level 1 completed and DASK-01 closed

- **Disposition.** The ten Level 1 issues closed in `34234c7` after sequential
  public-tool reviews and a clean combined review. No issue was deferred.
  The 27 implementation, documentation and test files in the commit match
  the independently reviewed files. The commit also contains the owner's
  earlier plan edit, excluded from that review.
- **DASK-01.** The owner closed this Level 2 item on the delayed-graph
  verification recorded in Section 6. Forwarding had been corrected in
  `5c1808a`. DASK-02 changed resource ownership only.
- **Checks.** Both full-suite runs were independently reproduced. Python
  3.13.11 passed 327 tests and skipped the two optional modules because
  `dask.distributed` and `boto3` were unavailable. Python 3.12.11 with the
  Dask extra passed 338 tests with no skips. Ruff lint and formatting checks
  on Python files and `git diff --check` passed. Three notebooks were validated
  and eight cleanup examples exercised with substitutes.
- **Installed packages.** The fresh editable install and the wheel each
  passed `pip check` and all 11 Dask tests outside the checkout. An initial
  wheel from a plain copy without Git metadata omitted `clear_PCA.txt`.
  The wheel rebuilt from a Git-backed copy included the fixture. No fixture
  packaging change was made. Broader distribution checks remain under QA-02.
- **Limits.** The outage checks used supplied classifiers or stage substitutes.
  Existing solver and missing-data warnings remain. The local checks did not
  exercise Azure credential setup, live cloud services, an image build or
  release publication.

### 2026-12-30 — Level 2 sequence proposed

The owner selected [OUT-02 → OUT-06 → OUT-05](#next-consolidated-work-package)
as the next consolidated package. The [proposed sequence](#proposed-level-2-sequence)
groups the other Level 2 issues by dependency and identifies where owner
review or Level 3 model work is needed. QA-02 and QA-03 remain open throughout.
This update records planning decisions only. It does not authorize implementation,
test runs, dependency changes, review-loop execution or commits.
