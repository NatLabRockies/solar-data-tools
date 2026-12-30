"""Repeated fits on a single shade analysis."""

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from solardatatools.algorithms import ShadeAnalysis
from solardatatools.algorithms.shade import LAMBDr, MU, Qr

from .test_shade_coverage import _march_handler


def _fresh_fit(handler=None, **options):
    analysis = ShadeAnalysis(_march_handler(trim=True) if handler is None else handler)
    analysis.run(solver="CLARABEL", **options)
    assert analysis.has_run
    assert analysis.osd_problem.status == "optimal"
    return analysis


def _assert_same_fit(actual, expected):
    assert actual.osd_problem.status == "optimal"
    assert actual.osd_problem.value == pytest.approx(expected.osd_problem.value)
    for field in (
        "clear_sky_component",
        "shade_component",
        "residual_component",
        "clear_sky_estimate",
        "shade_estimate",
        "residual_estimate",
        "power_estimate",
    ):
        np.testing.assert_allclose(
            getattr(actual, field), getattr(expected, field), atol=1e-6, err_msg=field
        )


def test_shade_penalty_sweep_crosses_zero_shade_threshold_and_returns():
    analysis = _fresh_fit(w1=20, w4=0.3)
    problem = analysis.osd_problem
    assert problem.is_dpp()
    assert set(problem.param_dict) == {"w1", "w2", "w3", "w4"}
    assert analysis.shade_component.max() > 1e-3
    first_shade = analysis.shade_component
    snapshot = first_shade.copy()
    analysis.analyze_yearly_energy()
    assert analysis.year_analysis_df["shade loss"].max() > 0

    # Replacing (residual, shade) by (residual - shade, 0) costs at most
    # (1 - 0.95) * w1 = 1 per unit in residual loss and saves w4 = 2.
    analysis.run(solver="CLARABEL", w1=20, w4=2)
    np.testing.assert_allclose(analysis.shade_component, 0, atol=1e-8)
    assert analysis.osd_problem is problem
    assert analysis.year_analysis_df is None
    np.testing.assert_array_equal(first_shade, snapshot)
    _assert_same_fit(analysis, _fresh_fit(w1=20, w4=2))
    analysis.analyze_yearly_energy()
    assert analysis.year_analysis_df["shade loss"].abs().max() < 1e-7

    analysis.run(solver="CLARABEL")
    assert analysis.osd_problem is problem
    assert analysis.year_analysis_df is None
    _assert_same_fit(analysis, _fresh_fit(w1=20, w4=0.3))


@pytest.mark.parametrize("weight, value", [("w1", 5), ("w2", 25), ("w3", 0)])
def test_refit_updates_each_other_weight(weight, value):
    analysis = _fresh_fit()
    problem = analysis.osd_problem
    first_shade = analysis.shade_component.copy()
    weights = {weight: value}
    analysis.run(solver="CLARABEL", **weights)
    assert analysis.osd_problem is problem
    max_change = np.max(np.abs(analysis.shade_component - first_shade))
    assert max_change > 1e-4
    _assert_same_fit(analysis, _fresh_fit(**weights))


@pytest.mark.parametrize("parameter", ["mu", "lambd", "q_mat"])
def test_refit_rebuilds_for_in_place_basis_changes(parameter):
    basis = dict(mu=MU.copy(), lambd=LAMBDr.copy(), q_mat=Qr.copy())
    analysis = _fresh_fit(**basis)
    problem = analysis.osd_problem
    basis[parameter] *= 0.9
    analysis.run(solver="CLARABEL", **basis)
    assert analysis.osd_problem is not problem
    _assert_same_fit(analysis, _fresh_fit(**basis))


def test_refit_rebuilds_for_new_daylight_grid_and_rank():
    analysis = _fresh_fit()
    problem = analysis.osd_problem
    options = dict(power=7, mu=MU[::2], lambd=LAMBDr[:4], q_mat=Qr[::2, :4])
    analysis.run(solver="CLARABEL", **options)
    assert analysis.osd_problem is not problem
    assert analysis.shade_component.shape == (3, 128)
    _assert_same_fit(analysis, _fresh_fit(**options))


def test_refit_expands_calendar_coverage_for_new_declination_rows():
    handler = _march_handler()
    analysis = _fresh_fit(handler)
    assert not analysis.daily_coverage[[0, -1]].any()
    handler.daily_flags.clear[[0, -1]] = True
    analysis.run(solver="CLARABEL")
    assert analysis.daily_coverage.all()
    assert analysis.shade_component.shape == (5, 256)
    _assert_same_fit(analysis, _fresh_fit(handler))


@pytest.mark.parametrize("change", ["matrix", "capacity", "clear_days", "daylight"])
def test_refit_uses_current_handler_inputs(change):
    analysis = _fresh_fit()
    handler = analysis.dh
    problem = analysis.osd_problem
    if change == "matrix":
        handler.filled_data_matrix = handler.filled_data_matrix * 0.9
    elif change == "capacity":
        handler.capacity_estimate *= 1.1
    elif change == "clear_days":
        handler.daily_flags.clear[3] = True  # Fill the internal declination gap.
    else:
        handler.boolean_masks.daytime[72:90, 0] = False
    analysis.run(solver="CLARABEL")
    assert analysis.osd_problem is not problem
    _assert_same_fit(analysis, _fresh_fit(handler))


def test_refit_of_supplied_matrix_refreshes_clock_even_when_fit_grid_is_unchanged():
    handler = _march_handler(trim=True)
    matrix = handler.filled_data_matrix.copy()
    analysis = ShadeAnalysis(handler, matrix=matrix)
    analysis.run(solver="CLARABEL")
    problem = analysis.osd_problem
    handler.filled_data_matrix.fill(0)
    handler.boolean_masks.daytime[:, 3] = False  # Outside the clear-day selection.
    analysis.run(solver="CLARABEL")
    assert analysis.osd_problem is problem
    assert np.isnan(analysis.power_estimate[:, 3]).all()
    assert np.isfinite(analysis.power_estimate[:, 0]).all()


def test_yearly_energy_uses_measurements_and_calendar_from_accepted_fit():
    analysis = _fresh_fit()
    handler = analysis.dh
    analysis.analyze_yearly_energy()
    original = analysis.year_analysis_df.copy()
    handler.filled_data_matrix = handler.filled_data_matrix * 0.1
    handler.daily_flags.clear[3] = True
    handler.day_index = handler.day_index + pd.Timedelta(days=1)
    handler.data_sampling *= 2
    analysis.analyze_yearly_energy()
    pd.testing.assert_frame_equal(analysis.year_analysis_df, original)

    analysis.run(solver="CLARABEL")
    analysis.analyze_yearly_energy()
    expected = _fresh_fit(handler)
    expected.analyze_yearly_energy()
    pd.testing.assert_frame_equal(analysis.year_analysis_df, expected.year_analysis_df)
    assert not analysis.year_analysis_df.equals(original)


@pytest.mark.parametrize("multiindex", [False, True])
def test_exported_detections_expire_on_successful_and_failed_refits(multiindex):
    handler = _march_handler(trim=True, multiindex=multiindex)
    analysis = _fresh_fit(handler)
    key = handler._flag_key("shade_detect")
    frames = (handler.data_frame, handler.data_frame_raw)
    plt.close(analysis.plot_annotated_polar(33.45, -112.07, -7, t=0.01))
    assert all(frame[key].any() for frame in frames)

    analysis.run(solver="CLARABEL", w4=2)
    assert all(frame[key].isna().all() for frame in frames)
    plt.close(analysis.plot_annotated_polar(33.45, -112.07, -7, t=0.01))
    assert all(frame[key].notna().any() and not frame[key].any() for frame in frames)
    with pytest.raises(cp.error.SolverError):
        analysis.run(solver="UNAVAILABLE_SOLVER")
    assert all(frame[key].isna().all() for frame in frames)


def test_refit_preserves_another_analysis_export_on_the_same_handler():
    first = _fresh_fit()
    second = _fresh_fit(first.dh)
    for analysis in (first, second):
        plt.close(analysis.plot_annotated_polar(33.45, -112.07, -7, t=0.01))
    first.run(solver="CLARABEL", w4=2)
    assert first.dh.data_frame["shade_detect"].any()
    assert first.dh.data_frame_raw["shade_detect"].any()


def _assert_no_fit(analysis):
    assert not analysis.has_run
    assert analysis.daily_coverage is None
    assert analysis.reconstruction_coverage is None
    assert analysis.shade_fraction is None
    assert analysis.unrolled_shade is None
    assert analysis.year_analysis_df is None
    assert analysis.clear_sky_component is None
    assert analysis.residual_component is None
    assert analysis.shade_component is None
    assert analysis.clear_sky_estimate is None
    assert analysis.residual_estimate is None
    assert analysis.shade_estimate is None
    assert analysis.power_estimate is None
    # An implicit fit with defaults would silently change the experiment.
    with pytest.raises(RuntimeError, match="before reporting"):
        analysis.analyze_yearly_energy()


@pytest.mark.parametrize("weight", [-1.0, np.inf, np.nan])
def test_invalid_weight_clears_prior_fit(weight):
    analysis = _fresh_fit()
    with pytest.raises(ValueError, match="w4"):
        analysis.run(solver="CLARABEL", w4=weight)
    _assert_no_fit(analysis)


@pytest.mark.parametrize("capacity", [0, -1, np.nan, np.inf, None, [1.0]])
def test_invalid_capacity_rejected_at_construction_and_refit(capacity):
    analysis = _fresh_fit()
    analysis.dh.capacity_estimate = capacity
    with pytest.raises(ValueError, match="capacity_estimate"):
        ShadeAnalysis(analysis.dh)
    with pytest.raises(ValueError, match="capacity_estimate"):
        analysis.run(solver="CLARABEL")
    _assert_no_fit(analysis)


def test_failed_transform_clears_prior_grid_and_fit():
    analysis = _fresh_fit()
    analysis.dh.daily_flags.clear[:] = False
    with pytest.raises(ValueError, match="clear day"):
        analysis.run(solver="CLARABEL")
    assert analysis.data_normalized is None
    assert analysis.data_transformed is None
    _assert_no_fit(analysis)


def test_failed_reconstruction_clears_partial_fit(monkeypatch):
    analysis = _fresh_fit()

    def fail_reconstruction(unrolled):
        raise ValueError("simulated reconstruction failure")

    monkeypatch.setattr(analysis, "_to_clock", fail_reconstruction)
    with pytest.raises(ValueError, match="reconstruction failure"):
        analysis.run(solver="CLARABEL", w4=2)
    _assert_no_fit(analysis)


def test_unchanged_weights_still_solve_and_failure_clears_results(monkeypatch):
    analysis = _fresh_fit()
    analysis.analyze_yearly_energy()
    snapshot = analysis.shade_component

    def fail_solve(problem, **kwargs):
        assert kwargs["solver"] == "OTHER_SOLVER"
        assert kwargs["verbose"]
        raise cp.error.SolverError("simulated failure")

    with monkeypatch.context() as patch:
        patch.setattr(cp.Problem, "solve", fail_solve)
        with pytest.raises(cp.error.SolverError, match="simulated failure"):
            analysis.run(solver="OTHER_SOLVER", verbose=True)
        _assert_no_fit(analysis)
        assert analysis.osd_problem is None
        assert snapshot.max() > 1e-3

    analysis.run(solver="CLARABEL", w4=2)
    _assert_same_fit(analysis, _fresh_fit(w4=2))


@pytest.mark.parametrize(
    "fault", ["status", "objective", "missing", "nonfinite", "infeasible"]
)
def test_refit_rejects_unusable_solver_results(monkeypatch, fault):
    analysis = _fresh_fit()
    solve = cp.Problem.solve

    def corrupt_result(problem, **kwargs):
        solve(problem, **kwargs)
        if fault == "status":
            problem._status = cp.INFEASIBLE
        elif fault == "objective":
            problem._value = np.inf
        elif fault == "missing":
            problem.var_dict["clear-sky-basis"].value = None
        elif fault == "nonfinite":
            problem.var_dict["residual"].value[0, 0] = np.nan
        else:
            problem.var_dict["shade"].value[0, 0] = -0.01

    monkeypatch.setattr(cp.Problem, "solve", corrupt_result)
    with pytest.raises(cp.error.SolverError):
        analysis.run(solver="CLARABEL", w4=2)
    _assert_no_fit(analysis)


def test_feasible_inaccurate_result_preserves_status_and_warns(monkeypatch):
    solve = cp.Problem.solve

    def inaccurate(problem, **kwargs):
        solve(problem, **kwargs)
        problem._status = cp.OPTIMAL_INACCURATE

    monkeypatch.setattr(cp.Problem, "solve", inaccurate)
    analysis = ShadeAnalysis(_march_handler(trim=True))
    with pytest.warns(UserWarning, match="optimal_inaccurate"):
        analysis.run(solver="CLARABEL")
    assert analysis.has_run
    assert analysis.osd_problem.status == cp.OPTIMAL_INACCURATE
