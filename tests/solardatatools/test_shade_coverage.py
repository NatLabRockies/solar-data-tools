"""Calendar coverage of the fitted shade profiles."""

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from solardatatools import DataHandler
from solardatatools.algorithms import ShadeAnalysis, TimeShift
from solardatatools.algorithms.shade import delta_cooper, undo_batch_process


def _march_handler(*, trim=False, multiindex=False):
    # Days 77–85 round to -2, -1, -1, 0, 0, 0, 1, 1, 2 degrees.
    # Only days 78 and 84 are clear. Both lie just outside [-1, 1].
    dates = pd.date_range("2023-03-18", periods=9 * 288, freq="5min")
    power = np.zeros((288, 9))
    profile = np.sin(np.linspace(0.05, np.pi - 0.05, 144))
    power[72:216] = profile[:, None] * np.linspace(0.81, 1, 9)
    key = ("array", "power") if multiindex else "power"
    handler = DataHandler(pd.DataFrame({key: power.ravel(order="F")}, index=dates))
    handler.data_frame = handler.data_frame_raw.copy()
    handler.make_data_matrix(
        start_day_ix=1 if trim else 0, end_day_ix=-1 if trim else None
    )
    handler.capacity_estimate = 1.0
    handler.power_units = "kW"
    handler.filled_data_matrix = handler.raw_data_matrix.copy()
    handler.boolean_masks.daytime = handler.filled_data_matrix > 0
    handler.daily_flags.clear = handler.day_index.dayofyear.isin([78, 84])
    return handler


def _march_analysis(*, trim=False, multiindex=False):
    analysis = ShadeAnalysis(_march_handler(trim=trim, multiindex=multiindex))
    analysis.run(solver="CLARABEL")
    assert analysis.osd_problem.status == "optimal"
    return analysis


def test_daily_coverage_is_unavailable_after_failed_solve(monkeypatch):
    def fail_solve(self, **kwargs):
        raise cp.error.SolverError("simulated shade solve failure")

    analysis = ShadeAnalysis(_march_handler())
    assert analysis.daily_coverage is None
    monkeypatch.setattr(cp.Problem, "solve", fail_solve)
    with pytest.raises(cp.error.SolverError, match="simulated shade solve failure"):
        analysis.run()

    assert analysis.data_transformed is not None
    assert analysis.osd_problem.status is None
    assert analysis.daily_coverage is None


@pytest.mark.parametrize("trim", [False, True], ids=["partial", "complete"])
def test_run_preserves_calendar_and_internal_gap(trim):
    analysis = _march_analysis(trim=trim)
    dates = analysis.dh.day_index
    covered = dates.dayofyear.isin(range(78, 85))
    np.testing.assert_array_equal(analysis.daily_coverage, covered)
    assert analysis.data_transformed.loc[0].isna().all()
    # Include the unobserved, fitted 0-degree row on all three matching dates.
    rows = [2, 2, 1, 1, 1, 0, 0]
    daylight = analysis.dh.boolean_masks.daytime[:, covered]
    for component, estimate in [
        (analysis.clear_sky_component, analysis.clear_sky_estimate),
        (analysis.shade_component, analysis.shade_estimate),
        (analysis.residual_component, analysis.residual_estimate),
    ]:
        assert estimate.shape == (288, len(dates))
        assert np.isnan(estimate[:, ~covered]).all()
        expected = undo_batch_process(component[rows].T, daylight)
        np.testing.assert_allclose(estimate[:, covered], expected)
    np.testing.assert_allclose(
        analysis.power_estimate, analysis.clear_sky_estimate - analysis.shade_estimate
    )
    loss = np.nansum(analysis.shade_estimate) / np.nansum(analysis.clear_sky_estimate)
    expected_loss = (
        analysis.shade_component[rows].sum() / analysis.clear_sky_component[rows].sum()
    )
    assert loss == pytest.approx(expected_loss)


def test_yearly_energy_uses_rounded_coverage_and_continuous_interpolation():
    analysis = _march_analysis()
    analysis.analyze_yearly_energy()
    year = analysis.year_analysis_df
    np.testing.assert_array_equal(year.index, np.arange(1, 366))
    modeled = year[["shade loss", "clear sky", "SD model"]]
    declination = delta_cooper(year.index.to_numpy())
    covered = np.abs(np.round(declination)) <= 1
    assert modeled.loc[~covered].isna().all().all()
    assert modeled.loc[covered].notna().all().all()
    for column, component in [
        ("shade loss", analysis.shade_component),
        ("clear sky", analysis.clear_sky_component),
    ]:
        high, middle, low = component.sum(axis=1) / 12
        # Keep the terminal values for exact angles of +/-1.21 degrees.
        np.testing.assert_allclose(year.loc[[78, 84], column], [low, high])
        # Interior points still use the unrounded angle.
        assert year.loc[82, column] == pytest.approx(
            middle + delta_cooper(82) * (high - middle)
        )
    np.testing.assert_allclose(year["SD model"], year["clear sky"] - year["shade loss"])
    np.testing.assert_allclose(
        year.loc[[78, 84], "empirical"], analysis.data[:, [1, 7]].sum(axis=0) / 12
    )


@pytest.mark.parametrize("multiindex", [False, True])
def test_annotations_preserve_missing_days_and_observation_clock(multiindex):
    analysis = _march_analysis(multiindex=multiindex)
    handler = analysis.dh
    handler.time_shifts = True
    handler.time_shift_analysis = TimeShift()
    handler.time_shift_analysis.roll_by_index = np.arange(9) - 4
    heatmap = analysis.plot_annotated_heatmap(t=0.01)
    try:
        overlay = heatmap.axes[0].images[-1].get_array()
        assert np.ma.getmaskarray(overlay)[:, [0, -1]].all()
        detected = np.isfinite(overlay.filled(np.nan))[:, 1:-1]
        assert detected.any() and not detected.all()
        assert np.isnan(analysis.unrolled_shade[:, [0, -1]]).all()
        assert np.isfinite(analysis.unrolled_shade[:, 1:-1]).all()
    finally:
        plt.close(heatmap)

    polar = analysis.plot_annotated_polar(33.45, -112.07, -7, t=0.01)
    try:
        rolls = handler.time_shift_analysis.roll_by_index[1:-1]
        expected = np.concatenate(
            [np.roll(day, -r) for day, r in zip(detected.T, rolls)]
        )
        key = ("shade_detect", "shade_detect") if multiindex else "shade_detect"
        for frame in [handler.data_frame, handler.data_frame_raw]:
            flags = frame[key]
            supported = frame.index.dayofyear.isin(range(78, 85))
            assert flags[~supported].isna().all()
            np.testing.assert_array_equal(flags[supported], expected)
    finally:
        plt.close(polar)
