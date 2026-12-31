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
    assert analysis.reconstruction_coverage is None
    assert analysis.shade_fraction is None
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
    np.testing.assert_array_equal(analysis.reconstruction_coverage, covered)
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


def test_empty_daylight_distinguishes_fitted_support_and_clock_coverage():
    handler = _march_handler()
    # No slots on a fitted internal gap. A missing shade profile on this
    # date must also exclude the date from clear-sky energy totals.
    handler.boolean_masks.daytime[:, 4] = False
    handler.daily_flags.clear[4] = True
    analysis = ShadeAnalysis(handler)
    analysis.run(solver="CLARABEL")
    assert analysis.data_transformed.loc[0].isna().all()
    assert analysis.daily_coverage[4]
    assert not analysis.reconstruction_coverage[4]
    for estimate in (
        analysis.clear_sky_estimate,
        analysis.shade_estimate,
        analysis.residual_estimate,
        analysis.power_estimate,
    ):
        assert np.isnan(estimate[:, 4]).all()
        assert np.isfinite(estimate[:, [3, 5]]).all()
    assert analysis._shade_annotations(0).mask[:, 4].all()

    # The same empty target is representable for an all-zero decomposition.
    for component in (
        analysis.clear_sky_component,
        analysis.shade_component,
        analysis.residual_component,
    ):
        component[1] = 0
    assert analysis.reconstruction_coverage[4]
    mapped = analysis._to_clock(analysis._unroll_estimate(analysis.clear_sky_component))
    np.testing.assert_array_equal(mapped[:, 4], 0)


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
    eligible = handler.boolean_masks.daytime & (
        analysis.clear_sky_estimate >= 0.02 * handler.capacity_estimate
    )
    detected = eligible & (
        analysis.shade_estimate >= 0.01 * analysis.clear_sky_estimate
    )
    # The fraction stays on the corrected clock, including after export.
    fractions = analysis.shade_fraction
    np.testing.assert_array_equal(np.isfinite(fractions), eligible)
    np.testing.assert_array_equal(fractions >= 0.01, detected)
    heatmap = analysis.plot_annotated_heatmap(t=0.01)
    try:
        overlay = heatmap.axes[0].images[-1].get_array()
        assert np.ma.getmaskarray(overlay)[:, [0, -1]].all()
        np.testing.assert_array_equal(np.isfinite(overlay.filled(np.nan)), detected)
        assert detected.any() and (eligible & ~detected).any()
        assert np.isnan(analysis.unrolled_shade[:, [0, -1]]).all()
        assert np.isfinite(analysis.unrolled_shade[:, 1:-1]).all()
    finally:
        plt.close(heatmap)

    polar = analysis.plot_annotated_polar(33.45, -112.07, -7, t=0.01)
    try:
        rolls = handler.time_shift_analysis.roll_by_index

        def observation_clock(matrix):
            return np.concatenate([np.roll(day, -r) for day, r in zip(matrix.T, rolls)])

        assessed = observation_clock(eligible)
        expected = observation_clock(detected)
        assert not np.array_equal(assessed, eligible.ravel(order="F"))
        np.testing.assert_array_equal(analysis.shade_fraction, fractions)
        key = ("shade_detect", "shade_detect") if multiindex else "shade_detect"
        for frame in [handler.data_frame, handler.data_frame_raw]:
            flags = frame[key]
            np.testing.assert_array_equal(flags.notna(), assessed)
            np.testing.assert_array_equal(flags[assessed], expected[assessed])
    finally:
        plt.close(polar)


def test_polar_overlay_excludes_low_light_and_keeps_background_bins(monkeypatch):
    handler = _march_handler(trim=True)
    analysis = ShadeAnalysis(handler)
    analysis.clear_sky_estimate = np.zeros_like(handler.filled_data_matrix)
    analysis.shade_estimate = np.zeros_like(handler.filled_data_matrix)
    # One clear day with three angular bins. The first has no eligible
    # samples, the second has one detection and two unassessed samples,
    # and the third has one detection and two assessed negatives.
    slots = slice(90, 97)
    analysis.clear_sky_estimate[slots, 0] = [0, 0.02, 0.019, 0, 1, 1, 1]
    analysis.shade_estimate[slots, 0] = [0, 0.005, 0, 0, 0.25, 0, 0]

    def solar_positions(times, lat, lon):
        frame = pd.DataFrame({"apparent_elevation": -1, "azimuth": 0}, index=times)
        frame.iloc[slots, 0] = [20, 10, 10, 10, 10, 10, 10]
        frame.iloc[slots, 1] = [100, 150, 150, 150, 200, 200, 200]
        return frame

    monkeypatch.setattr(
        "solardatatools.polar_transform.get_solarposition", solar_positions
    )
    fig = analysis.plot_annotated_polar(33.45, -112.07, -7)
    try:
        flags = handler.data_frame["shade_detect"].iloc[slots]
        expected = pd.array(
            [None, True, None, None, True, False, False], dtype="boolean"
        )
        pd.testing.assert_extension_array_equal(flags.array, expected)
        overlay = fig.axes[0].collections[1].get_array()
        # The overlay has the same two elevations and three azimuths as
        # the power plot. Only the 10-degree, 150-degree bin is shaded.
        np.testing.assert_array_equal(
            overlay.filled(0).reshape(2, 3), [[0, 0, 0], [0, 1, 0]]
        )
    finally:
        plt.close(fig)

    analysis.clear_sky_estimate[:] = 0
    fig = analysis.plot_annotated_polar(33.45, -112.07, -7)
    try:
        assert handler.data_frame["shade_detect"].isna().all()
        assert handler.data_frame_raw["shade_detect"].isna().all()
        assert len(fig.axes[0].collections) == 1
    finally:
        plt.close(fig)


def test_polar_overlay_retains_detection_without_measured_power(monkeypatch):
    handler = _march_handler(trim=True)
    analysis = ShadeAnalysis(handler)
    analysis.clear_sky_estimate = np.zeros_like(handler.filled_data_matrix)
    analysis.shade_estimate = np.zeros_like(handler.filled_data_matrix)
    # Only the middle bin has a detection. Its azimuth and elevation
    # are both absent from the measured-power grid.
    handler.data_frame.loc[handler.data_frame.index[91], handler.use_column] = np.nan
    analysis.clear_sky_estimate[91, 0] = 1
    analysis.shade_estimate[91, 0] = 0.3

    def solar_positions(times, lat, lon):
        frame = pd.DataFrame({"apparent_elevation": -1, "azimuth": 0}, index=times)
        frame.iloc[90:93, 0] = [10, 20, 30]
        frame.iloc[90:93, 1] = [100, 150, 200]
        return frame

    monkeypatch.setattr(
        "solardatatools.polar_transform.get_solarposition", solar_positions
    )
    fig = analysis.plot_annotated_polar(33.45, -112.07, -7)
    try:
        assert handler.data_frame["shade_detect"].iloc[91]
        background, overlay = fig.axes[0].collections[:2]
        measured = background.get_array().reshape(3, 3)
        assert np.ma.is_masked(measured[1, 1])
        assert measured[2, 0] == pytest.approx(
            handler.data_frame[handler.use_column].iloc[90]
        )
        assert measured[0, 2] == pytest.approx(
            handler.data_frame[handler.use_column].iloc[92]
        )
        shaded = overlay.get_array().reshape(3, 3)
        assert shaded.count() == 1
        assert shaded[1, 1] == 1
    finally:
        plt.close(fig)

    # The independent power-only plot retains its measured grid and zero fill.
    fig = handler.plot_polar_transform(33.45, -112.07, -7)
    try:
        grid = handler.polar_transform.transformed_data
        np.testing.assert_array_equal(grid.index, [30, 10])
        np.testing.assert_array_equal(grid.columns, [100, 200])
        assert grid.loc[30, 100] == grid.loc[10, 200] == 0
    finally:
        plt.close(fig)
