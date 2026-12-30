from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from solardatatools import DataHandler
from solardatatools.algorithms import CapacityChange, PVQuantiles, TimeShift


@pytest.fixture
def prepared_handler():
    raw = np.arange(72.0).reshape(24, 3)
    raw[10, 0] = np.nan
    handler = DataHandler(raw_data_matrix=raw)
    handler.day_index = pd.date_range("2024-02-01", periods=3, freq="D")
    handler.power_units = "W"
    handler.boolean_masks.daytime = (np.arange(24)[:, None] >= 7) & (
        np.arange(24)[:, None] < 17
    )
    handler.boolean_masks.daytime = np.tile(handler.boolean_masks.daytime, (1, 3))
    handler.make_filled_data_matrix(zero_night=False, interp_day=False)
    handler.extra_matrices["sensor"] = np.full((24, 3), 23.0)
    handler.daily_flags.no_errors = np.array([True, False, True])
    return handler


@pytest.mark.parametrize(
    "matrix, flag, kwargs, units, divisor",
    [
        ("raw", None, {}, "kW", 1000),
        ("filled", "good", {"scale_to_kw": False}, "W", 1),
        ("sensor", "bad", {"units": "°C"}, "°C", 1),
    ],
)
def test_handler_heatmap_selection(
    prepared_handler, matrix, flag, kwargs, units, divisor
):
    handler = prepared_handler
    matrices = {
        "raw": handler.raw_data_matrix,
        "filled": handler.filled_data_matrix,
        **handler.extra_matrices,
    }
    source = matrices[matrix]
    before = source.copy()
    fig = handler.plot_heatmap(matrix=matrix, flag=flag, year_lines=False, **kwargs)
    try:
        ax, colorbar = fig.axes
        np.testing.assert_equal(
            ax.images[0].get_array().filled(np.nan), before / divisor
        )
        np.testing.assert_equal(source, before)
        assert colorbar.get_ylabel() == units
        np.testing.assert_equal(ax.get_xticks(), [0])
        if flag:
            assert ax.get_title() == f"Measured power, {flag} days flagged"
            expected_days = [0, 2] if flag == "good" else [1]
            np.testing.assert_equal(
                ax.collections[0].get_offsets()[:, 0], expected_days
            )
        else:
            assert ax.get_title() == "Measured power"
            assert len(ax.collections) == 0
    finally:
        plt.close(fig)


@pytest.mark.parametrize("space", ["original", "dilated"])
def test_dilation_heatmap_preserves_watt_values(prepared_handler, space):
    handler = prepared_handler
    handler.raw_data_matrix = np.asfortranarray(handler.raw_data_matrix)
    handler.daytime_analysis = SimpleNamespace(
        sunrise_estimates=np.full(3, 7), sunset_estimates=np.full(3, 17)
    )
    handler.apply_time_dilation(nvals_dil=11)
    dilation = handler.dilation_object
    assert np.shares_memory(dilation.signal_ori, handler.raw_data_matrix)

    raw = handler.raw_data_matrix.copy()
    original = dilation.signal_ori.copy()
    dilated = dilation.signal_dil.copy()
    if space == "original":
        watts = raw
    else:
        watts = dilated[1:].reshape(dilation.nvals_dil, dilation.ndays, order="F")

    for _ in range(2):
        fig = dilation.plot_heatmap(space=space)
        try:
            ax, colorbar = fig.axes
            np.testing.assert_array_equal(
                ax.images[0].get_array().filled(np.nan), watts / 1000
            )
            assert colorbar.get_ylabel() == "kW"
        finally:
            plt.close(fig)

    np.testing.assert_array_equal(handler.raw_data_matrix, raw)
    np.testing.assert_array_equal(dilation.signal_ori, original)
    np.testing.assert_array_equal(dilation.signal_dil, dilated)


@pytest.mark.parametrize("dilated", [False, True])
@pytest.mark.parametrize("levels", [[0.5], [0.8, 0.2], [0.2, 0.5, 0.8]])
def test_quantile_heatmaps_use_selected_grid(prepared_handler, dilated, levels):
    handler = prepared_handler
    handler.daytime_analysis = SimpleNamespace(
        sunrise_estimates=np.full(3, 7), sunset_estimates=np.full(3, 17)
    )
    pvq = PVQuantiles(handler, nvals_dil=11)
    pvq.quantile_levels = levels
    # Use distinct fitted values on each grid, including at missing observations.
    original_fit = np.arange(72.0).reshape(24, 3)
    dilated_fit = np.arange(33.0).reshape(11, 3) + 100
    for q in levels:
        pvq.quantiles_original[q] = (original_fit + q).ravel(order="F")
        pvq.quantiles_dilated[q] = np.r_[-1, (dilated_fit + q).ravel(order="F")]

    if dilated:
        fit = dilated_fit
        signal = pvq.sig_dilated[1:].reshape(3, 11).T
        title = "Dilated signal"
    else:
        fit = original_fit
        signal = handler.corrected_observed_matrix
        title = "Original signal"
    expected = [(f"Quantile {q}", fit + q) for q in levels] + [(title, signal.copy())]

    fig = pvq.plot_all_quantiles(dilated=dilated)
    try:
        panels = [ax for ax in fig.axes if ax.get_title()]
        for ax, (label, values) in zip(panels, expected, strict=True):
            assert ax.get_title() == label
            mesh = ax.collections[0]
            rows, cols = values.shape
            assert mesh.get_coordinates().shape == (rows + 1, cols + 1, 2)
            plotted = mesh.get_array().filled(np.nan).reshape(values.shape)
            np.testing.assert_array_equal(plotted, values)
    finally:
        plt.close(fig)


def test_handler_daily_energy_preserves_flag_dates_and_units(prepared_handler):
    handler = prepared_handler
    energy = handler.daily_signals.energy.copy()
    fig = handler.plot_daily_energy(flag="bad", units="kWh")
    try:
        ax = fig.axes[0]
        all_days, bad_days = ax.lines
        np.testing.assert_allclose(all_days.get_ydata(), energy / 1000)
        np.testing.assert_allclose(bad_days.get_ydata(), energy[[1]] / 1000)
        pd.testing.assert_index_equal(
            pd.DatetimeIndex(bad_days.get_xdata()), handler.day_index[[1]]
        )
        assert ax.get_ylabel() == "Energy (kWh)"
        np.testing.assert_equal(handler.daily_signals.energy, energy)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("show_filter", [False, True])
def test_handler_time_shift_plot_uses_fitted_results(prepared_handler, show_filter):
    handler = prepared_handler
    metric = np.array([12.5, 11.5, 12.1])
    shift = np.array([0.5, -0.5, 0.0])
    seasonal = np.array([12.0, 12.0, 12.1])
    analysis = TimeShift()
    analysis.metric = metric
    analysis.s1 = shift
    analysis.s2 = seasonal
    analysis.use_ixs = handler.daily_flags.no_errors
    handler.time_shift_analysis = analysis
    fig = handler.plot_time_shift_analysis_results(
        show_filter=show_filter, figsize=(5, 3)
    )
    try:
        lines = {line.get_label(): line for line in fig.axes[0].lines}
        assert tuple(fig.get_size_inches()) == (5, 3)
        np.testing.assert_equal(lines["daily solar noon"].get_ydata(), metric)
        np.testing.assert_equal(lines["shift detector"].get_ydata(), shift)
        np.testing.assert_equal(lines["signal model"].get_ydata(), shift + seasonal)
        assert ("filtered days" in lines) == show_filter
        if show_filter:
            pd.testing.assert_index_equal(
                pd.DatetimeIndex(lines["filtered days"].get_xdata()),
                handler.day_index[[0, 2]],
            )
        np.testing.assert_equal(analysis.metric, [12.5, 11.5, 12.1])
        np.testing.assert_equal(analysis.s1, [0.5, -0.5, 0.0])
        np.testing.assert_equal(analysis.s2, [12.0, 12.0, 12.1])
    finally:
        plt.close(fig)


def test_standalone_time_shift_plot_uses_day_numbers():
    analysis = TimeShift()
    assert analysis.plot_analysis() is None
    analysis.metric = np.array([12.5, 11.5, 12.1])
    analysis.s1 = np.array([0.5, -0.5, 0.0])
    analysis.s2 = np.array([12.0, 12.0, 12.1])

    fig = analysis.plot_analysis(figsize=(6, 4))
    try:
        ax = fig.axes[0]
        assert ax.get_xlabel() == "day number"
        assert ax.get_ylabel() == "solar noon [hours]"
        assert tuple(fig.get_size_inches()) == (6, 4)
        assert [line.get_label() for line in ax.lines] == [
            "metric",
            "shift detector",
            "SD model",
        ]
        for line in ax.lines:
            np.testing.assert_equal(line.get_xdata(), np.arange(3))
        np.testing.assert_equal(ax.lines[0].get_ydata(), [12.5, 11.5, 12.1])
        np.testing.assert_equal(ax.lines[1].get_ydata(), [0.5, -0.5, 0.0])
        np.testing.assert_equal(ax.lines[2].get_ydata(), [12.5, 11.5, 12.1])
        assert ax.lines[2].get_linestyle() == "--"
        np.testing.assert_equal(analysis.metric, [12.5, 11.5, 12.1])
        np.testing.assert_equal(analysis.s1, [0.5, -0.5, 0.0])
        np.testing.assert_equal(analysis.s2, [12.0, 12.0, 12.1])
    finally:
        plt.close(fig)


@pytest.mark.parametrize("detected", [False, True])
def test_handler_clipping_scores_use_stored_results(prepared_handler, detected):
    handler = prepared_handler
    assert handler.plot_clipping() is None
    handler.daily_scores.clipping_1 = np.array([0.75, 0.8, 1.0])
    handler.daily_scores.clipping_2 = np.array([0.1, 0.2, 0.4])
    handler.daily_flags.inverter_clipped = np.array([False, False, True])
    handler.inverter_clipping = detected
    expected = ([0.75, 0.8, 1.0], [0.1, 0.2, 0.4])

    fig = handler.plot_clipping(figsize=(6, 4))
    try:
        assert tuple(fig.get_size_inches()) == (6, 4)
        for ax, scores in zip(fig.axes, expected, strict=True):
            assert len(ax.lines) == (2 if detected else 1)
            np.testing.assert_equal(ax.lines[0].get_ydata(), scores)
            if detected:
                np.testing.assert_equal(ax.lines[1].get_ydata(), scores[-1:])
                pd.testing.assert_index_equal(
                    pd.DatetimeIndex(ax.lines[1].get_xdata()), handler.day_index[-1:]
                )
        np.testing.assert_equal(handler.daily_scores.clipping_1, expected[0])
        np.testing.assert_equal(handler.daily_scores.clipping_2, expected[1])
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "configured, show_fit", [(False, True), (True, True), (True, False)]
)
def test_density_plot_uses_quality_thresholds(prepared_handler, configured, show_fit):
    handler = prepared_handler
    handler.daily_signals.density = np.array([0.65, 0.7, 0.75])
    fit = np.array([0.7, 0.75, 0.8])
    handler.daily_signals.seasonal_density_fit = fit
    thresholds = (0.4, 0.9) if configured else (0.6, 1.05)
    if configured:
        handler.daily_scores.density = np.array([0.65, 0.7, 0.75])
        handler.daily_scores.linearity = np.array([0.01, 0.02, 0.03])
        handler.get_daily_flags(
            density_lower_threshold=thresholds[0], density_upper_threshold=thresholds[1]
        )
    fig = handler.plot_density_signal(flag="good", show_fit=show_fit)
    try:
        lines = fig.axes[0].lines
        assert len(lines) == (5 if show_fit else 2)
        if show_fit:
            np.testing.assert_equal(lines[2].get_ydata(), fit)
            for line, threshold in zip(lines[3:], thresholds, strict=True):
                np.testing.assert_allclose(line.get_ydata(), threshold * fit)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("show_clusters", [False, True])
def test_handler_capacity_plot_converts_fitted_components_to_power(
    prepared_handler, show_clusters
):
    handler = prepared_handler
    analysis = CapacityChange()
    analysis.metric = np.log([10.0, 16.0, 24.0])
    analysis.s1 = np.log([10.0, 10.0, 20.0])
    analysis.s2 = np.log([1.0, 1.5, 1.2])
    analysis.s3 = np.log([2.0, 2.0, 1.0])
    analysis.labels = np.array([0, 0, 1])
    handler.capacity_analysis = analysis

    fig = handler.plot_capacity_change_analysis(show_clusters=show_clusters)
    try:
        assert len(fig.axes) == (2 if show_clusters else 1)
        lines = {line.get_label(): line for line in fig.axes[0].lines}
        np.testing.assert_allclose(lines["measured signal"].get_ydata(), [10, 24])
        pd.testing.assert_index_equal(
            pd.DatetimeIndex(lines["measured signal"].get_xdata()),
            handler.day_index[[0, 2]],
        )
        np.testing.assert_allclose(
            lines["capacity change detector"].get_ydata(), [10, 10, 20]
        )
        np.testing.assert_allclose(lines["signal model"].get_ydata(), [20, 30, 24])
        if show_clusters:
            np.testing.assert_equal(fig.axes[1].lines[0].get_ydata(), analysis.labels)
        assert handler.capacity_changes is True
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "years, expected_power",
    [
        ([2023], [10, 20, 30]),
        ([2024], [12, 24, 36]),
        ([2023, 2024], [11, 22, 33]),
    ],
)
def test_bundt_aggregates_by_calendar_date(monkeypatch, years, expected_power):
    daily = pd.Series(
        [10, 20, 30, 12, 999, 24, 36],
        index=pd.to_datetime(
            [
                "2023-02-28",
                "2023-03-01",
                "2023-12-31",
                "2024-02-28",
                "2024-02-29",
                "2024-03-01",
                "2024-12-31",
            ]
        ),
    )
    daily = daily[daily.index.year.isin(years)]
    raw = np.zeros((24, len(daily)))
    raw[7:17] = daily.to_numpy()
    handler = DataHandler(raw_data_matrix=raw)
    handler.power_units = "W"
    handler.day_index = daily.index
    handler.daytime_analysis = SimpleNamespace(
        sunrise_estimates=np.full(len(daily), 7),
        sunset_estimates=np.full(len(daily), 17),
    )
    monkeypatch.setattr(
        "solardatatools.data_handler.plot_bundt_cake", lambda data, **kwargs: data
    )

    plotted = handler.plot_bundt(units="W")

    expected = np.full((365, 101), np.nan)
    # February 28, March 1 and December 31, with a final overnight bin.
    expected[[58, 59, 364], :-1] = np.array(expected_power)[:, None]
    expected[[58, 59, 364], -1] = 0
    np.testing.assert_allclose(plotted, expected)


@pytest.mark.parametrize("missing", ["analysis", "sunrise", "sunset", "raw", "day"])
def test_bundt_requires_preprocessing(prepared_handler, monkeypatch, missing):
    handler = prepared_handler
    handler.daytime_analysis = SimpleNamespace(
        sunrise_estimates=np.full(3, 7), sunset_estimates=np.full(3, 17)
    )
    if missing == "analysis":
        handler = DataHandler(raw_data_matrix=handler.raw_data_matrix)
    elif missing == "raw":
        handler.raw_data_matrix = None
    elif missing == "day":
        handler.daytime_analysis.sunset_estimates = np.array([17, np.nan, 17])
    else:
        setattr(handler.daytime_analysis, f"{missing}_estimates", None)

    def unexpected_run(*args, **kwargs):
        pytest.fail("plot_bundt started the pipeline")

    monkeypatch.setattr(handler, "run_pipeline", unexpected_run)
    analysis = handler.daytime_analysis
    with pytest.raises(ValueError, match="run_pipeline"):
        handler.plot_bundt(units="W")
    assert handler.daytime_analysis is analysis
    assert not handler._ran_pipeline
    assert handler._stage_outcomes == {}


def test_bundt_needs_dates_only_for_aggregation(prepared_handler, monkeypatch):
    handler = prepared_handler
    handler.day_index = None
    handler.daytime_analysis = SimpleNamespace(
        sunrise_estimates=np.full(3, 7), sunset_estimates=np.full(3, 17)
    )
    monkeypatch.setattr(
        "solardatatools.data_handler.plot_bundt_cake", lambda data, **kwargs: data
    )
    with pytest.raises(ValueError, match="aggregate=False"):
        handler.plot_bundt()
    assert handler.plot_bundt(aggregate=False).shape == (365, 101)


def test_handler_bundt_renders_with_daylight_bounds(prepared_handler):
    handler = prepared_handler
    handler.daytime_analysis = SimpleNamespace(
        sunrise_estimates=np.full(3, 7), sunset_estimates=np.full(3, 17)
    )
    before = handler.raw_data_matrix.copy()
    fig = handler.plot_bundt(aggregate=False, figsize=(5, 4), units="W", cmap="viridis")
    try:
        ax = fig.axes[0]
        assert ax.name == "3d"
        assert ax.get_zlabel() == "W"
        assert ax.collections[0].get_cmap().name == "viridis"
        fig.canvas.draw()
        np.testing.assert_equal(handler.raw_data_matrix, before)
    finally:
        plt.close(fig)
