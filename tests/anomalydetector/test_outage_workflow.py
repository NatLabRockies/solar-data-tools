"""Exercise the public outage workflow on distinct fitting and prediction days."""

from copy import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from anomalydetector import MultiDataHandler, OutagePipeline, train_test_split
from anomalydetector.utils import common_days
from solardatatools import DataHandler


def prepare_sites():
    """Create two prepared quarter-hour records with 160 shared good days."""
    data = MultiDataHandler()
    rng = np.random.default_rng(43)
    for site, start, excluded in [("target", 0, 21), ("reference", 2, 104)]:
        dates = pd.date_range("2024-01-01", periods=166)[start : start + 164]
        values = np.zeros((96, len(dates)))
        # Dilation to 65 samples retains the 64 quarter-hours and an overnight bin.
        profile = 0.2 + np.sin(np.linspace(0, np.pi, 64))
        values[16:80] = profile[:, None] * rng.uniform(0.4, 1, (64, len(dates)))
        handler = DataHandler(raw_data_matrix=values)
        handler.day_index = dates
        handler.daily_flags.no_errors = dates.day_of_year != excluded
        handler.filled_data_matrix = values.copy()
        handler.daytime_analysis = SimpleNamespace(
            sunrise_estimates=np.full(len(dates), 4),
            sunset_estimates=np.full(len(dates), 20),
        )
        data.raw_handler[site] = handler

    data.keys = list(data.raw_handler)
    data.good_days = common_days(data.raw_handler)
    data.common_days = data.raw_handler["target"].day_index[data.good_days["target"]]
    data.align()
    return data


def projected_quantiles(spq, samples):
    """Evaluate the fitted coefficients directly at signed sample coordinates."""
    daily_count, annual_count = spq.num_harmonics
    day, year = spq.periods
    daily = [
        np.sin(k * np.pi * (samples % day) / day) for k in range(1, daily_count + 1)
    ]
    annual = []
    for k in range(1, annual_count + 1):
        phase = 2 * np.pi * k * samples / year
        annual.extend([np.cos(phase), np.sin(phase)])
    products = [a * d for a in annual for d in daily]
    basis = np.column_stack([np.ones(len(samples)), *annual, *daily, *products])
    return np.sort(basis @ spq.fit_parameters, axis=1)


@pytest.mark.parametrize("ensemble", [False, True], ids=["base", "ensemble"])
def test_two_predictions_on_distinct_days(ensemble):
    if ensemble:
        pytest.importorskip("xgboost")
    data = prepare_sites()
    # Hold out the earliest day so the first prediction spans the fitting origin.
    state = np.random.get_state()
    try:
        np.random.seed(0)
        fitting, remaining = train_test_split(data, train_size=0.75, shuffle=True)
        fitting.dilate(65)
        fitting.generate_failure("target")
    finally:
        np.random.set_state(state)
    first, second = train_test_split(remaining, train_size=0.6, shuffle=False)
    assert first.common_days[0] < fitting.common_days[0] < first.common_days[-1]
    assert len(fitting.common_days) == 120
    assert (
        fitting.common_days.append(remaining.common_days)
        .sort_values()
        .equals(data.common_days)
    )

    options = {} if ensemble else {"model_residuals": "logisticRegression"}
    model = OutagePipeline(
        data.keys,
        65,
        quantiles=np.array([0.1, 0.5, 0.9]),
        num_harmonics=[2, 1],
        lambda_range=[0.5, 2],
        num_split=2,
        **options,
    )
    scores = model.fit(fitting, client=object(), nlag=1, num_basis=2)
    assert all(np.isfinite(list(scores.values())))
    assert model.residuals_train.shape == (120, 62)
    assert model.start_train == fitting.common_days[0]
    for spq in model.spqs.values():
        np.testing.assert_array_equal(spq.periods, [65, 365.2425 * 65])

    # Prediction should work without the residual rows used for fitting.
    model.residuals_train = model.residuals_failure = None
    for part, count in [(first, 24), (second, 16)]:
        labels = model.predict(part)
        assert part.common_days.is_monotonic_increasing
        assert labels.shape == (count,)
        # Evaluate only the chosen timestamps, independently of gap expansion.
        offsets = (part.common_days - model.start_train).days.to_numpy() * 65
        samples = (offsets[:, None] + np.arange(65)).ravel()
        transformed = {}
        for site, handler in data.raw_handler.items():
            positions = handler.day_index.get_indexer(part.common_days)
            assert (positions >= 0).all()
            raw = handler.filled_data_matrix[16:81, positions]
            np.testing.assert_allclose(part.dil_mat[site], raw, atol=1e-10)
            spq = model.spqs[site]
            if samples[0] < 0:
                # Apply the existing interpolation and solar tails to independently
                # projected curves, bypassing spcqe's explicit-time indexing.
                reference = copy(spq)
                reference.fit_quantiles = projected_quantiles(spq, samples)
                reference.length = len(samples)
                z = reference.transform(raw.T.ravel())
            else:
                z = spq.transform(raw.T.ravel(), y=samples)
            z = z.reshape(count, 65)
            np.testing.assert_allclose(model.quantile_test[site].T, z, atol=1e-8)
            transformed[site] = np.nan_to_num(np.clip(z, -4, 4))

        # Intercept and three reference offsets, with degree zero and one.
        ref = transformed["reference"]
        features = np.stack(
            [np.ones((count, 62)), ref[:, :62], ref[:, 1:63], ref[:, 2:64]], axis=-1
        )
        x = 2 * np.arange(62) / 62 - 1
        beta = model.linear_coeff.reshape(4, 2)
        fitted = (features * (beta[:, 0] + x[:, None] * beta[:, 1])).sum(axis=-1)
        residuals = transformed["target"][:, 1:63] - fitted
        np.testing.assert_allclose(model.residuals_test, residuals, atol=1e-8)
        expected = model.residual_model.predict(model.preprocess.transform(residuals))
        np.testing.assert_array_equal(labels, expected)


def test_earlier_dates_keep_their_phase_across_batches():
    data = MultiDataHandler()
    data.common_days = pd.date_range("2024-03-01", periods=90)
    data.target = "site"
    rng = np.random.default_rng(12)
    signal = rng.uniform(0.2, 1, (13, 90))
    data.dil_mat = {"site": signal}
    data.failure_mat = signal / 2
    model = OutagePipeline(
        ["site"],
        13,
        model_residuals="SVM",
        quantiles=np.array([0.1, 0.5, 0.9]),
        num_harmonics=[3, 2],
    )
    model.fit_quantiles(data)
    spq = model.spqs["site"]
    np.testing.assert_array_equal(spq.periods, [13, 365.2425 * 13])
    basis = spq.basis.copy()
    coefficients = spq.fit_parameters.copy()
    origin = model.start_train

    # Use the same early day alone, with other early dates and with dates
    # on and beyond the fitting grid. Include a leap day and calendar gaps.
    for offsets in ([-4], [-4, -1], [-4, -1, 0, 25, 400], [0, 25, 400]):
        days = np.array(offsets)
        data.common_days = origin + pd.to_timedelta(days, unit="D")
        samples = (days[:, None] * 13 + np.arange(13)).ravel()
        curves = projected_quantiles(spq, samples).reshape(len(days), 13, 3)
        # Midpoints of adjacent knots map to midpoints of the normal scores.
        data.dil_mat = {"site": curves[:, :, 1:].mean(axis=2).T}
        data.failure_mat = curves[:, :, :2].mean(axis=2).T
        model.test_quantiles(data)
        np.testing.assert_allclose(
            model.quantile_test["site"], norm.ppf(0.9) / 2, atol=1e-9
        )
        np.testing.assert_allclose(
            model.quantile_failure_test, norm.ppf(0.1) / 2, atol=1e-9
        )
        model.predict_quantiles(data)
        np.testing.assert_allclose(
            model.quantile_test["site"], norm.ppf(0.9) / 2, atol=1e-9
        )
        assert model.start_train == origin
        assert model.spqs["site"] is spq
        np.testing.assert_array_equal(spq.basis, basis)
        np.testing.assert_array_equal(spq.fit_parameters, coefficients)


def test_outage_scores_use_fitted_reference_order():
    rng = np.random.default_rng(2468)

    def make_data(start, days):
        data = MultiDataHandler()
        data.common_days = pd.date_range(start, periods=days)
        profile = 0.2 + np.sin(np.linspace(0, np.pi, 25))[:, None]
        west = profile * rng.uniform(0.4, 1, (25, days))
        east = profile * rng.uniform(0.4, 1, (25, days))
        # Only the west reference tracks the target, so swapping sites matters.
        target = west * rng.uniform(0.97, 1.03, (25, days))
        data.dil_mat = {"target": target, "west": west, "east": east}
        data.target = "target"
        data.failure_mat = 0.5 * target
        return data

    fitting = make_data("2024-01-01", 120)
    held_out = make_data("2024-05-01", 40)
    model = OutagePipeline(
        ["target", "west", "east"],
        25,
        nlag=1,
        num_basis=2,
        quantiles=np.array([0.1, 0.5, 0.9]),
        num_harmonics=[2, 1],
        lambda_range=[0.5, 2],
        num_split=2,
        model_residuals="logisticRegression",
    )
    model.fit(fitting)
    scores = model.test(held_out)
    normal = model.residuals_test.copy()
    failure = model.residuals_failure_test.copy()

    held_out.dil_mat = {
        key: held_out.dil_mat[key] for key in ("target", "east", "west")
    }
    reordered_scores = model.test(held_out)
    np.testing.assert_allclose(model.residuals_test, normal)
    np.testing.assert_allclose(model.residuals_failure_test, failure)
    assert reordered_scores == scores
    model.predict(held_out)
    np.testing.assert_allclose(model.residuals_test, normal)
