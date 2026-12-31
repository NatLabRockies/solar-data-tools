import numpy as np
import pandas as pd

from solardatatools.algorithms import SunriseSunset


def test_solar_noon_rmse_uses_daily_midpoints():
    analysis = SunriseSunset()
    analysis.true_times = pd.DataFrame(
        {"sunrise times": [6, 7], "sunset times": [18, 17]}
    )
    analysis.sunrise_measurements = np.array([5, 8])
    analysis.sunset_measurements = np.array([17, 18])
    analysis.sunrise_estimates = np.array([6, 7])
    analysis.sunset_estimates = np.array([17, 18])

    errors = analysis.calculate_errors()

    # Opposite noon errors cancel in the mean, but contribute equally to RMSE.
    assert errors.loc["solar_noon", "measured"] == 1
    assert errors.loc["solar_noon", "estimated"] == 0.5


def test_solar_noon_requires_both_events_on_the_same_day():
    analysis = SunriseSunset()
    analysis.true_times = pd.DataFrame(
        {"sunrise times": [6, 6, np.nan, 6], "sunset times": [18, 18, 18, np.nan]}
    )
    analysis.sunrise_measurements = np.array([5, np.nan, 7, 7])
    analysis.sunset_measurements = np.array([17, 15, 17, 17])
    analysis.sunrise_estimates = np.array([6, np.nan, 6, 6])
    analysis.sunset_estimates = np.array([np.nan, 18, 18, 18])

    errors = analysis.calculate_errors()

    assert errors.loc["solar_noon", "measured"] == 1
    assert np.isnan(errors.loc["solar_noon", "estimated"])
    # Individual events still count even when the other event is missing.
    assert errors.loc["sunset", "measured"] == np.sqrt(11 / 3)
