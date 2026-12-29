"""Regression checks on the capacity-normalized input to the shade fit."""

from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
import pytest

from solardatatools import DataHandler
from solardatatools.algorithms import ShadeAnalysis


FIXTURES = Path(__file__).parents[1] / "fixtures" / "shade"


def _fit(source, case):
    # Freeze clear-day selection and resampling to isolate the decomposition.
    data = pd.read_csv(FIXTURES / source)
    grid = data.pivot(index="declination", columns="bin", values=case)
    handler = DataHandler()
    handler.capacity_estimate = 1.0
    analysis = ShadeAnalysis(handler)
    analysis.data_transformed = grid.sort_index(ascending=False)
    problem = analysis.make_osd_problem()
    problem.solve(solver=cp.CLARABEL)
    assert problem.status == cp.OPTIMAL
    clear = problem.var_dict["clear-sky"].value
    shade = problem.var_dict["shade"].value
    residual = problem.var_dict["residual"].value
    np.testing.assert_allclose(
        clear - shade + residual, analysis.data_transformed, atol=1e-6, rtol=0
    )
    return clear, shade


@pytest.fixture(scope="module")
def south_5min():
    return _fit("synthetic.csv", "south_5min")


def test_clear_sky_can_be_positive_at_both_daylight_endpoints(south_5min):
    # These retained samples already have production at both ends of the day.
    clear, _ = south_5min
    assert np.all(clear[:, [0, -1]] > 1e-4)


def test_unshaded_south_is_consistent_across_cadences(south_5min):
    clear, shade = south_5min
    loss_5min = shade.sum() / clear.sum()
    clear, shade = _fit("synthetic.csv", "south_15min")
    loss_15min = shade.sum() / clear.sum()
    assert 0 <= loss_5min < 0.03
    assert 0 <= loss_15min < 0.03
    assert abs(loss_5min - loss_15min) < 0.01


def test_unshaded_east_west():
    clear, shade = _fit("synthetic.csv", "east_west_5min")
    assert 0 <= shade.sum() / clear.sum() < 0.03


def test_morning_obstruction_increases_loss_before_midday(south_5min):
    clear_south, shade_south = south_5min
    south_loss = shade_south.sum() / clear_south.sum()
    clear, shade = _fit("synthetic.csv", "obstructed_5min")
    loss = shade.sum() / clear.sum()
    # The simulated obstruction removes 3.41% of AC energy in this window.
    assert loss == pytest.approx(0.0341, abs=0.02)
    assert loss > south_loss + 0.01
    assert shade[:, :128].sum() > 0.7 * shade.sum()


@pytest.mark.parametrize(
    "case, loss_range, midday_range",
    [
        ("classic", (0.17, 0.26), (0.20, 0.40)),
        ("minor", (0.02, 0.08), (0.00, 0.05)),
    ],
)
def test_measured_winter_profiles(case, loss_range, midday_range):
    # These ranges capture the fitted behavior. Physical shade losses are unknown.
    clear, shade = _fit("measured.csv", case)
    loss = shade.sum() / clear.sum()
    midday_loss = shade[:, 96:160].sum() / clear[:, 96:160].sum()
    assert loss_range[0] <= loss <= loss_range[1]
    assert midday_range[0] <= midday_loss <= midday_range[1]
