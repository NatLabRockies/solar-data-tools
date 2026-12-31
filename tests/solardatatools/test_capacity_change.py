import matplotlib.pyplot as plt
import numpy as np

from solardatatools.algorithms import CapacityChange


def test_capacity_reports_in_sample_error_and_keeps_structural_selection(monkeypatch):
    analysis = CapacityChange()
    metric = np.array([1.0] * 6 + [100, np.nan])
    keep = np.array([True] * 6 + [False, True])
    weights = np.logspace(-0.5, 2.5, 13)
    errors = np.array([10, 20, 99, 98, 30] + [100] * 8)
    calls = []

    def solve(metric, filter, weight, solver):
        np.testing.assert_array_equal(filter, [True] * 6 + [False, False])
        calls.append(weight)
        i = list(weights).index(weight)
        # Reject a small jump, five jumps, then insufficient fit improvement.
        capacity = np.zeros(8)
        capacity[1:] = 0.05 if i == 0 else 0.1
        if i == 1:
            capacity[2:6:2] = 0
        seasonal = 1 - capacity - errors[i] * np.array([1, -1] * 4)
        return capacity, seasonal, np.zeros(8)

    monkeypatch.setattr(analysis, "solve_sd", solve)
    analysis.run(None, metric=metric, filter=keep)
    np.testing.assert_allclose(analysis.train_error, errors)
    assert analysis.holdout_error is None
    assert analysis.best_ix == 3
    assert analysis.best_weight == weights[3]
    np.testing.assert_array_equal(calls, np.r_[weights, weights[3]])

    fig = analysis.plot_weight_optimization()
    try:
        assert "in-sample" in fig.axes[0].get_ylabel()
        np.testing.assert_allclose(
            fig.axes[0].lines[0].get_ydata(), errors / errors.max()
        )
    finally:
        plt.close(fig)

    analysis.run(None, metric=metric, filter=keep, weight=weights[2])
    assert analysis.train_error is None
    assert analysis.holdout_error is None


def test_capacity_weight_screen_needs_no_split(monkeypatch):
    analysis = CapacityChange()

    def solve(metric, filter, weight, solver):
        return np.zeros(1), np.zeros(1), np.zeros(1)

    monkeypatch.setattr(analysis, "solve_sd", solve)
    holdout, train, best, counts, jumps = analysis.optimize_weight(
        np.array([0.5]), np.array([True]), np.array([1.0, 2.0])
    )
    assert holdout is None
    np.testing.assert_array_equal(train, [0.5, 0.5])
    np.testing.assert_array_equal(counts, [0, 0])
    np.testing.assert_array_equal(jumps, [0, 0])
    assert best == 1
