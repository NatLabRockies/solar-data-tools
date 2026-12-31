from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from solardatatools import DataHandler
from solardatatools.algorithms.clear_sky_detection import ClearSkyDetection


def _handler_with_quantiles(signal, reference, daytime):
    handler = DataHandler(raw_data_matrix=signal.reshape(daytime.shape, order="F"))
    handler.boolean_masks.daytime = daytime
    handler.quantile_object = SimpleNamespace(
        quantile_levels=[0.9],
        quantiles_original={0.9: reference},
        sig_original=signal,
    )
    return handler


def _classify(signal, daytime, switch_costs=(4, 0.1)):
    signal = np.asarray(signal, dtype=float)
    handler = _handler_with_quantiles(signal, np.ones_like(signal), daytime)
    handler.detect_clear_sky(
        stickiness_low=switch_costs[0],
        stickiness_high=switch_costs[1],
        loss_correction=False,
        state_cost="binary",
    )
    clear = handler.clearsky_sig
    np.testing.assert_array_equal(handler.clearsky_object.get_clearsky_sig(), clear)
    np.testing.assert_array_equal(
        handler.boolean_masks.clear_times, clear.reshape(daytime.shape, order="F")
    )
    assert handler.boolean_masks.clear_times.dtype == bool
    return clear


def _exhaustive_path(signal, switch_costs):
    def cost_and_tie_break(path):
        # With unit quantiles, binary observations pay one for a mismatched state.
        emission_cost = sum(state != value for state, value in zip(path, signal))
        transition_cost = sum(
            switch_costs[before]
            for before, after in zip(path, path[1:])
            if before != after
        )
        # Compare the terminal state first, then successive predecessors.
        return emission_cost + transition_cost, path[::-1]

    return min(product((0, 1), repeat=len(signal)), key=cost_and_tie_break)


@pytest.mark.parametrize("length", range(1, 5))
@pytest.mark.parametrize("switch_costs", [(4, 0.1), (0.25, 1.5), (1.5, 0.25), (1, 1)])
def test_clear_sky_matches_exhaustive_paths(length, switch_costs):
    daytime = np.ones((length, 1), dtype=bool)
    for signal in product((0, 1), repeat=length):
        np.testing.assert_array_equal(
            _classify(signal, daytime, switch_costs),
            _exhaustive_path(signal, switch_costs),
            err_msg=f"signal={signal}, switch_costs={switch_costs}",
        )


def test_clear_sky_classifies_daylight_segments_independently():
    # The first segment spans a column boundary, and the second is one sample.
    daytime = np.array([[False, True], [True, False], [True, True], [True, False]])
    switch_costs = (4, 0.1)
    for first_segment in [(0, 1, 1, 1), (0, 0, 0, 0)]:
        signal = (1, *first_segment, 1, 1, 1)
        first_path = _exhaustive_path(first_segment, switch_costs)
        second_path = _exhaustive_path((1,), switch_costs)
        np.testing.assert_array_equal(
            _classify(signal, daytime, switch_costs),
            (0, *first_path, 0, *second_path, 0),
        )


def test_clear_sky_all_night_with_supplied_quantiles():
    daytime = np.zeros((2, 2), dtype=bool)
    np.testing.assert_array_equal(_classify((1, 1, 1, 1), daytime), (0, 0, 0, 0))


@pytest.mark.parametrize(
    "daytime_mask",
    [
        pytest.param(["False", "False", "False"], id="strings"),
        pytest.param(
            np.ma.array([True, False, True], mask=[False, True, False]), id="masked"
        ),
    ],
)
def test_clear_sky_rejects_ambiguous_daylight_mask(daytime_mask):
    with pytest.raises(ValueError, match="one unmasked Boolean per signal sample"):
        ClearSkyDetection(np.ones(3), np.ones(3), daytime_mask=daytime_mask)


def test_graded_cost_crossovers_and_binary_fallback():
    reference = np.array([1, 1, 1, 1, 1, 1, 0, 0], dtype=float)
    power = np.array([0.70, 0.85, 1.0, 1.10, 1.20, np.nan, 1.0, 0.0])
    detector = ClearSkyDetection(power, reference)
    np.testing.assert_allclose(
        detector.compute_hinge_losses(power, reference),
        [[0, 0.5, 1, 0.5, 0, 1, 0, 0], [1, 0.5, 0, 0.5, 1, 1, 1, 0]],
        rtol=0,
        atol=1e-14,
    )


@pytest.mark.parametrize(
    "dtype,level", [(np.float32, 100), (np.float32, 0.3), (np.float64, 0.3)]
)
@pytest.mark.parametrize("crossover,expected", [(0.85, [0, 0, 1]), (1.10, [1, 0, 0])])
def test_graded_crossover_tie_and_neighboring_samples(
    dtype, level, crossover, expected
):
    reference = np.full(3, level, dtype=dtype)
    equal = dtype(crossover * float(reference[0]))
    power = np.array(
        [
            np.nextafter(equal, dtype(-np.inf)),
            equal,
            np.nextafter(equal, dtype(np.inf)),
        ],
        dtype=dtype,
    )
    handler = _handler_with_quantiles(power, reference, np.ones((3, 1), dtype=bool))
    handler.detect_clear_sky(loss_correction=False, stickiness_low=0, stickiness_high=0)
    losses = handler.clearsky_object.compute_hinge_losses(power, reference)
    np.testing.assert_array_equal(losses[:, 1], [0.5, 0.5])
    np.testing.assert_array_equal(handler.clearsky_sig, expected)


@pytest.mark.parametrize("lower,upper", [(1, 1.10), (0.85, 1), (0.85, np.inf)])
def test_graded_cost_requires_finite_crossovers_straddling_reference(lower, upper):
    with pytest.raises(
        ValueError, match="Graded thresholds must be finite and straddle 1"
    ):
        ClearSkyDetection([1], [1], threshold_low=lower, threshold_high=upper)


def test_graded_clear_sky_on_anonymized_power():
    # Three days of normalized measured power with a supplied fitted reference.
    fixture = Path(__file__).parents[1] / "fixtures" / "clear_sky_detection"
    data = np.genfromtxt(fixture / "pv_power_reference.csv", delimiter=",", names=True)
    daytime = data["daylight"].astype(bool).reshape((288, -1), order="F")
    expected = data["expected_clear"].astype(int)
    handler = _handler_with_quantiles(data["power"], data["reference"], daytime)
    handler.detect_clear_sky(loss_correction=False)
    np.testing.assert_array_equal(handler.clearsky_sig, expected)
    np.testing.assert_array_equal(
        handler.boolean_masks.clear_times, expected.reshape(daytime.shape, order="F")
    )

    # Isolate the change in the emission costs at the same thresholds and transitions.
    handler.detect_clear_sky(
        loss_correction=False,
        threshold_low=0.85,
        threshold_high=1.10,
        stickiness_low=2.0,
        stickiness_high=0.5,
        state_cost="binary",
    )
    assert np.count_nonzero(handler.clearsky_sig != expected) == 15
