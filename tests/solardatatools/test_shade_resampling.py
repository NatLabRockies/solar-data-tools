"""Reconstruction of fitted daylight components on the original clock."""

import numpy as np
import pytest

from solardatatools import DataHandler
from solardatatools.algorithms.shade import (
    ShadeAnalysis,
    batch_process,
    undo_batch_process,
)


def test_midpoint_cuts_on_noncontiguous_daylight_slots():
    # Four source cells span [-0.5, 3.5]. The native samples at 0, 1.5
    # and 3 put the interior cuts at 0.75 and 2.25.
    daylight = np.zeros((7, 4), dtype=bool)
    daylight[[1, 3, 4]] = True
    expected = np.zeros((7, 4))
    expected[[1, 3, 4]] = [
        [1, 0.25, 0, 0],
        [0, 0.75, 0.75, 0],
        [0, 0, 0.25, 1],
    ]
    # A unit impulse in each column gives the complete reconstruction matrix.
    np.testing.assert_allclose(undo_batch_process(np.eye(4), daylight), expected)


def test_upsampling_uses_equal_width_overlap():
    # Three equal intervals across two unit cells split the middle interval.
    daylight = np.ones((3, 2), dtype=bool)
    expected = np.array([[2, 0], [1, 1], [0, 2]]) / 3
    np.testing.assert_allclose(undo_batch_process(np.eye(2), daylight), expected)


@pytest.mark.parametrize("seconds", [60, 10, 1])
def test_high_frequency_round_trip_preserves_flat_power_and_low_light(seconds):
    n = 12 * 3600 // seconds
    smooth = 0.015 + 0.985 * np.sin(np.linspace(0, np.pi, n))
    profiles = np.column_stack([smooth, np.ones(n)])
    handler = DataHandler()
    handler.capacity_estimate = 1.0
    mask = handler.boolean_masks.daytime = np.ones_like(profiles, dtype=bool)
    analysis = ShadeAnalysis(handler)
    transformed = batch_process(profiles, mask)
    analysis.clear_sky_estimate = undo_batch_process(transformed, mask)
    analysis.shade_estimate = undo_batch_process(0.3 * transformed, mask)
    np.testing.assert_allclose(analysis.clear_sky_estimate[:, 1], 1)
    # The forward sum normalization slightly changes the endpoint amplitudes.
    np.testing.assert_allclose(
        analysis.clear_sky_estimate[[0, -1], 0], 0.015, rtol=0.01
    )
    flags = analysis._shade_annotations(0.25)
    assert flags.mask[[0, -1], 0].all()
    assert flags[n // 2, 0]


@pytest.mark.parametrize(
    "mask",
    [np.array([0, np.nan, 1]), np.ma.array([False, True, True], mask=[0, 1, 0])],
    ids=["nan", "masked"],
)
def test_rejects_missing_daylight_slots(mask):
    with pytest.raises(ValueError, match="[Dd]aylight mask"):
        undo_batch_process(np.array([[2.0], [4.0]]), mask[:, None])


def test_zero_and_cancelling_profiles():
    residual = np.array([1.0, -1.0, -1.0, 1.0])
    delta = 1e-10
    profiles = np.column_stack([np.zeros(4), residual, residual + delta])
    result = undo_batch_process(profiles, np.ones((3, 3), dtype=bool))
    expected = np.array([0.75, -1.5, 0.75])
    np.testing.assert_array_equal(result[:, 0], 0)
    np.testing.assert_allclose(result[:, 1], expected)
    np.testing.assert_allclose(
        result[:, 2], expected + delta * np.array([1.25, 1.5, 1.25]), rtol=0, atol=1e-14
    )


def test_equal_grids_preserve_every_sample():
    profile = np.arange(256, dtype=float)[:, None]
    daylight = np.ones_like(profile, dtype=bool)
    np.testing.assert_array_equal(undo_batch_process(profile, daylight), profile)


def test_empty_and_single_sample_days():
    mask = np.zeros((3, 4), dtype=bool)
    mask[1, -1] = True
    data = np.array([[0, 1, 1, 1], [0, 1, -1, 2]])
    mapped = undo_batch_process(data, mask, scale=0.5)
    np.testing.assert_array_equal(mapped[:, 0], 0)
    assert np.isnan(mapped[:, 1:3]).all()
    np.testing.assert_array_equal(mapped[:, -1], [0, 3, 0])
    np.testing.assert_allclose(
        undo_batch_process(np.array([[6]]), np.ones((3, 1), dtype=bool)), 2
    )


def test_fraction_divides_after_mapping_and_includes_cutoff():
    handler = DataHandler()
    handler.capacity_estimate = 5.0
    mask = handler.boolean_masks.daytime = np.ones((3, 1), dtype=bool)
    analysis = ShadeAnalysis(handler)
    analysis.clear_sky_estimate = undo_batch_process(np.array([[4, 1, 3, 4]]).T, mask)
    analysis.shade_estimate = undo_batch_process(np.array([[0, 1, 0, 0]]).T, mask)
    # Middle slot receives 3/4 of each inner cell. Its power ratio is
    # 0.75 / 3 = 0.25, while averaging the two source ratios gives 0.5.
    np.testing.assert_allclose(analysis.shade_fraction[:, 0], [1 / 17, 0.25, 0])
    np.testing.assert_array_equal(analysis._shade_annotations(0.25)[:, 0], [0, 1, 0])
    assert not analysis._shade_annotations(0.3).any()


@pytest.mark.parametrize("capacity", [5, 5000])
def test_proportional_shade_on_different_grids_and_power_units(capacity):
    handler = DataHandler()
    handler.capacity_estimate = capacity
    mask = handler.boolean_masks.daytime = np.arange(144)[:, None] < [144, 40]
    analysis = ShadeAnalysis(handler)
    clear = np.linspace(0.1, 0.5, 256)[:, None] * [capacity, capacity / 4]
    analysis.clear_sky_estimate = undo_batch_process(clear, mask)
    analysis.shade_estimate = undo_batch_process(0.2 * clear, mask)
    np.testing.assert_allclose(analysis.shade_fraction[mask], 0.2)
    flags = analysis._shade_annotations(0.25)
    np.testing.assert_array_equal(flags.mask, ~mask)
    assert not flags.any()

    analysis.clear_sky_estimate[:4, 0] = [0.019 * capacity, 0.02 * capacity, np.nan, 1]
    analysis.shade_estimate[:4, 0] = [0, 0, 0, np.nan]
    np.testing.assert_array_equal(
        analysis._shade_annotations(0.25).mask[:4, 0], [True, False, True, True]
    )


@pytest.mark.parametrize("minutes", [1, 5, 15])
def test_component_balance_and_energy_across_day_lengths(minutes):
    # Two days have equal daylight duration but different clock positions.
    clock = np.arange(0, 1440, minutes)[:, None]
    daylight = (clock >= [360, 420, 345]) & (clock < [1080, 1020, 1065])
    rng = np.random.default_rng(42)
    clear = rng.uniform(0.1, 1, size=(256, 3))
    shade = clear * rng.uniform(0, 0.5, size=clear.shape)
    residual = rng.normal(0, 0.1, size=clear.shape)
    mapped = []
    for component in (clear, shade, residual):
        result = undo_batch_process(component, daylight)
        np.testing.assert_array_equal(result[~daylight], 0)
        # SDT preserves the native sample sum in the transformed grid.
        expected_kwh = component.sum(axis=0) * minutes / 60
        daily_kwh = result.sum(axis=0) * minutes / 60
        np.testing.assert_allclose(daily_kwh, expected_kwh, atol=1e-11, rtol=0)
        assert daily_kwh.sum() == pytest.approx(expected_kwh.sum(), abs=1e-11)
        mapped.append(result)
    c, s, e = mapped
    assert np.all(c >= s) and np.all(s >= 0)
    direct = undo_batch_process(clear - shade + residual, daylight)
    np.testing.assert_allclose(c - s + e, direct, atol=1e-12, rtol=0)
