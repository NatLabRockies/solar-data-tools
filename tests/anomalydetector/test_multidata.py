from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from anomalydetector import MultiDataHandler, train_test_split
from anomalydetector.utils import common_days, full_signal, reconstruct_signal
from solardatatools import DataHandler


def aligned_data():
    """Two prepared records with a different missing day inside each date range."""
    data = MultiDataHandler()
    for site, first, n, excluded in [("a", 1, 15, 5), ("b", 3, 14, 7)]:
        dates = pd.date_range(f"2024-03-{first:02}", periods=n)
        values = np.zeros((24, n))
        # Each daylight sample encodes the site, date and hour.
        offset = 10000 if site == "a" else 20000
        values[6:18] = offset + 100 * dates.day.to_numpy() + np.arange(6, 18)[:, None]
        handler = DataHandler(raw_data_matrix=values)
        handler.day_index = dates
        handler.daily_flags.no_errors = dates.day != excluded
        handler.filled_data_matrix = values.copy()
        handler.daytime_analysis = SimpleNamespace(
            sunrise_estimates=np.full(n, 6), sunset_estimates=np.full(n, 18)
        )
        data.raw_handler[site] = handler
    data.keys = list(data.raw_handler)
    data.good_days = common_days(data.raw_handler)
    data.common_days = data.raw_handler["a"].day_index[data.good_days["a"]]
    data.align()
    return data


@pytest.mark.parametrize("shuffle", [False, True])
def test_split_before_and_after_dilation(monkeypatch, shuffle):
    data = aligned_data()
    days = pd.date_range("2024-03-03", "2024-03-15").delete([2, 4])
    assert data.common_days.equals(days)
    masks = {site: mask.copy() for site, mask in data.good_days.items()}
    filled = {site: mat.copy() for site, mat in data.filled_mat.items()}

    order = np.array([4, 9, 2, 10, 6, 1, 7, 8, 3, 0, 5])
    monkeypatch.setattr(np.random, "permutation", lambda n: order.copy())
    membership = order if shuffle else np.arange(len(days))
    before = train_test_split(data, train_size=0.6, shuffle=shuffle)
    assert data.dil_mat is None
    data.dilate(13)
    dilated = {site: mat.copy() for site, mat in data.dil_mat.items()}
    data.target = "a"
    losses = np.broadcast_to(days.day.to_numpy() / 100, (13, len(days))).copy()
    failure = dilated["a"] * (1 - losses)
    data.random_mat, data.failure_mat = losses.copy(), failure.copy()
    after = train_test_split(data, test_size=0.4, shuffle=shuffle)

    for early, late, chosen in zip(before, after, [membership[:6], membership[6:]]):
        columns = np.sort(chosen)
        selected = days[columns]
        assert early.dil_mat is None
        early.dilate(13)
        assert late.target == "a"
        np.testing.assert_array_equal(late.random_mat, losses[:, columns])
        np.testing.assert_array_equal(late.failure_mat, failure[:, columns])
        for part in (early, late):
            assert part.common_days.equals(selected)
            for site, handler in data.raw_handler.items():
                mask = part.good_days[site]
                assert mask.dtype == bool and mask.shape == handler.day_index.shape
                assert handler.day_index[mask].equals(selected)
                np.testing.assert_array_equal(
                    part.filled_mat[site], filled[site][:, columns]
                )
                # With hourly daylight bins the thirteenth sample is overnight.
                expected = filled[site][6:19, columns]
                np.testing.assert_allclose(part.dil_mat[site], expected)
                assert not np.shares_memory(mask, data.good_days[site])
                assert not np.shares_memory(
                    part.filled_mat[site], data.filled_mat[site]
                )
                assert not np.shares_memory(part.dil_mat[site], data.dil_mat[site])

                signal, start = full_signal(
                    part.common_days, days[5], part.dil_mat[site], 13
                )
                assert start == (selected[0] - days[5]).days * 13
                calendar = pd.date_range(selected[0], selected[-1])
                expanded = np.full((len(calendar), 13), np.nan)
                expanded[calendar.get_indexer(selected)] = expected.T
                np.testing.assert_allclose(signal, expanded.ravel())
                np.testing.assert_allclose(
                    reconstruct_signal(signal, selected, 13), expected
                )

    assert data.common_days.equals(days)
    for site in data.keys:
        np.testing.assert_array_equal(data.good_days[site], masks[site])
        np.testing.assert_array_equal(data.filled_mat[site], filled[site])
        np.testing.assert_array_equal(data.dil_mat[site], dilated[site])
    np.testing.assert_array_equal(data.random_mat, losses)
    np.testing.assert_array_equal(data.failure_mat, failure)


def test_split_rejects_mismatched_raw_dates():
    data = aligned_data()
    data.raw_handler["b"].day_index = data.raw_handler["b"].day_index[::-1]
    with pytest.raises(ValueError, match="Day index for b"):
        train_test_split(data, train_size=0.6, shuffle=False)
