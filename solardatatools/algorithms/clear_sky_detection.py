"""
Clear Sky Detection Module
Author: Mehmet Giray Ogut
Date: June 11, 2025
This module contains functions to detect clear sky periods
by applying a dynamic programming approach
on the input data (cake) and estimated 98th percentile (Q98).
"""

import numpy as np


_STATE_COST_DEFAULTS = {
    "graded": (0.85, 1.10, 2.0, 0.5),
    "binary": (0.75, 1.20, 4.0, 0.1),
}


class ClearSkyDetection:
    def __init__(
        self,
        sig,
        quantile_estimate,
        threshold_low=None,
        threshold_high=None,
        stickiness_low=None,
        stickiness_high=None,
        daytime_mask=None,
        *,
        state_cost="graded",
    ):
        """
        A class for detecting clear sky periods in measured PV power data. This class requires the user
        to provide a signal to be labeled, a time-series quantile estimate of that signal, and a number
        of parameters that control the dynamic programming algorithm.

        The graded clear cost increases linearly with relative deviation on
        either side of the fitted quantile. It equals 0 at the reference and
        0.5 at each threshold. The non-clear cost is the positive part of one
        minus the clear cost. Nonfinite observations or references and
        nonpositive references use binary costs. In binary mode, a sample
        inside the band favors clear and a sample outside favors non-clear.
        Both costs are zero at the thresholds.

        :param sig: the measured PV power signal to be labeled
        :type sig: 1D numpy.array object
        :param quantile_estimate: the estimated "clear sky" quantile, typically the 0.9 level
        :type quantile_estimate: 1D numpy.array object of same length as sig
        :param threshold_low: lower bound of the clear-preference ratio band.
            Defaults to 0.85 for graded costs and 0.75 for binary costs.
        :param threshold_high: upper bound of the clear-preference ratio band.
            Defaults to 1.10 for graded costs and 1.20 for binary costs.
        :param stickiness_low: transition cost from non-clear to clear.
            Defaults to 2.0 for graded costs and 4.0 for binary costs.
        :param stickiness_high: transition cost from clear to non-clear.
            Defaults to 0.5 for graded costs and 0.1 for binary costs.
        :param daytime_mask: one unmasked Boolean per sample, with True for
            daylight. Classify each contiguous daylight segment independently
            and assign state 0 at night. If omitted, classify the entire signal
            as one segment.
        :type daytime_mask: 1D array-like of bool, optional
        :param state_cost: either ``"graded"`` (default) or ``"binary"``.
        """
        assert len(sig) == len(quantile_estimate), (
            "signal and quantile estimate must have the same length!"
        )
        if state_cost not in _STATE_COST_DEFAULTS:
            raise ValueError('state_cost must be "graded" or "binary".')
        self.state_cost = state_cost
        lower, upper, enter_clear, leave_clear = _STATE_COST_DEFAULTS[state_cost]
        self.stickiness_low = enter_clear if stickiness_low is None else stickiness_low
        self.stickiness_high = (
            leave_clear if stickiness_high is None else stickiness_high
        )
        self.sig = np.atleast_1d(sig)
        self.T = self.sig.shape[0]
        self.Q98 = np.atleast_1d(quantile_estimate)
        self.threshold_low = lower if threshold_low is None else threshold_low
        self.threshold_high = upper if threshold_high is None else threshold_high
        if state_cost == "graded" and not (
            np.isfinite([self.threshold_low, self.threshold_high]).all()
            and self.threshold_low < 1 < self.threshold_high
        ):
            raise ValueError("Graded thresholds must be finite and straddle 1.")
        if daytime_mask is None:
            self.daytime_mask = np.ones(self.T, dtype=bool)
        else:
            mask = np.asanyarray(daytime_mask)
            if mask.shape != (self.T,) or mask.dtype != bool or np.ma.is_masked(mask):
                raise ValueError(
                    "daytime_mask must contain one unmasked Boolean per signal sample."
                )
            self.daytime_mask = np.asarray(mask)
        self.run()

    def hinge0(self, val, q98):
        """Return the binary non-clear cost for one sample."""
        return (
            0.0
            if (val <= q98 * self.threshold_low or val >= q98 * self.threshold_high)
            else 1.0
        )

    def hinge1(self, val, q98):
        """Return the binary clear cost for one sample."""
        return (
            0.0
            if (val >= q98 * self.threshold_low and val <= q98 * self.threshold_high)
            else 1.0
        )

    def compute_hinge_losses(self, values, q98_row):
        """Return the configured non-clear and clear costs, in that order."""
        if self.state_cost == "binary":
            return self._binary_costs(values, q98_row)

        values = np.asanyarray(values)
        q98_row = np.asanyarray(q98_row)
        valid = np.ma.filled(
            np.isfinite(values) & np.isfinite(q98_row) & (q98_row > 0), False
        )
        input_dtype = np.result_type(values.dtype, q98_row.dtype)
        dtype = np.promote_types(input_dtype, np.float64)
        losses = np.empty((2, len(values)), dtype=dtype)
        losses[:, ~valid] = self._binary_costs(values[~valid], q98_row[~valid])
        power = values[valid].astype(dtype, copy=False)
        reference = q98_row[valid].astype(dtype, copy=False)
        lower = dtype.type(self.threshold_low)
        upper = dtype.type(self.threshold_high)
        deviation = (power - reference) / reference
        clear_cost = 0.5 * (
            np.maximum(0, -deviation) / (1 - lower)
            + np.maximum(0, deviation) / (upper - 1)
        )
        # Round crossover powers to the inputs' floating precision for equality.
        crossover_dtype = input_dtype if input_dtype.kind == "f" else dtype
        lower_power = (lower * reference).astype(crossover_dtype, copy=False)
        upper_power = (upper * reference).astype(crossover_dtype, copy=False)
        at_crossover = (power == lower_power) | (power == upper_power)
        clear_cost[at_crossover] = 0.5
        losses[0, valid] = np.maximum(0, 1 - clear_cost)
        losses[1, valid] = clear_cost
        return losses

    def _binary_costs(self, values, q98_row):
        losses = np.zeros((2, len(values)))
        for j in range(len(values)):
            val = values[j]
            q98 = q98_row[j]
            losses[0, j] = self.hinge0(val, q98)
            losses[1, j] = self.hinge1(val, q98)
        return losses

    def find_optimal_path(self, L):
        """Find the minimum-cost path for one segment, favoring state 0 in ties."""
        length = L.shape[1]
        path = np.empty(length, dtype=int)
        if length == 0:
            return path

        predecessors = np.empty((2, length), dtype=int)
        cost_non_clear, cost_clear = L[:, 0]
        for t in range(1, length):
            switch_to_non_clear = cost_clear + self.stickiness_high
            switch_to_clear = cost_non_clear + self.stickiness_low
            # Select predecessor 1 only when its cost is strictly lower.
            predecessors[0, t] = cost_non_clear > switch_to_non_clear
            predecessors[1, t] = switch_to_clear > cost_clear
            cost_non_clear = L[0, t] + min(cost_non_clear, switch_to_non_clear)
            cost_clear = L[1, t] + min(switch_to_clear, cost_clear)

        path[-1] = cost_non_clear > cost_clear
        for t in range(length - 1, 0, -1):
            path[t - 1] = predecessors[path[t], t]
        return path

    def run(self):
        self.clearsky_sig = np.zeros(self.T, dtype=int)
        edges = np.flatnonzero(np.diff(self.daytime_mask, prepend=False, append=False))
        for start, stop in zip(edges[::2], edges[1::2]):
            segment = slice(start, stop)
            losses = self.compute_hinge_losses(self.sig[segment], self.Q98[segment])
            self.clearsky_sig[segment] = self.find_optimal_path(losses)
        return self.clearsky_sig

    def get_clearsky_sig(self):
        return self.clearsky_sig
