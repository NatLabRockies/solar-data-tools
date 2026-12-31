"""Capacity Change Algorithm Module

This module the algorithm for detecting capacity changes in an unlabeled PV
power production data sets. The algorithm works as follows:

    - Run daily quantile statistic on cleaned data
    - Fit a signal demixing model, assuming a seasonal component and a piecewise
      constant component
    - Polish the L1 heuristic used to estimate piecewise constant component
      using iterative reweighting
    - Assign daily cluster labels by rounding



"""

import numpy as np
from solardatatools.signal_decompositions import l1_pwc_smoothper_trend
import matplotlib.pyplot as plt


class CapacityChange:
    """Detect capacity changes from a piecewise constant component.

    With automatic weight selection, ``train_error`` contains the in-sample
    mean absolute residual for each candidate weight. A fixed weight skips
    the sweep and leaves ``train_error`` unset. No observations are held out,
    so ``holdout_error`` and ``test_error`` are None.
    """

    def __init__(self):
        self.metric = None
        self.s1 = None
        self.s2 = None
        self.s3 = None
        self.labels = None
        self.best_weight = None
        self.best_ix = None
        self.weight_vals = None
        self.train_error = None
        self.holdout_error = None
        self.test_error = None
        self.jmp_counts = None
        self.min_jumps = None

    def run(
        self,
        data,
        metric=None,
        weight=None,
        filter=None,
        quantile=1.00,
        solver=None,
    ):
        if metric is None:
            metric = np.nanquantile(data, q=quantile, axis=0)
            metric_temp = np.ones_like(metric) * np.nan
            slct = np.logical_and(~np.isnan(metric), metric > 0)
            metric_temp[slct] = np.log(metric[slct])
            metric = metric_temp
        if filter is None:
            filter = ~np.isnan(metric)
        else:
            filter = np.logical_and(filter, ~np.isnan(metric))
        if weight is None:
            weights = np.logspace(-0.5, 2.5, 13)
            _, train_error, best_ix, jmp_counts, min_jumps = self.optimize_weight(
                metric, filter, weights, solver=solver
            )
            tuned_weight = weights[best_ix]
            s1, s2, s3 = self.solve_sd(metric, filter, tuned_weight, solver=solver)

        else:
            tuned_weight = weight
            best_ix = None
            train_error = None
            weights = None
            jmp_counts = None
            min_jumps = None
            s1, s2, s3 = self.solve_sd(metric, filter, weight, solver=solver)

        # Get capacity assignments (label each day)
        # rounding buckets aligned to first value of component, bin widths of 0.05
        rounded_s1 = custom_round(s1 - s1[0]) + s1[0]
        set_labels = list(set(rounded_s1))
        capacity_assignments = [set_labels.index(i) for i in rounded_s1]

        self.metric = metric
        self.s1 = s1  # pwc
        self.s2 = s2  # seasonal
        self.s3 = s3  # linear
        self.labels = capacity_assignments
        self.best_weight = tuned_weight
        self.best_ix = best_ix
        self.weight_vals = weights
        self.holdout_error = None
        self.train_error = train_error
        self.jmp_counts = jmp_counts
        self.min_jumps = min_jumps

    def solve_sd(
        self, metric, filter, weight, w3=1, w4=1e1, solver=None, verbose=False
    ):
        s1, s2, s3 = l1_pwc_smoothper_trend(
            metric,
            use_ixs=filter,
            w2=weight,
            w3=w3,
            w4=w4,
            solver=solver,
            verbose=verbose,
        )
        return s1, s2, s3

    def optimize_weight(self, metric, filter, weights, solver=None):
        """Screen weights by in-sample fit, jump count and minimum jump size.

        Return the legacy five-tuple of holdout error (always None), in-sample
        mean absolute error, selected index, jump counts and minimum jumps.
        """
        fit_mask = np.zeros(len(metric), dtype=bool)
        fit_mask[filter] = True
        train_error = np.zeros(len(weights))
        jmp_counts = np.zeros_like(weights)
        min_jumps = np.zeros_like(weights)
        # iterate over possible values of weight parameter
        for i, v in enumerate(weights):
            s1, s2, s3 = self.solve_sd(
                metric=metric, filter=fit_mask, weight=v, solver=solver
            )
            train_error[i] = np.mean(np.abs((metric - s1 - s2 - s3)[fit_mask]))
            nonzero = ~np.isclose(np.diff(s1), 0, atol=1e-3)
            jmpc = np.sum(nonzero)
            jmp_counts[i] = jmpc
            try:
                min_jumps[i] = np.min(np.abs(np.diff(s1)[nonzero]))
            except ValueError:
                min_jumps[i] = 0

        # Select the first qualifying weight on the increasing grid.
        error_ratio = train_error / np.max(train_error)
        cond1 = error_ratio <= 0.98
        cond2 = jmp_counts < 5
        cond3 = min_jumps >= 0.075  # the smallest allowable nonzero jump is 0.075
        candidate_ixs = np.all([cond1, cond2, cond3], axis=0)
        if np.sum(candidate_ixs) == 0:
            best_ix = len(weights) - 1
        else:
            best_ix = np.where(candidate_ixs)[0][0]
        return None, train_error, best_ix, jmp_counts, min_jumps

    def _plot_detection(self, xs, *, no_errors, figsize, show_clusters):
        """Plot the fitted capacity components in power units."""
        metric = np.exp(self.metric)
        s1 = np.exp(self.s1)
        s2 = np.exp(self.s2)
        s3 = np.exp(self.s3)
        labels = self.labels
        if show_clusters:
            fig, ax = plt.subplots(
                nrows=2,
                figsize=figsize,
                sharex=True,
                gridspec_kw={"height_ratios": [4, 1]},
            )
            ax[0].plot(
                xs[no_errors],
                metric[no_errors],
                alpha=0.3,
                label="measured signal",
                marker=".",
                ls="none",
                color="gray",
            )
            ax[0].plot(xs, s1, label="capacity change detector")
            ax[0].plot(xs, s1 * s2 * s3, label="signal model")
            ax[0].legend()
            ax[0].set_title("Detection of system capacity changes")
            ax[1].set_xlabel("date")
            ax[0].set_ylabel("daily max power")
            ax[1].plot(xs, labels, ls="none", marker=".")
            ax[1].set_ylabel("Capacity clusters")
        else:
            fig, ax = plt.subplots(nrows=1, figsize=figsize)
            ax.plot(xs, s1, label="capacity change detector")
            ax.plot(xs, s1 * s2 * s3, label="signal model")
            ax.plot(
                xs[no_errors],
                metric[no_errors],
                alpha=0.3,
                label="measured signal",
            )
            ax.legend()
            ax.set_title("Detection of system capacity changes")
            ax.set_ylabel("daily maximum power")
            ax.set_xlabel("date")
        return fig

    def plot_weight_optimization(self, figsize=(10, 5)):
        """
        Plot in-sample MAE relative to the maximum over the weight grid,
        jump count and minimum nonzero jump magnitude.

        :param figsize: a 2-tuple of the figure size to plot
        :return: matplotlib figure
        """
        _fig, _ax = plt.subplots(nrows=3, sharex=True, figsize=figsize)
        _ax[0].plot(
            self.weight_vals,
            self.train_error / np.max(self.train_error),
            marker=".",
        )
        _ax[0].axhline(0.98, color="red", ls="--")
        _ax[0].set_xscale("log")
        _ax[0].set_ylabel("relative in-sample MAE")
        _ax[1].plot(
            self.weight_vals,
            self.jmp_counts,
            marker=".",
        )
        _ax[1].axhline(5, color="red", ls="--")
        _ax[1].set_yscale("log")
        _ax[1].set_ylabel("jump count")
        _ax[2].plot(
            self.weight_vals,
            self.min_jumps,
            marker=".",
        )
        _ax[2].axhline(0.075, color="red", ls="--")
        _ax[2].set_ylabel("min nonzero jump")
        _ax[-1].set_xlabel("weight")
        for _i in range(3):
            _ax[_i].axvline(self.best_weight, color="orange", ls=":")
        return _fig


def custom_round(x, base=0.05):
    ndigits = len(str(base).split(".")[-1])
    return np.round(base * np.round(x / base), ndigits)
