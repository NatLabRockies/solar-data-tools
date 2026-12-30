"""Shade Module

This module is for analyzing shade losses in unlabeled power data

"""

# ruff: noqa: E731

import numpy as np
import pandas as pd
import cvxpy as cvx
from scipy.interpolate import interp1d
from scipy.sparse import csr_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from solardatatools.polar_transform import PolarTransform


my_round = lambda x, c: c * np.round(x / c, 0)

FP = Path(__file__).parent.parent
BASIS = np.loadtxt(FP / "fixtures" / "clear_PCA.txt")
Q = np.loadtxt(FP / "fixtures" / "Q.txt")
RANK = 6
Qr = Q[:, :RANK]
LAMBD = np.loadtxt(FP / "fixtures" / "eigvals.txt")
LAMBDr = LAMBD[:RANK]
MU = np.loadtxt(FP / "fixtures" / "mu.txt")
DATA_CORPUS = pd.read_csv(
    FP / "fixtures" / "transformed_data_corpus.zip", index_col=np.arange(4)
)


class ShadeAnalysis:
    def __init__(self, data_handler, matrix=None):
        self.dh = data_handler
        if matrix is None:
            self.data = self.dh.filled_data_matrix
        else:
            self.data = matrix
        self.data_normalized = None
        self.data_transformed = None
        self.osd_problem = None
        self.residual_component = None
        self.clear_sky_component = None
        self.shade_component = None
        self.residual_estimate = None
        self.clear_sky_estimate = None
        self.shade_estimate = None
        self.power_estimate = None
        self.year_analysis_df = None
        self.scale_factor = 1 / self.dh.capacity_estimate
        self._pt1 = None

    @property
    def has_run(self):
        state = np.all(
            [
                self.data_normalized is not None,
                self.data_transformed is not None,
                self.osd_problem is not None,
            ]
        )
        return state

    def _declination_rows(self, angles=None):
        # The fitted grid includes internal gaps in the clear-day observations.
        if angles is None:
            angles = delta_cooper(self.dh.day_index.dayofyear.values)
        return self.data_transformed.index.get_indexer(my_round(angles, 1))

    @property
    def daily_coverage(self):
        """Boolean mask of dates with a fitted row, aligned with ``dh.day_index``.

        Returns None until all three fitted components are available.
        Uncovered dates have NaN columns in all four original-grid estimates.
        """
        if (
            self.data_transformed is None
            or self.clear_sky_component is None
            or self.shade_component is None
            or self.residual_component is None
        ):
            return None
        return self._declination_rows() >= 0

    @property
    def reconstruction_coverage(self):
        """Dates available for clock-time energy totals, or None before fitting.

        A fitted date is unavailable if its daylight mask is empty and any
        fitted component is nonzero. This also protects a signed profile
        whose sum cancels. An all-zero decomposition needs no daylight slots.
        The difference from ``daily_coverage`` identifies these empty-mask
        failures separately from dates outside the fitted range.
        """
        covered = self.daily_coverage
        if covered is None:
            return None
        empty = covered & ~self.dh.boolean_masks.daytime.any(axis=0)
        if empty.any():
            rows = self._declination_rows()[empty]
            for component in (
                self.clear_sky_component,
                self.shade_component,
                self.residual_component,
            ):
                covered[empty] &= ~np.any(component[rows] != 0, axis=1)
        return covered

    def run(
        self,
        power=8,
        solver="MOSEK",
        w1=20,
        w2=1e0,
        w3=5e2,
        w4=3e-1,
        verbose=False,
        mu=None,
        lambd=None,
        q_mat=None,
    ):
        """Fit shade profiles and reconstruct estimates on the full calendar.

        A date is covered when its rounded Cooper declination has a fitted
        row, including rows between observed clear-day declinations. Use
        ``reconstruction_coverage`` to select the same dates for shade and
        clear-sky energy totals. All estimates are NaN on unavailable dates.
        Each component uses the same overlap map, with midpoint cuts for
        downsampling and equal-width intervals for upsampling.
        """
        if not self.has_run:
            dn, dt = self.transform_data(power)
            self.data_normalized = dn
            self.data_transformed = dt
            self.osd_problem = self.make_osd_problem(
                w1=w1, w2=w2, w3=w3, w4=w4, mu=mu, lambd=lambd, q_mat=q_mat
            )
            self.osd_problem.solve(solver=solver, verbose=verbose)
        variable_dict = {v.name(): v for v in self.osd_problem.variables()}
        self.clear_sky_component = variable_dict["clear-sky"].value / self.scale_factor
        self.shade_component = variable_dict["shade"].value / self.scale_factor
        self.residual_component = variable_dict["residual"].value / self.scale_factor
        self.clear_sky_estimate = self._to_clock(
            self._unroll_estimate(self.clear_sky_component)
        )
        self.shade_estimate = self._to_clock(
            self._unroll_estimate(self.shade_component)
        )
        self.power_estimate = self.clear_sky_estimate - self.shade_estimate
        self.residual_estimate = self._to_clock(
            self._unroll_estimate(self.residual_component)
        )

    def analyze_yearly_energy(self):
        """Interpolate daily energy within the fitted range of declinations.

        Dates rounding to a terminal row retain its value beyond the last
        interpolation point. Other out-of-range dates have NaN model values.
        """
        if not self.has_run:
            self.run()

        scale = self.dh.data_sampling / 60
        days = np.arange(1, 366)
        angles = delta_cooper(days)
        covered = self._declination_rows(angles) >= 0
        grid = self.data_transformed.index.to_numpy()
        order = np.argsort(grid)

        def daily_energy(component):
            energy = np.full(days.size, np.nan)
            # np.interp holds the endpoint value within the last half-bin.
            totals = component.sum(axis=1) * scale
            energy[covered] = np.interp(angles[covered], grid[order], totals[order])
            return energy

        avg_energy = pd.DataFrame(
            data=np.sum(self.data, axis=0), index=self.dh.day_index
        )
        avg_energy["doy"] = avg_energy.index.day_of_year
        avg_energy = avg_energy.loc[self.dh.daily_flags.clear]
        avg_energy = avg_energy.groupby("doy").mean() * scale
        avg_energy.columns = ["empirical"]
        sl = daily_energy(self.shade_component)
        cs = daily_energy(self.clear_sky_component)
        self.year_analysis_df = pd.DataFrame(
            data={"shade loss": sl, "clear sky": cs, "SD model": cs - sl},
            index=days,
        )
        self.year_analysis_df = self.year_analysis_df.join(avg_energy)

    def plot_yearly_energy_analysis(self, figsize=None):
        fig = plt.figure(figsize=figsize)
        plt.plot(self.year_analysis_df["shade loss"], label="shade loss")
        plt.plot(self.year_analysis_df["clear sky"], label="predicted no shade")
        plt.plot(self.year_analysis_df["SD model"], label="modeled")
        plt.plot(
            self.year_analysis_df.index,
            self.year_analysis_df["empirical"],
            label="empirical",
            linewidth=0.75,
        )
        plt.xlabel("day of year")
        plt.ylabel("energy [kWh]")
        plt.title("Seasonal energy analysis")
        plt.legend()
        return fig

    def plot_transformed_data(
        self,
        yticks=True,
        figsize=(10, 4),
        cmap="plasma",
        interpolation="none",
        aspect="auto",
    ):
        plt.figure(figsize=figsize)
        ax = plt.gca()
        foo = ax.imshow(
            self.data_transformed.values,
            cmap=cmap,
            interpolation=interpolation,
            aspect=aspect,
        )
        plt.colorbar(foo, ax=ax, label="norm. power")
        # sns.heatmap(self.data_transformed, cmap="plasma")
        plt.xticks(np.linspace(0, 256, 11), np.round(np.linspace(0, 1, 11), 1))
        plt.xlabel("fraction of daylight hours")
        if not yticks:
            plt.yticks([])
        else:
            num_y = self.data_transformed.values.shape[0]
            max_d = np.max(self.data_transformed.index)
            plt.yticks(
                np.linspace(0, num_y, 9), np.round(np.linspace(-max_d, max_d, 9), 1)
            )
        return plt.gcf()

    @property
    def unrolled_shade(self):
        """Legacy diagnostic on the fitted daylight grid, expanded by date.

        Use ``shade_fraction`` for clock-time ratios and annotation eligibility.
        """
        if self.shade_component is None or self.clear_sky_component is None:
            return None
        metric = np.zeros_like(self.shade_component)
        clear = self.clear_sky_component
        cond = (clear > 0) & (clear >= 0.02 * np.nanquantile(clear, 0.98))
        np.divide(self.shade_component, clear, out=metric, where=cond)
        return self._unroll_estimate(metric)

    @property
    def shade_fraction(self):
        """Fraction of reconstructed clear-sky power lost to shade.

        The matrix follows the corrected clock of ``filled_data_matrix``.
        Exporting ``shade_detect`` to the handler data frames reverses any
        time shifts to align flags with the observation clock.

        Assess finite daylight samples with clear power at least 2% of
        estimated capacity. NaN means unassessed, including night and
        unavailable dates. Returns None before a fit.
        """
        clear, shade = self.clear_sky_estimate, self.shade_estimate
        if clear is None or shade is None:
            return None
        eligible = (
            self.dh.boolean_masks.daytime
            & np.isfinite(clear)
            & np.isfinite(shade)
            & (clear > 0)
            & (clear >= 0.02 * self.dh.capacity_estimate)
        )
        return np.divide(shade, clear, out=np.full(clear.shape, np.nan), where=eligible)

    def _unroll_estimate(self, estimate):
        """Expand fitted profiles to daylight bins by calendar date."""
        rows = self._declination_rows()
        covered = rows >= 0
        unrolled = np.full((estimate.shape[1], len(rows)), np.nan)
        unrolled[:, covered] = estimate[rows[covered]].T
        return unrolled

    def _to_clock(self, unrolled):
        """Resample covered dates only, leaving entire missing columns as NaN."""
        daytime = self.dh.boolean_masks.daytime
        covered = self.reconstruction_coverage
        if covered.all():
            return undo_batch_process(unrolled, daytime)
        result = np.full(daytime.shape, np.nan)
        result[:, covered] = undo_batch_process(
            unrolled[:, covered], daytime[:, covered]
        )
        return result

    def _shade_annotations(self, threshold):
        fraction = self.shade_fraction
        return np.ma.array(fraction >= threshold, mask=~np.isfinite(fraction))

    def plot_annotated_polar(
        self,
        lat,
        lon,
        tz_offset,
        elevation_round=1,
        azimuth_round=2,
        t=0.25,
        figsize=(10, 6),
    ):
        """Overlay shade detections on the polar plot for covered clear days.

        Only eligible ``shade_fraction`` samples contribute to the polar
        averages. Other samples have missing ``shade_detect`` flags in both
        handler data frames. The detection threshold ``t`` is inclusive.
        A bin can have a shade detection even if measured power is missing.
        """
        self.dh.augment_data_frame(self._shade_annotations(t), "shade_detect")
        self.dh.augment_data_frame(self.dh.daily_flags.clear, "clear-day")
        detected = self.dh.data_frame[self.dh._flag_key("shade_detect")]
        clear_days = self.dh.data_frame[self.dh._flag_key("clear-day")]
        power = self.dh.data_frame[self.dh.use_column]
        polar = PolarTransform(
            power, lat, lon, tz_offset=tz_offset, boolean_selection=clear_days
        )
        # Use one grid, with independent means for measured power and
        # eligible detections. Missing values in either layer stay missing.
        signals = pd.DataFrame({"power": power, "shade": detected.astype(float)})
        groups = polar._group_by_angle(signals, elevation_round, azimuth_round)
        means = groups[["power", "shade"]].mean()
        fig, ax = plt.subplots(figsize=figsize)
        if means.empty:
            ax.set_title("No clear-day data above the horizon")
            return fig
        grid = means.unstack("azimuth_angle").sort_index(ascending=False)
        has_power = grid["power"].notna().to_numpy().any()
        if has_power:
            sns.heatmap(grid["power"].clip(lower=0), ax=ax, cmap="plasma")
        majority = grid["shade"] > 0.5
        if majority.to_numpy().any():
            sns.heatmap(
                majority.astype(float).where(majority),
                ax=ax,
                cmap="Set1",
                alpha=0.40,
                cbar=False,
            )
            ax.scatter(
                [], [], color="red", alpha=0.55, label="detected shade", marker="s"
            )
            ax.legend()
        elif not has_power:
            ax.set_title("No measured power or shade detections above the horizon")
        return fig

    def plot_annotated_heatmap(self, t=0.25, figsize=(12, 6)):
        """Mark eligible clock samples with ``shade_fraction >= t``."""
        fig = self.dh.plot_heatmap(matrix="filled", figsize=figsize)
        annotate = np.where(self._shade_annotations(t).filled(False), 1.0, np.nan)
        with sns.axes_style("white"):
            plt.imshow(annotate, aspect="auto", cmap="Set1", alpha=0.5)
            plt.scatter([], [], color="red", alpha=0.45, label="detected shade")
            plt.legend()
        plt.title("Measured power with shaded periods marked")
        return fig

    def plot_component(self, component, figsize=(10, 4), ax=None, cmap="plasma"):
        if component == "clear":
            data = self.clear_sky_component
            title = "clear sky component"
        elif component == "shade":
            data = -self.shade_component
            title = "shade loss component"
        elif component == "residual":
            data = self.residual_component
            title = "residual component"
        else:
            m = "component arg must be one of ['clear', 'shade', 'residual']"
            print(m)
            return
        if ax is None:
            fig = plt.figure(figsize=figsize)
            ax = plt.gca()
        else:
            fig = None
        with sns.axes_style("white"):
            if not component == "residual":
                foo = ax.imshow(data, aspect="auto", cmap=cmap)
            else:
                val = max(np.max(data), np.max(-1 * data))
                foo = ax.imshow(data, aspect="auto", cmap=cmap, vmin=-val, vmax=val)
            plt.colorbar(foo, ax=ax)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("fraction daylight hours")
            ax.set_ylabel("azimuth at sunrise")
        return fig

    def transform_data(self, power=8):
        normalized = batch_process(
            self.data,
            self.dh.boolean_masks.daytime,
            power=power,
            scale=self.scale_factor,
        )
        agg_by_azimuth = pd.DataFrame(
            data=normalized.T,
            index=np.arange(normalized.shape[1]),
            columns=np.linspace(0, 1, 2**power),
        )
        agg_by_azimuth["delta"] = my_round(
            delta_cooper(self.dh.day_index.dayofyear.values), 1
        )
        # Empty masks carry no shape information, even on a flagged clear day.
        selected = self.dh.daily_flags.clear & self.dh.boolean_masks.daytime.any(axis=0)
        if not selected.any():
            raise ValueError(
                "Shade analysis requires a clear day with daylight samples."
            )
        agg_by_azimuth = agg_by_azimuth.iloc[selected]
        agg_by_azimuth = agg_by_azimuth.groupby("delta").mean()
        agg_by_azimuth = agg_by_azimuth.iloc[::-1]
        agg_by_azimuth.columns = np.round(
            np.asarray(agg_by_azimuth.columns, dtype=float), 4
        )
        new_index = np.arange(
            np.min(agg_by_azimuth.index), np.max(agg_by_azimuth.index) + 1
        )[::-1]
        agg_by_azimuth = agg_by_azimuth.reindex(new_index)
        return normalized, agg_by_azimuth

    def make_osd_problem(
        self, w1=20, w2=1e0, w3=5e2, w4=3e-1, mu=None, lambd=None, q_mat=None
    ):
        if mu is None:
            mu = MU
        if lambd is None:
            lambd = LAMBDr
        if q_mat is None:
            q_mat = Qr
        rank = q_mat.shape[1]
        y = self.data_transformed.values
        use_set = ~np.isnan(y)
        x1 = cvx.Variable(y.shape, name="residual")
        x2 = cvx.Variable(y.shape, name="clear-sky")
        x3 = cvx.Variable(y.shape, name="shade")
        t = 0.95

        # z2 = cvx.Variable((y.shape[0], BASIS.shape[0]), name='clear-sky-basis')
        z2 = cvx.Variable((rank, y.shape[0]), name="clear-sky-basis")
        M = cvx.Parameter(
            (y.shape[1], rank),
            value=np.block(
                [
                    [np.diag(np.sqrt(np.divide(1.0, lambd)))],
                    [np.zeros((y.shape[1] - rank, rank))],
                ]
            ),
        )

        # phi1 = cvx.sum_squares(x1)
        phi1 = cvx.sum(0.5 * cvx.abs(x1) + (t - 0.5) * x1)
        #### Original formulation based on smoothness
        # phi2 = cvx.sum_squares(cvx.diff(x2, k=2, axis=1))
        #### Simple basis constraint formulation---incorrect because it
        # doesn't include the power spectrum
        # phi2 = cvx.sum_squares(z2 @ BASIS - x2)
        #### Truncated covariance matrix class
        phi2 = 0.5 * cvx.sum_squares(M @ z2)
        #### add smoothness along vertical axis
        phi2 += 1e3 * cvx.sum_squares(cvx.diff(x2, k=2, axis=0))

        phi3 = cvx.sum_squares(cvx.diff(x3, k=2, axis=0)) + cvx.sum_squares(
            cvx.diff(x3, k=2, axis=1)
        )
        phi4 = cvx.sum(x3)

        constraints = [
            y[use_set] == (x1 + x2 - x3)[use_set],
            x2 >= 0,
            cvx.diff(x2, k=2, axis=0) <= 0,
            # cvx.diff(x2, k=4, axis=1) <= 0,
            x2 - np.tile(mu, (y.shape[0], 1)) == (q_mat @ z2).T,
            x3 >= 0,
        ]

        objective = cvx.Minimize(w1 * phi1 + w2 * phi2 + w3 * phi3 + w4 * phi4)
        problem = cvx.Problem(objective, constraints)
        return problem


def batch_process(data, mask, power=8, scale=None):
    """Process an entire PV power matrix at once
    :return:
    """
    if scale is None:
        scale = 1
    N = 2**power
    output = np.zeros((N, data.shape[1]))
    xs_new = np.linspace(0, 1, N)
    for col_ix in range(data.shape[1]):
        y = data[:, col_ix] * scale
        energy = np.sum(y)
        msk = mask[:, col_ix]
        if not msk.any():
            if np.any(y != 0):
                output[:, col_ix] = np.nan
            continue
        xs = np.linspace(0, 1, int(np.sum(msk)))
        interp_f = interp1d(xs, y[msk])
        resampled_signal = interp_f(xs_new)
        if np.sum(resampled_signal) > 0:
            output[:, col_ix] = resampled_signal * energy / np.sum(resampled_signal)
        else:
            output[:, col_ix] = 0
    return output


def _daylight_map(m, n):
    """Nonnegative overlap weights from m unit cells to n daylight samples."""
    if n > m:
        # Subdivide uniformly so the end intervals receive the same share
        # of a flat signal as the interior intervals at high sampling rates.
        cuts = np.linspace(0, m, n + 1)[1:-1]
    else:
        # In [0, m], the endpoint samples of batch_process are centered at
        # 0.5 and m - 0.5. Cut halfway between successive native samples.
        centers = np.linspace(0.5, m - 0.5, n)
        cuts = (centers[:-1] + centers[1:]) / 2
    # Each segment between consecutive boundaries belongs to exactly one
    # source cell and one target interval. Each source column sums to one.
    edges = np.union1d(np.arange(m + 1), cuts)
    source = edges[:-1].astype(int)
    target = np.searchsorted(cuts, edges[:-1], side="right")
    return csr_matrix((np.diff(edges), (target, source)), shape=(n, m))


def undo_batch_process(data, mask, scale=None):
    """Map daylight profiles to the native clock while preserving column sums.

    Both grids use the original sampling interval in hours to convert the
    sum of a capacity-restored profile to energy. Input and output have the
    same units. The legacy ``scale`` argument has no effect on those units.

    Downsampling uses midpoint cuts between endpoint-aligned samples.
    Upsampling uses equal-width target intervals. The daylight mask must
    specify every slot. With no daylight slots, a zero profile gives a zero day.
    Any other profile is unavailable and gives a column of NaNs.
    """
    data = np.asarray(data)
    if np.ma.is_masked(mask) or np.any(pd.isna(np.asarray(mask))):
        raise ValueError("The daylight mask must not contain missing values.")
    mask = np.asarray(mask, dtype=bool)
    if data.ndim != 2 or mask.ndim != 2 or data.shape[1] != mask.shape[1]:
        raise ValueError("Expected two matrices with the same number of days.")
    if not data.shape[0]:
        raise ValueError("Expected at least one transformed daylight sample.")
    output = np.zeros(mask.shape, dtype=float)
    counts = mask.sum(axis=0)
    for n in np.unique(counts):
        days = np.flatnonzero(counts == n)
        if n == 0:
            unavailable = np.any(data[:, days] != 0, axis=0)
            output[:, days[unavailable]] = np.nan
            continue
        mapped = _daylight_map(data.shape[0], n) @ data[:, days]
        day, slot = np.nonzero(mask[:, days].T)
        output[slot, days[day]] = mapped.T.ravel()
    return output


def delta_cooper(day_of_year):
    """ "
    Declination delta is estimated from equation (1.6.1a) in:
    Duffie, John A., and William A. Beckman. Solar engineering of thermal
    processes. New York: Wiley, 1991.
    """
    delta_1 = 23.45 * np.sin(np.deg2rad(360 * (284 + day_of_year) / 365))
    return delta_1


def make_class_parameters(az_max=None, az_min=None, tl_max=None, tl_min=None, rank=6):
    query = []
    if az_max is not None:
        query.append("az <= {}".format(az_max))
    if az_min is not None:
        query.append("az >= {}".format(az_min))
    if tl_max is not None:
        query.append("tl <= {}".format(tl_max))
    if tl_min is not None:
        query.append("tl >= {}".format(tl_min))
    if len(query) == 0:
        data = DATA_CORPUS.values
    else:
        query = " & ".join(query)
        data = DATA_CORPUS.query(query).values
    mu = np.average(data, axis=0)
    data_tilde = data - mu
    cov = data_tilde.T @ data_tilde / data_tilde.shape[0]
    evals, evecs = np.linalg.eigh(cov)
    evals = evals[::-1]
    lambd = evals[:rank]
    evecs = evecs[:, ::-1]
    q_mat = evecs[:, :rank]
    return {"mu": mu, "lambd": lambd, "q_mat": q_mat}
