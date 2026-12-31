# -*- coding: utf-8 -*-
"""Data Handler Module

This module contains a class for managing a data processing pipeline

"""

from time import perf_counter
from datetime import datetime
import numpy as np
import pandas as pd
import cvxpy as cvx
from sklearn.cluster import DBSCAN
import warnings
from solardatatools import _reporting
from solardatatools._time_grid import (
    DAY,
    calendar_grid,
    resolve_cadence,
    wall_clock_index,
)
from solardatatools._units import ENERGY_TO_WH, POWER_TO_W, unit_scale
from solardatatools.time_axis_manipulation import (
    make_time_series,
    standardize_time_axis,
    get_index_timezone,
)
from solardatatools.matrix_embedding import make_2d
from solardatatools.data_quality import (
    _density_scores,
    make_linearity_scores,
    make_quality_flags,
)
from solardatatools.data_filling import zero_nighttime, interp_missing
from solardatatools.clear_day_detection import ClearDayDetection
from solardatatools import plotting as _plots
from solardatatools.plotting import plot_bundt_cake
from solardatatools.daytime import _check_midnight_production
from solardatatools.polar_transform import PolarTransform
from solardatatools.algorithms import (
    CapacityChange,
    TimeShift,
    SunriseSunset,
    ClippingDetection,
    LossFactorAnalysis,
    PVQuantiles,
    Dilation,
    ClearSkyDetection,
)
from solardatatools.algorithms.loss_factor_analysis import _SHORT_RECORD_WARNING
from pandas.plotting import register_matplotlib_converters

register_matplotlib_converters()


def _select_daily_plot_flag(daily_flags, flag):
    if flag == "good":
        return daily_flags.no_errors, ", good days flagged"
    if flag == "bad":
        return ~daily_flags.no_errors, ", bad days flagged"
    if flag in ["clear", "sunny"]:
        return daily_flags.clear, ", clear days flagged"
    if flag == "cloudy":
        return daily_flags.cloudy, ", cloudy days flagged"
    return None, ""


_PIPELINE_STAGES = (
    "solver preflight",
    "observation preparation",
    "provisional daylight",
    "matrix filling",
    "daily scores",
    "daily flags",
    "clear days",
    "clipping",
    "dataset scores",
    "capacity change",
    "time shift",
    "final daylight",
    "extra matrices",
    "extra quality",
)
_USABLE = {"success", "warned fallback"}


class _UnavailableResult(RuntimeError):
    """A stage returned without a usable result."""


class DataHandler:
    def __init__(
        self,
        data_frame=None,
        raw_data_matrix=None,
        datetime_col=None,
        convert_to_ts=False,
        no_future_dates=True,
        aggregate=None,
        how=lambda x: x.mean(),
        gmt_offset=None,
    ):
        """
        Solar Data Tools' main class to handle and preprocess time series data.

        This class can work with both data frames and raw data matrices, allowing for
        time series conversion, aggregation, and various other preprocessing steps.

        It is initialized by passing a Pandas dataframe to the `data_frame` parameter. Note that
        the DataFrame must have a DatetimeIndex or the user must set the `datetime_col` kwarg.
        Supply timestamps in the site's local standard time. The pipeline
        warns about significant production near midnight. Relative clock-shift
        correction is available through ``run_pipeline(fix_shifts=True)``.


        :param data_frame: A pandas DataFrame containing the raw data. If provided,
                           the class will process the data frame based on the other
                           parameters.
        :type data_frame: pandas.DataFrame, optional
        :param raw_data_matrix: A raw data matrix where each column is expected to
                                represent a different time series. NOTE: This feature is no longer
                                maintained and is not recommended for use.
        :type raw_data_matrix: numpy.ndarray, optional
        :param datetime_col: The name of the column containing datetime information,
                             used to set the DataFrame's index to a DatetimeIndex.
                             Required if the DataFrame index is not already a DatetimeIndex.
        :type datetime_col: str, optional
        :param convert_to_ts: If True, converts the data frame into a time series format
                              by using the `make_time_series` function.
        :type convert_to_ts: bool, default=False
        :param no_future_dates: If True, filters out any future dates from the data frame
                                based on the current datetime.
        :type no_future_dates: bool, default=True
        :param aggregate: A string representing a resampling rule (e.g., 'D' for day,
                          'H' for hour). If provided, the data frame will be resampled
                          and aggregated accordingly. NOTE: This feature is no longer
                          maintained and is not recommended for use.
        :type aggregate: str, optional
        :param how: A function used to aggregate the resampled data. The function should
                    take a pandas object and return a single value (e.g., mean, sum).
        :type how: callable, default=lambda x: x.mean()
        :param gmt_offset: An integer representing the GMT offset, used when estimating the
                        longitude and latitude. It is NOT used for timezone correction.
        :type gmt_offset: int, optional
        """

        if data_frame is not None:
            if convert_to_ts:
                data_frame, keys = make_time_series(data_frame)
                self.keys = keys
            else:
                self.keys = list(data_frame.columns)
            self.data_frame_raw = data_frame.copy()
            seq_index = np.arange(len(self.data_frame_raw))
            if isinstance(self.keys[0], tuple) and not convert_to_ts:
                num_levels = len(self.keys[0])
                self.seq_index_key = tuple(["seq_index"] * num_levels)
            else:
                self.seq_index_key = "seq_index"
            self.data_frame_raw[self.seq_index_key] = seq_index
            if not isinstance(self.data_frame_raw.index, pd.DatetimeIndex):
                if datetime_col is not None:
                    df = self.data_frame_raw
                    df[datetime_col] = pd.to_datetime(df[datetime_col])
                    df.set_index(datetime_col, inplace=True)
                else:
                    e = "Data frame must have a DatetimeIndex or"
                    e += "the user must set the datetime_col kwarg."
                    raise ValueError(e)
            wall_index = wall_clock_index(self.data_frame_raw.index)
            self.tz_info = get_index_timezone(self.data_frame_raw)
            self.data_frame_raw.index = wall_index
            if no_future_dates:
                now = datetime.now()
                self.data_frame_raw = self.data_frame_raw[
                    self.data_frame_raw.index.isna()
                    | (self.data_frame_raw.index <= now)
                ]
            self.data_frame = None
            if aggregate is not None:
                new_data = how(self.data_frame_raw.resample(aggregate))
                new_data[self.seq_index_key] = np.arange(len(new_data))
                self.data_frame_raw = new_data
        else:
            self.data_frame_raw = None
            self.data_frame = None
            self.keys = None
        self._source_matrix = (
            None if raw_data_matrix is None else np.array(raw_data_matrix, copy=True)
        )
        self.raw_data_matrix = (
            None if self._source_matrix is None else self._source_matrix.copy()
        )
        self.sampling_interval = None
        if self.raw_data_matrix is not None:
            rows = self.raw_data_matrix.shape[0]
            if rows == 0 or DAY.value % rows:
                raise ValueError(
                    "Raw matrix rows must represent a fixed sampling interval that divides a day."
                )
            self.num_days = self.raw_data_matrix.shape[1]
            self.sampling_interval = pd.Timedelta(DAY.value // rows, unit="ns")
            self.data_sampling = 1440 / rows
        else:
            self.num_days = None
            self.data_sampling = None
        self.gmt_offset = gmt_offset
        self.__fix_dst_ran = False
        self._initialize_attributes()

    def _initialize_attributes(self):
        self.filled_data_matrix = None
        self.use_column = None
        self.capacity_estimate = None
        self.start_doy = None
        self.day_index = None
        self.power_units = None
        ## "Extra" data, i.e. additional columns to process from the table ##
        # Matrix views of extra columns
        self.extra_matrices = {}
        # Relative quality: fraction of non-NaN values in column during
        # daylight time periods, as defined by the main power columns
        self.extra_quality_scores = {}
        ## Scores for the entire data set ##
        # Fraction of days without data acquisition errors
        self.data_quality_score = None
        # Fraction of days that are approximately clear/sunny
        self.data_clearness_score = None
        ##  Flags for the entire data set ##
        # True if there is inverter clipping, false otherwise
        self.inverter_clipping = None
        # If clipping, the number of clipping set points
        self.num_clip_points = None
        # True if the apparent capacity seems to change over the data set
        self.capacity_changes = None
        # True if clustering of data quality scores are within decision boundaries
        self.normal_quality_scores = None
        # True if time shifts detected and corrected in data set
        self.time_shifts = None
        # Keep the retired correction field at zero during the API transition.
        self.tz_correction = 0
        self.possible_timezone_misalignment = None
        self.time_axis_diagnostics = None
        # Daily scores (floats), flags (booleans), and boolean masks
        self.daily_scores = DailyScores()  # 1D arrays of floats
        self.daily_flags = DailyFlags()  # 1D arrays of Booleans
        self.boolean_masks = BooleanMasks()  # 2D arrays of Booleans
        # Useful daily signals defined by the data set
        self.daily_signals = DailySignals()
        # Algorithm objects
        self.scsf = None
        self.capacity_analysis = None
        self.time_shift_analysis = None
        self.daytime_analysis = None
        self.clipping_analysis = None
        self.clear_day_analysis = None
        self.parameter_estimation = None
        self.polar_transform = None
        self.loss_analysis = None
        self.clearsky_object = None
        self.clearsky_sig = None
        self.quantile_object = None
        self.dilation_object = None
        self.sig_dilated = None
        # Private attributes
        self._ran_pipeline = False
        self._error_msg = ""
        self.__density_lower_threshold = None
        self.__density_upper_threshold = None
        self.__linearity_threshold = None
        self._stage_outcomes = {}
        self.total_time = None

    def _record_stage(self, name, status, reason=None, elapsed=0.0):
        self._stage_outcomes[name] = {
            "status": status,
            "reason": reason,
            "elapsed seconds": elapsed,
        }

    def _run_stage(
        self,
        name,
        action,
        *,
        requires=(),
        enabled=True,
        fallback=None,
        propagate=(),
        validate=None,
    ):
        if not enabled:
            self._record_stage(name, "unrequested", "Not requested.")
            return False
        missing = [
            stage
            for stage in requires
            if self._stage_outcomes[stage]["status"] not in _USABLE
        ]
        if missing:
            self._record_stage(name, "skipped", "Requires " + ", ".join(missing) + ".")
            return False
        started = perf_counter()
        validating = validate is not None
        try:
            if validating:
                validate()
                validating = False
            action()
        except Exception as error:
            reason = str(error) or type(error).__name__
            self._record_stage(name, "failed", reason, perf_counter() - started)
            self._error_msg += f"\n{name}: {reason}"
            if validating or isinstance(error, propagate):
                raise
            return False
        self._record_stage(
            name,
            "warned fallback" if fallback else "success",
            fallback,
            perf_counter() - started,
        )
        return True

    def _record_fit_warnings(self, stage, fit_warnings):
        if fit_warnings:
            self._stage_outcomes[stage]["warning"] = " ".join(fit_warnings)

    def _start_pipeline_attempt(self, units, *, fix_shifts, extra_cols):
        self._initialize_attributes()
        self.data_frame = None
        self.raw_data_matrix = None
        self.num_days = None
        self.data_sampling = None
        self.sampling_interval = None
        self.power_units = units
        requested = {
            "time shift": fix_shifts,
            "extra matrices": extra_cols is not None,
            "extra quality": extra_cols is not None,
        }
        for name in _PIPELINE_STAGES:
            if requested.get(name, True):
                self._record_stage(
                    name, "skipped", "Pipeline stopped before this stage."
                )
            else:
                self._record_stage(name, "unrequested", "Not requested.")
        for name in ("loss analysis", "clear sky"):
            self._record_stage(name, "unrequested", "Not requested.")

    def _stage_usable(self, name):
        return self._stage_outcomes.get(name, {}).get("status") in _USABLE

    def run_pipeline(
        self,
        power_col=None,
        min_val=-5,
        max_val=None,
        zero_night=True,
        interp_day=True,
        fix_shifts=False,
        round_shifts_to_hour=True,
        density_lower_threshold=0.6,
        density_upper_threshold=1.05,
        linearity_threshold=0.1,
        clear_day_smoothness_param=0.9,
        clear_day_energy_param=0.8,
        verbose=True,
        start_day_ix=None,
        end_day_ix=None,
        time_shift_weight_change_detector=None,
        time_shift_weight_seasonal=1e-3,
        periodic_detector=False,
        solar_noon_estimator="srss",
        correct_tz=None,
        extra_cols=None,
        sunrise_sunset_random_seed=42,
        daytime_threshold=0.005,
        units="W",
        solver="CLARABEL",
        solver_convex="CLARABEL",
        reset=True,
        *,
        sampling_interval=None,
        snap_tolerance=None,
    ):
        """
        Runs the main Solar Data Tools pipeline.

        Runs the main pipeline, which preprocesses, cleans, and performs
        quality control on PV power or irradiance time series data. The pipeline
        executes a series of tasks to prepare the data for further analysis.

        :param power_col: The column name containing the power data to process. If `None`,
                          the first column in the data frame is used.
        :type power_col: str, optional
        :param min_val: Minimum allowable value in the data. Values below this threshold
                        are set to NaN.
        :type min_val: float, default=-5
        :param max_val: Maximum allowable value in the data. Values above this threshold
                        are set to NaN.
        :type max_val: float, optional
        :param zero_night: Whether to set nighttime values to zero.
        :type zero_night: bool, default=True
        :param interp_day: Whether to interpolate missing daytime values.
        :type interp_day: bool, default=True
        :param fix_shifts: Whether to attempt to automatically fix time shifts in the data.
        :type fix_shifts: bool, default=False
        :param round_shifts_to_hour: Whether to round detected time shifts to the nearest hour.
        :type round_shifts_to_hour: bool, default=True
        :param density_lower_threshold: Lower threshold for data density during the
                                        quality flagging process.
        :type density_lower_threshold: float, default=0.6
        :param density_upper_threshold: Upper threshold for data density during the
                                        quality flagging process.
        :type density_upper_threshold: float, default=1.05
        :param linearity_threshold: Reject a day when the fraction of estimated
            daylight flagged as straight-ramp infill reaches this threshold.
        :type linearity_threshold: float, default=0.1
        :param clear_day_smoothness_param: Smoothness parameter for clear day detection.
        :type clear_day_smoothness_param: float, default=0.9
        :param clear_day_energy_param: Energy parameter for clear day detection.
        :type clear_day_energy_param: float, default=0.8
        :param verbose: Whether to print detailed information about the pipeline process.
        :type verbose: bool, default=True
        :param start_day_ix: The starting index for data processing. If `None`, processing
                             starts from the first day in the dataset.
        :type start_day_ix: int, optional
        :param end_day_ix: The ending index for data processing. If `None`, processing
                           continues until the last day in the dataset.
        :type end_day_ix: int, optional
        :param time_shift_weight_change_detector: Weight parameter for the time shift
                                                  change detector.
        :type time_shift_weight_change_detector: float, optional
        :param time_shift_weight_seasonal: Weight parameter for the seasonal time shift
                                           detector.
        :type time_shift_weight_seasonal: float, default=1e-3
        :param periodic_detector: If true, require exact 365-day recurrence of
                                  the clock-shift component when fixing shifts.
        :type periodic_detector: bool, default=False
        :param solar_noon_estimator: Method to estimate solar noon. Options include
                                     "srss" (sunrise/sunset).
        :type solar_noon_estimator: str, default="srss"
        :param correct_tz: Deprecated. This option no longer applies a timezone correction.
        :type correct_tz: bool, optional
        :param extra_cols: Additional columns to process, typically containing extra
                           data features.
        :type extra_cols: str, tuple, or list, optional
        :param daytime_threshold: Threshold for detecting daytime in the data.
        :type daytime_threshold: float, default=0.005
        :param units: Input signal units. Use "W" (default) or "kW" for
                      electrical power, or supply a custom signal unit label.
        :type units: str, default="W"
        :param solver: Solver to use for optimization tasks in the pipeline.
        :type solver: str, default="CLARABEL"
        :param solver_convex: Solver to use for convex optimization tasks.
        :type solver_convex: str, default="CLARABEL"
        :param reset: Retained for compatibility. Both settings start a fresh result attempt.
        :type reset: bool, default=True
        :param sampling_interval: Fixed duration for the observation grid. If
                                  omitted, use the timestamp cadence.
        :param snap_tolerance: Maximum allowed timestamp displacement, inclusive.
                               Defaults to half the sampling interval.

        :return: None
        :rtype: NoneType

        :note:
            Each call starts a new result attempt. Use
            ``report(return_values=True, verbose=False)`` for partial metrics
            and stage outcomes after a failed or incomplete run.
            If using the MOSEK solver, ensure that a valid license is available.
            ``raw_data_matrix`` and ``boolean_masks.missing_values`` stay on
            the observation clock during relative clock correction. The
            timezone advisory is based on the observed data before filling.
        """

        self._start_pipeline_attempt(
            units, fix_shifts=fix_shifts, extra_cols=extra_cols
        )
        started = perf_counter()
        try:
            if correct_tz is not None:
                warnings.warn(
                    "correct_tz is deprecated and no longer adjusts timestamps. Omit it.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            if verbose:
                print(_reporting.PIPELINE_BANNER)
            if solver == "MOSEK":
                solver_convex = "MOSEK"
                if not self._run_stage("solver preflight", self._check_mosek):
                    return
            else:
                self._record_stage(
                    "solver preflight", "unrequested", "No solver preflight required."
                )
            self._run_stage(
                "observation preparation",
                lambda: self._prepare_observations(
                    power_col,
                    min_val=min_val,
                    max_val=max_val,
                    start_day_ix=start_day_ix,
                    end_day_ix=end_day_ix,
                    sampling_interval=sampling_interval,
                    snap_tolerance=snap_tolerance,
                    verbose=verbose,
                ),
                propagate=(ValueError, TypeError, KeyError),
            )
            if self._run_stage(
                "provisional daylight",
                lambda: self._estimate_provisional_daylight(
                    random_seed=sunrise_sunset_random_seed,
                    solver=solver_convex,
                ),
                requires=("observation preparation",),
            ):
                self._record_fit_warnings(
                    "provisional daylight", self.daytime_analysis.fit_warnings
                )
            self._run_stage(
                "matrix filling",
                lambda: self._fill_observations(
                    zero_night=zero_night, interp_day=interp_day
                ),
                requires=("provisional daylight",),
            )
            self._score_and_analyze_days(
                density_lower_threshold=density_lower_threshold,
                density_upper_threshold=density_upper_threshold,
                linearity_threshold=linearity_threshold,
                clear_day_smoothness_param=clear_day_smoothness_param,
                clear_day_energy_param=clear_day_energy_param,
                solver=solver,
                solver_convex=solver_convex,
            )
            self._correct_clock_and_refresh_daylight(
                fix_shifts=fix_shifts,
                round_shifts_to_hour=round_shifts_to_hour,
                time_shift_weight_change_detector=time_shift_weight_change_detector,
                time_shift_weight_seasonal=time_shift_weight_seasonal,
                solar_noon_estimator=solar_noon_estimator,
                daytime_threshold=daytime_threshold,
                periodic_detector=periodic_detector,
                solver=solver,
                solver_convex=solver_convex,
            )
            self._align_extra_columns(extra_cols)
        finally:
            self._ran_pipeline = True
            self.total_time = perf_counter() - started
            if verbose:
                print(f"Pipeline elapsed time: {self.total_time:.2f} seconds")
                if details := _reporting.format_outcomes(self._stage_outcomes):
                    print(details)

    @staticmethod
    def _check_mosek():
        try:
            x = cvx.Variable()
            problem = cvx.Problem(cvx.Minimize(cvx.sum_squares(x)))
            problem.solve(solver="MOSEK")
        except Exception as error:
            raise _UnavailableResult(f"MOSEK preflight failed: {error}") from error

    def _prepare_observations(
        self,
        power_col,
        *,
        min_val,
        max_val,
        start_day_ix,
        end_day_ix,
        sampling_interval,
        snap_tolerance,
        verbose,
    ):
        """Establish the observation grid and record its pre-fill diagnostics."""
        if self.data_frame_raw is not None:
            # If power_col not passed, assume that the first column contains the
            # data to be processed
            if power_col is None:
                power_col = self.data_frame_raw.columns[0]
            if power_col not in self.data_frame_raw.columns:
                raise _UnavailableResult("Power column key not present in data frame.")
            # Check that data frame has a reasonable amount of data, you can't have a reasonable time series with less
            # than 24 actual measured values. This number could probably be bumped up to be honest.
            if np.sum(self.data_frame_raw[power_col].values >= 0) < 24:
                raise ValueError(
                    "Insufficient data to run pipeline. Please check your data frame."
                )
            # Pandas operations to make a time axis with regular intervals.
            self.data_frame, _, self.time_axis_diagnostics = standardize_time_axis(
                self.data_frame_raw,
                timeindex=True,
                verbose=verbose,
                sampling_interval=sampling_interval,
                snap_tolerance=snap_tolerance,
                return_diagnostics=True,
            )
        # Embed the data as a matrix, with days in columns. Also, set some
        # attributes, like the scan rate, day index, and day of year arary.
        # Almost never use start_day_ix and end_day_ix, but they're there
        # if a user wants to use a portion of the data set.
        if self.data_frame is not None:
            self.make_data_matrix(
                power_col, start_day_ix=start_day_ix, end_day_ix=end_day_ix
            )
        elif self._source_matrix is not None:
            self.raw_data_matrix = self._source_matrix.copy()
            rows, self.num_days = self.raw_data_matrix.shape
            self.sampling_interval = pd.Timedelta(DAY.value // rows, unit="ns")
            self.data_sampling = 1440 / rows
        else:
            raise ValueError("Provide a data frame or a raw data matrix.")

        if max_val is not None:
            mat_copy = np.copy(self.raw_data_matrix)
            mat_copy[np.isnan(mat_copy)] = -9999
            slct = mat_copy > max_val
            if np.sum(slct) > 0:
                self.raw_data_matrix[slct] = np.nan
        if min_val is not None:
            mat_copy = np.copy(self.raw_data_matrix)
            mat_copy[np.isnan(mat_copy)] = 9999
            slct = mat_copy < min_val
            if np.sum(slct) > 0:
                self.raw_data_matrix[slct] = np.nan
        if not np.isnan(self.raw_data_matrix).all():
            self.capacity_estimate = np.nanquantile(self.raw_data_matrix, 0.95)
        self.boolean_masks.missing_values = np.isnan(self.raw_data_matrix)
        self.possible_timezone_misalignment = _check_midnight_production(
            self.raw_data_matrix
        )
        if self.possible_timezone_misalignment:
            warnings.warn(
                "Significant production near midnight suggests a possible timezone "
                "misalignment. Check that timestamps are in the site's local standard "
                "time. Daylight estimates and daily analyses may be unreliable when "
                'production crosses midnight. Inspect plot_heatmap(matrix="raw").',
                UserWarning,
                stacklevel=5,
            )

    def _estimate_provisional_daylight(self, *, random_seed, solver):
        analysis = SunriseSunset()
        analysis.run_optimizer(
            self.raw_data_matrix, random_seed=random_seed, plot=False, solver=solver
        )
        self._publish_daylight(analysis)

    def _publish_daylight(self, analysis):
        mask = analysis.sunup_mask_estimated
        bounds = (analysis.sunrise_estimates, analysis.sunset_estimates)
        if (
            np.shape(mask) != self.raw_data_matrix.shape
            or np.asarray(mask).dtype != bool
            or any(
                np.shape(bound) != (self.num_days,) or not np.isfinite(bound).all()
                for bound in bounds
            )
        ):
            raise _UnavailableResult(
                "Daylight fit did not return usable bounds and mask."
            )
        self.daytime_analysis = analysis
        self.boolean_masks.daytime = mask

    def _fill_observations(self, *, zero_night, interp_day):
        try:
            self.make_filled_data_matrix(zero_night=zero_night, interp_day=interp_day)
        except Exception:
            self.filled_data_matrix = None
            self.daily_signals.energy = None
            raise
        daylight = self.boolean_masks.daytime
        raw = np.count_nonzero(np.nan_to_num(self.raw_data_matrix[daylight], nan=0))
        filled = np.count_nonzero(
            np.nan_to_num(self.filled_data_matrix[daylight], nan=0)
        )
        if raw == 0 or filled / raw < 0.85:
            self.daily_scores = None
            self.daily_flags = None
            if raw == 0:
                raise _UnavailableResult(
                    "no nonzero observations within the estimated daylight window."
                )
            raise _UnavailableResult(
                f"Data was lost during NaN filling (filled/raw ratio {filled / raw:.2f})."
            )

    def _score_and_analyze_days(
        self,
        *,
        density_lower_threshold,
        density_upper_threshold,
        linearity_threshold,
        clear_day_smoothness_param,
        clear_day_energy_param,
        solver,
        solver_convex,
    ):
        """Score and classify days before the optional clock correction."""

        def score_days():
            self.get_daily_scores(threshold=0.2, solver=solver_convex)
            if self.daily_scores.density is None or self.daily_scores.linearity is None:
                raise _UnavailableResult(
                    "Daily density or linearity scores are unavailable."
                )

        def flag_days():
            self.get_daily_flags(
                density_lower_threshold=density_lower_threshold,
                density_upper_threshold=density_upper_threshold,
                linearity_threshold=linearity_threshold,
            )
            if self.daily_flags.no_errors is None:
                raise _UnavailableResult("Daily quality flags are unavailable.")

        def clear_days():
            self.detect_clear_days(
                smoothness_threshold=clear_day_smoothness_param,
                energy_threshold=clear_day_energy_param,
                solver=solver_convex,
            )
            if self.daily_flags.clear is None:
                raise _UnavailableResult("Clear-day flags are unavailable.")

        def detect_clipping():
            self.clipping_check(solver=solver_convex)
            if (
                self.inverter_clipping is None
                or self.daily_flags.inverter_clipped is None
            ):
                fit = getattr(self.clipping_analysis, "fit_result", None)
                if fit is not None and fit.diagnostics.failure_reason:
                    raise _UnavailableResult(fit.diagnostics.failure_reason)
                raise _UnavailableResult("Clipping results are unavailable.")

        def detect_capacity_change():
            self.capacity_clustering(solver=solver)
            if self.capacity_changes is None:
                raise _UnavailableResult("Capacity change results are unavailable.")

        if self._run_stage("daily scores", score_days, requires=("matrix filling",)):
            diagnostics = self.daily_signals.density_fit_diagnostics
            if diagnostics is not None:
                self._record_fit_warnings("daily scores", diagnostics.warnings)
        if not self._run_stage("daily flags", flag_days, requires=("daily scores",)):
            self.normal_quality_scores = None
            if self.daily_flags is not None:
                self.daily_flags.density = self.daily_flags.linearity = (
                    self.daily_flags.no_errors
                ) = None
        if not self._run_stage(
            "clear days", clear_days, requires=("daily scores", "daily flags")
        ):
            self.clear_day_analysis = None
            if self.daily_flags is not None:
                self.daily_flags.clear = self.daily_flags.cloudy = None
        else:
            self._record_fit_warnings(
                "clear days", getattr(self.clear_day_analysis, "fit_warnings", ())
            )
        if not self._run_stage("clipping", detect_clipping, requires=("daily flags",)):
            self.clipping_analysis = None
            self.inverter_clipping = self.num_clip_points = None
            if self.daily_flags is not None:
                self.daily_flags.inverter_clipped = None
            if self.daily_scores is not None:
                self.daily_scores.clipping_1 = self.daily_scores.clipping_2 = None
        else:
            fit = getattr(self.clipping_analysis, "fit_result", None)
            if fit is not None:
                self._record_fit_warnings("clipping", fit.diagnostics.warnings)
        if not self._run_stage(
            "dataset scores", self.score_data_set, requires=("daily flags",)
        ):
            self.data_quality_score = self.data_clearness_score = None
        if not self._run_stage(
            "capacity change", detect_capacity_change, requires=("daily flags",)
        ):
            self.capacity_changes = self.capacity_analysis = None
            if self.daily_flags is not None:
                self.daily_flags.capacity_cluster = None

    def _correct_clock_and_refresh_daylight(
        self,
        *,
        fix_shifts,
        round_shifts_to_hour,
        time_shift_weight_change_detector,
        time_shift_weight_seasonal,
        solar_noon_estimator,
        daytime_threshold,
        periodic_detector,
        solver,
        solver_convex,
    ):
        def fit_clock():
            self.auto_fix_time_shifts(
                round_shifts_to_hour=round_shifts_to_hour,
                w1=time_shift_weight_change_detector,
                w2=time_shift_weight_seasonal,
                estimator=solar_noon_estimator,
                threshold=daytime_threshold,
                periodic_detector=periodic_detector,
                solver=solver,
            )
            if self.time_shifts is None or (
                self.time_shifts and self.time_shift_analysis is None
            ):
                raise _UnavailableResult("Time shift results are unavailable.")

        def refresh_daylight():
            self.daytime_analysis.calculate_times(
                self.filled_data_matrix, solver=solver_convex
            )
            self._publish_daylight(self.daytime_analysis)

        fallback = None
        if self._stage_outcomes["clear days"]["status"] == "failed":
            fallback = "Clear-day selection failed. Used all good days."
        filled = self.filled_data_matrix
        if not self._run_stage(
            "time shift",
            fit_clock,
            requires=("daily flags",),
            enabled=fix_shifts,
            fallback=fallback,
        ):
            self.filled_data_matrix = filled
            self.time_shifts = self.time_shift_analysis = None
        if not self._run_stage(
            "final daylight", refresh_daylight, requires=("matrix filling",)
        ):
            self.daytime_analysis = None
            self.boolean_masks.daytime = None
        else:
            self._record_fit_warnings(
                "final daylight", self.daytime_analysis.fit_warnings
            )

    def _align_extra_columns(self, extra_cols):
        if extra_cols is None:
            return

        def align():
            if self.data_frame is None:
                raise _UnavailableResult(
                    "Extra matrices require timestamped input columns."
                )
            columns = (
                [extra_cols]
                if isinstance(extra_cols, (str, tuple))
                else list(extra_cols)
            )
            for col in columns:
                self._run_stage(
                    f"extra matrix {col!r}", lambda: self._embed_extra_matrix(col)
                )
            if not self.extra_matrices and columns:
                raise _UnavailableResult("No requested extra columns could be aligned.")

        def score():
            for key in self.extra_matrices:
                self._score_extra_matrix(key)

        if self._run_stage(
            "extra matrices", align, requires=("observation preparation",)
        ):
            self._run_stage(
                "extra quality",
                score,
                requires=("final daylight",),
            )
        else:
            self._record_stage(
                "extra quality", "skipped", "Requires aligned extra matrices."
            )

    def report(self, verbose=True, return_values=False):
        """
        Generate a report summarizing key metrics from the pipeline analysis.

        The report includes metrics such as the data set length, data sampling rate,
        quality scores, inverter clipping, capacity changes, relative clock
        corrections, and a possible timezone misalignment advisory.
        The function can either print this report or return it as a dictionary.

        :param verbose:
            If True, the report will be printed to the console. Defaults to True.
        :type verbose: bool, optional

        :param return_values:
            If True, the report will be returned as a dictionary. If False, the function only prints the report.
            Defaults to False.
        :type return_values: bool, optional

        :returns:
            A dictionary containing the following keys:

            - "length": The length of the data set in years.
            - "capacity": The estimated capacity in kW, or None for custom signal units.
            - "sampling": The data sampling rate in minutes.
            - "timestamp rejection count": Unassigned input rows, including collision losers.
            - "timestamp collision count": Grid slots with competing rows.
            - "quality score": The overall data quality score.
            - "clearness score": The clearness score of the data.
            - "inverter clipping": Whether inverter clipping was detected.
            - "clipped fraction": The fraction of the data that is clipped due to inverter limitations.
            - "capacity change": Whether capacity changes were detected.
            - "data quality warning": Warnings regarding data quality.
            - "time shift correction": Whether any time shifts that were corrected.
            - "time zone correction": Always zero during the compatibility transition.
            - "possible timezone misalignment": True when the midnight check flags
              production, False when it finds no evidence, or None when unassessed.
            - "stage outcomes": Current-attempt statuses, reasons, and elapsed
              seconds. Skipped and unrequested stages have zero elapsed time.

            Metrics that are unavailable for the current attempt are ``None``.

            The dictionary is returned only if `return_values` is True.
        :rtype: dict, optional

        :example usage:

        .. code-block:: python

            report = my_data_handler.report(verbose=True, return_values=True)
            print(report['capacity'])
        """
        if not self._stage_outcomes:
            if verbose:
                print("Please run the pipeline first!")
            return None
        clipped = getattr(self.daily_flags, "inverter_clipped", None)
        report = _reporting.pipeline_report(
            num_days=self.num_days,
            sampling=self.data_sampling,
            capacity=self.capacity_estimate,
            units=self.power_units,
            diagnostics=self.time_axis_diagnostics,
            quality=self.data_quality_score,
            clearness=self.data_clearness_score,
            clipping=self.inverter_clipping,
            clipped_fraction=np.mean(clipped)
            if clipped is not None and len(clipped)
            else None,
            capacity_change=self.capacity_changes,
            quality_warning=self.normal_quality_scores,
            time_shifts=self.time_shifts,
            timezone_advisory=self.possible_timezone_misalignment,
            outcomes=self._stage_outcomes,
        )
        if verbose:
            print(
                _reporting.format_pipeline_report(
                    report,
                    capacity=self.capacity_estimate,
                    units=self.power_units,
                    has_observations=self.raw_data_matrix is not None,
                )
            )
        return report if return_values else None

    def fix_dst(self) -> bool:
        """Convert known DST-affected timestamps to local standard time.

        This method assumes naive timestamps that follow the US Pacific
        daylight saving transition schedule. Ambiguous and nonexistent
        timestamps are dropped.

        :return: ``True`` if this call shifted timestamps or removed rows.
            Return ``False`` if the input was unchanged or correction had
            already run. The result reports a change to the input during
            this call. Call this method when the input is known to use DST.
        """
        if not self.__fix_dst_ran:
            df = self.data_frame_raw
            df_localized = df.tz_localize(
                "US/Pacific", ambiguous="NaT", nonexistent="NaT"
            )
            df_localized = df_localized[df_localized.index == df_localized.index]
            df_localized = df_localized.tz_convert("Etc/GMT+8")
            df_localized = df_localized.tz_localize(None)
            changed = not df.index.equals(df_localized.index)
            self.data_frame_raw = df_localized
            self.__fix_dst_ran = True
            return changed
        else:
            print("DST correction already performed on this data set.")
            return False

    def run_loss_factor_analysis(
        self,
        verbose=True,
        tau=0.9,
        num_harmonics=4,
        deg_type="linear",
        include_soiling=True,
        weight_seasonal=10e-2,
        weight_soiling_stiffness=5e-1,
        weight_soiling_sparsity=2e-2,
        weight_deg_nonlinear=10e4,
        deg_rate=None,
        use_capacity_change_labels=True,
    ):
        """
        Perform loss factor analysis on the processed data to estimate energy loss factors.

        This method performs a series of calculations to analyze the loss factors in the
        solar power data, including energy loss due to degradation, soiling, and other factors.

        The analysis is performed only if the pipeline has been successfully run. It uses the
        `LossFactorAnalysis` class to estimate degradation rates and energy losses based on
        various input parameters.

        :param verbose: If `True`, prints detailed information about the analysis and results.
                        Default is `True`.
        :param tau: Smoothing parameter for the analysis. Default is `0.9`.
        :param num_harmonics: Number of harmonics to include in the analysis. Default is `4`.
        :param deg_type: Type of degradation model to use ("linear" or "nonlinear"). Default is "linear".
        :param include_soiling: If `True`, includes soiling effects in the analysis. Default is `True`.
        :param weight_seasonal: Weight for seasonal effects in the analysis. Default is `10e-2`.
        :param weight_soiling_stiffness: Weight for soiling stiffness in the analysis. Default is `5e-1`.
        :param weight_soiling_sparsity: Weight for soiling sparsity in the analysis. Default is `2e-2`.
        :param weight_deg_nonlinear: Weight for nonlinear degradation in the analysis. Default is `10e4`.
        :param deg_rate: User-provided degradation rate. If `None`, the rate is estimated from the data. Default is `None`.
        :param use_capacity_change_labels: If `True`, uses capacity change labels in the analysis. Default is `True`.

        :return: None
            Prints the results of the loss factor analysis if `verbose` is `True`.
        :raises ValueError: If the input signal is declared in units other than W or kW.
        """
        self.loss_analysis = None
        name = "loss analysis"
        if not self._ran_pipeline:
            if verbose:
                print("Please run pipeline first.")
            return

        def fit_loss():
            analysis = LossFactorAnalysis(
                self.daily_signals.energy,
                capacity_change_labels=labels,
                outage_flags=~self.daily_flags.no_errors,
                energy_units=self.energy_units,
                tau=tau,
                num_harmonics=num_harmonics,
                deg_type=deg_type,
                include_soiling=include_soiling,
                weight_seasonal=weight_seasonal,
                weight_soiling_stiffness=weight_soiling_stiffness,
                weight_soiling_sparsity=weight_soiling_sparsity,
                weight_deg_nonlinear=weight_deg_nonlinear,
                deg_rate=deg_rate,
                use_capacity_change_labels=use_capacity_change_labels,
            )
            if deg_rate is None:
                analysis.estimate_degradation_rate(verbose=verbose)
            analysis.estimate_losses()
            if analysis.total_energy_loss is None or not np.isfinite(
                analysis.total_energy_loss
            ):
                raise _UnavailableResult(
                    "Loss analysis did not return usable energy losses."
                )
            self.loss_analysis = analysis

        def validate_options():
            if self.power_units not in POWER_TO_W:
                raise ValueError(
                    "Loss factor analysis requires power units 'W' or 'kW'."
                )
            if deg_type not in {"linear", "nonlinear", "none"}:
                raise ValueError(f"Unsupported degradation model: {deg_type!r}.")

        labels = (
            getattr(self.capacity_analysis, "labels", None)
            if use_capacity_change_labels
            else None
        )
        requires = ("matrix filling", "daily flags")
        if use_capacity_change_labels:
            requires += ("capacity change",)
        if (
            use_capacity_change_labels
            and labels is None
            and all(
                self._stage_outcomes[stage]["status"] in _USABLE for stage in requires
            )
        ):
            self._record_stage(
                name, "skipped", "Requested capacity change labels are unavailable."
            )
        else:
            self._run_stage(
                name, fit_loss, requires=requires, validate=validate_options
            )
            if (
                self.num_days is not None
                and self.num_days <= 365
                and self._stage_outcomes[name]["status"] != "skipped"
            ):
                self._stage_outcomes[name]["warning"] = _SHORT_RECORD_WARNING
            if verbose and self.loss_analysis is not None:
                print(_reporting.format_loss_report(self.loss_analysis.report()))
        if verbose and self.loss_analysis is None:
            print(_reporting.format_outcomes({name: self._stage_outcomes[name]}))

    def fit_statistical_clear_sky_model(
        self,
        quantile_level=0.9,
        nvals_dil=101,
        num_harmonics=[16, 3],
        regularization=0.1,
        solver="CLARABEL",
        verbose=False,
    ):
        """
        Fit statistical model of PV system clear sky response, using smooth, periodic quantile estimation. Uses new
        self.estimate_quantiles method, estimating a single default quantile level of 0.9.

        :param quantile_level: the quantile level to fit as the clear sky system response
        :type quantile_level: float
        :param nvals_dil: the number of data points to use for daily dilation
        :type nvals_dil: int
        :param num_harmonics: the number of Fourier harmonics to use for the daily (first) and yearly (second) periods
        :type num_harmonics: list
        :param regularization: stiffness weight for quantile fits (larger is more stiff)
        :type regularization: float
        :param solver: the cvxpy solver to invoke, default is CLARABEL
        :type solver: string
        :param verbose: print solver status
        :type verbose: boolean
        :return:

        """
        ql = np.atleast_1d(quantile_level)
        self.estimate_quantiles(
            nvals_dil=nvals_dil,
            quantile_levels=ql,
            num_harmonics=num_harmonics,
            regularization=regularization,
            solver=solver,
            verbose=verbose,
        )
        if self.quantile_object is None:
            return
        # the statistical clear sky fit (scsf) is the estimated quantile level
        self.scsf = self.quantile_object.quantiles_original[quantile_level]
        return

    def calculate_scsf_performance_index(self):
        """ """
        if self.scsf is None:
            print("No SCSF model detected. Fitting now...")
            self.fit_statistical_clear_sky_model()
        if self.scsf is None:
            return
        clear = self.scsf.reshape(self.raw_data_matrix.shape, order="F")
        clear_energy = np.nansum(clear, axis=0)
        measured_energy = np.nansum(self.raw_data_matrix, axis=0)
        pi = np.divide(measured_energy, clear_energy)
        return pi

    def _flag_key(self, name):
        """Use the same column key when writing and reading a Boolean flag."""
        if isinstance(self.data_frame.columns, pd.MultiIndex):
            return (name,) * self.data_frame.columns.nlevels
        return name

    def augment_data_frame(
        self, boolean_index, column_name, *, input_clock="corrected"
    ):
        """
        Add a column to the data frame (tabular) representation of the data,
        containing True/False values at each time stamp.
        Boolean index is a 1-D or 2-D numpy array of True/False values. If 1-D,
        array should be of length N, where N is the number of days in the data
        set. If 2-D, the array should be of size M X N where M is the number
        of measurements each day and N is the number of days.

        :param boolean_index: Length N or size M X N numpy array of booleans.
                              Masked entries are missing in both data frames.
        :param column_name: Name for column
        :param input_clock: Clock frame of a sub-daily mask. The default
                            ``"corrected"`` inverts the applied relative clock
                            correction before export. Use ``"observation"``
                            for masks already aligned to the observations,
                            such as ``boolean_masks.missing_values``. Daily
                            masks are indexed by date in either case.
        :return:
        """
        if input_clock not in ("corrected", "observation"):
            raise ValueError('input_clock must be "corrected" or "observation"')
        if self.data_frame is None:
            print("This DataHandler object does not contain a data frame.")
            return
        if boolean_index is None:
            print("No mask available for " + column_name)
            return
        column_name = self._flag_key(column_name)
        if column_name == self.seq_index_key:
            raise ValueError("The source-row identifier is reserved.")
        rows, days = self.raw_data_matrix.shape
        mask = np.asarray(boolean_index, dtype=bool)
        if mask.shape not in ((rows, days), (days,)):
            print("Boolean index shape does not match the data.")
            return

        def align(values):
            if values.ndim == 1:
                return np.repeat(values, rows)
            if input_clock == "corrected" and self.time_shifts:
                values = self.time_shift_analysis.invert_corrections(values)
            return values.ravel(order="F")

        flags = align(mask)
        if np.ma.is_masked(boolean_index):
            missing = align(np.ma.getmaskarray(boolean_index))
            flags = pd.arrays.BooleanArray(flags, missing)
        self.data_frame[column_name] = flags
        accepted = self.data_frame[self.seq_index_key].notna()
        source_flags = self.data_frame.loc[accepted].set_index(self.seq_index_key)[
            column_name
        ]
        self.data_frame_raw[column_name] = self.data_frame_raw[self.seq_index_key].map(
            source_flags
        )

    def make_data_matrix(self, use_col=None, start_day_ix=None, end_day_ix=None):
        df = self.data_frame
        if use_col is None:
            use_col = df.columns[0]
        interval = resolve_cadence(df.index)
        matrix, dates = make_2d(
            df, key=use_col, return_day_axis=True, sampling_interval=interval
        )
        selection = slice(start_day_ix, end_day_ix)
        day_index = dates[selection]
        if day_index.empty:
            raise ValueError(
                "No observation days remain after selecting the power column and date range."
            )
        self.raw_data_matrix = matrix[:, selection]
        self.day_index = day_index
        self.num_days = len(day_index)
        self.sampling_interval = interval
        self.data_sampling = interval.value / pd.Timedelta(minutes=1).value
        self.use_column = use_col
        self.data_frame = df.reindex(
            calendar_grid(day_index[0], day_index[-1], interval)
        )
        self.start_doy = day_index.dayofyear[0]

    def make_filled_data_matrix(self, zero_night=True, interp_day=True):
        self.filled_data_matrix = np.copy(self.raw_data_matrix)
        if zero_night:
            self.filled_data_matrix = zero_nighttime(
                self.raw_data_matrix, night_mask=~self.boolean_masks.daytime
            )
        if interp_day:
            matrix = self.filled_data_matrix
            if matrix.dtype.kind == "f":
                # Preserve straight ramps generated between low-precision observations.
                matrix = matrix.astype(
                    np.result_type(matrix.dtype, np.float64), copy=False
                )
            self.filled_data_matrix = interp_missing(matrix)
        else:
            msk = np.isnan(self.filled_data_matrix)
            self.filled_data_matrix[msk] = 0
        self.daily_signals.energy = (
            np.sum(self.filled_data_matrix, axis=0)
            * 24
            / self.filled_data_matrix.shape[0]
        )
        return

    @property
    def energy_units(self):
        """Units of the daily integral on the input scale."""
        if self.power_units in POWER_TO_W:
            return f"{self.power_units}h"
        if self.power_units is not None:
            return f"({self.power_units}) h"
        return None

    def generate_extra_matrix(self, column, new_index=None, key=None):
        key = self._embed_extra_matrix(column, new_index=new_index, key=key)
        if self.boolean_masks.daytime is not None:
            self._score_extra_matrix(key)

    def _embed_extra_matrix(self, column, new_index=None, key=None):
        grid = self.data_frame.index
        if new_index is not None and not pd.DatetimeIndex(new_index).astype(
            "datetime64[ns]"
        ).equals(grid.astype("datetime64[ns]")):
            raise ValueError("new_index must match the selected observation grid.")
        new_view = (
            self.data_frame[column]
            .to_numpy()
            .reshape(self.raw_data_matrix.shape, order="F")
        )
        if self.time_shifts:
            ts = self.time_shift_analysis
            new_view = ts.apply_corrections(new_view)
        if key is None:
            key = column
        self.extra_matrices[key] = new_view
        return key

    def _score_extra_matrix(self, key):
        mask = self.boolean_masks.daytime
        if np.any(mask):
            self.extra_quality_scores[key] = 1 - np.mean(
                np.isnan(self.extra_matrices[key][mask])
            )
        else:
            raise _UnavailableResult(
                "No daylight samples for extra-column quality scoring."
            )

    def get_daily_scores(self, threshold=0.2, solver=None):
        self.get_density_scores(threshold=threshold, solver=solver)
        self.get_linearity_scores()
        return

    def get_daily_flags(
        self,
        density_lower_threshold=0.6,
        density_upper_threshold=1.05,
        linearity_threshold=0.1,
    ):
        df, lf = make_quality_flags(
            self.daily_scores.density,
            self.daily_scores.linearity,
            density_lower_threshold=density_lower_threshold,
            density_upper_threshold=density_upper_threshold,
            linearity_threshold=linearity_threshold,
        )
        self.daily_flags.density = df
        self.daily_flags.linearity = lf
        self.daily_flags.flag_no_errors()
        # scores should typically cluster within threshold values, if they
        # don't, we mark normal_quality_scores as false
        scores = np.c_[self.daily_scores.density, self.daily_scores.linearity]
        finite = np.isfinite(scores).all(axis=1)
        finite_scores = scores[finite]
        num_finite = len(finite_scores)
        quality_clustering = np.full(len(scores), -1, dtype=int)
        if num_finite:
            quality_clustering[finite] = DBSCAN(
                eps=0.03, min_samples=int(max(0.01 * num_finite, 3))
            ).fit_predict(finite_scores)
        # Count the number of days that cluster to the main group but fall
        # outside the decision boundaries
        labels = quality_clustering[finite]
        density, linearity = finite_scores.T
        day_counts = [
            np.logical_or(
                linearity[labels == lb] > linearity_threshold,
                np.logical_or(
                    density[labels == lb] < density_lower_threshold,
                    density[labels == lb] > density_upper_threshold,
                ),
            )
            for lb in set(labels)
        ]
        self.normal_quality_scores = np.any(
            [np.sum(day_count) <= max(5e-3 * num_finite, 1) for day_count in day_counts]
        )
        self.__density_lower_threshold = density_lower_threshold
        self.__density_upper_threshold = density_upper_threshold
        self.__linearity_threshold = linearity_threshold
        self.daily_scores.quality_clustering = quality_clustering

    def get_density_scores(self, threshold=0.2, solver=None):
        if self.raw_data_matrix is None:
            print("Generate a raw data matrix first.")
            return
        scores, density, fit = _density_scores(self.raw_data_matrix, threshold, solver)
        self.daily_scores.density = scores
        self.daily_signals.density = density
        self.daily_signals.seasonal_density_fit = fit.components["seasonal"]
        self.daily_signals.density_fit_diagnostics = fit.diagnostics
        return

    def get_linearity_scores(self):
        """Score straight ramps on the filled matrix and its current daylight grid.

        The pipeline uses provisional daylight and records the score and mask
        before clock correction. The scoring mask is available as
        `boolean_masks.linearity_daylight`.
        """
        if self.daily_scores is None:
            return
        filled = self.filled_data_matrix
        daylight = self.boolean_masks.daytime
        if filled is None or daylight is None or self.sampling_interval is None:
            self.daily_scores.linearity = None
            self.boolean_masks.infill = self.boolean_masks.linearity_daylight = None
            print("Generate a filled data matrix and estimate daylight first.")
            return

        if self.capacity_estimate is None:
            finite = filled[np.isfinite(filled)]
            self.capacity_estimate = (
                np.quantile(finite, 0.95) if finite.size else np.nan
            )
        ls, im = make_linearity_scores(
            filled,
            self.capacity_estimate,
            sampling_interval=self.sampling_interval,
            daylight_mask=daylight,
        )
        self.daily_scores.linearity = ls
        self.boolean_masks.infill = im
        self.boolean_masks.linearity_daylight = daylight
        return

    def score_data_set(self):
        num_days = self.raw_data_matrix.shape[1]
        try:
            self.data_quality_score = np.sum(self.daily_flags.no_errors) / num_days
        except TypeError:
            self.data_quality_score = None
        try:
            self.data_clearness_score = np.sum(self.daily_flags.clear) / num_days
        except TypeError:
            self.data_clearness_score = None
        return

    def clipping_check(self, solver="CLARABEL", *, solver_options=None):
        self.inverter_clipping = self.num_clip_points = None
        self.daily_scores.clipping_1 = self.daily_scores.clipping_2 = None
        self.daily_flags.inverter_clipped = None
        self.boolean_masks.clipped_times = None
        if self.clipping_analysis is None:
            self.clipping_analysis = ClippingDetection()
        self.clipping_analysis.check_clipping(
            self.filled_data_matrix,
            no_error_flag=self.daily_flags.no_errors,
            solver=solver,
            solver_options=solver_options,
        )
        self.inverter_clipping = self.clipping_analysis.inverter_clipping
        self.num_clip_points = self.clipping_analysis.num_clip_points
        self.daily_scores.clipping_1 = self.clipping_analysis.clip_stat_1
        self.daily_scores.clipping_2 = self.clipping_analysis.clip_stat_2
        self.daily_flags.inverter_clipped = self.clipping_analysis.clipped_days

    def find_clipped_times(self, solver_convex="CLARABEL", *, solver_options=None):
        if self.clipping_analysis is None:
            self.clipping_check(solver=solver_convex, solver_options=solver_options)
        self.clipping_analysis.find_clipped_times()
        self.boolean_masks.clipped_times = self.clipping_analysis.clipping_mask

    def capacity_clustering(
        self, solver=None, plot=False, figsize=(8, 6), show_clusters=True
    ):
        if self.capacity_analysis is None:
            self.capacity_analysis = CapacityChange()
            self.capacity_analysis.run(
                self.filled_data_matrix,
                filter=self.daily_flags.no_errors,
                quantile=1.00,
                solver=solver,
            )
        if len(set(self.capacity_analysis.labels)) > 1:
            self.capacity_changes = True
            self.daily_flags.capacity_cluster = self.capacity_analysis.labels
        else:
            self.capacity_changes = False
        if plot:
            try:
                xs = self.day_index.to_pydatetime()
            except AttributeError:
                xs = np.arange(self.num_days)
            return self.capacity_analysis._plot_detection(
                xs,
                no_errors=self.daily_flags.no_errors,
                figsize=figsize,
                show_clusters=show_clusters,
            )

    def auto_fix_time_shifts(
        self,
        round_shifts_to_hour=True,
        w1=None,
        w2=1e-3,
        estimator="srss",
        threshold=0.005,
        periodic_detector=False,
        solver=None,
    ):
        """Fit and apply a relative clock correction to the filled matrix.

        Re-fitting uses the same input clock. Use ``run_pipeline`` to also
        refresh the daylight bounds and align extra columns.
        """
        filled = self.filled_data_matrix
        if self.time_shifts:
            filled = self.time_shift_analysis.invert_corrections(filled)
        minimum, maximum = np.nanquantile(filled, [0.05, 0.95])
        metric = (filled - minimum) / (maximum - minimum)

        analysis = TimeShift()
        if self.data_clearness_score is not None and self.data_clearness_score >= 0.3:
            use_ixs = self.daily_flags.clear
        else:
            use_ixs = self.daily_flags.no_errors
        ########## Updates to timeshift algorithm, 6/2023 ##########
        # If running with any solver other than QSS: solve convex problem
        # If running with QSS without a set w1: run w1 meta-opt with convex problem,
        # then subsequently solve nonconvex problem with set w1 as found in convex solution
        # If running with QSS with a set w1: solve nonconvex problem
        if w1 is None or solver != "QSS":
            # Run with convex formulation first
            analysis.run(
                metric,
                use_ixs=use_ixs,
                w1=w1,
                w2=w2,
                solar_noon_estimator=estimator,
                threshold=threshold,
                periodic_detector=periodic_detector,
                solver=solver,
                sum_card=False,
                round_shifts_to_hour=round_shifts_to_hour,
            )

        if solver == "QSS":
            if w1 is not None:
                # Run with nonconvex formulation and set w1
                analysis.run(
                    metric,
                    use_ixs=use_ixs,
                    w1=w1,
                    w2=w2,
                    solar_noon_estimator=estimator,
                    threshold=threshold,
                    periodic_detector=periodic_detector,
                    solver=solver,
                    sum_card=True,
                    round_shifts_to_hour=round_shifts_to_hour,
                )
            else:
                # If solver is QSS, run with nonconvex formulation again
                # using best_w1 from convex solution
                analysis.run(
                    metric,
                    use_ixs=use_ixs,
                    w1=analysis.best_w1,
                    w2=w2,
                    solar_noon_estimator=estimator,
                    threshold=threshold,
                    periodic_detector=periodic_detector,
                    solver=solver,
                    sum_card=True,
                    round_shifts_to_hour=round_shifts_to_hour,
                )

        rolls = analysis.roll_by_index
        if np.shape(rolls) != (filled.shape[1],) or not np.isfinite(rolls).all():
            raise _UnavailableResult(
                "Time shift fit did not return usable corrections."
            )
        time_shifts = bool(np.any(rolls))
        corrected = analysis.apply_corrections(filled) if time_shifts else filled
        self.time_shift_analysis = analysis
        self.filled_data_matrix = corrected
        self.time_shifts = time_shifts

    @property
    def corrected_observed_matrix(self):
        """Observed samples and NaNs on the clock used for pipeline analysis."""
        if self.time_shifts:
            return self.time_shift_analysis.apply_corrections(self.raw_data_matrix)
        return self.raw_data_matrix

    def detect_clear_days(
        self, smoothness_threshold=0.9, energy_threshold=0.8, solver=None
    ):
        if self.filled_data_matrix is None:
            print("Generate a filled data matrix first.")
            return
        self.clear_day_analysis = ClearDayDetection()
        clear_days = self.clear_day_analysis.find_clear_days(
            self.filled_data_matrix,
            smoothness_threshold=smoothness_threshold,
            energy_threshold=energy_threshold,
            solver=solver,
        )
        # Remove days that are marginally low density, but otherwise pass
        # the clearness test. Occasionally, we find an early morning or late
        # afternoon inverter outage on a clear day is still detected as clear.
        # Added July 2020 --BM
        clear_days = np.logical_and(clear_days, self.daily_scores.density > 0.9)
        self.daily_flags.flag_clear_cloudy(clear_days)
        return

    def setup_location_and_orientation_estimation(
        self,
        gmt_offset,
        solar_noon_method="optimized_estimates",
        daylight_method="optimized_estimates",
        data_matrix="filled",
        daytime_threshold=0.001,
    ):
        """
        Sets up the location and orientation estimation for the system using the
        `ConfigurationEstimator` from the `pvsystemprofiler` package.

        This method initializes an instance of `ConfigurationEstimator` with the
        provided parameters and assigns it to the `parameter_estimation` attribute.

        :param gmt_offset:
            The GMT offset for the location in hours. This value adjusts for the
            local time zone relative to GMT.

        :param solar_noon_method:
            Method for estimating solar noon. Options include "optimized_estimates"
            (default) and other methods depending on the estimator's implementation.

        :param daylight_method:
            Method for estimating daylight hours. Options include "optimized_estimates"
            (default) and other methods depending on the estimator's implementation.

        :param data_matrix:
            The type of data matrix to use. Default is "filled". This parameter
            specifies how missing data should be handled.

        :param daytime_threshold:
            The threshold for determining daytime. Default is 0.001.

        :return:
            None. The method sets the `parameter_estimation` attribute of the DataHandler object
            to an instance of `ConfigurationEstimator`.
        """
        try:
            from pvsystemprofiler.estimator import ConfigurationEstimator
        except ImportError:
            print("Please install pv-system-profiler package")
            return
        if not self._ran_pipeline:
            self.run_pipeline()
        self.parameter_estimation = None
        stage = "location and orientation setup"
        requires = ["matrix filling", "clear days", "clipping"]
        if "optimized_estimates" in (solar_noon_method, daylight_method):
            requires.insert(0, "final daylight")
        if (
            all(self._stage_usable(name) for name in requires)
            and self.day_index is None
        ):
            self._record_stage(stage, "skipped", "Requires a dated observation grid.")
            return

        def configure():
            self.parameter_estimation = ConfigurationEstimator(
                self,
                gmt_offset,
                solar_noon_method=solar_noon_method,
                daylight_method=daylight_method,
                data_matrix=data_matrix,
                daytime_threshold=daytime_threshold,
            )

        self._run_stage(stage, configure, requires=requires, propagate=(ValueError,))

    def __help_param_est(self):
        if self.parameter_estimation is None:
            if self.gmt_offset is not None:
                self.setup_location_and_orientation_estimation(self.gmt_offset)
            else:
                m = "Please run setup_location_and_orientation_estimation\n"
                m += "method and provide a GMT offset value first"
                print(m)
        return self.parameter_estimation is not None

    def estimate_longitude(self, estimator="fit_l1", eot_calculation="duffie"):
        """
        Estimates the longitude of the system's location.

        This method uses the configured parameter estimator to calculate the longitude
        based on the Equation of Time (EOT) calculation methods.

        :param estimator: The method to use for fitting the longitude estimation.
                          Options include "fit_l1" for L1 norm fitting. Default is "fit_l1".
        :param eot_calculation: The method to use for calculating the Equation of Time.
                                Options include "duffie" for Duffie method. Default is "duffie".

        :return: The estimated longitude of the system's location.

        :raises: ValueError if the parameter estimator is not ready for use.
        """
        ready = self.__help_param_est()
        if ready:
            self.parameter_estimation.estimate_longitude(
                estimator=estimator, eot_calculation=eot_calculation
            )
            return self.parameter_estimation.longitude

    def estimate_latitude(self):
        """
        Estimate the latitude of the system based on the current parameter estimation.

        This method uses the `parameter_estimation` object to perform latitude estimation.
        The method will only proceed if the `__help_param_est` method indicates that
        the parameters are ready for estimation.

        :return: float
            The estimated latitude of the system in decimal degrees.

        :raises AttributeError:
            If `parameter_estimation` or its `estimate_latitude` method is not available.
        :raises Exception:
            If the parameters are not ready for estimation.
        """
        ready = self.__help_param_est()
        if ready:
            self.parameter_estimation.estimate_latitude()
            return self.parameter_estimation.latitude

    def estimate_orientation(
        self,
        latitude=None,
        longitude=None,
        tilt=None,
        azimuth=None,
        day_interval=None,
        x1=0.9,
        x2=0.9,
    ):
        """
        Estimate the orientation of the system, including tilt and azimuth angles. It relies on
        previously set up parameter estimation configurations.

        :param latitude: Optional latitude of the system. If not provided, will use the
                         previously estimated value.
        :param longitude: Optional longitude of the system. If not provided, will use the
                          previously estimated value.
        :param tilt: Optional tilt angle of the system in degrees. If not provided, will use
                     the previously estimated value.
        :param azimuth: Optional azimuth angle of the system in degrees. If not provided, will
                        use the previously estimated value.
        :param day_interval: Optional interval in days for the estimation. If not provided,
                             the default value will be used.
        :param x1: Optional weight factor for the first parameter. Default is 0.9.
        :param x2: Optional weight factor for the second parameter. Default is 0.9.

        :return: A tuple containing the estimated tilt and azimuth angles. The values are in
                 degrees.

        :rtype: tuple(float, float)

        :raises AttributeError: If parameter estimation has not been properly initialized.
        """
        ready = self.__help_param_est()
        if ready:
            self.parameter_estimation.estimate_orientation(
                longitude=longitude,
                latitude=latitude,
                tilt=tilt,
                azimuth=azimuth,
                day_interval=day_interval,
                x1=x1,
                x2=x2,
            )
            tilt = self.parameter_estimation.tilt
            az = self.parameter_estimation.azimuth
            return tilt, az

    def estimate_location_and_orientation(self, day_interval=None, x1=0.9, x2=0.9):
        """
        Estimates the location (latitude and longitude) and orientation (tilt and azimuth) of the system.

        This method utilizes the `parameter_estimation` object to estimate the system's geographic location
        and orientation based on the provided parameters.

        :param day_interval: (Optional) The interval of days used for estimation. If `None`, defaults to internal settings.
        :type day_interval: float or None, optional

        :param x1: Weight factor for optimization. Defaults to 0.9.
        :type x1: float, optional

        :param x2: Weight factor for optimization. Defaults to 0.9.
        :type x2: float, optional

        :return: A tuple containing the estimated latitude, longitude, tilt, and azimuth of the system.
        :rtype: tuple of (float, float, float, float)

        :raises: Exception if the parameter estimation is not properly initialized.
        """
        ready = self.__help_param_est()
        if ready:
            self.parameter_estimation.estimate_all(
                day_interval=day_interval, x1=x1, x2=x2
            )
            lat = self.parameter_estimation.latitude
            lon = self.parameter_estimation.longitude
            tilt = self.parameter_estimation.tilt
            az = self.parameter_estimation.azimuth
            return lat, lon, tilt, az

    def plot_heatmap(
        self,
        matrix="raw",
        flag=None,
        figsize=(12, 6),
        scale_to_kw=True,
        year_lines=True,
        units=None,
    ):
        """
        Plot a heatmap of the data matrix, with options to scale the data,
        add year lines, and customize the figure size and units.

        :param matrix: The data matrix to plot. Options are "raw", "filled", or any key in `self.extra_matrices`.
                       Default is "raw".
        :type matrix: str, optional

        :param flag: A flag to apply to the data matrix. If `None`, no flag is applied. Default is `None`. Options are:
                    'good', 'bad', 'sunny', 'cloudy', and 'clipping'.
        :type flag: str, optional

        :param figsize: The size of the figure to create. Default is (12, 6).
        :type figsize: tuple, optional

        :param scale_to_kw: Whether to scale the data to kiloWatts if the power units are in Watts. Default is `True`.
        :type scale_to_kw: bool, optional

        :param year_lines: Whether to add lines indicating the start of each year. Default is `True`.
        :type year_lines: bool, optional

        :param units: The units to use for the data. If `None`, the function will determine the units based on
                      `scale_to_kw` and `self.power_units`. Default is `None`.
        :type units: str, optional

        :return: None
        """

        if matrix == "raw":
            mat = np.copy(self.raw_data_matrix)
        elif matrix == "filled":
            mat = np.copy(self.filled_data_matrix)
        elif matrix in self.extra_matrices.keys():
            mat = self.extra_matrices[matrix]
        else:
            return
        if units is None:
            if scale_to_kw and self.power_units == "W":
                mat = mat / 1000
                units = "kW"
            else:
                units = self.power_units
        if flag is None:
            flagged_days, title = None, None
        elif flag == "good":
            flagged_days, title = self.daily_flags.no_errors, "good days flagged"
        elif flag == "bad":
            flagged_days, title = ~self.daily_flags.no_errors, "bad days flagged"
        elif flag in ["clear", "sunny"]:
            flagged_days, title = self.daily_flags.clear, "clear days flagged"
        elif flag == "cloudy":
            flagged_days, title = self.daily_flags.cloudy, "cloudy days flagged"
        elif flag == "clipping":
            flagged_days = self.daily_flags.inverter_clipped
            title = "days with inverter clipping flagged"
        else:
            print("Unknown daily flag. Please use one of the following:")
            print("good, bad, sunny, cloudy, clipping")
            return
        return _plots._plot_flagged_heatmap(
            mat, flagged_days, title, self.day_index, units, year_lines, figsize
        )

    def plot_daily_signals(
        self,
        boolean_index=None,
        start_day=0,
        num_days=5,
        filled=True,
        ravel=True,
        figsize=(12, 6),
        color=None,
        alpha=None,
        label=None,
        boolean_mask=None,
        mask_label=None,
        show_clear_model=True,
        show_legend=False,
        marker=None,
    ):
        """
        Plot daily signals from the data matrix.

        This function generates a plot of daily signals from the data matrix, with options to
        select specific days, apply boolean masks, and customize the appearance of the plot.

        :param boolean_index: Boolean index to select specific days. Default is None.
        :type boolean_index: List[bool] or None, optional

        :param start_day: The starting day for the plot. Can be an integer or a date string. Default is 0.
        :type start_day: int or str, optional

        :param num_days: The number of days to include in the plot. Default is 5.
        :type num_days: int, optional

        :param filled: Whether to use the filled data matrix. If False, uses the raw data matrix. Default is True.
        :type filled: bool, optional

        :param ravel: Whether to ravel the data matrix for plotting. Default is True.
        :type ravel: bool, optional

        :param figsize: The size of the figure to create. Default is (12, 6).
        :type figsize: tuple, optional

        :param color: The color of the plot lines. Default is None.
        :type color: str or None, optional

        :param alpha: The alpha transparency of the plot lines. Default is None.
        :type alpha: float or None, optional

        :param label: The label for the plot lines. Default is None.
        :type label: str or None, optional

        :param boolean_mask: A boolean mask to apply to the data. Default is None.
        :type boolean_mask: List[bool] or None, optional

        :param mask_label: Label for the boolean mask. Default is None.
        :type mask_label: str or None, optional

        :param show_clear_model: Whether to show the clear sky model in the plot. Default is True.
        :type show_clear_model: bool, optional

        :param show_legend: Whether to show the legend in the plot. Default is False.
        :type show_legend: bool, optional

        :param marker: Marker style for the plot. Default is None.
        :type marker: str or None, optional
        """
        if type(start_day) is not int:
            try:
                loc = self.day_index == start_day
                start_day = np.arange(self.num_days)[loc][0]
            except IndexError:
                print("Please use an integer or a date string for 'start_day'")
                return
        if boolean_index is None:
            boolean_index = np.s_[:]
        i = start_day
        j = start_day + num_days
        slct = np.s_[np.arange(self.num_days)[boolean_index][i:j]]
        if filled:
            plot_data = self.filled_data_matrix[:, slct]
        else:
            plot_data = self.raw_data_matrix[:, slct]
        if ravel:
            plot_data = plot_data.ravel(order="F")
        if self.day_index is not None:
            rows = self.raw_data_matrix.shape[0]
            offsets = pd.to_timedelta(
                np.arange(rows) * self.sampling_interval.value, unit="ns"
            )
            if ravel:
                xs = self.day_index[slct].repeat(rows) + np.tile(offsets, len(slct))
            else:
                day = self.day_index[slct[0] if len(slct) else start_day]
                xs = day + offsets
        else:
            xs = np.arange(len(plot_data))
        if boolean_mask is not None:
            m, n = self.raw_data_matrix.shape
            index_shape = boolean_mask.shape
            cond1 = index_shape == (m, n)
            cond2 = index_shape == (n,)
            if cond1:
                plot_flags = boolean_mask[:, slct].ravel(order="F")
            elif cond2:
                temp_bool = np.tile(boolean_mask, (m, 1))
                plot_flags = temp_bool[:, slct].ravel(order="F")
        else:
            plot_flags = None
        plot_model = None
        if show_clear_model and self.scsf is not None:
            plot_model = self.scsf.reshape(self.raw_data_matrix.shape, order="F")
            plot_model = plot_model[:, slct].ravel(order="F")
        return _plots._plot_daily_signals(
            xs,
            plot_data,
            flags=plot_flags,
            model=plot_model,
            figsize=figsize,
            color=color,
            alpha=alpha,
            label=label,
            mask_label=mask_label,
            show_legend=show_legend,
            marker=marker,
        )

    def plot_density_signal(self, flag=None, show_fit=False, figsize=(8, 6)):
        """
        Plot the daily signal density.

        This function generates a plot that visualizes the daily signal density.
        It can optionally flag certain days and show a seasonal density fit.

        :param flag: A flag to apply to the data matrix. Options are:
                     - "density": Flag density outlier days.
                     - "good": Flag good days.
                     - "bad": Flag bad days.
                     - "clear" or "sunny": Flag clear days.
                     - "cloudy": Flag cloudy days.
                     - A boolean array indicating which days to flag.
                     Default is None.
        :type flag: str or array-like, optional

        :param show_fit: Whether to show the seasonal density fit. Default is False.
        :type show_fit: bool, optional

        :param figsize: The size of the figure. Default is (8, 6).
        :type figsize: tuple, optional

        :return: The figure containing the density signal analysis.
        :rtype: matplotlib.figure.Figure
        """
        if self.daily_signals.density is None:
            return
        try:
            xs = self.day_index.to_pydatetime()
        except AttributeError:
            xs = np.arange(len(self.daily_signals.density))
        flagged, suffix = flag, ", days flagged"
        if isinstance(flag, str):
            if flag == "density":
                flagged, suffix = (
                    ~self.daily_flags.density,
                    ", density outlier days flagged",
                )
            else:
                flagged, suffix = _select_daily_plot_flag(self.daily_flags, flag)
        return _plots._plot_density_signal(
            xs,
            self.daily_signals.density,
            flagged=flagged,
            suffix=suffix,
            seasonal_fit=self.daily_signals.seasonal_density_fit if show_fit else None,
            lower_threshold=(
                0.6
                if self.__density_lower_threshold is None
                else self.__density_lower_threshold
            ),
            upper_threshold=(
                1.05
                if self.__density_upper_threshold is None
                else self.__density_upper_threshold
            ),
            figsize=figsize,
        )

    def plot_data_quality_scatter(self, figsize=(6, 5)):
        """
        Plot a scatter plot of data quality scores.

        This function generates a scatter plot that visualizes the density and linearity scores
        for each day in the data set. It uses the quality clustering labels to color-code the points
        and includes decision boundaries for density and linearity thresholds.

        :param figsize: The size of the figure to create. Default is (6, 5).
        :type figsize: tuple, optional

        :return: The figure containing the scatter plot of data quality scores.
        :rtype: matplotlib.figure.Figure
        """
        return _plots._plot_data_quality_scatter(
            self.daily_scores.density,
            self.daily_scores.linearity,
            self.daily_scores.quality_clustering,
            self.__linearity_threshold,
            self.__density_upper_threshold,
            self.__density_lower_threshold,
            figsize,
        )

    def plot_daily_energy(self, flag=None, figsize=(8, 6), units=None):
        """
        Plot the daily energy production.

        This function generates a plot that visualizes the daily energy production.
        It can optionally flag certain days based on the provided flag parameter.

        :param flag: A flag to apply to the data matrix. Options are "good", "bad", "clear", "sunny", or "cloudy". Default is None.
        :type flag: str, optional

        :param figsize: The size of the figure to create. Default is (8, 6).
        :type figsize: tuple, optional

        :param units: Display units. Defaults to the stored integral units.
                      Electrical energy can be displayed in Wh or kWh.
        :type units: str, optional

        :return: The figure showing the daily energy analysis.
        :rtype: matplotlib.figure.Figure
        """
        if self.filled_data_matrix is None:
            return
        source_units = self.energy_units
        if units is None:
            units = source_units
        energy = self.daily_signals.energy * unit_scale(
            source_units, units, ENERGY_TO_WH
        )
        try:
            xs = self.day_index.to_pydatetime()
        except AttributeError:
            xs = np.arange(len(self.daily_signals.density))
        flagged, suffix = _select_daily_plot_flag(self.daily_flags, flag)
        return _plots._plot_daily_energy(
            xs,
            energy,
            electrical=source_units in ENERGY_TO_WH,
            units=units,
            flagged=flagged,
            suffix=suffix,
            figsize=figsize,
        )

    def plot_clipping(self, figsize=(10, 8)):
        """
        Plot the clipping analysis results.

        This function generates a plot that visualizes the clipping scores and highlights
        the days with inverter clipping.

        :param figsize: The size of the figure to create. Default is (10, 8).
        :type figsize: tuple, optional

        :return: The figure of the clipping analysis results.
        :rtype: matplotlib.figure.Figure
        """
        if self.daily_scores is None:
            return
        if self.daily_scores.clipping_1 is None:
            return
        try:
            xs = self.day_index.to_pydatetime()
        except AttributeError:
            xs = np.arange(len(self.daily_signals.density))
        return ClippingDetection._plot_scores(
            xs,
            self.daily_scores.clipping_1,
            self.daily_scores.clipping_2,
            self.daily_flags.inverter_clipped,
            self.inverter_clipping,
            figsize,
        )

    def plot_daily_max_pdf(self, figsize=(8, 6)):
        """
        Plot the PDF (Probability Density Function) of the daily maximum values.

        This function generates a plot that visualizes the PDF of the daily maximum values
        from the clipping analysis.

        :param figsize: The size of the figure to create. Default is (8, 6).
        :type figsize: tuple, optional

        :return: The figure containing the PDF of the daily maximum values.
        :rtype: matplotlib.figure.Figure
        """
        return self.clipping_analysis.plot_pdf(figsize=figsize)

    def plot_daily_max_cdf(self, figsize=(10, 6)):
        """
        Plot the CDF (Cumulative Distribution Function) of the daily maximum values.

        This function generates a plot that visualizes the CDF of the daily maximum values
        from the clipping analysis.

        :param figsize: The size of the figure to create. Default is (10, 6).
        :type figsize: tuple, optional

        :return: The figure containing the CDF of the daily maximum values.
        :rtype: matplotlib.figure.Figure
        """
        return self.clipping_analysis.plot_cdf(figsize=figsize)

    def plot_daily_max_cdf_and_pdf(self, figsize=(10, 6)):
        """
        Plot both the CDF (Cumulative Distribution Function) and PDF (Probability Density Function)
        of the daily maximum values.

        This function generates a plot that includes both the CDF and PDF of the daily maximum values
        from the clipping analysis.

        :param figsize: The size of the figure to create. Default is (10, 6).
        :type figsize: tuple, optional

        :return: The plot containing both the CDF and PDF of the daily maximum values.
        :rtype: matplotlib.figure.Figure
        """
        return self.clipping_analysis.plot_both(figsize=figsize)

    def plot_cdf_analysis(self, figsize=(12, 6)):
        """
        Plot the CDF (Cumulative Distribution Function) analysis results.

        This function generates a plot that visualizes the differences in the CDF analysis
        using the `plot_diffs` method from the `clipping_analysis` attribute.

        :param figsize: The size of the figure to create. Default is (12, 6).
        :type figsize: tuple, optional

        :return: The figure containing the CDF analysis plot.
        :rtype: matplotlib.figure.Figure
        """
        return self.clipping_analysis.plot_diffs(figsize=figsize)

    def plot_capacity_change_analysis(self, figsize=(8, 6), show_clusters=True):
        """
        Plot the capacity change analysis results.

        This function generates a plot that visualizes the results of the capacity change analysis.
        It uses the `capacity_clustering` method to create the plot and can optionally show clusters.

        :param figsize: The size of the figure to create. Default is (8, 6).
        :type figsize: tuple, optional

        :param show_clusters: Whether to show clusters in the plot. Default is True.
        :type show_clusters: bool, optional

        :return: The figure containing the capacity change analysis plot.
        :rtype: matplotlib.figure.Figure
        """
        fig = self.capacity_clustering(
            plot=True, figsize=figsize, show_clusters=show_clusters
        )
        return fig

    def plot_time_shift_analysis_results(self, figsize=(8, 6), show_filter=True):
        """
        Plot the results of the time shift analysis.

        This function generates a plot that visualizes the results of the time shift analysis,
        including the daily solar noon metric, the shift detector, and the signal model. It also
        optionally highlights the filtered days.

        :param figsize: The size of the figure to create. Default is (8, 6).
        :type figsize: tuple, optional

        :param show_filter: If `True`, highlights the filtered days in the plot. Default is `True`.
        :type show_filter: bool, optional

        :return: The plot figure.
        :rtype: matplotlib.figure.Figure
        """
        if self.time_shift_analysis is not None:
            return self.time_shift_analysis._plot_detection(
                self.day_index,
                figsize=figsize,
                show_filter=show_filter,
            )
        else:
            print(
                "Please run the time shift analysis first by setting 'fix_shifts=True' when "
                "running the pipeline, e.g., 'DataHandler.run_pipeline(fix_shifts=True)'."
            )

    def plot_circ_dist(self, flag="good", num_bins=12 * 4, figsize=(8, 8)):
        """
        Plot a circular distribution of days based on the specified flag.

        This function generates a polar plot showing the distribution of days
        throughout the year based on the provided flag. The plot is divided into
        bins, and the number of days in each bin is represented as bars.

        :param flag: The type of days to plot. Options are "good", "bad", "clear", "sunny", or "cloudy".
                     Default is "good".
        :type flag: str, optional

        :param num_bins: The number of bins to divide the year into. Default is 48 (12 * 4).
        :type num_bins: int, optional

        :param figsize: The size of the figure to create. Default is (8, 8).
        :type figsize: tuple, optional

        """
        title = "Calendar distribution of "
        if flag == "good":
            slct = self.daily_flags.no_errors
            title += "good days"
        elif flag == "bad":
            slct = ~self.daily_flags.no_errors
            title += "bad days"
        elif flag in ["clear", "sunny"]:
            slct = self.daily_flags.clear
            title += "clear days"
        elif flag == "cloudy":
            slct = self.daily_flags.cloudy
            title += "cloudy days"
        circ_data = (
            (self.start_doy + np.arange(self.num_days)[slct]) % 365 * 2 * np.pi / 365
        )
        return _plots._plot_circular_distribution(circ_data, num_bins, figsize, title)

    def apply_time_dilation(self, nvals_dil=101):
        if self._ran_pipeline and not self._stage_usable("final daylight"):
            self._record_stage("time dilation", "skipped", "Requires final daylight.")
            return
        # Apply time dilation
        dil = Dilation(self, nvals_dil=nvals_dil)
        self.dilation_object = dil
        sig_dilated = dil.signal_dil
        self.sig_dilated = sig_dilated

    def estimate_quantiles(
        self,
        nvals_dil=101,
        quantile_levels=[0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.90, 0.98],
        num_harmonics=[16, 3],
        regularization=0.1,
        solver="CLARABEL",
        verbose=False,
    ):
        if self._ran_pipeline and not self._stage_usable("final daylight"):
            self._record_stage("quantiles", "skipped", "Requires final daylight.")
            return
        pvq = PVQuantiles(
            self,
            nvals_dil=nvals_dil,
            num_harmonics=num_harmonics,
            regularization=regularization,
            solver=solver,
            verbose=verbose,
        )
        pvq.estimate_quantiles(quantile_levels=quantile_levels)
        self.quantile_object = pvq

    def detect_clear_sky(
        self,
        quantile_level=0.90,
        threshold_low=None,
        threshold_high=None,
        stickiness_high=None,
        stickiness_low=None,
        loss_correction=True,
        verbose=False,
        nvals_dil=101,
        num_harmonics=[16, 3],
        regularization=0.1,
        solver="CLARABEL",
        *,
        state_cost="graded",
    ):
        """Classify contiguous daylight segments independently and mark night non-clear.

        The default graded costs cross at ratios of 0.85 and 1.10 to the fitted
        quantile. The transition costs are 2.0 to enter clear and 0.5 to leave.
        Pass ``state_cost="binary"`` for binary emissions with default thresholds
        of 0.75 and 1.20 and transition costs of 4.0 and 0.1. Explicit threshold
        and transition arguments override the defaults for the selected mode.
        """
        if self._ran_pipeline and not self._stage_usable("final daylight"):
            self._record_stage("clear sky", "skipped", "Requires final daylight.")
            return

        self.clearsky_object = self.clearsky_sig = self.boolean_masks.clear_times = None
        factors = None
        if loss_correction:
            if self._ran_pipeline and self.power_units not in POWER_TO_W:
                reason = "Loss correction requires power units 'W' or 'kW'."
                self._record_stage("clear sky", "skipped", reason)
                if verbose:
                    print(reason)
                return
            if self.loss_analysis is None:
                self.run_loss_factor_analysis(verbose=verbose)
            if self.loss_analysis is not None and self._stage_usable("loss analysis"):
                factors = self.loss_analysis._clear_sky_factors(self.num_days)
            if factors is None:
                reason = "Requires usable, aligned degradation and soiling factors."
                if self._ran_pipeline:
                    self._record_stage("clear sky", "skipped", reason)
                if verbose:
                    print(reason)
                return

        def classify():
            ql = quantile_level
            if (
                self.quantile_object is None
                or ql not in self.quantile_object.quantile_levels
            ):
                if verbose:
                    print(f"Estimating q{ql} level first...")
                self.estimate_quantiles(
                    quantile_levels=[ql],
                    nvals_dil=nvals_dil,
                    num_harmonics=num_harmonics,
                    regularization=regularization,
                    solver=solver,
                    verbose=verbose,
                )
            q_undilated = self.quantile_object.quantiles_original[ql]
            signal = self.quantile_object.sig_original
            if factors is not None:
                signal = (
                    signal.reshape(self.raw_data_matrix.shape, order="F")
                    / factors["soiling"]
                    / factors["degradation"]
                ).ravel(order="F")
            daytime = self.boolean_masks.daytime
            csd = ClearSkyDetection(
                signal,
                q_undilated,
                threshold_low=threshold_low,
                threshold_high=threshold_high,
                stickiness_high=stickiness_high,
                stickiness_low=stickiness_low,
                daytime_mask=daytime.ravel(order="F"),
                state_cost=state_cost,
            )
            clear = csd.get_clearsky_sig()
            self.clearsky_sig = clear
            self.boolean_masks.clear_times = clear.reshape(
                daytime.shape, order="F"
            ).astype(bool)
            self.clearsky_object = csd
            self.scsf = q_undilated

        if self._ran_pipeline:
            if (
                not self._run_stage("clear sky", classify, propagate=(ValueError,))
                and verbose
            ):
                print(
                    _reporting.format_outcomes(
                        {"clear sky": self._stage_outcomes["clear sky"]}
                    )
                )
        else:
            classify()

    def plot_bundt(
        self,
        figsize=(12, 8),
        units=None,
        inner_radius=1.0,
        slice_thickness=100,
        elev=45,
        azim=30,
        zoom=1.0,
        zscale=0.5,
        cmap="coolwarm",
        aggregate=True,
        skip=0,
    ):
        """Plot daily power on the dilated grid.

        Call ``run_pipeline`` with your chosen settings first to prepare the
        observations and daylight bounds. If the pipeline recorded unavailable
        final daylight, the plot is recorded as skipped and returns ``None``.

        By default, take the median at each sample for the same month and
        day across years. Omit February 29 and leave unobserved dates missing.
        With ``aggregate=False``, plot up to 365 consecutive days after ``skip``.
        Use this option for matrix inputs without calendar dates.

        Display electrical power in kW by default, or request W or kW with
        ``units``. Custom input labels are displayed on their original scale.
        """
        if self._ran_pipeline and not self._stage_usable("final daylight"):
            self._record_stage("Bundt plot", "skipped", "Requires final daylight.")
            return
        analysis = getattr(self, "daytime_analysis", None)
        bounds = (
            getattr(analysis, "sunrise_estimates", None),
            getattr(analysis, "sunset_estimates", None),
        )
        if (
            self.raw_data_matrix is None
            or not self.raw_data_matrix.size
            or any(
                np.shape(bound) != (self.raw_data_matrix.shape[1],)
                or not np.isfinite(bound).all()
                for bound in bounds
            )
        ):
            raise ValueError(
                "Call run_pipeline with your chosen settings before plot_bundt "
                "to prepare observations and daily sunrise and sunset estimates."
            )
        if aggregate and (
            self.day_index is None
            or len(self.day_index) != self.raw_data_matrix.shape[1]
        ):
            raise ValueError(
                "Calendar aggregation requires a date for each day. "
                "Use aggregate=False for data without dates."
            )
        if units is None:
            units = "kW" if self.power_units in POWER_TO_W else self.power_units
        scale = unit_scale(self.power_units, units, POWER_TO_W)

        # Apply time dilation
        dilation = Dilation(self, matrix="raw", nvals_dil=101)
        dilated_matrix = dilation.signal_dil[1:].reshape(
            dilation.nvals_dil, dilation.ndays, order="F"
        )
        # shape: (101, ndays)

        data_for_bundt = _plots._prepare_bundt_data(
            dilated_matrix, self.day_index, aggregate=aggregate, skip=skip
        )
        fig = plot_bundt_cake(
            data_for_bundt * scale,
            figsize=figsize,
            units=units,
            inner_radius=inner_radius,
            slice_thickness=slice_thickness,
            elev=elev,
            azim=azim,
            zoom=zoom,
            zscale=zscale,
            cmap=cmap,
        )
        return fig

    def plot_polar_transform(
        self, lat, lon, tz_offset, elevation_round=1, azimuth_round=2, alpha=1.0
    ):
        """
        Plot the polar transformation of the data.

        This function generates a polar plot of the data using the specified latitude, longitude, and time zone offset.
        It optionally rounds the elevation and azimuth angles and sets the transparency of the plot.

        :param lat: Latitude of the location.
        :type lat: float

        :param lon: Longitude of the location.
        :type lon: float

        :param tz_offset: Time zone offset from GMT.
        :type tz_offset: int

        :param elevation_round: Rounding precision for elevation angles. Default is 1.
        :type elevation_round: int, optional

        :param azimuth_round: Rounding precision for azimuth angles. Default is 2.
        :type azimuth_round: int, optional

        :param alpha: Transparency level of the plot. Default is 1.0.
        :type alpha: float, optional

        :return: The polar transformation plot.
        :rtype: matplotlib.figure.Figure
        """
        if self.polar_transform is None:
            self.augment_data_frame(self.daily_flags.clear, "clear-day")
            pt = PolarTransform(
                self.data_frame[self.use_column],
                lat,
                lon,
                tz_offset=tz_offset,
                boolean_selection=self.data_frame[self._flag_key("clear-day")],
            )
            self.polar_transform = pt

        user_updated = np.any(
            [
                self.polar_transform.tz_offset != tz_offset,
                self.polar_transform.lat != lat,
                self.polar_transform.lon != lon,
            ]
        )
        if user_updated:
            pt = PolarTransform(
                self.data_frame[self.use_column],
                lat,
                lon,
                tz_offset=tz_offset,
                boolean_selection=self.data_frame[self._flag_key("clear-day")],
            )
            self.polar_transform = pt
        has_changed = np.logical_or(
            elevation_round != self.polar_transform._er,
            azimuth_round != self.polar_transform._ar,
        )
        if has_changed:
            self.polar_transform.transform(
                agg_func="mean",
                elevation_round=elevation_round,
                azimuth_round=azimuth_round,
            )
        return self.polar_transform.plot_transformation(alpha=alpha)


class DailyScores:
    def __init__(self):
        self.density = None
        self.linearity = None
        self.clipping_1 = None
        self.clipping_2 = None
        self.quality_clustering = None


class DailyFlags:
    def __init__(self):
        self.density = None
        self.linearity = None
        self.no_errors = None
        self.clear = None
        self.cloudy = None
        self.inverter_clipped = None
        self.capacity_cluster = None

    def flag_no_errors(self):
        self.no_errors = np.logical_and(self.density, self.linearity)

    def flag_clear_cloudy(self, clear_days):
        self.clear = np.logical_and(clear_days, self.no_errors)
        self.cloudy = np.logical_and(~self.clear, self.no_errors)


class DailySignals:
    def __init__(self):
        self.density = None
        self.seasonal_density_fit = None
        self.density_fit_diagnostics = None
        self.energy = None


class BooleanMasks:
    """
    Boolean masks are used to identify time periods corresponding to elements
    in the data matrix. The masks have the same shape as the data matrix. The
    masks can be used to select data according to certain rules, generate the
    associated time stamp values, or perform other data maniuplation. See,
    for example:

        https://jakevdp.github.io/PythonDataScienceHandbook/02.06-boolean-arrays-and-masks.html
    """

    def __init__(self):
        self.clear_times = None
        self.clipped_times = None
        self.daytime = None
        self.missing_values = None
        self.infill = None
        self.linearity_daylight = None
