from copy import copy

from anomalydetector.utils import (
    full_signal,
    reconstruct_signal,
    form_xy,
    reshape_for_cheb,
    make_cheb_basis,
    optimal_weighted_regression,
)
from spcqe.functions import make_basis_matrix
from spcqe.quantiles import SmoothPeriodicQuantiles

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import Normalize
import warnings
import joblib
import os
import pandas as pd
import scipy.stats as stats
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

from sklearn.svm import SVC
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline


def _transform_before_origin(spq, signal, samples):
    """Transform whole days preceding the fitted time origin."""
    # Row zero is a whole number of days before the origin. The daily standing
    # waves therefore keep their phase, but the annual terms need signed time.
    # A single harmonic count applies to both periods.
    annual_count = np.atleast_1d(spq.num_harmonics)[-1]
    harmonics = np.arange(1, annual_count + 1)
    phase = np.outer(samples, harmonics * (2 * np.pi / spq.periods[1]))
    annual = np.empty((len(samples), 2 * len(harmonics)))
    annual[:, 0::2] = np.cos(phase)
    annual[:, 1::2] = np.sin(phase)

    # Override only the second (annual) period on a copy. This preserves
    # the fitted grid and reuses spcqe's interactions, sorting and solar tails.
    earlier = copy(spq)
    earlier.basis = make_basis_matrix(
        spq.num_harmonics,
        len(samples),
        spq.periods,
        standing_wave=spq.standing_wave,
        max_cross_k=spq.max_cross_k,
        custom_basis={1: annual},
    )
    return earlier.transform(signal, y=np.arange(len(samples)))


def _pca_classifier(name, classifier):
    return Pipeline([("pca", PCA(n_components=57)), (name, classifier)])


def _residual_classifier(model):
    """Construct a named classifier or keep the caller's estimator."""
    if not isinstance(model, str):
        return model
    if model == "SVM":
        return SVC(kernel="rbf")
    if model == "logisticRegression":
        return LogisticRegression(max_iter=1000)
    if model == "QDA":
        return QuadraticDiscriminantAnalysis()
    if model == "LDA":
        return LinearDiscriminantAnalysis()
    if model == "PCA+LDA":
        return _pca_classifier("lda", LinearDiscriminantAnalysis())
    if model == "PCA+QDA":
        return _pca_classifier("qda", QuadraticDiscriminantAnalysis())
    if model == "PCA+logisticRegression":
        return _pca_classifier("logreg", LogisticRegression())
    if model not in ("ensemble", "XGBoost"):
        raise ValueError(f"Unknown residual classifier {model!r}")

    try:
        from xgboost import XGBClassifier
    except ModuleNotFoundError as exc:
        if exc.name != "xgboost":
            raise
        raise ModuleNotFoundError(
            f"Missing xgboost for the {model!r} classifier. Install it with "
            'pip install "solar-data-tools[anomaly]"'
        ) from exc

    if model == "XGBoost":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            max_depth=10,
            learning_rate=0.05,
            n_estimators=100,
            use_label_encoder=False,
        )
    return VotingClassifier(
        estimators=[
            (
                "xgb",
                XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
            ),
            ("svm", SVC(probability=True)),
            ("PCAlogreg", _pca_classifier("logreg", LogisticRegression())),
            ("PCA_QDA", _pca_classifier("qda", QuadraticDiscriminantAnalysis())),
        ],
        voting="soft",
    )


def _linear_dimensions(nlag, num_basis):
    """Return integer dimensions before computing feature counts."""
    for name, value, minimum in (("nlag", nlag, 0), ("num_basis", num_basis, 1)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(nlag), int(num_basis)


def _linear_weights(reference_sites, nlag, num_basis, weights):
    """Each feature has a contiguous block of increasing Chebyshev degrees."""
    n_features = 1 + len(reference_sites) * (2 * nlag + 1)
    if weights is None:
        return np.tile(np.arange(1, num_basis + 1) ** 2, n_features)
    count = n_features * num_basis
    weights = np.asarray(weights)
    if weights.shape != (count,):
        raise ValueError(f"weight_linear must be a vector of length {count}")
    if (
        weights.dtype.kind not in "iuf"
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("weight_linear must contain finite, nonnegative real numbers")
    return weights


class OutagePipeline:
    def __init__(
        self,
        sites,
        ndil,
        target=None,
        weight_quantiles=5,
        quantiles=None,
        solver_quantiles="clarabel",
        num_harmonics=[30, 3],
        nlag=3,
        num_basis=8,
        weight_linear=None,
        lambda_range=np.logspace(0, 3, num=10),
        num_split=5,
        model_residuals="ensemble",
        train_size=0.8,
    ):
        """Fit site quantiles, a linear predictor and a daily outage classifier.

        Provide the site names in ``sites`` and the samples per dilated day
        in ``ndil``. The first site is the default target.

        ``model_residuals`` accepts a classifier with fit and predict methods or
        one of "ensemble" (default), "XGBoost", "SVM", "logisticRegression",
        "QDA", "LDA", "PCA+LDA", "PCA+QDA" and "PCA+logisticRegression".
        Install ``solar-data-tools[anomaly]`` for the ensemble or XGBoost.
        The PCA options, including the ensemble, require at least 57 residual
        features and 57 observations in the classifier fitting subset.

        For ``weight_linear``, see ``fit_linear`` for coefficient order. Supply
        the sites in the order used by the fitting data for explicit weights.
        """
        self.sites = sites
        self.ndil = ndil
        if target is None:
            self.target = self.sites[0]
        else:
            self.target = target
        self.weight_quantiles = weight_quantiles
        if quantiles is None:
            self.quantiles = np.array(
                [0.02, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 0.98]
            )
        else:
            self.quantiles = quantiles
        self.solver_quantiles = solver_quantiles
        self.num_harmonics = num_harmonics
        nlag, num_basis = _linear_dimensions(nlag, num_basis)
        references = tuple(site for site in sites if site != self.target)
        layout = (references, nlag, num_basis)
        weights = _linear_weights(*layout, weight_linear)
        self._set_linear_weights(layout, weights, generated=weight_linear is None)
        self.lambda_range = lambda_range
        self.num_split = num_split

        self.residual_model = _residual_classifier(model_residuals)
        self.train_size = train_size
        self._initialize_attributes()

    def _set_linear_weights(self, layout, weights, generated):
        """Keep the coefficient order and detect edits to the public vector."""
        self._weight_layout = layout
        _, self.nlag, self.num_basis = layout
        self.weight_linear = weights
        self._default_weights = weights.copy() if generated else None

    def _initialize_attributes(self):
        self.spqs = None
        self.start_train = None
        self.quantile_train = None
        self.quantile_test = None
        self.quantile_failure = None
        self.quantile_failure_test = None
        self.residuals_train = None
        self.residuals_test = None
        self.residuals_failure = None
        self.residuals_failure_test = None
        self.linear_coeff = None
        self.preprocess = None

    def fit_quantiles(
        self,
        multidata,
        weight_quantiles=None,
        quantiles=None,
        solver_quantiles=None,
        num_harmonics=None,
    ):
        """Fit site quantiles and transform the training and failure data.

        If needed, dilate ``multidata`` using the configured samples per day.
        The Fourier periods are one day and 365.2425 days on the dilated grid.
        Non-None keyword arguments override the corresponding quantile settings.
        """

        if (
            multidata.dil_mat is not None
            and self.ndil is not None
            and multidata.ndil() != self.ndil
        ):
            raise ValueError("ndil between the argument and the model is different")
        elif multidata.dil_mat is None and self.ndil is not None:
            multidata.dilate(ndil=self.ndil)
        elif multidata.dil_mat is not None and self.ndil is None:
            self.ndil = multidata.ndil()
        elif multidata.dil_mat is None and self.ndil is None:
            raise ValueError("No ndil given")

        if (
            multidata.target is not None
            and self.target is not None
            and multidata.target != self.target
        ):
            raise ValueError("target between the argument and the model is different")
        elif multidata.target is None and self.target is not None:
            multidata.generate_failure(self.target)
            warnings.warn(
                "No failure scenario detected — calling multidata.generate_failure automatically with default parameters.",
                category=UserWarning,
            )
        elif multidata.target is not None and self.target is None:
            self.target = multidata.target
        elif multidata.target is None and self.target is None:
            raise ValueError("No target given")

        self.start_train = multidata.common_days[0]
        self.weight_quantiles = (
            weight_quantiles if weight_quantiles is not None else self.weight_quantiles
        )
        self.quantiles = quantiles if quantiles is not None else self.quantiles
        self.solver_quantiles = (
            solver_quantiles if solver_quantiles is not None else self.solver_quantiles
        )
        self.num_harmonics = (
            num_harmonics if num_harmonics is not None else self.num_harmonics
        )

        dict_quantile = {}
        for site in self.sites:
            dict_quantile[site] = SmoothPeriodicQuantiles(
                num_harmonics=self.num_harmonics,
                periods=[self.ndil, 365.2425 * self.ndil],
                standing_wave=[True, False],
                trend=False,
                quantiles=self.quantiles,
                weight=self.weight_quantiles,
                problem="sequential",
                solver=self.solver_quantiles,
                extrapolate="solar",
            )
        self.spqs = dict_quantile

        self.quantile_train = {}
        for key in multidata.dil_mat:
            full_array, _ = full_signal(
                multidata.common_days,
                self.start_train,
                multidata.dil_mat[key],
                self.ndil,
            )
            self.spqs[key].fit(full_array)
            self.quantile_train[key] = reconstruct_signal(
                self.spqs[key].transform(full_array), multidata.common_days, self.ndil
            )
        full_failure, _ = full_signal(
            multidata.common_days, self.start_train, multidata.failure_mat, self.ndil
        )
        self.quantile_failure = reconstruct_signal(
            self.spqs[self.target].transform(full_failure),
            multidata.common_days,
            self.ndil,
        )

    def fit_linear(
        self,
        nlag=None,
        num_basis=None,
        weight_linear=None,
        lambda_range=None,
        num_split=None,
    ):
        """Fit the weighted ridge regression on transformed site data.

        Features start with the intercept, then the non-target sites in
        ``quantile_train`` order, each with offsets from -nlag to +nlag.
        Within each feature, coefficients run from Chebyshev degree zero
        through num_basis - 1. The last sample of each day is excluded.

        Default weights are 1², 2², ..., num_basis² for every feature.
        Explicit ``weight_linear`` must be a flat vector of finite nonnegative
        weights in coefficient order. Subsequent fits retain explicit weights
        and require replacements if the layout changes.
        """
        nlag, num_basis = _linear_dimensions(
            self.nlag if nlag is None else nlag,
            self.num_basis if num_basis is None else num_basis,
        )
        references = tuple(site for site in self.quantile_train if site != self.target)
        if not references:
            raise ValueError("Linear fitting requires at least one non-target site")
        if 2 * nlag + 1 >= self.quantile_train[self.target].shape[0]:
            raise ValueError("nlag leaves no usable samples per day")

        layout = (references, nlag, num_basis)
        # Treat edits to the public weights and older fits without provenance
        # as explicit. Only regenerate an unchanged default vector.
        if weight_linear is None and not np.array_equal(
            self.weight_linear, getattr(self, "_default_weights", None)
        ):
            # Different layouts can have the same total coefficient count.
            previous = getattr(
                self, "_weight_layout", (references, self.nlag, self.num_basis)
            )
            if previous != layout:
                raise ValueError("Supply weight_linear for the new coefficient layout")
            weight_linear = self.weight_linear
        weights = _linear_weights(*layout, weight_linear)
        lambda_range = self.lambda_range if lambda_range is None else lambda_range
        num_split = self.num_split if num_split is None else num_split

        X = np.array([self.quantile_train[key] for key in references])
        y = self.quantile_train[self.target]
        y_failure = self.quantile_failure
        # Numerical stability
        X = np.clip(X, -4, 4)
        y = np.clip(y, -4, 4)
        y_failure = np.clip(y_failure, -4, 4)
        X[np.isnan(X)] = 0
        y[np.isnan(y)] = 0
        y_failure[np.isnan(y_failure)] = 0

        X, y, y_failure = form_xy(X, y, y_failure, nlag)
        X_flat, y_flat = reshape_for_cheb(X, y, num_basis)
        _, y_failure_flat = reshape_for_cheb(X, y_failure, num_basis)
        lambda_optimal, coeff = optimal_weighted_regression(
            X_flat, y_flat, weights, lambda_range, n_splits=num_split
        )

        # Store the new settings and coefficients together after a successful fit.
        self._set_linear_weights(layout, weights, generated=weight_linear is None)
        self.lambda_range, self.num_split = lambda_range, num_split
        self.lambda_optimal, self.linear_coeff = lambda_optimal, coeff
        self.residuals_train = (y_flat - X_flat @ self.linear_coeff).reshape(y.shape)
        self.residuals_failure = (y_failure_flat - X_flat @ self.linear_coeff).reshape(
            y_failure.shape
        )

    def fit_residuals(self, residual_model=None, train_size=None):
        """Fit the daily residual classifier and score both subsets.

        Pass a classifier name or estimator to replace the current selection.
        Only the ``train_size`` fraction of residual rows is used to fit the
        scaler and classifier. The rest is reserved for scoring. XGBoost
        uses all 100 configured rounds without early stopping.
        """
        if residual_model is not None:
            self.residual_model = _residual_classifier(residual_model)
        self.train_size = train_size if train_size is not None else self.train_size
        X = np.concat([self.residuals_train, self.residuals_failure])
        y = np.concat(
            [[0] * self.residuals_train.shape[0], [1] * self.residuals_failure.shape[0]]
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=1 - self.train_size, shuffle=True, random_state=0
        )

        self.preprocess = StandardScaler()
        self.preprocess.fit(X_train)
        X_train = self.preprocess.transform(X_train)
        X_val = self.preprocess.transform(X_val)

        self.residual_model.fit(X_train, y_train)

        return {
            "accuracy_train": accuracy_score(
                y_train, self.residual_model.predict(X_train)
            ),
            "f1_score_train": f1_score(y_train, self.residual_model.predict(X_train)),
            "accuracy_val": accuracy_score(y_val, self.residual_model.predict(X_val)),
            "f1_score_val": f1_score(y_val, self.residual_model.predict(X_val)),
        }

    def fit(
        self,
        mutlidata,
        weight_quantiles=None,
        quantiles=None,
        solver_quantiles=None,
        num_harmonics=None,
        client=None,
        nlag=None,
        num_basis=None,
        weight_linear=None,
        lambda_range=None,
        num_split=None,
        residual_model=None,
        train_size=None,
    ):
        """Fit the three stages locally and return the classifier scores.

        The ``client`` argument is retained for compatibility and is unused.
        """
        self.fit_quantiles(
            mutlidata,
            weight_quantiles=weight_quantiles,
            quantiles=quantiles,
            solver_quantiles=solver_quantiles,
            num_harmonics=num_harmonics,
        )
        self.fit_linear(
            nlag=nlag,
            num_basis=num_basis,
            weight_linear=weight_linear,
            lambda_range=lambda_range,
            num_split=num_split,
        )
        return self.fit_residuals(residual_model=residual_model, train_size=train_size)

    def _transform_site(self, site, days, matrix):
        """Evaluate a site's quantiles relative to the first fitting day."""
        signal, start = full_signal(days, self.start_train, matrix, self.ndil)
        samples = np.arange(start, start + len(signal))
        spq = self.spqs[site]
        if start >= 0:
            transformed = spq.transform(signal, y=samples)
        else:
            # spcqe treats negative sample indices as rows from the end of
            # its basis. Evaluate just the earlier days on a temporary grid.
            stop = min(-start, len(signal))
            transformed = np.empty_like(signal)
            transformed[:stop] = _transform_before_origin(
                spq, signal[:stop], samples[:stop]
            )
            if stop < len(signal):
                transformed[stop:] = spq.transform(signal[stop:], y=samples[stop:])
        return reconstruct_signal(transformed, days, self.ndil)

    def predict_quantiles(self, multidata):
        """Transform each prediction site with its fitted quantiles.

        Dates before the first fitting day retain their calendar phase.
        Clear the previous prediction before processing new data. Store the
        new site matrices only after all transforms succeed.
        """
        self.quantile_test = None
        self.residuals_test = None

        if (
            multidata.dil_mat is not None
            and self.ndil is not None
            and multidata.ndil() != self.ndil
        ):
            raise ValueError("ndil between the argument and the model is different")
        elif multidata.dil_mat is None and self.ndil is not None:
            multidata.dilate(ndil=self.ndil)
        elif multidata.dil_mat is not None and self.ndil is None:
            self.ndil = multidata.ndil()
        elif multidata.dil_mat is None and self.ndil is None:
            raise ValueError("No ndil given")

        if (
            multidata.target is not None
            and self.target is not None
            and multidata.target != self.target
        ):
            raise ValueError("target between the argument and the model is different")
        elif multidata.target is None and self.target is None:
            raise ValueError("No target given")

        self.quantile_test = {
            site: self._transform_site(site, multidata.common_days, matrix)
            for site, matrix in multidata.dil_mat.items()
        }

    def predict_linear(self):
        """
        This function compute the linear regression part. It creates the lagged features and compute the residuals for the test set.
        :param param: Dictionnary of every possible parameters for the learning step: nlag, num_basis, weight_linear
        lambda_range, num_split.
        :type param: dict
        """
        X = np.array(
            [
                self.quantile_test[key]
                for key in self.quantile_train
                if key != self.target
            ]
        )
        y = self.quantile_test[self.target]
        # Numerical stability
        X = np.clip(X, -4, 4)
        y = np.clip(y, -4, 4)
        X[np.isnan(X)] = 0
        y[np.isnan(y)] = 0

        X, y, _ = form_xy(X, y, y, self.nlag)
        X_flat, y_flat = reshape_for_cheb(X, y, self.num_basis)
        self.residuals_test = (y_flat - X_flat @ self.linear_coeff).reshape(y.shape)

    def predict_residuals(self):
        """Classify the daily residuals from the latest ``predict_linear`` call."""
        X = self.preprocess.transform(self.residuals_test)
        return self.residual_model.predict(X)

    def predict(self, multidata):
        """Return one outage prediction per day in ``multidata.common_days``."""
        self.predict_quantiles(multidata)
        self.predict_linear()
        return self.predict_residuals()

    def test_quantiles(self, multidata):
        """Transform test and simulated outage data on the same calendar.

        Both scenarios retain their phase for dates before the first fitting day.
        """

        if (
            multidata.dil_mat is not None
            and self.ndil is not None
            and multidata.ndil() != self.ndil
        ):
            raise ValueError("ndil between the argument and the model is different")
        elif multidata.dil_mat is None and self.ndil is not None:
            multidata.dilate(ndil=self.ndil)
        elif multidata.dil_mat is not None and self.ndil is None:
            self.ndil = multidata.ndil()
        elif multidata.dil_mat is None and self.ndil is None:
            raise ValueError("No ndil given")

        if (
            multidata.target is not None
            and self.target is not None
            and multidata.target != self.target
        ):
            raise ValueError("target between the argument and the model is different")
        elif multidata.target is None and self.target is not None:
            multidata.generate_failure(self.target)
            warnings.warn(
                "No failure scenario detected — calling multidata.generate_failure automatically with default parameters.",
                category=UserWarning,
            )
        elif multidata.target is not None and self.target is None:
            self.target = multidata.target
        elif multidata.target is None and self.target is None:
            raise ValueError("No target given")

        self.quantile_test = {}
        for site, matrix in multidata.dil_mat.items():
            self.quantile_test[site] = self._transform_site(
                site, multidata.common_days, matrix
            )
        self.quantile_failure_test = self._transform_site(
            self.target, multidata.common_days, multidata.failure_mat
        )

    def test_linear(self):
        """Compute both test residuals using the reference order from fitting."""
        X = np.array(
            [
                self.quantile_test[key]
                for key in self.quantile_train
                if key != self.target
            ]
        )
        y = self.quantile_test[self.target]
        y_failure = self.quantile_failure_test
        # Numerical stability
        X = np.clip(X, -4, 4)
        y = np.clip(y, -4, 4)
        y_failure = np.clip(y_failure, -4, 4)
        X[np.isnan(X)] = 0
        y[np.isnan(y)] = 0
        y_failure[np.isnan(y_failure)] = 0

        X, y, y_failure = form_xy(X, y, y_failure, self.nlag)
        X_flat, y_flat = reshape_for_cheb(X, y, self.num_basis)
        _, y_failure_flat = reshape_for_cheb(X, y_failure, self.num_basis)
        self.residuals_test = (y_flat - X_flat @ self.linear_coeff).reshape(y.shape)
        self.residuals_failure_test = (
            y_failure_flat - X_flat @ self.linear_coeff
        ).reshape(y_failure.shape)

    def test_resiudals(self):
        """
        Finaly this function takes the residuals computed in the prevous step and classify the failure and no-failure case.
        """
        X = np.concat([self.residuals_test, self.residuals_failure_test])
        y = np.concat(
            [
                [0] * self.residuals_test.shape[0],
                [1] * self.residuals_failure_test.shape[0],
            ]
        )

        X = self.preprocess.transform(X)

        return {
            "accuracy_test": accuracy_score(y, self.residual_model.predict(X)),
            "f1_score_test": f1_score(y, self.residual_model.predict(X)),
        }

    def test(self, multidata):
        self.test_quantiles(multidata)
        self.test_linear()
        return self.test_resiudals()

    def display(self, idx, multidata=None):
        if multidata is None:
            _, ax = plt.subplots(figsize=(10, 4))

            residual_nofail = self.residuals_train[idx, :]
            residual_fail = self.residuals_failure[idx, :]
            x = np.arange(residual_fail.shape[0])

            ax.plot(x, residual_fail, label="Residuals with outage", color="blue")
            ax.plot(
                x,
                residual_nofail,
                label="Residuals no outage",
                color="blue",
                linestyle="dotted",
                linewidth=1,
            )
            ax.set_ylabel("Power")
            lines1, labels1 = ax.get_legend_handles_labels()
            ax.legend(lines1, labels1, loc="upper right")
            ax.grid(True)
            plt.tight_layout()
            plt.show()

        else:
            fig, (ax1, ax2) = plt.subplots(
                2,
                1,
                figsize=(10, 6),
                sharex=True,
                gridspec_kw={"height_ratios": [1, 1], "hspace": 0.3},
            )

            residual_nofail = self.residuals_train[idx, :]
            residual_fail = self.residuals_failure[idx, :]
            x = np.arange(self.nlag, self.ndil - self.nlag - 1)

            ax2.plot(x, residual_fail, label="Residuals with outage", color="blue")
            ax2.plot(
                x,
                residual_nofail,
                label="Residuals no outage",
                color="blue",
                linestyle="dotted",
                linewidth=1,
            )

            ax2.set_ylabel("Power")
            ax2.legend(loc="upper right")

            multidata.display(idx, site=self.target, ax=ax1)
            ax2.grid(True)
            plt.tight_layout()
            plt.show()

    def coef_linear(self):
        nval = self.residuals_train.shape[1]
        c = make_cheb_basis(np.arange(nval), self.num_basis, (0, nval))
        theta_reshaped = self.linear_coeff.reshape(
            self.linear_coeff.shape[0] // self.num_basis, self.num_basis
        )
        coeffs = np.dot(c, theta_reshaped.T)
        return coeffs

    def display_quantiles(
        self, site=None, num_day=7, idx=0, print_train=True, figure="all"
    ):
        if site is None:
            site = self.target
        if figure == "all":
            fig = plt.figure(figsize=(18, 10))
            gs = GridSpec(2, 2, height_ratios=[1, 0.8], figure=fig)

            # axe du haut sur toute la largeur
            ax_quant = fig.add_subplot(gs[0, :])
            # deux axes en bas
            ax_qq = fig.add_subplot(gs[1, 0])
            ax_pp = fig.add_subplot(gs[1, 1])

            # =======================
            #  Quantile functions
            # =======================
            cmap1 = plt.get_cmap("coolwarm")
            fq = self.spqs[site].fit_quantiles[
                idx * self.ndil : (idx + num_day) * self.ndil, :
            ]
            colors1 = cmap1(np.linspace(0, 1, fq.shape[1]))

            for j in range(fq.shape[1]):
                ax_quant.plot(
                    fq[:, j], color=colors1[j], alpha=0.5, label=self.quantiles[j]
                )

            xticks_pos = np.arange(0, fq.shape[0], self.ndil)
            start_date = pd.to_datetime(self.start_train) + pd.to_timedelta(
                idx, unit="D"
            )
            xticks_labels = [
                (start_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
                for i in range(num_day)
            ]
            ax_quant.set_xticks(xticks_pos)
            ax_quant.set_xticklabels(xticks_labels, rotation=45)
            ax_quant.set_title("Quantile functions")
            ax_quant.legend()

            # =======================
            #  QQ plot
            # =======================
            raw = self.quantile_train[site] if print_train else self.quantile_test[site]
            data = raw.T.flatten()

            osm, _ = stats.probplot(data, dist="norm")
            idxs = np.arange(len(data))
            cmap2 = plt.get_cmap("plasma")
            norm = Normalize(vmin=0, vmax=self.ndil - 1)
            colors = cmap2(norm(idxs % self.ndil))

            ax_qq.scatter(osm[0], osm[1], c=colors, alpha=0.7, s=12)
            sm = plt.cm.ScalarMappable(cmap=cmap2, norm=norm)
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax_qq)
            cbar.set_label(f"Index within time window (0 → {self.ndil - 1})")

            min_val = min(osm[0].min(), osm[1].min())
            max_val = max(osm[0].max(), osm[1].max())
            ax_qq.plot([min_val, max_val], [min_val, max_val], "r--", lw=1)
            ax_qq.axhline(y=-4, color="grey", linestyle="--", linewidth=1)
            ax_qq.axhline(y=4, color="grey", linestyle="--", linewidth=1)
            ax_qq.set_xlabel("Theoretical Quantiles")
            ax_qq.set_ylabel("Experimental Quantiles")
            ax_qq.set_title("QQ-plot of transformed data")

            # =======================
            #  PP plot
            # =======================
            data_sorted = np.sort(data)
            emp_cdf = np.arange(1, len(data_sorted) + 1) / (len(data_sorted) + 1)
            th_cdf = stats.norm.cdf(data_sorted)
            idxs2 = np.arange(len(data_sorted))
            colors_pp = cmap2(norm(idxs2 % self.ndil))

            ax_pp.scatter(th_cdf, emp_cdf, c=colors_pp, alpha=0.7, s=12)
            sm2 = plt.cm.ScalarMappable(cmap=cmap2, norm=norm)
            sm2.set_array([])
            cbar2 = plt.colorbar(sm2, ax=ax_pp)
            cbar2.set_label(f"Index within time window (0 → {self.ndil - 1})")
            ax_pp.plot([0, 1], [0, 1], "r--", lw=1)
            ax_pp.set_xlabel("Theoretical CDF")
            ax_pp.set_ylabel("Empirical CDF")
            ax_pp.set_title("PP-plot of transformed data")

            plt.tight_layout()
            plt.show()
        if figure == "quantile functions":
            fig, ax = plt.subplots(figsize=(8, 4))

            cmap1 = plt.get_cmap("coolwarm")
            fq = self.spqs[site].fit_quantiles[
                idx * self.ndil : (idx + num_day) * self.ndil, :
            ]
            colors1 = cmap1(np.linspace(0, 1, fq.shape[1]))

            for j in range(fq.shape[1]):
                ax.plot(fq[:, j], color=colors1[j], alpha=0.5, label=self.quantiles[j])

            xticks_pos = np.arange(0, fq.shape[0], self.ndil)
            start_date = pd.to_datetime(self.start_train) + pd.to_timedelta(
                idx, unit="D"
            )
            xticks_labels = [
                (start_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
                for i in range(num_day)
            ]

            ax.set_xticks(xticks_pos)
            ax.set_xticklabels(xticks_labels, rotation=45)
            ax.set_title("Quantile functions")
            ax.legend()

            plt.tight_layout()
            plt.show()
        if figure == "QQ-plot":
            if print_train:
                raw = self.quantile_train[site]
            else:
                raw = self.quantile_test[site]

            data = raw.T.flatten()

            osm, _ = stats.probplot(data, dist="norm")
            idxs = np.arange(len(data))

            cmap2 = plt.get_cmap("plasma")
            norm = Normalize(vmin=0, vmax=self.ndil - 1)
            colors = cmap2(norm(idxs % self.ndil))

            fig, ax = plt.subplots(figsize=(7, 4.5))

            ax.scatter(osm[0], osm[1], c=colors, alpha=0.7, s=12)

            sm = plt.cm.ScalarMappable(cmap=cmap2, norm=norm)
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax)
            cbar.set_label(f"Index within time window (0 → {self.ndil - 1})")

            min_val = min(osm[0].min(), osm[1].min())
            max_val = max(osm[0].max(), osm[1].max())
            ax.plot([min_val, max_val], [min_val, max_val], "r--", lw=1)
            ax.axhline(y=-4, color="grey", linestyle="--", linewidth=1)
            ax.axhline(y=4, color="grey", linestyle="--", linewidth=1)

            ax.set_xlabel("Theoretical Quantiles")
            ax.set_ylabel("Experimental Quantiles")
            ax.set_title("QQ-plot of transformed data")

            plt.tight_layout()
            plt.show()
        if figure == "PP-plot":
            if print_train:
                raw = self.quantile_train[site]
            else:
                raw = self.quantile_test[site]

            data = raw.T.flatten()

            data_sorted = np.sort(data)
            empirical_cdf = np.arange(1, len(data_sorted) + 1) / (len(data_sorted) + 1)

            theoretical_cdf = stats.norm.cdf(data_sorted)

            idxs = np.arange(len(data_sorted))
            cmap = plt.get_cmap("plasma")
            norm = Normalize(vmin=0, vmax=self.ndil - 1)
            colors = cmap(norm(idxs % self.ndil))

            fig, ax = plt.subplots(figsize=(7, 4.5))

            ax.scatter(theoretical_cdf, empirical_cdf, c=colors, alpha=0.7, s=12)

            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax)
            cbar.set_label(f"Index within time window (0 → {self.ndil - 1})")

            ax.plot([0, 1], [0, 1], "r--", lw=1)

            ax.set_xlabel("Theoretical CDF")
            ax.set_ylabel("Empirical CDF")
            ax.set_title("PP-plot of transformed data")

            plt.tight_layout()
            plt.show()


def save(file, obj):
    """
    Save a OutagePipeline object to a file using joblib with gzip compression.

    Parameters:
    -----------
    file : str or file-like object
        The file path where the object should be saved.
    obj : OutagePipeline object
        The object to be saved.
    """
    # Ensure the directory exists
    dir_name = os.path.dirname(file)
    if dir_name and not os.path.exists(dir_name):
        os.makedirs(dir_name)

    # Save the object with joblib using gzip compression
    joblib.dump(obj, file, compress=("gzip", 3))


def load(file) -> OutagePipeline:
    """
    Load a QLinear object from a file using joblib.

    Parameters:
    -----------
    file : str or file-like object
        The file path from which the object should be loaded.
    """
    obj = joblib.load(file)
    return obj
