import numpy as np
import pytest

from anomalydetector import OutagePipeline
from anomalydetector.utils import form_xy, reshape_for_cheb


def make_model(nlag=1, num_basis=3, weight_linear=None):
    sites = ["west", "target", "east"]
    model = OutagePipeline(
        sites,
        10,
        target="target",
        nlag=nlag,
        num_basis=num_basis,
        weight_linear=weight_linear,
        lambda_range=[0.25, 2.0],
        num_split=3,
        model_residuals="SVM",
    )
    rng = np.random.default_rng(15)
    model.quantile_train = {site: rng.uniform(-2, 2, (10, 8)) for site in sites}
    model.quantile_failure = rng.uniform(-2, 2, (10, 8))
    return model


def compare_fits(model, fresh):
    fresh.fit_linear()
    assert (model.nlag, model.num_basis) == (fresh.nlag, fresh.num_basis)
    assert model.lambda_optimal == fresh.lambda_optimal
    np.testing.assert_array_equal(model.weight_linear, fresh.weight_linear)
    np.testing.assert_allclose(model.linear_coeff, fresh.linear_coeff)
    np.testing.assert_allclose(model.residuals_train, fresh.residuals_train)
    np.testing.assert_allclose(model.residuals_failure, fresh.residuals_failure)


def test_dimension_overrides_match_fresh_fits():
    model = make_model()
    for options, lag, basis in [
        ({"nlag": 0}, 0, 3),
        ({"num_basis": 1}, 0, 1),
        ({"nlag": 2, "num_basis": 4}, 2, 4),
        ({}, 2, 4),
    ]:
        model.fit_linear(**options)
        compare_fits(model, make_model(lag, basis))
        weights = model.weight_linear.reshape(1 + 2 * (2 * lag + 1), basis)
        for block in weights:
            np.testing.assert_array_equal(block, np.arange(1, basis + 1) ** 2)


def test_design_columns_and_weighted_solution():
    # Independent construction for two sites, three offsets and three degrees.
    weights = np.arange(21, dtype=float)
    model = make_model(weight_linear=weights.tolist())
    model.fit_linear(lambda_range=[1.5])
    west, target, east = model.quantile_train.values()
    features, response, _ = form_xy(
        np.stack([west, east]), target, model.quantile_failure, 1
    )
    actual, y = reshape_for_cheb(features, response, 3)
    rows = []
    for day in range(8):
        for j in range(7):
            z = 2 * j / 7 - 1
            values = [1, *west[j : j + 3, day], *east[j : j + 3, day]]
            rows.append(np.kron(values, [1, z, 2 * z**2 - 1]))
    design = np.array(rows)
    expected_y = target[1:8].T.ravel()
    np.testing.assert_allclose(actual, design, atol=1e-14)
    np.testing.assert_array_equal(y, expected_y)

    # The augmented diagonal is lambda * sqrt(weight), so the normal
    # equations contain lambda squared. A zero entry leaves the intercept free.
    coeff = np.linalg.solve(
        design.T @ design + 1.5**2 * np.diag(weights), design.T @ expected_y
    )
    np.testing.assert_allclose(model.linear_coeff, coeff, atol=1e-12)
    fitted = (design @ coeff).reshape(8, 7)
    np.testing.assert_allclose(
        model.residuals_train, target[1:8].T - fitted, atol=1e-12
    )
    np.testing.assert_allclose(
        model.residuals_failure, model.quantile_failure[1:8].T - fitted, atol=1e-12
    )


def test_explicit_weights_follow_the_layout_until_replaced():
    # Even weights equal to the generated defaults are explicit when supplied.
    weights = np.tile([1, 4, 9], 7)
    model = make_model(weight_linear=weights)
    model.fit_linear()
    with pytest.raises(ValueError, match="weight_linear"):
        model.fit_linear(nlag=0)
    # Both layouts have 21 coefficients, but the feature blocks differ.
    with pytest.raises(ValueError, match="weight_linear"):
        model.fit_linear(nlag=0, num_basis=7)
    compare_fits(model, make_model(weight_linear=weights))
    replacement = np.arange(6)
    model.fit_linear(nlag=0, num_basis=2, weight_linear=replacement)
    model.fit_linear()
    compare_fits(model, make_model(0, 2, replacement))
    model.quantile_train = dict(reversed(model.quantile_train.items()))
    with pytest.raises(ValueError, match="weight_linear"):
        model.fit_linear()


@pytest.mark.parametrize(
    "invalid",
    [
        np.ones(20),
        np.ones(22),
        np.ones((7, 3)),
        1,
        [-1] + [1] * 20,
        [np.inf] * 21,
        [np.nan] * 21,
        [1j] * 21,
    ],
)
def test_invalid_weights_rejected_before_changing_the_fit(invalid):
    with pytest.raises(ValueError, match="weight_linear"):
        make_model(weight_linear=invalid)
    model = make_model(0, 1)
    model.fit_linear()
    with pytest.raises(ValueError, match="weight_linear"):
        model.fit_linear(nlag=1, num_basis=3, weight_linear=invalid)
    compare_fits(model, make_model(0, 1))


@pytest.mark.parametrize(
    "name, value",
    [
        ("nlag", -1),
        ("nlag", 0.5),
        ("nlag", True),
        ("num_basis", 0),
        ("num_basis", 2.5),
    ],
)
def test_invalid_dimensions(name, value):
    with pytest.raises(ValueError, match=name):
        make_model(**{name: value})
    with pytest.raises(ValueError, match=name):
        make_model().fit_linear(**{name: value})


def test_lag_must_leave_at_least_one_sample():
    model = make_model()
    with pytest.raises(ValueError, match="nlag"):
        model.fit_linear(nlag=5)
    model.fit_linear(nlag=np.int64(4))
    assert model.residuals_train.shape == (8, 1)


def test_public_weight_edits_are_retained_and_revalidated():
    model = make_model()
    model.weight_linear[2] = 7
    model.fit_linear()
    expected = np.tile([1, 4, 9], 7)
    expected[2] = 7
    compare_fits(model, make_model(weight_linear=expected))
    model.weight_linear[2] = -1
    with pytest.raises(ValueError, match="weight_linear"):
        model.fit_linear()
