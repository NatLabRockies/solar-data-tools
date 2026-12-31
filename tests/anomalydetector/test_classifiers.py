import sys
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from anomalydetector import OutagePipeline


def fit_and_predict(model, **options):
    # Enough independent rows per class for QDA and 57-component PCA.
    rng = np.random.default_rng(4)
    model.residuals_train = rng.normal(size=(120, 64))
    model.residuals_failure = rng.normal(-0.2, size=(120, 64))
    model.residuals_test = rng.normal(size=(7, 64))
    scores = model.fit_residuals(**options)
    labels = model.predict_residuals()
    assert labels.shape == (7,)
    assert set(labels) <= {0, 1}
    assert all(np.isfinite(list(scores.values())))
    return scores


@pytest.mark.parametrize(
    "name, expected",
    [
        ("SVM", SVC),
        ("logisticRegression", LogisticRegression),
        ("LDA", LinearDiscriminantAnalysis),
        ("QDA", QuadraticDiscriminantAnalysis),
        ("PCA+LDA", LinearDiscriminantAnalysis),
        ("PCA+QDA", QuadraticDiscriminantAnalysis),
        ("PCA+logisticRegression", LogisticRegression),
    ],
)
def test_base_classifiers(name, expected):
    model = OutagePipeline(["a", "b"], 71, model_residuals=name)
    fit_and_predict(model)
    fitted = model.residual_model
    if name.startswith("PCA+"):
        assert fitted.named_steps["pca"].n_components_ == 57
        fitted = fitted[-1]
    assert isinstance(fitted, expected)


def test_classifier_selection_and_replacement():
    classifier = LogisticRegression()
    model = OutagePipeline(["a", "b"], 71, model_residuals=classifier)
    fit_and_predict(model)
    assert model.residual_model is classifier
    fit_and_predict(model, residual_model="SVM")
    assert isinstance(model.residual_model, SVC)
    with pytest.raises(ValueError, match="unknown-name"):
        model.fit_residuals(residual_model="unknown-name")
    with pytest.raises(ValueError, match="unknown-name"):
        OutagePipeline(["a", "b"], 71, model_residuals="unknown-name")


def test_missing_anomaly_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "xgboost", None)
    for name in ("ensemble", "XGBoost"):
        with pytest.raises(ModuleNotFoundError, match=r"solar-data-tools\[anomaly\]"):
            OutagePipeline(["a", "b"], 71, model_residuals=name)
    fit_and_predict(OutagePipeline(["a", "b"], 71, model_residuals="SVM"))


def test_default_ensemble():
    pytest.importorskip("xgboost")
    model = OutagePipeline(["a", "b"], 71)
    fit_and_predict(model)
    ensemble = model.residual_model
    assert isinstance(ensemble, VotingClassifier)
    assert ensemble.voting == "soft"
    members = ensemble.named_estimators_
    assert list(members) == ["xgb", "svm", "PCAlogreg", "PCA_QDA"]
    assert members.xgb.get_booster().num_boosted_rounds() == 100
    assert members.svm.probability
    assert isinstance(members.PCAlogreg[-1], LogisticRegression)
    assert isinstance(members.PCA_QDA[-1], QuadraticDiscriminantAnalysis)
    for pipeline in (members.PCAlogreg, members.PCA_QDA):
        assert pipeline.named_steps["pca"].n_components_ == 57


def test_xgboost_fits_fixed_rounds_and_only_scores_validation_rows():
    pytest.importorskip("xgboost")
    model = OutagePipeline(["a", "b"], 71, model_residuals="XGBoost")
    classifier = model.residual_model
    with patch.object(classifier, "fit", wraps=classifier.fit) as fit:
        scores = fit_and_predict(model, train_size=0.75)
    assert classifier.get_booster().num_boosted_rounds() == 100

    X = np.vstack([model.residuals_train, model.residuals_failure])
    y = np.repeat([0, 1], 120)
    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.25, random_state=0)
    scaler = StandardScaler().fit(X_fit)
    np.testing.assert_allclose(model.preprocess.mean_, scaler.mean_)
    assert fit.call_count == 1
    assert not fit.call_args.kwargs
    np.testing.assert_allclose(fit.call_args.args[0], scaler.transform(X_fit))
    np.testing.assert_array_equal(fit.call_args.args[1], y_fit)
    pred = classifier.predict(scaler.transform(X_val))
    assert scores["accuracy_val"] == accuracy_score(y_val, pred)
    assert scores["f1_score_val"] == f1_score(y_val, pred)
