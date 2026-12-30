import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import numpy as np
import pandas as pd
from anomalydetector import MultiDataHandler, OutagePipeline


class TestOutagePipeline(unittest.TestCase):
    def setUp(self):
        self.sites = ["ac_power_inv_30339", "ac_power_inv_30342", "ac_power_inv_31746"]
        self.target = "ac_power_inv_30339"

    def test_fit_forwards_only_supported_options(self):
        model = OutagePipeline(self.sites, 101, model_residuals=object())
        data = object()
        quantile_options = dict(
            weight_quantiles=2,
            quantiles=[0.5],
            solver_quantiles="CLARABEL",
            num_harmonics=[3, 1],
        )
        linear_options = dict(
            nlag=1,
            num_basis=2,
            weight_linear=[1, 2],
            lambda_range=[0.1, 1],
            num_split=3,
        )
        residual_options = dict(residual_model=object(), train_size=0.7)
        with (
            patch.object(model, "fit_quantiles", autospec=True) as quantiles,
            patch.object(model, "fit_linear", autospec=True) as linear,
            patch.object(model, "fit_residuals", autospec=True) as residuals,
        ):
            self.assertIs(model.fit(data), residuals.return_value)
            result = model.fit(
                data,
                client=object(),
                **quantile_options,
                **linear_options,
                **residual_options,
            )
            quantiles.assert_called_with(data, **quantile_options)
            linear.assert_called_with(**linear_options)
            residuals.assert_called_with(**residual_options)
            self.assertIs(result, residuals.return_value)

    def test_predict_quantiles_replaces_site_data_on_each_call(self):
        model = OutagePipeline(self.sites, 3, model_residuals=object())
        model.start_train = pd.Timestamp("2024-01-01")
        model.spqs = {site: Mock() for site in self.sites}
        for fit in model.spqs.values():
            fit.transform.side_effect = lambda values, y: values + 1

        data = MultiDataHandler()
        data.common_days = pd.date_range("2024-01-03", periods=2)
        data.dil_mat = {site: np.full((3, 2), i) for i, site in enumerate(self.sites)}
        model.predict_quantiles(data)
        first = model.quantile_test
        self.assertEqual(first.keys(), data.dil_mat.keys())
        for site, values in data.dil_mat.items():
            np.testing.assert_array_equal(first[site], values + 1)

        data.common_days = pd.date_range("2024-01-10", periods=1)
        data.dil_mat = {self.target: np.full((3, 1), 8)}
        model.predict_quantiles(data)
        self.assertIsNot(model.quantile_test, first)
        self.assertEqual(set(model.quantile_test), {self.target})
        np.testing.assert_array_equal(model.quantile_test[self.target], [[9], [9], [9]])

        # A failed transform must not leave stale or partially updated predictions.
        data.dil_mat[self.sites[1]] = np.ones((3, 1))
        model.spqs[self.sites[1]].transform.side_effect = ValueError("transform failed")
        model.residuals_test = np.ones((1, 2))
        with self.assertRaisesRegex(ValueError, "transform failed"):
            model.predict_quantiles(data)
        self.assertIsNone(model.quantile_test)
        self.assertIsNone(model.residuals_test)

    def test_predict_classifies_current_daily_residuals(self):
        sites = self.sites[:2]
        classifier = Mock()
        classifier.predict.side_effect = lambda x: x[:, 0] > 0
        model = OutagePipeline(
            sites, 3, nlag=0, num_basis=1, model_residuals=classifier
        )
        model.start_train = pd.Timestamp("2024-01-01")
        model.spqs = {site: Mock() for site in sites}
        for fit in model.spqs.values():
            fit.transform.side_effect = lambda values, y: values
        model.quantile_train = {site: np.zeros((3, 2)) for site in sites}
        model.residuals_train = np.full((2, 2), 10.0)
        model.residuals_failure = np.full((2, 2), -10.0)
        model.linear_coeff = np.array([0.0, 1.0])
        model.preprocess = Mock()
        model.preprocess.transform.side_effect = lambda x: x - 1

        data = MultiDataHandler()
        data.common_days = pd.date_range("2024-01-03", periods=3)
        data.dil_mat = {
            self.target: np.array([[0, 1, 3], [2, 3, 1], [0, 0, 0]]),
            sites[1]: np.ones((3, 3)),
        }
        predictions = model.predict(data)

        # One row per prediction day, with the reference site subtracted.
        expected = np.array([[-1, 1], [0, 2], [2, 0]])
        np.testing.assert_array_equal(
            model.preprocess.transform.call_args.args[0], expected
        )
        np.testing.assert_array_equal(
            classifier.predict.call_args.args[0], expected - 1
        )
        np.testing.assert_array_equal(predictions, [False, False, True])

        data.common_days = data.common_days[:1]
        data.dil_mat = {self.target: np.full((3, 1), 3), sites[1]: np.ones((3, 1))}
        np.testing.assert_array_equal(model.predict(data), [True])

    def test_fit_quantiles(self):
        filepath = Path(__file__).parent.parent
        data_file_path = (
            filepath / "fixtures" / "anomaly_detection" / f"one_month_{self.target}.csv"
        )
        with open(data_file_path) as file:
            data = np.loadtxt(file, delimiter=",")

        common_file_path = (
            filepath / "fixtures" / "anomaly_detection" / "common_day.csv"
        )
        with open(common_file_path) as file:
            common_days = pd.to_datetime(np.loadtxt(file, delimiter=","), unit="ns")
        expected_data_file_path = (
            filepath
            / "fixtures"
            / "anomaly_detection"
            / f"one_month_transform_{self.target}.csv"
        )

        with open(expected_data_file_path) as file:
            expected_output = np.loadtxt(file, delimiter=",")

        # Reconstruct the MultidataHandler from the data
        dhs = MultiDataHandler(data_frames=[], datetime_col="measured_on")
        dhs.dil_mat = {self.target: data}
        dhs.common_days = common_days
        dhs.target = self.target
        dhs.generate_failure(target=dhs.target)
        model = OutagePipeline(
            [self.target],
            dhs.ndil(),
            target=self.target,
            quantiles=np.array([0.05, 0.5, 0.95]),
            solver_quantiles="clarabel",
            model_residuals="SVM",
        )
        model.fit_quantiles(dhs)
        actual_output = model.quantile_train[self.target]
        np.testing.assert_array_almost_equal(actual_output, expected_output, 4)

    def test_fit_linear(self):
        filepath = Path(__file__).parent.parent

        data_expected_file_path = (
            filepath / "fixtures" / "anomaly_detection" / "linear_coef.csv"
        )
        with open(data_expected_file_path) as file:
            expected_output = np.loadtxt(file, delimiter=",")

        model = OutagePipeline(
            self.sites,
            101,
            target=self.target,
            solver_quantiles="clarabel",
            model_residuals="SVM",
        )
        model.quantile_train = {}
        # reconstruct the OutagePipeline object
        for site in self.sites:
            data_file_path = (
                filepath
                / "fixtures"
                / "anomaly_detection"
                / f"one_month_transform_{site}.csv"
            )
            with open(data_file_path) as file:
                model.quantile_train[site] = np.loadtxt(file, delimiter=",")

        data_file_path = (
            filepath
            / "fixtures"
            / "anomaly_detection"
            / "one_month_transform_failure.csv"
        )
        with open(data_file_path) as file:
            data_transform = np.loadtxt(file, delimiter=",")
        model.quantile_failure = data_transform
        model.fit_linear()
        actual_output = model.linear_coeff
        np.testing.assert_array_almost_equal(actual_output, expected_output, 5)


if __name__ == "__main__":
    unittest.main()
