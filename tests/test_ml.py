"""Threshold tuning and the single-column leakage audit."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.agents.features import SOLO_THRESHOLD, _solo_predictors
from src.state.schema import TaskType
from src.tools import ml

CLASSIFY = TaskType.CLASSIFICATION


def rare_class_data(n=600, seed=0):
    """About 15% positives with a real but modest signal."""
    rng = np.random.default_rng(seed)
    y = pd.Series((rng.random(n) < 0.15).astype(int), name="y")
    X = pd.DataFrame({"signal": rng.normal(0, 1, n) + y, "noise": rng.normal(0, 1, n)})
    return X, y


def logistic(X, y):
    estimator = ml.candidate_estimators(CLASSIFY)["LogisticRegression"]
    return ml.make_pipeline(X, estimator).fit(X, y)


class TestThreshold:
    def test_a_rare_class_gets_a_lower_bar_and_better_recall_on_new_rows(self):
        X, y = rare_class_data()
        new_X, new_y = rare_class_data(seed=1)
        pipeline = logistic(X, y)

        threshold = ml.tune_threshold(pipeline, X, y)
        assert 0.05 <= threshold < 0.5

        before = ml.evaluate(pipeline, new_X, new_y, CLASSIFY)
        after = ml.evaluate(ml.with_threshold(pipeline, threshold), new_X, new_y, CLASSIFY)
        assert after["recall"] > before["recall"]
        assert after["f1"] > before["f1"]
        assert after["roc_auc"] == before["roc_auc"], "the ranking must not change"

    def test_a_costlier_miss_lowers_the_bar(self):
        X, y = rare_class_data()
        pipeline = logistic(X, y)
        assert ml.tune_threshold(pipeline, X, y, 20) < ml.tune_threshold(pipeline, X, y, 1)

    @pytest.mark.parametrize("y", [
        pd.Series([0, 1] * 50),             # balanced
        pd.Series([1] * 90 + [0] * 10),     # the positive class is the common one
        pd.Series([0] * 97 + [1] * 3),      # too few to choose on
        pd.Series([0, 1, 2, 2] * 25),       # not binary
    ])
    def test_other_targets_keep_the_default(self, y):
        X = pd.DataFrame({"x": np.arange(len(y), dtype=float)})
        assert ml.tune_threshold(logistic(X, y), X, y) is None

    def test_the_wrapped_model_survives_a_pickle_and_keeps_its_importances(self, tmp_path):
        X, y = rare_class_data()
        pipeline = logistic(X, y)
        joblib.dump(ml.with_threshold(pipeline, 0.2), tmp_path / "model.pkl")
        loaded = joblib.load(tmp_path / "model.pkl")

        expected = (pipeline.predict_proba(X)[:, 1] >= 0.2).astype(int)
        assert (loaded.predict(X) == expected).all()
        assert ml.feature_importances(loaded) == ml.feature_importances(pipeline)

    def test_text_labels_are_scored(self):
        X, y = rare_class_data()
        labels = y.map({0: "No", 1: "Yes"})
        pipeline = logistic(X, labels)
        model = ml.with_threshold(pipeline, ml.tune_threshold(pipeline, X, labels))
        assert set(model.predict(X)) == {"No", "Yes"}
        assert ml.evaluate(model, X, labels, CLASSIFY)["recall"] > 0


class TestSoloPredictors:
    @pytest.fixture
    def data(self):
        X, y = rare_class_data(400)
        return X.assign(y=y)

    def flagged(self, df, task=CLASSIFY):
        return set(_solo_predictors(df, "y", task))

    def test_honest_columns_and_unique_ids_pass(self, data):
        data["id"] = [f"C{i}" for i in range(len(data))]
        assert self.flagged(data) == set()

    def test_a_category_that_encodes_the_target(self, data):
        rng = np.random.default_rng(0)
        left, stayed = rng.choice(["closed", "left"], 400), rng.choice(["open", "new"], 400)
        data["status"] = np.where(data["y"] == 1, left, stayed)
        assert self.flagged(data) == {"status"}

    def test_a_group_key_whose_rows_share_one_outcome(self, data):
        group = np.repeat(np.arange(100), 4)
        data["y"] = (np.random.default_rng(0).random(100) < 0.3).astype(int)[group]
        data["household"] = [f"H{g}" for g in group]
        assert self.flagged(data) == {"household"}

    def test_a_numeric_code_with_no_linear_trend(self, data):
        sign = np.random.default_rng(0).choice([-1, 1], len(data))
        data["code"] = np.where(data["y"] == 1, 0, sign * 5)
        assert abs(data["code"].corr(data["y"])) < 0.2
        assert self.flagged(data) == {"code"}

    def test_a_text_target(self, data):
        data["copy"] = data["y"]
        data["y"] = data["y"].map({0: "No", 1: "Yes"})
        assert self.flagged(data) == {"copy"}

    def test_regression_and_timeseries(self):
        rng = np.random.default_rng(0)
        y = np.cumsum(rng.normal(0, 1, 500))
        df = pd.DataFrame({"y": y, "derived": np.abs(y - 3) + 1000 * (y > 3), "x": rng.random(500)})
        assert self.flagged(df, TaskType.REGRESSION) == {"derived"}
        assert self.flagged(df, TaskType.TIMESERIES) == set()

    def test_the_bar_is_above_a_strong_honest_column(self):
        from sklearn.datasets import load_iris

        iris = load_iris(as_frame=True)
        score = ml.solo_score(iris.data["petal width (cm)"], iris.target, CLASSIFY)
        assert 0.95 < score < SOLO_THRESHOLD
