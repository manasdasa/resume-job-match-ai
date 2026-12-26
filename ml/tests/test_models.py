import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.metrics import score_predictions
from ml.models import MajorityClassifier, TorchClassifier, train_logistic_regression


class ModelTests(unittest.TestCase):
    def test_majority_baseline_always_predicts_the_most_common_label(self):
        X = np.zeros((5, 4), dtype=np.float32)
        y = np.array(["sales", "sales", "sales", "data", "software"])
        model = MajorityClassifier().fit(X, y)
        pred = model.predict(np.zeros((3, 4), dtype=np.float32))
        self.assertTrue((pred == "sales").all())

    def test_logistic_regression_learns_two_fake_groups(self):
        rng = np.random.default_rng(0)
        sales = rng.normal(loc=0.0, scale=0.1, size=(20, 8))
        data = rng.normal(loc=2.0, scale=0.1, size=(20, 8))
        X = np.vstack([sales, data]).astype(np.float32)
        y = np.array(["sales"] * 20 + ["data"] * 20)
        model = train_logistic_regression(X, y, seed=42)
        pred = model.predict(X)
        scores = score_predictions(y, pred, ["data", "sales"])
        self.assertGreater(scores["accuracy"], 0.9)

    def test_pytorch_net_can_fit_two_fake_groups(self):
        rng = np.random.default_rng(1)
        sales = rng.normal(loc=0.0, scale=0.1, size=(16, 8))
        data = rng.normal(loc=2.0, scale=0.1, size=(16, 8))
        X = np.vstack([sales, data]).astype(np.float32)
        y = np.array(["sales"] * 16 + ["data"] * 16)
        model = TorchClassifier(["data", "sales"], seed=42, epochs=30).fit(X, y)
        pred = model.predict(X)
        scores = score_predictions(y, pred, ["data", "sales"])
        self.assertGreater(scores["accuracy"], 0.9)


if __name__ == "__main__":
    unittest.main()
