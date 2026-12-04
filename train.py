import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

GENUINE_FILE = "features.csv"
IMPOSTER_FILE = "imposter_features.csv"   # optional
MODEL_FILE = "model.joblib"
TEST_FRACTION = 0.25
THRESHOLD_PCT = 95      # accept anything scoring within your own 95th percentile
SEED = 42


def load(path):
    return pd.read_csv(path).drop(columns="sample_id")


class ManhattanDetector:
    """Scaled Manhattan: sum of |x - mean| / mean_absolute_deviation per feature."""

    def fit(self, X, pct):
        self.mean = X.mean(axis=0)
        self.mad = np.abs(X - self.mean).mean(axis=0) + 1e-6
        self.threshold = np.percentile(self.score(X), pct)
        return self

    def score(self, X):               # higher = more suspicious
        return (np.abs(X - self.mean) / self.mad).sum(axis=1)

    def accept(self, X):
        return self.score(X) <= self.threshold


class SVMDetector:
    def fit(self, X, pct):
        self.scaler = StandardScaler().fit(X)
        self.svm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.1)
        self.svm.fit(self.scaler.transform(X))
        return self

    def accept(self, X):
        return self.svm.predict(self.scaler.transform(X)) == 1


def main():
    genuine = load(GENUINE_FILE)
    cols = list(genuine.columns)
    X = genuine.values

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(X))
    n_test = max(1, int(len(X) * TEST_FRACTION))
    test, train = X[idx[:n_test]], X[idx[n_test:]]
    print(f"Genuine samples: {len(train)} train / {n_test} test")

    imposter = None
    if os.path.exists(IMPOSTER_FILE):
        imposter = load(IMPOSTER_FILE)[cols].values
        print(f"Imposter samples: {len(imposter)}")
    else:
        print(f"(No {IMPOSTER_FILE} found - can only measure how often YOU are accepted)")

    models = {"Manhattan": ManhattanDetector(), "OneClassSVM": SVMDetector()}
    for name, m in models.items():
        m.fit(train, THRESHOLD_PCT)
        line = f"{name:12s} you accepted: {m.accept(test).mean():.0%}"
        if imposter is not None:
            line += f" | imposters rejected: {1 - m.accept(imposter).mean():.0%}"
        print(line)

    # Final model: refit on ALL your samples
    final = ManhattanDetector().fit(X, THRESHOLD_PCT)
    joblib.dump({"columns": cols, "mean": final.mean, "mad": final.mad,
                 "threshold": final.threshold}, MODEL_FILE)
    print(f"\nSaved Manhattan model trained on all {len(X)} samples -> {MODEL_FILE}")


if __name__ == "__main__":
    main()