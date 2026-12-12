"""Black-box proxy that counts how many rows the model scores."""

import numpy as np


class CountingModel:
    def __init__(self, sk_model):
        self.sk_model = sk_model
        self.classes_ = sk_model.classes_
        self.rows = 0

    def _n(self, X):
        X = np.asarray(X)
        return 1 if X.ndim == 1 else len(X)

    def predict(self, X):
        self.rows += self._n(X)
        return self.sk_model.predict(X)

    def predict_proba(self, X):
        self.rows += self._n(X)
        return self.sk_model.predict_proba(X)

    def reset(self):
        self.rows = 0
