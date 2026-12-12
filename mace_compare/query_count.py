"""Black-box proxy that counts how many distinct rows the model scores between resets.

A row scored twice within one explanation counts once: any caller could cache it, and counting
repeats would penalise implementations (e.g. RL envs that score a state for the transition and
again for the reward) rather than methods."""

import numpy as np


class CountingModel:
    # shortcut: dedupe memory is capped; past MAX_SEEN keys it restarts, so very long runs (CFRL
    # training, ~2M rows) may count a rare repeat twice. Explanations stay far below the cap.
    MAX_SEEN = 200_000

    def __init__(self, sk_model):
        self.sk_model = sk_model
        self.classes_ = sk_model.classes_
        self.rows = 0
        self._seen = set()

    def _count(self, X):
        try:
            A = np.asarray(X, dtype=float)
        except (TypeError, ValueError):  # non-numeric frame: count every row
            self.rows += 1 if np.ndim(X) == 1 else len(X)
            return
        if len(self._seen) > self.MAX_SEEN:
            self._seen = set()
        for r in np.atleast_2d(A):
            key = hash(r.tobytes())
            if key not in self._seen:
                self._seen.add(key)
                self.rows += 1

    def predict(self, X):
        self._count(X)
        return self.sk_model.predict(X)

    def predict_proba(self, X):
        self._count(X)
        return self.sk_model.predict_proba(X)

    def reset(self):
        self.rows = 0
        self._seen = set()
