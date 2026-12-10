"""Mass-mean probe (difference of class means), optionally with tied-covariance whitening
(the "IID" variant of Marks and Tegmark). Fit only on training facts."""
from __future__ import annotations

import numpy as np


class MassMeanProbe:
    def __init__(self, whiten: bool = False, ridge: float = 1e-2):
        self.whiten, self.ridge = whiten, ridge
        self.direction = None
        self.mid = None

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, int)
        mu1, mu0 = X[y == 1].mean(0), X[y == 0].mean(0)
        d = mu1 - mu0
        if self.whiten:
            Xc = np.where(y[:, None] == 1, X - mu1, X - mu0)
            cov = Xc.T @ Xc / max(len(X) - 2, 1)
            cov += self.ridge * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
            d = np.linalg.solve(cov, d)
        self.direction = d / (np.linalg.norm(d) + 1e-12)
        self.mid = float(((mu1 + mu0) / 2) @ self.direction)
        return self

    def score(self, X):
        return np.asarray(X, float) @ self.direction - self.mid
