
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple
from sklearn.base import clone, RegressorMixin
from sklearn.model_selection import train_test_split

def _as_2d(X):
    X = np.asarray(X)
    return X if X.ndim == 2 else X.reshape(-1, 1)

def conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    """
    Split Conformal の校正分位数：
    q = r_(k), where k = ceil((n + 1) * (1 - alpha))
    """
    r = np.sort(np.abs(np.asarray(residuals).ravel()))
    n = r.size
    if n == 0:
        raise ValueError("No residuals for calibration.")
    k = int(np.ceil((n + 1) * (1 - alpha)))  # 1-indexed
    k = max(1, min(k, n))
    return float(r[k - 1])

@dataclass
class ConformalRegressor:
    base_model: RegressorMixin
    alpha: float = 0.1
    calibration_size: float = 0.2  # if no explicit cal set, take this fraction from train
    random_state: Optional[int] = 42

    _fitted_model: Optional[RegressorMixin] = None
    _q: Optional[float] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_cal: Optional[np.ndarray] = None,
        y_cal: Optional[np.ndarray] = None,
        *,
        shuffle: bool = True,
    ) -> "ConformalRegressor":
        """
        Train base model + compute calibration quantile q.
        If X_cal/y_cal not provided, split from (X,y).
        """
        X = _as_2d(X); y = np.asarray(y).ravel()

        if (X_cal is None) != (y_cal is None):
            raise ValueError("X_cal and y_cal must be both provided or both None.")

        if X_cal is None:
            X_tr, X_cal, y_tr, y_cal = train_test_split(
                X, y, test_size=self.calibration_size,
                shuffle=shuffle, random_state=self.random_state
            )
        else:
            X_cal = _as_2d(X_cal); y_cal = np.asarray(y_cal).ravel()
            X_tr, y_tr = X, y

        model = clone(self.base_model)
        model.fit(X_tr, y_tr)
        self._fitted_model = model

        cal_pred = model.predict(X_cal)
        residuals = np.abs(y_cal - cal_pred)
        self._q = conformal_quantile(residuals, self.alpha)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = _as_2d(X)
        return self._fitted_model.predict(X)

    def predict_interval(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) = f(x) ± q"""
        self._check_fitted()
        X = _as_2d(X)
        mu = self._fitted_model.predict(X)
        q = self._q
        return mu - q, mu + q

    def coverage(self, y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
        y_true = np.asarray(y_true).ravel()
        return float(np.mean((y_true >= lower) & (y_true <= upper)))

    def _check_fitted(self):
        if self._fitted_model is None or self._q is None:
            raise RuntimeError("Model not fitted. Call .fit(...) first.")
