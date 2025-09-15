
import numpy as np
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from treg_cp import ConformalRegressor, conformal_quantile

def test_quantile_rule():
    r = np.array([1, 2, 3, 4, 5])
    # n=5, alpha=0.1 -> k=ceil((6)*(0.9))=ceil(5.4)=6 -> clamp to 5 -> r_5=5
    assert conformal_quantile(r, 0.1) == 5
    # alpha=0.2 -> k=ceil(6*0.8)=5 -> r_5=5
    assert conformal_quantile(r, 0.2) == 5
    # alpha=0.5 -> k=ceil(6*0.5)=3 -> r_3=3
    assert conformal_quantile(r, 0.5) == 3

def test_split_conformal_coverage_random_forest():
    X, y = make_regression(n_samples=4000, n_features=10, noise=15.0, random_state=0)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=1000, random_state=1)

    cr = ConformalRegressor(
        base_model=RandomForestRegressor(n_estimators=150, random_state=0),
        alpha=0.1, calibration_size=0.2, random_state=0,
    ).fit(X_tr, y_tr)

    lo, hi = cr.predict_interval(X_te)
    cov = cr.coverage(y_te, lo, hi)
    # target 90%; allow small fluctuation
    assert 0.86 <= cov <= 0.94, f"coverage={cov:.3f}"

def test_linear_model_basic():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 5))
    beta = np.array([2, -1, 0.5, 0.0, 3])
    noise = rng.normal(scale=5.0, size=3000)
    y = X @ beta + noise

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=800, random_state=42)
    from sklearn.linear_model import LinearRegression
    cr = ConformalRegressor(LinearRegression(), alpha=0.1, calibration_size=0.25, random_state=7).fit(X_tr, y_tr)
    lo, hi = cr.predict_interval(X_te)
    assert np.all(lo <= hi)
    cov = cr.coverage(y_te, lo, hi)
    assert 0.86 <= cov <= 0.94
