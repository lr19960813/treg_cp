
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from treg_cp import ConformalRegressor
from treg_cp.metrics import interval_width

# 1) make data
X, y = make_regression(n_samples=3000, n_features=6, noise=20.0, random_state=11)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=1000, random_state=12)

# 2) train + calibrate
cr = ConformalRegressor(
    base_model=RandomForestRegressor(n_estimators=300, random_state=0),
    alpha=0.1, calibration_size=0.2, random_state=0
).fit(X_tr, y_tr)

# 3) predict intervals
y_pred = cr.predict(X_te)
lo, hi = cr.predict_interval(X_te)
cov = cr.coverage(y_te, lo, hi)
w = interval_width(lo, hi)

print(f"Coverage ≈ {cov:.3f} (target=0.90)")
print(f"Avg width ≈ {w:.2f}")

# 4) visualize first 200 points
idx = np.arange(200)
plt.figure(figsize=(9, 4.5))
plt.plot(idx, y_te[:200], label="y_true")
plt.plot(idx, y_pred[:200], label="y_pred")
plt.fill_between(idx, lo[:200], hi[:200], alpha=0.2, label="interval")
plt.legend()
plt.title("Split Conformal Intervals (first 200 samples)")
plt.tight_layout()
plt.savefig("examples/quickstart_plot.png", dpi=160)
print("Saved figure to examples/quickstart_plot.png")
