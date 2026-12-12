
"""Build and train Ridge Regression for SBP and DBP prediction.
Run from the repo root: python src/ridge.py

X_train, X_test: preprocessed features (pandas DataFrames, 11 columns, already cleaned, imputed and scaled)
y_train, y_test: targets, columns "sbp" and "dbp"
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # figures go to files; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pipeline import load_train_test, load_table

# all ridge regression figures go in figures/ridge at the repo root, no matter where the script is run from
FIG_DIR = Path(__file__).resolve().parents[1] / "figures" / "ridge"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# load the shared train and test split that every model uses
X_train, X_test, y_train, y_test, groups_train = load_train_test()

# tune regularization strength alpha across a log-spaced grid
param_grid = {
    "alpha": np.logspace(-3, 4, 20),
}

# groupkfold keeps windows from one record in the same fold
# a patient can have several records, so the same patient may still appear in more than one fold
search = GridSearchCV(
    Ridge(),
    param_grid,
    cv=GroupKFold(5),
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    verbose=1,
)
search.fit(X_train, y_train, groups=groups_train)

print(f"\nBest alpha: {search.best_params_['alpha']:.4g} | Best 5-Fold GroupKFold CV MAE: {-search.best_score_:.2f} mmHg")

# train the final model on the full training set with the best alpha
ridge = Ridge(**search.best_params_)
ridge.fit(X_train, y_train)

# fit mean baseline for comparison
dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)

# -------------------------------------------------------------------------
# 1. Print Model Evaluation Table
# -------------------------------------------------------------------------
def evaluate_split(model_name, y_true, y_pred):
    rows = []
    for i, target in enumerate(["SBP", "DBP"]):
        col = target.lower()
        mae = mean_absolute_error(y_true[col], y_pred[:, i])
        rmse = np.sqrt(mean_squared_error(y_true[col], y_pred[:, i]))
        r2 = r2_score(y_true[col], y_pred[:, i])
        rows.append({
            "Model / Split": model_name,
            "Target": target,
            "MAE (mmHg)": round(mae, 2),
            "RMSE (mmHg)": round(rmse, 2),
            "R2": round(r2, 3),
        })
    return rows

eval_rows = []
eval_rows.extend(evaluate_split("Ridge (Train)", y_train, ridge.predict(X_train)))
eval_rows.extend(evaluate_split("Ridge (Test)", y_test, ridge.predict(X_test)))
eval_rows.extend(evaluate_split("Mean Baseline (Test)", y_test, dummy.predict(X_test)))

eval_df = pd.DataFrame(eval_rows)
eval_df.to_csv(FIG_DIR / "metrics.csv", index=False)

print("\n" + "=" * 64)
print("MODEL EVALUATION TABLE (RIDGE REGRESSION)")
print("=" * 64)
print(eval_df.to_string(index=False))
print("=" * 64 + "\n")

# -------------------------------------------------------------------------
# 2. Plot 1: Signed Feature Coefficients (SBP & DBP)
# -------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, i, t in zip(axes, range(2), ["sbp", "dbp"]):
    coefs = pd.Series(ridge.coef_[i], index=X_train.columns).sort_values()
    colors = ["tab:blue" if c >= 0 else "tab:orange" for c in coefs]
    coefs.plot.barh(ax=ax, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Standardized Coefficient (w)")
    ax.set_title(f"{t.upper()}: Ridge feature weights")
plt.tight_layout()
plt.savefig(FIG_DIR / "ridge_importance.png", dpi=200)
plt.close()

# -------------------------------------------------------------------------
# 3. Plot 2: Hyperparameter Validation Curve (Alpha vs CV MAE)
# -------------------------------------------------------------------------
cv_results = pd.DataFrame(search.cv_results_)
alphas = cv_results["param_alpha"].astype(float)
mean_mae = -cv_results["mean_test_score"]
std_mae = cv_results["std_test_score"]

fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogx(alphas, mean_mae, marker="o", label="Mean CV MAE")
ax.fill_between(alphas, mean_mae - std_mae, mean_mae + std_mae, alpha=0.2, label="±1 std")
ax.axvline(search.best_params_["alpha"], color="r", linestyle="--", label=f"Best alpha = {search.best_params_['alpha']:.3g}")
ax.set_xlabel("Regularization Strength (alpha)")
ax.set_ylabel("5-Fold GroupKFold MAE (mmHg)")
ax.set_title("Ridge Regression Hyperparameter Tuning Curve")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "ridge_cv_curve.png", dpi=200)
plt.close()

# -------------------------------------------------------------------------
# 4. Plot 3: Predicted vs Actual (Test Set)
# -------------------------------------------------------------------------
pred = ridge.predict(X_test)
rng = np.random.default_rng(42)
idx = rng.choice(len(y_test), size=min(5000, len(y_test)), replace=False)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, i, t in zip(axes, range(2), ["sbp", "dbp"]):
    true, p = y_test[t].values[idx], pred[idx, i]
    ax.scatter(true, p, s=4, alpha=0.3)
    lims = [min(true.min(), p.min()), max(true.max(), p.max())]
    ax.plot(lims, lims, "r--", label="perfect prediction")
    ax.set_xlabel(f"Actual {t.upper()} (mmHg)")
    ax.set_ylabel(f"Predicted {t.upper()} (mmHg)")
    ax.set_title(f"{t.upper()}: predicted vs actual")
    ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "ridge_pred_vs_actual.png", dpi=200)
plt.close()

# -------------------------------------------------------------------------
# 5. Plot 4: Residuals (Predicted - Actual)
# -------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, i, t in zip(axes, range(2), ["sbp", "dbp"]):
    true, p = y_test[t].values[idx], pred[idx, i]
    ax.scatter(true, p - true, s=4, alpha=0.3)
    ax.axhline(0, color="r", linestyle="--")
    ax.set_xlabel(f"Actual {t.upper()} (mmHg)")
    ax.set_ylabel("Residual: predicted - actual (mmHg)")
    ax.set_title(f"{t.upper()}: residuals")
plt.tight_layout()
plt.savefig(FIG_DIR / "ridge_residuals.png", dpi=200)
plt.close()

# -------------------------------------------------------------------------
# 6. Plot 5: Sequential Trace (First 150 Test Windows)
# -------------------------------------------------------------------------
n_windows = min(150, len(y_test))
window_idx = np.arange(n_windows)

fig, axes = plt.subplots(2, 1, figsize=(8, 9))
titles = [
    "Systolic BP (SBP) — Sequential Trace (First 150 Windows)",
    "Diastolic BP (DBP) — Sequential Trace (First 150 Windows)",
]

for ax, i, target, title in zip(axes, range(2), ["sbp", "dbp"], titles):
    ax.plot(
        window_idx,
        y_test[target].values[:n_windows],
        color="#1f2937",
        linestyle="-",
        linewidth=1.5,
        label="Actual BP",
    )
    ax.plot(
        window_idx,
        pred[:n_windows, i],
        color="#2a9d8f",
        linestyle="--",
        linewidth=1.5,
        label="Predicted BP (Ridge)",
    )
    ax.set_title(title)
    ax.set_xlabel("Test Window Index")
    ax.set_ylabel("BP (mmHg)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

plt.tight_layout()
plt.savefig(FIG_DIR / "ridge_sequential_trace_150.png", dpi=200)
plt.close()

# -------------------------------------------------------------------------
# 7. Plot 6: Time-Series Waveform on Median-MAE Test Recording
# -------------------------------------------------------------------------
df = load_table()
test_df = df[df["split"] == "test"]  # same rows and same order as X_test

err = np.abs(pred[:, 0] - y_test["sbp"].values)
per_rec = (
    test_df.assign(err=err)
    .groupby("record_id")
    .agg(n=("err", "size"), mae=("err", "mean"))
)
per_rec = per_rec[per_rec["n"] >= 50].sort_values("mae")
rid = per_rec.index[len(per_rec) // 2]

m = (test_df["record_id"] == rid).values
order = np.argsort(test_df.loc[m, "window_idx"].values)
t = test_df.loc[m, "window_idx"].values[order] * 8 / 60  # 8-second windows -> minutes

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for ax, i, name in zip(axes, range(2), ["sbp", "dbp"]):
    ax.plot(t, y_test[name].values[m][order], label="actual", color="black", linewidth=1.2)
    ax.plot(t, pred[m, i][order], label="predicted", color="tab:red", linewidth=1.2, alpha=0.8)
    ax.set_ylabel(f"{name.upper()} (mmHg)")
    ax.legend(loc="upper right")
axes[1].set_xlabel("Time in recording (minutes)")
axes[0].set_title(f"Predicted vs actual blood pressure over time ({rid})")
plt.tight_layout()
plt.savefig(FIG_DIR / "ridge_waveform.png", dpi=200)
plt.close()
