"""Random forest predicting SBP and DBP together. Run from the repo root: python src/random_forest.py

X_train, X_test: preprocessed features (pandas DataFrames, 11 columns, already cleaned, imputed and scaled)
y_train, y_test: targets, columns "sbp" and "dbp" in mmHg
groups_train:    record_id of each training row; pass groups=groups_train with GroupKFold when cross-validating
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pipeline import load_train_test, load_table

# all random forest figures go in figures/rf at the repo root, no matter where the script is run from
FIG_DIR = Path(__file__).resolve().parent.parent / "figures" / "rf"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# load the shared train and test split that every model uses
X_train, X_test, y_train, y_test, groups_train = load_train_test()

# tune on a quarter of the recordings so the search is faster
# the final model still trains on all of the data
rng = np.random.default_rng(42)
recs = groups_train.unique()
keep = groups_train.isin(rng.choice(recs, size=len(recs) // 4, replace=False))

# settings the search is allowed to pick from
param_dist = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20, None],
    "min_samples_leaf": [5, 20, 50],
    "max_features": [0.3, 0.5, 1.0],
}

# try 12 random combos and score each with 5 fold cross validation
# groupkfold keeps windows from one record in the same fold
# a patient can have several records, so the same patient may still appear in more than one fold
search = RandomizedSearchCV(
    RandomForestRegressor(n_jobs=-1, random_state=42),
    param_dist, n_iter=12, cv=GroupKFold(5),
    scoring="neg_mean_absolute_error", random_state=42, verbose=1,
)
search.fit(X_train[keep], y_train[keep], groups=groups_train[keep])

# best settings and their cv error (score is negative so flip the sign)
print(search.best_params_, -search.best_score_)

# train the final model on the full training set with the best settings
rf = RandomForestRegressor(**search.best_params_, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)

# print mae rmse and r2 for both sbp and dbp and keep them for metrics.csv
rows = []
def report(name, y, pred):
    for i, t in enumerate(["sbp", "dbp"]):
        mae = mean_absolute_error(y[t], pred[:, i])
        rmse = np.sqrt(mean_squared_error(y[t], pred[:, i]))
        r2 = r2_score(y[t], pred[:, i])
        rows.append({"split": name, "target": t.upper(), "MAE": mae, "RMSE": rmse, "R2": r2})
        print(f"{name} {t}: MAE {mae:.2f}  RMSE {rmse:.2f}  R2 {r2:.3f}")

# train scores show how much the model memorized
# test scores show how it does on new records
report("train", y_train, rf.predict(X_train))
report("test", y_test, rf.predict(X_test))   # only run this once the model is final

# which features the forest relied on the most
pd.Series(rf.feature_importances_, index=X_train.columns).sort_values().plot.barh()
plt.tight_layout(); plt.savefig(FIG_DIR / "rf_importance.png", dpi=200)

# predicted vs actual and residual plots on the test set
pred = rf.predict(X_test)
rng = np.random.default_rng(42)
# only plot 5000 random points so the scatter is readable
idx = rng.choice(len(y_test), size=min(5000, len(y_test)), replace=False)

# left plot is sbp and right plot is dbp
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, i, t in zip(axes, range(2), ["sbp", "dbp"]):
    true, p = y_test[t].values[idx], pred[idx, i]
    ax.scatter(true, p, s=4, alpha=0.3)
    # dashed line is where a perfect prediction would land
    lims = [min(true.min(), p.min()), max(true.max(), p.max())]
    ax.plot(lims, lims, "r--", label="perfect prediction")
    ax.set_xlabel(f"Actual {t.upper()} (mmHg)")
    ax.set_ylabel(f"Predicted {t.upper()} (mmHg)")
    ax.set_title(f"{t.upper()}: predicted vs actual")
    ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "rf_pred_vs_actual.png", dpi=200)
plt.close()

# residual = predicted minus actual so below zero means the model guessed too low
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, i, t in zip(axes, range(2), ["sbp", "dbp"]):
    true, p = y_test[t].values[idx], pred[idx, i]
    ax.scatter(true, p - true, s=4, alpha=0.3)
    ax.axhline(0, color="r", linestyle="--")
    ax.set_xlabel(f"Actual {t.upper()} (mmHg)")
    ax.set_ylabel("Residual: predicted - actual (mmHg)")
    ax.set_title(f"{t.upper()}: residuals")
plt.tight_layout()
plt.savefig(FIG_DIR / "rf_residuals.png", dpi=200)
plt.close()

# ridge regression as a simple baseline to compare the forest against
ridge = Ridge().fit(X_train, y_train)
report("ridge test", y_test, ridge.predict(X_test))
pd.DataFrame(rows).to_csv(FIG_DIR / "metrics.csv", index=False)

# predicted vs actual over time for one test recording
df = load_table()
test_df = df[df["split"] == "test"]            # same rows and same order as X_test
pred = rf.predict(X_test)

# pick a typical recording instead of the best or worst one
# use the median error among test recordings with at least 50 windows
err = np.abs(pred[:, 0] - y_test["sbp"].values)
per_rec = test_df.assign(err=err).groupby("record_id").agg(n=("err", "size"), mae=("err", "mean"))
per_rec = per_rec[per_rec["n"] >= 50].sort_values("mae")
rid = per_rec.index[len(per_rec) // 2]

# grab that recording's windows and put them in time order
m = (test_df["record_id"] == rid).values
order = np.argsort(test_df.loc[m, "window_idx"].values)
t = test_df.loc[m, "window_idx"].values[order] * 8 / 60     # each window is 8 seconds so this converts to minutes

# top plot is sbp and bottom plot is dbp
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for ax, i, name in zip(axes, range(2), ["sbp", "dbp"]):
    ax.plot(t, y_test[name].values[m][order], label="actual", color="black", linewidth=1.2)
    ax.plot(t, pred[m, i][order], label="predicted", color="tab:red", linewidth=1.2, alpha=0.8)
    ax.set_ylabel(f"{name.upper()} (mmHg)")
    ax.legend(loc="upper right")
axes[1].set_xlabel("Time in recording (minutes)")
axes[0].set_title(f"Predicted vs actual blood pressure over time ({rid})")
plt.tight_layout()
plt.savefig(FIG_DIR / "rf_waveform.png", dpi=200)
plt.close()
