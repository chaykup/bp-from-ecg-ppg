"""Histogram gradient boosting, one model per target (SBP and DBP). Run from the repo root: python src/gradient_boosting.py

Tunes each target with a random search over GroupKFold folds, then scores the test set once. Metrics, CV results and
plots go to figures/gradient_boosting/; the fitted models go to models/ (not committed).
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_score

#Path for pipeline
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from pipeline import ROOT, TARGETS, load_train_test

N_ITER = 15             # random hyperparameter settings tried per target
PARAM_SPACE = {
    "learning_rate": loguniform(0.02, 0.3),
    "max_iter": [200, 400, 600],
    "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": [20, 50, 100, 200, 500],
    "l2_regularization": [0.0, 0.1, 1.0, 10.0],
    "max_features": [0.5, 0.8, 1.0],
}
# Setting the built-in early stopping to off.
BASE = HistGradientBoostingRegressor(early_stopping=False, random_state=config.RANDOM_STATE)

MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "figures" / "gradient_boosting"

# Plotting
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
COLORS = {"sbp": BLUE, "dbp": ORANGE}
NAMES = {"sbp": "Systolic (SBP)", "dbp": "Diastolic (DBP)"}
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold",
})

#Metrics
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """The three evaluation measurements: MAE and RMSE (mmHg) and R²."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }

#Tuning
def tune(X, y, groups, target):
    search = RandomizedSearchCV(
        BASE, PARAM_SPACE, n_iter=N_ITER, cv=GroupKFold(config.CV_FOLDS), scoring="neg_mean_absolute_error",
        random_state=config.RANDOM_STATE, n_jobs=1, refit=True, return_train_score=True, verbose=2,
    )
    t0 = time.time()
    search.fit(X, y, groups=groups)
    print(f"[{target}] search took {time.time() - t0:.0f} s; best CV MAE {-search.best_score_:.2f} mmHg")
    cv = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    cols = [c for c in cv.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score", "mean_train_score"]
    cv[cols].rename(columns=lambda c: c.removeprefix("param_")).to_csv(FIG_DIR / f"cv_results_{target}.csv", index=False)
    return search

#Baseline model
def baseline_cv(model, X, y, groups) -> float:
    return float(-cross_val_score(model, X, y, groups=groups, cv=GroupKFold(config.CV_FOLDS),
                                  scoring="neg_mean_absolute_error").mean())

#Plotting for Prediction vs Reference
def plot_pred_vs_ref(y_test, preds):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True)
    for ax, t in zip(axes, TARGETS):
        yt, yp = y_test[t].to_numpy(), preds[t]
        lo, hi = np.floor(min(yt.min(), yp.min())), np.ceil(max(yt.max(), yp.max()))
        hb = ax.hexbin(yt, yp, gridsize=60, cmap="Blues", mincnt=1, bins="log", extent=(lo, hi, lo, hi))
        ax.plot([lo, hi], [lo, hi], color=INK, lw=1.2, ls="--", label="Perfect prediction")
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel="Reference (mmHg)", ylabel="Predicted (mmHg)",
               title=f"{NAMES[t]}  ·  MAE {np.mean(np.abs(yp - yt)):.1f} mmHg")
        ax.legend(loc="upper left", frameon=False)
        fig.colorbar(hb, ax=ax, shrink=0.8, label="Windows (log scale)")
    fig.suptitle("Gradient Boosting: predicted vs reference BP on the test set", fontweight="bold")
    fig.savefig(FIG_DIR / "pred_vs_ref.png", dpi=150)
    plt.close(fig)


def plot_importance(importances):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    for ax, t in zip(axes, TARGETS):
        imp = importances[t].sort_values("mean")
        ax.barh(imp.index, imp["mean"], xerr=imp["std"], color=COLORS[t], height=0.6,
                error_kw={"ecolor": INK2, "lw": 1})
        ax.grid(axis="y", visible=False)
        ax.set(xlabel="Increase in MAE when shuffled (mmHg)", title=NAMES[t])
    fig.suptitle("Permutation feature importance (test set)", fontweight="bold")
    fig.savefig(FIG_DIR / "permutation_importance.png", dpi=150)
    plt.close(fig)


def main():
    for d in (MODEL_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, groups_train = load_train_test()
    print(f"Train {X_train.shape}, test {X_test.shape}, {groups_train.nunique()} training records")

    models, out = {}, {"n_train": len(X_train), "n_test": len(X_test), "features": list(X_train.columns)}
    for t in TARGETS:
        search = tune(X_train, y_train[t], groups_train, t)
        models[t] = search.best_estimator_
        out[t] = {
            "best_params": {k: (float(v) if isinstance(v, float) else v) for k, v in search.best_params_.items()},
            "cv_mae": float(-search.best_score_),
            "cv_mae_sd": float(search.cv_results_["std_test_score"][search.best_index_]),
            "cv_mae_mean_baseline": baseline_cv(DummyRegressor(), X_train, y_train[t], groups_train),
            "cv_mae_linear_regression": baseline_cv(LinearRegression(), X_train, y_train[t], groups_train),
        }
    joblib.dump(models, MODEL_DIR / "gradient_boosting.joblib")

    # Final model chosen then score the test set once
    preds = {t: models[t].predict(X_test) for t in TARGETS}
    rng = np.random.default_rng(config.RANDOM_STATE)
    sub = rng.choice(len(X_test), size=min(15_000, len(X_test)), replace=False)
    importances = {}
    for t in TARGETS:
        out[t]["test"] = metrics(y_test[t].to_numpy(), preds[t])
        pi = permutation_importance(models[t], X_test.iloc[sub], y_test[t].iloc[sub], n_repeats=5,
                                    scoring="neg_mean_absolute_error", random_state=config.RANDOM_STATE)
        importances[t] = pd.DataFrame({"mean": pi.importances_mean, "std": pi.importances_std}, index=X_test.columns)
        out[t]["permutation_importance"] = importances[t]["mean"].sort_values(ascending=False).round(3).to_dict()

    (FIG_DIR / "metrics.json").write_text(json.dumps(out, indent=2))
    plot_pred_vs_ref(y_test, preds)
    plot_importance(importances)

    print(f"\n{'':4s} {'CV MAE':>14s} {'mean-only':>10s} {'linear':>8s} | {'test MAE':>8s} {'RMSE':>6s} {'R²':>5s}")
    for t in TARGETS:
        r, m = out[t], out[t]["test"]
        print(f"{t:4s} {r['cv_mae']:7.2f} ± {r['cv_mae_sd']:4.2f} {r['cv_mae_mean_baseline']:10.2f} "
              f"{r['cv_mae_linear_regression']:8.2f} | {m['mae']:8.2f} {m['rmse']:6.2f} {m['r2']:5.2f}")


if __name__ == "__main__":
    main()
