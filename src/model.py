"""Build and train your model here. AdaBoost regression (AdaBoost.R2) for SBP and DBP: Caden Santiago's Phase 3 model.

Usage (from the repo root):
    python src/model.py

Steps:
  1. Tune on a random 25% of the training records with GroupKFold(5), scored by MAE (same protocol as the team's
     random forest, so the numbers compare).
  2. Refit the best settings on the full training set. The test set is scored once, after the settings are locked.
  3. Compare against baselines: predict the training mean, ridge regression, and one regression tree as deep as the
     boosted trees (the tree shows what boosting adds on top of its own weak learner).
  4. Save metrics to figures/adaboost/metrics.csv and plots to figures/adaboost/.

AdaBoostRegressor handles one target, so MultiOutputRegressor fits one booster for SBP and one for DBP.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # figures go to files; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import AdaBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.tree import DecisionTreeRegressor

import config
from pipeline import TARGETS, load_train_test

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures" / "adaboost"
TUNE_FRAC = 0.25        # share of training records used for the grid search
CURVE_ROWS = 20_000     # rows sampled for the error-vs-rounds curve (staged prediction is slow on 240k rows)
PARAM_GRID = {
    "estimator__estimator__max_depth": [4, 8, 12],          # weak-learner size
    "estimator__n_estimators": [50, 150],                   # boosting rounds
    "estimator__learning_rate": [0.1, 1.0],                 # shrinks each learner's weight
    "estimator__loss": ["linear", "square", "exponential"],  # how a sample's error turns into its next-round weight
}


def adaboost(max_depth=8, **kw) -> MultiOutputRegressor:
    tree = DecisionTreeRegressor(max_depth=max_depth, random_state=config.RANDOM_STATE)
    return MultiOutputRegressor(AdaBoostRegressor(tree, random_state=config.RANDOM_STATE, **kw), n_jobs=len(TARGETS))


def metrics(y_true: pd.DataFrame, y_pred: np.ndarray) -> list[dict]:
    """Per-target MAE, RMSE, R2, and the AAMI pair (mean error <= 5 mmHg, SD of error <= 8 mmHg)."""
    rows = []
    for i, t in enumerate(TARGETS):
        err = y_pred[:, i] - y_true[t].to_numpy()
        rows.append({"target": t.upper(),
                     "MAE": mean_absolute_error(y_true[t], y_pred[:, i]),
                     "RMSE": root_mean_squared_error(y_true[t], y_pred[:, i]),
                     "R2": r2_score(y_true[t], y_pred[:, i]),
                     "ME": err.mean(), "SDE": err.std(),
                     "within_10": np.mean(np.abs(err) <= 10)})   # BHS grading uses % within 5/10/15 mmHg
    return rows


def tune(X, y, groups) -> GridSearchCV:
    rng = np.random.default_rng(config.RANDOM_STATE)
    records = groups.unique()
    keep = groups.isin(rng.choice(records, int(len(records) * TUNE_FRAC), replace=False)).to_numpy()
    print(f"Tuning on {keep.sum()} windows from {int(len(records) * TUNE_FRAC)} records "
          f"({np.prod([len(v) for v in PARAM_GRID.values()])} settings x {config.CV_FOLDS} folds)")
    search = GridSearchCV(adaboost(), PARAM_GRID, cv=GroupKFold(config.CV_FOLDS),
                          scoring="neg_mean_absolute_error", n_jobs=-1, verbose=1)
    search.fit(X[keep], y[keep], groups=groups[keep])
    return search


def plot_pred_vs_actual(y_test, pred):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for i, (t, ax) in enumerate(zip(TARGETS, axes)):
        hb = ax.hexbin(y_test[t], pred[:, i], gridsize=60, bins="log", cmap="viridis", mincnt=1)
        lo, hi = y_test[t].min(), y_test[t].max()
        ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="perfect prediction")
        ax.set(xlabel=f"Actual {t.upper()} (mmHg)", ylabel=f"Predicted {t.upper()} (mmHg)", title=f"{t.upper()} (test set)")
        ax.legend(loc="upper left")
        fig.colorbar(hb, ax=ax, label="windows (log)")
    save(fig, "pred_vs_actual")


def plot_bland_altman(y_test, pred):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for i, (t, ax) in enumerate(zip(TARGETS, axes)):
        mean, diff = (pred[:, i] + y_test[t]) / 2, pred[:, i] - y_test[t]
        ax.hexbin(mean, diff, gridsize=60, bins="log", cmap="viridis", mincnt=1)
        md, sd = diff.mean(), diff.std()
        for v, ls in [(md, "-"), (md + 1.96 * sd, "--"), (md - 1.96 * sd, "--")]:
            ax.axhline(v, color="r", ls=ls, lw=1)
        ax.set(xlabel=f"Mean of predicted and actual {t.upper()} (mmHg)", ylabel="Predicted - actual (mmHg)",
               title=f"{t.upper()}: bias {md:.1f}, 95% limits {md - 1.96 * sd:.1f} to {md + 1.96 * sd:.1f}")
    save(fig, "bland_altman")


def plot_importance(model, columns):
    imp = pd.DataFrame({t.upper(): est.feature_importances_ for t, est in zip(TARGETS, model.estimators_)},
                       index=columns).sort_values("SBP")
    ax = imp.plot.barh(figsize=(7, 5))
    ax.set(xlabel="Importance (weighted mean impurity decrease)", title="AdaBoost feature importance")
    save(ax.figure, "feature_importance")
    return imp


def plot_rounds(model, X_train, y_train, X_test, y_test):
    """MAE after each boosting round on train and test. A diagnostic of the locked model, not used for tuning."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    tr = rng.choice(len(X_train), CURVE_ROWS, replace=False)
    te = rng.choice(len(X_test), CURVE_ROWS, replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for t, est, ax in zip(TARGETS, model.estimators_, axes):
        for name, X, y in [("train", X_train.iloc[tr], y_train[t].iloc[tr]), ("test", X_test.iloc[te], y_test[t].iloc[te])]:
            ax.plot([mean_absolute_error(y, p) for p in est.staged_predict(X)], label=name)
        ax.set(xlabel="Boosting round", ylabel="MAE (mmHg)", title=t.upper())
        ax.legend()
    save(fig, "mae_vs_rounds")


def save(fig, name: str):
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150)
    plt.close(fig)
    print(f"    saved figures/adaboost/{name}.png")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test, groups_train = load_train_test()

    search = tune(X_train, y_train, groups_train)
    cv = pd.DataFrame(search.cv_results_)
    cv["cv_mae"] = -cv["mean_test_score"]
    cols = [c for c in cv if c.startswith("param_")]
    cv[cols + ["cv_mae", "std_test_score", "mean_fit_time"]].sort_values("cv_mae").to_csv(FIG_DIR / "cv_results.csv", index=False)
    best = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
    print(f"Best settings: {best}, CV MAE {-search.best_score_:.2f} mmHg (mean of SBP and DBP)")
    print(cv.groupby("param_estimator__loss")["cv_mae"].min().round(2).to_string())

    model = adaboost(**best).fit(X_train, y_train)   # test set untouched until here

    baselines = {"Mean (train)": DummyRegressor(), "Ridge": Ridge(),
                 f"Single tree (depth {best['max_depth']})": DecisionTreeRegressor(max_depth=best["max_depth"],
                                                                                  random_state=config.RANDOM_STATE)}
    rows = [{"model": "AdaBoost", "split": "train", **m} for m in metrics(y_train, model.predict(X_train))]
    pred = model.predict(X_test)
    rows += [{"model": "AdaBoost", "split": "test", **m} for m in metrics(y_test, pred)]
    for name, est in baselines.items():
        rows += [{"model": name, "split": "test", **m} for m in metrics(y_test, est.fit(X_train, y_train).predict(X_test))]
    results = pd.DataFrame(rows)
    results.to_csv(FIG_DIR / "metrics.csv", index=False)
    print("\n" + results.round(3).to_string(index=False))

    plot_pred_vs_actual(y_test, pred)
    plot_bland_altman(y_test, pred)
    print("\nFeature importance:\n" + plot_importance(model, X_train.columns).iloc[::-1].round(3).to_string())
    plot_rounds(model, X_train, y_train, X_test, y_test)


if __name__ == "__main__":
    main()
