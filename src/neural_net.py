"""Neural network (multilayer perceptron) predicting SBP and DBP together. Run from the repo root: python src/neural_net.py

X_train, X_test: preprocessed features (pandas DataFrames, 11 columns, already cleaned, imputed and scaled)
y_train, y_test: targets, columns "sbp" and "dbp" in mmHg
groups_train:    record_id of each training row; pass groups=groups_train with GroupKFold when cross-validating

The network has one output per target. The targets are standardized before training (SBP varies about twice as much
as DBP, so raw mmHg would let SBP dominate the loss) and converted back to mmHg for prediction. Layer sizes, L2
penalty and number of epochs are tuned with GroupKFold so windows from one record never sit in both a training and a
validation fold. The test set is scored once, with the tuned model. Results are saved to figures/neural_net/.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from pipeline import load_train_test

SEED = 0
OUT_DIR = Path(__file__).resolve().parents[1] / "figures" / "neural_net"
OUT_DIR.mkdir(parents=True, exist_ok=True)

X_train, X_test, y_train, y_test, groups_train = load_train_test()

# The epoch count is a tuned hyperparameter, so stopping before the loss converges is intended.
# Early stopping is not used: its validation split is random, so it would mix windows of one record.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

model = TransformedTargetRegressor(
    regressor=MLPRegressor(activation="relu", solver="adam", batch_size=512, learning_rate_init=1e-3,
                           early_stopping=False, random_state=SEED),
    transformer=StandardScaler(),
)
param_grid = {
    "regressor__hidden_layer_sizes": [(64, 64), (128, 64, 32), (256, 128, 64)],
    "regressor__alpha": [1e-4, 1e-2, 1e-1],
    "regressor__max_iter": [20, 60],
}
search = GridSearchCV(model, param_grid, cv=GroupKFold(5), scoring="neg_mean_absolute_error", n_jobs=-1)
search.fit(X_train, y_train, groups=groups_train)

cv = pd.DataFrame(search.cv_results_)
cv = cv[[c for c in cv.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score"]]
cv[["mean_test_score"]] *= -1
cv = cv.rename(columns=lambda c: c.removeprefix("param_regressor__")).rename(
    columns={"mean_test_score": "cv_mae", "std_test_score": "cv_mae_sd"}
).sort_values("cv_mae")
cv.to_csv(OUT_DIR / "cv_results.csv", index=False)
print("Cross-validated MAE (mmHg, mean of SBP and DBP), best first:")
print(cv.to_string(index=False, float_format="%.4g"))
print("\nBest:", {k.removeprefix("regressor__"): v for k, v in search.best_params_.items()})


def report(name: str, y_true: pd.DataFrame, y_pred: np.ndarray) -> list[dict]:
    """MAE, RMSE, R2, mean error and SD of error (the AAMI criterion is |ME| <= 5 and SD <= 8 mmHg) per target."""
    print(f"\nTest set, {name}")
    rows = []
    for i, target in enumerate(y_true.columns):
        true, pred = y_true[target].to_numpy(), y_pred[:, i]
        err = pred - true
        row = {"model": name, "split": "test", "target": target.upper(), "MAE": mean_absolute_error(true, pred),
               "RMSE": root_mean_squared_error(true, pred), "R2": r2_score(true, pred), "ME": err.mean(), "SDE": err.std()}
        rows.append(row)
        print(f"  {row['target']}: MAE {row['MAE']:5.2f}   RMSE {row['RMSE']:5.2f}   R2 {row['R2']:5.3f}   "
              f"ME {row['ME']:+5.2f}   SD {row['SDE']:5.2f}")
    return rows


baseline = np.tile(y_train.mean().to_numpy(), (len(y_test), 1))
rows = report("Mean (train)", y_test, baseline) + report("Neural network", y_test, search.predict(X_test))
pd.DataFrame(rows).to_csv(OUT_DIR / "metrics.csv", index=False)
