"""Neural network (multilayer perceptron) predicting SBP and DBP together. Run from the repo root: python src/neural_net.py

X_train, X_test: preprocessed features (pandas DataFrames, 11 columns, already cleaned, imputed and scaled)
y_train, y_test: targets, columns "sbp" and "dbp" in mmHg
groups_train:    record_id of each training row; pass groups=groups_train with GroupKFold when cross-validating

The network has one output per target. The targets are standardized before training (SBP varies about twice as much
as DBP, so raw mmHg would let SBP dominate the loss) and converted back to mmHg for prediction. Layer sizes, L2
penalty and number of epochs are tuned with GroupKFold so windows from one record never sit in both a training and a
validation fold. The test set is scored once, with the tuned model.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from pipeline import load_train_test

SEED = 0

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
print("Cross-validated MAE (mmHg, mean of SBP and DBP), best first:")
print(cv.rename(columns=lambda c: c.removeprefix("param_regressor__")).rename(
    columns={"mean_test_score": "cv_mae", "std_test_score": "cv_mae_sd"}
).sort_values("cv_mae").to_string(index=False, float_format="%.4g"))
print("\nBest:", {k.removeprefix("regressor__"): v for k, v in search.best_params_.items()})


def report(name: str, y_true: pd.DataFrame, y_pred: np.ndarray) -> None:
    """MAE, mean error and SD of error (the AAMI criterion is |ME| <= 5 and SD <= 8 mmHg), and R2 per target."""
    print(f"\n{name}")
    for i, target in enumerate(y_true.columns):
        err = y_pred[:, i] - y_true[target].to_numpy()
        print(f"  {target.upper()}: MAE {mean_absolute_error(y_true[target], y_pred[:, i]):5.2f}   "
              f"ME {err.mean():+5.2f}   SD {err.std():5.2f}   R2 {r2_score(y_true[target], y_pred[:, i]):5.3f}")


baseline = np.tile(y_train.mean().to_numpy(), (len(y_test), 1))
report("Test set, baseline (predict the training mean)", y_test, baseline)
report("Test set, neural network", y_test, search.predict(X_test))
