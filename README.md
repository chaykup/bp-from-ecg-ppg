# BP Prediction from ECG and PPG features
- This project attempts to accurately predict systolic and diastolic blood pressure using ECG and PPG signals.
- The goal is to achieve continuous blood pressure monitoring without the need for invasive arterial lines or noninvasive cuffs.

## Set up

The processed data and the train/test split are already in the repo, so you don't need to download anything.
Clone the repo and set up the environment (Python 3.12):
```bash
git clone https://github.com/chaykup/bp-from-ecg-ppg.git
cd bp-from-ecg-ppg
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Models

Each model is its own script in `src/`. Run it from the repo root, e.g. `python src/neural_net.py`. Every script
trains on the same preprocessed train/test split, tunes with grouped cross-validation, and prints test-set MAE, RMSE
and R² for SBP and DBP. Metrics and any plots are saved to the output folder.

| Script | Model | Output folder |
| --- | --- | --- |
| `src/ridge.py` | Ridge regression | `figures/ridge/` |
| `src/random_forest.py` | Random forest | `figures/rf/` |
| `src/AdaBoost.py` | AdaBoost with regression trees | `figures/adaboost/` |
| `src/gradient_boosting.py` | Histogram gradient boosting | `figures/gradient_boosting/` |
| `src/neural_net.py` | Neural network (multilayer perceptron) | `figures/neural_net/` |

The split and the cross-validation folds are grouped by record. One patient can have several records, so the same
patient may appear in both the training and test sets, and scores may be optimistic for entirely new patients.

## Add a model

1. Copy the template `src/model.py` to a new file, e.g. `src/my_model.py`. It already loads the data into these variables:

    | Variable | Contents |
    | --- | --- |
    | `X_train`, `X_test` | Features, ready to use (cleaned, missing values filled, scaled). 240,948 train and 60,833 test rows, 11 columns |
    | `y_train`, `y_test` | Targets: columns `sbp` and `dbp` (mmHg) |
    | `groups_train` | The record each training row came from |

2. Write your model below the loading line, then run it from the repo root:
    ```bash
    python src/my_model.py
    ```
3. Add a row for it to the table above.

Tips:
- **Two targets.** Most scikit-learn regressors accept both columns of `y_train` at once. `SVR` and `HistGradientBoostingRegressor` don't; wrap them in `MultiOutputRegressor`.
- **Cross-validation.** Use `GroupKFold(5)` and pass `groups=groups_train` to `fit`, so windows from one record never sit in both a training and a validation fold.
- **Test set.** Only score on `X_test`/`y_test` once your model is final.

## Rebuild the data from scratch (optional)

1. Download the four `Part_*.mat` files from the [UCI repository](https://archive.ics.uci.edu/dataset/340/cuff+less+blood+pressure+estimation) into `data/raw/`.
2. Run, from the repo root:
    ```bash
    python src/build_table.py    # writes data/processed/features.parquet (~5 min)
    python src/split.py          # writes data/processed/split.csv
    python src/eda.py            # writes figures/eda/
    ```

![Demo Plots2](Figure_1.png)
![Demo Plots1](Figure.png)
