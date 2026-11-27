#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ============================================================
# REPEATED 5-FOLD CROSS-VALIDATION WITH STATISTICAL SUMMARY
# Optimized Extra Trees Regressor (ETR)
#
# Outputs:
# 1. All 25 CV fold results
# 2. Mean, median, SD, min, max, corrected 95% CI
# 3. Final independent test-set performance
# 4. CV R2 boxplot
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import t as student_t
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split, RepeatedKFold
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

# ============================================================
# 1. SETTINGS
# ============================================================

SEED = 42

# Change this path if your CSV is stored elsewhere.
CSV_PATH = r"D:\gainbandwith\Rdata.csv"

N_SPLITS = 5
N_REPEATS = 5
CONFIDENCE_LEVEL = 0.95

# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(CSV_PATH)

print("=" * 70)
print("DATASET INFORMATION")
print("=" * 70)

print("Dataset shape:", df.shape)
print("Available columns:", df.columns.tolist())

# Find columns without being sensitive to capitalization/spaces.
def find_column(dataframe, possible_names):
    lookup = {
        str(column).strip().lower(): column
        for column in dataframe.columns
    }

    for name in possible_names:
        if name.strip().lower() in lookup:
            return lookup[name.strip().lower()]

    raise ValueError(
        f"Could not find any of these columns: {possible_names}\n"
        f"Available columns: {dataframe.columns.tolist()}"
    )


LP_COL = find_column(df, ["LP"])
WP_COL = find_column(df, ["WP"])
T_COL = find_column(df, ["T"])
F_COL = find_column(
    df, ["Fr(GHz)", "Fr", "F", "Frequency"]
)

GAIN_COL = find_column(df, ["Gain"])
BW_COL = find_column(df, ["Bandwidth", "BW"])

FEATURE_COLS = [LP_COL, WP_COL, T_COL, F_COL]
TARGET_COLS = [GAIN_COL, BW_COL]

X = df[FEATURE_COLS].copy()
y = df[TARGET_COLS].copy()

# Check that inputs and targets are numeric and contain no missing values.
X = X.apply(pd.to_numeric, errors="raise")
y = y.apply(pd.to_numeric, errors="raise")

if X.isnull().any().any() or y.isnull().any().any():
    raise ValueError(
        "Missing values detected. Resolve them before running the analysis."
    )

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Non-finite values found in the input features.")

if not np.isfinite(y.to_numpy()).all():
    raise ValueError("Non-finite values found in the target columns.")

print("\nFeatures:", FEATURE_COLS)
print("Targets:", TARGET_COLS)
print("Total samples:", len(X))

# ============================================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

# First split: 70% development-training pool, 30% temporary pool.
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=SEED
)

# Divide the temporary pool equally into validation and test sets.
# This gives approximately 70% train, 15% validation, 15% test.
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=SEED
)

# Combine training and validation data for the CV robustness analysis.
# The original test set remains untouched.
X_dev = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
y_dev = pd.concat([y_train, y_val], axis=0).reset_index(drop=True)

print("\n" + "=" * 70)
print("DATA SPLIT")
print("=" * 70)

print(f"Training samples:              {len(X_train)}")
print(f"Validation samples:            {len(X_val)}")
print(f"Development samples for CV:    {len(X_dev)}")
print(f"Untouched test samples:        {len(X_test)}")

# ============================================================
# 4. OPTIMIZED EXTRA TREES REGRESSOR
# ============================================================

# These are the optimized parameters specified for your study.
ETR_PARAMS = {
    "n_estimators": 2100,
    "max_depth": 44,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": None,
    "bootstrap": False,
    "random_state": SEED,
    "n_jobs": -1
}


def make_etr(random_state=SEED):
    """Create ETR using the specified optimized parameters."""
    params = ETR_PARAMS.copy()
    params["random_state"] = random_state
    return ExtraTreesRegressor(**params)


# ============================================================
# 5. REPEATED 5-FOLD CROSS-VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("REPEATED 5-FOLD CROSS-VALIDATION")
print("=" * 70)

rkf = RepeatedKFold(
    n_splits=N_SPLITS,
    n_repeats=N_REPEATS,
    random_state=SEED
)

cv_results = []
fold_number = 1

for train_idx, val_idx in rkf.split(X_dev):

    X_cv_train = X_dev.iloc[train_idx]
    X_cv_val = X_dev.iloc[val_idx]

    y_cv_train = y_dev.iloc[train_idx]
    y_cv_val = y_dev.iloc[val_idx]

    # Use a reproducible but different random state for each evaluation.
    model = make_etr(random_state=SEED + fold_number)

    model.fit(X_cv_train, y_cv_train)
    predictions = model.predict(X_cv_val)

    # Column 0: Gain; column 1: Bandwidth.
    gain_actual = y_cv_val[GAIN_COL].to_numpy()
    gain_predicted = predictions[:, 0]

    bw_actual = y_cv_val[BW_COL].to_numpy()
    bw_predicted = predictions[:, 1]

    # Gain metrics.
    gain_r2 = r2_score(gain_actual, gain_predicted)
    gain_rmse = np.sqrt(
        mean_squared_error(gain_actual, gain_predicted)
    )
    gain_mae = mean_absolute_error(gain_actual, gain_predicted)

    # Bandwidth metrics.
    bw_r2 = r2_score(bw_actual, bw_predicted)
    bw_rmse = np.sqrt(
        mean_squared_error(bw_actual, bw_predicted)
    )
    bw_mae = mean_absolute_error(bw_actual, bw_predicted)

    cv_results.append({
        "Fold": fold_number,
        "Repeat": (fold_number - 1) // N_SPLITS + 1,
        "TrainSamples": len(train_idx),
        "ValidationSamples": len(val_idx),

        "Gain_R2": gain_r2,
        "Gain_RMSE": gain_rmse,
        "Gain_MAE": gain_mae,

        "Bandwidth_R2": bw_r2,
        "Bandwidth_RMSE": bw_rmse,
        "Bandwidth_MAE": bw_mae
    })

    print(
        f"Evaluation {fold_number:02d}/{N_SPLITS * N_REPEATS} completed"
    )

    fold_number += 1


cv_df = pd.DataFrame(cv_results)

# Export every fold evaluation.
cv_df.to_csv(
    "ETR_repeated_5fold_CV_all_folds.csv",
    index=False
)

# ============================================================
# 6. SUMMARY STATISTICS AND CORRECTED 95% CONFIDENCE INTERVALS
# ============================================================

# A conventional t-interval treats all fold scores as independent.
# Repeated CV scores are correlated, so the Nadeau-Bengio-style
# corrected resampled t interval is used here as a more cautious
# approximation.
#
# Corrected standard error:
# SE = SD * sqrt(1/N + mean(n_validation / n_training))
#
# CI = mean +/- t critical value * corrected standard error
#
# Note: This is an approximate corrected interval, not an exact
# confidence interval for all sources of model-selection uncertainty.

metric_columns = {
    "Gain R2": "Gain_R2",
    "Gain RMSE": "Gain_RMSE",
    "Gain MAE": "Gain_MAE",
    "Bandwidth R2": "Bandwidth_R2",
    "Bandwidth RMSE": "Bandwidth_RMSE",
    "Bandwidth MAE": "Bandwidth_MAE"
}

n_evaluations = len(cv_df)

if n_evaluations < 2:
    raise ValueError("At least two CV evaluations are required.")

# Average validation-to-training sample-size ratio across evaluations.
validation_train_ratio = np.mean(
    cv_df["ValidationSamples"] / cv_df["TrainSamples"]
)

# Critical t value for the requested two-sided confidence interval.
alpha = 1.0 - CONFIDENCE_LEVEL
critical_t = student_t.ppf(
    1.0 - alpha / 2.0,
    df=n_evaluations - 1
)

summary_rows = []

for metric_name, column_name in metric_columns.items():

    values = cv_df[column_name].dropna()

    n = len(values)
    mean_value = values.mean()
    median_value = values.median()
    std_value = values.std(ddof=1)

    # Corrected repeated-CV standard error.
    corrected_se = std_value * np.sqrt(
        (1.0 / n) + validation_train_ratio
    )

    margin = critical_t * corrected_se

    ci_lower = mean_value - margin
    ci_upper = mean_value + margin

    summary_rows.append({
        "Metric": metric_name,
        "N_Evaluations": n,
        "Mean": mean_value,
        "Median": median_value,
        "StandardDeviation": std_value,
        "CorrectedSE": corrected_se,
        "CI95_Lower": ci_lower,
        "CI95_Upper": ci_upper,
        "Minimum": values.min(),
        "Maximum": values.max()
    })


cv_summary = pd.DataFrame(summary_rows)

print("\n" + "=" * 70)
print("REPEATED 5-FOLD CV SUMMARY")
print("=" * 70)

print(f"Number of evaluations: {n_evaluations}")
print(f"Number of folds per repeat: {N_SPLITS}")
print(f"Number of repeats: {N_REPEATS}")
print(f"Mean validation/train ratio: {validation_train_ratio:.5f}")

print("\nMean, median, SD, and corrected 95% confidence intervals:")
print(cv_summary.round(6).to_string(index=False))

# Export the complete summary.
cv_summary.to_csv(
    "ETR_repeated_5fold_CV_summary_with_CI.csv",
    index=False
)

# ============================================================
# 7. FINAL MODEL: FIT ON DEVELOPMENT DATA, EVALUATE ON TEST SET
# ============================================================

print("\n" + "=" * 70)
print("FINAL INDEPENDENT TEST-SET PERFORMANCE")
print("=" * 70)

final_model = make_etr(random_state=SEED)
final_model.fit(X_dev, y_dev)

test_predictions = final_model.predict(X_test)

test_results = pd.DataFrame({
    "Target": ["Gain", "Bandwidth"],

    "R2": [
        r2_score(y_test[GAIN_COL], test_predictions[:, 0]),
        r2_score(y_test[BW_COL], test_predictions[:, 1])
    ],

    "RMSE": [
        np.sqrt(
            mean_squared_error(
                y_test[GAIN_COL], test_predictions[:, 0]
            )
        ),
        np.sqrt(
            mean_squared_error(
                y_test[BW_COL], test_predictions[:, 1]
            )
        )
    ],

    "MAE": [
        mean_absolute_error(
            y_test[GAIN_COL], test_predictions[:, 0]
        ),
        mean_absolute_error(
            y_test[BW_COL], test_predictions[:, 1]
        )
    ]
})

print(test_results.round(6).to_string(index=False))

test_results.to_csv(
    "ETR_final_independent_test_results.csv",
    index=False
)

# Save actual and predicted values for the test set.
test_predictions_df = pd.DataFrame({
    "Actual_Gain": y_test[GAIN_COL].to_numpy(),
    "Predicted_Gain": test_predictions[:, 0],
    "Actual_Bandwidth": y_test[BW_COL].to_numpy(),
    "Predicted_Bandwidth": test_predictions[:, 1]
})

test_predictions_df.to_csv(
    "ETR_final_test_actual_vs_predicted.csv",
    index=False
)

# ============================================================
# 8. BOX PLOT OF THE 25 CV R2 SCORES
# ============================================================

plt.figure(figsize=(8, 5.5))

plt.boxplot(
    [
        cv_df["Gain_R2"],
        cv_df["Bandwidth_R2"]
    ],
    labels=["Gain", "Bandwidth"],
    widths=0.5
)

plt.ylabel(r"$R^2$")
plt.title("Repeated 5-Fold Cross-Validation Performance of ETR")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig(
    "ETR_repeated_CV_R2_boxplot.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()

# ============================================================
# 9. REPORT OUTPUT FILES
# ============================================================

print("\n" + "=" * 70)
print("ANALYSIS COMPLETED")
print("=" * 70)

print("\nFiles generated:")
print("1. ETR_repeated_5fold_CV_all_folds.csv")
print("2. ETR_repeated_5fold_CV_summary_with_CI.csv")
print("3. ETR_final_independent_test_results.csv")
print("4. ETR_final_test_actual_vs_predicted.csv")
print("5. ETR_repeated_CV_R2_boxplot.png")


# In[ ]:




