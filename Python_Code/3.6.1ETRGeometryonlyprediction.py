#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ============================================================
# CELL 1: IMPORT LIBRARIES AND CONFIGURATION
# ETR WITHOUT RESONANT FREQUENCY (Fr)
# ============================================================

import os
import json
import random
import time
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
import joblib

from sklearn.ensemble import ExtraTreesRegressor

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# FIX RANDOMNESS
# ------------------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)

# ------------------------------------------------------------
# OPTUNA SETTINGS
# ------------------------------------------------------------

N_TRIALS = 150

optuna.logging.set_verbosity(
    optuna.logging.WARNING
)

print("Libraries imported successfully.")
print("Random seed:", SEED)
print("Optuna trials:", N_TRIALS)


# In[2]:


# ============================================================
# CELL 2: LOAD DATASET AND SELECT FEATURES
# ============================================================

# Original dataset location
CSV_PATH = r"D:\gainbandwith\Rdata.csv"

# Separate output directory
OUTPUT_DIR = Path(
    r"D:\gainbandwith\ETR_Without_Fr_Results"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ------------------------------------------------------------
# LOAD DATASET
# ------------------------------------------------------------

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {CSV_PATH}"
    )

df = pd.read_csv(CSV_PATH)

print("Dataset loaded successfully.")
print("Dataset shape:", df.shape)

print("\nAvailable columns:")
print(df.columns.tolist())

# ------------------------------------------------------------
# REQUIRED COLUMNS
# ------------------------------------------------------------

required_columns = [
    "LP",
    "WP",
    "T",
    "Gain",
    "Bandwidth"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

# Check numerical values
for col in required_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

if df[required_columns].isnull().any().any():
    raise ValueError(
        "Missing or non-numeric values found. "
        "Check the original dataset before proceeding."
    )

# ------------------------------------------------------------
# INPUT FEATURES: Fr REMOVED
# ------------------------------------------------------------

X = df[["LP", "WP", "T"]].copy()

# ------------------------------------------------------------
# OUTPUT TARGETS: UNCHANGED
# ------------------------------------------------------------

y = df[["Gain", "Bandwidth"]].copy()

# ------------------------------------------------------------
# VERIFY FEATURE SELECTION
# ------------------------------------------------------------

print("\nInput features:")
print(X.columns.tolist())

print("\nPrediction targets:")
print(y.columns.tolist())

print("\nIs Fr included in model inputs?")
print(any("Fr" in col for col in X.columns))

print("\nNumber of samples:", len(df))

print("\nFirst five rows of input features:")
display(X.head())

print("\nFirst five rows of targets:")
display(y.head())

print("\nDataset preparation completed.")


# In[3]:


# ============================================================
# CELL 3: DATA SPLITTING
# TRAIN 70% | VALIDATION 15% | TEST 15%
# ============================================================

# ------------------------------------------------------------
# STEP 1: TRAINING 70% + TEMPORARY 30%
# ------------------------------------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=SEED
)

# ------------------------------------------------------------
# STEP 2: VALIDATION 15% + TEST 15%
# ------------------------------------------------------------

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=SEED
)

# ------------------------------------------------------------
# DISPLAY PARTITION SIZES
# ------------------------------------------------------------

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

print("\nPartition dimensions:")

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

# ------------------------------------------------------------
# CHECK DATA PARTITIONING
# ------------------------------------------------------------

assert set(X_train.index).isdisjoint(X_val.index)
assert set(X_train.index).isdisjoint(X_test.index)
assert set(X_val.index).isdisjoint(X_test.index)

print("\nNo overlapping samples between subsets.")

print("\nData splitting completed successfully.")


# In[4]:


# ============================================================
# CELL 4: EVALUATION METRICS
# ============================================================

# ------------------------------------------------------------
# MAPE FUNCTION
# ------------------------------------------------------------

def mape(y_true, y_pred, eps=1e-9):

    y_true = np.asarray(
        y_true,
        dtype=float
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float
    )

    denominator = np.maximum(
        np.abs(y_true),
        eps
    )

    return float(
        np.mean(
            np.abs(
                (y_true - y_pred) / denominator
            )
        ) * 100
    )


# ------------------------------------------------------------
# SINGLE TARGET METRICS
# ------------------------------------------------------------

def metrics_1d(y_true, y_pred):

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    mse = mean_squared_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(mse)

    mape_value = mape(
        y_true,
        y_pred
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE(%)": mape_value,
        "R2": r2
    }


# ------------------------------------------------------------
# MULTI-OUTPUT METRICS TABLE
# ------------------------------------------------------------

def metrics_table(
    y_true_df,
    y_pred_np,
    split_name=""
):

    y_true_np = y_true_df.to_numpy()

    gain_true = y_true_np[:, 0]
    bw_true = y_true_np[:, 1]

    gain_pred = y_pred_np[:, 0]
    bw_pred = y_pred_np[:, 1]

    gain_metrics = metrics_1d(
        gain_true,
        gain_pred
    )

    bw_metrics = metrics_1d(
        bw_true,
        bw_pred
    )

    overall = {

        "MAE": mean_absolute_error(
            y_true_np,
            y_pred_np
        ),

        "MSE": mean_squared_error(
            y_true_np,
            y_pred_np
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                y_true_np,
                y_pred_np
            )
        ),

        "MAPE(%)": (
            gain_metrics["MAPE(%)"] +
            bw_metrics["MAPE(%)"]
        ) / 2,

        "R2": r2_score(
            y_true_np,
            y_pred_np,
            multioutput="uniform_average"
        )
    }

    results = pd.DataFrame(
        [
            gain_metrics,
            bw_metrics,
            overall
        ],
        index=[
            "Gain",
            "Bandwidth",
            "Overall(avg)"
        ]
    )

    results.index.name = (
        f"{split_name} Metrics"
    )

    return results


print("Evaluation metric functions defined.")


# In[5]:


# ============================================================
# CELL 5: OPTUNA HYPERPARAMETER OPTIMIZATION
# EXTRA TREES REGRESSOR WITHOUT Fr
#
# 150 Trials | TPE Sampler | Random Seed = 42
# Progress bar disabled to avoid Jupyter widget errors
# ============================================================

# ------------------------------------------------------------
# 1. DEFINE OPTUNA OBJECTIVE FUNCTION
# ------------------------------------------------------------

def objective_no_fr(trial):

    params = {

        "n_estimators": trial.suggest_int(
            "n_estimators",
            200,
            3000,
            step=100
        ),

        "max_depth": trial.suggest_int(
            "max_depth",
            3,
            60
        ),

        "min_samples_split": trial.suggest_int(
            "min_samples_split",
            2,
            20
        ),

        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf",
            1,
            20
        ),

        "max_features": trial.suggest_categorical(
            "max_features",
            ["sqrt", "log2", None]
        ),

        "bootstrap": trial.suggest_categorical(
            "bootstrap",
            [True, False]
        ),

        "random_state": SEED,

        "n_jobs": 1
    }

    # Create ETR model
    model = ExtraTreesRegressor(
        **params
    )

    # Train using training data
    model.fit(
        X_train,
        y_train
    )

    # Predict validation data
    y_val_pred = model.predict(
        X_val
    )

    # Calculate uniform average R2
    combined_r2 = r2_score(
        y_val,
        y_val_pred,
        multioutput="uniform_average"
    )

    return float(combined_r2)


# ------------------------------------------------------------
# 2. CREATE OR RESUME OPTUNA STUDY
# ------------------------------------------------------------

if "study_no_fr" not in globals():

    sampler_no_fr = optuna.samplers.TPESampler(
        seed=SEED
    )

    study_no_fr = optuna.create_study(
        direction="maximize",
        sampler=sampler_no_fr,
        study_name="ETR_Geometry_Only_No_Fr"
    )

    print("New Optuna study created.")

else:

    print("Existing Optuna study detected.")
    print("Completed/recorded trials:",
          len(study_no_fr.trials))


# ------------------------------------------------------------
# 3. PROGRESS CALLBACK
# ------------------------------------------------------------

def optimization_callback(study, trial):

    if (trial.number + 1) % 10 == 0:

        print(
            f"Trial {trial.number + 1}/150 | "
            f"Best Validation R2: {study.best_value:.6f}"
        )


# ------------------------------------------------------------
# 4. RECORD OPTIMIZATION START TIME
# ------------------------------------------------------------

optimization_start_datetime = datetime.now()

optimization_start_time = time.perf_counter()

print("\n==============================================")
print("ETR WITHOUT Fr - OPTUNA OPTIMIZATION STARTED")
print("==============================================")

print("Start time:", optimization_start_datetime)

print("Input features:", ["LP", "WP", "T"])

print("Number of trials:", N_TRIALS)

print("Random seed:", SEED)

print("Sampler: TPE")


# ------------------------------------------------------------
# 5. RUN OPTUNA OPTIMIZATION
# ------------------------------------------------------------

remaining_trials = max(
    0,
    N_TRIALS - len(study_no_fr.trials)
)

if remaining_trials > 0:

    print(
        f"\nRunning {remaining_trials} remaining trials..."
    )

    study_no_fr.optimize(
        objective_no_fr,
        n_trials=remaining_trials,
        callbacks=[optimization_callback],
        show_progress_bar=False
    )

else:

    print("\nAll 150 trials have already been completed.")


# ------------------------------------------------------------
# 6. RECORD OPTIMIZATION END TIME
# ------------------------------------------------------------

optimization_end_time = time.perf_counter()

optimization_end_datetime = datetime.now()

optuna_time_no_fr = (
    optimization_end_time -
    optimization_start_time
)


# ------------------------------------------------------------
# 7. DISPLAY OPTIMIZATION RESULTS
# ------------------------------------------------------------

print("\n==============================================")
print("OPTUNA OPTIMIZATION COMPLETED")
print("==============================================")

print("\nStart time:")
print(optimization_start_datetime)

print("\nEnd time:")
print(optimization_end_datetime)

print("\nOptimization time (seconds):")

print(round(optuna_time_no_fr, 3))

print("\nOptimization time (minutes):")

print(round(optuna_time_no_fr / 60, 3))

print("\nTotal recorded trials:")

print(len(study_no_fr.trials))

print("\nBest Validation R2:")

print(study_no_fr.best_value)

print("\nBest Hyperparameters:")

for parameter, value in study_no_fr.best_params.items():

    print(f"{parameter}: {value}")


# ------------------------------------------------------------
# 8. SAVE OPTIMAL HYPERPARAMETERS
# ------------------------------------------------------------

with open(
    OUTPUT_DIR / "ETR_without_Fr_best_params.json",
    "w"
) as f:

    json.dump(
        study_no_fr.best_params,
        f,
        indent=4
    )


# ------------------------------------------------------------
# 9. SAVE OPTIMIZATION TIMINGS
# ------------------------------------------------------------

timing_information = {

    "Model": "ETR Without Fr",

    "Input_Features": ["LP", "WP", "T"],

    "Prediction_Targets": ["Gain", "Bandwidth"],

    "Number_of_Trials": len(study_no_fr.trials),

    "Random_Seed": SEED,

    "Sampler": "TPESampler",

    "Best_Validation_R2": study_no_fr.best_value,

    "Start_Time": str(optimization_start_datetime),

    "End_Time": str(optimization_end_datetime),

    "Optimization_Time_Seconds": optuna_time_no_fr,

    "Optimization_Time_Minutes": optuna_time_no_fr / 60,

    "Best_Hyperparameters": study_no_fr.best_params

}

with open(
    OUTPUT_DIR / "ETR_without_Fr_Optimization_Timing.json",
    "w"
) as f:

    json.dump(
        timing_information,
        f,
        indent=4
    )


print("\nBest hyperparameters and timing saved successfully.")

print("\nOutput folder:")
print(OUTPUT_DIR)


# In[6]:


# ============================================================
# CELL 6: TRAIN OPTIMIZED ETR WITHOUT Fr
# AND EVALUATE MODEL PERFORMANCE
# ============================================================

# ------------------------------------------------------------
# TRAIN MODEL USING OPTIMAL HYPERPARAMETERS
# ------------------------------------------------------------

best_etr_no_fr = ExtraTreesRegressor(
    **study_no_fr.best_params,
    random_state=SEED,
    n_jobs=1
)

best_etr_no_fr.fit(
    X_train,
    y_train
)

print("Optimized ETR model trained successfully.")

# ------------------------------------------------------------
# VALIDATION PREDICTION
# ------------------------------------------------------------

y_val_pred_no_fr = best_etr_no_fr.predict(
    X_val
)

# ------------------------------------------------------------
# TEST PREDICTION
# ------------------------------------------------------------

y_test_pred_no_fr = best_etr_no_fr.predict(
    X_test
)

# ------------------------------------------------------------
# CALCULATE METRICS
# ------------------------------------------------------------

val_metrics_df_no_fr = metrics_table(
    y_val,
    y_val_pred_no_fr,
    split_name="Validation (15%)"
)

test_metrics_df_no_fr = metrics_table(
    y_test,
    y_test_pred_no_fr,
    split_name="Test (15%)"
)

# ------------------------------------------------------------
# DISPLAY RESULTS
# ------------------------------------------------------------

pd.set_option(
    "display.float_format",
    lambda x: f"{x:.6f}"
)

print("\n======================================")
print("ETR WITHOUT Fr - VALIDATION METRICS")
print("======================================")

display(
    val_metrics_df_no_fr
)

print("\n======================================")
print("ETR WITHOUT Fr - TEST METRICS")
print("======================================")

display(
    test_metrics_df_no_fr
)

# ------------------------------------------------------------
# SAVE METRICS
# ------------------------------------------------------------

val_metrics_df_no_fr.to_csv(
    OUTPUT_DIR / "ETR_without_Fr_Validation_Metrics.csv"
)

test_metrics_df_no_fr.to_csv(
    OUTPUT_DIR / "ETR_without_Fr_Test_Metrics.csv"
)

# Combined metrics
val_export = val_metrics_df_no_fr.copy()
val_export.insert(0, "Split", "Validation")

test_export = test_metrics_df_no_fr.copy()
test_export.insert(0, "Split", "Test")

combined_metrics = pd.concat(
    [val_export, test_export]
)

combined_metrics.to_csv(
    OUTPUT_DIR / "ETR_without_Fr_All_Metrics.csv"
)

print("\nEvaluation metrics saved successfully.")


# In[7]:


# ============================================================
# CELL 7: ACTUAL VS PREDICTED PLOTS
# ============================================================

# ------------------------------------------------------------
# EXTRACT ACTUAL AND PREDICTED VALUES
# ------------------------------------------------------------

y_test_np = y_test.to_numpy()

y_true_gain = y_test_np[:, 0]
y_true_bw = y_test_np[:, 1]

y_pred_gain = y_test_pred_no_fr[:, 0]
y_pred_bw = y_test_pred_no_fr[:, 1]


# ------------------------------------------------------------
# PLOTTING FUNCTION
# ------------------------------------------------------------

def actual_vs_pred_plot(
    y_true,
    y_pred,
    title,
    filename,
    dpi=600
):

    y_true = np.asarray(
        y_true,
        dtype=float
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float
    )

    plt.figure(
        figsize=(7, 7)
    )

    plt.scatter(
        y_true,
        y_pred,
        alpha=0.7
    )

    mn = float(
        min(
            y_true.min(),
            y_pred.min()
        )
    )

    mx = float(
        max(
            y_true.max(),
            y_pred.max()
        )
    )

    plt.plot(
        [mn, mx],
        [mn, mx],
        linewidth=2
    )

    plt.title(title)

    plt.xlabel("Actual")

    plt.ylabel("Predicted")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=dpi,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()


# ------------------------------------------------------------
# GAIN
# ------------------------------------------------------------

actual_vs_pred_plot(
    y_true_gain,
    y_pred_gain,
    "Actual vs Predicted Gain - ETR Without Fr",
    "Actual_vs_Predicted_Gain_ETR_No_Fr.png"
)


# ------------------------------------------------------------
# BANDWIDTH
# ------------------------------------------------------------

actual_vs_pred_plot(
    y_true_bw,
    y_pred_bw,
    "Actual vs Predicted Bandwidth - ETR Without Fr",
    "Actual_vs_Predicted_Bandwidth_ETR_No_Fr.png"
)

print("\nActual vs Predicted plots saved.")


# In[8]:


# ============================================================
# CELL 8: OPTUNA VISUALIZATION
# ============================================================

from optuna.visualization.matplotlib import (
    plot_optimization_history,
    plot_param_importances,
    plot_slice
)

# ------------------------------------------------------------
# 1. OPTIMIZATION HISTORY
# ------------------------------------------------------------

plot_optimization_history(
    study_no_fr
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "ETR_No_Fr_Optimization_History.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()

plt.close("all")


# ------------------------------------------------------------
# 2. HYPERPARAMETER IMPORTANCE
# ------------------------------------------------------------

plot_param_importances(
    study_no_fr
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "ETR_No_Fr_Hyperparameter_Importance.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()

plt.close("all")


# ------------------------------------------------------------
# 3. SLICE PLOTS
# ------------------------------------------------------------

plot_slice(
    study_no_fr
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "ETR_No_Fr_Slice_Plots.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()

plt.close("all")


print("\nAll Optuna plots saved successfully.")


# In[9]:


# ============================================================
# CELL 9: FEATURE IMPORTANCE
# ============================================================

# Extract feature importance
importance_values = (
    best_etr_no_fr.feature_importances_
)

importance_df = pd.DataFrame({

    "Feature": X.columns,

    "Importance": importance_values

})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance - ETR Without Fr")

display(
    importance_df
)

# ------------------------------------------------------------
# PLOT FEATURE IMPORTANCE
# ------------------------------------------------------------

plt.figure(
    figsize=(8, 5)
)

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Feature Importance")

plt.ylabel("Input Features")

plt.title(
    "Feature Importance - ETR Without Fr"
)

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "ETR_No_Fr_Feature_Importance.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()

plt.close()

# Save CSV
importance_df.to_csv(
    OUTPUT_DIR / "ETR_No_Fr_Feature_Importance.csv",
    index=False
)

print("\nFeature importance saved.")


# In[10]:


# ============================================================
# CELL 10: SAVE TEST PREDICTIONS
# ============================================================

test_predictions_df = pd.DataFrame({

    "Actual_Gain": y_test["Gain"].values,

    "Predicted_Gain": y_test_pred_no_fr[:, 0],

    "Actual_Bandwidth": y_test["Bandwidth"].values,

    "Predicted_Bandwidth": y_test_pred_no_fr[:, 1]

}, index=y_test.index)

test_predictions_df.index.name = "Original_Row_Index"

print("\nTest predictions:")

display(
    test_predictions_df.head(10)
)

# Save complete predictions
test_predictions_df.to_csv(
    OUTPUT_DIR / "ETR_No_Fr_Test_Predictions.csv"
)

print("\nTest predictions saved.")


# In[ ]:




