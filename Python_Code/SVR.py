#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from xgboost import XGBRegressor
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb
from xgboost import plot_importance, plot_tree
from sklearn.inspection import PartialDependenceDisplay
import catboost
from catboost import CatBoostRegressor
from itertools import groupby
from pandas import DataFrame, concat
from scipy.stats import linregress
import optuna
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
import shap

import warnings
warnings.filterwarnings("ignore")


# In[2]:


import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ===============================
# FIX ALL RANDOMNESS (IMPORTANT)
# ===============================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv(r'D:\gainbandwith\Rdata.csv')

X = df[['LP', 'WP', 'T', 'Fr(GHz)']]
y = df[['Gain', 'Bandwidth']]

# ===============================
# DATA SPLITTING (REPRODUCIBLE)
# ===============================
# Step 1: Train (70%) + Temp (30%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=SEED
)

# Step 2: Validation (15%) + Test (15%)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=SEED
)


# In[3]:


# ===============================
# SIMPLE SVR (NO OPTUNA) + METRICS + HI-RES ACTUAL vs PREDICTED PNG
# (Assumes X_train, y_train, X_val, y_val, X_test, y_test already exist)
# ===============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------------
# Model: Standardize + SVR (multi-output wrapper)
# -------------------------------
svr_model = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("svr", MultiOutputRegressor(
        SVR(
            kernel="rbf",
            C=10.0,
            epsilon=0.1,
            gamma="scale"
        )
    ))
])

svr_model.fit(X_train, y_train)

# -------------------------------
# Predict (Test)
# -------------------------------
y_test_pred = svr_model.predict(X_test)
y_test_np = y_test.to_numpy()

y_true_gain = y_test_np[:, 0]
y_true_bw   = y_test_np[:, 1]
y_pred_gain = y_test_pred[:, 0]
y_pred_bw   = y_test_pred[:, 1]

# -------------------------------
# Metrics helpers
# -------------------------------
def mape(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)

def metrics_1d(y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE(%)": mape(y_true, y_pred),
        "R2": r2_score(y_true, y_pred)
    }

# Per-target metrics
gain_metrics = metrics_1d(y_true_gain, y_pred_gain)
bw_metrics   = metrics_1d(y_true_bw,   y_pred_bw)

# Overall (average across targets)
overall_metrics = {
    "MAE": mean_absolute_error(y_test_np, y_test_pred),
    "MSE": mean_squared_error(y_test_np, y_test_pred),
    "RMSE": float(np.sqrt(mean_squared_error(y_test_np, y_test_pred))),
    "MAPE(%)": (gain_metrics["MAPE(%)"] + bw_metrics["MAPE(%)"]) / 2,
    "R2": r2_score(y_test_np, y_test_pred, multioutput="uniform_average"),
}

results = pd.DataFrame([gain_metrics, bw_metrics, overall_metrics],
                       index=["Gain", "Bandwidth", "Overall(avg)"])

pd.set_option("display.float_format", lambda v: f"{v:.6f}")
print("\nSVR (Baseline) - Test Metrics")
print(results)

# -------------------------------
# Actual vs Predicted plots (HI-RES PNG)
# -------------------------------
def actual_vs_pred_plot(y_true, y_pred, title, filename, dpi=600):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    plt.figure(figsize=(7, 7))
    plt.scatter(y_true, y_pred, alpha=0.7)

    mn = float(min(y_true.min(), y_pred.min()))
    mx = float(max(y_true.max(), y_pred.max()))
    plt.plot([mn, mx], [mn, mx], linewidth=2)

    plt.title(title)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.tight_layout()
    plt.savefig(filename, dpi=dpi, bbox_inches="tight")
    plt.close()

actual_vs_pred_plot(
    y_true_gain, y_pred_gain,
    "Actual vs Predicted (Gain) – SVR",
    "Actual_vs_Predicted_Gain_SVR.png",
    dpi=600
)

actual_vs_pred_plot(
    y_true_bw, y_pred_bw,
    "Actual vs Predicted (Bandwidth) – SVR",
    "Actual_vs_Predicted_Bandwidth_SVR.png",
    dpi=600
)

print("\nSaved plots:")
print("1) Actual_vs_Predicted_Gain_SVR.png")
print("2) Actual_vs_Predicted_Bandwidth_SVR.png")


# In[4]:


# ===============================
# OPTUNA: SVR (Multi-output) optimization (150 trials)
# Objective: maximize combined R2 on VALIDATION set (Gain & Bandwidth average)
# After tuning: train best model, evaluate VAL + TEST with full metrics
# ===============================
import optuna
import numpy as np
import pandas as pd

from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42

# ---- helpers ----
def mape(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)

def metrics_1d(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE(%)": mape(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }

def metrics_table(y_true_df, y_pred_np, split_name=""):
    y_true_np = y_true_df.to_numpy()
    gain_true, bw_true = y_true_np[:, 0], y_true_np[:, 1]
    gain_pred, bw_pred = y_pred_np[:, 0], y_pred_np[:, 1]

    gain_m = metrics_1d(gain_true, gain_pred)
    bw_m   = metrics_1d(bw_true,   bw_pred)

    overall = {
        "MAE": mean_absolute_error(y_true_np, y_pred_np),
        "MSE": mean_squared_error(y_true_np, y_pred_np),
        "RMSE": float(np.sqrt(mean_squared_error(y_true_np, y_pred_np))),
        "MAPE(%)": (gain_m["MAPE(%)"] + bw_m["MAPE(%)"]) / 2,
        "R2": r2_score(y_true_np, y_pred_np, multioutput="uniform_average"),
    }

    df_m = pd.DataFrame([gain_m, bw_m, overall], index=["Gain", "Bandwidth", "Overall(avg)"])
    df_m.index.name = f"{split_name} Metrics"
    return df_m

# ---- objective: maximize combined R2 on validation ----
def objective(trial):
    # log-scale for C is important
    C = trial.suggest_float("C", 1e-2, 1e3, log=True)
    epsilon = trial.suggest_float("epsilon", 1e-3, 1.0, log=True)
    kernel = trial.suggest_categorical("kernel", ["rbf", "poly", "sigmoid"])
    gamma = trial.suggest_float("gamma", 1e-4, 1.0, log=True)

    # Only used for poly kernel
    degree = trial.suggest_int("degree", 2, 5) if kernel == "poly" else 3
    coef0  = trial.suggest_float("coef0", 0.0, 2.0) if kernel in ["poly", "sigmoid"] else 0.0

    model = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("svr", MultiOutputRegressor(
            SVR(
                kernel=kernel,
                C=C,
                epsilon=epsilon,
                gamma=gamma,
                degree=degree,
                coef0=coef0
            )
        ))
    ])

    model.fit(X_train, y_train)
    y_val_pred = model.predict(X_val)

    return float(r2_score(y_val, y_val_pred, multioutput="uniform_average"))

sampler = optuna.samplers.TPESampler(seed=SEED)
study_svr = optuna.create_study(direction="maximize", sampler=sampler)
study_svr.optimize(objective, n_trials=150, show_progress_bar=True)

print("\nBest combined Validation R2:", study_svr.best_value)
print("Best params:\n", study_svr.best_params)

# ---- train best model ----
bp = study_svr.best_params
best_svr = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("svr", MultiOutputRegressor(
        SVR(
            kernel=bp["kernel"],
            C=bp["C"],
            epsilon=bp["epsilon"],
            gamma=bp["gamma"],
            degree=bp.get("degree", 3),
            coef0=bp.get("coef0", 0.0)
        )
    ))
])

best_svr.fit(X_train, y_train)

# ---- predict ----
y_val_pred  = best_svr.predict(X_val)
y_test_pred = best_svr.predict(X_test)

# ---- metrics tables ----
pd.set_option("display.float_format", lambda v: f"{v:.6f}")

val_metrics_df  = metrics_table(y_val,  y_val_pred,  split_name="Validation (15%)")
test_metrics_df = metrics_table(y_test, y_test_pred, split_name="Test (15%)")

print("\nSVR (Optuna-tuned) - Validation Metrics")
print(val_metrics_df)

print("\nSVR (Optuna-tuned) - Test Metrics")
print(test_metrics_df)


# In[5]:


# ===============================
# NEXT CELL: Optuna plots + Actual vs Predicted plots (HI-RES PNG)
# ===============================
import numpy as np
import matplotlib.pyplot as plt
from optuna.visualization.matplotlib import (
    plot_optimization_history,
    plot_param_importances,
    plot_slice
)

# ---- Optuna plots (save high-res) ----
plot_optimization_history(study_svr)
plt.tight_layout()
plt.savefig("SVR_optuna_optimization_history.png", dpi=600, bbox_inches="tight")
plt.close()

plot_param_importances(study_svr)
plt.tight_layout()
plt.savefig("SVR_optuna_hyperparameter_importance.png", dpi=600, bbox_inches="tight")
plt.close()

plot_slice(study_svr)
plt.tight_layout()
plt.savefig("SVR_optuna_slice_plots.png", dpi=600, bbox_inches="tight")
plt.close()

print("Saved Optuna plots:")
print("1) SVR_optuna_optimization_history.png")
print("2) SVR_optuna_hyperparameter_importance.png")
print("3) SVR_optuna_slice_plots.png")

# ---- Actual vs Predicted (HI-RES PNG) ----
y_test_np = y_test.to_numpy()
y_true_gain = y_test_np[:, 0]
y_true_bw   = y_test_np[:, 1]
y_pred_gain = y_test_pred[:, 0]
y_pred_bw   = y_test_pred[:, 1]

def actual_vs_pred_plot(y_true, y_pred, title, filename, dpi=600):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    plt.figure(figsize=(7, 7))
    plt.scatter(y_true, y_pred, alpha=0.7)

    mn = float(min(y_true.min(), y_pred.min()))
    mx = float(max(y_true.max(), y_pred.max()))
    plt.plot([mn, mx], [mn, mx], linewidth=2)

    plt.title(title)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.tight_layout()
    plt.savefig(filename, dpi=dpi, bbox_inches="tight")
    plt.close()

actual_vs_pred_plot(
    y_true_gain, y_pred_gain,
    "Actual vs Predicted (Gain) – Optuna-tuned SVR",
    "Actual_vs_Predicted_Gain_SVR_Optuna.png",
    dpi=600
)

actual_vs_pred_plot(
    y_true_bw, y_pred_bw,
    "Actual vs Predicted (Bandwidth) – Optuna-tuned SVR",
    "Actual_vs_Predicted_Bandwidth_SVR_Optuna.png",
    dpi=600
)

print("\nSaved Actual vs Predicted plots:")
print("1) Actual_vs_Predicted_Gain_SVR_Optuna.png")
print("2) Actual_vs_Predicted_Bandwidth_SVR_Optuna.png")


# In[ ]:




