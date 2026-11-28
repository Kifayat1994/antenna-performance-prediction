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


# In[5]:


# ===============================
# SIMPLE HISTGRADIENT REGRESSOR (MULTI-OUTPUT) + METRICS + HI-RES PNG PLOTS
# (Assumes X_train, y_train, X_val, y_val, X_test, y_test already exist)
# ===============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42

# -------------------------------
# Train simple HistGradient model (multi-output wrapper)
# -------------------------------
hgb = MultiOutputRegressor(
    HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.1,
        max_depth=6,
        random_state=SEED
    )
)

hgb.fit(X_train, y_train)

# -------------------------------
# Predict (Test)
# -------------------------------
y_pred = hgb.predict(X_test)
y_test_np = y_test.to_numpy()

y_test_gain = y_test_np[:, 0]
y_test_bw   = y_test_np[:, 1]
y_pred_gain = y_pred[:, 0]
y_pred_bw   = y_pred[:, 1]

# -------------------------------
# Metrics helpers
# -------------------------------
def mape(y_true, y_hat, eps=1e-9):
    y_true = np.asarray(y_true, dtype=float)
    y_hat  = np.asarray(y_hat, dtype=float)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_hat) / denom)) * 100)

def metrics_1d(y_true, y_hat):
    mae  = mean_absolute_error(y_true, y_hat)
    mse  = mean_squared_error(y_true, y_hat)
    rmse = float(np.sqrt(mse))
    mape_v = mape(y_true, y_hat)
    r2   = r2_score(y_true, y_hat)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "MAPE(%)": mape_v, "R2": r2}

# Per-target
gain_metrics = metrics_1d(y_test_gain, y_pred_gain)
bw_metrics   = metrics_1d(y_test_bw,   y_pred_bw)

# Overall (average across outputs)
mae_all  = mean_absolute_error(y_test_np, y_pred)
mse_all  = mean_squared_error(y_test_np, y_pred)
rmse_all = float(np.sqrt(mse_all))
r2_all   = r2_score(y_test_np, y_pred, multioutput="uniform_average")
mape_all = (gain_metrics["MAPE(%)"] + bw_metrics["MAPE(%)"]) / 2

overall_metrics = {"MAE": mae_all, "MSE": mse_all, "RMSE": rmse_all, "MAPE(%)": mape_all, "R2": r2_all}

results = pd.DataFrame([gain_metrics, bw_metrics, overall_metrics],
                       index=["Gain", "Bandwidth", "Overall(avg)"])

pd.set_option("display.float_format", lambda v: f"{v:.6f}")
print("\nHistGradientBoostingRegressor (Baseline) - Test Metrics")
print(results)

# -------------------------------
# Actual vs Predicted plots (HI-RES PNG)
# -------------------------------
def actual_vs_pred_plot(y_true, y_hat, title, filename, dpi=600):
    y_true = np.asarray(y_true, dtype=float)
    y_hat  = np.asarray(y_hat, dtype=float)

    plt.figure(figsize=(7, 7))
    plt.scatter(y_true, y_hat, alpha=0.7)

    mn = float(min(y_true.min(), y_hat.min()))
    mx = float(max(y_true.max(), y_hat.max()))
    plt.plot([mn, mx], [mn, mx], linewidth=2)

    plt.title(title)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.tight_layout()
    plt.savefig(filename, dpi=dpi, bbox_inches="tight")
    plt.close()

# Actual vs Predicted – Gain
actual_vs_pred_plot(
    y_test_gain, y_pred_gain,
    "Actual vs Predicted (Gain) – HistGradientBoosting",
    "Actual_vs_Predicted_Gain_HGB.png",
    dpi=600
)

# Actual vs Predicted – Bandwidth
actual_vs_pred_plot(
    y_test_bw, y_pred_bw,
    "Actual vs Predicted (Bandwidth) – HistGradientBoosting",
    "Actual_vs_Predicted_Bandwidth_HGB.png",
    dpi=600
)



# In[6]:


# ===============================
# OPTUNA: HistGradientBoostingRegressor (Multi-output) optimization (150 trials)
# Objective: maximize combined R2 on VALIDATION set
# ===============================
import optuna
import numpy as np

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score, mean_squared_error

SEED = 42

def objective(trial):
    # Hyperparameters to tune
    params = {
        "max_iter": trial.suggest_int("max_iter", 100, 1500, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 15),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 50),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10.0, log=True),
        "max_bins": trial.suggest_int("max_bins", 64, 255),
        "random_state": SEED,
    }

    base = HistGradientBoostingRegressor(**params)
    model = MultiOutputRegressor(base)  # multi-target (Gain, Bandwidth)

    model.fit(X_train, y_train)
    y_val_pred = model.predict(X_val)

    # Combined R2 across Gain & Bandwidth (average)
    r2 = r2_score(y_val, y_val_pred, multioutput="uniform_average")
    return float(r2)

sampler = optuna.samplers.TPESampler(seed=SEED)
study_hgb = optuna.create_study(direction="maximize", sampler=sampler)
study_hgb.optimize(objective, n_trials=150, show_progress_bar=True)

print("\nBest combined Validation R2:", study_hgb.best_value)
print("Best parameters:\n", study_hgb.best_params)

# ===============================
# Train best model and evaluate on Test
# ===============================
best_base = HistGradientBoostingRegressor(**study_hgb.best_params, random_state=SEED)
best_hgb = MultiOutputRegressor(best_base)

best_hgb.fit(X_train, y_train)
y_test_pred = best_hgb.predict(X_test)

test_r2 = r2_score(y_test, y_test_pred, multioutput="uniform_average")
print("\nTest combined R2 (avg Gain & Bandwidth):", float(test_r2))


# In[7]:


# ===============================
# PERFORMANCE METRICS (TEST SET)
# ===============================
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Convert to numpy
y_test_np = y_test.to_numpy()

# Split targets
y_test_gain = y_test_np[:, 0]
y_test_bw   = y_test_np[:, 1]

y_pred_gain = y_test_pred[:, 0]
y_pred_bw   = y_test_pred[:, 1]

# -------------------------------
# MAPE helper
# -------------------------------
def mape(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), eps)
    return np.mean(np.abs((y_true - y_pred) / denom)) * 100

# -------------------------------
# Metrics for single target
# -------------------------------
def metrics_1d(y_true, y_pred):
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    return {
        "MAE":  mean_absolute_error(y_true, y_pred),
        "MSE":  mse,
        "RMSE": rmse,
        "MAPE(%)": mape(y_true, y_pred),
        "R2":   r2_score(y_true, y_pred)
    }

# Per-target metrics
gain_metrics = metrics_1d(y_test_gain, y_pred_gain)
bw_metrics   = metrics_1d(y_test_bw,   y_pred_bw)

# -------------------------------
# Overall (average across targets)
# -------------------------------
overall_metrics = {
    "MAE":  mean_absolute_error(y_test_np, y_test_pred),
    "MSE":  mean_squared_error(y_test_np, y_test_pred),
    "RMSE": np.sqrt(mean_squared_error(y_test_np, y_test_pred)),
    "MAPE(%)": (gain_metrics["MAPE(%)"] + bw_metrics["MAPE(%)"]) / 2,
    "R2":   r2_score(y_test_np, y_test_pred, multioutput="uniform_average")
}

# -------------------------------
# Results table
# -------------------------------
results = pd.DataFrame(
    [gain_metrics, bw_metrics, overall_metrics],
    index=["Gain", "Bandwidth", "Overall (avg)"]
)

pd.set_option("display.float_format", lambda v: f"{v:.6f}")

print("\nOptuna-Tuned HistGradientBoosting – Test Performance Metrics")
print(results)


# In[8]:


# ===============================
# OPTUNA PLOTS (save as high-res PNG) for HistGradient study: study_hgb
# ===============================
import matplotlib.pyplot as plt
from optuna.visualization.matplotlib import (
    plot_optimization_history,
    plot_param_importances,
    plot_slice
)

# 1) Optimization history
plot_optimization_history(study_hgb)
plt.tight_layout()
plt.savefig("HGB_optuna_optimization_history.png", dpi=600, bbox_inches="tight")
plt.close()

# 2) Hyperparameter importance
plot_param_importances(study_hgb)
plt.tight_layout()
plt.savefig("HGB_optuna_hyperparameter_importance.png", dpi=600, bbox_inches="tight")
plt.close()

# 3) Slice plots
plot_slice(study_hgb)
plt.tight_layout()
plt.savefig("HGB_optuna_slice_plots.png", dpi=600, bbox_inches="tight")
plt.close()

print("Saved:")
print("1) HGB_optuna_optimization_history.png")
print("2) HGB_optuna_hyperparameter_importance.png")
print("3) HGB_optuna_slice_plots.png")


# In[9]:


# ===============================
# ACTUAL vs PREDICTED PLOTS (HI-RES PNG) - for Optuna-tuned HGB
# Assumes: y_test (DataFrame), y_test_pred (numpy array) already exist
# ===============================
import numpy as np
import matplotlib.pyplot as plt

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

# Gain plot
actual_vs_pred_plot(
    y_true_gain, y_pred_gain,
    "Actual vs Predicted (Gain) – Optuna-tuned HGB",
    "Actual_vs_Predicted_Gain_HGB_Optuna.png",
    dpi=600
)

# Bandwidth plot
actual_vs_pred_plot(
    y_true_bw, y_pred_bw,
    "Actual vs Predicted (Bandwidth) – Optuna-tuned HGB",
    "Actual_vs_Predicted_Bandwidth_HGB_Optuna.png",
    dpi=600
)

print("Saved:")
print("1) Actual_vs_Predicted_Gain_HGB_Optuna.png")
print("2) Actual_vs_Predicted_Bandwidth_HGB_Optuna.png")


# In[ ]:




