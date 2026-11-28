#!/usr/bin/env python
# coding: utf-8

# In[6]:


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


# In[7]:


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


# In[8]:


# ===============================
# TRAIN SIMPLE RANDOM FOREST
# ===============================
from sklearn.ensemble import RandomForestRegressor

SEED = 42

rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=SEED,
    n_jobs=1
)

rf_model.fit(X_train, y_train)

# ===============================
# PREDICTION (TEST SET)
# ===============================
y_pred = rf_model.predict(X_test)
y_test_np = y_test.to_numpy()

# Split targets
y_test_gain = y_test_np[:, 0]
y_test_bw   = y_test_np[:, 1]
y_pred_gain = y_pred[:, 0]
y_pred_bw   = y_pred[:, 1]

# ===============================
# METRICS
# ===============================
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def mape(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), eps)
    return np.mean(np.abs((y_true - y_pred) / denom)) * 100

def print_metrics(y_true, y_pred, name):
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape_v = mape(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)

    print(f"\n{name}")
    print(f"MAE  : {mae:.6f}")
    print(f"MSE  : {mse:.6f}")
    print(f"RMSE : {rmse:.6f}")
    print(f"MAPE : {mape_v:.6f}%")
    print(f"R2   : {r2:.6f}")

# Per-target metrics
print_metrics(y_test_gain, y_pred_gain, "Gain")
print_metrics(y_test_bw,   y_pred_bw,   "Bandwidth")

# Overall metrics
mae_all  = mean_absolute_error(y_test_np, y_pred)
mse_all  = mean_squared_error(y_test_np, y_pred)
rmse_all = np.sqrt(mse_all)
r2_all   = r2_score(y_test_np, y_pred, multioutput="uniform_average")
mape_all = (mape(y_test_gain, y_pred_gain) + mape(y_test_bw, y_pred_bw)) / 2

print("\nOverall (both targets)")
print(f"MAE  : {mae_all:.6f}")
print(f"MSE  : {mse_all:.6f}")
print(f"RMSE : {rmse_all:.6f}")
print(f"MAPE : {mape_all:.6f}%")
print(f"R2   : {r2_all:.6f}")

# ===============================
# ACTUAL vs PREDICTED PLOTS (HIGH-RES PNG)
# ===============================
import matplotlib.pyplot as plt

def actual_vs_pred(y_true, y_pred, title, filename):
    plt.figure(figsize=(7, 7))
    plt.scatter(y_true, y_pred, alpha=0.7)
    min_v = min(y_true.min(), y_pred.min())
    max_v = max(y_true.max(), y_pred.max())
    plt.plot([min_v, max_v], [min_v, max_v], linewidth=2)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=600, bbox_inches="tight")
    plt.close()

actual_vs_pred(
    y_test_gain, y_pred_gain,
    "Actual vs Predicted (Gain) – Random Forest",
    "Actual_vs_Predicted_Gain_RF.png"
)

actual_vs_pred(
    y_test_bw, y_pred_bw,
    "Actual vs Predicted (Bandwidth) – Random Forest",
    "Actual_vs_Predicted_Bandwidth_RF.png"
)

#Random forest with optuna#

# In[9]:


# ===============================
# OPTUNA (maximize combined R2 on VALIDATION) + FINAL METRICS (VAL & TEST)
# ===============================
import optuna
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error
)

SEED = 42

# ---- helpers ----
def mape(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)

def metrics_dict_1d(y_true_1d, y_pred_1d):
    mae = mean_absolute_error(y_true_1d, y_pred_1d)
    mse = mean_squared_error(y_true_1d, y_pred_1d)
    rmse = float(np.sqrt(mse))
    mape_v = mape(y_true_1d, y_pred_1d)
    r2 = r2_score(y_true_1d, y_pred_1d)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "MAPE(%)": mape_v, "R2": r2}

def metrics_tables(y_true_df, y_pred_np, split_name=""):
    # y_true_df: DataFrame with columns [Gain, Bandwidth]
    y_true_np = y_true_df.to_numpy()
    gain_true, bw_true = y_true_np[:, 0], y_true_np[:, 1]
    gain_pred, bw_pred = y_pred_np[:, 0], y_pred_np[:, 1]

    gain_m = metrics_dict_1d(gain_true, gain_pred)
    bw_m   = metrics_dict_1d(bw_true,   bw_pred)

    # combined R2 (same definition used in Optuna objective)
    combined_r2 = r2_score(y_true_np, y_pred_np, multioutput="uniform_average")

    # combined error metrics (average across the two targets)
    # note: sklearn MAE/MSE with 2D returns uniform-average by default
    mae_all = mean_absolute_error(y_true_np, y_pred_np)
    mse_all = mean_squared_error(y_true_np, y_pred_np)
    rmse_all = float(np.sqrt(mse_all))
    mape_all = (gain_m["MAPE(%)"] + bw_m["MAPE(%)"]) / 2

    overall = {"MAE": mae_all, "MSE": mse_all, "RMSE": rmse_all, "MAPE(%)": mape_all, "R2": combined_r2}

    df_metrics = pd.DataFrame([gain_m, bw_m, overall], index=["Gain", "Bandwidth", "Overall(avg)"])
    df_metrics.index.name = f"{split_name} Metrics"
    return df_metrics, combined_r2

# ---- Optuna objective: maximize combined R2 on validation set ----
def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 3000, step=100),
        "max_depth": trial.suggest_int("max_depth", 5, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
        "random_state": SEED,
        "n_jobs": 1
    }

    model = RandomForestRegressor(**params)
    model.fit(X_train, y_train)

    y_val_pred = model.predict(X_val)

    # combined R2 across Gain & Bandwidth (average)
    return r2_score(y_val, y_val_pred, multioutput="uniform_average")

sampler = optuna.samplers.TPESampler(seed=SEED)
study = optuna.create_study(direction="maximize", sampler=sampler)
study.optimize(objective, n_trials=150, show_progress_bar=True)

print("\nBest combined Validation R2:", study.best_value)
print("Best Parameters:\n", study.best_params)

# ---- Train best model and evaluate ----
best_rf = RandomForestRegressor(**study.best_params, random_state=SEED, n_jobs=1)
best_rf.fit(X_train, y_train)

y_val_pred  = best_rf.predict(X_val)
y_test_pred = best_rf.predict(X_test)

# ---- Show R2 (combined + each target) ----
val_metrics_df,  val_r2_comb  = metrics_tables(y_val,  y_val_pred,  split_name="Validation (15%)")
test_metrics_df, test_r2_comb = metrics_tables(y_test, y_test_pred, split_name="Test (15%)")

pd.set_option("display.float_format", lambda v: f"{v:.6f}")

print("\nR2 breakdown (Validation):")
print(f"Combined R2 (avg Gain & Bandwidth): {val_r2_comb:.6f}")
print(f"Gain R2: {val_metrics_df.loc['Gain','R2']:.6f}")
print(f"Bandwidth R2: {val_metrics_df.loc['Bandwidth','R2']:.6f}")

print("\nR2 breakdown (Test):")
print(f"Combined R2 (avg Gain & Bandwidth): {test_r2_comb:.6f}")
print(f"Gain R2: {test_metrics_df.loc['Gain','R2']:.6f}")
print(f"Bandwidth R2: {test_metrics_df.loc['Bandwidth','R2']:.6f}")

# ---- Final metric tables (separate + overall) ----
print("\nValidation metrics (separate + overall):")
print(val_metrics_df)

print("\nTest metrics (separate + overall):")
print(test_metrics_df)


# In[12]:


# ===== Save Optuna plots as high-resolution PNG =====
import matplotlib.pyplot as plt
from optuna.visualization.matplotlib import (
    plot_optimization_history,
    plot_param_importances,
    plot_slice
)

# 1) Optimization history plot
plot_optimization_history(study)
plt.tight_layout()
plt.savefig("optuna_optimization_history.png", dpi=600, bbox_inches="tight")
plt.close()

# 2) Hyperparameter importance plot
plot_param_importances(study)
plt.tight_layout()
plt.savefig("optuna_hyperparameter_importance.png", dpi=600, bbox_inches="tight")
plt.close()

# 3) Slice plots
plot_slice(study)
plt.tight_layout()
plt.savefig("optuna_slice_plots.png", dpi=600, bbox_inches="tight")
plt.close()



# In[ ]:




