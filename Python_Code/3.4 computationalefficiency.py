#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ============================================================
# COMPUTATIONAL-EFFICIENCY ANALYSIS ONLY
# Seven ML models vs. CST simulation
#
# Measures:
# 1. One-time model fitting time (not total development cost)
# 2. Repeated inference timing: 30 runs per model
# 3. Latency per independent CST configuration
# 4. Conditional speed-up relative to CST simulation time
# 5. Hardware/software environment
#
# Both Gain and Bandwidth are predicted in one call.
# ============================================================

import os
import sys
import time
import platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn import __version__ as sklearn_version
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputRegressor

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)

from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.linear_model import BayesianRidge
from xgboost import XGBRegressor
import xgboost as xgb


# ============================================================
# 1. SETTINGS
# ============================================================

SEED = 42
N_REPEATS = 30

DATA_FILE = r"D:\gainbandwith\Rdata.csv"
CST_FILE = r"D:\gainbandwith\cstvalid.csv"

OUTPUT_FOLDER = Path(
    r"D:\gainbandwith\Computational_Efficiency"
)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


# Reference CST runtime supplied for this study.
# Replace these values if actual recorded CST runtimes
# are available. These are reference estimates, not
# measurements made by this Python script.

CST_MIN_SECONDS = 6 * 60
CST_MAX_SECONDS = 8 * 60


# ============================================================
# 2. LOAD ORIGINAL DATASET AND CST CONFIGURATIONS
# ============================================================

def find_column(data, candidates):

    lookup = {
        str(col).strip().lower(): col
        for col in data.columns
    }

    for candidate in candidates:
        key = candidate.strip().lower()

        if key in lookup:
            return lookup[key]

    raise ValueError(
        f"Could not find {candidates}. "
        f"Available columns: {data.columns.tolist()}"
    )


df = pd.read_csv(DATA_FILE)
cst = pd.read_csv(CST_FILE)

# Original 349-configuration dataset
X = pd.DataFrame({
    "LP": df[find_column(df, ["LP", "lp"])],
    "WP": df[find_column(df, ["WP", "wp"])],
    "T": df[find_column(df, ["T", "t"])],
    "Fr(GHz)": df[
        find_column(
            df,
            ["Fr(GHz)", "Fr", "Frequency", "f"]
        )
    ]
})

y = pd.DataFrame({
    "Gain": df[find_column(df, ["Gain"])],
    "Bandwidth": df[
        find_column(df, ["Bandwidth", "BW"])
    ]
})

# Independent CST configurations: exactly the same
# feature order used by the training dataset.
X_cst = pd.DataFrame({
    "LP": cst[find_column(cst, ["LP", "lp"])],
    "WP": cst[find_column(cst, ["WP", "wp"])],
    "T": cst[find_column(cst, ["T", "t"])],
    "Fr(GHz)": cst[
        find_column(
            cst,
            ["Fr(GHz)", "Fr", "Frequency", "f"]
        )
    ]
})

X = X.astype(float)
y = y.astype(float)
X_cst = X_cst.astype(float)

if X.isna().any().any() or y.isna().any().any():
    raise ValueError("Missing values found in training data.")

if X_cst.isna().any().any():
    raise ValueError("Missing values found in CST input data.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Non-finite values found in training features.")

if not np.isfinite(X_cst.to_numpy()).all():
    raise ValueError("Non-finite values found in CST features.")

print("Original training configurations:", len(X))
print("Independent CST configurations:", len(X_cst))
print("Outputs predicted per configuration: Gain + Bandwidth")
print("Inference repetitions per model:", N_REPEATS)


# ============================================================
# 3. DEFINE THE SEVEN OPTIMIZED MODELS
# Use the hyperparameters supplied in your existing code.
# ============================================================

models = {

    "RFR": RandomForestRegressor(
        n_estimators=600,
        max_depth=23,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        bootstrap=True,
        random_state=SEED
    ),

    "HGBR": MultiOutputRegressor(
        HistGradientBoostingRegressor(
            max_iter=750,
            learning_rate=0.068,
            max_depth=7,
            min_samples_leaf=5,
            l2_regularization=6.976,
            max_bins=252,
            random_state=SEED
        )
    ),

    "ETR": ExtraTreesRegressor(
        n_estimators=2100,
        max_depth=44,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        bootstrap=False,
        random_state=SEED,
        n_jobs=-1
    ),

    "XGBR": XGBRegressor(
        n_estimators=1100,
        learning_rate=0.297,
        max_depth=5,
        min_child_weight=3.041,
        subsample=0.722,
        colsample_bytree=0.849,
        gamma=0.000366,
        reg_alpha=5.86e-7,
        reg_lambda=6.329e-6,
        random_state=SEED
    ),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsRegressor(
            n_neighbors=2,
            weights="distance",
            p=2,
            leaf_size=19,
            algorithm="auto"
        ))
    ]),

    "SVR": Pipeline([
        ("scaler", StandardScaler()),
        ("model", MultiOutputRegressor(
            SVR(
                C=6.242,
                epsilon=0.008,
                kernel="rbf",
                gamma=0.992
            )
        ))
    ]),

    "BRR": MultiOutputRegressor(
        Pipeline([
            ("scaler", StandardScaler()),
            ("model", BayesianRidge(
                alpha_1=4.068e-6,
                alpha_2=9.908e-4,
                lambda_1=1.377e-7,
                lambda_2=4.588e-8,
                tol=6.048e-5,
                fit_intercept=True
            ))
        ])
    )
}


# ============================================================
# 4. RECORD HARDWARE AND SOFTWARE INFORMATION
# ============================================================

hardware_lines = [
    "COMPUTATIONAL-EFFICIENCY TIMING PROTOCOL",
    "=" * 50,
    f"Operating system: {platform.platform()}",
    f"Processor: {platform.processor() or 'Not reported'}",
    f"CPU logical cores: {os.cpu_count()}",
    f"Python version: {sys.version}",
    f"scikit-learn version: {sklearn_version}",
    f"XGBoost version: {xgb.__version__}",
    f"NumPy version: {np.__version__}",
    f"Training configurations: {len(X)}",
    f"Independent CST configurations: {len(X_cst)}",
    f"Inference repetitions per model: {N_REPEATS}",
    "Warm-up predictions per model: 1",
    "Outputs per prediction call: Gain and Bandwidth",
    "Training protocol: Fit once on all original configurations",
    "Inference protocol: Repeated full-batch predictions",
    "Optuna optimization time: Excluded",
    "Dataset-generation time: Excluded",
    f"Reference CST runtime range: "
    f"{CST_MIN_SECONDS}-{CST_MAX_SECONDS} seconds per configuration"
]

try:
    import psutil

    ram_gb = (
        psutil.virtual_memory().total / (1024 ** 3)
    )

    hardware_lines.append(
        f"Installed RAM: {ram_gb:.2f} GB"
    )

except ImportError:
    hardware_lines.append(
        "Installed RAM: Not recorded (psutil unavailable)"
    )

hardware_path = OUTPUT_FOLDER / "Timing_Protocol_Hardware.txt"

with open(hardware_path, "w", encoding="utf-8") as file:
    file.write("\n".join(hardware_lines))

print("\n".join(hardware_lines))


# ============================================================
# 5. FIT MODELS AND MEASURE REPEATED INFERENCE LATENCY
# ============================================================

training_times = {}
timing_runs = {}

# One small untimed prediction is used to warm up each model.
# Each timed prediction processes all 59 CST configurations.

for name, model in models.items():

    print(f"\nProcessing model: {name}")

    # Record one-time fitting duration separately.
    start_fit = time.perf_counter()

    model.fit(X, y)

    fit_seconds = time.perf_counter() - start_fit
    training_times[name] = fit_seconds

    # Untimed warm-up; predicts both outputs.
    _ = model.predict(X_cst.iloc[:min(5, len(X_cst))])

    run_records = []

    for repetition in range(1, N_REPEATS + 1):

        start = time.perf_counter()

        prediction = model.predict(X_cst)

        elapsed_seconds = time.perf_counter() - start

        # Verify that both outputs were predicted.
        if prediction.shape != (len(X_cst), 2):
            raise ValueError(
                f"{name} returned shape {prediction.shape}; "
                "expected two output columns."
            )

        batch_ms = elapsed_seconds * 1000
        latency_ms = batch_ms / len(X_cst)

        run_records.append({
            "Model": name,
            "Repeat": repetition,
            "N_Configurations": len(X_cst),
            "Outputs": "Gain + Bandwidth",
            "Batch_Time_ms": batch_ms,
            "Latency_ms_per_configuration": latency_ms
        })

    timing_runs[name] = run_records

    print(f"  One-time fitting: {fit_seconds:.4f} s")
    print(
        f"  Mean inference latency: "
        f"{np.mean([r['Latency_ms_per_configuration'] for r in run_records]):.6f} "
        f"ms/configuration"
    )


# ============================================================
# 6. SAVE ALL INDIVIDUAL TIMING RUNS
# ============================================================

runs_df = pd.DataFrame([
    record
    for records in timing_runs.values()
    for record in records
])

runs_path = OUTPUT_FOLDER / "Inference_Timing_All_Runs.csv"
runs_df.to_csv(runs_path, index=False)


# ============================================================
# 7. SUMMARIZE INFERENCE LATENCY
# ============================================================

summary = (
    runs_df.groupby("Model")
    .agg(
        Mean_Batch_Time_ms=("Batch_Time_ms", "mean"),
        SD_Batch_Time_ms=("Batch_Time_ms", "std"),
        Median_Batch_Time_ms=("Batch_Time_ms", "median"),
        Mean_Latency_ms_per_configuration=(
            "Latency_ms_per_configuration", "mean"
        ),
        SD_Latency_ms_per_configuration=(
            "Latency_ms_per_configuration", "std"
        ),
        Median_Latency_ms_per_configuration=(
            "Latency_ms_per_configuration", "median"
        ),
        Minimum_Latency_ms_per_configuration=(
            "Latency_ms_per_configuration", "min"
        ),
        Maximum_Latency_ms_per_configuration=(
            "Latency_ms_per_configuration", "max"
        )
    )
    .reset_index()
)

summary["One_Time_Fit_Time_s"] = summary["Model"].map(
    training_times
)

# Explicit scope: this is not total model-development time.
summary["Optuna_Time_Included"] = "No"
summary["Both_Outputs_Included"] = "Yes"

summary_path = OUTPUT_FOLDER / "ML_Inference_Timing_Summary.csv"
summary.to_csv(summary_path, index=False)

print("\nREPEATED INFERENCE TIMING SUMMARY")
print(summary.round(6).to_string(index=False))


# ============================================================
# 8. CONDITIONAL COMPARISON WITH CST SIMULATION
# ============================================================

# CST runtime is in seconds per configuration.
# ML latency is in milliseconds per configuration.
# The comparison assumes Fr is already available.

cst_min_ms = CST_MIN_SECONDS * 1000
cst_max_ms = CST_MAX_SECONDS * 1000

efficiency = summary[[
    "Model",
    "Mean_Latency_ms_per_configuration",
    "SD_Latency_ms_per_configuration",
    "Median_Latency_ms_per_configuration",
    "One_Time_Fit_Time_s"
]].copy()

efficiency["Speedup_vs_6min_CST"] = (
    cst_min_ms /
    efficiency["Mean_Latency_ms_per_configuration"]
)

efficiency["Speedup_vs_8min_CST"] = (
    cst_max_ms /
    efficiency["Mean_Latency_ms_per_configuration"]
)

efficiency["Comparison_Type"] = (
    "Conditional inference-time comparison; Fr assumed available"
)

efficiency_path = (
    OUTPUT_FOLDER / "CST_vs_ML_Computational_Efficiency.csv"
)

efficiency.to_csv(efficiency_path, index=False)

print("\nCONDITIONAL CST VS ML COMPARISON")
print(efficiency.round(4).to_string(index=False))


# ============================================================
# 9. FIGURE 1: REPEATED ML INFERENCE LATENCY
# ============================================================

plot_data = summary.sort_values(
    "Mean_Latency_ms_per_configuration"
)

plt.figure(figsize=(9, 5.5))

plt.bar(
    plot_data["Model"],
    plot_data["Mean_Latency_ms_per_configuration"]
)

plt.yscale("log")
plt.xlabel("Machine Learning Model")
plt.ylabel("Mean Inference Latency (ms/configuration)")
plt.title(
    "Repeated Inference Timing for Simultaneous Gain "
    "and Bandwidth Prediction"
)
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

latency_fig = OUTPUT_FOLDER / "ML_Inference_Latency.png"

plt.savefig(
    latency_fig,
    dpi=600,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 10. FIGURE 2: CONDITIONAL SPEED-UP OVER CST
# ============================================================

plt.figure(figsize=(9, 5.5))

plt.bar(
    efficiency["Model"],
    efficiency["Speedup_vs_6min_CST"]
)

plt.yscale("log")
plt.xlabel("Machine Learning Model")
plt.ylabel("Conditional Speed-Up Relative to 6-min CST (x)")
plt.title(
    "Conditional Inference-Time Comparison with CST Simulation"
)
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

speedup_fig = OUTPUT_FOLDER / "ML_vs_CST_Conditional_Speedup.png"

plt.savefig(
    speedup_fig,
    dpi=600,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 11. FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("COMPUTATIONAL-EFFICIENCY ANALYSIS COMPLETED")
print("=" * 65)

print(f"\nOutput folder: {OUTPUT_FOLDER}")

print("\nFiles saved:")
print("1. Inference_Timing_All_Runs.csv")
print("2. ML_Inference_Timing_Summary.csv")
print("3. CST_vs_ML_Computational_Efficiency.csv")
print("4. Timing_Protocol_Hardware.txt")
print("5. ML_Inference_Latency.png")
print("6. ML_vs_CST_Conditional_Speedup.png")

print(
    "\nImportant: The speed-up comparison is conditional on "
    "the resonant-frequency input being available. "
    "It excludes dataset generation and Optuna optimization."
)


# In[ ]:




