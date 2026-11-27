#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ------------------------------------------------------------
# 0. USER SETTINGS
# ------------------------------------------------------------

CSV_PATH = r"D:\gainbandwith\Rdata.csv"

OUTPUT_DIR = r"D:\gainbandwith\correlation_ablation_results"

SEED = 42

FEATURES = ["LP", "WP", "T", "Fr(GHz)"]

TARGETS = ["Gain", "Bandwidth"]

ALL_COLUMNS = FEATURES + TARGETS


# ------------------------------------------------------------
# OPTIMIZED ETR HYPERPARAMETERS
# ------------------------------------------------------------

ETR_PARAMS = {
    "n_estimators": 2100,
    "max_depth": 44,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": None,
    "bootstrap": False,
    "random_state": SEED,
    "n_jobs": 1
}


# ------------------------------------------------------------
# CREATE OUTPUT DIRECTORY
# ------------------------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------
# 1. LOAD AND VALIDATE DATA
# ------------------------------------------------------------

df = pd.read_csv(CSV_PATH)

missing = [
    col for col in ALL_COLUMNS
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}\n"
        f"Available columns: {df.columns.tolist()}"
    )

data = df[ALL_COLUMNS].copy()

data = data.apply(pd.to_numeric, errors="raise")

if data.isna().any().any():
    raise ValueError(
        "Missing values found in the selected columns."
    )


# ------------------------------------------------------------
# DISPLAY DATA INFORMATION
# ------------------------------------------------------------

print("=" * 70)
print("CORRELATION AND FEATURE-ABLATION ANALYSIS")
print("=" * 70)

print("Dataset shape:", data.shape)

print("Input features:", FEATURES)

print("Prediction targets:", TARGETS)

print("\nOptimized ETR hyperparameters:")

for key, value in ETR_PARAMS.items():
    print(f"{key}: {value}")

print("\nData loaded and validated successfully.")


# In[2]:


# ============================================================
# 2. REPRODUCE ORIGINAL ETR DATA SPLITTING
# ============================================================

X = data[FEATURES].copy()

y = data[TARGETS].copy()


# ------------------------------------------------------------
# STEP 1: TRAINING (70%) + TEMPORARY (30%)
# ------------------------------------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=SEED
)


# ------------------------------------------------------------
# STEP 2: VALIDATION (15%) + TESTING (15%)
# ------------------------------------------------------------

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=SEED
)


# ------------------------------------------------------------
# VERIFY SAMPLE COUNTS
# ------------------------------------------------------------

print("=" * 70)
print("ORIGINAL ETR DATA PARTITION")
print("=" * 70)

print("Total samples:", len(X))

print("Training samples:", len(X_train))

print("Validation samples:", len(X_val))

print("Testing samples:", len(X_test))


# ------------------------------------------------------------
# VERIFY EXPECTED SAMPLE COUNTS
# ------------------------------------------------------------

assert len(X_train) == 244, "Training sample count mismatch!"

assert len(X_val) == 52, "Validation sample count mismatch!"

assert len(X_test) == 53, "Test sample count mismatch!"


# ------------------------------------------------------------
# VERIFY NO OVERLAPPING SAMPLES
# ------------------------------------------------------------

assert len(set(X_train.index) & set(X_val.index)) == 0

assert len(set(X_train.index) & set(X_test.index)) == 0

assert len(set(X_val.index) & set(X_test.index)) == 0


# ------------------------------------------------------------
# SAVE ORIGINAL ROW INDICES FOR REPRODUCIBILITY
# ------------------------------------------------------------

split_indices = pd.concat([
    pd.DataFrame({
        "Original_Row_Index": X_train.index,
        "Subset": "Training"
    }),

    pd.DataFrame({
        "Original_Row_Index": X_val.index,
        "Subset": "Validation"
    }),

    pd.DataFrame({
        "Original_Row_Index": X_test.index,
        "Subset": "Testing"
    })
], ignore_index=True)


split_indices.to_csv(
    os.path.join(OUTPUT_DIR, "Original_ETR_Split_Indices.csv"),
    index=False
)


print("\nAll split checks passed.")

print("Original row indices saved successfully.")

print("Output:", OUTPUT_DIR)


# In[3]:


# ============================================================
# 3. REPRODUCE ORIGINAL OPTIMIZED FOUR-FEATURE ETR
# ============================================================

import time

# ------------------------------------------------------------
# INITIALIZE OPTIMIZED ETR
# ------------------------------------------------------------

print("=" * 75)
print("ORIGINAL OPTIMIZED ETR - FOUR FEATURE BASELINE")
print("=" * 75)

print("\nInput features:", FEATURES)
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

print("\nHyperparameters:")
for key, value in ETR_PARAMS.items():
    print(f"{key}: {value}")


# ------------------------------------------------------------
# TRAIN FINAL OPTIMIZED MODEL
# ------------------------------------------------------------

etr_start_time = time.perf_counter()

original_etr = ExtraTreesRegressor(**ETR_PARAMS)

original_etr.fit(X_train, y_train)

etr_training_time = time.perf_counter() - etr_start_time

print("\nOriginal optimized ETR trained successfully.")

print(f"Training time: {etr_training_time:.4f} seconds")


# ------------------------------------------------------------
# PREDICTIONS
# ------------------------------------------------------------

y_val_pred = original_etr.predict(X_val)

y_test_pred = original_etr.predict(X_test)


# ------------------------------------------------------------
# METRIC CALCULATION FUNCTION
# ------------------------------------------------------------

def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = mean_absolute_error(y_true, y_pred)

    mse = mean_squared_error(y_true, y_pred)

    rmse = np.sqrt(mse)

    mape = np.mean(
        np.abs(
            (y_true - y_pred) /
            np.maximum(np.abs(y_true), 1e-9)
        )
    ) * 100

    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE (%)": mape,
        "R2": r2
    }


# ------------------------------------------------------------
# CREATE VALIDATION AND TEST METRIC TABLES
# ------------------------------------------------------------

def create_metrics_table(y_true, y_pred, subset_name):

    results = []

    for i, target in enumerate(TARGETS):

        metrics = calculate_metrics(
            y_true.iloc[:, i],
            y_pred[:, i]
        )

        metrics["Target"] = target
        metrics["Subset"] = subset_name

        results.append(metrics)

    return pd.DataFrame(results)


validation_metrics = create_metrics_table(
    y_val,
    y_val_pred,
    "Validation"
)

test_metrics = create_metrics_table(
    y_test,
    y_test_pred,
    "Test"
)


# ------------------------------------------------------------
# DISPLAY RESULTS
# ------------------------------------------------------------

pd.set_option("display.float_format", lambda x: f"{x:.6f}")

print("\n" + "=" * 75)
print("ORIGINAL ETR - VALIDATION METRICS")
print("=" * 75)

print(
    validation_metrics[
        ["Target", "MAE", "MSE", "RMSE", "MAPE (%)", "R2"]
    ].to_string(index=False)
)


print("\n" + "=" * 75)
print("ORIGINAL ETR - TEST METRICS")
print("=" * 75)

print(
    test_metrics[
        ["Target", "MAE", "MSE", "RMSE", "MAPE (%)", "R2"]
    ].to_string(index=False)
)


# ------------------------------------------------------------
# SAVE ORIGINAL FOUR-FEATURE TEST PREDICTIONS
# ------------------------------------------------------------

baseline_predictions = pd.DataFrame({

    "Original_Row_Index": X_test.index,

    "Actual_Gain": y_test["Gain"].values,

    "Predicted_Gain": y_test_pred[:, 0],

    "Actual_Bandwidth": y_test["Bandwidth"].values,

    "Predicted_Bandwidth": y_test_pred[:, 1]

})


baseline_predictions.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Original_ETR_Four_Feature_Test_Predictions.csv"
    ),
    index=False,
    float_format="%.10f"
)


# ------------------------------------------------------------
# SAVE METRICS
# ------------------------------------------------------------

all_baseline_metrics = pd.concat(
    [validation_metrics, test_metrics],
    ignore_index=True
)

all_baseline_metrics.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Original_ETR_Baseline_Metrics.csv"
    ),
    index=False,
    float_format="%.10f"
)


print("\n" + "=" * 75)
print("BASELINE VERIFICATION FILES SAVED")
print("=" * 75)

print("1. Original_ETR_Four_Feature_Test_Predictions.csv")
print("2. Original_ETR_Baseline_Metrics.csv")

print("\nOutput folder:", OUTPUT_DIR)

print("\nCELL 3 COMPLETED SUCCESSFULLY.")


# In[4]:


# ============================================================
# 4. FIXED-HYPERPARAMETER FEATURE-ABLATION EXPERIMENT
# ============================================================

print("=" * 80)
print("ETR FEATURE-ABLATION EXPERIMENT")
print("=" * 80)

# ------------------------------------------------------------
# DEFINE FEATURE COMBINATIONS
# ------------------------------------------------------------

ablation_specs = [

    ("All Features", ["LP", "WP", "T", "Fr(GHz)"]),

    ("Without Fr", ["LP", "WP", "T"]),

    ("Without LP", ["WP", "T", "Fr(GHz)"]),

    ("Without WP", ["LP", "T", "Fr(GHz)"]),

    ("Without T", ["LP", "WP", "Fr(GHz)"])

]

print("\nFeature combinations:")

for name, features in ablation_specs:
    print(f"{name}: {features}")


# ------------------------------------------------------------
# INITIALIZE STORAGE
# ------------------------------------------------------------

ablation_results = []

ablation_predictions = pd.DataFrame({

    "Original_Row_Index": X_test.index,

    "Actual_Gain": y_test["Gain"].values,

    "Actual_Bandwidth": y_test["Bandwidth"].values

})

all_feature_predictions = None


# ------------------------------------------------------------
# RUN FIVE ABLATION EXPERIMENTS
# ------------------------------------------------------------

for feature_set_name, used_features in ablation_specs:

    print("\n" + "-" * 80)

    print("Experiment:", feature_set_name)

    print("Features:", used_features)

    print("Training samples:", len(X_train))

    print("Test samples:", len(X_test))

    print("Hyperparameters retuned: No")


    # --------------------------------------------------------
    # INITIALIZE MODEL WITH IDENTICAL HYPERPARAMETERS
    # --------------------------------------------------------

    model = ExtraTreesRegressor(**ETR_PARAMS)


    # --------------------------------------------------------
    # FIT USING ONLY THE ORIGINAL 244 TRAINING SAMPLES
    # --------------------------------------------------------

    model.fit(
        X_train[used_features],
        y_train
    )


    # --------------------------------------------------------
    # PREDICT THE SAME 53 HELD-OUT TEST SAMPLES
    # --------------------------------------------------------

    predictions = model.predict(
        X_test[used_features]
    )


    # --------------------------------------------------------
    # STORE FULL-FEATURE PREDICTIONS FOR VERIFICATION
    # --------------------------------------------------------

    if feature_set_name == "All Features":

        all_feature_predictions = predictions.copy()


    # --------------------------------------------------------
    # CALCULATE PERFORMANCE FOR BOTH TARGETS
    # --------------------------------------------------------

    for target_index, target in enumerate(TARGETS):

        metrics = calculate_metrics(
            y_test[target].values,
            predictions[:, target_index]
        )

        result = {

            "Feature_Set": feature_set_name,

            "Features_Used": ", ".join(used_features),

            "Target": target,

            "Training_Samples": len(X_train),

            "Test_Samples": len(X_test),

            "Hyperparameters_Retuned": "No"

        }

        result.update(metrics)

        ablation_results.append(result)


    # --------------------------------------------------------
    # SAVE PREDICTIONS FOR EACH FEATURE COMBINATION
    # --------------------------------------------------------

    feature_label = feature_set_name.replace(" ", "_")

    ablation_predictions[
        f"{feature_label}_Predicted_Gain"
    ] = predictions[:, 0]

    ablation_predictions[
        f"{feature_label}_Predicted_Bandwidth"
    ] = predictions[:, 1]


    print("\nGain R2:",
          f"{r2_score(y_test['Gain'], predictions[:, 0]):.6f}")

    print("Bandwidth R2:",
          f"{r2_score(y_test['Bandwidth'], predictions[:, 1]):.6f}")


# ------------------------------------------------------------
# CONVERT RESULTS INTO DATAFRAME
# ------------------------------------------------------------

ablation_metrics_df = pd.DataFrame(ablation_results)


# ------------------------------------------------------------
# VERIFY FULL-FEATURE BASELINE AGAINST CELL 3
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("FULL-FEATURE BASELINE VERIFICATION")
print("=" * 80)

baseline_difference = np.max(
    np.abs(
        all_feature_predictions -
        y_test_pred
    )
)

print("Maximum absolute prediction difference:",
      f"{baseline_difference:.12f}")


if np.allclose(
    all_feature_predictions,
    y_test_pred,
    rtol=0,
    atol=1e-12
):

    print("\nSUCCESS: Full-feature ablation reproduces Cell 3 predictions.")

else:

    print("\nWARNING: Full-feature predictions do not match Cell 3.")

    print("Investigate before interpreting the ablation results.")


# ------------------------------------------------------------
# DISPLAY R2 COMPARISON
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("FEATURE-ABLATION R2 COMPARISON")
print("=" * 80)

r2_comparison = ablation_metrics_df.pivot(
    index="Feature_Set",
    columns="Target",
    values="R2"
)

print(r2_comparison.to_string())


# ------------------------------------------------------------
# SAVE COMPLETE METRICS
# ------------------------------------------------------------

ablation_metrics_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "ETR_Feature_Ablation_Test_Metrics.csv"
    ),
    index=False,
    float_format="%.10f"
)


# ------------------------------------------------------------
# SAVE ALL TEST PREDICTIONS
# ------------------------------------------------------------

ablation_predictions.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "ETR_Feature_Ablation_Test_Predictions.csv"
    ),
    index=False,
    float_format="%.10f"
)


# ------------------------------------------------------------
# SAVE R2 COMPARISON
# ------------------------------------------------------------

r2_comparison.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "ETR_Feature_Ablation_R2_Comparison.csv"
    ),
    float_format="%.10f"
)


print("\n" + "=" * 80)
print("FEATURE-ABLATION EXPERIMENT COMPLETED")
print("=" * 80)

print("Training samples per experiment:", len(X_train))

print("Test samples per experiment:", len(X_test))

print("Number of feature combinations:", len(ablation_specs))

print("\nFiles saved:")

print("1. ETR_Feature_Ablation_Test_Metrics.csv")

print("2. ETR_Feature_Ablation_Test_Predictions.csv")

print("3. ETR_Feature_Ablation_R2_Comparison.csv")

print("\nOutput directory:", OUTPUT_DIR)


# In[5]:


# ============================================================
# 5. FINAL FEATURE-ABLATION SUMMARY
# ============================================================

summary = ablation_metrics_df.pivot(
    index="Feature_Set",
    columns="Target",
    values="R2"
)

# ------------------------------------------------------------
# CALCULATE R2 REDUCTIONS
# ------------------------------------------------------------

full_gain = summary.loc["All Features", "Gain"]
full_bandwidth = summary.loc["All Features", "Bandwidth"]

summary["Gain_R2_Reduction"] = (
    full_gain - summary["Gain"]
)

summary["Bandwidth_R2_Reduction"] = (
    full_bandwidth - summary["Bandwidth"]
)

# ------------------------------------------------------------
# DISPLAY FINAL RESULTS
# ------------------------------------------------------------

print("=" * 80)
print("FINAL VERIFIED ETR FEATURE-ABLATION SUMMARY")
print("=" * 80)

print(summary.round(6).to_string())

# ------------------------------------------------------------
# SAVE FINAL SUMMARY
# ------------------------------------------------------------

summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "FINAL_VERIFIED_ETR_ABLATION_SUMMARY.csv"
    ),
    float_format="%.10f"
)

print("\nFinal summary saved successfully.")

print(
    os.path.join(
        OUTPUT_DIR,
        "FINAL_VERIFIED_ETR_ABLATION_SUMMARY.csv"
    )
)


# In[6]:


# ============================================================
# 6. PEARSON AND SPEARMAN CORRELATION ANALYSIS
# ============================================================

from scipy.stats import pearsonr, spearmanr

print("=" * 80)
print("PEARSON AND SPEARMAN CORRELATION ANALYSIS")
print("=" * 80)

# ------------------------------------------------------------
# 1. USE THE COMPLETE ORIGINAL DATASET
# ------------------------------------------------------------

corr_data = data[ALL_COLUMNS].copy()

print("\nNumber of observations:", len(corr_data))

print("Variables:", corr_data.columns.tolist())

if len(corr_data) != 349:
    raise ValueError(
        f"Expected 349 observations, but found {len(corr_data)}. "
        "Verify the original dataset before proceeding."
    )

if (corr_data.nunique() < 2).any():
    raise ValueError(
        "At least one variable is constant. "
        "Correlation cannot be calculated for that variable."
    )

# ------------------------------------------------------------
# 2. CALCULATE PEARSON CORRELATION MATRIX
# ------------------------------------------------------------

pearson_matrix = corr_data.corr(
    method="pearson"
)

# ------------------------------------------------------------
# 3. CALCULATE SPEARMAN CORRELATION MATRIX
# ------------------------------------------------------------

spearman_matrix = corr_data.corr(
    method="spearman"
)

# ------------------------------------------------------------
# 4. CALCULATE CORRESPONDING P-VALUE MATRICES
# ------------------------------------------------------------

n_variables = len(ALL_COLUMNS)

pearson_pvalues = pd.DataFrame(
    np.ones((n_variables, n_variables)),
    index=ALL_COLUMNS,
    columns=ALL_COLUMNS
)

spearman_pvalues = pd.DataFrame(
    np.ones((n_variables, n_variables)),
    index=ALL_COLUMNS,
    columns=ALL_COLUMNS
)

for i, col1 in enumerate(ALL_COLUMNS):

    for j, col2 in enumerate(ALL_COLUMNS):

        if i == j:
            continue

        # Pearson p-value
        pearson_result = pearsonr(
            corr_data[col1],
            corr_data[col2]
        )

        pearson_pvalues.loc[col1, col2] = (
            pearson_result.pvalue
        )

        # Spearman p-value
        spearman_result = spearmanr(
            corr_data[col1],
            corr_data[col2]
        )

        spearman_pvalues.loc[col1, col2] = (
            spearman_result.pvalue
        )

# ------------------------------------------------------------
# 5. DISPLAY CORRELATION MATRICES
# ------------------------------------------------------------

pd.set_option("display.width", 200)

print("\n" + "=" * 80)
print("PEARSON CORRELATION MATRIX")
print("=" * 80)

print(pearson_matrix.round(6).to_string())


print("\n" + "=" * 80)
print("SPEARMAN CORRELATION MATRIX")
print("=" * 80)

print(spearman_matrix.round(6).to_string())


# ------------------------------------------------------------
# 6. VERIFY IMPORTANT CORRELATION VALUES
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("IMPORTANT CORRELATION VALUES FOR MANUSCRIPT")
print("=" * 80)

important_pairs = [
    ("LP", "WP"),
    ("Fr(GHz)", "Bandwidth")
]

for variable1, variable2 in important_pairs:

    print(f"\n{variable1} vs {variable2}")

    print(
        "Pearson:",
        f"{pearson_matrix.loc[variable1, variable2]:.6f}"
    )

    print(
        "Spearman:",
        f"{spearman_matrix.loc[variable1, variable2]:.6f}"
    )

    print(
        "Pearson p-value:",
        f"{pearson_pvalues.loc[variable1, variable2]:.6e}"
    )

    print(
        "Spearman p-value:",
        f"{spearman_pvalues.loc[variable1, variable2]:.6e}"
    )


# ------------------------------------------------------------
# 7. SAVE ALL CORRELATION MATRICES
# ------------------------------------------------------------

pearson_matrix.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Pearson_Correlation_Matrix.csv"
    ),
    float_format="%.10f"
)

spearman_matrix.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Spearman_Correlation_Matrix.csv"
    ),
    float_format="%.10f"
)

pearson_pvalues.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Pearson_P_Values.csv"
    ),
    float_format="%.12e"
)

spearman_pvalues.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Spearman_P_Values.csv"
    ),
    float_format="%.12e"
)


# ------------------------------------------------------------
# 8. SAVE THE EXACT DATASET USED
# ------------------------------------------------------------

corr_export = corr_data.copy()

corr_export.insert(
    0,
    "Original_Row_Index",
    corr_data.index
)

corr_export.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Correlation_Analysis_Dataset_349_Samples.csv"
    ),
    index=False,
    float_format="%.10f"
)


# ------------------------------------------------------------
# 9. CREATE PUBLICATION-QUALITY HEATMAPS
# ------------------------------------------------------------

display_labels = [
    "LP",
    "WP",
    "T",
    "Fr (GHz)",
    "Gain",
    "Bandwidth"
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6.5)
)

matrices = [
    (pearson_matrix, "Pearson Correlation"),
    (spearman_matrix, "Spearman Correlation")
]

for ax, (matrix, title) in zip(axes, matrices):

    values = matrix.values

    im = ax.imshow(
        values,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="equal"
    )

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.set_xticks(range(n_variables))

    ax.set_yticks(range(n_variables))

    ax.set_xticklabels(
        display_labels,
        rotation=45,
        ha="right",
        fontsize=10
    )

    ax.set_yticklabels(
        display_labels,
        fontsize=10
    )

    # Annotate every correlation coefficient

    for i in range(n_variables):

        for j in range(n_variables):

            value = values[i, j]

            text_color = (
                "white" if abs(value) > 0.55 else "black"
            )

            ax.text(
                j,
                i,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=9,
                color=text_color
            )

    # Color bar

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

    cbar.ax.tick_params(labelsize=9)

    ax.set_xticks(
        np.arange(-0.5, n_variables, 1),
        minor=True
    )

    ax.set_yticks(
        np.arange(-0.5, n_variables, 1),
        minor=True
    )

    ax.grid(
        which="minor",
        color="white",
        linestyle="-",
        linewidth=1.5
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False
    )


fig.suptitle(
    "Correlation Analysis of Antenna Parameters and Performance Targets",
    fontsize=15,
    fontweight="bold",
    y=1.02
)

plt.tight_layout()


# ------------------------------------------------------------
# 10. EXPORT FIGURE IN JOURNAL FORMATS
# ------------------------------------------------------------

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Figure_16_Correlation_Matrices.tiff"
    ),
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Figure_16_Correlation_Matrices.png"
    ),
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Figure_16_Correlation_Matrices.pdf"
    ),
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# ------------------------------------------------------------
# 11. SAVE ANALYSIS METADATA
# ------------------------------------------------------------

metadata = """
CORRELATION ANALYSIS - REPRODUCIBILITY RECORD

Dataset: Rdata.csv
Number of observations: 349

Variables:
LP, WP, T, Fr(GHz), Gain, Bandwidth

Methods:
1. Pearson product-moment correlation
2. Spearman rank correlation

Missing values: None permitted
Target transformation: None

The correlation analysis uses the complete original
349-sample dataset and is independent of the subsequent
ETR training, validation, testing and feature-ablation
procedures.

P-values are reported as supplementary statistical
information. They are not adjusted for multiple testing.
"""

with open(
    os.path.join(
        OUTPUT_DIR,
        "Correlation_Analysis_Metadata.txt"
    ),
    "w",
    encoding="utf-8"
) as file:

    file.write(metadata)


print("\n" + "=" * 80)
print("CORRELATION ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 80)

print("\nGenerated files:")

files = [
    "Pearson_Correlation_Matrix.csv",
    "Spearman_Correlation_Matrix.csv",
    "Pearson_P_Values.csv",
    "Spearman_P_Values.csv",
    "Correlation_Analysis_Dataset_349_Samples.csv",
    "Figure_16_Correlation_Matrices.tiff",
    "Figure_16_Correlation_Matrices.png",
    "Figure_16_Correlation_Matrices.pdf",
    "Correlation_Analysis_Metadata.txt"
]

for filename in files:
    print(" -", filename)

print("\nOutput folder:", OUTPUT_DIR)


# In[8]:


# ============================================================
# 7. COMPREHENSIVE FEATURE-ABLATION FIGURE
# Five evaluation metrics for Gain and Bandwidth
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. LOAD VERIFIED ABLATION RESULTS
# ------------------------------------------------------------

results_file = os.path.join(
    OUTPUT_DIR,
    "ETR_Feature_Ablation_Test_Metrics.csv"
)

ablation_metrics_df = pd.read_csv(results_file)

# ------------------------------------------------------------
# 2. DEFINE FEATURE CONFIGURATIONS
# ------------------------------------------------------------

feature_order = [
    "All Features",
    "Without Fr",
    "Without LP",
    "Without WP",
    "Without T"
]

feature_labels = [
    "All features",
    "− Fr",
    "− LP",
    "− WP",
    "− T"
]

targets = ["Gain", "Bandwidth"]

# ------------------------------------------------------------
# 3. DEFINE ALL FIVE EVALUATION METRICS
# ------------------------------------------------------------

metrics = [
    ("R2", r"$R^2$", 3),
    ("MAE", "MAE", 4),
    ("MSE", "MSE", 6),
    ("RMSE", "RMSE", 4),
    ("MAPE (%)", "MAPE (%)", 2)
]

# ------------------------------------------------------------
# 4. VERIFY ALL REQUIRED RESULTS ARE AVAILABLE
# ------------------------------------------------------------

required_columns = [
    "Feature_Set",
    "Target",
    "R2",
    "MAE",
    "MSE",
    "RMSE",
    "MAPE (%)"
]

missing_columns = [
    col for col in required_columns
    if col not in ablation_metrics_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in results CSV: {missing_columns}"
    )

for target in targets:
    for feature in feature_order:

        matching = ablation_metrics_df[
            (ablation_metrics_df["Target"] == target) &
            (ablation_metrics_df["Feature_Set"] == feature)
        ]

        if len(matching) != 1:
            raise ValueError(
                f"Expected exactly one result for "
                f"{target} - {feature}, found {len(matching)}"
            )

# ------------------------------------------------------------
# 5. VERIFY ORIGINAL FOUR-FEATURE BASELINE
# ------------------------------------------------------------

baseline = ablation_metrics_df[
    ablation_metrics_df["Feature_Set"] == "All Features"
].set_index("Target")

assert np.isclose(
    baseline.loc["Gain", "R2"],
    0.974538,
    atol=1e-6
)

assert np.isclose(
    baseline.loc["Bandwidth", "R2"],
    0.954635,
    atol=1e-6
)

print("Verified original ETR baseline.")

# ------------------------------------------------------------
# 6. CREATE 2 x 5 PANEL FIGURE
# ------------------------------------------------------------

fig, axes = plt.subplots(
    nrows=2,
    ncols=5,
    figsize=(21, 9),
    constrained_layout=True
)

x = np.arange(len(feature_order))

for row, target in enumerate(targets):

    target_data = ablation_metrics_df[
        ablation_metrics_df["Target"] == target
    ]

    target_data = target_data.set_index("Feature_Set")

    for col, (metric, metric_title, decimals) in enumerate(metrics):

        ax = axes[row, col]

        values = [
            target_data.loc[feature, metric]
            for feature in feature_order
        ]

        # Create bars
        bars = ax.bar(
            x,
            values,
            width=0.68,
            edgecolor="black",
            linewidth=0.5
        )

        # Add numerical values
        labels = [
            f"{value:.{decimals}f}"
            for value in values
        ]

        ax.bar_label(
            bars,
            labels=labels,
            padding=3,
            fontsize=8
        )

        # Titles
        ax.set_title(
            f"{target} prediction: {metric_title}",
            fontsize=11,
            fontweight="bold",
            pad=12
        )

        # X-axis
        ax.set_xticks(x)

        ax.set_xticklabels(
            feature_labels,
            fontsize=9
        )

        # Y-axis
        ax.set_ylabel(
            metric_title,
            fontsize=10
        )

        ax.tick_params(
            axis="y",
            labelsize=9
        )

        # Set suitable y-axis limits
        maximum = max(values)

        minimum = min(values)

        if metric == "R2":
            lower_limit = min(0, minimum * 0.90)
            upper_limit = max(1.0, maximum * 1.12)

        else:
            lower_limit = 0
            upper_limit = maximum * 1.20 if maximum > 0 else 1

        ax.set_ylim(
            lower_limit,
            upper_limit
        )

        # Horizontal grid
        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.30
        )

        ax.set_axisbelow(True)

        # Clean appearance
        ax.spines["top"].set_visible(False)

        ax.spines["right"].set_visible(False)


# ------------------------------------------------------------
# 7. ADD MAIN TITLE
# ------------------------------------------------------------

fig.suptitle(
    "ETR Feature-Ablation Analysis on the Held-Out Test Set",
    fontsize=17,
    fontweight="bold"
)

# ------------------------------------------------------------
# 8. SAVE PUBLICATION-QUALITY FIGURES
# ------------------------------------------------------------

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Figure_17_Comprehensive_Ablation.tiff"
    ),
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Figure_17_Comprehensive_Ablation.png"
    ),
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Figure_17_Comprehensive_Ablation.pdf"
    ),
    bbox_inches="tight"
)

# ------------------------------------------------------------
# 9. DISPLAY FIGURE
# ------------------------------------------------------------

plt.show()

plt.close(fig)

print("\n" + "=" * 75)
print("COMPREHENSIVE FIGURE 17 GENERATED")
print("=" * 75)

print("Metrics: R2, MAE, MSE, RMSE, MAPE")

print("Targets: Gain and Bandwidth")

print("Feature configurations: 5")

print("Total panels: 10")

print("\nSaved files:")

print("Figure_17_Comprehensive_Ablation.tiff")

print("Figure_17_Comprehensive_Ablation.png")

print("Figure_17_Comprehensive_Ablation.pdf")

print("\nOutput folder:", OUTPUT_DIR)



# In[ ]:




