#!/usr/bin/env python
# coding: utf-8

# In[11]:


import random
import numpy as np
import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)

from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.linear_model import BayesianRidge

from xgboost import XGBRegressor
from ngboost import NGBRegressor

from scipy.stats import wilcoxon

import warnings
warnings.filterwarnings("ignore")


SEED = 42

random.seed(SEED)
np.random.seed(SEED)


# In[12]:


df = pd.read_csv(
    r'D:\gainbandwith\Rdata.csv'
)


X = df[['LP','WP','T','Fr(GHz)']]

y = df[['Gain','Bandwidth']]


print(X.shape)
print(y.shape)


# In[13]:


X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=SEED
)


X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=SEED
)


print("Training:",X_train.shape)
print("Validation:",X_val.shape)
print("Testing:",X_test.shape)


# In[14]:


cst = pd.read_csv(
    r'D:\gainbandwith\cstvalid.csv'
)


X_cst = cst[['wp','lp','T','f']]


y_cst = cst[['Gain','BW']]


print(X_cst.shape)
print(y_cst.shape)


# In[15]:


from sklearn.multioutput import MultiOutputRegressor
from sklearn.tree import DecisionTreeRegressor

models = {


"RFR":
RandomForestRegressor(
    n_estimators=600,
    max_depth=23,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=None,
    bootstrap=True,
    random_state=SEED
),



"HGBR":

MultiOutputRegressor(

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



"ETR":
ExtraTreesRegressor(
    n_estimators=2100,
    max_depth=44,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=None,
    bootstrap=False,
    random_state=SEED,
    n_jobs=-1
),



"XGBR":
XGBRegressor(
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



"KNN":

Pipeline([
    ('scaler',StandardScaler()),
    ('model',
     KNeighborsRegressor(
        n_neighbors=2,
        weights='distance',
        p=2,
        leaf_size=19,
        algorithm='auto'
     ))
]),



"SVR":

Pipeline([
    ('scaler',StandardScaler()),
    ('model',
     MultiOutputRegressor(
        SVR(
            C=6.242,
            epsilon=0.008,
            kernel='rbf',
            gamma=0.992
        )
     ))
]),





"BRR":

MultiOutputRegressor(

    Pipeline([
        ('scaler', StandardScaler()),

        ('model',
         BayesianRidge(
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


# In[16]:


# ===============================
# LOAD UNSEEN CST VALIDATION DATA
# ===============================

cst = pd.read_csv(
    r'D:\gainbandwith\cstvalid.csv'
)


# Rename CST validation features
# to match training dataset names

cst = cst.rename(
    columns={
        'wp':'WP',
        'lp':'LP',
        'f':'Fr(GHz)'
    }
)


X_cst = cst[['LP','WP','T','Fr(GHz)']]


y_cst = cst[['Gain','BW']]


print(X_cst.head())
print(X_cst.columns)
print(y_cst.head())


# In[17]:


print("Training samples:", X_train.shape)
print("Training targets:", y_train.shape)

print("Independent CST samples:", X_cst.shape)
print("Independent CST targets:", y_cst.shape)





results = {}

for name, model in models.items():

    print("Training:",name)

    start=time.time()

    model.fit(
        X_train,
        y_train
    )

    train_time=time.time()-start


    start=time.time()

    pred=model.predict(X_cst)

    prediction_time=time.time()-start


    results[name]={

        "model":model,

        "prediction":pred,

        "train_time":train_time,

        "prediction_time_ms_sample":
        (prediction_time*1000)/len(X_cst)

    }


print("Completed")


# In[18]:


# ============================================================
# CELL 8: STATISTICAL ANALYSIS AND EFFECT SIZES
# ============================================================

import numpy as np
import pandas as pd

from scipy.stats import friedmanchisquare, wilcoxon, rankdata
from statsmodels.stats.multitest import multipletests

# ------------------------------------------------------------
# 1. SETTINGS
# ------------------------------------------------------------

model_order = ["RFR", "HGBR", "ETR", "XGBR", "KNN", "SVR", "BRR"]

comparison_models = ["RFR", "HGBR", "XGBR", "KNN", "SVR", "BRR"]

targets = ["Gain", "Bandwidth"]

N = len(y_cst)

assert N == 59, "Expected 59 independent CST samples."

# ------------------------------------------------------------
# 2. CONSTRUCT ABSOLUTE PREDICTION ERRORS
# ------------------------------------------------------------

actual = y_cst[["Gain", "BW"]].to_numpy(dtype=float)

error_data = {}

for name in model_order:

    pred = np.asarray(
        results[name]["prediction"],
        dtype=float
    )

    assert pred.shape == (N, 2), (
        f"Prediction shape error for {name}: {pred.shape}"
    )

    error_data[name] = {
        "Gain": np.abs(actual[:, 0] - pred[:, 0]),
        "Bandwidth": np.abs(actual[:, 1] - pred[:, 1])
    }

print("Absolute prediction errors calculated successfully.")

# ------------------------------------------------------------
# 3. FRIEDMAN TEST AND KENDALL'S W
# ------------------------------------------------------------

friedman_results = []

for target in targets:

    arrays = [
        error_data[model][target]
        for model in model_order
    ]

    chi2, p = friedmanchisquare(*arrays)

    k = len(model_order)

    kendall_w = chi2 / (N * (k - 1))

    friedman_results.append({
        "Target": target,
        "Friedman_Chi2": chi2,
        "p_value": p,
        "Kendalls_W": kendall_w,
        "Samples": N,
        "Models": k
    })

friedman_df = pd.DataFrame(friedman_results)

print("\n" + "=" * 80)
print("FRIEDMAN TEST AND KENDALL'S W")
print("=" * 80)

print(friedman_df.round(6).to_string(index=False))

# ------------------------------------------------------------
# 4. WILCOXON TEST AND RANK-BISERIAL EFFECT SIZE
# ------------------------------------------------------------

wilcoxon_results = []

for target in targets:

    etr_errors = error_data["ETR"][target]

    for model in comparison_models:

        other_errors = error_data[model][target]

        # Positive difference means lower error for ETR
        differences = other_errors - etr_errors

        # Remove zero differences
        nonzero = differences != 0
        d = differences[nonzero]

        if len(d) == 0:

            statistic = 0.0
            p_value = 1.0
            rank_biserial = 0.0

            w_plus = 0.0
            w_minus = 0.0

        else:

            test = wilcoxon(
                d,
                alternative="two-sided",
                method="auto"
            )

            statistic = test.statistic
            p_value = test.pvalue

            # Calculate signed ranks
            ranks = rankdata(
                np.abs(d),
                method="average"
            )

            w_plus = np.sum(ranks[d > 0])
            w_minus = np.sum(ranks[d < 0])

            denominator = w_plus + w_minus

            rank_biserial = (
                (w_plus - w_minus) / denominator
                if denominator > 0 else 0.0
            )

        wilcoxon_results.append({

            "Target": target,

            "Comparison": f"ETR vs {model}",

            "Wilcoxon_Statistic": statistic,

            "p_value": p_value,

            "Rank_Biserial_r": rank_biserial,

            "W_plus": w_plus,

            "W_minus": w_minus,

            "Median_Paired_Difference": np.median(differences),

            "Nonzero_Pairs": len(d)

        })

wilcoxon_df = pd.DataFrame(wilcoxon_results)

# ------------------------------------------------------------
# 5. HOLM CORRECTION
# Applied across all 12 comparisons
# ------------------------------------------------------------

wilcoxon_df["p_value_Holm"] = multipletests(
    wilcoxon_df["p_value"].values,
    alpha=0.05,
    method="holm"
)[1]

wilcoxon_df["Significant_after_Holm"] = (
    wilcoxon_df["p_value_Holm"] < 0.05
)

# ------------------------------------------------------------
# 6. DISPLAY RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 100)
print("WILCOXON TEST, EFFECT SIZES AND HOLM CORRECTION")
print("=" * 100)

print(wilcoxon_df.round(6).to_string(index=False))

# ------------------------------------------------------------
# 7. SAVE RESULTS
# ------------------------------------------------------------

OUTPUT_DIR = r"D:\gainbandwith"

friedman_df.to_csv(
    OUTPUT_DIR + r"\Friedman_KendallW_Results.csv",
    index=False
)

wilcoxon_df.to_csv(
    OUTPUT_DIR + r"\Wilcoxon_Holm_EffectSizes.csv",
    index=False
)

print("\nAnalysis completed successfully.")

print("Saved:")
print("1. Friedman_KendallW_Results.csv")
print("2. Wilcoxon_Holm_EffectSizes.csv")


# In[20]:


# ============================================================
# CELL 9: PRACTICAL ERROR COMPARISON
# ETR vs All Competing Models
# ============================================================

import numpy as np
import pandas as pd

# ------------------------------------------------------------
# 1. SETTINGS
# ------------------------------------------------------------

comparison_models = [
    "RFR", "HGBR", "XGBR", "KNN", "SVR", "BRR"
]

targets = ["Gain", "Bandwidth"]

practical_results = []

# ------------------------------------------------------------
# 2. CALCULATE PRACTICAL ERROR METRICS
# ------------------------------------------------------------

for target in targets:

    etr_errors = np.asarray(
        error_data["ETR"][target],
        dtype=float
    )

    etr_mae = np.mean(etr_errors)

    etr_median_ae = np.median(etr_errors)

    for model in comparison_models:

        other_errors = np.asarray(
            error_data[model][target],
            dtype=float
        )

        # Average absolute error
        other_mae = np.mean(other_errors)

        # Median absolute error
        other_median_ae = np.median(other_errors)

        # Percentage reduction in MAE by ETR
        mae_reduction = (
            (other_mae - etr_mae) / other_mae
        ) * 100

        # Positive value indicates lower paired errors for ETR
        paired_difference = other_errors - etr_errors

        median_paired_difference = np.median(
            paired_difference
        )

        practical_results.append({

            "Target": target,

            "Comparison": f"ETR vs {model}",

            "ETR_MAE": etr_mae,

            "Other_Model_MAE": other_mae,

            "ETR_Median_AE": etr_median_ae,

            "Other_Model_Median_AE": other_median_ae,

            "ETR_MAE_Reduction_pct": mae_reduction,

            "Median_Paired_Error_Difference":
                median_paired_difference

        })


# ------------------------------------------------------------
# 3. CREATE RESULTS TABLE
# ------------------------------------------------------------

practical_df = pd.DataFrame(practical_results)

print("\n" + "=" * 100)
print("PRACTICAL ERROR COMPARISON")
print("=" * 100)

print(
    practical_df.round(6).to_string(index=False)
)


# In[ ]:




