#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ============================================================
# INDEPENDENT CST VALIDATION
# OPTUNA OPTIMIZED EXTRA TREES REGRESSOR (ETR)
# ============================================================


import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt

from sklearn.ensemble import ExtraTreesRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

import warnings
warnings.filterwarnings("ignore")


# ============================================================
# FIX RANDOMNESS
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)



# ============================================================
# 1. LOAD ORIGINAL CST TRAINING DATA
# ============================================================

train_file = r'D:\gainbandwith\Rdata.csv'

df_train = pd.read_csv(train_file)


# IMPORTANT:
# Keep EXACT same feature order as original training

X_train = df_train[
    ['LP', 'WP', 'T', 'Fr(GHz)']
]


y_train = df_train[
    ['Gain', 'Bandwidth']
]


print("Training data:")
print(X_train.shape)



# ============================================================
# 2. DEFINE OPTUNA OPTIMIZED ETR MODEL
# ============================================================

etr = ExtraTreesRegressor(

    n_estimators=2100,

    max_depth=44,

    min_samples_split=2,

    min_samples_leaf=1,

    max_features=None,

    bootstrap=False,

    random_state=SEED,

    n_jobs=-1

)



# ============================================================
# 3. TRAIN FINAL MODEL USING COMPLETE CST DATA
# ============================================================

print("\nTraining optimized ETR model...")

etr.fit(
    X_train,
    y_train
)

print("Training completed!")



# ============================================================
# 4. LOAD UNSEEN CST VALIDATION DATA
# ============================================================

valid_file = r'D:\gainbandwith\cstvalid.csv'


df_valid = pd.read_csv(valid_file)


print("\nValidation data:")
print(df_valid.shape)


print("\nColumns:")
print(df_valid.columns)



# ============================================================
# 5. PREPARE VALIDATION FEATURES
# ============================================================

# SAME ORDER AS TRAINING:
# LP, WP, T, Fr(GHz)


X_valid = pd.DataFrame({

    'LP': df_valid['lp'],

    'WP': df_valid['wp'],

    'T': df_valid['T'],

    'Fr(GHz)': df_valid['f']

})



# Actual CST values

y_valid = pd.DataFrame({

    'Gain': df_valid['Gain'],

    'Bandwidth': df_valid['BW']

})



# ============================================================
# 6. PREDICT UNSEEN CST DATA
# ============================================================


print("\nPredicting unseen CST validation data...")


y_pred = etr.predict(X_valid)


prediction = pd.DataFrame(

    y_pred,

    columns=[
        'Gain_pred',
        'Bandwidth_pred'
    ]

)


print("Prediction completed!")



# ============================================================
# 7. VALIDATION METRICS
# ============================================================


def calculate_metrics(actual, predicted, name):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )


    mape = mean_absolute_percentage_error(
        actual,
        predicted
    ) * 100


    r2 = r2_score(
        actual,
        predicted
    )


    print("\n==============================")
    print(name)
    print("==============================")

    print(f"MAE  : {mae:.5f}")
    print(f"RMSE : {rmse:.5f}")
    print(f"MAPE : {mape:.3f}%")
    print(f"R2   : {r2:.5f}")



# Gain

calculate_metrics(

    y_valid['Gain'],

    prediction['Gain_pred'],

    "GAIN VALIDATION"

)



# Bandwidth

calculate_metrics(

    y_valid['Bandwidth'],

    prediction['Bandwidth_pred'],

    "BANDWIDTH VALIDATION"

)



# ============================================================
# 8. SAVE VALIDATION RESULTS
# ============================================================


results = pd.DataFrame({

    "LP": X_valid['LP'],

    "WP": X_valid['WP'],

    "T": X_valid['T'],

    "Frequency": X_valid['Fr(GHz)'],


    "CST_Gain": y_valid['Gain'],

    "ETR_Gain": prediction['Gain_pred'],


    "CST_Bandwidth": y_valid['Bandwidth'],

    "ETR_Bandwidth": prediction['Bandwidth_pred']

})



results['Gain_Error_%'] = (

    abs(
        results['CST_Gain']
        -
        results['ETR_Gain']
    )

    /

    results['CST_Gain']

) * 100



results['Bandwidth_Error_%'] = (

    abs(
        results['CST_Bandwidth']
        -
        results['ETR_Bandwidth']
    )

    /

    results['CST_Bandwidth']

) * 100



save_path = r'D:\gainbandwith\ETR_CST_validation_results.csv'


results.to_csv(
    save_path,
    index=False
)


print("\nValidation results saved:")
print(save_path)



# ============================================================
# 9. ACTUAL VS PREDICTED VALIDATION PLOTS
# ============================================================


# ---------------- GAIN ----------------


plt.figure(figsize=(7,6))


plt.scatter(

    y_valid['Gain'],

    prediction['Gain_pred'],

    alpha=0.7

)


plt.plot(

    [
        y_valid['Gain'].min(),
        y_valid['Gain'].max()
    ],

    [
        y_valid['Gain'].min(),
        y_valid['Gain'].max()
    ],

    'r--'

)


plt.xlabel("CST Simulated Gain (dB)")

plt.ylabel("ETR Predicted Gain (dB)")


plt.title(

    f"Independent CST Validation - Gain\n"
    f"R² = {r2_score(y_valid['Gain'], prediction['Gain_pred']):.4f}"

)


plt.grid(True)

plt.show()



# ---------------- BANDWIDTH ----------------


plt.figure(figsize=(7,6))


plt.scatter(

    y_valid['Bandwidth'],

    prediction['Bandwidth_pred'],

    alpha=0.7

)



plt.plot(

    [
        y_valid['Bandwidth'].min(),
        y_valid['Bandwidth'].max()
    ],

    [
        y_valid['Bandwidth'].min(),
        y_valid['Bandwidth'].max()
    ],

    'r--'

)



plt.xlabel("CST Simulated Bandwidth")

plt.ylabel("ETR Predicted Bandwidth")



plt.title(

    f"Independent CST Validation - Bandwidth\n"
    f"R² = {r2_score(y_valid['Bandwidth'], prediction['Bandwidth_pred']):.4f}"

)


plt.grid(True)

plt.show()



print("\nValidation finished successfully!")


# In[2]:


# ============================================================
# SHAP INTERPRETABILITY ANALYSIS FOR OPTIMIZED ETR MODEL
# ============================================================

import shap
import matplotlib.pyplot as plt
import numpy as np
import os


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

save_folder = r'D:\gainbandwith\SHAP_Figures'

os.makedirs(
    save_folder,
    exist_ok=True
)



# ============================================================
# SHAP EXPLAINER
# ============================================================

explainer = shap.TreeExplainer(etr)


# Calculate SHAP values

shap_values = explainer.shap_values(X_train)



# ============================================================
# HANDLE MULTI-OUTPUT MODEL
# ============================================================

print(type(shap_values))

print(np.shape(shap_values))


# For sklearn multi-output regression:
# shap_values is usually:
# [output1, output2]



# ============================================================
# 1. SHAP SUMMARY PLOT - GAIN
# ============================================================


plt.figure(figsize=(8,6))


shap.summary_plot(

    shap_values[:,:,0],

    X_train,

    show=False

)


plt.title(
    "SHAP Summary Plot - Gain Prediction",
    fontsize=14
)


plt.tight_layout()


gain_shap_path = os.path.join(

    save_folder,

    "SHAP_Gain_Summary.png"

)


plt.savefig(

    gain_shap_path,

    dpi=600,

    bbox_inches='tight',

    format='png'

)


plt.close()



print("Gain SHAP figure saved:")
print(gain_shap_path)





# ============================================================
# 2. SHAP SUMMARY PLOT - BANDWIDTH
# ============================================================


plt.figure(figsize=(8,6))


shap.summary_plot(

    shap_values[:,:,1],

    X_train,

    show=False

)



plt.title(

    "SHAP Summary Plot - Bandwidth Prediction",

    fontsize=14

)



plt.tight_layout()



bw_shap_path = os.path.join(

    save_folder,

    "SHAP_Bandwidth_Summary.png"

)



plt.savefig(

    bw_shap_path,

    dpi=600,

    bbox_inches='tight',

    format='png'

)


plt.close()



print("Bandwidth SHAP figure saved:")
print(bw_shap_path)



print("\nSHAP analysis completed successfully!")


# In[3]:


# ============================================================
# SHAP FEATURE IMPORTANCE BAR PLOT - GAIN
# ============================================================


plt.figure(figsize=(7,5))


shap.summary_plot(

    shap_values[:,:,0],

    X_train,

    plot_type="bar",

    show=False

)


plt.title(
    "SHAP Feature Importance - Gain",
    fontsize=14
)


plt.tight_layout()


plt.savefig(

    os.path.join(
        save_folder,
        "SHAP_Gain_Feature_Importance.png"
    ),

    dpi=600,

    bbox_inches='tight'

)


plt.close()


# In[3]:


# ============================================================
# SHAP FEATURE IMPORTANCE BAR PLOT - BANDWIDTH PREDICTION
# ============================================================

import shap
import matplotlib.pyplot as plt
import os


# Folder to save figure
save_folder = r'D:\gainbandwith\SHAP_Figures'

os.makedirs(
    save_folder,
    exist_ok=True
)


# ============================================================
# SHAP EXPLAINER
# ============================================================

explainer = shap.TreeExplainer(etr)

shap_values = explainer.shap_values(X_train)


# ============================================================
# BANDWIDTH FEATURE IMPORTANCE
# ============================================================

plt.figure(figsize=(7,5))


shap.summary_plot(

    shap_values[:,:,1],   # Bandwidth output

    X_train,

    plot_type="bar",

    show=False

)


plt.title(
    "SHAP Feature Importance - Bandwidth Prediction",
    fontsize=14
)


plt.tight_layout()



# Save high quality PNG

plt.savefig(

    os.path.join(
        save_folder,
        "SHAP_Bandwidth_Feature_Importance.png"
    ),

    dpi=600,

    bbox_inches='tight',

    format='png'

)


plt.close()


print("Bandwidth SHAP feature importance saved successfully!")



# ============================================================
#  SHAP DEPENDENCE PLOTS FOR ALL FOUR INPUT FEATURES
#  OPTIMIZED EXTRA TREES REGRESSOR (ETR)
#  OUTPUTS: GAIN AND BANDWIDTH
# ============================================================

import shap
import numpy as np
import matplotlib.pyplot as plt
import os

# ------------------------------------------------------------
# 1. OUTPUT FOLDER
# ------------------------------------------------------------

save_folder = r'D:\gainbandwith\SHAP_Figures'

os.makedirs(save_folder, exist_ok=True)

# ------------------------------------------------------------
# 2. EXTRACT SHAP VALUES FOR BOTH OUTPUTS
# ------------------------------------------------------------

# Compatible with older and newer SHAP multi-output formats

if isinstance(shap_values, list):

    # Older SHAP format:
    # One array per output

    shap_gain = np.asarray(shap_values[0])
    shap_bw = np.asarray(shap_values[1])

else:

    shap_values_array = np.asarray(shap_values)

    # Expected newer format:
    # (number of samples, number of features, number of outputs)

    if shap_values_array.ndim == 3:

        shap_gain = shap_values_array[:, :, 0]
        shap_bw = shap_values_array[:, :, 1]

    else:

        raise ValueError(
            f"Unexpected SHAP array shape: "
            f"{shap_values_array.shape}"
        )

print("Gain SHAP shape:", shap_gain.shape)
print("Bandwidth SHAP shape:", shap_bw.shape)

# ------------------------------------------------------------
# 3. FEATURES AND INTERACTION COLOR FEATURES
# ------------------------------------------------------------

features_to_plot = [
    'WP',
    'LP',
    'Fr(GHz)',
    'T'
]

# Color each dependence plot using another input feature.
# This helps visually examine potential feature interactions.

interaction_features = {
    'WP': 'LP',
    'LP': 'WP',
    'Fr(GHz)': 'WP',
    'T': 'WP'
}

# Clean filenames for saving figures

filename_features = {
    'WP': 'WP',
    'LP': 'LP',
    'Fr(GHz)': 'Fr',
    'T': 'T'
}

# ------------------------------------------------------------
# 4. PREPARE THE TWO PREDICTION OUTPUTS
# ------------------------------------------------------------

outputs = {
    'Gain': shap_gain,
    'Bandwidth': shap_bw
}

# ------------------------------------------------------------
# 5. GENERATE AND SAVE ALL EIGHT DEPENDENCE PLOTS
# ------------------------------------------------------------

for output_name, output_shap in outputs.items():

    for feature in features_to_plot:

        interaction_feature = interaction_features[feature]

        plt.figure(figsize=(8, 6))

        shap.dependence_plot(
            ind=feature,
            shap_values=output_shap,
            features=X_train,
            interaction_index=interaction_feature,
            show=False
        )

        plt.title(
            f'SHAP Dependence Plot: {feature} - {output_name}',
            fontsize=13
        )

        plt.tight_layout()

        filename = (
            f'SHAP_Dependence_{output_name}_'
            f'{filename_features[feature]}.png'
        )

        output_path = os.path.join(
            save_folder,
            filename
        )

        plt.savefig(
            output_path,
            dpi=600,
            bbox_inches='tight',
            format='png'
        )

        plt.close()

        print("Saved:", output_path)

print("\nAll 8 SHAP dependence plots generated successfully!")
print("Output folder:", save_folder)


# In[ ]:




