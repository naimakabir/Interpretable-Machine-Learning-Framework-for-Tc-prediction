## Overview

This release provides the full pipeline for predicting superconducting critical temperature (Tc) using a two-level stacking ensemble. Base learners (Ridge, Lasso, KNN, SVR, MLP) generate out-of-fold meta-features, which an XGBoost meta-learner combines for final prediction. SHAP analysis drives feature selection and supports model interpretability.

## Contents

- **Feature selection**: `SHAP_feature_selection.ipynb` implements SHAP-based selection on the UCI Superconductivity Dataset (21,263 compounds, 81 features).
- **Evaluation**: `evaluation/` contains statistical testing scripts.
- **External validation**: `External_validation_.ipynb` tests the trained model on 240 out-of-distribution compounds from Stanev et al.
- **Data**: `train_raw.csv`, `unique_m - Copy.csv` has raw data from UCI Superconductivity Dataset. `top50_train.csv` and `top50_test.csv` provide the training and test dataset that has been used to train and validate models. `stanev_240_unseen_compounds.csv` has 240 compound extracted from stanev's dataset to perform external validation. `stanev_top50_features.csv` has computed 50 features for 240 unseen compounds of stanev's dataset.

## Results

- Held-out test set: R² = 0.932, RMSE = 8.825 K, MAE = 4.963 K
- External validation (240 unseen compounds): R² = 0.877, RMSE = 10.556 K,  MAE = 6.626 K
