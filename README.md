# Interpretable Machine Learning Framework for *T*<sub>c</sub> Prediction

Code and data for **“Interpretable Machine Learning Framework for Predicting Critical Temperatures of Superconductors: A Stacking Ensemble Approach with SHAP Analysis.”**

The framework predicts the superconducting critical temperature (*T*<sub>c</sub>) from compositional descriptors. SHAP analysis selects 50 of 81 features. A two-level stacking ensemble then performs the regression.

## Workflow

```mermaid
flowchart LR
    A["UCI data<br>21,263 compounds, 81 features"] --> B["80/20 split"]
    B --> C["SHAP ranking with XGBoost<br>top 50 features"]
    C --> D["Base learners<br>Ridge, Lasso, KNN, SVR, MLP"]
    D -- "out-of-fold predictions" --> E["XGBoost meta-learner"]
    C -- "passthrough features" --> E
    E --> F["Held-out test<br>4,253 compounds"]
    E --> G["External validation<br>240 compounds"]
```

The meta-learner receives the out-of-fold predictions of the base learners and the 50 standardized features.

## Results

| Evaluation set | Compounds | R² | RMSE (K) | MAE (K) |
|---|---:|---:|---:|---:|
| Held-out test (UCI) | 4,253 | 0.932 | 8.826 | 4.964 |
| External validation (Stanev et al.) | 240 | 0.877 | 10.556 | 6.626 |

No external composition is identical to a UCI composition, but 16 of the 240 differ from one by less than 0.001 in every atomic fraction. The two highest-ranked features are `range_ThermalConductivity` and `range_atomic_radius`.

### Composition-grouped evaluation

The UCI data repeat compositions, so a random split puts 36.2% of test compounds in training under the same composition. `grouped_split_evaluation.py` repeats the evaluation over five seeds, with and without grouping by composition. Values are mean ± standard deviation.

| Split | Held-out R² | Held-out RMSE (K) | Held-out MAE (K) | External R² | External RMSE (K) |
|---|---:|---:|---:|---:|---:|
| Random | 0.929 ± 0.004 | 9.12 ± 0.27 | 5.07 ± 0.09 | 0.868 ± 0.005 | 10.94 ± 0.20 |
| Grouped | 0.923 ± 0.009 | 9.51 ± 0.52 | 5.33 ± 0.14 | 0.871 ± 0.011 | 10.83 ± 0.49 |

These runs are separate from the single-split results above, which use seed 42. Per-seed values are in `grouped_split_results.csv`.

### Cross-validated comparison

`nested_cv_comparison.py` repeats the SHAP ranking inside each of 10 folds of the training set (17,010 compounds), so validation compounds never influence feature selection. The baseline is our replication of Shams et al. (2023). Intervals use the Nadeau-Bengio correction for overlapping training sets.

| Comparison | Proposed (K) | Baseline (K) | Folds won | 95% CI of RMSE reduction (K) |
|---|---:|---:|---:|---|
| Full framework vs. Shams replication | 9.357 | 10.657 | 10/10 | [0.98, 1.62] |
| SHAP-only, nested selection (50 vs. 81 features, RF meta-learner) | 9.792 | 9.716 | 2/10 | [-0.24, 0.09] |
| SHAP-only, selection on all training data (50 vs. 81 features) | 9.765 | 9.716 | 3/10 | [-0.21, 0.11] |

SHAP selection removes 31 descriptors without a detectable change in accuracy. Selection on the full training set differs from nested selection by 0.026 K, so selection bias is negligible. Fold values are in `nested_cv_results.csv`.

## Repository structure

```
├── SHAP_feature_selection.ipynb      # SHAP ranking, top-50 selection, SHAP figures
├── stacking_ensemble.ipynb           # Hyperparameter search and stacking ensemble
├── grouped_split_evaluation.ipynb    # Random vs. composition-grouped splits, five seeds
├── nested_cv_comparison.ipynb        # Cross-validation with SHAP selection repeated inside each fold
├── shams_replication_check.ipynb     # Held-out RMSE of the Shams et al. replication
├── nadeau_bengio_test.ipynb          # Paired, Nadeau-Bengio and Wilcoxon tests on fold scores
├── External_validation_.ipynb        # Evaluation on unseen compounds
├── train_raw.csv                     # UCI features and measured Tc
├── unique_m.csv                      # UCI chemical compositions
├── Final_dataset_81.csv              # UCI features with chemical compositions
├── top50_train.csv                   # Training split, 50 features
├── top50_test.csv                    # Test split, 50 features
├── stanev_240_unseen_compounds.csv   # External compounds and measured Tc
├── stanev_top50_features.csv         # External compounds, 50 features
├── superconductivity_datasets.xlsx   # collected from stanev et al., source of 240 compounds for external validation
├── grouped_split_results.csv         # Per-seed results (output of the script above)
├── grouped_split_summary.csv         # Mean and standard deviation over seeds
├── nested_cv_results.csv             # Fold-wise RMSE from nested_cv_comparison.ipynb
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/naimakabir/Interpretable-Machine-Learning-Framework-for-Tc-prediction.git
cd Interpretable-Machine-Learning-Framework-for-Tc-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p models_81/tunning_50_HPO
```

The last command creates the folder for the tuned base learners. On Windows, use `mkdir models_81\tunning_50_HPO`.

## Usage

```
jupyter notebook notebooks/SHAP_Feature_selection.ipynb
jupyter notebook notebooks/stacking_ensemble.ipynb
jupyter notebook notebooks/External_validation.ipynb
jupyter notebook notebooks/grouped_split_evaluation.ipynb
jupyter notebook notebooks/nested_cv_comparison.ipynb
jupyter notebook notebooks/nadeau_bengio_test.ipynb
```

1. `stacking_ensemble.ipynb` tunes the base learners, trains the ensemble, and saves the model and scaler.
2. `External_validation_.ipynb` loads both files and evaluates the external compounds.
3. `grouped_split_evaluation.ipynb` runs the grouped-split comparison.
4. `nested_cv_comparison.ipynb` runs the cross-validated comparison (several hours on one core).

`SHAP_feature_selection.ipynb` reproduces the feature ranking and figures. It overwrites `top50_train.csv` and `top50_test.csv`. Lower-ranked features can change across library versions. To restore the published split, run `git checkout -- top50_train.csv top50_test.csv`.

Hyperparameter search and SVR training take the most time.

The trained ensemble (`stacking_model_50features.pkl`) and its scaler (`standard_scaler.pkl`) are attached to the v1.1.1 release. You can also recreate them by running `stacking_ensemble.ipynb`. Download both files into the repository root before running `External_validation_.ipynb`.

The files were created with Python 3.14.3, scikit-learn 1.8.0 and XGBoost 3.2.0. Pickle files load reliably only with matching versions, so install the packages in `requirements.txt`.

## Data sources

- **UCI Superconductivity Data.** K. Hamidieh, “A data-driven statistical model for predicting the critical temperature of a superconductor,” *Comput. Mater. Sci.* **154**, 346 (2018). The data derive from the NIMS SuperCon database.
- **External compounds.** V. Stanev *et al.*, “Machine learning modeling of superconducting critical temperature,” *npj Comput. Mater.* **4**, 29 (2018).

The datasets remain under their original licenses.

## Citation

```bibtex
@unpublished{kabir2026tc,
  author = {Kabir, Naima and Islam, Mohammed Rafiqul and Rifat, Md. Morshedus Sanbim},
  title  = {Interpretable Machine Learning Framework for Predicting Critical Temperatures
            of Superconductors: A Stacking Ensemble Approach with {SHAP} Analysis},
  note   = {Manuscript, University of Chittagong},
  year   = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE).

## Contact

Naima Kabir, Department of Physics, University of Chittagong, Chattogram-4331, Bangladesh.
