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
| Held-out test (UCI) | 4,253 | 0.932 | 8.825 | 4.963 |
| External validation (Stanev et al.) | 240 | 0.877 | 10.556 | 6.626 |

The external set shares no exact composition with the UCI data. The two highest-ranked features are `range_ThermalConductivity` and `range_atomic_radius`.

### Statistical comparison

The table reports the mean RMSE over identical 10-fold splits of the training set (17,010 compounds). The baseline is our replication of Shams et al. (2023) with 81 features.

| Comparison | Proposed (K) | Baseline (K) | Folds won | Notebook |
|---|---:|---:|---:|---|
| Full framework vs. baseline with its original hyperparameters | 10.04 | 10.66 | 10/10 | `paired_t-test.ipynb` |
| SHAP selection only (same models and hyperparameters) | 9.95 | 10.41 | 10/10 | `SHAP_improvement.ipynb` |

SHAP ranking uses the full training set before cross-validation. These fold scores may therefore carry a small selection bias. The held-out and external sets play no part in the ranking.

## Repository structure

```
├── SHAP_feature_selection.ipynb      # SHAP ranking, top-50 selection, SHAP figures
├── stacking_ensemble.ipynb           # Hyperparameter search and stacking ensemble
├── External_validation_.ipynb        # Evaluation on unseen compounds
├── evaluation/
│   ├── paired_t-test.ipynb           # Framework vs. replicated baseline
│   ├── SHAP_improvement.ipynb        # Effect of feature selection alone
│   └── ttest_results_fair_.csv       # Fold-wise RMSE values
├── train_raw.csv                     # UCI features and measured Tc
├── unique_m.csv                      # UCI chemical compositions
├── top50_train.csv                   # Training split, 50 features
├── top50_test.csv                    # Test split, 50 features
├── stanev_240_unseen_compounds.csv   # External compounds and measured Tc
├── stanev_top50_features.csv         # External compounds, 50 features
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

Start JupyterLab with `jupyter lab` and run the notebooks in this order.

1. `stacking_ensemble.ipynb` tunes the base learners, trains the ensemble, and saves the model and scaler.
2. `External_validation_.ipynb` loads both files and evaluates the external compounds.
3. For the statistical tests, first copy the inputs, then run the notebooks in `evaluation/`.

```bash
cp train_raw.csv top50_train.csv evaluation/
```

`SHAP_feature_selection.ipynb` reproduces the feature ranking and figures. It overwrites `top50_train.csv` and `top50_test.csv`. Lower-ranked features can change across library versions. To restore the published split, run `git checkout -- top50_train.csv top50_test.csv`.

Hyperparameter search and SVR training take the most time.

## Data sources

- **UCI Superconductivity Data.** K. Hamidieh, “A data-driven statistical model for predicting the critical temperature of a superconductor,” *Comput. Mater. Sci.* **154**, 346 (2018). The data derive from the NIMS SuperCon database.
- **External compounds.** V. Stanev *et al.*, “Machine learning modeling of superconducting critical temperature,” *npj Comput. Mater.* **4**, 29 (2018).

The datasets remain under their original licenses.

## Citation

```bibtex
@unpublished{kabir2026tc,
  author = {Kabir, Naima and Rifat, Md. Morshedus Sanbim and Islam, Md. Rafiqul},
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
