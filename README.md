# An Analysis of Explainable AI Methods in Terms of Consistency, Faithfulness, and Vulnerability to Noise

Graduation project (BIL497), Department of Computer Engineering, İstanbul Medeniyet University.

**Team:** Emre Eriş, Wilmer Jesús Cuevas Perdomo
**Advisor:** Asst. Prof. Dr. Tamer Uçar

This project compares two explanation methods, **SHAP** and **LIME**, on two real datasets and one synthetic dataset. The explanations are evaluated with three criteria:

- **Consistency:** do SHAP and LIME find the same important features for the same prediction?
- **Stability:** does the explanation stay the same when LIME is run again or when small noise is added to the input?
- **Fidelity:** does the explanation show the information that the model really uses?

## Repository structure

```
data/       German Credit data file and its description (UCI)
docs/       Literature notes
src/        Python scripts
results/    Tables and figures produced by the scripts
```

## Datasets

| Dataset | Source | Size |
|---|---|---|
| German Credit | UCI Statlog (German Credit Data), file `data/german.data` | 1000 rows, 20 attributes |
| Breast Cancer Wisconsin (Diagnostic) | Loaded from scikit-learn (`load_breast_cancer`) | 569 rows, 30 features |
| Synthetic | Generated in the code: 10 features from N(0, 1), label = 1 if 3·x1 + 2·x2 − x3 > 0 (seed 42) | 1000 rows, 10 features |
| Synthetic, label noise | Same, with 10% of the labels flipped | 1000 rows, 10 features |
| Synthetic, nonlinear | label = 1 if 3·x1 + 2·x2 − x3 + 2·x1·x4 > 0 | 1000 rows, 10 features |

## Setup

Python 3 is required.

```
pip install -r requirements.txt
```

## How to run

Run the commands from the main folder of the repository.

| Step | Command | Output |
|---|---|---|
| Exploratory data analysis | `python src/eda_report_figures.py data/german.data` | `results/eda/` |
| Baseline: 5 datasets x 2 models x 5 seeds | `python src/run_baseline.py` | `results/baseline/` |
| Pilot experiment (Breast Cancer, Random Forest, seed 0) | `python src/run_pilot.py` | `results/pilot/` |

All randomness uses fixed seeds: running a command again gives the same CSV files (only the run-time columns change).

### Code

| File | Purpose |
|---|---|
| `src/data.py` | Loads the five datasets (Breast Cancer, German Credit, synthetic, synthetic with 10% label noise, synthetic with an x1*x4 interaction term); stratified 80/20 split |
| `src/models.py` | scikit-learn Pipelines: preprocessing fitted on training data only + Logistic Regression or Random Forest |
| `src/explain.py` | SHAP and LIME explanations, timing, Jaccard similarity, input noise, feature replacement |
| `src/run_baseline.py` | Baseline experiment, mean and standard deviation over 5 seeds |
| `src/run_pilot.py`, `src/plot_pilot.py` | Pilot experiment and its figures (`python src/plot_pilot.py tr` for Turkish labels) |

### Method settings

- SHAP: `TreeExplainer` for Random Forest (`feature_perturbation="tree_path_dependent"`, no background data); `LinearExplainer` for Logistic Regression (`interventional`, training data as background, subsampled to 100 rows).
- LIME: `LimeTabularExplainer`, `num_samples=5000`, default `kernel_width` (0.75 * sqrt(number of features)), `discretize_continuous=True`.

## Status

- [x] Datasets and exploratory data analysis
- [x] Baseline setup (train/test split, scikit-learn Pipeline, Logistic Regression and Random Forest)
- [x] Experiment script (5 random seeds, mean ± standard deviation, results saved to CSV)
- [x] Pilot experiment (one dataset, one model, one seed)
- [ ] Categorical features in LIME (German Credit)
- [ ] Full experiments: consistency, stability and fidelity tests on all datasets and models
- [ ] Practitioner guide

## Data sources and licenses

- Hofmann, H. (1994). Statlog (German Credit Data) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77 (CC BY 4.0)
- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B (CC BY 4.0)
