# -*- coding: utf-8 -*-
"""Loading and splitting the three datasets used in the project.

load_dataset(name, seed) returns the same structure for every dataset, so that the
model code and the explanation code do not depend on the dataset:
    X_train, X_test (pandas DataFrames), y_train, y_test (numpy arrays),
    numeric (list of numerical columns), categorical (list of categorical columns),
    feature_names (all columns, in order), class_names.
The split is stratified (80% train, 20% test) and depends only on `seed`.
No statistic is computed here, so nothing from the test set can leak into training.
"""
import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DATASETS = ["breast_cancer", "german_credit", "synthetic", "synthetic_noisy", "synthetic_nonlinear"]
LABEL_NOISE = 0.10       # share of flipped labels in synthetic_noisy
SYNTHETIC_SEED = 42      # the synthetic data itself is fixed; only the split changes with the run seed
TEST_SIZE = 0.2

GERMAN_COLS = ["status_checking", "duration_month", "credit_history", "purpose", "credit_amount",
               "savings", "employment_since", "installment_rate", "personal_status_sex",
               "other_debtors", "residence_since", "property", "age", "other_installment_plans",
               "housing", "existing_credits", "job", "num_liable", "telephone", "foreign_worker", "class"]


def _german():
    df = pd.read_csv(os.path.join(DATA_DIR, "german.data"), sep=r"\s+", header=None, names=GERMAN_COLS)
    y = df.pop("class").map({1: 0, 2: 1}).to_numpy()          # 0 = good, 1 = bad
    categorical = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    numeric = [c for c in df.columns if c not in categorical]
    return df, y, numeric, categorical, ["good", "bad"]


def _breast():
    d = load_breast_cancer(as_frame=True)
    X = d.data.copy()
    return X, d.target.to_numpy(), list(X.columns), [], ["malignant", "benign"]


def make_synthetic(n=1000, d=10, seed=SYNTHETIC_SEED):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = (3 * X[:, 0] + 2 * X[:, 1] - X[:, 2] > 0).astype(int)
    X = pd.DataFrame(X, columns=[f"x{i + 1}" for i in range(d)])
    return X, y


def _synthetic():
    X, y = make_synthetic()
    return X, y, list(X.columns), [], ["label 0", "label 1"]


def _synthetic_noisy():
    """Same features and rule, but 10% of the labels are flipped."""
    X, y = make_synthetic()
    rng = np.random.default_rng(SYNTHETIC_SEED + 1)
    flip = rng.choice(len(y), int(LABEL_NOISE * len(y)), replace=False)
    y = y.copy(); y[flip] = 1 - y[flip]
    return X, y, list(X.columns), [], ["label 0", "label 1"]


def _synthetic_nonlinear():
    """Label from a rule with an interaction term: 3*x1 + 2*x2 - x3 + 2*x1*x4 > 0."""
    X, _ = make_synthetic()
    a = X.to_numpy()
    y = (3 * a[:, 0] + 2 * a[:, 1] - a[:, 2] + 2 * a[:, 0] * a[:, 3] > 0).astype(int)
    return X, y, list(X.columns), [], ["label 0", "label 1"]


_LOADERS = {"breast_cancer": _breast, "german_credit": _german, "synthetic": _synthetic,
            "synthetic_noisy": _synthetic_noisy, "synthetic_nonlinear": _synthetic_nonlinear}


def load_dataset(name, seed):
    X, y, numeric, categorical, class_names = _LOADERS[name]()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)
    return {"name": name, "X_train": X_tr.reset_index(drop=True), "X_test": X_te.reset_index(drop=True),
            "y_train": y_tr, "y_test": y_te, "numeric": numeric, "categorical": categorical,
            "feature_names": list(X.columns), "class_names": class_names}
