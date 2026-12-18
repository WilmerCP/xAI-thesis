# -*- coding: utf-8 -*-
"""SHAP and LIME explanations and the comparison metrics.

Both methods return one importance value per original feature for the positive class (1).
Rankings use the absolute value, so for a binary model the choice of class does not change them.
Current version: numerical features only (Breast Cancer, synthetic). Categorical features
(German Credit) will be added in the spring semester.
"""
import time
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer


# ---------------------------------------------------------------- explanations
class ShapExplainer:
    """TreeExplainer for Random Forest, LinearExplainer for Logistic Regression."""

    def __init__(self, pipe, model, X_train):
        self.pipe, self.model = pipe, model
        Xt = pipe["pre"].transform(X_train)
        clf = pipe["clf"]
        self.explainer = shap.TreeExplainer(clf) if model == "rf" else shap.LinearExplainer(clf, Xt)

    def explain(self, x_row):
        """x_row: one-row DataFrame. Returns (importance per feature, seconds)."""
        t = time.perf_counter()
        sv = self.explainer.shap_values(self.pipe["pre"].transform(x_row))
        sv = np.asarray(sv)
        if sv.ndim == 3:                 # (rows, features, classes)
            sv = sv[..., 1]
        elif sv.ndim == 2 and sv.shape[0] == 2 and sv.shape[1] != 1:  # list of two classes
            sv = sv[1:2]
        return sv.reshape(-1), time.perf_counter() - t


class LimeExplainer:
    def __init__(self, pipe, X_train, class_names, seed, num_samples=5000):
        self.pipe, self.cols, self.num_samples = pipe, list(X_train.columns), num_samples
        self.explainer = LimeTabularExplainer(X_train.to_numpy(), feature_names=self.cols,
                                              class_names=class_names, mode="classification",
                                              discretize_continuous=True, random_state=seed)

    def _predict(self, arr):
        return self.pipe.predict_proba(pd.DataFrame(arr, columns=self.cols))

    def explain(self, x_row, num_features=10):
        t = time.perf_counter()
        exp = self.explainer.explain_instance(x_row.to_numpy()[0], self._predict, labels=(1,),
                                              num_features=num_features, num_samples=self.num_samples)
        sec = time.perf_counter() - t
        imp = np.zeros(len(self.cols))
        for idx, w in exp.as_map()[1]:
            imp[idx] = w
        return imp, sec


# ---------------------------------------------------------------- metrics
def top_k(importance, k):
    """Indices of the k features with the largest absolute importance."""
    return set(np.argsort(-np.abs(importance), kind="stable")[:k].tolist())


def jaccard(a, b):
    return len(a & b) / len(a | b)


def mean_pairwise_jaccard(sets):
    vals = [jaccard(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
    return float(np.mean(vals))


def add_noise(x_row, scale, ranges, rng):
    """Gaussian noise with std = scale x (feature range in the training data)."""
    noisy = x_row.copy()
    noisy.iloc[0] = x_row.iloc[0].to_numpy() + rng.normal(0, 1, x_row.shape[1]) * scale * ranges
    return noisy


def replace_with_mean(x_row, feature_idx, means):
    out = x_row.copy()
    cols = [x_row.columns[i] for i in feature_idx]
    out.loc[:, cols] = means[cols].to_numpy()
    return out
