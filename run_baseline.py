# -*- coding: utf-8 -*-
"""Baseline experiments: 3 datasets x 2 models x 5 random seeds.

Usage (from the repository root):
    python src/run_baseline.py
Writes:
    results/baseline/baseline_runs.csv     one row per dataset / model / seed
    results/baseline/baseline_summary.csv  mean and standard deviation over the seeds
The same command gives the same files on every run (all randomness uses fixed seeds).
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import DATASETS, load_dataset
from models import MODELS, build_model

SEEDS = [0, 1, 2, 3, 4]
OUT = os.path.join("results", "baseline")


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for ds in DATASETS:
        for seed in SEEDS:
            d = load_dataset(ds, seed)
            for m in MODELS:
                pipe = build_model(m, d["numeric"], d["categorical"], seed).fit(d["X_train"], d["y_train"])
                pred = pipe.predict(d["X_test"])
                proba = pipe.predict_proba(d["X_test"])[:, 1]
                rows.append({"dataset": ds, "model": m, "seed": seed,
                             "n_train": len(d["y_train"]), "n_test": len(d["y_test"]),
                             "accuracy": accuracy_score(d["y_test"], pred),
                             "f1": f1_score(d["y_test"], pred),
                             "roc_auc": roc_auc_score(d["y_test"], proba)})
    runs = pd.DataFrame(rows)
    runs.round(6).to_csv(os.path.join(OUT, "baseline_runs.csv"), index=False)
    summ = runs.groupby(["dataset", "model"])[["accuracy", "f1", "roc_auc"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().round(4).to_csv(os.path.join(OUT, "baseline_summary.csv"), index=False)
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
