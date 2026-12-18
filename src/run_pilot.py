# -*- coding: utf-8 -*-
"""Pilot experiment (week 13): one dataset, one model, one seed.

Main pilot: Breast Cancer Wisconsin, Random Forest, seed 0, 50 stratified test samples.
It runs every metric once to check that the experiment code works:
  consistency  - top-5 overlap, top-1 agreement, sign agreement, Spearman rank correlation
  stability    - LIME with 10 random seeds; input noise 1%, 3%, 5% (samples whose class changes are counted and removed)
  fidelity     - drop in the predicted-class probability after replacing the top-3 features with the training mean,
                 compared with 3 random features; also with the correlated features (|r| >= 0.9) replaced together
  run time     - seconds per explanation
Check of the synthetic fidelity metric: synthetic data, both models, x1-x3 recovery.

Usage (from the repository root):  python src/run_pilot.py
Outputs: results/pilot/*.csv and results/pilot/*.png
"""
import os, sys, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_dataset
from models import build_model
from explain import (ShapExplainer, LimeExplainer, top_k, jaccard, mean_pairwise_jaccard,
                     add_noise, replace_with_mean)
from plot_pilot import make_figures

warnings.filterwarnings("ignore")
OUT = os.path.join("results", "pilot")
SEED, N_EXPLAIN, K, K_FID = 0, 50, 5, 3
LIME_SEEDS = list(range(10))
NOISE_LEVELS = [0.01, 0.03, 0.05]
N_RANDOM = 10            # random feature draws per sample in the fidelity test
CORR_LIMIT = 0.9


def pick_samples(d, n, seed):
    idx = np.arange(len(d["y_test"]))
    chosen, _ = train_test_split(idx, train_size=n, stratify=d["y_test"], random_state=seed)
    return np.sort(chosen)


def prob_of(pipe, x_row, cls):
    return pipe.predict_proba(x_row)[0, cls]


def corr_group(feature_idx, corr):
    """The features plus every feature with |r| >= CORR_LIMIT to one of them."""
    group = set(feature_idx)
    for i in feature_idx:
        group |= set(np.where(corr[i] >= CORR_LIMIT)[0].tolist())
    return sorted(group)


def main_pilot():
    d = load_dataset("breast_cancer", SEED)
    pipe = build_model("rf", d["numeric"], d["categorical"], SEED).fit(d["X_train"], d["y_train"])
    Xtr, Xte = d["X_train"], d["X_test"]
    means, ranges = Xtr.mean(), (Xtr.max() - Xtr.min()).to_numpy()
    corr = Xtr.corr().abs().to_numpy()
    nf = Xtr.shape[1]
    samples = pick_samples(d, N_EXPLAIN, SEED)

    sh = ShapExplainer(pipe, "rf", Xtr)
    limes = {s: LimeExplainer(pipe, Xtr, d["class_names"], seed=s) for s in LIME_SEEDS}
    rng = np.random.default_rng(SEED)

    rows, noise_rows, examples = [], [], {}
    for n, i in enumerate(samples):
        x = Xte.iloc[[i]]
        pred = int(pipe.predict(x)[0]); p0 = prob_of(pipe, x, pred)
        s_imp, s_t = sh.explain(x)
        l_runs = [limes[s].explain(x, num_features=nf) for s in LIME_SEEDS]
        l_imp, l_t = l_runs[0]
        s5, l5 = top_k(s_imp, K), top_k(l_imp, K)
        common = s5 & l5
        sign = np.mean([np.sign(s_imp[j]) == np.sign(l_imp[j]) for j in common]) if common else np.nan
        r = {"sample": int(i), "true": int(d["y_test"][i]), "pred": pred, "p_pred": p0,
             "top5_overlap": len(common), "top1_agree": int(top_k(s_imp, 1) == top_k(l_imp, 1)),
             "sign_agree_common": sign, "spearman": spearmanr(np.abs(s_imp), np.abs(l_imp)).statistic,
             "lime_rerun_jaccard": mean_pairwise_jaccard([top_k(imp, K) for imp, _ in l_runs]),
             "time_shap_s": s_t, "time_lime_s": l_t}
        # fidelity: drop in predicted-class probability
        for name, imp in [("shap", s_imp), ("lime", l_imp)]:
            top3 = sorted(top_k(imp, K_FID))
            grp = corr_group(top3, corr)
            r[f"drop_{name}_top3"] = p0 - prob_of(pipe, replace_with_mean(x, top3, means), pred)
            r[f"drop_{name}_group"] = p0 - prob_of(pipe, replace_with_mean(x, grp, means), pred)
            r[f"group_size_{name}"] = len(grp)
            rnd3, rndg = [], []
            for _ in range(N_RANDOM):
                rnd3.append(p0 - prob_of(pipe, replace_with_mean(x, rng.choice(nf, K_FID, replace=False), means), pred))
                rndg.append(p0 - prob_of(pipe, replace_with_mean(x, rng.choice(nf, len(grp), replace=False), means), pred))
            r[f"drop_random3_vs_{name}"] = float(np.mean(rnd3))
            r[f"drop_randomgroup_vs_{name}"] = float(np.mean(rndg))
        # stability under input noise
        for lvl in NOISE_LEVELS:
            xn = add_noise(x, lvl, ranges, rng)
            kept = int(pipe.predict(xn)[0]) == pred
            nr = {"sample": int(i), "noise": lvl, "kept": kept}
            if kept:
                nr["shap_jaccard"] = jaccard(s5, top_k(sh.explain(xn)[0], K))
                nr["lime_jaccard"] = jaccard(l5, top_k(limes[0].explain(xn, num_features=nf)[0], K))
            noise_rows.append(nr)
        rows.append(r)
        examples[int(i)] = (s_imp, l_imp)
        print(f"\rsample {n + 1}/{len(samples)}", end="", flush=True)
    print()
    per = pd.DataFrame(rows); noise = pd.DataFrame(noise_rows)
    per.round(5).to_csv(os.path.join(OUT, "pilot_per_sample.csv"), index=False)
    noise.round(5).to_csv(os.path.join(OUT, "pilot_noise.csv"), index=False)
    return d, pipe, per, noise, examples


def synthetic_check():
    """x1, x2 and x3 among the top-3 features, for both models on the synthetic data."""
    rows = []
    for m in ["logreg", "rf"]:
        d = load_dataset("synthetic", SEED)
        pipe = build_model(m, d["numeric"], d["categorical"], SEED).fit(d["X_train"], d["y_train"])
        sh, li = ShapExplainer(pipe, m, d["X_train"]), LimeExplainer(pipe, d["X_train"], d["class_names"], SEED)
        truth = {0, 1, 2}
        for i in pick_samples(d, N_EXPLAIN, SEED):
            x = d["X_test"].iloc[[i]]
            s3, l3 = top_k(sh.explain(x)[0], 3), top_k(li.explain(x, num_features=10)[0], 3)
            rows.append({"model": m, "sample": int(i), "shap_all3": int(s3 == truth), "lime_all3": int(l3 == truth),
                         "shap_n_true": len(s3 & truth), "lime_n_true": len(l3 & truth)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "pilot_synthetic_fidelity.csv"), index=False)
    return df


def summarize(per, noise, syn):
    def ms(s): return f"{s.mean():.3f} ± {s.std():.3f}"
    lines = [("Top-5 overlap (0-5)", ms(per.top5_overlap)),
             ("Top-1 agreement (%)", f"{per.top1_agree.mean() * 100:.0f}"),
             ("Sign agreement in common top-5 features (%)", f"{per.sign_agree_common.mean() * 100:.0f}"),
             ("Spearman correlation of |importance|", ms(per.spearman)),
             ("LIME 10-seed Jaccard (top-5)", ms(per.lime_rerun_jaccard))]
    for lvl, g in noise.groupby("noise"):
        k = g[g.kept]
        lines += [(f"Noise {lvl:.0%}: samples removed (class changed)", f"{(~g.kept).sum()} / {len(g)}"),
                  (f"Noise {lvl:.0%}: SHAP Jaccard", ms(k.shap_jaccard)),
                  (f"Noise {lvl:.0%}: LIME Jaccard", ms(k.lime_jaccard))]
    for name in ["shap", "lime"]:
        lines += [(f"Fidelity {name.upper()}: prob. drop, top-3", ms(per[f"drop_{name}_top3"])),
                  (f"Fidelity {name.upper()}: prob. drop, 3 random", ms(per[f"drop_random3_vs_{name}"])),
                  (f"Fidelity {name.upper()}: prob. drop, top-3 + correlated group", ms(per[f"drop_{name}_group"])),
                  (f"Fidelity {name.upper()}: prob. drop, random group of same size", ms(per[f"drop_randomgroup_vs_{name}"])),
                  (f"Fidelity {name.upper()}: mean group size", f"{per[f'group_size_{name}'].mean():.1f}")]
    lines += [("Time per explanation, SHAP (ms)", f"{per.time_shap_s.mean() * 1000:.1f}"),
              ("Time per explanation, LIME (ms)", f"{per.time_lime_s.mean() * 1000:.1f}")]
    for m, g in syn.groupby("model"):
        lines += [(f"Synthetic {m}: x1-x3 all in top-3, SHAP (%)", f"{g.shap_all3.mean() * 100:.0f}"),
                  (f"Synthetic {m}: x1-x3 all in top-3, LIME (%)", f"{g.lime_all3.mean() * 100:.0f}")]
    s = pd.DataFrame(lines, columns=["metric", "value"])
    s.to_csv(os.path.join(OUT, "pilot_summary.csv"), index=False)
    print(s.to_string(index=False))


def save_example(d, per, examples):
    """'Same decision, two explanations': the sample with the lowest top-5 overlap."""
    i = int(per.sort_values(["top5_overlap", "spearman"]).iloc[0]["sample"])
    s_imp, l_imp = examples[i]
    idx = sorted(top_k(s_imp, 6) | top_k(l_imp, 6), key=lambda j: -abs(s_imp[j]))
    pd.DataFrame({"sample": i, "feature": np.array(d["feature_names"])[idx],
                  "shap": s_imp[idx], "lime": l_imp[idx]}).to_csv(os.path.join(OUT, "pilot_example.csv"), index=False)
    return i


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    d, pipe, per, noise, examples = main_pilot()
    syn = synthetic_check()
    summarize(per, noise, syn)
    ex = save_example(d, per, examples)
    make_figures("en"); make_figures("tr")
    print("example sample:", ex, per.set_index("sample").loc[ex, ["top5_overlap", "spearman", "pred", "p_pred"]].to_dict())
