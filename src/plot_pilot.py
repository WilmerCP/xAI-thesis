# -*- coding: utf-8 -*-
"""Figures of the pilot experiment, drawn from the CSV files in results/pilot.

Usage (from the repository root):  python src/plot_pilot.py [en|tr]
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join("results", "pilot")
T = {
    "en": {"seeds": "LIME\n10 seeds", "noise": "noise", "jac": "Jaccard similarity (top-5)",
           "cats": ["top-3", "3 random", "top-3 +\ncorrelated", "random group\n(same size)"],
           "drop": "drop in predicted-class\nprobability", "scaled": "scaled importance", "suffix": ""},
    "tr": {"seeds": "LIME\n10 tohum", "noise": "gürültü", "jac": "Jaccard benzerliği (ilk 5)",
           "cats": ["ilk 3", "rastgele 3", "ilk 3 +\nilişkili grup", "aynı boyutta\nrastgele grup"],
           "drop": "tahmin edilen sınıf\nolasılığındaki düşüş", "scaled": "ölçeklenmiş önem", "suffix": "_tr"},
}


def pct(v, lang):
    s = f"{v:.0%}"
    return "%" + s[:-1] if lang == "tr" else s


def make_figures(lang="en"):
    t = T[lang]
    per = pd.read_csv(os.path.join(OUT, "pilot_per_sample.csv"))
    noise = pd.read_csv(os.path.join(OUT, "pilot_noise.csv"))
    ex = pd.read_csv(os.path.join(OUT, "pilot_example.csv"))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    data, labels, kinds = [per.lime_rerun_jaccard], [t["seeds"]], ["LIME"]
    for lvl, g in noise.groupby("noise"):
        k = g[g.kept]
        data += [k.shap_jaccard, k.lime_jaccard]
        labels += [f"SHAP\n{t['noise']} {pct(lvl, lang)}", f"LIME\n{t['noise']} {pct(lvl, lang)}"]
        kinds += ["SHAP", "LIME"]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.55,
                    medianprops={"color": "black"})
    for b, kd in zip(bp["boxes"], kinds):
        b.set_facecolor("#4f81bd" if kd == "SHAP" else "#c0504d"); b.set_alpha(0.75)
    ax.set_ylabel(t["jac"]); ax.set_ylim(0, 1.05); ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"fig_pilot_stability{t['suffix']}.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for k, (name, col) in enumerate([("shap", "#4f81bd"), ("lime", "#c0504d")]):
        vals = [per[f"drop_{name}_top3"], per[f"drop_random3_vs_{name}"], per[f"drop_{name}_group"],
                per[f"drop_randomgroup_vs_{name}"]]
        ax.bar(np.arange(4) + (k - 0.5) * 0.38, [v.mean() for v in vals], 0.38, yerr=[v.std() for v in vals],
               capsize=2, color=col, label=name.upper(), alpha=0.85)
    ax.set_xticks(range(4)); ax.set_xticklabels(t["cats"]); ax.set_ylabel(t["drop"])
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig_pilot_fidelity{t['suffix']}.png"), dpi=200); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    for ax, col_name, title, col in [(axs[0], "shap", "SHAP", "#4f81bd"), (axs[1], "lime", "LIME", "#c0504d")]:
        v = ex[col_name] / ex[col_name].abs().max()
        ax.barh(range(len(ex)), v, color=[col if x > 0 else "#999999" for x in v])
        ax.axvline(0, color="k", lw=0.6); ax.set_title(title, fontsize=9); ax.set_xlabel(t["scaled"])
    axs[0].set_yticks(range(len(ex))); axs[0].set_yticklabels(ex.feature, fontsize=7); axs[0].invert_yaxis()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"fig_pilot_example{t['suffix']}.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    make_figures(sys.argv[1] if len(sys.argv) > 1 else "en")
