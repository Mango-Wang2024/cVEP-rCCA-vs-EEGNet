"""Figures and tables for Experiments 2 and 3 (rCCA vs EEGNet)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R = Path("results")
C = {"rCCA": "#27496D", "EEGNet": "#1B9E8A", "urCCA": "#8E7CC3"}
CHANCE = 100 / 19


def table(exp):
    """Mean, SE and paired Wilcoxon test (rCCA vs EEGNet) per condition."""
    ps = pd.read_csv(R / exp / "per_subject.csv")
    rows = []
    for (n, cs, dec), g in ps.groupby(["calib_trials", "calib_s", "decode_s"]):
        w = g.pivot(index="subject", columns="decoder", values="correct")
        row = {"calib_trials": n, "calib_s": cs, "decode_s": dec}
        for d in w.columns:
            row[d], row[d + "_se"] = w[d].mean() * 100, w[d].std(ddof=1) / np.sqrt(len(w)) * 100
        diff = w["rCCA"] - w["EEGNet"]
        row["p_rCCA_vs_EEGNet"] = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
        rows.append(row)
    return pd.DataFrame(rows)


def style(a, ylabel=True):
    a.axhline(CHANCE, color="#bbbbbb", lw=0.8, ls=":")
    a.set_ylim(0, 100)
    if ylabel:
        a.set_ylabel("Accuracy (%)")
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#eeeeee"); a.set_axisbelow(True)


t2, t3 = table("exp2_within"), table("exp3_cross")
t2.to_csv(R / "table_exp2.csv", index=False, float_format="%.4g")
t3.to_csv(R / "table_exp3.csv", index=False, float_format="%.4g")
(R / "figures").mkdir(exist_ok=True)

# ---- Experiment 2: accuracy vs calibration data, one panel per decision length
fig, ax = plt.subplots(1, 2, figsize=(11, 4), dpi=150, sharey=True)
for a, dec in zip(ax, (2.1, 4.2)):
    d = t2[t2.decode_s == dec].sort_values("calib_s")
    x = d.calib_s / 60
    for name, dy in (("rCCA", 5), ("EEGNet", -9)):
        a.errorbar(x, d[name], yerr=d[name + "_se"], color=C[name], marker="o", ms=5, lw=2, capsize=2, label=name)
        for xi, yi in zip(x, d[name]):
            a.text(xi, yi + dy, f"{yi:.0f}", ha="center", fontsize=8, color=C[name])
    a.set_xscale("log")
    a.set_xticks(x, ["21 s", "1.4 min", "2.8 min", "5.3 min", "21 min"]); a.minorticks_off()
    a.set_xlabel("Calibration EEG from the same person")
    a.set_title(f"Decision after {dec} s of EEG", fontsize=10)
    a.text(x.iloc[-1], CHANCE + 1.5, "chance", ha="right", fontsize=7, color="#888888")
    style(a, ylabel=a is ax[0])
ax[0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.12))
fig.suptitle("Experiment 2: same person, increasing calibration data (mean ± SE, 30 people)", fontsize=11)
fig.tight_layout()
fig.savefig(R / "figures" / "exp2_within_person.png", bbox_inches="tight", facecolor="white")

# ---- Experiment 3: new people, one panel per decision length
fig, ax = plt.subplots(1, 2, figsize=(11, 4), dpi=150, sharey=True)
groups = ["No own data", "5 own trials (21 s)", "20 own trials (84 s)"]
w = 0.26
for a, dec in zip(ax, (2.1, 4.2)):
    d = t3[t3.decode_s == dec].sort_values("calib_trials")
    for g in range(3):
        names = [n for n in ("rCCA", "EEGNet", "urCCA") if not np.isnan(d[n].iloc[g])]
        for i, name in enumerate(names):
            xi = g + (i - (len(names) - 1) / 2) * w
            a.bar(xi, d[name].iloc[g], w, yerr=d[name + "_se"].iloc[g], color=C[name], capsize=2,
                  error_kw={"lw": 0.8}, label=name if g == 0 else None)
            a.text(xi, 9, f"{d[name].iloc[g]:.0f}", ha="center", color="white", fontsize=9)
    a.set_xticks(range(3), groups)
    a.set_title(f"Decision after {dec} s of EEG", fontsize=10)
    style(a, ylabel=a is ax[0])
ax[1].legend(frameon=False, loc="upper left", ncol=3, fontsize=8)
fig.suptitle("Experiment 3: people not seen in training (5 folds: 24 train, 6 test; mean ± SE, 30 people)", fontsize=11)
fig.tight_layout()
fig.savefig(R / "figures" / "exp3_new_people.png", bbox_inches="tight", facecolor="white")
