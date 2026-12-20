"""Final figure and table: rCCA vs EEGNet, within person (Exp 2) and new people (Exp 3)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R = Path("results")
C = {"rCCA": "#2f6f9f", "EEGNet": "#d08c60", "urCCA": "#4f9d8f"}
LS = {2.1: "-", 4.2: "--"}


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


t2, t3 = table("exp2_within"), table("exp3_cross")
t2.to_csv(R / "table_exp2.csv", index=False, float_format="%.4g")
t3.to_csv(R / "table_exp3.csv", index=False, float_format="%.4g")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), dpi=150)
for dec in (2.1, 4.2):
    d = t2[t2.decode_s == dec].sort_values("calib_s")
    for name in ("rCCA", "EEGNet"):
        ax[0].errorbar(d.calib_s / 60, d[name], yerr=d[name + "_se"], color=C[name], ls=LS[dec], marker="o", ms=4,
                       capsize=2, label=f"{name}, {dec} s of EEG per decision")
ax[0].set_xscale("log")
ticks = sorted(t2.calib_s.unique() / 60)
ax[0].set_xticks(ticks, [f"{t:.1f}" if t < 10 else f"{t:.0f}" for t in ticks]); ax[0].minorticks_off()
ax[0].set_xlabel("Calibration EEG from the same person (min)")
ax[0].set_title("Within person (30 people, test on block 5)", fontsize=10)

x = np.arange(3); w = 0.25
d = t3[t3.decode_s == 4.2].sort_values("calib_trials")
for i, name in enumerate(("rCCA", "EEGNet", "urCCA")):
    m, se = d[name].values, d[name + "_se"].values
    ok = ~np.isnan(m)
    ax[1].bar(x[ok] + (i - 1) * w, m[ok], w, yerr=se[ok], color=C[name], capsize=2, error_kw={"lw": 0.8}, label=name)
    for xi, mi in zip(x[ok] + (i - 1) * w, m[ok]):
        ax[1].text(xi, 9, f"{mi:.0f}", ha="center", color="white", fontsize=8)
ax[1].set_xticks(x, ["0 trials\n(models from 24 other people;\nurCCA: no training)", "5 trials (21 s)", "20 trials (84 s)"], fontsize=8)
ax[1].set_xlabel("Own data from the new person")
ax[1].set_title("New people (5 folds: 24 train, 6 test), 4.2 s of EEG per decision", fontsize=10)
for a in ax:
    a.axhline(100 / 19, color="#cccccc", lw=0.8)
    a.set_ylim(0, 100); a.set_ylabel("Accuracy (%)")
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#eeeeee"); a.set_axisbelow(True)
ax[0].legend(fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, -0.45), ncol=2, frameon=False)
ax[1].legend(fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, -0.5), ncol=3, frameon=False)
fig.tight_layout()
(R / "figures").mkdir(exist_ok=True)
fig.savefig(R / "figures" / "final_comparison.png", bbox_inches="tight", facecolor="white")
pd.set_option("display.width", 200)
print(t2.round(3).to_string(index=False)); print(t3.round(3).to_string(index=False))
