"""Figure for Experiment 1: our pipeline vs published numbers."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path("results")
paper = pd.read_csv(R / "exp1_paper" / "summary.csv")
nodelay = pd.read_csv(R / "exp1_live_no_delay" / "summary.csv")
live = pd.read_csv(R / "exp1_live" / "summary.csv")
PUB_2021 = [85.2, 87.3, 88.0]                      # Thielen 2021, Table 1, n-train, 2.1 s
PUB_2024 = {"e1": [29, 59, 85, 96], "ec": [52, 86, 96, 97]}  # Thielen 2024, Table 1
C = {"pub": "#A9B4C2", "paper": "#27496D", "nodelay": "#1B9E8A", "live": "#8E7CC3"}

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
labels = ["39.9 s", "126 s", "39.9 min"]
x = np.arange(3)
sets = [("Published (Thielen 2021)", PUB_2021, None, C["pub"])]
for name, df, key in [("This study, 2–30 Hz band-pass, 120 Hz (as Thielen 2021)", paper, "paper"), ("This study, 6–40 Hz band-pass, 60 Hz", nodelay, "nodelay"),
                      ("This study, 6–40 Hz band-pass, 60 Hz, 0.15 s delay", live, "live")]:
    d = df[(df.decoder == "rCCA") & (df.decode_s == 2.1)].sort_values("calib_s")
    sets.append((name, d.mean_acc.values * 100, d.se.values * 100, C[key]))
w = 0.2
for i, (name, m, se, col) in enumerate(sets):
    b = ax[0].bar(x + (i - 1.5) * w, m, w, yerr=se, label=name, color=col, capsize=2, error_kw={"lw": 0.8})
    for xi, mi in zip(x + (i - 1.5) * w, m):
        ax[0].text(xi, 3, f"{mi:.0f}", ha="center", color="white", fontsize=8)
ax[0].set_xticks(x, labels); ax[0].set_xlabel("Calibration data"); ax[0].set_ylabel("Accuracy at 2.1 s (%)")
ax[0].set_title("rCCA (calibrated), 19 targets, 30 people", fontsize=10); ax[0].set_ylim(0, 100)
ax[0].legend(fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, -0.62), ncol=1, frameon=False)

for dec, pub, ls, what in [("urCCA", "e1", "-", "each trial decoded alone"), ("urCCA cumulative", "ec", "--", "learning across trials")]:
    d = paper[paper.decoder == dec].sort_values("decode_s")
    ax[1].errorbar(d.decode_s, d.mean_acc * 100, yerr=d.se * 100, color=C["paper"], ls=ls, marker="o", ms=4, capsize=2,
                   label=f"This study: {what}")
    ax[1].plot(d.decode_s, PUB_2024[pub], color=C["pub"], ls=ls, marker="s", ms=4, label=f"Published (Thielen 2024): {what}")
ax[1].axhline(100 / 19, color="#cccccc", lw=0.8); ax[1].text(31.5, 100 / 19 + 1.5, "chance", ha="right", fontsize=7, color="#888888")
ax[1].set_xscale("log"); ax[1].set_xticks([2.1, 4.2, 10.5, 31.5], ["2.1", "4.2", "10.5", "31.5"]); ax[1].minorticks_off()
ax[1].set_xlabel("EEG used per trial (s)"); ax[1].set_ylabel("Accuracy (%)"); ax[1].set_ylim(0, 100)
ax[1].set_title("urCCA (zero training)", fontsize=10)
ax[1].legend(fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, -0.62), ncol=1, frameon=False, handlelength=4.5)
for a in ax:
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#eeeeee"); a.set_axisbelow(True)
fig.tight_layout()
fig.savefig(R / "figures" / "exp1_replication.png", bbox_inches="tight", facecolor="white")
