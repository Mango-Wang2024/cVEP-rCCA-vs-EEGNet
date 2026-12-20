"""Method figure (paradigm, rCCA, EEGNet, experimental design), drawn from real data of one person.

Usage: python experiments/plot_method.py --data data/raw
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import sys
import tomllib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvep.common import subject_data
from cvep.decoders import get_rcca_model, upsample_codes
from cvep.eegnet import fit_eegnet, make_windows
from cvep.load_thielen import CHANNELS

BLUE, ORANGE, GREEN, GREY, DARK, LIGHT = "#27496D", "#1B9E8A", "#8E7CC3", "#A9B4C2", "#222222", "#eef1f4"  # ORANGE holds the EEGNet colour (teal)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "font.family": ["Liberation Sans", "DejaVu Sans"]})


def clean(a, left=True, bottom=True):
    a.spines[["top", "right"]].set_visible(False)
    a.spines["left"].set_visible(left); a.spines["bottom"].set_visible(bottom)
    if not left: a.set_yticks([])
    if not bottom: a.set_xticks([])


def arrow(fig, a, b, text=None, gap=0.047):
    """Arrow in figure coordinates from the right edge of axes a to the left edge of axes b."""
    pa, pb = a.get_position(), b.get_position()
    y = (max(pa.y0, pb.y0) + min(pa.y1, pb.y1)) / 2
    fig.add_artist(FancyArrowPatch((pa.x1 + 0.008, y), (pb.x0 - gap, y), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=9, lw=0.9, color=DARK))
    if text:
        fig.text((pa.x1 + 0.008 + pb.x0 - gap) / 2, y + 0.008, text, ha="center", fontsize=6.5, color=DARK)


def panel_letter(fig, ax, letter, title):
    p = ax.get_position()
    fig.text(0.012, p.y1 + 0.043, letter, fontsize=13, fontweight="bold", va="bottom")
    fig.text(0.035, p.y1 + 0.0445, title, fontsize=9.5, fontweight="bold", va="bottom")


def corr_bars(a, rho, cued, color, title):
    cols = [color if i == cued else "#c9cfd6" for i in range(len(rho))]
    a.bar(np.arange(1, len(rho) + 1), rho, color=cols, width=0.8)
    a.annotate("highest\n= decision", (int(np.argmax(rho)) + 1, rho.max()), (int(np.argmax(rho)) + 4.5, rho.max() * 0.82),
               fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.5), va="center")
    a.axhline(0, color=DARK, lw=0.5)
    a.set_xticks([1, 5, 10, 15, 19]); a.set_xlabel("Candidate code (1 to 19)"); a.set_ylabel("Correlation")
    a.set_title(title); clean(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw"); ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--subject", default="sub-01")
    args = ap.parse_args()
    cfg = tomllib.load(open("configs/paper.toml", "rb"))
    fs, seg = cfg["sfreq"], 4.2
    n = int(seg * fs)

    # ---- real data and fitted models of one person (calibration blocks 1-4, one test trial of block 5)
    X, y, block, V = subject_data(args.data, args.cache, args.subject, cfg)
    trn, i = block != 5, np.where(block == 5)[0][3]
    x, cued = X[i][:, :n], int(y[i])
    t = np.arange(n) / fs
    rcca = get_rcca_model(cfg, upsample_codes(V, fs)).fit(X[trn][:, :, :n], y[trn])
    w, r = rcca.w_[:, 0], rcca.r_[:, 0]
    if np.corrcoef(x.T @ w, np.tile(rcca.Tw_[cued, 0], 2)[:n])[0, 1] < 0:
        w, r = -w, -r
    filtered = x.T @ w
    template = np.tile(rcca.Tw_[cued, 0], 2)[:n]
    rho_rcca = rcca.decision_function(X[i:i + 1, :, :n])[0]
    net = fit_eegnet(X[trn][:, :, :n], y[trn], fs, V, 40)
    W, n_frames = make_windows(X[i:i + 1, :, :n], fs)
    net.eval()
    with torch.no_grad():
        logits = net(torch.from_numpy(W[0])).numpy()
    codes = V[:, np.arange(n_frames) % 126].astype(float)
    z = lambda a: (a - a.mean(-1, keepdims=True)) / (a.std(-1, keepdims=True) + 1e-12)
    rho_net = (z(logits[None]) @ z(codes).T)[0] / n_frames

    fig = plt.figure(figsize=(12.5, 12.2), dpi=200)
    rows = fig.add_gridspec(4, 1, height_ratios=[1.0, 1.0, 1.0, 0.72], hspace=0.72, left=0.045, right=0.985, top=0.94, bottom=0.03)

    # ================= a  paradigm and data
    g = rows[0].subgridspec(1, 3, width_ratios=[0.8, 1.5, 1.7], wspace=0.28)
    a1, a2, a3 = (fig.add_subplot(g[k]) for k in range(3))
    for k in range(20):
        rr, cc = divmod(k, 5)
        excluded, is_cued = k == 19, k == cued
        a1.add_patch(Rectangle((cc, 3 - rr), 0.86, 0.86, fc="white" if excluded else (DARK if is_cued else "#E3E7EC"),
                               ec=GREY, lw=0.6, ls="--" if excluded else "-"))
        a1.text(cc + 0.43, 3 - rr + 0.43, "" if excluded else str(k + 1), ha="center", va="center", fontsize=7,
                color="white" if is_cued else DARK, fontweight="bold" if is_cued else "normal")
    a1.set_xlim(-0.15, 5); a1.set_ylim(-0.75, 4.05); a1.set_aspect("equal"); a1.axis("off")
    a1.set_title("Screen: 19 flickering targets")
    a1.text(2.43, -0.42, "dark = target the person is told to look at\n(the label). Dashed = code excluded as in the paper.",
            ha="center", va="top", fontsize=6.3, color=DARK)

    show = [cued] + [k for k in range(19) if k != cued][:5]
    for row, k in enumerate(show):
        a2.imshow(V[k][None, :], aspect="auto", cmap="gray", vmin=0, vmax=1, extent=(0, 2.1, row + 0.82, row + 0.1))
        a2.add_patch(Rectangle((0, row + 0.1), 2.1, 0.72, fill=False, ec=DARK if k == cued else GREY, lw=1.6 if k == cued else 0.5))
    a2.set_yticks(np.arange(len(show)) + 0.46, [f"code {k + 1}" for k in show]); a2.set_ylim(len(show), 0)
    a2.get_yticklabels()[0].set_fontweight("bold")
    a2.set_xlabel("Time (s)"); a2.set_title("Each target flickers with its own binary code\n(white = on, black = off; 126 bits at 60 Hz = 2.1 s per cycle)")
    clean(a2, left=False); a2.tick_params(left=False)

    sc = 3.5 * np.median(x.std(1))
    for c in range(8):
        a3.plot(t, x[c] - c * sc, color=DARK, lw=0.45)
    a3.set_yticks(-np.arange(8) * sc, CHANNELS); a3.set_xlim(0, seg); a3.set_xlabel("Time (s)")
    a3.set_title("Recorded electroencephalography (EEG): 8 channels, one trial\n(band-pass 2 to 30 Hz, 120 samples per second)")
    clean(a3); a3.tick_params(left=False)
    panel_letter(fig, a1, "a", "Paradigm and data: code-modulated visual evoked potentials (c-VEP)")
    arrow(fig, a1, a2, gap=0.012); arrow(fig, a2, a3, "brain\nresponse", gap=0.03)

    # ================= b  rCCA
    g = rows[1].subgridspec(1, 4, width_ratios=[0.62, 0.95, 1.9, 1.05], wspace=0.42)
    b1, b2, b3, b4 = (fig.add_subplot(g[k]) for k in range(4))
    b1.barh(np.arange(8), w / np.abs(w).max(), color=BLUE, height=0.7); b1.axvline(0, color=DARK, lw=0.5)
    b1.set_yticks(np.arange(8), CHANNELS); b1.invert_yaxis(); b1.set_xlabel("Weight (normalised)")
    b1.set_title("Learned spatial filter\n(8 weights, one per channel)"); clean(b1)
    L = len(r) // 3
    tr = np.arange(L) / fs * 1000
    b2.plot(tr, r[:L], color=BLUE, lw=1.3, label="short flash")
    b2.plot(tr, r[L:2 * L], color=BLUE, lw=1.3, ls="--", label="long flash")
    b2.axhline(0, color=DARK, lw=0.4); b2.set_xlabel("Time after flash onset (ms)"); b2.set_ylabel("Amplitude (a.u.)")
    b2.set_title("Learned brain response to one flash\n(0.3 s = 36 samples per flash type)"); b2.legend(frameon=False, fontsize=6.5); clean(b2)
    zf = lambda a: (a - a.mean()) / a.std()
    b3.plot(t, zf(filtered), color=DARK, lw=0.6, label="spatially filtered EEG")
    b3.plot(t, zf(template), color=BLUE, lw=1.2, label=f"predicted response for code {cued + 1} = code flashes ∗ learned response")
    b3.set_xlim(0, seg); b3.set_ylim(-3.6, 5.2); b3.set_xlabel("Time (s)"); b3.set_ylabel("Amplitude (z-score)")
    b3.set_title("Prediction for one candidate code against the measured signal")
    b3.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=1); clean(b3)
    corr_bars(b4, rho_rcca, cued, BLUE, "Repeat for all 19 codes")
    panel_letter(fig, b1, "b", "Reconvolution canonical correlation analysis (rCCA): the codes are known, only the response is learned")
    pb1, pb2 = b1.get_position(), b2.get_position()
    fig.text((pb1.x1 + pb2.x0 - 0.03) / 2, (pb1.y0 + pb1.y1) / 2, "+", ha="center", va="center", fontsize=14, color=DARK)
    arrow(fig, b2, b3); arrow(fig, b3, b4)

    # ================= c  EEGNet
    g = rows[2].subgridspec(1, 4, width_ratios=[1.1, 1.95, 1.45, 1.0], wspace=0.3)
    c1, c2, c3, c4 = (fig.add_subplot(g[k]) for k in range(4))
    tt = t < 2.1
    for c in range(8):
        c1.plot(t[tt], x[c][tt] - c * sc, color=DARK, lw=0.45)
    for k, (t0, al) in enumerate([(0.5, 0.35), (0.5 + 1 / 60 * 6, 0.18), (0.5 + 1 / 60 * 12, 0.1)]):
        c1.axvspan(t0, t0 + 0.3, color=ORANGE, alpha=al, lw=0)
    c1.annotate("", (1.05, 1.6 * sc), (0.55, 1.6 * sc), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=ORANGE), annotation_clip=False)
    c1.text(0.5, 2.2 * sc, "0.3 s window, moved frame by frame", fontsize=6.5, color=ORANGE, va="bottom")
    c1.set_yticks(-np.arange(8) * sc, CHANNELS); c1.set_xlim(0, 2.1); c1.set_ylim(-7.8 * sc, 3.2 * sc); c1.set_xlabel("Time (s)")
    c1.set_title("Input: 8 channels × 36 samples\n(one window per video frame)"); clean(c1); c1.tick_params(left=False)

    c2.set_xlim(0, 10); c2.set_ylim(0, 10); c2.axis("off")
    boxes = [("Temporal\nconvolution", "8 filters\n× 16 samples", "8 maps\n8 × 36"),
             ("Spatial\nconvolution", "across the\n8 channels", "16 maps\n1 × 36"),
             ("Separable\nconvolution", "+ average\npooling", "16 maps\n1 × 3"),
             ("Linear\nlayer", "48 values\n→ 1", "bit\nscore")]
    for k, (name, what, out) in enumerate(boxes):
        x0 = 0.1 + k * 2.5
        c2.add_patch(FancyBboxPatch((x0, 3.5), 2.2, 3.6, boxstyle="round,pad=0.04,rounding_size=0.15", fc="#E8F5F2", ec=ORANGE, lw=0.9))
        c2.text(x0 + 1.1, 6.05, name, ha="center", va="center", fontsize=6.3, fontweight="bold")
        c2.text(x0 + 1.1, 4.45, what, ha="center", va="center", fontsize=6.0, color=DARK)
        c2.text(x0 + 1.1, 2.35, out, ha="center", va="center", fontsize=6.2, color=ORANGE)
        if k < 3:
            c2.annotate("", (x0 + 2.5 - 0.04, 5.3), (x0 + 2.26, 5.3), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=DARK))
    c2.text(5, 1.0, "green = output size of each step (maps × channels × samples)", ha="center", fontsize=6.2, color=ORANGE)
    c2.text(5, 8.6, "EEGNet: compact convolutional network\n(Lawhern et al. 2018, 769 trainable weights)", ha="center", fontsize=8.5)

    nshow = 108
    tf = np.arange(nshow) / 60
    c3.fill_between(tf, 0, V[cued][:nshow], step="post", color="#d9dde2", lw=0, label=f"true bits of code {cued + 1}")
    s = 1 / (1 + np.exp(-logits[:nshow]))
    c3.plot(tf, s, color=ORANGE, lw=1.0, label="EEGNet output (probability that bit = 1)")
    c3.set_xlim(0, tf[-1]); c3.set_ylim(-0.02, 1.38); c3.set_yticks([0, 0.5, 1]); c3.set_xlabel("Time (s)"); c3.set_ylabel("Bit")
    c3.set_title("Output: one predicted code bit per video frame"); c3.legend(frameon=False, fontsize=6.5, loc="upper left"); clean(c3)
    corr_bars(c4, rho_net, cued, ORANGE, "Compare with all 19 codes")
    panel_letter(fig, c1, "c", "EEGNet: nothing is given, the mapping from EEG window to code bit is learned from data")
    arrow(fig, c1, c2, gap=0.0); arrow(fig, c2, c3, gap=0.035); arrow(fig, c3, c4, gap=0.04)

    # ================= d  experimental design
    g = rows[3].subgridspec(1, 3, width_ratios=[1, 1.25, 1.25], wspace=0.12)
    d1, d2, d3 = (fig.add_subplot(g[k]) for k in range(3))
    for a in (d1, d2, d3):
        a.set_xlim(0, 10); a.set_ylim(0, 6.2); a.axis("off")
    CAL, TEST = "#D6DEE8", "#7FC4B8"

    def blocks(a, y0, colors, label, h=0.62, x0=2.6, wd=1.25):
        a.text(x0 - 0.2, y0 + h / 2, label, ha="right", va="center", fontsize=6.5)
        for k, c in enumerate(colors):
            a.add_patch(Rectangle((x0 + k * (wd + 0.1), y0), wd, h, fc=c, ec="white", lw=0.8))
            a.text(x0 + k * (wd + 0.1) + wd / 2, y0 + h / 2, f"block {k + 1}", ha="center", va="center", fontsize=6)

    d1.set_title("Experiment 1: replication", loc="left", fontweight="bold")
    for f in range(3):
        blocks(d1, 4.4 - f * 0.8, [TEST if k == 4 - f else CAL for k in range(5)], f"fold {f + 1}")
    d1.text(6.0, 2.25, "...  5 folds, each block is the test block once", ha="center", fontsize=6.5)
    d1.text(0.3, 1.75, "rCCA calibrated with 39.9 s, 126 s or all data;\ndecision after 2.1 s; compared with published values", fontsize=6.5, va="top")

    d2.set_title("Experiment 2: same person, more calibration", loc="left", fontweight="bold")
    blocks(d2, 4.4, [CAL] * 4 + [TEST], "one person")
    for k, (nn, lab) in enumerate([(5, "5 trials"), (20, "20"), (40, "40"), (76, "76 trials")]):
        d2.add_patch(Rectangle((2.6, 3.5 - k * 0.5), 5.3 * nn / 76, 0.3, fc=BLUE, alpha=0.75, lw=0))
        d2.text(2.6 + 5.3 * nn / 76 + 0.12, 3.65 - k * 0.5, lab, va="center", fontsize=6.3)
    d2.text(2.4, 2.9, "calibration\nset grows", ha="right", va="center", fontsize=6.5)
    d2.text(0.3, 1.2, "rCCA and EEGNet get the same calibration trials (first 4.2 s each)\nand the same test trials (block 5, 19 trials per person)", fontsize=6.5, va="top")

    d3.set_title("Experiment 3: new people", loc="left", fontweight="bold")
    for f in range(5):
        for p in range(30):
            test = f * 6 <= p < (f + 1) * 6
            d3.add_patch(Rectangle((1.6 + p * 0.265, 4.75 - f * 0.48), 0.22, 0.34, fc=TEST if test else CAL, lw=0))
        d3.text(1.45, 4.92 - f * 0.48, f"fold {f + 1}", ha="right", va="center", fontsize=6.3)
    d3.text(5.55, 5.35, "30 people", ha="center", fontsize=6.5)
    d3.text(0.3, 2.25, "models trained on 24 people, tested on the 6 others;\nthe new person adds 0, 5 or 20 own trials", fontsize=6.5, va="top")
    for a in (d1,):
        a.add_patch(Rectangle((0.3, 0.05), 0.5, 0.3, fc=CAL, lw=0)); a.text(0.95, 0.2, "calibration / training", va="center", fontsize=6.5)
        a.add_patch(Rectangle((4.6, 0.05), 0.5, 0.3, fc=TEST, lw=0)); a.text(5.25, 0.2, "test", va="center", fontsize=6.5)
    panel_letter(fig, d1, "d", "Experimental design (trial accuracy = share of trials where the decision equals the cued target; chance = 1/19 = 5.3 %)")

    out = Path("results/figures"); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "method_overview.png", facecolor="white")


if __name__ == "__main__":
    main()
