"""Experiment 1: does our rCCA / urCCA pipeline reproduce the published numbers?

rCCA  : leave-one-block-out (5 blocks), calibration 39.9 s / 126 s / all training data.
urCCA : zero training, trials decoded in recording order, with and without
        cumulative learning across trials.
Scored as trial-level accuracy (predicted target vs cued target, 19 classes).

Usage: python experiments/exp1_replicate.py --config configs/paper.toml --data data/raw
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # one thread per process;
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # subjects run in parallel

import argparse
import json
import platform
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvep.decoders import get_rcca_model, get_zero_training_model, upsample_codes, urcca_predict_trials
from cvep.load_thielen import BLOCKS, SUBJECTS, load_codes, load_subject

CALIB_S = [39.9, 126.0, 2394.0]        # total calibration time, as in the paper
DECODE_S = [2.1, 4.2, 10.5, 31.5]      # 2.1 s = one code cycle = the paper's headline number


def run_subject(subject, cfg, data, cache):
    fs, n_cls = cfg["sfreq"], cfg["n_classes"]
    X, y, block = load_subject(data, subject, cfg, cache)
    keep = y < n_cls
    X, y, block = X[keep], y[keep], block[keep]
    trial = np.arange(len(y))
    V = upsample_codes(load_codes(data)[:n_cls], fs)
    rows = []

    def add(decoder, calib_s, decode_s, idx, yh):
        for i, p in zip(idx, yh):
            rows.append((cfg["name"], subject, decoder, calib_s, decode_s, block[i], trial[i], y[i], int(p)))

    # rCCA, leave one block out
    for test_block in BLOCKS:
        trn, tst = np.where(block != test_block)[0], np.where(block == test_block)[0]
        for calib in CALIB_S:
            if calib >= 2394:
                sel, n = trn, X.shape[2]
            else:  # the first training trial of every class, cut to calib / n_classes seconds
                sel = np.array([trn[y[trn] == c][0] for c in range(n_cls)])
                n = int(np.floor(calib / n_cls * fs))
            model = get_rcca_model(cfg, V).fit(X[sel][:, :, :n], y[sel])
            for dec in DECODE_S:
                add("rCCA", calib, dec, tst, model.predict(X[tst][:, :, :int(round(dec * fs))]))

    # urCCA, zero training
    for cumulative in (False, True):
        name = "urCCA cumulative" if cumulative else "urCCA"
        for dec in DECODE_S:
            model = get_zero_training_model(cfg, V)
            add(name, 0.0, dec, trial, urcca_predict_trials(model, X[:, :, :int(round(dec * fs))], cumulative))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--subjects", nargs="*", default=SUBJECTS)
    args = ap.parse_args()
    cfg = tomllib.load(open(args.config, "rb"))
    out = Path("results") / f"exp1_{cfg['name']}"
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    res = Parallel(n_jobs=args.jobs)(delayed(run_subject)(s, cfg, args.data, args.cache) for s in args.subjects)
    cols = ["config", "subject", "decoder", "calib_s", "decode_s", "block", "trial", "y_true", "y_pred"]
    trials = pd.DataFrame([r for rows in res for r in rows], columns=cols)
    trials.to_csv(out / "trials.csv", index=False)

    trials["correct"] = trials.y_true == trials.y_pred
    per_subject = trials.groupby(["decoder", "calib_s", "decode_s", "subject"]).correct.mean().reset_index()
    per_subject.to_csv(out / "per_subject.csv", index=False)
    summary = per_subject.groupby(["decoder", "calib_s", "decode_s"]).correct.agg(
        mean_acc="mean", se=lambda a: a.std(ddof=1) / np.sqrt(len(a)), n_subjects="count").reset_index()
    summary.to_csv(out / "summary.csv", index=False)

    import mne, pyntbci, scipy, sklearn
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump({
        "config": cfg, "calib_s": CALIB_S, "decode_s": DECODE_S, "subjects": args.subjects,
        "runtime_s": round(time.time() - t0, 1), "git_commit": commit, "python": platform.python_version(),
        "versions": {"pyntbci": pyntbci.__version__, "mne": mne.__version__, "numpy": np.__version__,
                     "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
    }, open(out / "run.json", "w"), indent=2)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
