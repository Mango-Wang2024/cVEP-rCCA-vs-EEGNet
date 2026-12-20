"""Experiment 3: new people. 5 folds: train on 24 people, test on the other 6.

For a test person, 0 / 5 / 20 of their own trials (blocks 1-4) may be used to adapt;
testing is always on their block 5.
  0 trials : pooled EEGNet, pooled rCCA, urCCA (zero training)
  5 or 20  : pooled EEGNet fine-tuned on the person's trials, rCCA fitted on the person's trials

Usage: python experiments/exp3_cross.py --data data/raw
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import copy
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvep.common import DECODE_S, TEST_BLOCK, save_results, subject_data
from cvep.decoders import get_rcca_model, get_zero_training_model, upsample_codes, urcca_predict_trials
from cvep.load_thielen import SUBJECTS

SEG = 4.2            # seconds used per trial
ADAPT = [0, 5, 20]   # trials of the new person
N_FOLDS = 5


def make_folds(seed=0):
    order = np.random.default_rng(seed).permutation(SUBJECTS)
    return [sorted(order[i::N_FOLDS].tolist()) for i in range(N_FOLDS)]


def run_fold(test_subjects, cfg, net, data, cache):
    import torch
    torch.set_num_threads(1)
    from cvep.eegnet import fit_eegnet, make_windows, predict_trials
    fs, n = cfg["sfreq"], int(round(SEG * cfg["sfreq"]))
    train_subjects = [s for s in SUBJECTS if s not in test_subjects]
    Xp, yp = [], []
    for s in train_subjects:
        X, y, _, V60 = subject_data(data, cache, s, cfg)
        Xp.append(X[:, :, :n]); yp.append(y)
    Xp, yp = np.concatenate(Xp), np.concatenate(yp)
    Vfs = upsample_codes(V60, fs)

    pooled_rcca = get_rcca_model(cfg, Vfs).fit(Xp, yp)
    n_frames = make_windows(Xp[:1], fs, net["window_s"])[1]
    epochs = int(np.ceil(net["pooled_steps"] / np.ceil(len(Xp) * n_frames / net["batch"])))
    pooled_net = fit_eegnet(Xp, yp, fs, V60, epochs, lr=net["lr"], seed=net["seed"])
    del Xp

    rows = []
    for s in test_subjects:
        X, y, block, _ = subject_data(data, cache, s, cfg)
        tst = np.where(block == TEST_BLOCK)[0]
        for k in ADAPT:
            cal = np.where(block != TEST_BLOCK)[0][:k]
            Xc = X[cal][:, :, :n]
            if k == 0:
                models = {"EEGNet": pooled_net, "rCCA": pooled_rcca}
            else:
                ep = int(np.ceil(net["finetune_steps"] / np.ceil(k * n_frames / net["batch"])))
                tuned = fit_eegnet(Xc, y[cal], fs, V60, ep, model=copy.deepcopy(pooled_net),
                                   lr=net["finetune_lr"], seed=net["seed"])
                models = {"EEGNet": tuned, "rCCA": get_rcca_model(cfg, Vfs).fit(Xc, y[cal])}
            for dec in DECODE_S:
                Xt = X[tst][:, :, :int(round(dec * fs))]
                preds = {"EEGNet": predict_trials(models["EEGNet"], Xt, fs, V60), "rCCA": models["rCCA"].predict(Xt)}
                if k == 0:
                    preds["urCCA"] = urcca_predict_trials(get_zero_training_model(cfg, Vfs), Xt, cumulative=False)
                for name, yh in preds.items():
                    rows += [("exp3", s, name, k, round(k * SEG, 1), dec, int(i), int(y[i]), int(p)) for i, p in zip(tst, yh)]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper.toml")
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    cfg = tomllib.load(open(args.config, "rb"))
    net = tomllib.load(open("configs/eegnet.toml", "rb"))
    folds = make_folds(net["seed"])
    t0 = time.time()
    res = Parallel(n_jobs=args.jobs)(delayed(run_fold)(f, cfg, net, args.data, args.cache) for f in folds)
    save_results("results/exp3_cross", [r for rows in res for r in rows],
                 {"config": cfg, "eegnet": net, "folds": folds, "adapt_trials": ADAPT, "segment_s": SEG}, t0)


if __name__ == "__main__":
    main()
