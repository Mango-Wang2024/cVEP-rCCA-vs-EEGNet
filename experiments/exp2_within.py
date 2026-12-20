"""Experiment 2: accuracy vs amount of calibration data, within one person.

For every person: calibrate on the first N trials of blocks 1-4, test on block 5.
rCCA and EEGNet get exactly the same calibration trials and the same test trials.

Usage: python experiments/exp2_within.py --data data/raw
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvep.common import DECODE_S, TEST_BLOCK, save_results, subject_data
from cvep.decoders import get_rcca_model, upsample_codes
from cvep.load_thielen import SUBJECTS

# (number of calibration trials, seconds used per trial)
CONDITIONS = [(5, 4.2), (20, 4.2), (40, 4.2), (76, 4.2), (76, 16.8)]


def run(subject, n, seg, cfg, net, data, cache):
    import torch
    torch.set_num_threads(1)
    from cvep.eegnet import fit_eegnet, make_windows, predict_trials
    fs = cfg["sfreq"]
    X, y, block, V60 = subject_data(data, cache, subject, cfg)
    cal = np.where(block != TEST_BLOCK)[0][:n]
    tst = np.where(block == TEST_BLOCK)[0]
    Xc = X[cal][:, :, :int(round(seg * fs))]

    rcca = get_rcca_model(cfg, upsample_codes(V60, fs)).fit(Xc, y[cal])
    n_frames = make_windows(Xc[:1], fs, net["window_s"])[1]
    epochs = int(np.ceil(net["train_steps"] / np.ceil(n * n_frames / net["batch"])))
    eegnet = fit_eegnet(Xc, y[cal], fs, V60, epochs, lr=net["lr"], seed=net["seed"])

    rows = []
    for dec in DECODE_S:
        Xt = X[tst][:, :, :int(round(dec * fs))]
        for name, yh in (("rCCA", rcca.predict(Xt)), ("EEGNet", predict_trials(eegnet, Xt, fs, V60))):
            rows += [("exp2", subject, name, n, round(n * seg, 1), dec, int(i), int(y[i]), int(p)) for i, p in zip(tst, yh)]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper.toml")
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--subjects", nargs="*", default=SUBJECTS)
    args = ap.parse_args()
    cfg = tomllib.load(open(args.config, "rb"))
    net = tomllib.load(open("configs/eegnet.toml", "rb"))
    t0 = time.time()
    res = Parallel(n_jobs=args.jobs)(
        delayed(run)(s, n, seg, cfg, net, args.data, args.cache) for s in args.subjects for n, seg in CONDITIONS)
    save_results("results/exp2_within", [r for rows in res for r in rows],
                 {"config": cfg, "eegnet": net, "conditions": CONDITIONS, "subjects": args.subjects}, t0)


if __name__ == "__main__":
    main()
