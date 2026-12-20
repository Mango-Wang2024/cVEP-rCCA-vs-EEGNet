"""Shared helpers for the experiments: data access and saving results."""
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cvep.load_thielen import load_codes, load_subject

COLS = ["experiment", "subject", "decoder", "calib_trials", "calib_s", "decode_s", "trial", "y_true", "y_pred"]
DECODE_S = [2.1, 4.2]
TEST_BLOCK = 5


def subject_data(data, cache, subject, cfg):
    """19-class trials of one subject and the 19 codes at 60 Hz."""
    X, y, block = load_subject(data, subject, cfg, cache)
    keep = y < cfg["n_classes"]
    return X[keep], y[keep], block[keep], load_codes(data)[:cfg["n_classes"]]


def save_results(out, rows, meta, t0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    trials = pd.DataFrame(rows, columns=COLS)
    trials.to_csv(out / "trials.csv", index=False)
    trials["correct"] = trials.y_true == trials.y_pred
    keys = ["decoder", "calib_trials", "calib_s", "decode_s"]
    per_subject = trials.groupby(keys + ["subject"]).correct.mean().reset_index()
    per_subject.to_csv(out / "per_subject.csv", index=False)
    summary = per_subject.groupby(keys).correct.agg(
        mean_acc="mean", se=lambda a: a.std(ddof=1) / np.sqrt(len(a)), n_subjects="count").reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    import mne, pyntbci, scipy, sklearn, torch
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = dict(meta, runtime_s=round(time.time() - t0, 1), git_commit=commit, python=platform.python_version(),
                versions={"pyntbci": pyntbci.__version__, "torch": torch.__version__, "mne": mne.__version__,
                          "numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
                          "pandas": pd.__version__})
    json.dump(meta, open(out / "run.json", "w"), indent=2)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
