"""Load and preprocess the Thielen 2021 offline cVEP data.

Follows the authors' script scripts/analysis/offline/read_data/read_offline_data_gdf.m:
filter the continuous recording, cut 31.5 s trials at the trial-onset markers,
resample. Returns X (trials, channels, samples), y (cued target, 0-based),
block (1..5) and V (codes, classes x bits at 60 Hz).
"""
from pathlib import Path

import h5py
import mne
import numpy as np
from scipy import signal
from scipy.io import loadmat

CHANNELS = ["Fpz", "T7", "O1", "POz", "Oz", "Iz", "O2", "T8"]  # order in the GDF files
TRIAL_S = 31.5
FR = 60  # presentation rate (Hz)
SUBJECTS = [f"sub-{i:02d}" for i in range(1, 31)]
BLOCKS = [1, 2, 3, 4, 5]


def load_codes(root: Path) -> np.ndarray:
    codes = loadmat(Path(root) / "resources" / "mgold_61_6521_flip_balanced_20.mat")["codes"]
    return codes.T.astype("uint8")  # (20 classes, 126 bits)


def _load_labels(path: Path) -> np.ndarray:
    try:
        with h5py.File(path, "r") as f:
            v = f["v"][()]
    except OSError:
        v = loadmat(path)["v"]
    return np.asarray(v).ravel().astype(int) - 1


def _filter(x: np.ndarray, fs: float, cfg: dict) -> np.ndarray:
    if cfg.get("notch_hz", 0) > 0:
        b, a = signal.iirnotch(cfg["notch_hz"], Q=30, fs=fs)
        x = signal.filtfilt(b, a, x, axis=-1)
    sos = signal.butter(cfg["highpass_order"], cfg["highpass_hz"], "highpass", fs=fs, output="sos")
    x = signal.sosfiltfilt(sos, x, axis=-1)
    sos = signal.butter(cfg["lowpass_order"], cfg["lowpass_hz"], "lowpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def load_block(root: Path, subject: str, block: int, cfg: dict):
    folder = root / "sourcedata" / "offline" / subject / f"block_{block}"
    (gdf,) = sorted(folder.glob(f"{subject}_*_block_{block}_main_eeg.gdf"))
    raw = mne.io.read_raw_gdf(gdf, stim_channel="status", preload=True, verbose=False)
    fs = raw.info["sfreq"]
    events = mne.find_events(raw, verbose=False)[:, 0]
    # A marker is sent every 2.1 s inside a trial; a trial onset is the first
    # marker after a gap (same rule as the authors' MATLAB script).
    d = np.diff(events)
    onsets = events[np.r_[0, 1 + np.where((d < 1.8 * fs) | (d > 2.4 * fs))[0]]] - raw.first_samp
    data = raw.get_data(picks=range(1, 9)) * 1e6  # drop STATUS channel; microvolt
    data = _filter(data, fs, cfg)
    n = int(round(TRIAL_S * fs))
    X = np.stack([data[:, o:o + n] for o in onsets])
    X = signal.resample(X, int(round(TRIAL_S * cfg["sfreq"])), axis=-1)
    y = _load_labels(folder / "trainlabels.mat")
    if len(onsets) != 20 or len(y) != 20:
        raise RuntimeError(f"{subject} block {block}: expected 20 trials, got {len(onsets)}/{len(y)}")
    return X.astype("float32"), y


def load_subject(root, subject: str, cfg: dict, cache=None):
    """Return X, y, block for one subject (all 100 trials, chronological)."""
    root = Path(root)
    if cache is not None:
        f = Path(cache) / cfg["name"] / f"{subject}.npz"
        if f.exists():
            z = np.load(f)
            return z["X"], z["y"], z["block"]
    Xs, ys, bs = [], [], []
    for b in BLOCKS:
        X, y = load_block(root, subject, b, cfg)
        Xs.append(X); ys.append(y); bs.append(np.full(len(y), b))
    X, y, block = np.concatenate(Xs), np.concatenate(ys), np.concatenate(bs)
    if cache is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, X=X, y=y, block=block)
    return X, y, block
