"""rCCA and urCCA built exactly as in the live game decoder.

Copied from Mango-Wang2024/cVEP-Unity (commit 1b2aca1),
cvep_speller_env/dp-cvep-decoder/cvep_decoder/train_decoder.py:
get_rcca_model and get_zero_training_model. Only the config object is simpler,
because the original module also imports the live-streaming stack.
"""
from copy import deepcopy

import numpy as np
import pyntbci


def upsample_codes(V: np.ndarray, sfreq: int, presentation_rate: int = 60) -> np.ndarray:
    return np.repeat(V, int(sfreq / presentation_rate), axis=1)


def get_rcca_model(cfg: dict, V: np.ndarray) -> pyntbci.classifiers.rCCA:
    return pyntbci.classifiers.rCCA(
        stimulus=V,
        fs=int(cfg["sfreq"]),
        event=cfg["event"],
        onset_event=cfg["onset_event"],
        encoding_length=cfg["encoding_length_s"],
        tmin=cfg["tmin_s"],
    )


def get_zero_training_model(cfg: dict, V: np.ndarray) -> pyntbci.classifiers.urCCA:
    model = pyntbci.classifiers.urCCA(
        stimulus=V,
        fs=int(cfg["sfreq"]),
        event=cfg["event"],
        onset_event=cfg["onset_event"],
        encoding_length=cfg["encoding_length_s"],
    )
    # urCCA has no tmin argument: shift its stimulus structure matrix instead.
    shift = int(round(cfg["tmin_s"] * cfg["sfreq"]))
    if shift != 0:
        structure = np.concatenate((model.Ms, model.Mw), axis=2)
        shifted = np.zeros_like(structure)
        if shift > 0:
            shifted[:, :, shift:] = structure[:, :, :-shift]
        else:
            shifted[:, :, :shift] = structure[:, :, -shift:]
        split = model.Ms.shape[2]
        model.Ms, model.Mw = shifted[:, :, :split], shifted[:, :, split:]
    model.tmin = float(cfg["tmin_s"])
    return model


def urcca_predict_trials(model, X: np.ndarray, cumulative: bool) -> np.ndarray:
    """Decode trials in order. cumulative=False restores the model after every
    trial (as the live game does); cumulative=True keeps the winner's CCA."""
    fresh = deepcopy(model.ccas)
    yh = np.zeros(len(X), dtype=int)
    for i, x in enumerate(X):
        model.fit(x)
        yh[i] = int(model.predict())
        if cumulative:
            model.update(yh[i])
        else:
            model.ccas = deepcopy(fresh)
    return yh
