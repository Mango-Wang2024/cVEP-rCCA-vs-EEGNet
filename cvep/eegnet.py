"""EEGNet "Option B": a short EEG window predicts the code bit shown at that frame.

Window: 8 channels x 0.3 s starting at a video frame.  Output: one logit (bit = 1?).
Trial decision: the predicted bit sequence is correlated with every candidate code
and the best-matching code wins, so the final output is a target, like rCCA.
Architecture: EEGNet-8,2 (Lawhern et al. 2018), kernels shortened for 0.3 s windows.
"""
import numpy as np
import torch
from torch import nn

FR = 60  # frames per second


class EEGNet(nn.Module):
    def __init__(self, n_channels=8, n_samples=36, F1=8, D=2, kern1=16, kern2=8, dropout=0.25):
        super().__init__()
        F2 = F1 * D
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern1), padding="same", bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F2, (n_channels, 1), groups=F1, bias=False), nn.BatchNorm2d(F2),
            nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout))
        self.block2 = nn.Sequential(
            nn.Conv2d(F2, F2, (1, kern2), padding="same", groups=F2, bias=False),
            nn.Conv2d(F2, F2, 1, bias=False), nn.BatchNorm2d(F2),
            nn.ELU(), nn.AvgPool2d((1, 3)), nn.Dropout(dropout))
        self.head = nn.Linear(F2 * (n_samples // 4 // 3), 1)

    def forward(self, x):  # x: (batch, channels, samples)
        x = self.block2(self.block1(x[:, None]))
        return self.head(x.flatten(1))[:, 0]


def make_windows(X, fs, win_s=0.3):
    """X (trials, channels, samples of one decode segment) -> windows
    (trials, frames, channels, win) and n_frames. Each trial segment is z-scored
    per channel with its own statistics, so no information from outside the
    segment is used. Only windows that fit inside the segment are kept."""
    X = (X - X.mean(-1, keepdims=True)) / (X.std(-1, keepdims=True) + 1e-8)
    win, step = int(round(win_s * fs)), int(fs // FR)
    n_frames = (X.shape[-1] - win) // step + 1
    idx = np.arange(n_frames)[:, None] * step + np.arange(win)[None]
    return np.moveaxis(X[:, :, idx], 2, 1).astype("float32"), n_frames


def bit_targets(V60, y, n_frames):
    """Code bit at every frame for the cued code (codes repeat every 126 frames)."""
    frames = np.arange(n_frames) % V60.shape[1]
    return V60[y][:, frames].astype("float32")


def train(model, W, B, epochs, lr=1e-3, batch=256, weight_decay=1e-4, seed=0):
    """W (n, channels, win) windows, B (n,) bits."""
    torch.manual_seed(seed)
    W, B = torch.from_numpy(W), torch.from_numpy(B)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(W))
        for i in range(0, len(W), batch):
            j = perm[i:i + batch]
            if len(j) < 2:
                continue
            opt.zero_grad()
            loss_fn(model(W[j]), B[j]).backward()
            opt.step()
    return model


@torch.no_grad()
def predict_trials(model, X, fs, V60):
    """Decode trials X (trials, channels, samples): returns predicted target per trial."""
    model.eval()
    W, n_frames = make_windows(X, fs)
    logits = model(torch.from_numpy(W.reshape(-1, *W.shape[2:]))).numpy().reshape(len(X), n_frames)
    codes = V60[:, np.arange(n_frames) % V60.shape[1]].astype("float64")
    z = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-12)
    return (z(logits) @ z(codes).T).argmax(1)


def fit_eegnet(X, y, fs, V60, epochs, model=None, lr=1e-3, seed=0):
    """Train (or fine-tune, if model is given) on calibration trials X, y."""
    torch.manual_seed(seed)
    W, n_frames = make_windows(X, fs)
    B = bit_targets(V60, y, n_frames)
    if model is None:
        model = EEGNet(n_channels=X.shape[1], n_samples=W.shape[-1])
    return train(model, W.reshape(-1, *W.shape[2:]), B.reshape(-1), epochs, lr=lr, seed=seed)
