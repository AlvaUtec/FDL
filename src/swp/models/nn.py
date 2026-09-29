"""1D-CNN + MLP direct 72 h forecaster (PyTorch).

Inputs per sample:
  - tabular features (same X_tab as Ridge/XGBoost), median-imputed and standardised;
  - the last `seq_hours` hourly channels (V, logN, logT, Bt, Bz), standardised, NaN -> 0,
    plus 5 missing-value masks -> (L, 10), gathered on the fly from the hourly channel array.
Output: residual vs persistence (y_k - base) / 100 km/s, for k = 1..72.
All tensors live on the GPU; windows are built by index gathering (no copies on disk).
"""
import numpy as np
import torch
from torch import nn


class Net(nn.Module):
    def __init__(self, n_tab, c_in=10, ch=64, hidden=256, H=72, dropout=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(c_in, ch, 7, padding=3), nn.GELU(),
            nn.Conv1d(ch, ch, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(ch, ch, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(ch, ch, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool1d(1))
        self.tab = nn.Sequential(nn.Linear(n_tab, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU())
        self.head = nn.Sequential(nn.Linear(hidden + ch, hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, H))

    def forward(self, xt, xs):                   # xs: (B, L, C)
        zs = self.conv(xs.transpose(1, 2)).squeeze(-1)
        return self.head(torch.cat([self.tab(xt), zs], dim=1))


class Inputs:
    """Holds normalised tensors on `device` and builds batches by index."""

    def __init__(self, X_tab, channels, pos, lag, seq_hours, stats, device):
        med, mu, sd, cmu, csd = (stats[k] for k in ("med", "mu", "sd", "cmu", "csd"))
        Z = np.where(np.isfinite(X_tab), X_tab, med)
        Z = np.clip((Z - mu) / sd, -8, 8).astype(np.float32)
        C = (channels - cmu) / csd
        M = np.isfinite(C)
        C = np.where(M, C, 0).astype(np.float32)
        self.xt = torch.from_numpy(Z).to(device)
        self.ch = torch.from_numpy(np.concatenate([C, M.astype(np.float32)], 1)).to(device)
        self.last = torch.from_numpy(np.asarray(pos) - lag).to(device)
        self.offs = torch.arange(-seq_hours + 1, 1, device=device)

    def batch(self, idx):
        rows = self.last[idx][:, None] + self.offs[None, :]
        return self.xt[idx], self.ch[rows.clamp_min(0)]


def fit_stats(X_tab, channels, rows_used):
    med = np.nanmedian(X_tab, axis=0)
    Z = np.where(np.isfinite(X_tab), X_tab, med)
    ch = channels[rows_used]
    return {"med": med, "mu": Z.mean(0), "sd": Z.std(0) + 1e-6,
            "cmu": np.nanmean(ch, 0), "csd": np.nanstd(ch, 0) + 1e-6}
