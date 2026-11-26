"""Temporal Fusion Transformer, direct 72 h forecaster (phase E, track T; 25 Nov). Pure torch.

Lim et al. (2021) with the inputs of this project:
  static (observed at t0)   the X_tab columns of the image run (in-situ engineered features, coronal-hole features of
                            the U-Net, global AIA, cycle, and the CME columns that do not depend on the lead), grouped
                            into variables by name (group_of): one GRN per variable + a variable selection network
  past observed             the last seq_hours hourly ACE channels (V, logN, logT, Bt, Bz) with their masks, in 6 h
                            patches; one variable selection per step over the 5 channels -> LSTM encoder
  known future (per lead)   the CME kernels of swp.features.cme (k / kv / kd x sigma 12 / 18 / 24 h, given every 6 h of
                            lead, linearly interpolated to every lead) + calendar of the target hour (hour of day,
                            day of year, Carrington phase, lead) -> variable selection per lead -> LSTM decoder
Static enrichment, one interpretable multi-head attention (decoder steps see the encoder and the decoder up to
themselves), gated residuals, position-wise GRN, linear head -> residual vs persistence / 100 km/s per lead.
forward(..., weights=True) also returns the three variable-selection weight sets (for the strata diagnostic).
"""
import math
import re

import numpy as np
import torch
from torch import nn

PATCH = 6
CHANNELS = ("V", "logN", "logT", "Bt", "Bz")
CME_LEADS = tuple(range(6, 73, 6))
CME_FUTURE = tuple(f"{p}{s}" for p in ("k", "kv", "kd") for s in (12, 18, 24))
CALENDAR = ("hod_sin", "hod_cos", "doy_sin", "doy_cos", "car_sin", "car_cos", "lead")
CARRINGTON_D = 27.2753


def group_of(name):
    """Variable of a column: the name without its lag / offset suffix (V_lag12 -> V_lag, kmunet_cmt+1.5d ->
    kmunet_cmt, V_rot1_+24 -> V_rot1, V_6h_mean_3 -> V_6h_mean). Per-lead CME columns return None (future)."""
    if re.fullmatch(r"cme_(k|kv|kd)\d+_\+\d+", name):
        return None
    if name.startswith("cme_"):
        return "cme_static"
    g = name
    for _ in range(3):
        g2 = re.sub(r"(_lag\d+|_[+-]?\d+(\.\d+)?d?|[+-]\d+(\.\d+)?d?)$", "", g)
        if g2 == g:
            break
        g = g2
    return g or name


def layout(names):
    """-> (static groups {group: [column idx]}, future index array (len(CME_FUTURE), len(CME_LEADS)) or None)."""
    groups, fut = {}, {}
    for i, n in enumerate(names):
        g = group_of(n)
        if g is None:
            m = re.fullmatch(r"cme_(k|kv|kd)(\d+)_\+(\d+)", n)
            fut[(f"{m.group(1)}{m.group(2)}", int(m.group(3)))] = i
        else:
            groups.setdefault(g, []).append(i)
    F = None
    if fut:
        F = np.asarray([[fut[(v, l)] for l in CME_LEADS] for v in CME_FUTURE], np.int64)
    return groups, F


def interp_matrix(H=72, leads=CME_LEADS):
    """(H, len(leads)): lead tau -> linear interpolation between the sampled leads (flat before the first)."""
    A = np.zeros((H, len(leads)), np.float32)
    xs = np.asarray(leads, float)
    for t in range(1, H + 1):
        if t <= xs[0]:
            A[t - 1, 0] = 1.0
            continue
        j = min(int(np.searchsorted(xs, t)), len(xs) - 1)
        lo, hi = xs[j - 1], xs[j]
        w = (t - lo) / (hi - lo)
        A[t - 1, j - 1], A[t - 1, j] = 1 - w, w
    return A


def calendar(t0_ns, H=72):
    """(N, H, 7) calendar of the target hours t0 + lead."""
    t = (np.asarray(t0_ns, np.int64)[:, None] + np.arange(1, H + 1)[None, :] * 3_600_000_000_000) / 3.6e12   # hours
    hod = 2 * np.pi * (t % 24) / 24
    doy = 2 * np.pi * (t / 24 % 365.25) / 365.25
    car = 2 * np.pi * (t / 24 % CARRINGTON_D) / CARRINGTON_D
    lead = np.broadcast_to(np.arange(1, H + 1)[None, :] / H, t.shape)
    return np.stack([np.sin(hod), np.cos(hod), np.sin(doy), np.cos(doy), np.sin(car), np.cos(car), lead], -1).astype(np.float32)


class GLU(nn.Module):
    def __init__(self, d_in, d):
        super().__init__()
        self.lin = nn.Linear(d_in, 2 * d)

    def forward(self, x):
        a, b = self.lin(x).chunk(2, -1)
        return a * torch.sigmoid(b)


class GRN(nn.Module):
    """Gated residual network: LayerNorm(skip(x) + GLU(W2 ELU(W1 x + Wc c)))."""

    def __init__(self, d_in, d, d_out=None, d_ctx=None, dropout=0.1):
        super().__init__()
        d_out = d_out or d
        self.l1, self.l2 = nn.Linear(d_in, d), nn.Linear(d, d)
        self.ctx = nn.Linear(d_ctx, d, bias=False) if d_ctx else None
        self.glu, self.drop = GLU(d, d_out), nn.Dropout(dropout)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x, c=None):
        h = self.l1(x)
        if self.ctx is not None and c is not None:
            h = h + self.ctx(c)
        h = self.l2(nn.functional.elu(h))
        return self.norm(self.skip(x) + self.glu(self.drop(h)))


class VSN(nn.Module):
    """Variable selection: one GRN per variable (sizes `dims`), softmax weights from a GRN of all of them."""

    def __init__(self, dims, d, d_ctx=None, dropout=0.1):
        super().__init__()
        self.grns = nn.ModuleList(GRN(k, d, dropout=dropout) for k in dims)
        self.sel = GRN(sum(dims), d, len(dims), d_ctx, dropout)

    def forward(self, xs, c=None):                      # xs: list of (..., dim_i)
        w = torch.softmax(self.sel(torch.cat(xs, -1), c), -1)
        e = torch.stack([g(x) for g, x in zip(self.grns, xs)], -2)
        return (w.unsqueeze(-1) * e).sum(-2), w


class TFT(nn.Module):
    def __init__(self, group_sizes, n_future, n_past=len(CHANNELS), H=72, d=64, heads=4, dropout=0.1, seq_steps=28):
        super().__init__()
        self.H, self.d = H, d
        self.static = VSN(list(group_sizes), d, dropout=dropout)
        self.c_sel, self.c_enr, self.c_h, self.c_c = (GRN(d, d, dropout=dropout) for _ in range(4))
        self.past = VSN([2 * PATCH] * n_past, d, d, dropout)
        self.fut = VSN([1] * n_future, d, d, dropout)
        self.enc = nn.LSTM(d, d, batch_first=True)
        self.dec = nn.LSTM(d, d, batch_first=True)
        self.gate1, self.norm1 = GLU(d, d), nn.LayerNorm(d)
        self.enrich = GRN(d, d, d_ctx=d, dropout=dropout)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.gate2, self.norm2 = GLU(d, d), nn.LayerNorm(d)
        self.ff = GRN(d, d, dropout=dropout)
        self.gate3, self.norm3 = GLU(d, d), nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        L = seq_steps + H
        m = torch.zeros(L, L, dtype=torch.bool)
        m[seq_steps:, seq_steps:] = torch.triu(torch.ones(H, H, dtype=torch.bool), 1)   # decoder: causal among leads
        m[:seq_steps, seq_steps:] = True                                                 # encoder never sees leads
        self.register_buffer("mask", m)
        self.seq_steps = seq_steps

    def forward(self, xs_static, x_past, x_fut, weights=False):
        """xs_static: list of (B, n_g); x_past: (B, S, n_past, 2 * PATCH); x_fut: (B, H, n_future)."""
        s, ws = self.static(xs_static)
        cs, ce, ch, cc = self.c_sel(s), self.c_enr(s), self.c_h(s), self.c_c(s)
        S = x_past.shape[1]
        p, wp = self.past([x_past[:, :, i] for i in range(x_past.shape[2])], cs[:, None].expand(-1, S, -1))
        f, wf = self.fut([x_fut[..., i:i + 1] for i in range(x_fut.shape[-1])], cs[:, None].expand(-1, self.H, -1))
        he, state = self.enc(p, (ch[None].contiguous(), cc[None].contiguous()))
        hd, _ = self.dec(f, state)
        x = torch.cat([p, f], 1)
        h = self.norm1(x + self.gate1(torch.cat([he, hd], 1)))
        e = self.enrich(h, ce[:, None].expand(-1, h.shape[1], -1))
        a, _ = self.attn(e, e, e, attn_mask=self.mask[:h.shape[1], :h.shape[1]], need_weights=False)
        z = self.norm2(e + self.gate2(a))
        z = self.norm3(h + self.gate3(self.ff(z)))
        out = self.head(z[:, -self.H:]).squeeze(-1)
        return (out, {"static": ws, "past": wp.mean(1), "future": wf}) if weights else out


class Inputs:
    """Normalised tensors on `device`; batch(idx) -> (static list, past, future)."""

    def __init__(self, X_tab, groups, F, channels, pos, lag, seq_hours, t0_ns, stats, device, H=72):
        med, mu, sd = stats["med"], stats["mu"], stats["sd"]
        Z = np.where(np.isfinite(X_tab), X_tab, med)
        Z = np.clip((Z - mu) / sd, -8, 8).astype(np.float32)
        self.Z = torch.from_numpy(Z).to(device)
        self.groups = [torch.as_tensor(ix, device=device) for ix in groups.values()]
        n_f = len(CME_FUTURE) if F is not None else 0
        A = torch.from_numpy(interp_matrix(H)).to(device)
        if F is not None:
            raw = np.nan_to_num(np.asarray(X_tab)[:, F.ravel()].reshape(len(X_tab), *F.shape)).astype(np.float32)
            scale = np.maximum(np.abs(raw).reshape(-1, len(CME_FUTURE) * len(CME_LEADS)).max(0), 1e-6).reshape(F.shape)
            scale = stats.get("fscale", scale)
            self.fscale = scale
            fut = torch.from_numpy(raw / scale).to(device)                    # (N, n_f, leads)
            self.fut_cme = torch.einsum("nvl,hl->nhv", fut, A)                 # (N, H, n_f)
        else:
            self.fscale, self.fut_cme = None, None
        self.cal = torch.from_numpy(calendar(t0_ns, H)).to(device)
        cmu, csd = stats["cmu"], stats["csd"]
        Cn = (channels - cmu) / csd
        M = np.isfinite(Cn)
        self.ch = torch.from_numpy(np.stack([np.where(M, Cn, 0), M], -1).astype(np.float32)).to(device)   # (T, 5, 2)
        self.last = torch.from_numpy(np.asarray(pos) - lag).to(device)
        self.offs = torch.arange(-seq_hours + 1, 1, device=device)
        self.n_future = n_f + len(CALENDAR)

    def batch(self, idx):
        z = self.Z[idx]
        st = [z[:, g] for g in self.groups]
        rows = (self.last[idx][:, None] + self.offs[None, :]).clamp_min(0)
        c = self.ch[rows]                                                      # (B, L, 5, 2)
        B, L = c.shape[:2]
        past = c.view(B, L // PATCH, PATCH, c.shape[2], 2).permute(0, 1, 3, 2, 4).reshape(B, L // PATCH, c.shape[2], 2 * PATCH)
        fut = self.cal[idx] if self.fut_cme is None else torch.cat([self.fut_cme[idx], self.cal[idx]], -1)
        return st, past, fut


def fit_stats(X_tab, channels, rows_used):
    med = np.nanmedian(X_tab, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Z = np.where(np.isfinite(X_tab), X_tab, med)
    ch = channels[rows_used]
    return {"med": med, "mu": Z.mean(0), "sd": Z.std(0) + 1e-6, "cmu": np.nanmean(ch, 0), "csd": np.nanstd(ch, 0) + 1e-6}


def future_names(has_cme=True):
    return (list(CME_FUTURE) if has_cme else []) + list(CALENDAR)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


__all__ = ["TFT", "Inputs", "fit_stats", "layout", "group_of", "future_names", "interp_matrix", "calendar", "n_params",
           "math"]
