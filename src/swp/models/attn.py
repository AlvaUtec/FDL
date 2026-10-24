"""X5c: small encoder-decoder transformer with one query per lead (24 Oct 2026).

Why this design (see the to-do / Informe): images help on top of the long in-situ history (the
v4 + Ridge blend is the only thing that beats v4), the plain CNN + MLP net did not use the image
features (mixed into one MLP with ~300 in-situ columns), and the coronal-hole information fits in a
22-step central-meridian timeline. Same idea as the two-stage multimodal encoder-decoder of
arXiv:2507.17298 (history first, image branch added later).

Tokens (d_model each), all built from data available at t0 (ACE rows <= pos - lag):
  tab      1 token   in-situ engineered features (the Ridge / XGBoost / NN inputs without images)
  recent  L/6 tokens last L hours of the hourly channels (V, logN, logT, Bt, Bz + masks), 6 h patches
  rot1/2  20 tokens  the same channels one and two rotations before the target window (-24 ... +96 h
                     around t0 - 27 d and t0 - 54 d), 6 h patches
  ch       K tokens  coronal-hole area per central-meridian passage offset (one token per offset,
                     features = the extractors in cfg, e.g. kmunet and vote) + learned offset embedding
  glob     1 token   global AIA features (disk brightness, active-region proxy at their lags)
Image tokens (ch, glob) are masked out where there is no image (aia_available = 0, before 2010-05)
and in stage 1. Encoder: self-attention over all tokens (type + position embeddings). Decoder: H
learned lead queries; self-attention among them, cross-attention to the tokens, a shared linear
head -> residual vs persistence / 100 km/s. Cross-attention weights (mean over heads) are returned
on request for attribution: which tokens each lead looks at.
"""
import numpy as np
import torch
from torch import nn

PATCH = 6
ROT = 655
ROT_SPAN = (-24, 96)                       # hours around the target window, as V_rot1_* in dataset.py


class Block(nn.Module):
    """Pre-norm decoder block: query self-attention, cross-attention to memory, feed-forward."""

    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.sa = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ca = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, q, mem, mem_mask, want_attn=False):
        h = self.n1(q)
        q = q + self.drop(self.sa(h, h, h, need_weights=False)[0])
        h = self.n2(q)
        a, w = self.ca(h, mem, mem, key_padding_mask=mem_mask, need_weights=want_attn, average_attn_weights=True)
        q = q + self.drop(a)
        q = q + self.drop(self.ff(self.n3(q)))
        return q, w


class AttnNet(nn.Module):
    def __init__(self, n_tab, n_glob, n_ch_feat, n_offsets, c_in=10, seq_hours=168, H=72, d=64, heads=4,
                 enc_layers=2, dec_layers=1, ff=128, dropout=0.1):
        super().__init__()
        self.n_recent = seq_hours // PATCH
        self.n_rot = (ROT_SPAN[1] - ROT_SPAN[0]) // PATCH
        self.tab = nn.Sequential(nn.Linear(n_tab, d), nn.GELU(), nn.Linear(d, d))
        self.patch = nn.Linear(c_in * PATCH, d)
        self.glob = nn.Linear(max(n_glob, 1), d)
        self.ch = nn.Linear(2 * n_ch_feat, d)                       # values + missing masks
        self.pos_recent = nn.Parameter(torch.zeros(self.n_recent, d))
        self.pos_rot = nn.Parameter(torch.zeros(2, self.n_rot, d))
        self.pos_ch = nn.Parameter(torch.zeros(n_offsets, d))
        self.type_emb = nn.Parameter(torch.zeros(6, d))                  # tab, recent, rot1, rot2, ch, glob
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, enc_layers, enable_nested_tensor=False)
        self.queries = nn.Parameter(torch.zeros(H, d))
        self.dec = nn.ModuleList([Block(d, heads, ff, dropout) for _ in range(dec_layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        for p in (self.pos_recent, self.pos_rot, self.pos_ch, self.type_emb, self.queries):
            nn.init.normal_(p, std=0.02)
        self.image_params = list(self.glob.parameters()) + list(self.ch.parameters()) + [self.pos_ch]

    def tokens(self, xt, xs, xr1, xr2, xc, xg, img_ok):
        B = xt.shape[0]
        T = self.type_emb
        t_tab = (self.tab(xt) + T[0])[:, None]
        t_rec = self.patch(xs.reshape(B, self.n_recent, -1)) + self.pos_recent + T[1]
        t_r1 = self.patch(xr1.reshape(B, self.n_rot, -1)) + self.pos_rot[0] + T[2]
        t_r2 = self.patch(xr2.reshape(B, self.n_rot, -1)) + self.pos_rot[1] + T[3]
        t_ch = self.ch(xc) + self.pos_ch + T[4]
        t_gl = (self.glob(xg) + T[5])[:, None]
        tok = torch.cat([t_tab, t_rec, t_r1, t_r2, t_ch, t_gl], dim=1)
        n_in = 1 + self.n_recent + 2 * self.n_rot
        mask = torch.zeros(B, tok.shape[1], dtype=torch.bool, device=tok.device)
        mask[:, n_in:] = ~img_ok[:, None]                           # True = ignore (no image)
        return tok, mask

    def forward(self, xt, xs, xr1, xr2, xc, xg, img_ok, want_attn=False):
        tok, mask = self.tokens(xt, xs, xr1, xr2, xc, xg, img_ok)
        mem = self.enc(tok, src_key_padding_mask=mask)
        q = self.queries[None].expand(tok.shape[0], -1, -1)
        attn = None
        for blk in self.dec:
            q, attn = blk(q, mem, mask, want_attn)
        out = self.head(self.norm(q)).squeeze(-1)                     # (B, H)
        return (out, attn) if want_attn else out


def split_columns(names, extractors, global_prefixes):
    """Indices of: in-situ tabular columns, CH timeline columns grouped by offset, global image
    columns, and the aia_available column (or None)."""
    is_img = [any(n.startswith(f"{e}_") for e in extractors) or any(n.startswith(f"{g}_lag") for g in global_prefixes)
              or n == "aia_available" for n in names]
    tab = [i for i, f in enumerate(is_img) if not f]
    cmt = {}
    for i, n in enumerate(names):
        for e in extractors:
            if n.startswith(f"{e}_cmt"):
                cmt.setdefault(float(n.split("_cmt")[1][:-1]), {})[e] = i
    offsets = sorted(cmt)
    ch = np.array([[cmt[k].get(e, -1) for e in extractors] for k in offsets], dtype=int)   # (K, E)
    glob = [i for i, n in enumerate(names) if any(n.startswith(f"{g}_lag") for g in global_prefixes)]
    avail = names.index("aia_available") if "aia_available" in names else None
    return tab, ch, offsets, glob, avail


def fit_stats(X, channels, rows_ch, cols, img_rows):
    """Train-split normalisation for every input group (medians / means / sds)."""
    tab, ch, offsets, glob, avail = cols
    Xt = X[:, tab]
    med = np.nanmedian(Xt, axis=0)
    Zt = np.where(np.isfinite(Xt), Xt, med)
    chv = channels[rows_ch]
    s = {"med": med, "mu": Zt.mean(0), "sd": Zt.std(0) + 1e-6,
         "cmu": np.nanmean(chv, 0), "csd": np.nanstd(chv, 0) + 1e-6}
    Xi = X[img_rows]
    flat = ch.ravel()
    v = np.stack([Xi[:, j] if j >= 0 else np.full(len(Xi), np.nan) for j in flat], 1)
    s["chmu"], s["chsd"] = np.nan_to_num(np.nanmean(v, 0)), np.nan_to_num(np.nanstd(v, 0)) + 1e-6
    if glob:
        g = Xi[:, glob]
        s["gmu"], s["gsd"] = np.nan_to_num(np.nanmean(g, 0)), np.nan_to_num(np.nanstd(g, 0)) + 1e-6
    return s


class AttnInputs:
    """Normalised tensors on `device`; batches gathered by index (no ACE row after pos - lag)."""

    def __init__(self, X, channels, pos, lag, seq_hours, cols, stats, device):
        tab, ch, offsets, glob, avail = cols
        assert seq_hours % PATCH == 0
        Xt = X[:, tab]
        Zt = np.where(np.isfinite(Xt), Xt, stats["med"])
        self.xt = torch.from_numpy(np.clip((Zt - stats["mu"]) / stats["sd"], -8, 8).astype(np.float32)).to(device)
        C = (channels - stats["cmu"]) / stats["csd"]
        M = np.isfinite(C)
        self.ch = torch.from_numpy(np.concatenate([np.where(M, C, 0), M], 1).astype(np.float32)).to(device)
        K, E = ch.shape
        flat = ch.ravel()
        v = np.stack([X[:, j] if j >= 0 else np.full(len(X), np.nan) for j in flat], 1)
        m = np.isfinite(v)
        v = np.where(m, np.clip((v - stats["chmu"]) / stats["chsd"], -8, 8), 0)
        xc = np.concatenate([v.reshape(-1, K, E), m.reshape(-1, K, E)], 2).astype(np.float32)
        self.xc = torch.from_numpy(xc).to(device)
        if glob:
            g = X[:, glob]
            g = np.where(np.isfinite(g), np.clip((g - stats["gmu"]) / stats["gsd"], -8, 8), 0)
        else:
            g = np.zeros((len(X), 1))
        self.xg = torch.from_numpy(g.astype(np.float32)).to(device)
        ok = np.isfinite(X[:, avail]) & (X[:, avail] > 0.5) if avail is not None else m.any(1)
        self.img_ok = torch.from_numpy(ok).to(device)
        pos = np.array(pos, dtype=np.int64)
        self.last = torch.from_numpy(pos - lag).to(device)
        self.pos = torch.from_numpy(pos).to(device)
        self.offs_recent = torch.arange(-seq_hours + 1, 1, device=device)
        self.offs_rot = torch.arange(ROT_SPAN[0], ROT_SPAN[1], device=device)
        assert ROT_SPAN[1] - ROT <= -lag, "recurrence window would use rows after pos - lag"
        self.n_rows = self.ch.shape[0]

    def batch(self, idx, images=True):
        r = (self.last[idx][:, None] + self.offs_recent[None]).clamp_min(0)
        r1 = (self.pos[idx][:, None] + self.offs_rot[None] - ROT).clamp_min(0)
        r2 = (self.pos[idx][:, None] + self.offs_rot[None] - 2 * ROT).clamp_min(0)
        ok = self.img_ok[idx] if images else torch.zeros_like(self.img_ok[idx])
        return self.xt[idx], self.ch[r], self.ch[r1], self.ch[r2], self.xc[idx], self.xg[idx], ok
