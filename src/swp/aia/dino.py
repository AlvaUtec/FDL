"""DINOv2 features of the AIA 193 / 211 images (9 Nov, DINO stage 1), shared by the offline extraction
(scripts/aia/dino_embed.py, scripts/aia/dino_pca.py) and the live forecast (swp.live), so both compute exactly
the same numbers.

Per target: 193 and 211 prepared as for the coronal-hole features (swp.aia.image.prep_euv), log10 intensity
scaled to [0, 1] (off-disk 0), channels (193, 211, their mean), resized to 448 x 448 (32 x 32 patches of 14 px),
ImageNet normalisation, a frozen DINOv2 ViT-S/14; three 384-d vectors: the CLS token, the mean patch token over
the disk, the mean over the central-meridian strip (|lon| < 15 deg, |lat| < 30 deg). Then the PCA of
dino_pca.py (fitted on the training targets): K components per vector -> columns dino_cls1..K, dino_mean1..K,
dino_cm1..K, which features.aia.build_features aligns at the image lags (aia.extra).
"""
from pathlib import Path

import numpy as np

from .image import prep_euv, read_fits

SIZE, PATCH = 448, 14
GRID = SIZE // PATCH                          # 32 x 32 patches
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
KINDS = ("cls", "mean", "cm")
NAME = "dinov2_vits14"


def scale(I):
    """Relative intensity -> log10 in [-1.5, 1] -> [0, 1]; off-disk / missing 0."""
    x = np.log10(np.clip(I, 10 ** -1.5, 10.0))
    x = (x + 1.5) / 2.5
    return np.where(np.isfinite(x), x, 0.0).astype(np.float32)


def prep_pair(p193, p211):
    """Paths of one target's 193 / 211 images -> dict(img 3 x n x n, disk / cm patch masks, t_obs, quality)."""
    d193, h193 = read_fits(p193)
    I193, geo, _ = prep_euv(d193, h193)
    d211, h211 = read_fits(p211)
    if d211.shape != d193.shape:
        raise ValueError("193/211 shapes differ")
    I211, _, _ = prep_euv(d211, h211, geo)
    a, b = scale(I193), scale(I211)
    img = np.stack([a, b, (a + b) / 2])
    n = img.shape[1]
    step = n // GRID                       # patch centres on the original grid (1024 / 32 = 32 px)
    c = np.arange(GRID) * step + step // 2
    lat, lon = geo[1][np.ix_(c, c)], geo[2][np.ix_(c, c)]
    disk = np.isfinite(lat)
    cm = disk & (np.abs(np.nan_to_num(lon, nan=999)) < 15) & (np.abs(np.nan_to_num(lat, nan=999)) < 30)
    q = int(h193.get("QUALITY", 0) or 0) | int(h211.get("QUALITY", 0) or 0)     # bit flags
    return {"t_obs": str(h193.get("T_OBS") or ""), "quality": q, "img": img, "disk": disk.ravel(), "cm": cm.ravel()}


def load_model(name=NAME, model_dir=None):
    """The frozen ViT. model_dir (a bundle's dino/ folder): the hub code in model_dir/repo and the weights
    model_dir/<name>_pretrain.pth, no network. Otherwise the torch hub cache (offline extraction)."""
    import torch
    if model_dir is not None:
        # the backbone builder of the hub code itself (dinov2/hub/backbones.py, the function torch.hub.load calls),
        # imported directly so that hubconf.py's other heads (depth, classifiers) and their imports are not needed
        import importlib
        import sys
        model_dir = Path(model_dir)
        repo = str(model_dir / "repo")
        if repo not in sys.path:
            sys.path.insert(0, repo)
        build = getattr(importlib.import_module("dinov2.hub.backbones"), name)
        m = build(pretrained=False)
        m.load_state_dict(torch.load(model_dir / f"{name}_pretrain.pth", map_location="cpu"), strict=True)
        return m.eval()
    local = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    m = torch.hub.load(str(local), name, source="local") if local.exists() else torch.hub.load("facebookresearch/dinov2", name)
    return m.eval()


class Embedder:
    """forward(prep_pair output) -> (cls, mean over the disk, mean over the central strip), float32 (384,) each."""

    def __init__(self, name=NAME, model_dir=None, device=None, threads=None):
        import torch
        if threads:
            torch.set_num_threads(int(threads))
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(name, model_dir).to(self.dev)
        self.mean = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)

    def forward(self, r):
        import torch.nn.functional as Fnn
        with self.torch.no_grad():
            x = self.torch.from_numpy(r["img"])[None]
            x = Fnn.interpolate(x, size=(SIZE, SIZE), mode="area")
            x = ((x - self.mean) / self.std).to(self.dev)
            f = self.model.forward_features(x)
            cls = f["x_norm_clstoken"][0].cpu().numpy()
            pt = f["x_norm_patchtokens"][0].cpu().numpy()          # (GRID * GRID, 384), row-major
        disk, cm = r["disk"], r["cm"]
        mean_d = pt[disk].mean(0) if disk.any() else np.full(pt.shape[1], np.nan)
        mean_c = pt[cm].mean(0) if cm.any() else np.full(pt.shape[1], np.nan)
        return cls, mean_d, mean_c


def raw_row(vecs):
    """(cls, mean, cm) -> {cls_i, mean_i, cm_i} as stored by dino_embed.py (float64 of the float32 values)."""
    row = {}
    for kind, v in zip(KINDS, vecs):
        row.update({f"{kind}_{i}": float(x) for i, x in enumerate(v)})
    return row


class PCA:
    """The projection of dino_pca.py (pca.npz): per kind, ((x - mu) / sd) @ comp.T, cast to float32."""

    def __init__(self, path):
        z = np.load(path)
        self.k = int(z["k"])
        self.p = {kind: (z[f"{kind}_mu"], z[f"{kind}_sd"], z[f"{kind}_comp"]) for kind in KINDS}

    def names(self):
        return [f"dino_{kind}{i + 1}" for kind in KINDS for i in range(self.k)]

    def apply(self, X, kind):
        """X (n, 384) float64 -> (n, k) float32, NaN rows where any input is not finite."""
        mu, sd, comp = self.p[kind]
        X = np.asarray(X, np.float64)
        ok = np.isfinite(X).all(1)
        P = np.full((len(X), self.k), np.nan, np.float32)
        P[ok] = ((X[ok] - mu) / sd @ comp.T).astype(np.float32)
        return P

    def row(self, vecs):
        """(cls, mean, cm) of one target -> {dino_cls1..k, dino_mean1..k, dino_cm1..k} (same order as dino_pca)."""
        out = {}
        for kind, v in zip(KINDS, vecs):
            # the offline path stores float(float32) in parquet and reads it back as float64: same here
            P = self.apply(np.asarray(v, np.float32).astype(np.float64)[None, :], kind)[0]
            out.update({f"dino_{kind}{i + 1}": float(P[i]) for i in range(self.k)})
        return out

    def empty(self):
        return {n: np.nan for n in self.names()}
