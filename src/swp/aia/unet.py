"""Learned coronal-hole segmentation (Exp X2/X4, "option B"): synoptic AIA 193 + 211 -> Inceoglu map.

The published Inceoglu et al. 2022 maps of Collin et al. 2024 (hourly 2010-06 -> 2024-06, binary,
200 x 200 crop of the solar disk; GFZ doi:10.5880/GFZ.2.7.2024.001) are the labels; the input is what we
have live: the 1024^2 synoptic 193 and 211 images (16 min latency) on the same 200 x 200 disk grid.
Small U-Net (Ronneberger et al. 2015), a few hundred k parameters: CPU inference in well under a second.

Grid: the 200 x 200 reference crop spans the disk diameter (centre 99.5, radius 100 px) with the row
order of our arrays (checked in scripts/aia/compare_collin.py: IoU 0.525 vs <= 0.15 for the flips).
"""
import numpy as np

from .image import solar_radius_px

N = 200
R = 100.0
_C = (np.arange(N) - (N - 1) / 2) / R
R_GRID = np.hypot(_C[None, :], _C[:, None]).astype(np.float32)   # r (R_sun) of each grid cell
DISK = (R_GRID < 1.0).astype(np.float32)                          # 1 on the disk, 0 off it


def _centre(hdr):
    cdelt = float(hdr.get("CDELT1", 2.4))
    x0 = float(hdr.get("CRPIX1", 512.5)) - 1 - float(hdr.get("CRVAL1", 0.0)) / cdelt
    y0 = float(hdr.get("CRPIX2", 512.5)) - 1 - float(hdr.get("CRVAL2", 0.0)) / cdelt
    return x0, y0, solar_radius_px(hdr, cdelt)


def to_grid(img, hdr, sub=4):
    """1024^2 image (NaN off-disk allowed) -> 200 x 200 disk grid, mean of sub x sub samples per cell
    (NaN-aware). Cells outside the disk come out NaN."""
    x0, y0, rp = _centre(hdr)
    o = (np.arange(sub) + 0.5) / sub - 0.5
    u = ((np.arange(N)[:, None] + o[None, :]).ravel() - (N - 1) / 2) / R
    X = np.clip(np.rint(x0 + u[None, :] * rp).astype(int), 0, img.shape[1] - 1)
    Y = np.clip(np.rint(y0 + u[:, None] * rp).astype(int), 0, img.shape[0] - 1)
    fine = np.asarray(img, dtype=np.float64)[Y, X].reshape(N, sub, N, sub)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)              # all-NaN cells off the disk
        return np.nanmean(fine, axis=(1, 3)).astype(np.float32)


def from_grid(grid_mask, shape, hdr):
    """200 x 200 mask -> boolean mask on the 1024^2 image (nearest cell)."""
    x0, y0, rp = _centre(hdr)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    j = np.rint((xx - x0) / rp * R + (N - 1) / 2).astype(int)
    i = np.rint((yy - y0) / rp * R + (N - 1) / 2).astype(int)
    ok = (i >= 0) & (i < N) & (j >= 0) & (j < N)
    out = np.zeros(shape, bool)
    out[ok] = np.asarray(grid_mask, bool)[i[ok], j[ok]]
    return out


def inputs(I193, I211, hdr):
    """Network input (3, 200, 200) float32: log10 relative intensity of 193 and 211 (0 off-disk) and a
    disk indicator. I193, I211 = prep_euv outputs (limb-corrected, divided by the disk median)."""
    a = to_grid(np.log10(np.clip(I193, 1e-3, None)), hdr)
    b = to_grid(np.log10(np.clip(I211, 1e-3, None)), hdr)
    disk = (R_GRID < 1.0) & np.isfinite(a) & np.isfinite(b)
    return np.stack([np.where(disk, a, 0), np.where(disk, b, 0), disk.astype(np.float32)]).astype(np.float32)


def build_unet(base=16, depth=4):
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            ch = [base * 2 ** k for k in range(depth + 1)]
            self.down = nn.ModuleList([block(3 if k == 0 else ch[k - 1], ch[k]) for k in range(depth)])
            self.mid = block(ch[depth - 1], ch[depth])
            self.up = nn.ModuleList([nn.ConvTranspose2d(ch[k + 1], ch[k], 2, stride=2) for k in reversed(range(depth))])
            self.dec = nn.ModuleList([block(2 * ch[k], ch[k]) for k in reversed(range(depth))])
            self.head = nn.Conv2d(ch[0], 1, 1)
            self.pool = nn.MaxPool2d(2)

        def forward(self, x):
            import torch.nn.functional as F
            h, w = x.shape[-2:]
            m = 2 ** depth
            ph, pw = (-h) % m, (-w) % m
            x = F.pad(x, (0, pw, 0, ph))
            skips = []
            for d in self.down:
                x = d(x)
                skips.append(x)
                x = self.pool(x)
            x = self.mid(x)
            for u, d, s in zip(self.up, self.dec, reversed(skips)):
                x = d(__import__("torch").cat([u(x), s], dim=1))
            return self.head(x)[..., :h, :w]

    return UNet()


def load_model(path, device="cpu"):
    import json
    import torch
    cfg = json.loads(open(str(path) + ".json").read()) if __import__("os").path.exists(str(path) + ".json") else {}
    net = build_unet(cfg.get("base", 16), cfg.get("depth", 4))
    net.load_state_dict(torch.load(path, map_location=device))
    return net.eval().to(device), cfg


def predict(net, I193, I211, hdr, threshold=0.5):
    """CH mask on the 200 x 200 grid (bool) and its probability."""
    import torch
    x = torch.from_numpy(inputs(I193, I211, hdr))[None]
    with torch.no_grad():
        p = torch.sigmoid(net(x))[0, 0].numpy()
    p = p * DISK                                    # the net is not trained off the disk
    return p >= threshold, p
