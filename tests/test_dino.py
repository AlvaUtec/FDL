"""DINO stage 1 (9 Nov): image preparation of dino_embed.py and the PCA table of dino_pca.py (no network:
the DINOv2 model itself is only exercised on Engaging)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("astropy")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "aia"))
sys.path.insert(0, str(ROOT / "tests"))

import dino_embed as DE  # noqa: E402
from test_aia import N, _scene  # noqa: E402


def test_prep_masks_and_scaling(tmp_path):
    paths = _scene(tmp_path, "2020-01-01T00:40:00Z", ch_lon=0.0)
    r = DE.prep(("2020-01-01T00:40:00", paths))
    assert r["error"] == "", r["error"]
    img, disk, cm = r["img"], r["disk"], r["cm"]
    assert img.shape == (3, N, N) and img.min() >= 0 and img.max() <= 1
    assert disk.shape == cm.shape == (DE.GRID * DE.GRID,) and (cm <= disk).all()
    # disk radius 200 px of 512 -> pi (200 / 16)^2 ~ 490 of the 1024 patch centres
    assert 420 < disk.sum() < 560 and 10 < cm.sum() < 120
    # the coronal hole at the central meridian is dark in the scaled 193 channel
    c = N // 2
    assert img[0, c - 8:c + 8, c - 8:c + 8].mean() < img[0, c + 100:c + 116, c - 8:c + 8].mean() - 0.2
    assert r["quality"] == 0 and r["t_obs"].startswith("2020-01-01")


def test_prep_reports_errors():
    r = DE.prep(("2020-01-01T00:40:00", {193: "/nonexistent.fits", 211: "/nonexistent.fits"}))
    assert r["error"]


def test_pca_table(tmp_path, monkeypatch):
    import dino_pca as DP
    rng = np.random.default_rng(0)
    t = pd.date_range("2022-01-01 00:40", "2024-12-31", freq="12h", tz="UTC")
    raw = pd.DataFrame({"target_utc": t.strftime("%Y-%m-%dT%H:%M:%S"), "t_obs": [x.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + ("Z" if i % 2 else "") for i, x in enumerate(t)], "quality": 0, "error": ""})
    z = rng.normal(size=(len(t), 2))
    for kind in DP.KINDS:
        V = z @ rng.normal(size=(2, 16)) + 0.01 * rng.normal(size=(len(t), 16))
        for i in range(16):
            raw[f"{kind}_{i}"] = V[:, i]
    raw.loc[3, "error"] = "OSError: x"
    (tmp_path / "raw").mkdir()
    raw.to_parquet(tmp_path / "raw" / "dino_2022.parquet")
    monkeypatch.setattr(DP, "RESULTS", tmp_path / "res")
    monkeypatch.setattr(DP, "DATA", tmp_path)
    monkeypatch.setattr(sys, "argv", ["dino_pca.py", "--k", "3", "--raw", str(tmp_path / "raw"),
                                      "--out", str(tmp_path / "feat"), "--train-end", "2023-06-30"])
    DP.main()
    out = pd.concat([pd.read_parquet(f) for f in sorted((tmp_path / "feat").glob("ch_*.parquet"))])
    assert sorted(p.name for p in (tmp_path / "feat").glob("*")) == ["ch_2022.parquet", "ch_2023.parquet", "ch_2024.parquet"]
    assert len(out) == len(raw) - 1
    cols = [c for c in out.columns if c.startswith("dino_")]
    assert cols == [f"dino_{k}{i}" for k in DP.KINDS for i in (1, 2, 3)]
    tr = pd.to_datetime(out.t_obs, utc=True) <= pd.Timestamp("2023-06-30 23:59", tz="UTC")
    # PCs are centred on the training targets and 2 components carry the signal
    assert abs(out.loc[tr, "dino_cls1"].mean()) < 1e-3 and out.dino_cls3.var() < 1e-2 * out.dino_cls1.var()
    P = np.load(tmp_path / "res" / "dino" / "pca.npz")
    assert P["cls_comp"].shape == (3, 16)


def test_embed_main_with_a_fake_model(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import extract_features as EF
    paths = _scene(tmp_path, "2020-01-01T00:40:00Z", ch_lon=0.0)

    class Fake(torch.nn.Module):
        def forward_features(self, x):
            assert tuple(x.shape) == (1, 3, DE.SIZE, DE.SIZE)
            idx = torch.arange(DE.GRID * DE.GRID, dtype=torch.float32)[:, None].repeat(1, 384)
            return {"x_norm_clstoken": x.mean() * torch.ones(1, 384), "x_norm_patchtokens": idx[None]}

    monkeypatch.setattr(DE, "load_model", lambda name: Fake())
    monkeypatch.setattr(EF, "targets_for_year", lambda src, y, hmi_fill=True: {
        "2020-01-01T00:40:00": paths, "2020-01-01T02:40:00": {193: "/nope.fits", 211: "/nope.fits"}})
    monkeypatch.setattr(sys, "argv", ["dino_embed.py", "--year", "2020", "--workers", "1", "--out", str(tmp_path / "o")])
    DE.main()
    df = pd.read_parquet(tmp_path / "o" / "dino_2020.parquet")
    assert len(df) == 2 and (df.error != "").sum() == 1
    ok = DE.prep(("x", paths))
    row = df[df.error == ""].iloc[0]
    assert np.isclose(row["mean_0"], np.flatnonzero(ok["disk"]).mean())
    assert np.isclose(row["cm_5"], np.flatnonzero(ok["cm"]).mean())
