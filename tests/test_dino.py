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
from swp.aia import dino as DN  # noqa: E402
from test_aia import N, _scene  # noqa: E402


def test_prep_masks_and_scaling(tmp_path):
    paths = _scene(tmp_path, "2020-01-01T00:40:00Z", ch_lon=0.0)
    r = DE.prep(("2020-01-01T00:40:00", paths))
    assert r["error"] == "", r["error"]
    img, disk, cm = r["img"], r["disk"], r["cm"]
    assert img.shape == (3, N, N) and img.min() >= 0 and img.max() <= 1
    assert disk.shape == cm.shape == (DN.GRID * DN.GRID,) and (cm <= disk).all()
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
            assert tuple(x.shape) == (1, 3, DN.SIZE, DN.SIZE)
            idx = torch.arange(DN.GRID * DN.GRID, dtype=torch.float32)[:, None].repeat(1, 384)
            return {"x_norm_clstoken": x.mean() * torch.ones(1, 384), "x_norm_patchtokens": idx[None]}

    monkeypatch.setattr(DN, "load_model", lambda name, model_dir=None: Fake())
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


def test_pca_module_matches_dino_pca(tmp_path, monkeypatch):
    """swp.aia.dino.PCA (live) gives the same columns as dino_pca.py (offline)."""
    import dino_pca as DP
    rng = np.random.default_rng(1)
    t = pd.date_range("2022-01-01 00:40", "2024-06-30", freq="12h", tz="UTC")
    raw = pd.DataFrame({"target_utc": t.strftime("%Y-%m-%dT%H:%M:%S"), "t_obs": t.strftime("%Y-%m-%dT%H:%M:%S.%f"),
                        "quality": 0, "error": ""})
    V = {k: rng.normal(size=(len(t), 384)).astype(np.float32) for k in DN.KINDS}
    for k in DN.KINDS:
        raw = pd.concat([raw, pd.DataFrame({f"{k}_{i}": V[k][:, i].astype(float) for i in range(384)})], axis=1)
    (tmp_path / "raw").mkdir()
    raw.to_parquet(tmp_path / "raw" / "dino_2022.parquet")
    monkeypatch.setattr(DP, "RESULTS", tmp_path / "res")
    monkeypatch.setattr(DP, "DATA", tmp_path)
    monkeypatch.setattr(sys, "argv", ["dino_pca.py", "--k", "4", "--raw", str(tmp_path / "raw"), "--out", str(tmp_path / "feat")])
    DP.main()
    off = pd.concat([pd.read_parquet(f) for f in sorted((tmp_path / "feat").glob("ch_*.parquet"))]).reset_index(drop=True)
    pca = DN.PCA(tmp_path / "res" / "dino" / "pca.npz")
    for j in (0, 100, len(t) - 1):
        live = pca.row(tuple(V[k][j] for k in DN.KINDS))
        assert list(live) == pca.names() == [c for c in off.columns if c.startswith("dino_")]
        assert np.array_equal(np.array(list(live.values()), np.float32), off.loc[j, pca.names()].to_numpy(np.float32))


def test_live_dino_rows_give_the_offline_features(tmp_path, monkeypatch):
    """Live rows (process_target + dino_process) through build_features(table=...) = the offline path
    (dino table read from disk, build_features(table=None)) for the same images."""
    torch = pytest.importorskip("torch")
    from swp.features import aia
    from swp.live import images as IM

    class Fake(torch.nn.Module):
        def forward_features(self, x):
            v = x.mean(dim=(2, 3))[0]                       # depends on the image, 3 values
            cls = torch.cat([v] * 128)[None]
            idx = torch.arange(DN.GRID * DN.GRID, dtype=torch.float32)[:, None] * v.mean()
            return {"x_norm_clstoken": cls, "x_norm_patchtokens": idx.repeat(1, 384)[None]}

    monkeypatch.setattr(DN, "load_model", lambda name=DN.NAME, model_dir=None: Fake())
    k = 2
    z = {}
    for kind in DN.KINDS:
        z.update({f"{kind}_mu": np.zeros(384), f"{kind}_sd": np.ones(384), f"{kind}_comp": np.eye(k, 384)})
    (tmp_path / "bundle" / "dino").mkdir(parents=True)
    np.savez(tmp_path / "bundle" / "dino" / "pca.npz", k=k, **z)
    acfg = {"extractors": ["kmunet"], "lags_days": [0, 1], "magnetic": False, "global": False,
            "extra": [{"dir": "dino_features", "prefix": "dino_"}]}
    base = lambda paths: {"t_obs": "", "quality": 0.0, "kmunet_frac": 0.1, "kmunet_frac_cm15": 0.05}  # noqa: E731
    proc = IM.dino_process(tmp_path / "bundle", acfg, process=base)
    rows = []
    for d, lon in ((0, 0.0), (1, 20.0), (2, -20.0)):
        tt = pd.Timestamp("2026-01-01 05:40", tz="UTC") + pd.Timedelta(days=d)
        paths = _scene(tmp_path, tt.strftime("%Y-%m-%dT%H:%M:%SZ"), ch_lon=lon, seed=d)
        r = {"target_utc": tt.strftime("%Y-%m-%dT%H:%M"), **proc({193: paths[193], 211: paths[211]}), "error": ""}
        r["t_obs"] = DN.prep_pair(paths[193], paths[211])["t_obs"]
        rows.append(r)
    live = pd.DataFrame(rows)
    assert all(c in live for c in proc.pca.names()) and live[proc.pca.names()].notna().all().all()
    # offline: the same values in their own tables on disk
    (tmp_path / "data" / "ch_features").mkdir(parents=True)
    (tmp_path / "data" / "dino_features").mkdir()
    live.drop(columns=proc.pca.names()).to_parquet(tmp_path / "data" / "ch_features" / "ch_2026.parquet")
    live[["target_utc", "t_obs", "quality", "error"] + proc.pca.names()].to_parquet(tmp_path / "data" / "dino_features" / "ch_2026.parquet")
    t0 = pd.DatetimeIndex([pd.Timestamp("2026-01-03 06:00", tz="UTC"), pd.Timestamp("2026-01-04 00:00", tz="UTC")])
    Xo, no, _ = aia.build_features(t0.as_unit("ns").asi8, acfg, tmp_path / "data")
    Xl, nl, _ = aia.build_features(t0.as_unit("ns").asi8, acfg, None, table=aia.prepare_table(live))
    Xa, na, _ = aia.build_features(t0.as_unit("ns").asi8, acfg, None, table=aia.load_table(tmp_path / "data" / "ch_features"),
                                   extra_tables={"dino_features": aia.load_table(tmp_path / "data" / "dino_features")})
    assert no == nl == na and any(n.startswith("dino_cls1_lag") for n in no)
    assert np.array_equal(Xo, Xl, equal_nan=True) and np.array_equal(Xo, Xa, equal_nan=True)
    assert np.isfinite(Xo[:, [i for i, n in enumerate(no) if n.startswith("dino_")]]).any()
