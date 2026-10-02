"""Features from the Surya foundation model (see scripts/surya/stream_embed.py).

For every SDO image on a 6 h grid we stored (a) the 1280-d embedding that feeds Surya's
solar-wind regression head and (b) its own 4-day-ahead speed forecast. Here they become
tabular features for an issue time t0: for each lag L we take the latest image taken at or
before t0 - availability_lag - L (wind arriving at t0+k left the Sun ~2-4 days earlier, so
images from 1-4 days back matter). Embeddings are reduced with a PCA fitted on the training
period only.
"""
from pathlib import Path

import numpy as np
import pandas as pd


def load_embeddings(dirs):
    """Return (times[ns, UTC-naive int64], pred_v4d float32 (N,), E float32 (N, D)) sorted by image time."""
    T, P, E = [], [], []
    for d in map(Path, dirs):
        for csv in sorted(d.glob("index_task*.csv")):
            df = pd.read_csv(csv)
            task = csv.stem.replace("index_", "")
            emb = np.concatenate([np.load(f) for f in sorted(d.glob(f"emb_{task}_*.npy"))]).astype(np.float32)
            assert len(emb) == len(df), f"{csv}: {len(df)} rows vs {len(emb)} embeddings"
            t = pd.to_datetime(df["file"].str.extract(r"(\d{8}_\d{4})\.nc")[0], format="%Y%m%d_%H%M")
            T.append(t.to_numpy().astype("datetime64[ns]").astype(np.int64))
            P.append(df["pred_v_4d_kms"].to_numpy(np.float32)); E.append(emb)
    t, p, e = np.concatenate(T), np.concatenate(P), np.concatenate(E)
    _, first = np.unique(t, return_index=True)             # sorted + de-duplicated
    return t[first], p[first], e[first]


def build_features(t0_ns, scfg, train_end, results_root):
    """t0_ns: int64 ns issue times. Returns (X (N, F) float32 with NaN where no image, names)."""
    from sklearn.decomposition import PCA
    times, pred, E = load_embeddings([Path(results_root) / d for d in scfg["dirs"]])
    hour = 3_600_000_000_000
    fit = times <= pd.Timestamp(train_end).value + 23 * hour
    pca = PCA(n_components=scfg["n_pca"], whiten=True, random_state=0).fit(E[fit])
    Z = pca.transform(E).astype(np.float32)
    cols, names = [], []
    for lag in scfg["lags_h"]:
        cutoff = np.asarray(t0_ns) - (scfg["availability_lag_h"] + lag) * hour
        i = np.searchsorted(times, cutoff, side="right") - 1
        ok = (i >= 0) & ((cutoff - times[np.maximum(i, 0)]) <= scfg["max_age_h"] * hour)
        j = np.maximum(i, 0)
        z = np.where(ok[:, None], Z[j], np.nan)
        cols.append(z); names += [f"surya_pc{c}_lag{lag}" for c in range(z.shape[1])]
        cols.append(np.where(ok, pred[j], np.nan)[:, None]); names.append(f"surya_v4d_lag{lag}")
        if lag == scfg["lags_h"][0]:
            cols.append(np.where(ok, (cutoff - times[j]) / hour, np.nan)[:, None]); names.append("surya_image_age_h")
    info = {"n_images": int(len(times)), "n_fit": int(fit.sum()),
            "explained_variance": float(pca.explained_variance_ratio_.sum())}
    return np.concatenate(cols, axis=1).astype(np.float32), names, info
