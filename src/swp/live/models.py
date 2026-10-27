"""Trained models of a run, loaded for inference on new feature rows (X7 stress tests, live forecasts).

All predictors take the tabular features X (n, F) in the run's feature order and the persistence base (n,);
the NN also takes its input windows (n, seq_hours, C) as returned by swp.live.features.features_at.
"""
from pathlib import Path

import numpy as np


def _threads():
    import os
    return int(os.environ.get("SLURM_CPUS_PER_TASK", os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1)))


class RidgeModel:
    def __init__(self, model_dir):
        import joblib
        self.m = joblib.load(Path(model_dir) / "model.joblib")

    def predict(self, X, base):
        return self.m.predict(X, base)


class XGBModel:
    def __init__(self, model_dir, H=72):
        from ..models.xgb import XGBForecaster
        self.m = XGBForecaster(model_dir, H)

    def predict(self, X, base):
        return self.m.predict(X, base)


class NNModel:
    """Mean of the seed checkpoints (models/nn/seed*.pt), on CPU."""

    def __init__(self, model_dir, H=72):
        import torch
        from ..models.nn import Net
        torch.set_num_threads(_threads())
        self.H, self.nets = H, []
        for c in sorted(Path(model_dir).glob("seed*.pt")):
            ck = torch.load(c, map_location="cpu", weights_only=False)
            nc = ck["cfg"]
            net = Net(ck["n_tab"], 10, nc["channels"], nc["hidden"], H, nc["dropout"]).eval()
            net.load_state_dict(ck["state_dict"])
            self.nets.append((net, ck["stats"], ck["seq_hours"]))
        assert self.nets, f"no NN checkpoints in {model_dir}"

    def predict(self, X, base, windows):
        import torch
        out = np.zeros((len(X), self.H), np.float64)
        for net, st, seq in self.nets:
            w = windows[:, -seq:, :]
            Z = np.where(np.isfinite(X), X, st["med"])
            Z = np.clip((Z - st["mu"]) / st["sd"], -8, 8).astype(np.float32)
            C = (w - st["cmu"]) / st["csd"]
            M = np.isfinite(C)
            C = np.concatenate([np.where(M, C, 0), M], axis=2).astype(np.float32)
            with torch.no_grad():
                for i in range(0, len(X), 4096):
                    p = net(torch.from_numpy(Z[i:i + 4096]), torch.from_numpy(C[i:i + 4096])).numpy()
                    out[i:i + 4096] += p * 100.0 + base[i:i + 4096, None]
        return (out / len(self.nets)).astype(np.float32)


class Regime:
    """X3e-2 regime submodel saved by scripts/trained/train_regime.py: per lead, p = P(V >= thr) from an
    XGBoost detector and the fast-wind expert (Ridge on the residual vs persistence)."""

    def __init__(self, model_dir, H=72):
        import xgboost as xgb
        d = Path(model_dir)
        self.H, self.det = H, {}
        for k in range(1, H + 1):
            b = xgb.Booster()
            f = d / f"detector_lead_{k:02d}.json"
            b.load_model(f if f.exists() else f.with_suffix(".ubj"))
            b.set_param({"device": "cpu", "nthread": _threads()})
            self.det[k] = (b, int(b.attr("best_iteration")) + 1)
        e = np.load(d / "expert.npz")
        self.e = {k: e[k] for k in e.files}

    def predict(self, X, base):
        import xgboost as xgb
        dm = xgb.DMatrix(X)
        P = np.empty((len(X), self.H), np.float32)
        E = np.empty((len(X), self.H), np.float32)
        for k, (b, n) in self.det.items():
            P[:, k - 1] = b.predict(dm, iteration_range=(0, n))
            e = {name: v[k - 1] for name, v in self.e.items() if name != "intercept" and v.ndim == 2}
            Z = np.where(np.isfinite(X), X, e["med"])
            Z = np.clip((Z - e["mu"]) / e["sd"], -8, 8)
            E[:, k - 1] = base + Z @ e["coef"] + self.e["intercept"][k - 1]
        return P, E


def run_models(run_dir, families=("ridge", "xgb", "nn"), H=72):
    """{family: model} for the families present in <run>/models."""
    loaders = {"ridge": RidgeModel, "xgb": lambda d: XGBModel(d, H), "nn": lambda d: NNModel(d, H),
               "regime": lambda d: Regime(d, H)}
    out = {}
    for f in families:
        d = Path(run_dir) / "models" / f
        if d.exists():
            out[f] = loaders[f](d)
    return out
