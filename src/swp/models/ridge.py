"""Direct multi-horizon ridge regression (one linear model per lead).

Pre-processing: train-median imputation + standardisation. The target is the residual
against persistence (y_k - base), so the model learns corrections to 'no change'.
Alpha is selected per lead on the validation split with the (TIMSE-)weighted MSE.
"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge

from .common import weighted_mse


class Preproc:
    def fit(self, X):
        self.med = np.nanmedian(X, axis=0)
        Z = np.where(np.isfinite(X), X, self.med)
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-6
        return self

    def transform(self, X):
        Z = np.where(np.isfinite(X), X, self.med)
        return np.clip((Z - self.mu) / self.sd, -8, 8).astype(np.float32)


def _fit_lead(k, Xtr, rtr, wtr, Xva, yva, bva, wva, alphas):
    m = np.isfinite(rtr) & (wtr > 0)
    best = None
    scores = {}
    for a in alphas:
        mdl = Ridge(alpha=a).fit(Xtr[m], rtr[m], sample_weight=wtr[m])
        s = weighted_mse(yva, bva + mdl.predict(Xva), wva)
        scores[a] = s
        if best is None or s < best[0]:
            best = (s, a, mdl)
    return k, best[1], best[2].coef_.astype(np.float32), np.float32(best[2].intercept_), scores


class RidgeForecaster:
    def __init__(self, alphas=(1.0,), n_jobs=1):
        self.alphas, self.n_jobs = list(alphas), n_jobs

    def fit(self, X, Y, base, W, Xv, Yv, bv, Wv):
        self.pre = Preproc().fit(X)
        Xtr, Xva = self.pre.transform(X), self.pre.transform(Xv)
        R = Y - base[:, None]
        out = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_lead)(k, Xtr, R[:, k], W[:, k], Xva, Yv[:, k], bv, Wv[:, k], self.alphas)
            for k in range(Y.shape[1]))
        out.sort(key=lambda t: t[0])
        self.alpha_ = np.array([o[1] for o in out])
        self.coef_ = np.stack([o[2] for o in out])          # (H, F)
        self.intercept_ = np.array([o[3] for o in out])
        self.val_scores_ = [{"lead": o[0] + 1, **{str(a): s for a, s in o[4].items()}} for o in out]
        return self

    def predict(self, X, base):
        Z = self.pre.transform(X)
        return (base[:, None] + Z @ self.coef_.T + self.intercept_[None, :]).astype(np.float32)
