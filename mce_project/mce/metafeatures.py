"""Meta-feature map psi : D -> R^q (q = 34).  All descriptors are invariant to the
scale of the raw data (variants are standardised first), so rules transfer to
datasets of different scale.

Groups: general, statistical, information-theoretic, sparsity, structural
(PCA spectrum), clustering-tendency (Hopkins, nearest-neighbour statistics),
and landmarking (silhouette of cheap K-means runs).
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist

META_NAMES: list[str] = []


def _entropy(col, bins=10):
    h, _ = np.histogram(col, bins=bins)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def hopkins(X, rng, m=None):
    n, p = X.shape
    m = m or max(5, min(100, n // 10))
    idx = rng.choice(n, m, replace=False)
    lo, hi = X.min(0), X.max(0)
    U = rng.uniform(lo, hi, (m, p))
    D = cdist(X[idx], X)
    D[np.arange(m), idx] = np.inf
    w = D.min(1)
    u = cdist(U, X).min(1)
    return float(u.sum() / (u.sum() + w.sum() + 1e-12))


def compute(X, sparsity, p_raw, rng, landmark_fn=None):
    """Return an ordered dict name -> value."""
    n, p = X.shape
    f = {}
    # general
    f["log_n"] = np.log(n)
    f["log_p"] = np.log(p)
    f["log_p_raw"] = np.log(max(p_raw, 1))
    f["ratio_n_p"] = np.log(n / p)
    # statistical (per-feature summaries)
    sk = stats.skew(X, 0)
    ku = stats.kurtosis(X, 0)
    f["skew_mean"] = float(np.mean(np.abs(sk)))
    f["skew_max"] = float(np.max(np.abs(sk)))
    f["kurt_mean"] = float(np.mean(ku))
    f["kurt_max"] = float(np.max(ku))
    f["kurt_std"] = float(np.std(ku))
    rng_ = X.max(0) - X.min(0)
    f["range_mean"] = float(rng_.mean())
    f["range_cv"] = float(rng_.std() / (rng_.mean() + 1e-12))
    q75, q25 = np.percentile(X, [75, 25], axis=0)
    f["iqr_mean"] = float((q75 - q25).mean())
    out = (np.abs(X) > 3).mean()
    f["outlier_frac"] = float(out)
    C = np.corrcoef(X, rowvar=False) if p > 1 else np.ones((1, 1))
    C = np.nan_to_num(C)
    iu = np.triu_indices(p, 1)
    ac = np.abs(C[iu]) if len(iu[0]) else np.zeros(1)
    f["corr_abs_mean"] = float(ac.mean())
    f["corr_abs_max"] = float(ac.max())
    f["corr_high_frac"] = float((ac > 0.7).mean())
    # information-theoretic
    H = np.array([_entropy(X[:, j]) for j in range(p)])
    f["entropy_mean"] = float(H.mean())
    f["entropy_std"] = float(H.std())
    f["entropy_norm"] = float(H.mean() / np.log2(10))
    # sparsity (of the raw representation) and near-zero mass after scaling
    f["sparsity"] = float(sparsity)
    f["near_zero_frac"] = float((np.abs(X) < 0.05).mean())
    # structural: PCA spectrum
    ev = np.clip(np.linalg.eigvalsh(np.cov(X, rowvar=False)) if p > 1 else np.array([1.0]), 1e-12, None)[::-1]
    r = ev / ev.sum()
    f["pc1_var"] = float(r[0])
    f["pc2_var"] = float(r[:2].sum())
    f["eff_dim"] = float(np.exp(-(r * np.log(r)).sum()) / p)
    f["dim_95"] = float((np.cumsum(r) < 0.95).sum() + 1) / p
    # clustering tendency
    f["hopkins"] = hopkins(X, rng)
    Dm = cdist(X, X[rng.choice(n, min(n, 300), replace=False)])
    Dm.sort(1)
    nn1 = Dm[:, 1] if Dm.shape[1] > 1 else Dm[:, 0]
    nn5 = Dm[:, min(5, Dm.shape[1] - 1)]
    f["nn1_cv"] = float(nn1.std() / (nn1.mean() + 1e-12))
    f["nn_ratio"] = float(nn1.mean() / (nn5.mean() + 1e-12))
    f["dist_cv"] = float(Dm[:, 1:].std() / (Dm[:, 1:].mean() + 1e-12))
    f["dist_contrast"] = float((Dm[:, -1].mean() - nn1.mean()) / (Dm[:, -1].mean() + 1e-12))
    # landmarking
    if landmark_fn is not None:
        for k, v in landmark_fn().items():
            f[k] = v
    else:
        for k in ("lm_sil_k2", "lm_sil_k4", "lm_sil_k8", "lm_best_k"):
            f[k] = 0.0
    out = {k: float(np.nan_to_num(v, nan=0.0, posinf=1e3, neginf=-1e3)) for k, v in f.items()}
    if not META_NAMES:
        META_NAMES.extend(out.keys())
    return out
