"""Lloyd-type K-means generalised to an arbitrary dissimilarity, and the
internal/external validity indices used as labelling criterion Phi.

Centroid update per metric (the usual minimiser of the within-cluster cost):
  euclidean / mahalanobis / cosine / correlation : coordinate-wise mean
  manhattan / canberra / fractional (p=0.5)      : coordinate-wise median
  chebyshev                                      : coordinate-wise mid-range
Mahalanobis = Euclidean after global whitening of the variant.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, squareform
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score)

_CDIST = {
    "euclidean": ("euclidean", {}),
    "manhattan": ("cityblock", {}),
    "chebyshev": ("chebyshev", {}),
    "cosine": ("cosine", {}),
    "correlation": ("correlation", {}),
    "canberra": ("canberra", {}),
    "mahalanobis": ("euclidean", {}),
    "fractional": ("minkowski", {"p": 0.5}),
    "minkowski1.5": ("minkowski", {"p": 1.5}),
    "minkowski3": ("minkowski", {"p": 3.0}),
    "minkowski0.75": ("minkowski", {"p": 0.75}),
}
_CENTROID = {"manhattan": "median", "canberra": "median", "fractional": "median",
             "minkowski0.75": "median", "chebyshev": "midrange"}


def whiten(X: np.ndarray, reg: float = 1e-3) -> np.ndarray:
    Xc = X - X.mean(0)
    C = np.atleast_2d(np.cov(Xc, rowvar=False))
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, reg * max(w.max(), 1e-12) + 1e-12)
    return Xc @ V @ np.diag(w ** -0.5) @ V.T


def pairwise(A: np.ndarray, B: np.ndarray, metric: str) -> np.ndarray:
    if metric in ("euclidean", "mahalanobis"):
        d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
        np.maximum(d2, 0.0, out=d2)
        return np.sqrt(d2)
    name, kw = _CDIST[metric]
    D = cdist(A, B, name, **kw)
    return np.nan_to_num(D, nan=1.0, posinf=1e6, neginf=0.0)


def _init_pp(X, k, metric, rng):
    n = X.shape[0]
    idx = [int(rng.integers(n))]
    d = pairwise(X, X[idx], metric)[:, 0]
    for _ in range(1, k):
        s = float((d ** 2).sum())
        j = int(rng.choice(n, p=(d ** 2) / s)) if s > 0 else int(rng.integers(n))
        idx.append(j)
        d = np.minimum(d, pairwise(X, X[[j]], metric)[:, 0])
    return X[idx].copy()


def _update(X, labels, k, metric, C, D):
    stat = _CENTROID.get(metric, "mean")
    dmin = D[np.arange(len(X)), labels].copy()
    for j in range(k):
        m = labels == j
        if not m.any():                      # re-seed an empty cluster
            far = int(dmin.argmax())
            C[j] = X[far]
            dmin[far] = 0.0
            continue
        S = X[m]
        if stat == "mean":
            C[j] = S.mean(0)
        elif stat == "median":
            C[j] = np.median(S, 0)
        else:
            C[j] = 0.5 * (S.min(0) + S.max(0))
    return C


def kmeans_metric(X, k, metric, rng, n_init=2, max_iter=30, tol=1e-4):
    n = X.shape[0]
    best = None
    for _ in range(n_init):
        C = _init_pp(X, k, metric, rng)
        prev, labels, cost = np.inf, None, np.inf
        for _ in range(max_iter):
            D = pairwise(X, C, metric)
            labels = D.argmin(1)
            cost = float(D[np.arange(n), labels].sum())
            if np.isfinite(prev) and prev - cost <= tol * abs(prev):
                break
            prev = cost
            C = _update(X, labels, k, metric, C, D)
        if best is None or cost < best[0]:
            best = (cost, labels)
    return best[1]


def kmedoids_D(D, k, rng, max_iter=30):
    n = D.shape[0]
    med = [int(rng.integers(n))]
    dmin = D[:, med[0]].astype(np.float64)
    for _ in range(1, k):
        s = float((dmin ** 2).sum())
        j = int(rng.choice(n, p=(dmin ** 2) / s)) if s > 0 else int(rng.integers(n))
        med.append(j)
        dmin = np.minimum(dmin, D[:, j])
    med = np.array(med)
    labels = D[:, med].argmin(1)
    for _ in range(max_iter):
        new = med.copy()
        for j in range(k):
            idx = np.where(labels == j)[0]
            if len(idx):
                new[j] = idx[D[np.ix_(idx, idx)].sum(1).argmin()]
        if np.array_equal(new, med):
            break
        med = new
        labels = D[:, med].argmin(1)
    return labels


def silhouette_from_D(D: np.ndarray, labels: np.ndarray) -> float:
    n = len(labels)
    uniq, inv = np.unique(labels, return_inverse=True)
    k = len(uniq)
    if k < 2 or k >= n:
        return -1.0
    M = np.zeros((n, k), dtype=D.dtype)
    M[np.arange(n), inv] = 1
    cnt = M.sum(0)
    S = D @ M
    ar = np.arange(n)
    a = S[ar, inv] / np.maximum(cnt[inv] - 1, 1)
    Sm = S / cnt[None, :]
    Sm[ar, inv] = np.inf
    b = Sm.min(1)
    s = (b - a) / np.maximum(np.maximum(a, b), 1e-12)
    s[cnt[inv] == 1] = 0.0
    return float(s.mean())


class PreparedVariant:
    """Caches the distance matrices of one dataset variant so that the full
    (metric x k) landscape, or a GA's individual evaluations, are cheap."""

    def __init__(self, X, y, metrics, seed_base=0, n_init=2, max_iter=30, algo="kmeans"):
        self.algo = algo
        self._Z = {}
        self.X = np.asarray(X, dtype=np.float64)
        self.y = None if y is None else np.asarray(y)
        self.metrics = list(metrics)
        self.seed_base = int(seed_base)
        self.n_init, self.max_iter = n_init, max_iter
        self._Xm, self._Dm, self._Deuc = {}, {}, None

    def Xm(self, mi):
        m = self.metrics[mi]
        if m not in self._Xm:
            self._Xm[m] = whiten(self.X) if m == "mahalanobis" else self.X
        return self._Xm[m]

    def Dm(self, mi):
        m = self.metrics[mi]
        if m not in self._Dm:
            Z = self.Xm(mi)
            D = pairwise(Z, Z, m)
            D = 0.5 * (D + D.T)
            np.fill_diagonal(D, 0.0)
            self._Dm[m] = D.astype(np.float32)
        return self._Dm[m]

    @property
    def Deuc(self):
        if self._Deuc is None:
            D = pairwise(self.X, self.X, "euclidean")
            np.fill_diagonal(D, 0.0)
            self._Deuc = D.astype(np.float32)
        return self._Deuc

    def scores(self, labels, mi):
        """[sil_own, sil_euc, neg_dbi, ch, ari, min_frac, balance]"""
        k = len(np.unique(labels))
        sil_own = silhouette_from_D(self.Dm(mi), labels)
        sil_euc = silhouette_from_D(self.Deuc, labels)
        if k >= 2 and k < len(labels):
            try:
                neg_dbi = -float(davies_bouldin_score(self.X, labels))
                ch = float(calinski_harabasz_score(self.X, labels))
            except Exception:
                neg_dbi, ch = -10.0, 0.0
        else:
            neg_dbi, ch = -10.0, 0.0
        ari = float(adjusted_rand_score(self.y, labels)) if self.y is not None else np.nan
        cnt = np.bincount(np.unique(labels, return_inverse=True)[1]).astype(float)
        frac = cnt / cnt.sum()
        min_frac = float(frac.min())
        balance = float(-(frac * np.log(frac)).sum() / np.log(len(frac))) if len(frac) > 1 else 0.0
        return np.array([sil_own, sil_euc, neg_dbi, ch, ari, min_frac, balance])

    def cluster(self, mi, k, rng):
        m = self.metrics[mi]
        if self.algo == "kmeans":
            return kmeans_metric(self.Xm(mi), k, m, rng, self.n_init, self.max_iter)
        if self.algo == "average":          # average-linkage hierarchical
            if mi not in self._Z:
                self._Z[mi] = linkage(squareform(self.Dm(mi).astype(np.float64), checks=False),
                                      "average")
            return fcluster(self._Z[mi], k, "maxclust") - 1
        if self.algo == "kmedoids":         # alternating (Voronoi) k-medoids
            return kmedoids_D(self.Dm(mi), k, rng, self.max_iter)
        raise ValueError(f"unknown algo {self.algo}")

    def evaluate(self, mi, k):
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed_base + 1000 * mi + k)
        labels = self.cluster(mi, k, rng)
        s = self.scores(labels, mi)
        return s, time.perf_counter() - t0

    def full_grid(self, ks):
        M, K = len(self.metrics), len(ks)
        G = np.zeros((M, K, 7))
        T = np.zeros((M, K))
        for mi in range(M):
            for ki, k in enumerate(ks):
                G[mi, ki], T[mi, ki] = self.evaluate(mi, k)
        return G, T
