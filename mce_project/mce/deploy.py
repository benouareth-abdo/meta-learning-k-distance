"""Deployment of the expert: meta-feature extraction for a new dataset, recommendation of (algorithm, metric, k)
and a human-readable justification (the decision rule that fired)."""
from __future__ import annotations

import joblib
import numpy as np

from . import metafeatures as mf
from .clustering import PreparedVariant
from .landscape import _landmarks


def save_expert(path, tree, meta, cfg, majority, profile=None):
    joblib.dump(dict(profile=profile, tree=tree, names=list(meta.names), axis=list(meta.axis), ks=[int(k) for k in meta.ks],
                     cfg_json=cfg.to_json(), majority=(int(majority[0]), int(majority[1]))), path)


def load_expert(path):
    from .config import Config
    d = joblib.load(path)
    d["cfg"] = Config.from_json(d["cfg_json"])
    return d


def psi(expert, X, sparsity, p_raw, seed=0):
    cfg = expert["cfg"]
    pv = PreparedVariant(X, None, cfg.metrics, seed_base=seed, n_init=1, max_iter=cfg.km_max_iter, algo="kmeans")
    d = mf.compute(pv.X, sparsity, p_raw, np.random.default_rng(seed),
                   landmark_fn=lambda: _landmarks(pv, np.random.default_rng(seed + 7)))
    assert list(d.keys()) == expert["names"], "meta-feature order mismatch"
    return np.array(list(d.values()))


def explain(expert, x):
    t, names = expert["tree"], expert["names"]
    x = np.asarray(x, float).reshape(1, -1)
    leaf = t.apply(x)[0]
    lines = []
    for nid in t.decision_path(x).indices:
        if nid == leaf:
            continue
        f, thr = t.tree_.feature[nid], t.tree_.threshold[nid]
        lines.append(f"{names[f]} = {x[0, f]:.3f} {'<=' if x[0, f] <= thr else '>'} {thr:.3f}")
    return " AND ".join(lines) if lines else "(constant rule: the tree has a single leaf)"


def recommend(expert, X, sparsity, p_raw, seed=0):
    """X: standardized data matrix prepared like the training datasets. Returns (axis index, k, config name, rule)."""
    x = psi(expert, X, sparsity, p_raw, seed)
    yhat = expert["tree"].predict(x.reshape(1, -1))[0]
    mi = int(np.clip(np.rint(yhat[0]), 0, len(expert["axis"]) - 1))
    k = int(np.clip(np.rint(yhat[1]), expert["ks"][0], expert["ks"][-1]))
    return mi, k, expert["axis"][mi], explain(expert, x)


def recommend_profile(expert, X, sparsity, p_raw, euc_k_index, seed=0):
    """Profile-regression recommendations: (cell with the highest predicted score, cell with Euclidean fallback,
    best Euclidean k). Needs expert['profile'] (run.py --improved). euc_k_index: index of the k chosen by the
    silhouette with the Euclidean distance (the fallback of the hybrid rule)."""
    from .experiment import profile_choose
    prof = expert["profile"]
    axis, ks = expert["axis"], expert["ks"]
    euc = axis.index(expert["cfg"].euclid_name)
    x = psi(expert, X, sparsity, p_raw, seed).reshape(1, -1)
    pr = prof["model"].predict(x)
    M, K = len(axis), len(ks)
    a = profile_choose(pr, M, K, euc)
    b = profile_choose(pr, M, K, euc, np.array([euc_k_index]), prof["tau"], "fallback")
    c = profile_choose(pr, M, K, euc, mode="euc")
    return (int(a[0][0]), int(a[1][0])), (int(b[0][0]), int(b[1][0])), (int(c[0][0]), int(c[1][0]))
