"""Meta-sample generation (dataset variants) and exhaustive landscapes.

For every variant we compute, once and cached on disk:
  * the full grid G[m, k, :] of validity indices over M x K (the exhaustive search),
  * the wall-clock cost T[m, k] of every cell,
  * the meta-feature vector psi.
GA1 is then run *against the cached grid* (a lookup), so the GA sees exactly the
fitness values a live run would, the experiment is reproducible, and its cost is
reported as the sum of the stored per-cell times of the distinct cells it visits.
"""
from __future__ import annotations

import os

import numpy as np
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

from . import metafeatures as mf
from .clustering import PreparedVariant, kmeans_metric, silhouette_from_D


def make_variants(ds, cfg, rng):
    """Variants of one dataset: original sub-sample + 4 perturbation families
    (feature subspace, noise, bootstrap+jitter, class subset)."""
    X, y = ds["X"], ds["y"]
    n, p = X.shape
    nmax = cfg.variant_n_max
    floor = max(40, 2 * cfg.k_max)
    classes = np.unique(y)
    kinds = ["original", "subspace", "noise", "bootstrap", "classes"]
    out = []
    for v in range(cfg.variants):
        kind = kinds[v % len(kinds)] if v > 0 else "original"
        if kind == "classes" and len(classes) < 4:
            kind = "subspace"
        Xv, yv = X, y
        if kind == "classes":
            sel = rng.choice(classes, size=int(rng.integers(2, len(classes))), replace=False)
            m = np.isin(y, sel)
            Xv, yv = X[m], y[m]
        if len(Xv) > nmax:
            idx = rng.choice(len(Xv), nmax if kind != "original" else min(nmax, len(Xv)), replace=False)
            Xv, yv = Xv[idx], yv[idx]
        if kind == "subspace" and p > 2:
            q = int(rng.integers(max(2, int(0.4 * p)), max(3, p) + 1))
            cols = rng.choice(p, size=min(q, p), replace=False)
            Xv = Xv[:, cols]
        elif kind == "noise":
            Xv = Xv + rng.normal(0, rng.uniform(0.1, 0.6), Xv.shape) * Xv.std(0, keepdims=True)
        elif kind == "bootstrap":
            idx = rng.integers(0, len(Xv), len(Xv))
            Xv, yv = Xv[idx], yv[idx]
            Xv = Xv + rng.normal(0, 0.02, Xv.shape)
        if len(Xv) < floor:
            Xv, yv = X[:nmax], y[:nmax]
            kind = "original"
        keep = Xv.std(0) > 1e-10
        Xv = StandardScaler().fit_transform(Xv[:, keep])
        out.append(dict(X=Xv, y=yv, kind=kind))
    return out


def _landmarks(pv, rng):
    res = {}
    sils = []
    ei = pv.metrics.index("euclidean")
    for k in (2, 4, 8):
        if k >= pv.X.shape[0]:
            sils.append(-1.0)
        else:
            lab = kmeans_metric(pv.Xm(ei), k, "euclidean", rng, n_init=1, max_iter=15)
            sils.append(silhouette_from_D(pv.Deuc, lab))
    res["lm_sil_k2"], res["lm_sil_k4"], res["lm_sil_k8"] = sils
    res["lm_best_k"] = float((2, 4, 8)[int(np.argmax(sils))])
    return res


def _process(job):
    path, X, y, info, cfg_d, seed = job
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files}
    ks = list(range(cfg_d["k_min"], cfg_d["k_max"] + 1))
    pv = PreparedVariant(X, y, cfg_d["metrics"], seed_base=seed, n_init=cfg_d["km_n_init"],
                         max_iter=cfg_d["km_max_iter"], algo=cfg_d["algos"][0])
    Gs, Ts = [], []
    for a in cfg_d["algos"]:            # algorithm-major concatenation along the configuration axis
        pv.algo = a
        g, t = pv.full_grid(ks)
        Gs.append(g)
        Ts.append(t)
    G, T = np.concatenate(Gs, 0), np.concatenate(Ts, 0)
    rng = np.random.default_rng(seed)
    meta = mf.compute(pv.X, info["sparsity"], info["p_raw"], rng,
                      landmark_fn=lambda: _landmarks(pv, np.random.default_rng(seed + 7)))
    rec = dict(G=G, T=T, meta=np.array(list(meta.values())), meta_names=np.array(list(meta.keys())),
               n=X.shape[0], p=X.shape[1], n_classes=len(np.unique(y)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **rec)
    return rec


def build_landscapes(datasets, cfg, log=print):
    """Return a list of per-variant records (dict) in a stable order."""
    cdir = os.path.join(cfg.cache_dir, "landscape", cfg.grid_key())
    cfg_d = dict(k_min=cfg.k_min, k_max=cfg.k_max, metrics=list(cfg.metrics),
                 km_n_init=cfg.km_n_init, km_max_iter=cfg.km_max_iter, algos=list(cfg.algos))
    jobs, tags = [], []
    for di, ds in enumerate(datasets):
        rng = np.random.default_rng(cfg.seed * 1000 + di)
        for vi, var in enumerate(make_variants(ds, cfg, rng)):
            path = os.path.join(cdir, f"{ds['name']}_{vi}.npz")
            seed = cfg.seed * 100003 + di * 131 + vi
            jobs.append((path, var["X"], var["y"], ds["info"], cfg_d, seed))
            tags.append(dict(dataset=ds["name"], gid=di, modality=ds["modality"],
                             variant=vi, kind=var["kind"]))
    log(f"Computing exhaustive landscapes for {len(jobs)} variants "
        f"({len(cfg.axis_names)} configurations x {len(cfg.ks)} k = {len(cfg.axis_names) * len(cfg.ks)} cells each) ...")
    res = Parallel(n_jobs=cfg.n_jobs, verbose=5)(delayed(_process)(j) for j in jobs)
    recs = []
    for t, r in zip(tags, res):
        r = dict(r)
        r.update(t)
        r["meta_names"] = [str(x) for x in r["meta_names"]]
        recs.append(r)
    return recs
