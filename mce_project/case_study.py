#!/usr/bin/env python
"""Application case study: use the trained expert to configure clustering on HELD-OUT real datasets
(never part of the 30 meta-training datasets) for a downstream task that does not use any validity index:
cluster-then-label annotation of unlabelled data (a small random fraction of the objects is labelled by an
expert, every cluster is given the majority label of its labelled members, and all other objects inherit it).

    python case_study.py --run results/ext_sil_euc                       # default held-out datasets
    python case_study.py --run results/ext_sil_euc --datasets credit-g phoneme spambase
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mce import datasets, deploy                                   # noqa: E402
from mce.clustering import PreparedVariant                          # noqa: E402
from mce.config import PHI_NAMES                                    # noqa: E402
from mce.report import esc, tex_table                               # noqa: E402


def phi_grid(G, phi, thr):
    if phi == "sil_euc_bal":
        return np.where(G[..., 5] >= thr, G[..., 1], -1.0)
    return G[..., PHI_NAMES.index(phi)]


def cluster_label_accuracy(labels, y, frac, draws, rng):
    """Mean accuracy of cluster-then-label with a `frac` share of labelled objects."""
    n = len(y)
    classes, yi = np.unique(y, return_inverse=True)
    nb = max(int(round(frac * n)), len(classes))
    _, cl = np.unique(labels, return_inverse=True)
    accs = []
    for _ in range(draws):
        lab_idx = rng.choice(n, nb, replace=False)
        glob = np.bincount(yi[lab_idx], minlength=len(classes)).argmax()
        pred = np.full(n, glob)
        for c in range(cl.max() + 1):
            m = lab_idx[cl[lab_idx] == c]
            if len(m):
                pred[cl == c] = np.bincount(yi[m], minlength=len(classes)).argmax()
        mask = np.ones(n, bool)
        mask[lab_idx] = False
        accs.append(float((pred[mask] == yi[mask]).mean()))
    return float(np.mean(accs))


def grid_with_downstream(pv, algos, ks, y, frac, draws, seed):
    A, M, K = len(algos), len(pv.metrics), len(ks)
    G = np.zeros((A * M, K, 7))
    D = np.zeros((A * M, K))
    for ai, a in enumerate(algos):
        pv.algo = a
        for mi in range(M):
            for ki, k in enumerate(ks):
                rng = np.random.default_rng(pv.seed_base + 1000 * mi + k)
                lab = pv.cluster(mi, k, rng)
                G[ai * M + mi, ki] = pv.scores(lab, mi)
                D[ai * M + mi, ki] = cluster_label_accuracy(lab, y, frac, draws, np.random.default_rng(seed + k))
    return G, D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results folder containing expert.joblib")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=800, help="objects per dataset used for the case study")
    ap.add_argument("--label-frac", type=float, default=0.05)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--internal", default="sil_euc_bal", help="internal criterion of the exhaustive-search baseline")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    ex = deploy.load_expert(os.path.join(a.run, "expert.joblib"))
    cfg = ex["cfg"]
    cfg.cache_dir = a.cache
    used = set(pd.read_csv(os.path.join(a.run, "datasets_used.csv")).name)
    names = a.datasets or datasets.HELDOUT_DEFAULT
    out = os.path.join(a.run, "case_study")
    os.makedirs(out, exist_ok=True)
    ks = np.array(ex["ks"])
    rows, expl = [], []
    for nm in names:
        if nm in used:
            print(f"[skip] {nm}: part of the meta-training datasets")
            continue
        try:
            ds = datasets.load_one(nm, cfg, a.seed)
        except Exception as e:                                         # noqa: BLE001
            print(f"[FAIL] {nm}: {repr(e)[:100]}")
            continue
        X, y = ds["X"], ds["y"]
        if len(X) > a.n:
            idx = np.random.default_rng(a.seed).choice(len(X), a.n, replace=False)
            X, y = X[idx], y[idx]
        X = (X - X.mean(0)) / (X.std(0) + 1e-12)
        pv = PreparedVariant(X, y, cfg.metrics, seed_base=a.seed, n_init=cfg.km_n_init, max_iter=cfg.km_max_iter)
        print(f"[run]  {nm}: n={len(X)} p={X.shape[1]} classes={len(np.unique(y))} -> {len(ex['axis']) * len(ks)} cells")
        G, D = grid_with_downstream(pv, cfg.algos, ks, y, a.label_frac, a.draws, a.seed)
        P = phi_grid(G, a.internal, cfg.bal_min_frac)          # internal criterion: usable without labels
        mi_e, k_e, name_e, rule = deploy.recommend(ex, X, ds["info"]["sparsity"], ds["info"]["p_raw"], a.seed)
        ki_e = int(k_e - ks[0])
        euc = ex["axis"].index(cfg.euclid_name)
        cells = {
            "Expert (proposed)": (mi_e, ki_e),
            "Euclid+best k": (euc, int(G[euc, :, 1].argmax())),
            "Majority": (ex["majority"][0], int(ex["majority"][1] - ks[0])),
            "Exhaustive internal search": tuple(int(v) for v in np.unravel_index(P.argmax(), P.shape)),
        }
        if ex.get("profile"):
            pa, pb, pc = deploy.recommend_profile(ex, X, ds["info"]["sparsity"], ds["info"]["p_raw"],
                                                  int(G[euc, :, 1].argmax()), a.seed)
            cells["Profile-RF"] = pa
            cells["Profile-RF + Euclid fallback"] = pb
            cells["Profile-RF, Euclid k"] = pc
        lo, hi = float(D.min()), float(D.max())
        row = dict(dataset=nm, modality=ds["modality"], n=len(X), classes=len(np.unique(y)),
                   oracle=hi, grid_mean=float(D.mean()))
        for m, (i, k) in cells.items():
            row[m] = float(D[i, k])
            row[m + " | regret"] = (hi - D[i, k]) / (hi - lo + 1e-12)
        row["expert_config"] = f"{name_e}, k={k_e}"
        rows.append(row)
        expl.append(f"{nm}: recommended {name_e}, k={k_e}\n    because {rule}\n")
    if not rows:
        sys.exit("No held-out dataset could be processed.")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "case_study.csv"), index=False)
    open(os.path.join(out, "explain.txt"), "w").write("\n".join(expl))
    methods = list(cells.keys())
    short = {"Expert (proposed)": "Expert", "Euclid+best k": "Euclid+best $k$", "Majority": "Majority",
             "Exhaustive internal search": "Exh. internal", "Profile-RF": "Profile-RF",
             "Profile-RF + Euclid fallback": "Profile+fallback", "Profile-RF, Euclid k": "Profile, Euclid $k$"}
    hdr = ["Dataset", "Modality", "Classes"] + [short[m] for m in methods] + ["Best cell", "Grid mean"]
    trows = []
    for _, r in df.iterrows():
        trows.append([esc(r.dataset), esc(r.modality), str(int(r.classes))] +
                     [f"{r[m]:.3f}" for m in methods] + [f"{r.oracle:.3f}", f"{r.grid_mean:.3f}"])
    trows.append(["\\midrule\nMean", "", ""] + [f"{df[m].mean():.3f}" for m in methods] +
                 [f"{df.oracle.mean():.3f}", f"{df.grid_mean.mean():.3f}"])
    tex_table(os.path.join(out, "case_study.tex"), hdr, trows, align="llr" + "r" * (len(methods) + 2))
    rr = [[m, f"{df[m + ' | regret'].mean():.3f}", f"{df[m + ' | regret'].std():.3f}"] for m in methods]
    tex_table(os.path.join(out, "case_regret.tex"), ["Method", "Mean downstream regret", "Std"], rr, align="lrr")
    print(df[["dataset"] + methods + ["oracle"]].round(3).to_string(index=False))
    print(df[[m + " | regret" for m in methods]].mean().round(3).to_string())
    print(open(os.path.join(out, "explain.txt")).read())


if __name__ == "__main__":
    main()
