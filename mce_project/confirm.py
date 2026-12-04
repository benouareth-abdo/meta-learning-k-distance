"""Confirmatory evaluation of the recommenders on datasets that played no role in any design decision.

All models are trained ONCE on the 30 original meta-training datasets (cached landscapes of Experiments 2-3) and
evaluated on a frozen pool of new datasets (`mce.datasets.CONFIRM`).  No parameter is tuned on the new datasets.

Pre-specified hypotheses (see CONFIRMATION_PROTOCOL.md): H1 Profile-RF has a lower mean per-dataset regret than
Fixed-Euclid+Sil; H2 than Majority, RF and the tree; tests are two-sided Wilcoxon signed-rank at the dataset level
with Holm correction; effect sizes are reported with bootstrap confidence intervals over datasets.

  python confirm.py --phi ari --cache $CACHE --out $OUT --n-confirm 70
  python confirm.py --phi sil_euc_bal --cache $CACHE --out $OUT --n-confirm 70
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mce import datasets, landscape                                     # noqa: E402
from mce import experiment as ex                                       # noqa: E402
from mce.config import make_config                                     # noqa: E402

warnings.filterwarnings("ignore")
REF = "Profile-RF (exh.)"


def regrets(meta, mi, ki):
    return np.array([meta.rel_regret(i, a, b) for i, (a, b) in enumerate(zip(mi, ki))])


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def tex(path, header, rows, align):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\\begin{tabular}{" + align + "}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n")
        for r in rows:
            f.write(" & ".join(r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="extended")
    ap.add_argument("--phi", default="ari", choices=["ari", "sil_euc_bal", "sil_euc"])
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-confirm", type=int, default=70)
    ap.add_argument("--variants", type=int, default=4, help="variants per confirmation dataset (3-4 keeps the cost low)")
    ap.add_argument("--model-seeds", type=int, default=5, help="repetitions of the stochastic models (forests, GA2)")
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--label-eps", type=float, default=None)
    a = ap.parse_args()

    cfg = make_config(a.profile, phi=a.phi, cache_dir=a.cache, seed=a.seed, n_jobs=a.n_jobs, label_eps=a.label_eps)
    out_dir = os.path.join(a.out, f"confirm_{a.phi}" + ("" if a.seed == 0 else f"_s{a.seed}"))
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    print("[1/4] Meta-training datasets (the original 30; landscapes are reused from the cache)")
    dss, _ = datasets.load_all(cfg)
    meta_tr = ex.Meta(landscape.build_landscapes(dss, cfg), cfg)
    print(f"      {meta_tr.N} meta-samples from {len(np.unique(meta_tr.gid))} datasets")

    print("[2/4] Confirmation datasets")
    dsc, failed = datasets.load_confirm(cfg, a.n_confirm)
    pd.DataFrame([dict(name=d["name"], modality=d["modality"], source=d["source"], n=len(d["y"]), p=d["X"].shape[1],
                       classes=d["info"]["n_classes"]) for d in dsc]).to_csv(os.path.join(out_dir, "datasets_confirm.csv"), index=False)
    pd.DataFrame(failed, columns=["name", "error"]).to_csv(os.path.join(out_dir, "datasets_failed.csv"), index=False)
    if len(dsc) < min(10, a.n_confirm):
        sys.exit("Too few confirmation datasets loaded - check the network.")
    cfg_c = replace(cfg, variants=a.variants)
    meta_te = ex.Meta(landscape.build_landscapes(dsc, cfg_c), cfg_c)
    assert list(meta_te.names) == list(meta_tr.names) and meta_te.axis == meta_tr.axis, "meta-feature/axis mismatch"
    print(f"      {meta_te.N} test meta-samples from {len(np.unique(meta_te.gid))} datasets")

    print("[3/4] Training on the original datasets and evaluating on the new ones")
    X_tr, X_te, ks = meta_tr.X, meta_te.X, meta_tr.ks
    M, K, euc = meta_tr.M, meta_tr.K, meta_tr.euc
    Yex = ex.to_y(meta_tr.ref, ks)
    ga1_lab, _, _ = ex.ga1_labels(meta_tr, cfg, seed=cfg.seed)
    Yga = ex.to_y(ga1_lab, ks)
    Ttr = ex.profile_targets(meta_tr)
    tau = ex.choose_tau(meta_tr, X_tr, Ttr, np.arange(meta_tr.N), cfg, cfg.seed)
    print(f"      fallback threshold chosen on the training datasets: tau={tau}")
    Pt = meta_te.phi_tensor(meta_te.phi_rt)
    rt_lab, nev, _ = ex.ga1_labels(meta_te, cfg_c, seed=cfg.seed, Pt=Pt)
    rs_lab = ex.random_search_labels(meta_te, nev, seed=cfg.seed, Pt=Pt)
    fk = np.array([meta_te.G[i, euc, :, 1].argmax() for i in range(meta_te.N)])
    mj = Counter(map(tuple, Yex)).most_common(1)[0][0]
    n_te = meta_te.N
    reg, runs = {}, {}

    def add(name, mi, ki, r):
        reg.setdefault(name, []).append(regrets(meta_te, mi, ki))
        runs[name] = r

    add("Fixed-Euclid+Sil", np.full(n_te, euc), fk, K)
    add("Majority", np.full(n_te, mj[0]), np.full(n_te, mj[1] - ks[0]), 0)
    sc = StandardScaler().fit(X_tr)
    knn = KNeighborsClassifier(1).fit(sc.transform(X_tr), Yex)
    mi, ki = ex.y_to_idx(knn.predict(sc.transform(X_te)), ks, M)
    add("kNN-1 (exh.)", mi, ki, ex.LANDMARK_RUNS)
    add("Run-time GA1 search", rt_lab[:, 0], rt_lab[:, 1], float(nev.mean()))
    add("Run-time random search", rs_lab[:, 0], rs_lab[:, 1], float(nev.mean()))
    for s in range(a.model_seeds):
        sd = cfg.seed * 1000 + s
        rf = RandomForestClassifier(cfg.rf_trees, random_state=sd, n_jobs=1).fit(X_tr, Yex)
        add("RF (exh. labels)", *ex.y_to_idx(rf.predict(X_te), ks, M), ex.LANDMARK_RUNS)
        rg = RandomForestClassifier(cfg.rf_trees, random_state=sd, n_jobs=1).fit(X_tr, Yga)
        add("RF (GA1 labels)", *ex.y_to_idx(rg.predict(X_te), ks, M), ex.LANDMARK_RUNS)
        dt = DecisionTreeClassifier(random_state=sd).fit(X_tr, Yex)
        add("DT-default (exh.)", *ex.y_to_idx(dt.predict(X_te), ks, M), ex.LANDMARK_RUNS)
        tree, _, _, _ = ex.ga2_fit(X_tr, Yga, meta_tr.gid, cfg, sd)
        add("GA2-DT (GA1) [proposed tree]", *ex.y_to_idx(tree.predict(X_te), ks, M), ex.LANDMARK_RUNS)
        prof = ex.fit_profile(X_tr, Ttr, cfg, sd)
        pr = prof.predict(X_te)
        add(REF, *ex.profile_choose(pr, M, K, euc), ex.LANDMARK_RUNS)
        add("Profile-RF, Euclid k", *ex.profile_choose(pr, M, K, euc, mode="euc"), ex.LANDMARK_RUNS)
        add("Profile-RF + Euclid fallback", *ex.profile_choose(pr, M, K, euc, fk, tau, "fallback"), K + ex.LANDMARK_RUNS)

    R = pd.DataFrame({n: np.mean(v, 0) for n, v in reg.items()})
    R["dataset"], R["modality"] = meta_te.dataset, meta_te.modality
    pdm = R.groupby("dataset").mean(numeric_only=True)
    mod = R.groupby("dataset").modality.first()
    pdm.to_csv(os.path.join(out_dir, "per_dataset_regret.csv"))

    print("[4/4] Statistics")
    rng = np.random.default_rng(0)
    order = ["Majority", "Fixed-Euclid+Sil", "kNN-1 (exh.)", "DT-default (exh.)", "RF (exh. labels)", "RF (GA1 labels)",
             "GA2-DT (GA1) [proposed tree]", "Profile-RF, Euclid k", "Profile-RF + Euclid fallback", REF,
             "Run-time random search", "Run-time GA1 search"]
    rows = []
    for n in order:
        v = pdm[n].values
        bs = [rng.choice(v, len(v)).mean() for _ in range(5000)]
        rows.append([n, f"{v.mean():.3f}", f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]", f"{runs[n]:.0f}"])
    tex(os.path.join(out_dir, "tables", "summary.tex"), ["Method", "Mean regret", "95\\% CI (datasets)", "Runs"], rows, "lrrr")
    base = [o for o in order if o != REF]
    ps, st = [], []
    for o in base:
        d = (pdm[REF] - pdm[o]).dropna()
        try:
            p = wilcoxon(d).pvalue
        except ValueError:
            p = 1.0
        bs = [rng.choice(d.values, len(d)).mean() for _ in range(10000)]
        st.append([o, d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), int((d < 0).sum()), int((d == 0).sum()),
                   int((d > 0).sum())])
        ps.append(p)
    adj = holm(ps)
    rows = [[r[0], f"{r[1]:+.3f}", f"[{r[2]:+.3f}, {r[3]:+.3f}]", f"{r[4]}/{r[5]}/{r[6]}",
             "<0.001" if q < 0.001 else f"{q:.3f}"] for r, q in zip(st, adj)]
    tex(os.path.join(out_dir, "tables", "profile_vs.tex"),
        ["Baseline", "Mean difference", "95\\% CI", "W/T/L", "$p_{\\mathrm{Holm}}$"], rows, "lrrrr")
    cols = ["Majority", "Fixed-Euclid+Sil", "RF (exh. labels)", "GA2-DT (GA1) [proposed tree]", REF]
    t = pdm[cols].groupby(mod).mean()
    cnt = mod.value_counts()
    tex(os.path.join(out_dir, "tables", "modality.tex"), ["Modality", "\\#", "Majority", "Fixed Euclid.+Sil", "RF", "Tree", "Profile-RF"],
        [[m, str(cnt[m])] + [f"{x:.3f}" for x in t.loc[m].values] for m in t.index], "lrrrrrr")
    print(f"\n=== Confirmation on {len(pdm)} new datasets, criterion {a.phi} (mean per-dataset regret) ===")
    print(pd.DataFrame(rows_ := [[o, pdm[o].mean(), runs[o]] for o in order], columns=["method", "regret", "runs"]).round(3).to_string(index=False))
    print("\nProfile-RF minus baseline (negative = Profile-RF better):")
    for r, q in zip(st, adj):
        print(f"  {r[0]:32s} {r[1]:+.3f} CI[{r[2]:+.3f},{r[3]:+.3f}] W/T/L={r[4]}/{r[5]}/{r[6]} p_Holm={q:.4f}")
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Results: {out_dir}")


if __name__ == "__main__":
    main()
