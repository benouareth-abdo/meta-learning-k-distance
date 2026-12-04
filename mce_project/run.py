#!/usr/bin/env python
"""Run the whole experimental protocol.

    python run.py --profile smoke              # offline sanity check (minutes)
    python run.py --profile full               # Experiment 1: 8 metrics x 19 k, k-means
    python run.py --profile extended           # Experiment 2: algorithm x 11 metrics x 29 k, larger GA1 budget
    python run.py --profile extended --label-eps 0.02          # canonical (tie-aware) labels
    python run.py --profile extended --phi sil_euc_bal         # silhouette with a minimum cluster size
    python run.py --profile extended --seed 1                  # another seed (aggregate with the others)
"""
import argparse
import os
import sys
import time
from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mce.config import PROFILES, VALID_PHI, make_config               # noqa: E402
from mce import datasets, deploy, experiment as ex, landscape, report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full", choices=list(PROFILES))
    ap.add_argument("--algo", default=None, choices=["kmeans", "average", "kmedoids"],
                    help="single clustering algorithm (overrides the profile's algorithm list)")
    ap.add_argument("--phi", default=None, choices=list(VALID_PHI))
    ap.add_argument("--label-eps", type=float, default=None, help="tie tolerance for canonical labels")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--improved", action="store_true",
                    help="also evaluate profile-regression recommenders, RF on GA1 labels and regret-fitness GA2")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these dataset names")
    ap.add_argument("--n-datasets", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=None)
    a = ap.parse_args()

    cfg = make_config(a.profile, algos=(a.algo,) if a.algo else None, phi=a.phi, cache_dir=a.cache, seed=a.seed,
                      only=tuple(a.only) if a.only else None, n_datasets=a.n_datasets, n_jobs=a.n_jobs,
                      n_repeats=a.repeats, label_eps=a.label_eps, improved=a.improved or None)
    run_dir = os.path.join(a.out, cfg.tag)
    os.makedirs(run_dir, exist_ok=True)
    open(os.path.join(run_dir, "config.json"), "w").write(cfg.to_json())
    t0 = time.time()
    print(f"== profile={cfg.profile} algos={cfg.algos} phi={cfg.phi} eps={cfg.label_eps} seed={cfg.seed} -> {run_dir}")

    print("[1/6] Loading datasets")
    dss, failed = datasets.load_all(cfg)
    if len(dss) < 4:
        sys.exit("Fewer than 4 datasets loaded - check your internet connection.")
    pd.DataFrame([dict(name=d["name"], modality=d["modality"], source=d["source"], n=len(d["y"]),
                       p=d["X"].shape[1], **d["info"]) for d in dss]).to_csv(
        os.path.join(run_dir, "datasets_used.csv"), index=False)
    pd.DataFrame(failed, columns=["name", "error"]).to_csv(os.path.join(run_dir, "datasets_failed.csv"), index=False)

    print("[2/6] Variants, exhaustive landscapes and meta-features")
    recs = landscape.build_landscapes(dss, cfg)
    meta = ex.Meta(recs, cfg)
    print(f"      {meta.N} meta-samples, {len(meta.names)} meta-features, "
          f"{meta.M} configurations x {meta.K} k = {meta.M * meta.K} cells each")

    print("[3/6] GA1 labels (main + extra budgets) and label studies")
    ga1_lab, ga1_nev, ga1_t = ex.ga1_labels(meta, cfg, seed=cfg.seed)
    if cfg.phi == "ari":      # run-time search baselines must not use class labels: optimise an internal index
        Prt = meta.phi_tensor(meta.phi_rt)
        rt_lab, rt_nev, _ = ex.ga1_labels(meta, cfg, seed=cfg.seed, Pt=Prt)
        rs_lab = ex.random_search_labels(meta, rt_nev, seed=cfg.seed, Pt=Prt)
        ga1_nev_rt = rt_nev
    else:
        rt_lab, ga1_nev_rt = ga1_lab, ga1_nev
        rs_lab = ex.random_search_labels(meta, ga1_nev, seed=cfg.seed)
    extra = {tuple(b): ex.ga1_labels(meta, cfg, cfg.seed, *b)[0] for b in cfg.ga1_budgets}
    ga1_df = ex.ga1_study(meta, cfg, seeds=3 if cfg.profile.startswith("smoke") else 5)
    crit_df, _ = ex.criterion_agreement(meta)
    stab_df = ex.label_stability(meta)
    diag_df = ex.label_diagnostics(meta)

    print("[4/6] Dataset-level repeated cross-validation (baselines, ablations, proposed)")
    df, hp = ex.run_protocol(meta, ga1_lab, rt_lab, ga1_nev_rt, rs_lab, extra, cfg)

    print("[5/6] Final expert, tables and figures")
    expert = ex.final_expert(meta, ga1_lab, cfg)
    s = report.make_report(meta, cfg, df, hp, ga1_df, crit_df, ga1_nev, ga1_t, expert,
                           pd.read_csv(os.path.join(run_dir, "datasets_used.csv")), run_dir, stab_df, diag_df)
    mj = Counter(map(tuple, ex.to_y(meta.ref, meta.ks))).most_common(1)[0][0]
    prof = None
    if cfg.improved:                     # profile-regression recommender fitted on all meta-samples
        T = ex.profile_targets(meta)
        allid = np.arange(meta.N)
        prof = dict(model=ex.fit_profile(meta.X, T, cfg, cfg.seed), tau=ex.choose_tau(meta, meta.X, T, allid, cfg, cfg.seed))
    deploy.save_expert(os.path.join(run_dir, "expert.joblib"), expert[0], meta, cfg,
                       (mj[0], mj[1]), profile=prof)

    print("[6/6] Cross-run tables")
    report.cross_report(a.out)
    report.seed_report(a.out, replace(cfg, seed=0).tag)
    mean = pd.DataFrame(s["mean"])
    print("\n=== Summary (mean over repetitions) ===")
    print(mean[["exact", "d_acc", "k_w1", "rel_regret", "ari", "runs"]].round(3).to_string())
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min.  Results: {run_dir}")


if __name__ == "__main__":
    main()
