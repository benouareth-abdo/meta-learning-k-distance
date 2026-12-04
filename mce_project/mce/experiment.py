"""Meta-label generation (exhaustive / GA1), the GA2 decision-tree expert, baselines
(including re-implementations of the key ingredients of related approaches), the dataset-level
repeated cross-validation protocol, ablations, and auxiliary / robustness studies."""
from __future__ import annotations

import itertools
import time
from collections import Counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from .config import PHI_NAMES
from .ga import ga1_search, run_ga

# GA2 search space (index-encoded)
DEPTHS = [2, 3, 4, 5, 6, 7, 8, 10]
LEAVES = [1, 2, 3, 5, 8, 12]
SPLITS = [2, 4, 6, 10, 16, 24]
CRITS = ["gini", "entropy"]
ALPHAS = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05]
DOMAINS = [len(DEPTHS), len(LEAVES), len(SPLITS), len(CRITS), len(ALPHAS)]

M1, M2, M3, M4, M5, M6, M7 = ("Fixed-Euclid+Sil", "Majority", "RF (exh. labels)", "DT-default (exh.)",
                              "DT-default (GA1)", "GA2-DT (exh.)", "GA2-DT (GA1) [proposed]")
R1, R2, R3, R4 = ("kNN-1 (exh.)", "Decoupled RF (exh.)", "Run-time GA1 search", "Run-time random search")
METHODS = [M1, M2, M3, M4, M5, M6, M7, R1, R2, R3, R4]
PROPOSED = M7
# --- improvements added after Experiments 1-2 (switched on with cfg.improved / --improved)
N1, N2, N3, N4, N5, N6 = ("Profile-RF (exh.)", "Profile-RF + Euclid fallback", "Profile-RF, Euclid k",
                          "RF (GA1 labels)", "GA2-DT regret-fit (GA1)", "GA2-DT regret-fit (exh.)")
TAUS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 2.0)      # fallback thresholds (2.0 = always use the Euclidean fallback)
LANDMARK_RUNS = 3                      # k-means runs needed by the landmarking meta-features


# ---------------------------------------------------------------- data
def canon_cell(P, eps, visited=None):
    """Canonical optimum of a score grid P (M,K): among cells within `eps` (fraction of the score range)
    of the best, the one with the smallest k, then the smallest configuration index. eps=0 -> plain argmax.
    `visited`: restrict to these (m,k) cells (GA1 only knows the cells it evaluated)."""
    if visited is None:
        if eps <= 0:
            return tuple(int(v) for v in np.unravel_index(int(P.argmax()), P.shape))
        cells = np.argwhere(np.ones_like(P, dtype=bool))
    else:
        cells = np.array(list(visited))
    vals = P[cells[:, 0], cells[:, 1]]
    best, lo = vals.max(), vals.min()
    keep = vals >= best - eps * (best - lo) - 1e-12
    cand = cells[keep]
    j = np.lexsort((cand[:, 0], cand[:, 1]))[0]
    return int(cand[j, 0]), int(cand[j, 1])


class Meta:
    """Arrays over the N meta-samples (dataset variants)."""

    def __init__(self, recs, cfg):
        self.cfg = cfg
        self.ks = np.array(cfg.ks)
        self.axis = list(cfg.axis_names)
        self.M, self.K = len(self.axis), len(cfg.ks)
        self.names = recs[0]["meta_names"]
        self.X = np.array([r["meta"] for r in recs])
        self.G = np.array([r["G"] for r in recs])              # N,M,K,7
        self.T = np.array([r["T"] for r in recs])              # N,M,K
        self.gid = np.array([r["gid"] for r in recs])
        self.dataset = np.array([r["dataset"] for r in recs])
        self.modality = np.array([r["modality"] for r in recs])
        self.kind = np.array([r["kind"] for r in recs])
        self.n_classes = np.array([int(r["n_classes"]) for r in recs])
        self.N = len(recs)
        self.euc = self.axis.index(cfg.euclid_name)
        self.set_phi(cfg.phi)

    def phi_tensor(self, phi):
        if phi == "sil_euc_bal":
            return np.where(self.G[..., 5] >= self.cfg.bal_min_frac, self.G[..., 1], -1.0)
        return self.G[..., PHI_NAMES.index(phi)]

    def set_phi(self, phi):
        self.phi = phi
        self.P = self.phi_tensor(phi)                          # N,M,K
        self.ref = np.array([canon_cell(self.P[i], self.cfg.label_eps) for i in range(self.N)])

    @property
    def phi_rt(self):
        """Criterion usable at deployment time by run-time search baselines (never needs class labels)."""
        return "sil_euc_bal" if self.phi == "ari" else self.phi

    def rel_regret(self, i, mi, ki):
        P = self.P[i]
        return float((P.max() - P[mi, ki]) / (P.max() - P.min() + 1e-12))


def to_y(ref, ks):
    return np.stack([ref[:, 0], ks[ref[:, 1]]], 1)


def y_to_idx(yhat, ks, M):
    mi = np.clip(np.rint(yhat[:, 0]).astype(int), 0, M - 1)
    ki = np.clip(np.rint(yhat[:, 1]).astype(int) - ks[0], 0, len(ks) - 1)
    return mi, ki


# ----------------------------------------------------------------- GA1
def _ga1_cfg(cfg, pop, gens):
    return type("c", (), dict(ga1_pop=pop, ga1_gens=gens, ga1_elite=cfg.ga1_elite, ga1_tour=cfg.ga1_tour,
                              ga1_cx=cfg.ga1_cx, ga1_mut=cfg.ga1_mut))


def ga1_labels(meta, cfg, seed=0, pop=None, gens=None, Pt=None):
    """GA1 on every meta-sample (fitness = lookup in the cached landscape). Pt: score tensor override."""
    Pt = meta.P if Pt is None else Pt
    pop, gens = pop or cfg.ga1_pop, gens or cfg.ga1_gens
    c = _ga1_cfg(cfg, pop, gens)
    lab, nev, tga = np.zeros((meta.N, 2), int), np.zeros(meta.N, int), np.zeros(meta.N)
    for i in range(meta.N):
        rng = np.random.default_rng(seed * 7919 + i)
        P = Pt[i]
        (mi, ki), _, _, memo = ga1_search(lambda m, k: P[m, k], meta.M, meta.K, rng, c)
        if cfg.label_eps > 0:
            mi, ki = canon_cell(P, cfg.label_eps, memo.keys())
        lab[i] = (mi, ki)
        nev[i] = len(memo)
        tga[i] = sum(meta.T[i][m, k] for (m, k) in memo)
    return lab, nev, tga


def random_search_labels(meta, budget_by_sample, seed=0, Pt=None):
    Pt = meta.P if Pt is None else Pt
    lab = np.zeros((meta.N, 2), int)
    eps = meta.cfg.label_eps
    for i in range(meta.N):
        rng = np.random.default_rng(seed * 104729 + i)
        b = int(min(budget_by_sample[i], meta.M * meta.K))
        cells = rng.choice(meta.M * meta.K, b, replace=False)
        vis = [tuple(np.unravel_index(c, (meta.M, meta.K))) for c in cells]
        if eps > 0:
            lab[i] = canon_cell(Pt[i], eps, vis)
        else:
            best = cells[np.argmax(Pt[i].ravel()[cells])]
            lab[i] = np.unravel_index(best, (meta.M, meta.K))
    return lab


# ----------------------------------------------------------------- GA2
def _tree(theta, seed=0):
    d, l, s, c, a = theta
    return DecisionTreeClassifier(max_depth=DEPTHS[d], min_samples_leaf=LEAVES[l],
                                  min_samples_split=SPLITS[s], criterion=CRITS[c],
                                  ccp_alpha=ALPHAS[a], random_state=seed)


def _score(Ytrue, Ypred, k_tol):
    return 0.5 * np.mean(Ytrue[:, 0] == Ypred[:, 0]) + 0.5 * np.mean(np.abs(Ytrue[:, 1] - Ypred[:, 1]) <= k_tol)


def cv_fitness(theta, X, Y, groups, k_tol, folds, seed=0, leaf_pen=0.05):
    ng = len(np.unique(groups))
    if ng < 2:
        return 0.0
    sc, leaves = [], []
    for tr, va in GroupKFold(n_splits=min(folds, ng)).split(X, Y, groups):
        t = _tree(theta, seed).fit(X[tr], Y[tr])
        sc.append(_score(Y[va], t.predict(X[va]), k_tol))
        leaves.append(t.get_n_leaves() / len(tr))
    return float(np.mean(sc) - leaf_pen * np.mean(leaves))


def ga2_fit(X, Y, groups, cfg, seed):
    rng = np.random.default_rng(seed)
    best, bf, hist, memo = run_ga(
        DOMAINS, lambda th: cv_fitness(th, X, Y, groups, cfg.ga2_k_tol, cfg.ga2_inner_folds, seed),
        rng, pop=cfg.ga2_pop, gens=cfg.ga2_gens, elite=cfg.ga2_elite, tour=cfg.ga2_tour,
        p_cx=cfg.ga2_cx, p_mut=cfg.ga2_mut, ordinal=[True, True, True, False, True])
    tree = _tree(best, seed).fit(X, Y)
    return tree, best, bf, len(memo)


def grid_search_fit(X, Y, groups, cfg, seed=0):
    best, bf = None, -np.inf
    for th in itertools.product(*[range(d) for d in DOMAINS]):
        f = cv_fitness(th, X, Y, groups, cfg.ga2_k_tol, cfg.ga2_inner_folds, seed)
        if f > bf:
            best, bf = th, f
    return _tree(best, seed).fit(X, Y), best, bf, int(np.prod(DOMAINS))



# ------------------------------------------------- profile regression recommender
def profile_targets(meta, ids=None):
    """Per-sample min-max normalised score profile over all cells, flattened to (n, M*K); 1 = best cell."""
    P = meta.P if ids is None else meta.P[ids]
    lo = P.min(axis=(1, 2), keepdims=True)
    hi = P.max(axis=(1, 2), keepdims=True)
    return ((P - lo) / (hi - lo + 1e-12)).reshape(len(P), -1)


def fit_profile(X, T, cfg, seed=0):
    """Multi-output random forest: meta-features -> normalised score of every candidate cell."""
    return RandomForestRegressor(max(20, cfg.rf_trees // 2), min_samples_leaf=2, max_features=0.5,
                                 n_jobs=1, random_state=seed).fit(X, T)


def profile_choose(pred, M, K, euc, fallback_k=None, tau=0.0, mode="all"):
    """Cells chosen from predicted profiles (n, M*K).
    mode 'all': argmax over every cell; 'euc': argmax over the Euclidean row; 'fallback': argmax unless the predicted
    gain over the Euclidean/silhouette fallback cell is <= tau."""
    P = pred.reshape(len(pred), M, K)
    n = len(P)
    if mode == "euc":
        return np.full(n, euc), P[:, euc, :].argmax(1)
    flat = P.reshape(n, -1).argmax(1)
    mi, ki = flat // K, flat % K
    if mode == "fallback":
        for j in range(n):
            gain = P[j, mi[j], ki[j]] - P[j, euc, fallback_k[j]]
            if gain <= tau:
                mi[j], ki[j] = euc, fallback_k[j]
    return mi, ki


def choose_tau(meta, X, T, ids, cfg, seed=0, folds=3):
    """Select the fallback threshold by dataset-level inner CV on the training meta-samples `ids`."""
    gid = meta.gid[ids]
    ng = len(np.unique(gid))
    if ng < 3:
        return 0.05
    tot = {t: [] for t in TAUS}
    for tr, va in GroupKFold(n_splits=min(folds, ng)).split(X[ids], groups=gid):
        m = fit_profile(X[ids[tr]], T[tr], cfg, seed)
        pr = m.predict(X[ids[va]])
        fk = np.array([meta.G[i, meta.euc, :, 1].argmax() for i in ids[va]])
        for t in TAUS:
            mi, ki = profile_choose(pr, meta.M, meta.K, meta.euc, fk, t, "fallback")
            tot[t] += [meta.rel_regret(i, a, b) for i, a, b in zip(ids[va], mi, ki)]
    return min(TAUS, key=lambda t: np.mean(tot[t]))


# ------------------------------------------- GA2 with a regret-based fitness
def cv_fitness_regret(theta, meta, ids, Y, folds, seed=0, leaf_pen=0.02):
    gid = meta.gid[ids]
    ng = len(np.unique(gid))
    if ng < 2:
        return 0.0
    sc, leaves = [], []
    for tr, va in GroupKFold(n_splits=min(folds, ng)).split(meta.X[ids], Y, gid):
        t = _tree(theta, seed).fit(meta.X[ids[tr]], Y[tr])
        mi, ki = y_to_idx(t.predict(meta.X[ids[va]]), meta.ks, meta.M)
        sc.append(np.mean([meta.rel_regret(i, a, b) for i, a, b in zip(ids[va], mi, ki)]))
        leaves.append(t.get_n_leaves() / len(tr))
    return float(-np.mean(sc) - leaf_pen * np.mean(leaves))


def ga2_fit_regret(meta, ids, Y, cfg, seed):
    rng = np.random.default_rng(seed)
    best, bf, hist, memo = run_ga(
        DOMAINS, lambda th: cv_fitness_regret(th, meta, ids, Y, cfg.ga2_inner_folds, seed),
        rng, pop=cfg.ga2_pop, gens=cfg.ga2_gens, elite=cfg.ga2_elite, tour=cfg.ga2_tour,
        p_cx=cfg.ga2_cx, p_mut=cfg.ga2_mut, ordinal=[True, True, True, False, True])
    return _tree(best, seed).fit(meta.X[ids], Y), best, bf, len(memo)


# ------------------------------------------------------------ evaluation
def _score_rows(meta, idx, mi, ki, method, extra, runs):
    rows = []
    for j, i in enumerate(idx):
        rm, rk = meta.ref[i]
        rows.append(dict(
            method=method, idx=int(i), dataset=meta.dataset[i], modality=meta.modality[i],
            exact=float(mi[j] == rm and ki[j] == rk), d_acc=float(mi[j] == rm),
            k_acc=float(ki[j] == rk), k_w1=float(abs(ki[j] - rk) <= 1),
            rel_regret=meta.rel_regret(i, mi[j], ki[j]),
            regret=float(meta.P[i].max() - meta.P[i][mi[j], ki[j]]),
            ari=float(meta.G[i, mi[j], ki[j], 4]), ari_ref=float(meta.G[i, rm, rk, 4]),
            ari_best=float(meta.G[i, :, :, 4].max()),
            runs=float(runs[j] if hasattr(runs, "__len__") else runs), **extra))
    return rows


def _fold_task(meta, ga1_lab, rt_lab, nev, rs_lab, extra_labs, tr, te, rep, fold, seed, cfg):
    X, ks = meta.X, meta.ks
    rows, hp = [], []
    Yex, Yga = to_y(meta.ref, ks), to_y(ga1_lab, ks)
    ex = dict(rep=rep, fold=fold)
    pred = lambda mdl, A: y_to_idx(mdl.predict(A), ks, meta.M)          # noqa: E731
    # M1: per-dataset search over k with Euclidean distance, k chosen by the (internal) silhouette
    ki = np.array([meta.G[i, meta.euc, :, 1].argmax() for i in te])
    rows += _score_rows(meta, te, np.full(len(te), meta.euc), ki, M1, ex, meta.K)
    # M2: majority
    mj = Counter(map(tuple, Yex[tr])).most_common(1)[0][0]
    rows += _score_rows(meta, te, np.full(len(te), mj[0]), np.full(len(te), mj[1] - ks[0]), M2, ex, 0)
    # M3: RF (joint, multi-output)
    rf = RandomForestClassifier(cfg.rf_trees, random_state=seed, n_jobs=1).fit(X[tr], Yex[tr])
    mi, ki = pred(rf, X[te])
    rows += _score_rows(meta, te, mi, ki, M3, ex, LANDMARK_RUNS)
    # M4/M5: default trees
    for name, Y in ((M4, Yex), (M5, Yga)):
        t = DecisionTreeClassifier(random_state=seed).fit(X[tr], Y[tr])
        mi, ki = pred(t, X[te])
        rows += _score_rows(meta, te, mi, ki, name, ex, LANDMARK_RUNS)
    # M6/M7: GA2 trees
    def ga2_rows(name, Y, regret_fit=False):
        t0 = time.perf_counter()
        if regret_fit:
            t, best, bf, ne = ga2_fit_regret(meta, tr, Y[tr], cfg, seed)
        else:
            t, best, bf, ne = ga2_fit(X[tr], Y[tr], meta.gid[tr], cfg, seed)
        mi, ki = pred(t, X[te])
        hp.append(dict(method=name, rep=rep, fold=fold, depth=DEPTHS[best[0]], leaf=LEAVES[best[1]],
                       split=SPLITS[best[2]], crit=CRITS[best[3]], alpha=ALPHAS[best[4]],
                       leaves=int(t.get_n_leaves()), cv_fit=bf, n_evals=ne, time=time.perf_counter() - t0))
        return _score_rows(meta, te, mi, ki, name, ex, LANDMARK_RUNS)
    rows += ga2_rows(M6, Yex)
    rows += ga2_rows(M7, Yga)
    # R1: 1-NN meta-learner (nearest training dataset in standardized meta-feature space)
    sc = StandardScaler().fit(X[tr])
    knn = KNeighborsClassifier(1).fit(sc.transform(X[tr]), Yex[tr])
    mi, ki = y_to_idx(knn.predict(sc.transform(X[te])), ks, meta.M)
    rows += _score_rows(meta, te, mi, ki, R1, ex, LANDMARK_RUNS)
    # R2: decoupled single-target forests (metric and k predicted independently)
    rd = RandomForestClassifier(cfg.rf_trees, random_state=seed, n_jobs=1).fit(X[tr], Yex[tr, 0])
    rk = RandomForestClassifier(cfg.rf_trees, random_state=seed + 1, n_jobs=1).fit(X[tr], Yex[tr, 1])
    mi, ki = y_to_idx(np.stack([rd.predict(X[te]), rk.predict(X[te])], 1), ks, meta.M)
    rows += _score_rows(meta, te, mi, ki, R2, ex, LANDMARK_RUNS)
    # R3/R4: run-time search on the test dataset (no meta-learning), same budget
    rows += _score_rows(meta, te, rt_lab[te, 0], rt_lab[te, 1], R3, ex, nev[te])
    rows += _score_rows(meta, te, rs_lab[te, 0], rs_lab[te, 1], R4, ex, nev[te])
    # --- improvements (cfg.improved): profile regression, RF on GA1 labels, regret-fitness GA2
    if cfg.improved:
        T = profile_targets(meta)
        prof = fit_profile(X[tr], T[tr], cfg, seed)
        pr = prof.predict(X[te])
        mi, ki = profile_choose(pr, meta.M, meta.K, meta.euc)
        rows += _score_rows(meta, te, mi, ki, N1, ex, LANDMARK_RUNS)
        mi, ki = profile_choose(pr, meta.M, meta.K, meta.euc, mode="euc")
        rows += _score_rows(meta, te, mi, ki, N3, ex, LANDMARK_RUNS)
        tau = choose_tau(meta, X, T, tr, cfg, seed)
        fk = np.array([meta.G[i, meta.euc, :, 1].argmax() for i in te])
        mi, ki = profile_choose(pr, meta.M, meta.K, meta.euc, fk, tau, "fallback")
        rows += _score_rows(meta, te, mi, ki, N2, dict(ex, tau=tau), meta.K + LANDMARK_RUNS)
        rfg = RandomForestClassifier(cfg.rf_trees, random_state=seed, n_jobs=1).fit(X[tr], Yga[tr])
        mi, ki = pred(rfg, X[te])
        rows += _score_rows(meta, te, mi, ki, N4, ex, LANDMARK_RUNS)
        rows += ga2_rows(N5, Yga, regret_fit=True)
        rows += ga2_rows(N6, Yex, regret_fit=True)
    # additional end-to-end GA1 budgets
    for (p, g), lab in extra_labs.items():
        Y = to_y(lab, ks)
        t = DecisionTreeClassifier(random_state=seed).fit(X[tr], Y[tr])
        mi, ki = pred(t, X[te])
        rows += _score_rows(meta, te, mi, ki, f"DT-default (GA1 {p}x{g})", ex, LANDMARK_RUNS)
        rows += ga2_rows(f"GA2-DT (GA1 {p}x{g})", Y)
    return rows, hp


def run_protocol(meta, ga1_lab, rt_lab, nev, rs_lab, extra_labs, cfg, log=print):
    groups = np.unique(meta.gid)
    nf = min(cfg.n_folds, len(groups))
    tasks = []
    for rep in range(cfg.n_repeats):
        rng = np.random.default_rng(cfg.seed * 31 + rep)
        perm = rng.permutation(groups)
        fold_of = {g: j % nf for j, g in enumerate(perm)}
        f = np.array([fold_of[g] for g in meta.gid])
        for fold in range(nf):
            te, tr = np.where(f == fold)[0], np.where(f != fold)[0]
            tasks.append((tr, te, rep, fold, cfg.seed * 1000 + rep * 50 + fold))
    log(f"Evaluation protocol: {cfg.n_repeats} repeats x {nf} dataset-level folds = {len(tasks)} fits")
    out = Parallel(n_jobs=cfg.n_jobs, verbose=5)(
        delayed(_fold_task)(meta, ga1_lab, rt_lab, nev, rs_lab, extra_labs, tr, te, rep, fold, sd, cfg)
        for tr, te, rep, fold, sd in tasks)
    rows = [r for o in out for r in o[0]]
    hps = [h for o in out for h in o[1]]
    return pd.DataFrame(rows), pd.DataFrame(hps)


# ------------------------------------------------------------- summaries
METRIC_COLS = ["exact", "d_acc", "k_acc", "k_w1", "rel_regret", "ari", "runs"]


def order(df):
    return list(dict.fromkeys(df.method))


def summarize(df):
    """Mean +- std across repetitions of the repetition-level mean."""
    per_rep = df.groupby(["method", "rep"])[METRIC_COLS].mean().reset_index()
    g = per_rep.groupby("method")[METRIC_COLS]
    o = order(df)
    return g.mean().reindex(o), g.std().reindex(o)


def per_dataset(df):
    return df.groupby(["dataset", "method"])[METRIC_COLS].mean()


def _holm(p):
    o = np.argsort(p)
    m, adj, run = len(p), np.zeros(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def wilcoxon_table(df, ref=PROPOSED, col="rel_regret"):
    pd_ = df.groupby(["dataset", "method"])[col].mean().unstack()
    rows = []
    for m in order(df):
        if m == ref:
            continue
        a, b = pd_[ref].values, pd_[m].values
        diff = a - b
        try:
            p = float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue)
        except ValueError:
            p = 1.0
        rows.append(dict(baseline=m, mean_ref=float(a.mean()), mean_base=float(b.mean()),
                         wins=int((diff < 0).sum()) if col == "rel_regret" else int((diff > 0).sum()),
                         ties=int((diff == 0).sum()), n=len(a), p=p))
    out = pd.DataFrame(rows)
    out["p_holm"] = _holm(out.p.values)
    return out


def bootstrap_ci(df, ref=PROPOSED, col="rel_regret", B=10000, seed=0):
    """95% bootstrap CI (over datasets) of the mean paired difference ref - method (negative = ref better for regret)."""
    pd_ = df.groupby(["dataset", "method"])[col].mean().unstack()
    rng = np.random.default_rng(seed)
    n = len(pd_)
    idx = rng.integers(0, n, (B, n))
    rows = []
    for m in order(df):
        if m == ref:
            continue
        d = (pd_[ref] - pd_[m]).values
        bs = d[idx].mean(1)
        rows.append(dict(baseline=m, diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)),
                         hi=float(np.percentile(bs, 97.5))))
    return pd.DataFrame(rows)


# ------------------------------------------------------- auxiliary studies
def ga1_study(meta, cfg, seeds=5):
    """GA1 vs exhaustive and vs random search at equal budget; label stability across GA1 seeds."""
    rows = []
    full_t = meta.T.reshape(meta.N, -1).sum(1)
    cells = meta.M * meta.K
    budgets = sorted(set(tuple(b) for b in cfg.ga1_sweep) | {(cfg.ga1_pop, cfg.ga1_gens)})
    for pop, gens in budgets:
        lab0 = None
        for s in range(seeds):
            lab, nev, tga = ga1_labels(meta, cfg, s, pop, gens)
            if s == 0:
                lab0 = lab
            rs = random_search_labels(meta, nev, s)
            for method, L in (("GA1", lab), ("Random search", rs)):
                rr = np.array([meta.rel_regret(i, *L[i]) for i in range(meta.N)])
                rows.append(dict(method=method, pop=pop, gens=gens, seed=s,
                                 exact=float(np.mean(np.all(L == meta.ref, 1))),
                                 d_acc=float(np.mean(L[:, 0] == meta.ref[:, 0])),
                                 k_w1=float(np.mean(np.abs(L[:, 1] - meta.ref[:, 1]) <= 1)),
                                 rel_regret=float(rr.mean()), evals=float(nev.mean()),
                                 eval_frac=float(nev.mean() / cells),
                                 time_frac=float((tga.sum() / full_t.sum()) if method == "GA1" else nev.mean() / cells),
                                 seed_agree=float(np.mean(np.all(L == lab0, 1))) if s > 0 and method == "GA1" else np.nan,
                                 is_default=(pop, gens) == (cfg.ga1_pop, cfg.ga1_gens)))
    return pd.DataFrame(rows)


def criterion_agreement(meta):
    names = ["sil_own", "sil_euc", "neg_dbi", "ch", "sil_euc_bal", "ari"]
    ref = {}
    for ph in names:
        T = meta.phi_tensor(ph)
        flat = T.reshape(meta.N, -1).argmax(1)
        ref[ph] = np.stack(np.unravel_index(flat, (meta.M, meta.K)), 1)
    rows = []
    for a, b in itertools.combinations(names, 2):
        rows.append(dict(a=a, b=b, exact=float(np.mean(np.all(ref[a] == ref[b], 1))),
                         d=float(np.mean(ref[a][:, 0] == ref[b][:, 0])),
                         k_w1=float(np.mean(np.abs(ref[a][:, 1] - ref[b][:, 1]) <= 1))))
    return pd.DataFrame(rows), ref


def label_stability(meta, eps_list=(0.01, 0.02, 0.05)):
    """Ambiguity of the argmax label: size of the near-tie set and share of variants whose near-tie set
    contains several configurations (metric/algorithm) or several k values."""
    rows = []
    for eps in eps_list:
        sizes, amb_cfg, amb_k = [], [], []
        for i in range(meta.N):
            P = meta.P[i]
            thr = P.max() - eps * (P.max() - P.min())
            cand = np.argwhere(P >= thr - 1e-12)
            sizes.append(len(cand))
            amb_cfg.append(len(set(cand[:, 0])) > 1)
            amb_k.append(len(set(cand[:, 1])) > 1)
        rows.append(dict(eps=eps, median_cells=float(np.median(sizes)), mean_cells=float(np.mean(sizes)),
                         share_config_ambiguous=float(np.mean(amb_cfg)), share_k_ambiguous=float(np.mean(amb_k))))
    return pd.DataFrame(rows)


def label_diagnostics(meta, min_labels=5):
    """Properties of the selected optimum, per configuration: is Chebyshev's dominance a small/unbalanced-cluster artefact?"""
    rows = []
    for ci, name in enumerate(meta.axis):
        sel = np.where(meta.ref[:, 0] == ci)[0]
        if len(sel) < min_labels:
            continue
        cells = meta.G[sel, ci, meta.ref[sel, 1]]                  # (n_sel, 7)
        rows.append(dict(config=name, n=len(sel), share_k2=float(np.mean(meta.ks[meta.ref[sel, 1]] == 2)),
                         sil_euc=float(cells[:, 1].mean()), min_frac=float(cells[:, 5].mean()),
                         share_min_frac_lt5=float(np.mean(cells[:, 5] < 0.05)), balance=float(cells[:, 6].mean())))
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def final_expert(meta, ga1_lab, cfg):
    """Fit the deliverable expert on ALL meta-samples + timing of GA2 vs grid search."""
    Y = to_y(ga1_lab, meta.ks)
    t0 = time.perf_counter()
    tree, best, bf, nev = ga2_fit(meta.X, Y, meta.gid, cfg, cfg.seed)
    t_ga = time.perf_counter() - t0
    t0 = time.perf_counter()
    gtree, gbest, gbf, gnev = grid_search_fit(meta.X, Y, meta.gid, cfg, cfg.seed)
    t_gs = time.perf_counter() - t0
    rules = export_text(tree, feature_names=list(meta.names), max_depth=6)
    imp = pd.Series(tree.feature_importances_, index=meta.names).sort_values(ascending=False)
    info = dict(theta=dict(depth=DEPTHS[best[0]], leaf=LEAVES[best[1]], split=SPLITS[best[2]],
                           crit=CRITS[best[3]], alpha=ALPHAS[best[4]]), cv_fit=bf, ga2_evals=nev,
                ga2_time=t_ga, grid_evals=gnev, grid_time=t_gs, grid_best_fit=gbf,
                leaves=int(tree.get_n_leaves()), depth_real=int(tree.get_depth()))
    return tree, rules, imp, info
