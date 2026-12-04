"""Central configuration and run profiles."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace

METRICS = ("euclidean", "manhattan", "chebyshev", "cosine",
           "correlation", "canberra", "mahalanobis", "fractional")
# extended candidate set (11 dissimilarities)
EXT_METRICS = METRICS + ("minkowski1.5", "minkowski3", "minkowski0.75")

# Channels stored in every grid cell (last axis of the landscape tensor).
PHI_NAMES = ("sil_own", "sil_euc", "neg_dbi", "ch", "ari", "min_frac", "balance")
# Labelling criteria selectable with --phi ("sil_euc_bal" = Euclidean silhouette, but a partition whose
# smallest cluster holds less than `bal_min_frac` of the objects is declared invalid; "ari" = external criterion
# computed against the known classes of the TRAINING datasets only, which the expert learns to anticipate).
VALID_PHI = ("sil_own", "sil_euc", "neg_dbi", "ch", "sil_euc_bal", "ari")


@dataclass
class Config:
    profile: str = "full"
    out_dir: str = "results"
    cache_dir: str = "cache"
    seed: int = 0
    offline: bool = False          # only bundled/synthetic datasets (no download)
    algos: tuple = ("kmeans",)     # subset of kmeans | average | kmedoids (several => algorithm gene)
    n_datasets: int = 30
    only: tuple = ()               # restrict to these dataset names
    # --- data preparation
    n_max: int = 2000              # max samples kept per dataset
    max_dim: int = 30              # PCA target dimension for wide data
    # --- meta-sample generation
    variants: int = 10             # variants per dataset (incl. the original)
    variant_n_max: int = 600
    # --- candidate configuration space K x M
    k_min: int = 2
    k_max: int = 20
    metrics: tuple = METRICS
    phi: str = "sil_euc"           # labelling criterion (one of VALID_PHI)
    bal_min_frac: float = 0.02     # minimum cluster share for the "_bal" criterion
    label_eps: float = 0.0         # tie tolerance (normalised) for canonical labels; 0 = plain argmax
    improved: bool = False         # add the profile-regression recommenders, RF on GA1 labels and regret-fitness GA2
    km_n_init: int = 2
    km_max_iter: int = 30
    # --- GA1 (labels)
    ga1_pop: int = 12
    ga1_gens: int = 6
    ga1_elite: int = 2
    ga1_tour: int = 3
    ga1_cx: float = 0.9
    ga1_mut: float = 0.25
    ga1_budgets: tuple = ()        # extra (pop, gens) budgets run end-to-end (M5/M7 variants)
    ga1_sweep: tuple = ((6, 3), (8, 4), (12, 6), (16, 10), (24, 15))   # label-search study
    # --- GA2 (tree)
    ga2_pop: int = 20
    ga2_gens: int = 15
    ga2_elite: int = 2
    ga2_tour: int = 3
    ga2_cx: float = 0.9
    ga2_mut: float = 0.2
    ga2_inner_folds: int = 3
    ga2_k_tol: int = 1             # tolerance (in k units) in the GA2 fitness
    # --- evaluation
    n_repeats: int = 10
    n_folds: int = 5
    rf_trees: int = 200
    n_jobs: int = -1

    @property
    def ks(self):
        return list(range(self.k_min, self.k_max + 1))

    @property
    def algo(self):
        return self.algos[0]

    @property
    def axis_names(self):
        """Names of the first axis of the landscape: metrics, or 'algo:metric' when several algorithms."""
        if len(self.algos) == 1:
            return list(self.metrics)
        return [f"{a}:{m}" for a in self.algos for m in self.metrics]

    @property
    def euclid_name(self):
        return "euclidean" if len(self.algos) == 1 else f"{self.algos[0]}:euclidean"

    @property
    def tag(self):
        base = "ext" if len(self.algos) > 1 else self.algos[0]
        t = f"{base}_{self.phi}"
        if self.label_eps > 0:
            t += f"_eps{self.label_eps:g}"
        if self.profile != "full" and self.profile != "extended":
            t += f"_{self.profile}"
        if self.improved:
            t += "_imp"
        if self.seed != 0:
            t += f"_s{self.seed}"
        return t

    def grid_key(self) -> str:
        """Hash of the fields that determine the cached landscapes."""
        d = {k: getattr(self, k) for k in (
            "seed", "n_max", "max_dim", "variants", "variant_n_max", "k_min",
            "k_max", "metrics", "km_n_init", "km_max_iter", "algos")}
        d["stats"] = 7                     # number of channels stored per cell
        return hashlib.md5(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)

    @staticmethod
    def from_json(text: str) -> "Config":
        d = json.loads(text)
        for k in ("metrics", "algos", "only"):
            if k in d:
                d[k] = tuple(d[k])
        for k in ("ga1_budgets", "ga1_sweep"):
            if k in d:
                d[k] = tuple(tuple(x) for x in d[k])
        if "algo" in d:                      # results of Experiment 1 stored a single 'algo'
            d["algos"] = (d.pop("algo"),)
        known = set(Config.__dataclass_fields__)
        return Config(**{k: v for k, v in d.items() if k in known})


PROFILES = {
    # offline sanity check (a few minutes at most, no downloads)
    "smoke": dict(offline=True, n_datasets=8, n_max=250, variants=4, variant_n_max=200,
                  k_max=8, km_n_init=1, km_max_iter=15, ga1_pop=8, ga1_gens=4,
                  ga1_sweep=((6, 3), (8, 4)),
                  ga2_pop=10, ga2_gens=5, n_repeats=2, n_folds=3,
                  rf_trees=50),
    # ~20-40 min on Colab CPU, reduced sizes
    "quick": dict(n_max=1000, variants=5, variant_n_max=400, k_max=12,
                  km_n_init=1, km_max_iter=25, ga1_pop=10, ga1_gens=5,
                  n_repeats=5, rf_trees=100),
    # Experiment 1 of the paper (original protocol: 8 metrics x 19 k, one algorithm)
    "full": dict(),
    # Experiment 2 (pre-specified after Experiment 1): algorithm x 11 metrics x 29 k = 957 cells, larger GA1 budget
    "extended": dict(algos=("kmeans", "kmedoids", "average"), metrics=EXT_METRICS, k_max=30,
                     ga1_pop=24, ga1_gens=15, ga1_budgets=((12, 6), (48, 30)),
                     ga1_sweep=((6, 3), (12, 6), (24, 15), (32, 20), (48, 30))),
    # offline check of the extended code path
    "smoke_ext": dict(offline=True, n_datasets=8, n_max=250, variants=4, variant_n_max=200,
                      algos=("kmeans", "average"), metrics=EXT_METRICS[:5] + EXT_METRICS[8:], k_max=8,
                      km_n_init=1, km_max_iter=15, ga1_pop=10, ga1_gens=5, ga1_budgets=((6, 3),),
                      ga1_sweep=((6, 3), (10, 5)), ga2_pop=10, ga2_gens=5, n_repeats=2, n_folds=3, rf_trees=50),
}


def make_config(profile: str = "full", **overrides) -> Config:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose {list(PROFILES)}")
    kw = dict(PROFILES[profile])
    if kw.get("offline") is None and profile == "smoke":
        kw["offline"] = True
    cfg = Config(profile=profile, **kw)
    clean = {k: v for k, v in overrides.items() if v is not None}
    return replace(cfg, **clean)
