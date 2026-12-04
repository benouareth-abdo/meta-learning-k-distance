"""Generic genetic algorithm over discrete (index-encoded) genes.

GA1 : genes = (metric index, k index)           -> maximise validity index Phi
GA2 : genes = decision-tree hyper-parameters     -> maximise grouped-CV score
Fitness values are memoised, so the number of *distinct* evaluations is the
real cost measure (a chromosome visited twice is never re-evaluated).
"""
from __future__ import annotations

import numpy as np


def run_ga(domains, fitness, rng, pop=12, gens=6, elite=2, tour=3,
           p_cx=0.9, p_mut=0.2, ordinal=None):
    """domains: list of gene-domain sizes. fitness: tuple(int) -> float (max).
    Returns best chromosome, best fitness, history[(best_so_far, n_evals)], memo (dict of evaluated chromosomes)."""
    ordinal = ordinal or [False] * len(domains)
    memo: dict = {}

    def f(c):
        if c not in memo:
            memo[c] = float(fitness(c))
        return memo[c]

    def rand_ch():
        return tuple(int(rng.integers(d)) for d in domains)

    P, seen = [], set()
    for _ in range(pop * 5):                      # distinct initial individuals
        c = rand_ch()
        if c not in seen:
            seen.add(c)
            P.append(c)
        if len(P) == pop:
            break
    while len(P) < pop:
        P.append(rand_ch())

    best_c, best_f, hist = None, -np.inf, []
    for g in range(gens):
        fit = np.array([f(c) for c in P])
        i = int(fit.argmax())
        if fit[i] > best_f:
            best_f, best_c = float(fit[i]), P[i]
        hist.append((best_f, len(memo)))
        if g == gens - 1:
            break
        order = np.argsort(-fit)
        new = [P[j] for j in order[:elite]]

        def select():
            idx = rng.integers(0, len(P), size=tour)
            return P[int(idx[np.argmax(fit[idx])])]

        while len(new) < pop:
            a, b = select(), select()
            if rng.random() < p_cx:                # uniform crossover
                child = [a[j] if rng.random() < 0.5 else b[j] for j in range(len(domains))]
            else:
                child = list(a)
            for j, d in enumerate(domains):        # mutation
                if rng.random() < p_mut:
                    if ordinal[j] and rng.random() < 0.5:
                        child[j] = int(np.clip(child[j] + rng.choice([-1, 1]), 0, d - 1))
                    else:
                        child[j] = int(rng.integers(d))
            new.append(tuple(child))
        P = new
    return best_c, best_f, hist, memo


def ga1_search(fitness_fn, n_metrics, n_ks, rng, cfg):
    """Search the (metric, k) space for one dataset variant."""
    return run_ga([n_metrics, n_ks], lambda c: fitness_fn(c[0], c[1]), rng,
                  pop=cfg.ga1_pop, gens=cfg.ga1_gens, elite=cfg.ga1_elite,
                  tour=cfg.ga1_tour, p_cx=cfg.ga1_cx, p_mut=cfg.ga1_mut,
                  ordinal=[False, True])
