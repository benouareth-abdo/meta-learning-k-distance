"""Turn raw results into LaTeX tables (results/<run>/tables) and PDF figures
(results/<run>/figs) that the paper includes automatically."""
from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .experiment import (M1, PROPOSED, bootstrap_ci, order, per_dataset, summarize, wilcoxon_table)

OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def esc(s):
    return str(s).replace("\\", "").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def tex_table(path, header, rows, align=None):
    align = align or "l" + "r" * (len(header) - 1)
    lines = [r"\begin{tabular}{%s}" % align, r"\toprule",
             " & ".join(h if ("$" in h or "\\" in h) else esc(h) for h in header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(lines) + "\n")


def pm(m, s, d=3, bold=False):
    t = f"{m:.{d}f}" + (f"$\\pm${s:.{d}f}" if s == s else "")
    return r"\textbf{" + t + "}" if bold else t


def fmt_p(p):
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def short(m):
    return m.replace(" [proposed]", "")


def make_report(meta, cfg, df, hp, ga1_df, crit_df, ga1_nev, ga1_t, expert, dsinfo, out, stab_df, diag_df):
    tdir, fdir = os.path.join(out, "tables"), os.path.join(out, "figs")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(fdir, exist_ok=True)
    tree, rules, imp, info = expert
    methods = order(df)
    open(os.path.join(out, "rules.txt"), "w").write(rules)
    df.to_csv(os.path.join(out, "protocol_rows.csv"), index=False)
    hp.to_csv(os.path.join(out, "ga2_hyperparams.csv"), index=False)
    ga1_df.to_csv(os.path.join(out, "ga1_study.csv"), index=False)
    stab_df.to_csv(os.path.join(out, "label_stability.csv"), index=False)
    diag_df.to_csv(os.path.join(out, "label_diagnostics.csv"), index=False)

    # ---- main table
    mean, std = summarize(df)
    cols = [("exact", r"Exact$\uparrow$"), ("d_acc", r"$d$-acc$\uparrow$"), ("k_acc", r"$k$-acc$\uparrow$"),
            ("k_w1", r"$k\pm1\uparrow$"), ("rel_regret", r"Regret$\downarrow$"), ("ari", r"ARI$\uparrow$")]
    best = {c: (mean[c].idxmin() if c == "rel_regret" else mean[c].idxmax()) for c, _ in cols}
    rows = [[esc(m)] + [pm(mean.loc[m, c], std.loc[m, c], bold=(best[c] == m)) for c, _ in cols] +
            [f"{mean.loc[m, 'runs']:.0f}"] for m in methods]
    tex_table(os.path.join(tdir, "main.tex"), ["Method"] + [h for _, h in cols] + ["Runs"], rows)

    # ---- per-dataset
    pdset = per_dataset(df)
    sel = [m for m in (M1, "RF (exh. labels)", "DT-default (exh.)", PROPOSED) if m in methods]
    ds_order = list(dict.fromkeys(meta.dataset))
    rows = []
    for d in ds_order:
        rows.append([esc(d), esc(meta.modality[list(meta.dataset).index(d)])] +
                    [f"{pdset.loc[(d, m), 'rel_regret']:.3f}" for m in sel] +
                    [f"{pdset.loc[(d, PROPOSED), 'exact']:.2f}"])
    tex_table(os.path.join(tdir, "perdataset.tex"),
              ["Dataset", "Modality"] + [short(m) for m in sel] + ["Exact (prop.)"], rows,
              align="ll" + "r" * (len(sel) + 1))

    # ---- by modality
    dfm = df.groupby(["modality", "method"])[["rel_regret", "exact"]].mean()
    rows = []
    for mod in sorted(set(meta.modality)):
        nds = len(set(meta.dataset[meta.modality == mod]))
        rows.append([esc(mod), str(nds)] + [f"{dfm.loc[(mod, m), 'rel_regret']:.3f}" for m in sel])
    tex_table(os.path.join(tdir, "modality.tex"), ["Modality", "\\#"] + [short(m) for m in sel], rows,
              align="lr" + "r" * len(sel))

    # ---- Wilcoxon + bootstrap CI
    rows = []
    for col, lab in (("rel_regret", "Regret"), ("exact", "Exact")):
        w = wilcoxon_table(df, PROPOSED, col)
        for _, r in w.iterrows():
            rows.append([lab, esc(r.baseline), f"{r.mean_ref:.3f}", f"{r.mean_base:.3f}",
                         f"{r.wins}/{r.ties}/{r.n - r.wins - r.ties}", fmt_p(r.p), fmt_p(r.p_holm)])
    tex_table(os.path.join(tdir, "wilcoxon.tex"),
              ["Measure", "Baseline", "Proposed", "Baseline mean", "W/T/L", "$p$", "$p_{Holm}$"], rows, align="llrrrrr")
    b = bootstrap_ci(df, PROPOSED, "rel_regret")
    rows = [[esc(r.baseline), f"{r['diff']:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]"] for _, r in b.iterrows()]
    tex_table(os.path.join(tdir, "bootci.tex"),
              ["Baseline", "Mean regret diff. (proposed $-$ baseline)", "95\\% bootstrap CI over datasets"], rows,
              align="lrr")

    # ---- GA1 vs exhaustive at default budget (+ random search)
    d0 = ga1_df[ga1_df.is_default]
    rows = []
    for m in ("GA1", "Random search"):
        x = d0[d0.method == m]
        rows.append([m, f"{x.eval_frac.mean() * 100:.1f}\\%", f"{x.evals.mean():.1f}", f"{x.exact.mean():.3f}",
                     f"{x.d_acc.mean():.3f}", f"{x.k_w1.mean():.3f}", f"{x.rel_regret.mean():.4f}",
                     f"{x.time_frac.mean() * 100:.1f}\\%"])
    tex_table(os.path.join(tdir, "ga1.tex"),
              ["Search", "Evals / grid", "\\# evals", "Exact", "$d$-acc", "$k\\pm1$", "Regret", "Time / exh."], rows,
              align="lrrrrrrr")
    rows = []
    for (m, pop, gens), x in ga1_df.groupby(["method", "pop", "gens"]):
        sa = x.seed_agree.mean()
        rows.append([m, f"{pop}$\\times${gens}", f"{x.evals.mean():.1f}", f"{x.eval_frac.mean() * 100:.1f}\\%",
                     f"{x.exact.mean():.3f}", f"{x.rel_regret.mean():.4f}", "--" if sa != sa else f"{sa:.3f}"])
    tex_table(os.path.join(tdir, "ga1sweep.tex"),
              ["Search", "$P\\times G$", "\\# evals", "Frac. of grid", "Exact", "Regret", "Seed agreem."], rows,
              align="llrrrrr")
    fig, ax = plt.subplots(figsize=(4.2, 3))
    for j, m in enumerate(("GA1", "Random search")):
        g = ga1_df[ga1_df.method == m].groupby(["pop", "gens"]).agg(e=("evals", "mean"), r=("rel_regret", "mean"),
                                                                    s=("rel_regret", "std")).sort_values("e")
        ax.errorbar(g.e, g.r, yerr=g.s, marker="o", ms=4, capsize=2, color=OI[j], label=m)
    ax.set_xlabel("distinct configurations evaluated"); ax.set_ylabel("mean relative regret")
    ax.set_title("Label search: GA1 vs random search"); ax.legend(frameon=False)
    fig.savefig(os.path.join(fdir, "ga1_budget.pdf")); plt.close(fig)

    # ---- end-to-end pipeline vs GA1 budget
    prop = [m for m in methods if m.startswith("GA2-DT (GA1")]
    rows = []
    for m in [M for M in methods if M.startswith("GA2-DT (GA1")]:
        lab = "default" if m == PROPOSED else m.split("GA1 ")[1].rstrip(")")
        rows.append([esc(lab), f"{mean.loc[m, 'rel_regret']:.3f}", f"{mean.loc[m, 'exact']:.3f}",
                     f"{mean.loc[m, 'd_acc']:.3f}"])
    if "GA2-DT (exh.)" in methods:
        m = "GA2-DT (exh.)"
        rows.append(["exhaustive", f"{mean.loc[m, 'rel_regret']:.3f}", f"{mean.loc[m, 'exact']:.3f}",
                     f"{mean.loc[m, 'd_acc']:.3f}"])
    tex_table(os.path.join(tdir, "pipeline_budget.tex"), ["GA$_1$ budget of the labels", "Regret", "Exact", "$d$-acc"],
              rows, align="lrrr")

    # ---- criteria agreement / stability / diagnostics
    rows = [[esc(r.a), esc(r.b), f"{r.exact:.3f}", f"{r.d:.3f}", f"{r.k_w1:.3f}"] for _, r in crit_df.iterrows()]
    tex_table(os.path.join(tdir, "criteria.tex"), ["Index A", "Index B", "Exact", "$d$ agree", "$k\\pm1$ agree"],
              rows, align="llrrr")
    rows = [[f"{r.eps:g}", f"{r.median_cells:.0f}", f"{r.mean_cells:.1f}", f"{r.share_config_ambiguous * 100:.0f}\\%",
             f"{r.share_k_ambiguous * 100:.0f}\\%"] for _, r in stab_df.iterrows()]
    tex_table(os.path.join(tdir, "stability.tex"),
              ["Tie tolerance $\\epsilon$", "Median \\# cells", "Mean \\# cells", "Config. ambiguous", "$k$ ambiguous"], rows,
              align="lrrrr")
    rows = [[esc(r.config), str(int(r.n)), f"{r.share_k2 * 100:.0f}\\%", f"{r.sil_euc:.3f}", f"{r.min_frac:.3f}",
             f"{r.share_min_frac_lt5 * 100:.0f}\\%", f"{r.balance:.2f}"] for _, r in diag_df.head(12).iterrows()]
    tex_table(os.path.join(tdir, "diagnostics.tex"),
              ["Configuration", "\\# labels", "$k^\\star=2$", "Mean $\\Phi$", "Smallest cluster", "$<5\\%$", "Balance"], rows,
              align="lrrrrrr")

    # ---- runtime
    full_t = meta.T.reshape(meta.N, -1).sum(1).sum()
    rows = [["Exhaustive labelling", f"{meta.M * meta.K}", f"{full_t:.0f}"],
            ["GA1 labelling", f"{ga1_nev.mean():.1f}", f"{ga1_t.sum():.0f}"],
            ["GA2 (tree search)", f"{info['ga2_evals']}", f"{info['ga2_time']:.1f}"],
            ["Grid search (tree)", f"{info['grid_evals']}", f"{info['grid_time']:.1f}"]]
    tex_table(os.path.join(tdir, "runtime.tex"), ["Stage", "Evals (per item)", "Seconds (total)"], rows, align="lrr")

    # ---- GA2 hyper-parameters
    h = hp[hp.method == PROPOSED]
    stump = float((h.leaves == 1).mean())
    rows = [["max\\_depth", f"{h.depth.median():.0f}", f"{h.depth.min()}--{h.depth.max()}"],
            ["min\\_samples\\_leaf", f"{h.leaf.median():.0f}", f"{h.leaf.min()}--{h.leaf.max()}"],
            ["min\\_samples\\_split", f"{h.split.median():.0f}", f"{h.split.min()}--{h.split.max()}"],
            ["criterion", h.crit.mode().iat[0], ", ".join(f"{k}:{v}" for k, v in h.crit.value_counts().items())],
            ["ccp\\_alpha", f"{h.alpha.median():g}", f"{h.alpha.min():g}--{h.alpha.max():g}"],
            ["leaves", f"{h.leaves.median():.0f}", f"{h.leaves.min()}--{h.leaves.max()}"],
            ["single-leaf trees", f"{stump * 100:.0f}\\%", "of the folds"]]
    tex_table(os.path.join(tdir, "hparams.tex"), ["Hyper-parameter", "Median / mode", "Range over folds"], rows,
              align="lrr")

    # ---- datasets table
    rows = []
    for d in ds_order:
        ii = np.where(meta.dataset == d)[0]
        ref = meta.ref[ii]
        dm = pd.Series([meta.axis[m] for m in ref[:, 0]]).mode().iat[0]
        km = int(np.median(meta.ks[ref[:, 1]]))
        r = dsinfo.set_index("name").loc[d]
        rows.append([esc(d), esc(r.modality), str(int(r.n)), str(int(r.p_raw)), str(int(r.n_classes)),
                     f"{r.sparsity:.2f}", esc(dm), str(km)])
    tex_table(os.path.join(tdir, "datasets.tex"),
              ["Dataset", "Modality", "$n$", "$p_{raw}$", "Classes", "Sparsity", "Modal $d^\\star$", "Med. $k^\\star$"],
              rows, align="llrrrrlr")

    # ---- label distribution
    cnt = pd.Series([meta.axis[m] for m in meta.ref[:, 0]]).value_counts()
    rows = [[esc(m), str(int(cnt.get(m, 0))), f"{cnt.get(m, 0) / meta.N * 100:.1f}\\%"] for m in meta.axis
            if cnt.get(m, 0) > 0]
    tex_table(os.path.join(tdir, "labeldist.tex"), ["Configuration", "\\# labels", "Share"], rows, align="lrr")
    H = np.zeros((meta.M, meta.K))
    for m, k in meta.ref:
        H[m, k] += 1
    fig, ax = plt.subplots(figsize=(5.2, 0.9 + 0.17 * meta.M))
    im = ax.imshow(H, aspect="auto", cmap="Blues")
    ax.set_yticks(range(meta.M)); ax.set_yticklabels(meta.axis, fontsize=6 if meta.M > 12 else 9)
    ax.set_xticks(range(0, meta.K, 2)); ax.set_xticklabels(meta.ks[::2])
    ax.set_xlabel("$k^\\star$"); ax.set_title("Distribution of exhaustive labels")
    fig.colorbar(im, ax=ax, label="# meta-samples")
    fig.savefig(os.path.join(fdir, "label_heatmap.pdf")); plt.close(fig)

    # ---- per-dataset regret boxplot
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    data = [df[df.method == m].groupby("dataset").rel_regret.mean().values for m in methods]
    bp = ax.boxplot(data, vert=True, patch_artist=True, widths=0.6)
    for j, bx in enumerate(bp["boxes"]):
        bx.set_facecolor(OI[j % len(OI)]); bx.set_alpha(0.6)
    ax.set_xticks(range(1, len(methods) + 1))
    ax.set_xticklabels([short(m).replace(" (", "\n(") for m in methods], fontsize=5)
    ax.set_ylabel("relative regret (per dataset)")
    fig.savefig(os.path.join(fdir, "regret_box.pdf")); plt.close(fig)

    # ---- cost-quality frontier
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for j, m in enumerate(methods):
        ax.scatter(mean.loc[m, "runs"] + 0.3, mean.loc[m, "rel_regret"], s=30, color=OI[j % len(OI)],
                   marker="o" if m != PROPOSED else "*")
        ax.annotate(short(m), (mean.loc[m, "runs"] + 0.3, mean.loc[m, "rel_regret"]), fontsize=5,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("symlog", linthresh=3)
    ax.set_xlabel("clustering runs per new dataset (log scale)"); ax.set_ylabel("mean relative regret")
    ax.set_title("Cost-quality trade-off")
    fig.savefig(os.path.join(fdir, "pareto.pdf")); plt.close(fig)

    # ---- importances
    top = imp.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.barh(top.index, top.values, color=OI[0])
    ax.set_xlabel("importance in $T^\\star$"); ax.set_title("Meta-feature importance")
    fig.savefig(os.path.join(fdir, "importance.pdf")); plt.close(fig)

    summary = dict(config=json.loads(cfg.to_json()), n_meta_samples=int(meta.N),
                   n_datasets=int(len(ds_order)), n_cells=int(meta.M * meta.K),
                   mean=mean.round(4).to_dict(), std=std.round(4).to_dict(),
                   expert=info, ga1_mean_evals=float(ga1_nev.mean()), stump_share=stump)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2, default=str)
    return summary


def _runs(root):
    out = []
    for f in sorted(glob.glob(os.path.join(root, "*", "summary.json"))):
        out.append((os.path.dirname(f), json.load(open(f))))
    return out


def cross_report(root):
    """Table comparing every run folder under results/ (algorithms, criteria, labels)."""
    rows = []
    for run, s in _runs(root):
        c, m = s["config"], s["mean"]
        algos = c.get("algos") or [c.get("algo", "kmeans")]
        g = pd.read_csv(os.path.join(run, "ga1_study.csv"))
        g = g[g.is_default]
        r = m["rel_regret"]
        get = lambda k: f"{r[k]:.3f}" if k in r else "--"                                 # noqa: E731
        rows.append([esc("+".join(algos)), esc(c["phi"] + (f" (eps={c['label_eps']:g})" if c.get("label_eps") else "")),
                     str(s["n_datasets"]), str(s.get("n_cells", "--")),
                     f"{g[g.method == 'GA1'].rel_regret.mean():.3f}", f"{g[g.method == 'Random search'].rel_regret.mean():.3f}",
                     get(PROPOSED), get("GA2-DT (exh.)"), get("RF (exh. labels)"), get("Majority"), get(M1)])
    if rows:
        tex_table(os.path.join(root, "cross.tex"),
                  ["Algorithm(s)", "$\\Phi$", "\\# data", "\\# cells", "GA$_1$ label regret", "Random label regret",
                   "M7 (prop.)", "M6", "M3 (RF)", "M2 (maj.)", "M1 (Euc.)"], rows, align="llrrrrrrrrr")


def seed_report(root, tag_prefix, out_name=None):
    """Aggregate runs of the same configuration with different seeds: mean +- std of the regret."""
    out_name = out_name or f"seeds_{tag_prefix}.tex"
    runs = [(r, s) for r, s in _runs(root) if os.path.basename(r).startswith(tag_prefix)
            and (os.path.basename(r) == tag_prefix or os.path.basename(r)[len(tag_prefix):].startswith("_s"))]
    if len(runs) < 2:
        return
    methods = list(runs[0][1]["mean"]["rel_regret"].keys())
    rows = []
    for m in methods:
        v = np.array([s["mean"]["rel_regret"][m] for _, s in runs if m in s["mean"]["rel_regret"]])
        rows.append([esc(m), f"{v.mean():.3f}", f"{v.std(ddof=1):.3f}", f"{v.min():.3f}--{v.max():.3f}"])
    tex_table(os.path.join(root, out_name), ["Method", f"Mean regret ({len(runs)} seeds)", "Std over seeds", "Range"], rows,
              align="lrrr")
