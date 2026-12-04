# MCE — meta-learning decision-tree expert for joint (k, distance) selection

Code accompanying the paper *A Meta-Learning Profile Regressor for Jointly Selecting the Number
of Clusters and the Distance Metric in Clustering*, submitted to *Expert Systems and Applications*.

## Quick start (Google Colab)
Open `colab_run.ipynb`, upload `mce_project.zip`, run the cells top to bottom.

## Command line
```
pip install -r requirements.txt
python run.py --profile smoke          # offline sanity check, ~1 min
python run.py --profile quick          # reduced protocol
python run.py --profile full           # paper protocol (30 datasets x 10 variants)
python run.py --profile full --algo average --phi neg_dbi     # robustness
# Experiment 2 (extended space, 957 cells)
python run.py --profile extended --phi ari                    # primary
python run.py --profile extended --phi sil_euc_bal            # internal criterion
python run.py --profile extended --phi sil_euc                # diagnostics
python run.py --profile extended --phi sil_euc_bal --label-eps 0.02
python run.py --profile extended --phi ari --seed 1           # and --seed 2
python case_study.py --run results/ext_ari                    # downstream application study
python run.py --profile extended --phi ari --improved         # + profile-regression recommenders, regret-fitness GA2, RF on GA1 labels
# Confirmation on ~70 new datasets (see CONFIRMATION_PROTOCOL.md)
python confirm.py --phi ari --cache cache --out results --n-confirm 70
python run.py --profile smoke_ext                             # offline check of the extended path
```
Options: `--algo {kmeans,average,kmedoids}`, `--phi {sil_own,sil_euc,neg_dbi,ch}`, `--only iris wine`,
`--n-datasets`, `--repeats`, `--n-jobs`, `--out`, `--cache`.

## Pipeline
1. `mce/datasets.py` — 30 primary + backup datasets (tabular, image, text, audio, sensor, video, synthetic);
   failed downloads are replaced by backups; used/failed lists are written to the results folder.
2. `mce/landscape.py` — dataset variants (original, feature subspace, noise, bootstrap, class subset),
   exhaustive grid of validity indices over 8 metrics x k=2..20, 34 meta-features (`mce/metafeatures.py`).
   Cached in `cache/` (resumable).
3. `mce/ga.py`, `mce/experiment.py` — GA1 (labels), GA2 (tree), baselines, dataset-level repeated CV,
   ablations, Wilcoxon tests, GA1 budget sweep vs random search, label-criterion agreement, runtimes.
4. `mce/report.py` — writes `results/<algo>_<phi>/tables/*.tex` and `figs/*.pdf` that the LaTeX paper includes.

## Using the results in the paper
Copy `results/` next to `paper.tex` and recompile; every table/figure placeholder is replaced
automatically when its file exists.

## Notes on design
* GA1 is run against the cached exhaustive landscape (a lookup): identical fitness values to a live run,
  reproducible, and its cost is the sum of stored per-cell clustering times of the *distinct* cells visited.
* All splits are at the dataset level (variants of one dataset never straddle train/test), also inside GA2's
  inner cross-validation.
* Distances: euclidean, manhattan, chebyshev, cosine, correlation, canberra, mahalanobis (whitening), fractional (p=0.5).
* The default labelling criterion is the silhouette computed with a common Euclidean yardstick (`sil_euc`),
  because an index computed under each candidate metric is not comparable across metrics.
* The video loader needs `huggingface_hub` + OpenCV; audio needs `librosa`. Datasets that cannot be fetched are skipped.

## License

Released under the MIT License (see `LICENSE`).
