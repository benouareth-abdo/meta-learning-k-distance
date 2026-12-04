# Confirmation protocol (Experiment 4) — to be fixed BEFORE running

**Purpose.** Experiments 1-3 used the same 30 datasets, and Experiment 3 (profile regression) was designed after seeing
Experiments 1-2. This experiment tests the Experiment-3 findings on datasets that played no role in any design decision.

**Frozen before the run (do not edit after seeing results; commit or timestamp this file and `mce/datasets.py`)**
- Training data: the original 30 meta-training datasets (300 meta-samples), exactly as in Experiments 2-3.
- Test data: the first 70 usable datasets of the pool `CONFIRM` in `mce/datasets.py` (79 OpenML candidates + 6 synthetic;
  failures are skipped in list order and recorded in `datasets_failed.csv`). Usable = at least 100 objects, 2-100 classes.
  The nine case-study datasets and the 30 training datasets are excluded.
- Candidate space, features, hyperparameters, forest sizes: as in Experiment 3 (`--profile extended`). The only fitted
  quantity of the profile model beyond the forest is the fallback threshold tau, selected by inner CV on the training datasets only.
- Variants per test dataset: 4 (`--variants 4`); the unit of analysis is the DATASET (mean over its variants and over
  5 model seeds).

**Pre-specified hypotheses (criterion Phi_ARI, primary; Phi_Bal secondary)**
- H1: mean per-dataset regret of Profile-RF < Fixed-Euclid+Sil.
- H2: Profile-RF < Majority, RF (exh. labels), 1-NN, and the GA2 tree on GA1 labels.
- H3 (descriptive): the gain is concentrated in image/text/video datasets; the Euclidean baseline wins on low-dimensional tabular/synthetic data.

**Analysis.** Two-sided Wilcoxon signed-rank tests across datasets, Holm-adjusted over the baselines; mean difference with a 95% bootstrap CI over
datasets; win/tie/loss counts. Success for H1 = Holm-adjusted p < 0.05 AND CI of the difference entirely below 0.
Report all results whatever the outcome; do not change the model after seeing the confirmation results (a changed model needs a new, fresh set of datasets).

**Commands**
```
python confirm.py --phi ari         --cache $CACHE --out $OUT --n-confirm 70
python confirm.py --phi sil_euc_bal --cache $CACHE --out $OUT --n-confirm 70
```
Outputs: `$OUT/confirm_<phi>/{datasets_confirm.csv, datasets_failed.csv, per_dataset_regret.csv, tables/summary.tex, tables/profile_vs.tex, tables/modality.tex}`.

**Deviations log** (write here any change made after the run started, with the reason): none.
