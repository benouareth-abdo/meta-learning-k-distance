"""Registry of benchmark datasets across modalities + robust loaders.

Every loader returns (X, y, info) with X a dense float matrix of *features*
(text -> TF-IDF+SVD, audio -> MFCC statistics, video -> colour/motion
statistics, images -> raw pixels).  `info["sparsity"]` and `info["p_raw"]`
describe the data *before* dimensionality reduction (meta-features).

The registry holds more than 30 candidates (ordered by priority).  The first
`n_datasets` that load successfully are kept, so a transient download failure
is replaced by a backup of the same family instead of aborting the run.
The list of datasets actually used is saved in results/datasets_used.csv.
"""
from __future__ import annotations

import os
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn import datasets as skd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler


# ----------------------------------------------------------------- helpers
def _download(url: str, dest: str):
    if not os.path.exists(dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    return dest


def _to_numeric(X):
    """DataFrame / ndarray with possible categoricals -> float matrix."""
    import pandas as pd
    if hasattr(X, "toarray"):
        return X.toarray().astype(np.float64)
    if isinstance(X, pd.DataFrame):
        cols = []
        for c in X.columns:
            s = X[c]
            if s.dtype.kind in "OUb" or str(s.dtype) == "category":
                s = s.astype("category").cat.codes.replace(-1, np.nan)
            cols.append(pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64))
        return np.column_stack(cols)
    return np.asarray(X, dtype=np.float64)


def _labels(y):
    import pandas as pd
    return pd.factorize(np.asarray(y).ravel())[0]


def _openml(name, cache, data_id=None, version=1, target=None):
    from sklearn.datasets import fetch_openml
    kw = dict(as_frame=True, data_home=os.path.join(cache, "openml"), parser="auto")
    try:
        bunch = fetch_openml(data_id=data_id, **kw) if data_id else fetch_openml(name=name, version=version, **kw)
    except Exception:
        bunch = fetch_openml(name=name, version="active", **kw)
    return _to_numeric(bunch.data), _labels(bunch.target)


# ---------------------------------------------------------------- loaders
def _l_sklearn(fn):
    def f(cache):
        b = fn()
        return np.asarray(b.data, float), np.asarray(b.target)
    return f


def _l_openml(name, **kw):
    return lambda cache: _openml(name, cache, **kw)


def _l_olivetti(cache):
    b = skd.fetch_olivetti_faces(data_home=os.path.join(cache, "sk"))
    return b.data, b.target


def _l_20ng(categories):
    def f(cache):
        from sklearn.feature_extraction.text import TfidfVectorizer
        b = skd.fetch_20newsgroups(subset="train", categories=categories,
                                   remove=("headers", "footers", "quotes"),
                                   data_home=os.path.join(cache, "sk"), random_state=0)
        V = TfidfVectorizer(max_features=5000, stop_words="english", min_df=3, sublinear_tf=True)
        M = V.fit_transform(b.data)
        keep = np.asarray(M.sum(1)).ravel() > 0
        return M[keep], np.asarray(b.target)[keep]      # sparse: reduced in prepare()
    return f


def _l_fsdd(cache):
    import librosa
    from scipy.io import wavfile
    root = os.path.join(cache, "fsdd")
    z = _download("https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip",
                  os.path.join(root, "fsdd.zip"))
    if not os.path.isdir(os.path.join(root, "free-spoken-digit-dataset-master")):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(root)
    rec = os.path.join(root, "free-spoken-digit-dataset-master", "recordings")
    X, y = [], []
    for fn in sorted(os.listdir(rec)):
        if not fn.endswith(".wav"):
            continue
        sr, w = wavfile.read(os.path.join(rec, fn))
        X.append(audio_features(w.astype(np.float32) / 32768.0, sr))
        y.append(int(fn.split("_")[0]))
    return np.array(X), np.array(y)


def audio_features(w, sr):
    """MFCC(20) mean/std + delta mean + spectral & temporal descriptors."""
    import librosa
    w = np.asarray(w, dtype=np.float32)
    if w.ndim > 1:
        w = w.mean(1)
    if len(w) < 2048:
        w = np.pad(w, (0, 2048 - len(w)))
    m = librosa.feature.mfcc(y=w, sr=sr, n_mfcc=20, n_fft=512, hop_length=256)
    d = librosa.feature.delta(m, width=3 if m.shape[1] >= 3 else 1)
    cen = librosa.feature.spectral_centroid(y=w, sr=sr, n_fft=512, hop_length=256)
    bw = librosa.feature.spectral_bandwidth(y=w, sr=sr, n_fft=512, hop_length=256)
    zcr = librosa.feature.zero_crossing_rate(w, frame_length=512, hop_length=256)
    rms = librosa.feature.rms(y=w, frame_length=512, hop_length=256)
    return np.concatenate([m.mean(1), m.std(1), d.mean(1), [cen.mean(), cen.std(), bw.mean(),
                           zcr.mean(), zcr.std(), rms.mean(), rms.std(), len(w) / sr]])


def video_features(path, n_frames=8):
    """Colour-histogram and motion statistics of uniformly sampled frames."""
    import cv2
    cap = cv2.VideoCapture(path)
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if N <= 0:
        return None
    idx = set(np.linspace(0, N - 1, n_frames).astype(int).tolist())
    H, prev, mot, edge, i = [], None, [], [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i in idx:
            fr = cv2.resize(fr, (96, 96))
            hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
            h = np.concatenate([np.histogram(hsv[..., c].ravel(), bins=12,
                                             range=(0, 180 if c == 0 else 256))[0] for c in range(3)])
            H.append(h / h.sum() * 3)
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            edge.append((cv2.Canny(g, 100, 200) > 0).mean())
            if prev is not None:
                mot.append(np.abs(g.astype(np.float32) - prev).mean())
            prev = g.astype(np.float32)
        i += 1
    cap.release()
    if len(H) < 2:
        return None
    H = np.array(H)
    mot = np.array(mot) if mot else np.zeros(1)
    return np.concatenate([H.mean(0), H.std(0), [mot.mean(), mot.std(), np.mean(edge), np.std(edge), N]])


def _l_ucf101(cache):
    from huggingface_hub import hf_hub_download
    root = os.path.join(cache, "ucf101")
    if not os.path.isdir(os.path.join(root, "UCF101_subset")):
        f = hf_hub_download("sayakpaul/ucf101-subset", "UCF101_subset.tar.gz",
                            repo_type="dataset", cache_dir=os.path.join(cache, "hf"))
        os.makedirs(root, exist_ok=True)
        with tarfile.open(f) as t:
            t.extractall(root)
    base = os.path.join(root, "UCF101_subset")
    X, y = [], []
    for split in sorted(os.listdir(base)):
        sp = os.path.join(base, split)
        if not os.path.isdir(sp):
            continue
        for cls in sorted(os.listdir(sp)):
            cd = os.path.join(sp, cls)
            if not os.path.isdir(cd):
                continue
            for fn in sorted(os.listdir(cd)):
                v = video_features(os.path.join(cd, fn))
                if v is not None:
                    X.append(v)
                    y.append(cls)
    return np.array(X), _labels(y)


# ----------------------------------------------------- synthetic generators
def _syn_blobs(cache):
    return skd.make_blobs(900, n_features=8, centers=6, cluster_std=1.4, random_state=1)


def _syn_moons(cache):
    X, y = skd.make_moons(900, noise=0.07, random_state=2)
    return np.c_[X, np.random.default_rng(2).normal(0, 0.05, (900, 4))], y


def _syn_varied(cache):
    X, y = skd.make_blobs(900, n_features=5, centers=4, cluster_std=[0.6, 2.2, 1.0, 3.0], random_state=3)
    return X, y


def _syn_aniso(cache):
    X, y = skd.make_blobs(900, n_features=2, centers=5, random_state=4)
    A = np.array([[0.6, -0.65], [-0.2, 0.85]])
    return np.c_[X @ A, np.random.default_rng(4).normal(0, 0.3, (900, 3))], y


@dataclass
class Spec:
    name: str
    modality: str
    loader: Callable
    offline: bool = False
    source: str = ""
    heldout: bool = False          # never used for meta-training (application case study only)


T = "tabular"
REGISTRY: list[Spec] = [
    # --- tabular (UCI / OpenML)
    Spec("iris", T, _l_sklearn(skd.load_iris), True, "sklearn"),
    Spec("wine", T, _l_sklearn(skd.load_wine), True, "sklearn"),
    Spec("wdbc", T, _l_sklearn(skd.load_breast_cancer), True, "sklearn"),
    Spec("seeds", T, _l_openml("seeds"), False, "OpenML"),
    Spec("glass", T, _l_openml("glass"), False, "OpenML"),
    Spec("ecoli", T, _l_openml("ecoli"), False, "OpenML"),
    Spec("yeast", T, _l_openml("yeast"), False, "OpenML"),
    Spec("ionosphere", T, _l_openml("ionosphere"), False, "OpenML"),
    Spec("vehicle", T, _l_openml("vehicle"), False, "OpenML"),
    # --- image
    Spec("digits", "image", _l_sklearn(skd.load_digits), True, "sklearn"),
    Spec("optdigits", "image", _l_openml("optdigits"), False, "OpenML"),
    Spec("mnist", "image", _l_openml("mnist_784"), False, "OpenML"),
    Spec("fashion-mnist", "image", _l_openml("Fashion-MNIST"), False, "OpenML"),
    Spec("olivetti", "image", _l_olivetti, False, "sklearn"),
    Spec("satimage", "image", _l_openml("satimage"), False, "OpenML"),
    # --- text (TF-IDF + SVD)
    Spec("20ng-comp", "text", _l_20ng(["comp.graphics", "comp.os.ms-windows.misc", "comp.sys.ibm.pc.hardware",
                                        "comp.sys.mac.hardware", "comp.windows.x"]), False, "sklearn"),
    Spec("20ng-rec", "text", _l_20ng(["rec.autos", "rec.motorcycles", "rec.sport.baseball",
                                       "rec.sport.hockey"]), False, "sklearn"),
    Spec("20ng-sci", "text", _l_20ng(["sci.crypt", "sci.electronics", "sci.med", "sci.space"]), False, "sklearn"),
    Spec("20ng-talk", "text", _l_20ng(["talk.politics.guns", "talk.politics.mideast", "talk.politics.misc",
                                        "talk.religion.misc", "alt.atheism", "soc.religion.christian"]), False, "sklearn"),
    # --- audio (MFCC statistics)
    Spec("isolet", "audio", _l_openml("isolet"), False, "OpenML"),
    Spec("fsdd", "audio", _l_fsdd, False, "GitHub"),
    Spec("vowel", "audio", _l_openml("vowel"), False, "OpenML"),
    # --- signal / sensor / trajectory
    Spec("har", "sensor", _l_openml("har"), False, "OpenML"),
    Spec("pendigits", "sensor", _l_openml("pendigits"), False, "OpenML"),
    Spec("waveform", "sensor", _l_openml("waveform-5000"), False, "OpenML"),
    # --- video (colour / motion statistics)
    Spec("ucf101-10", "video", _l_ucf101, False, "HuggingFace"),
    # --- synthetic
    Spec("syn-blobs", "synthetic", _syn_blobs, True, "generator"),
    Spec("syn-moons", "synthetic", _syn_moons, True, "generator"),
    Spec("syn-varied", "synthetic", _syn_varied, True, "generator"),
    Spec("syn-aniso", "synthetic", _syn_aniso, True, "generator"),
    # --- backups (used only if a primary dataset fails to load)
    Spec("segment", "image", _l_openml("segment"), False, "OpenML"),
    Spec("spambase", "text", _l_openml("spambase"), False, "OpenML"),
    Spec("letter", "image", _l_openml("letter"), False, "OpenML"),
    Spec("diabetes", T, _l_openml("diabetes"), False, "OpenML"),
    Spec("banknote", T, _l_openml("banknote-authentication"), False, "OpenML"),
    Spec("20ng-mixed", "text", _l_20ng(["alt.atheism", "comp.graphics", "rec.autos", "sci.space",
                                         "talk.politics.guns", "misc.forsale"]), False, "sklearn"),
]


# held-out datasets for the application case study (never part of the 30 meta-training datasets)
def _syn_ho_a(cache):
    return skd.make_classification(700, 10, n_informative=6, n_classes=4, n_clusters_per_class=1,
                                   class_sep=1.5, random_state=11)


def _syn_ho_b(cache):
    X, y = skd.make_blobs(700, n_features=12, centers=5, cluster_std=2.5, random_state=12)
    return X, y


REGISTRY += [
    Spec("credit-g", T, _l_openml("credit-g"), False, "OpenML", heldout=True),
    Spec("phoneme", "audio", _l_openml("phoneme"), False, "OpenML", heldout=True),
    Spec("wine-quality-red", T, _l_openml("wine-quality-red"), False, "OpenML", heldout=True),
    Spec("steel-plates-fault", T, _l_openml("steel-plates-fault"), False, "OpenML", heldout=True),
    Spec("syn-ho-a", "synthetic", _syn_ho_a, True, "generator", heldout=True),
    Spec("syn-ho-b", "synthetic", _syn_ho_b, True, "generator", heldout=True),
]
HELDOUT_DEFAULT = ["credit-g", "phoneme", "wine-quality-red", "steel-plates-fault", "spambase", "segment",
                   "letter", "diabetes", "banknote"]


# ----------------------------------------------------------------------------------------------------------------
# CONFIRMATION SET (never used in Experiments 1-3, nor in the application case study).  FROZEN before any run:
# the list below is the pre-specified pool; the first `n_target` that load successfully are used, in this order.
# ----------------------------------------------------------------------------------------------------------------
def _syn_c(kind, seed):
    def f(cache):
        if kind == "cls":
            return skd.make_classification(900, 14, n_informative=8, n_classes=5, n_clusters_per_class=1,
                                           class_sep=1.2, random_state=seed)
        if kind == "blobs":
            return skd.make_blobs(900, n_features=8, centers=6, cluster_std=1.8, random_state=seed)
        if kind == "circles":
            return skd.make_circles(900, noise=0.07, factor=0.5, random_state=seed)
        X, y = skd.make_moons(900, noise=0.12, random_state=seed)
        return np.column_stack([X, np.random.default_rng(seed).normal(size=(900, 4))]), y
    return f


_CONF_OPENML = [
    # (OpenML name, modality)
    ("blood-transfusion-service-center", T), ("breast-w", T), ("cmc", T), ("ilpd", T), ("kc1", T), ("kc2", T),
    ("pc1", T), ("pc3", T), ("pc4", T), ("qsar-biodeg", T), ("climate-model-simulation-crashes", T), ("balance-scale", T),
    ("analcatdata_authorship", T), ("eucalyptus", T), ("ozone-level-8hr", T), ("credit-approval", T), ("australian", T),
    ("heart-statlog", T), ("haberman", T), ("hayes-roth", T), ("lymph", T), ("dermatology", T), ("hepatitis", T),
    ("sonar", T), ("tae", T), ("vertebra-column", T), ("cardiotocography", T), ("arrhythmia", T), ("autos", T),
    ("flags", T), ("MiceProtein", T), ("Bioresponse", T), ("madelon", T), ("churn", T), ("ar1", T), ("ar3", T),
    ("ar4", T), ("ar6", T), ("mc1", T), ("jm1", T), ("pc2", T), ("cm1", T), ("mfeat-factors", "image"), ("mfeat-fourier", "image"), ("mfeat-karhunen", "image"), ("mfeat-morphological", "image"),
    ("mfeat-pixel", "image"), ("mfeat-zernike", "image"), ("texture", "image"), ("semeion", "image"),
    ("artificial-characters", "image"), ("one-hundred-plants-margin", "image"), ("one-hundred-plants-shape", "image"),
    ("one-hundred-plants-texture", "image"), ("page-blocks", "image"), ("GesturePhaseSegmentationProcessed", "sensor"),
    ("wall-robot-navigation", "sensor"), ("wilt", "sensor"), ("gas-drift", "sensor"), ("Gesture", "sensor"),
    ("cnae-9", "text"), ("Internet-Advertisements", "text"), ("collins", "text"), ("volcanoes-a1", "image"), ("volcanoes-b1", "image"), ("volcanoes-c1", "image"),
    ("rmftsa_ladata", T), ("user-knowledge", T), ("wine-quality-white", T), ("thyroid-allbp", T), ("kr-vs-kp", T),
    ("nursery", T), ("car", T), ("tic-tac-toe", T), ("mushroom", T), ("splice", T),
    ("dna", T), ("soybean", T), ("Speech", "audio"), ]
CONFIRM: list[Spec] = [Spec(n, m, _l_openml(n), False, "OpenML", heldout=True) for n, m in _CONF_OPENML]
CONFIRM += [Spec(f"syn-c-{k}-{sd}", "synthetic", _syn_c(k, sd), True, "generator", heldout=True)
            for k, sd in (("cls", 101), ("blobs", 102), ("circles", 103), ("moons", 104), ("cls", 105), ("blobs", 106))]


def load_confirm(cfg, n_target=70, log=print):
    """Load the first n_target usable confirmation datasets (n>=100 objects, 2..100 classes)."""
    out, failed = [], []
    used = {s.name for s in REGISTRY}
    for spec in CONFIRM:
        if len(out) >= n_target:
            break
        if spec.name in used:
            continue
        if cfg.offline and not spec.offline:
            continue
        try:
            X, y = spec.loader(cfg.cache_dir)
            if X.shape[0] < 100:
                raise ValueError("fewer than 100 objects")
            X, y, info = prepare(X, y, cfg, cfg.seed + 5000 + len(out))
            nc = int(len(np.unique(y)))
            if nc < 2 or nc > 100:
                raise ValueError(f"{nc} classes")
            info.update(n_classes=nc)
            out.append(dict(name=spec.name, modality=spec.modality, source=spec.source, X=X, y=y, info=info))
            log(f"  [ok]   {spec.name:34s} {spec.modality:9s} n={X.shape[0]:5d} p={X.shape[1]:3d} classes={nc}")
        except Exception as e:                       # noqa: BLE001
            failed.append((spec.name, repr(e)[:120]))
            log(f"  [FAIL] {spec.name:34s} {repr(e)[:90]}")
    if len(out) < n_target:
        log(f"WARNING: only {len(out)} of {n_target} confirmation datasets could be loaded.")
    return out, failed


def load_one(name, cfg, seed=0):
    spec = next(s for s in REGISTRY if s.name == name)
    X, y = spec.loader(cfg.cache_dir)
    X, y, info = prepare(X, y, cfg, seed)
    info.update(n_classes=int(len(np.unique(y))))
    return dict(name=spec.name, modality=spec.modality, source=spec.source, X=X, y=y, info=info)


# ------------------------------------------------------------ preparation
def prepare(X, y, cfg, seed):
    """Clean, subsample, standardise and (if wide) reduce to <= cfg.max_dim."""
    rng = np.random.default_rng(seed)
    sparse = hasattr(X, "tocsr")
    if sparse:
        p_raw = X.shape[1]
        sparsity = 1.0 - X.nnz / (X.shape[0] * X.shape[1])
    else:
        X = np.asarray(X, float)
        p_raw = X.shape[1]
    y = np.asarray(y)
    if len(X.shape) != 2 or X.shape[0] < 30:
        raise ValueError("too few samples")
    if X.shape[0] > cfg.n_max:
        idx = np.sort(rng.choice(X.shape[0], cfg.n_max, replace=False))
        X, y = X[idx], y[idx]
    if not sparse:
        X = X.copy()
        bad = ~np.isfinite(X)
        if bad.any():
            med = np.nanmedian(np.where(bad, np.nan, X), 0)
            med = np.where(np.isfinite(med), med, 0.0)
            X[bad] = np.take(med, np.where(bad)[1])
        sparsity = float((np.abs(X) < 1e-12).mean())
        X = X[:, X.std(0) > 1e-10]
        if X.shape[1] == 0:
            raise ValueError("constant data")
    if sparse:
        d = min(cfg.max_dim, X.shape[1] - 1, X.shape[0] - 1)
        X = TruncatedSVD(d, random_state=seed).fit_transform(X)
    else:
        X = StandardScaler().fit_transform(X)
        if X.shape[1] > cfg.max_dim:
            X = PCA(cfg.max_dim, random_state=seed).fit_transform(X)
    X = StandardScaler().fit_transform(X)
    X = X[:, X.std(0) > 1e-10]
    return X, y, dict(sparsity=float(sparsity), p_raw=int(p_raw))


def load_all(cfg, log=print):
    """Return list of dicts(name, modality, X, y, info) for the first cfg.n_datasets that load."""
    out, failed = [], []
    for spec in REGISTRY:
        if len(out) >= cfg.n_datasets:
            break
        if spec.heldout:
            continue
        if cfg.only and spec.name not in cfg.only:
            continue
        if cfg.offline and not spec.offline:
            continue
        try:
            X, y = spec.loader(cfg.cache_dir)
            X, y, info = prepare(X, y, cfg, cfg.seed + len(out))
            info.update(n_classes=int(len(np.unique(y))))
            out.append(dict(name=spec.name, modality=spec.modality, source=spec.source,
                            X=X, y=y, info=info))
            log(f"  [ok]   {spec.name:14s} {spec.modality:9s} n={X.shape[0]:5d} p={X.shape[1]:3d} "
                f"(raw {info['p_raw']}) classes={info['n_classes']}")
        except Exception as e:                       # noqa: BLE001
            failed.append((spec.name, repr(e)[:120]))
            log(f"  [FAIL] {spec.name:14s} {repr(e)[:100]}")
    if len(out) < cfg.n_datasets and not cfg.only:
        log(f"WARNING: only {len(out)} of {cfg.n_datasets} datasets could be loaded "
            f"(network? see failures above).")
    return out, failed
