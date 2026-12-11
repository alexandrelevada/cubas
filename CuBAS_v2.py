"""
CuBAS -- corrected evaluation protocol (v2), with OpenML support

Main changes relative to CuBAS_opt.py / CuBAS_opt_batch.py
-----------------------------------------------------------
1. HELD-OUT TEST SET.  A stratified test set is split off BEFORE the k-NN graph is
   built.  CuBAS (and every baseline) only sees the labels of the selection pool.
2. BUDGET-MATCHED BASELINES.  All methods select exactly B = round(p * |pool|)
   training points from the pool and are evaluated on the same test set.
3. NUMERICALLY STABLE local Fisher terms (log-sum-exp shift, centred variance).
4. Two thresholds: adaptive cascade (Otsu / Ashman D / quantile) and the exact
   conditional p-value test.
5. Allocation parameter alpha (alpha=None = proportional = stratified random).
6. Baselines: random, stratified, k-NN margin, ENN, CNN, k-center, entropy.

OpenML usage
------------
  # one of the three benchmark groups of the paper (or all of them)
  python CuBAS_eval_v2.py --group small
  python CuBAS_eval_v2.py --group all --reps 20

  # any OpenML dataset, by name (optionally name@version) or by numeric data id
  python CuBAS_eval_v2.py --datasets credit-g tecator@2 554

Class-stratified CuBAS (methods *_strat_*)
------------------------------------------
  Each class c gets the same quota B_c ~ B n_c / n as the `stratified` baseline;
  inside each class the quota is split between H_c and L_c:
    *_strat_prop  : proportional to |H_c| (= stratified sampling over the
                    (class x curvature-stratum) cells)
    *_strat_a0.5  : half of every class quota from H_c (boundary points of every
                    class over-represented, class composition unchanged)

  # useful options
  --methods random stratified cubas_strat_prop cubas_strat_a0.5   (subset of methods)
  --max-samples 15000      stratified subsample of very large datasets
  --cache-dir ~/openml_cache   local cache of downloaded datasets
  --out-dir results_v2     one JSON per dataset + summary.csv (runs are resumable)

Datasets are downloaded once and cached; datasets already finished in --out-dir
are skipped, so an interrupted batch can simply be restarted.
"""

import argparse, json, os, time, traceback, warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp_sparse
import sklearn.datasets as skdata
from scipy import optimize
from sklearn import metrics
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier as KNN, kneighbors_graph
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore")
bacc = metrics.balanced_accuracy_score

# ---------------------------------------------------------------------------
# Benchmark groups of the paper (OpenML names; "name@version" overrides v1)
# ---------------------------------------------------------------------------
GROUPS = {
    "small": ["iris", "wine", "breast_cancer", "Engine1", "monks-problems-1", "credit-g",
              "seeds", "user-knowledge", "tic-tac-toe", "parkinsons", "diabetes", 
              "vehicle", "sonar", "blood-transfusion-service-center", "tecator@2",
              "qsar-biodeg", "parkinson-speech-uci", "cnae-9", "Smartphone-Based_Recognition_of_Human_Activities"],
    "large": ["digits", "semeion", "texture", "segment", "mfeat-morphological",
              "mfeat-fourier", "mfeat-factors", "mfeat-pixel", "satimage", "mnist_784",
              "Fashion-MNIST", "Kuzushiji-MNIST", "madelon", 
              "phoneme", "sylvine", "eye_movements", "GesturePhaseSegmentationProcessed",
              "splice", "hill-valley", "thyroid-dis", "wine-quality-white",
              "wine-quality-red", "eeg-eye-state", "spambase", "scene", "har",
              "waveform-5000", "isolet"],
    "high": ["micro-mass", "micro-mass@2", "UMIST_Faces_Cropped", "Olivetti_Faces", "AP_Lung_Kidney",
             "AP_Omentum_Kidney", "AP_Breast_Uterus", "AP_Ovary_Lung", "AP_Ovary_Kidney",
             "GLI", "MLL", "CNS", "arcene", "DLBCL"],
}
GROUPS["all"] = GROUPS["small"] + GROUPS["large"] + GROUPS["high"]

# MNIST-like datasets: the paper uses a stratified 20% subsample (14,000 points)
SUBSAMPLE_FRACTION = {"mnist_784": 0.05, "Fashion-MNIST": 0.05, "Kuzushiji-MNIST": 0.05}

SKLEARN_BUILTIN = {"iris": skdata.load_iris, "wine": skdata.load_wine,
                   "breast_cancer": skdata.load_breast_cancer, "digits": skdata.load_digits}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _parse_spec(spec):
    """'credit-g' -> (name, None, 1); 'tecator@2' -> (name, None, 2); '554' -> (None, 554, None)."""
    spec = str(spec).strip()
    if spec.isdigit():
        return None, int(spec), None
    if "@" in spec:
        name, v = spec.split("@", 1)
        return name, None, int(v)
    return spec, None, 1


def _frame_to_numeric(X):
    """Convert a pandas feature frame to float, encoding categorical/text/bool columns
    as integer codes (same convention as the original scripts). Missing values stay NaN."""
    X = X.copy()
    for c in X.columns:
        col = X[c]
        if isinstance(col.dtype, pd.CategoricalDtype) or col.dtype == object or col.dtype == bool:
            codes = col.astype("category").cat.codes.astype(float)
            codes[codes < 0] = np.nan                      # pandas uses -1 for missing
            X[c] = codes
        else:
            X[c] = pd.to_numeric(col, errors="coerce")
    return X.to_numpy(dtype=float)


def load_dataset(spec, cache_dir=None, max_samples=None, min_class_size=5, seed=42):
    """Return X (float, may contain NaN), y (int labels 0..q-1) and a metadata dict."""
    name, data_id, version = _parse_spec(spec)
    meta = {"spec": str(spec)}
    if name in SKLEARN_BUILTIN and data_id is None:
        d = SKLEARN_BUILTIN[name]()
        X, y = d.data.astype(float), np.asarray(d.target)
        meta.update(source="sklearn", name=name)
    else:
        kw = dict(data_home=cache_dir, parser="auto")
        kw.update(data_id=data_id) if data_id is not None else kw.update(name=name, version=version)
        try:
            d = skdata.fetch_openml(as_frame=True, **kw)
            X, y = _frame_to_numeric(d.data), d.target
        except ValueError:
            # sparse ARFF datasets cannot be returned as data frames (ValueError);
            # network errors (URLError/OSError) propagate and the dataset is skipped
            d = skdata.fetch_openml(as_frame=False, **kw)
            X, y = d.data, d.target
            X = X.toarray() if sp_sparse.issparse(X) else np.asarray(X, dtype=float)
        if isinstance(y, pd.DataFrame):                  # multi-target: keep the first
            y = y.iloc[:, 0]
        y = np.asarray(y)
        det = getattr(d, "details", None) or {}
        meta.update(source="openml", name=det.get("name", name),
                    data_id=int(det.get("id", data_id or -1)),
                    version=int(det.get("version", version or -1)))
        name = meta["name"]

    # labels -> 0..q-1, drop samples with missing label
    y = pd.Series(y).astype(str).to_numpy()
    ok = ~pd.isna(pd.Series(y)) & (y != "nan")
    X, y = X[ok], y[ok]
    # drop classes too small for a stratified split / k-NN graph
    cls, cnt = np.unique(y, return_counts=True)
    small = cls[cnt < min_class_size]
    if len(small):
        keep = ~np.isin(y, small)
        meta["dropped_classes"] = small.tolist()
        meta["dropped_samples"] = int((~keep).sum())
        X, y = X[keep], y[keep]
    y = np.searchsorted(np.unique(y), y).astype(int)

    # drop all-missing and constant columns
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        allnan = np.all(np.isnan(X), axis=0)
        const = np.nanstd(X, axis=0) == 0
    X = X[:, ~(allnan | const)]

    # stratified subsampling of very large datasets
    frac = SUBSAMPLE_FRACTION.get(name)
    target_n = None
    if frac is not None:
        target_n = int(round(frac * len(y)))
    if max_samples is not None and len(y) > max_samples:
        target_n = min(target_n or max_samples, max_samples)
    if target_n is not None and target_n < len(y):
        idx, _ = train_test_split(np.arange(len(y)), train_size=target_n, stratify=y, random_state=seed)
        X, y = X[idx], y[idx]
        meta["subsampled_to"] = int(target_n)

    meta.update(n=int(X.shape[0]), m=int(X.shape[1]), q=int(y.max() + 1),
                missing_fraction=float(np.isnan(X).mean()))
    return X, y, meta


# ---------------------------------------------------------------------------
# Potts local statistics
# ---------------------------------------------------------------------------
BETA_MAX = 20.0   # used when the MPL root does not exist (perfectly separable graph)


def label_counts(X, y, k):
    A = kneighbors_graph(X, n_neighbors=k).tocsr()
    n, q = len(y), int(y.max()) + 1
    rows = np.repeat(np.arange(n), np.diff(A.indptr))
    U = np.zeros((n, q))
    np.add.at(U, (rows, y[A.indices]), 1.0)
    return U, A


def gibbs(U, beta):
    L = beta * U
    L = L - L.max(axis=1, keepdims=True)
    P = np.exp(L)
    return P / P.sum(axis=1, keepdims=True)


def mpl_beta(U, y):
    """Unique root of the strictly decreasing pseudo-likelihood score (Prop. 'MPL')."""
    n = len(y)
    obs = U[np.arange(n), y].sum()
    f = lambda b: obs - (gibbs(U, b) * U).sum()
    if f(0.0) <= 0:
        return 0.0
    if f(BETA_MAX) > 0:
        return BETA_MAX
    return optimize.brentq(f, 0.0, BETA_MAX)


def local_fisher(U, y, beta):
    n = len(y)
    P = gibbs(U, beta)
    mu = (P * U).sum(1)
    Psi = (P * (U - mu[:, None]) ** 2).sum(1)
    Phi = (U[np.arange(n), y] - mu) ** 2
    return Phi, Psi, P, mu


def cubas_scores(U, y, beta, lam=1e-4):
    Phi, Psi, P, mu = local_fisher(U, y, beta)
    S = -Psi / (Phi + lam)
    K = (S - S.min()) / max(S.max() - S.min(), 1e-300)
    return K, P, mu, Psi


def node_pvalues(U, P, mu, Psi, y):
    """pi_i = sum_{l : z_i(l)^2 >= z_i(y_i)^2} p_beta(l | eta_i)."""
    n = len(y)
    Z2 = (U - mu[:, None]) ** 2 / np.maximum(Psi, 1e-300)[:, None]
    z_obs = Z2[np.arange(n), y][:, None]
    return (P * (Z2 >= z_obs - 1e-12)).sum(1)


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
def _otsu(K, n_bins=256):
    c, e = np.histogram(K, bins=n_bins, range=(0, 1))
    bc = 0.5 * (e[:-1] + e[1:]); t = c.sum()
    cw, cwm = np.cumsum(c), np.cumsum(c * bc)
    wL = cw[:-1] / t; wH = 1 - wL
    mL = cwm[:-1] / np.maximum(cw[:-1], 1)
    mH = (cwm[-1] - cwm[:-1]) / np.maximum(t - cw[:-1], 1)
    s = wL * wH * (mL - mH) ** 2
    return None if s.max() < 1e-10 else float(bc[np.argmax(s)])


def adaptive_threshold(K, D_min=2.6):
    def quantile_rule():
        q25, q75 = np.quantile(K, [0.25, 0.75])
        return q75 if q75 - q25 > 0 else np.quantile(K, 0.95)
    if K.max() - K.min() < 1e-10:
        return np.quantile(K, 0.95)
    t = _otsu(K)
    g = GaussianMixture(2, random_state=42, n_init=5).fit(K.reshape(-1, 1))
    (m1, m2), (s1, s2) = g.means_.ravel(), np.sqrt(g.covariances_.ravel())
    D = np.sqrt(2) * abs(m1 - m2) / np.sqrt(s1 ** 2 + s2 ** 2)
    if t is not None and D >= D_min and max(m1, m2) >= 0.1:
        return t
    return quantile_rule()


NOISE_FRAC = 0.2   # set by --noise-frac


def noise_mask(U, y, pi=None, noise_frac=None):
    """Probable label errors: the vertex is out-voted by its neighbourhood
    (local margin d_i < 0) AND at most `noise_frac` of its k neighbours share its
    label (default 0.2, i.e. <= 3 of 15).

    Why not a threshold on the conditional p-value pi_i: the smallest p-value a
    vertex can reach is ~1/(exp(beta k) + q - 1), and label noise lowers beta-hat,
    so the more noise there is, the less a p-value rule detects it (with 10% of
    flipped labels it flagged nothing on iris, wine, breast_cancer and digits).
    The margin rule is beta-free; by the binary closed form z_i^2 = exp(-beta d_i)
    it induces the same ordering as the score statistic. On those datasets with
    10% flipped labels it reached precision 0.90-1.00 and recall 0.78-1.00."""
    noise_frac = NOISE_FRAC if noise_frac is None else noise_frac
    n = len(y)
    own = U[np.arange(n), y]
    Uo = U.copy(); Uo[np.arange(n), y] = -1
    k = U.sum(1)
    return (own - Uo.max(1) < 0) & (own <= noise_frac * k)


def cubas_partition(Xp, yp, k=15, alpha_test=0.05):
    """Returns both partitions (adaptive cascade and p-value rule) and diagnostics."""
    U, A = label_counts(Xp, yp, k)
    beta = mpl_beta(U, yp)
    K, P, mu, Psi = cubas_scores(U, yp, beta)
    H_ad = K >= adaptive_threshold(K)
    pi = node_pvalues(U, P, mu, Psi, yp)
    H_te = pi <= alpha_test
    # A: directed k-NN graph (row i = neighbours of i); AT: reverse neighbours
    info = dict(beta=beta, U=U, A=A, AT=A.T.tocsr(), pi=pi, noise=noise_mask(U, yp, pi))
    return ((np.where(H_ad)[0], np.where(~H_ad)[0], info),
            (np.where(H_te)[0], np.where(~H_te)[0], info))


# ---------------------------------------------------------------------------
# Selection methods (return B indices into the pool)
# ---------------------------------------------------------------------------
def sel_random(rng, n, B, **_):
    return rng.choice(n, B, replace=False)


def sel_stratified(rng, n, B, y, **_):
    """Class-stratified random sampling with the same per-class quotas
    (class_quotas) used by the stratified CuBAS variants."""
    return np.concatenate([rng.choice(np.where(y == c)[0], Bc, replace=False)
                           for c, Bc in class_quotas(y, B).items()])


def _alloc(rng, H, L, B, alpha):
    nH = round(B * len(H) / (len(H) + len(L))) if alpha is None else min(len(H), round(alpha * B))
    nH = int(min(len(H), max(B - len(L), nH)))
    return np.concatenate([rng.choice(H, nH, replace=False), rng.choice(L, B - nH, replace=False)])


def sel_cubas(rng, n, B, part, alpha=None, **_):
    H, L, _ = part
    return _alloc(rng, H, L, B, alpha)


def sel_margin(rng, n, B, part, y, alpha=None, **_):
    H, _, info = part
    U = info["U"]; own = U[np.arange(n), y]; Uo = U.copy(); Uo[np.arange(n), y] = -1
    order = np.argsort(own - Uo.max(1) + 1e-6 * rng.random(n))
    return _alloc(rng, order[: len(H)], order[len(H):], B, alpha)


def _fill(rng, core, n, B):
    core = np.asarray(core, dtype=int)
    if len(core) >= B:
        return rng.choice(core, B, replace=False)
    rest = np.setdiff1d(np.arange(n), core)
    return np.concatenate([core, rng.choice(rest, B - len(core), replace=False)])


def sel_enn(rng, n, B, X, y, cache, k_edit=3, **_):
    if "enn" not in cache:
        nb = KNN(n_neighbors=k_edit + 1).fit(X, y).kneighbors(X, return_distance=False)[:, 1:]
        q = y.max() + 1
        votes = np.zeros((n, q)); np.add.at(votes, (np.repeat(np.arange(n), k_edit), y[nb].ravel()), 1)
        cache["enn"] = np.where(votes.argmax(1) == y)[0]
    return _fill(rng, cache["enn"], n, B)


def sel_cnn(rng, n, B, X, y, **_):
    """Hart's CNN (1-NN rule updated after every addition); stops at B points."""
    order = rng.permutation(n)
    S = [order[0]]
    dist = np.linalg.norm(X - X[order[0]], axis=1)
    lab = np.full(n, y[order[0]])
    changed = True
    while changed and len(S) < B:
        changed = False
        for i in order:
            if lab[i] != y[i]:
                S.append(i); changed = True
                d = np.linalg.norm(X - X[i], axis=1)
                upd = d < dist
                dist[upd] = d[upd]; lab[upd] = y[i]
                if len(S) >= B:
                    break
    return _fill(rng, S, n, B)


def sel_kcenter(rng, n, B, X, cache, B_max, **_):
    """Greedy k-center; the greedy order is nested, so it is computed once per
    repetition (up to the largest budget) and truncated."""
    if "kcenter" not in cache:
        S = [int(rng.integers(n))]
        d = np.linalg.norm(X - X[S[0]], axis=1)
        for _ in range(B_max - 1):
            j = int(np.argmax(d)); S.append(j)
            d = np.minimum(d, np.linalg.norm(X - X[j], axis=1))
        cache["kcenter"] = np.array(S)
    return cache["kcenter"][:B]


def sel_entropy(rng, n, B, X, y, **_):
    seed = sel_stratified(rng, n, max(len(np.unique(y)), B // 2), y)
    pool = np.setdiff1d(np.arange(n), seed)
    pr = np.clip(KNN(n_neighbors=min(5, len(seed))).fit(X[seed], y[seed]).predict_proba(X[pool]), 1e-12, None)
    H = -(pr * np.log(pr)).sum(1)
    return np.concatenate([seed, pool[np.argsort(-H)[: B - len(seed)]]])


# ---------------------------------------------------------------------------
# Class-stratified sampling inside the curvature strata
# ---------------------------------------------------------------------------
def class_quotas(y, B):
    """Per-class budgets B_c with sum B_c = B and B_c ~ B n_c / n (largest-remainder
    rounding), at least one point per class when B >= q, and B_c <= n_c.
    These are the same class counts that the `stratified` baseline uses."""
    cls, cnt = np.unique(y, return_counts=True)
    raw = B * cnt / cnt.sum()
    Bc = np.floor(raw).astype(int)
    if B >= len(cls):
        Bc = np.maximum(Bc, 1)
    Bc = np.minimum(Bc, cnt)
    rem = raw - np.floor(raw)
    while Bc.sum() < B:                         # give leftovers to largest remainders
        free = np.where(Bc < cnt)[0]
        j = free[np.argmax(rem[free])]
        Bc[j] += 1; rem[j] = -1
    while Bc.sum() > B:                         # (only after the max(.,1) step)
        j = np.argmax(np.where(Bc > 1, Bc - raw, -np.inf))
        Bc[j] -= 1
    return dict(zip(cls, Bc))


def _alloc_class_stratified(rng, H, L, B, y, alpha, exclude=None):
    """For every class c, take its quota B_c (same as `stratified`) and split it
    between H_c = H n {y=c} and L_c = L n {y=c}:
        alpha=None : proportional, n_Hc = round(B_c |H_c| / n_c)
        alpha      : n_Hc = round(alpha B_c)  (boundary points over-represented)
    clipped so that n_Hc <= |H_c| and B_c - n_Hc <= |L_c|.
    `exclude` (boolean mask): points removed from H_c and L_c before sampling; they
    are only used if a class has fewer than B_c remaining points."""
    Hset = np.zeros(len(y), bool); Hset[H] = True
    ok = np.ones(len(y), bool) if exclude is None else ~exclude
    sel = []
    for c, Bc in class_quotas(y, B).items():
        Hc = np.where(Hset & ok & (y == c))[0]
        Lc = np.where(~Hset & ok & (y == c))[0]
        if len(Hc) + len(Lc) < Bc:                       # not enough clean points
            extra = np.where(~ok & (y == c))[0]
            sel += [Hc, Lc, rng.choice(extra, Bc - len(Hc) - len(Lc), replace=False)]
            continue
        if alpha is None:
            nH = round(Bc * len(Hc) / max(len(Hc) + len(Lc), 1))
        else:
            nH = round(alpha * Bc)
        nH = int(min(len(Hc), max(Bc - len(Lc), nH)))
        sel.append(rng.choice(Hc, nH, replace=False))
        sel.append(rng.choice(Lc, Bc - nH, replace=False))
    return np.concatenate(sel)


# ---------------------------------------------------------------------------
# Idea 3: remove probable label errors before class-stratified CuBAS
# ---------------------------------------------------------------------------
def sel_cubas_strat_clean(rng, n, B, part, y, alpha=None, **_):
    """cubas_strat_prop after discarding probable label errors (noise_mask)."""
    H, _, info = part
    return _alloc_class_stratified(rng, H, None, B, y, alpha, exclude=info["noise"])


# ---------------------------------------------------------------------------
# Ideas 1 and 2: sequential CuBAS (conditional surprise) with optional
# graph non-maximum suppression
# ---------------------------------------------------------------------------
def sel_cubas_seq(rng, n, B, part, y, nms_gamma=0.0, seed_frac=0.2, rounds=10, **_):
    """Greedy batch selection conditioned on the current training set S.

    Score of a candidate i (Potts surprise of its true label given its selected
    neighbours):
        s_i(S) = -log p_beta(y_i | eta_i n S),
        p_beta(l | eta_i n S) ~ exp(beta U_i^S(l)),  U_i^S(l) = #{j in eta_i n S : y_j = l}.
    s_i is large when the selected neighbours of i carry other labels (i would be
    misclassified by the current set) and equals log q when i has no selected
    neighbour (i is uncovered).

    - The class composition is the same as `stratified` (per-class quotas).
    - Seed: class-stratified proportional CuBAS sample with seed_frac * B points.
    - The remaining budget is filled in `rounds` batches; U^S is updated after
      each batch through the reverse k-NN lists.
    - nms_gamma > 0 (idea 2): inside a batch, points are taken one at a time and
      the scores of the neighbours and reverse neighbours of each chosen point are
      multiplied by (1 - nms_gamma), which spreads the batch over the graph.
    """
    H, _, info = part
    beta, A, AT = info["beta"], info["A"], info["AT"]
    q = int(y.max()) + 1
    quotas = class_quotas(y, B)
    left = np.zeros(q, int)
    for c, v in quotas.items():
        left[c] = v
    inS = np.zeros(n, bool)
    US = np.zeros((n, q))

    def add(points):
        points = np.asarray(points, int)
        inS[points] = True
        np.subtract.at(left, y[points], 1)
        js = np.concatenate([AT.indices[AT.indptr[a]:AT.indptr[a + 1]] for a in points]) if len(points) else np.array([], int)
        labs = np.concatenate([np.full(AT.indptr[a + 1] - AT.indptr[a], y[a]) for a in points]) if len(points) else np.array([], int)
        np.add.at(US, (js, labs), 1.0)

    # seed (trimmed to the final class quotas)
    s0 = max(len(quotas), int(round(seed_frac * B)))
    seed = _alloc_class_stratified(rng, H, None, min(s0, B), y, None)
    keep = []
    cnt = np.zeros(q, int)
    for a in seed:
        if cnt[y[a]] < left[y[a]]:
            keep.append(a); cnt[y[a]] += 1
    add(keep)

    class_idx = [np.where(y == c)[0] for c in range(q)]
    remaining = B - int(inS.sum())
    batch = int(np.ceil(remaining / rounds)) if remaining > 0 else 0
    while remaining > 0:
        Lg = beta * US
        Lg -= Lg.max(1, keepdims=True)
        logp = Lg[np.arange(n), y] - np.log(np.exp(Lg).sum(1))
        score = -logp + 1e-9 * rng.random(n)                 # random tie-breaking
        score[inS] = -np.inf
        score[left[y] <= 0] = -np.inf
        b = min(batch, remaining)
        picked = []
        if nms_gamma <= 0:
            used = np.zeros(q, int)
            for i in np.argsort(-score):                     # top-b, respecting class quotas
                if not np.isfinite(score[i]):
                    break
                if used[y[i]] < left[y[i]]:
                    picked.append(i); used[y[i]] += 1
                    if len(picked) == b:
                        break
        else:
            s = score.copy()
            used = np.zeros(q, int)
            for _ in range(b):
                i = int(np.argmax(s))
                if not np.isfinite(s[i]):
                    break
                picked.append(i); s[i] = -np.inf
                c = y[i]; used[c] += 1
                if used[c] >= left[c]:
                    s[class_idx[c]] = -np.inf
                nb = np.concatenate([A.indices[A.indptr[i]:A.indptr[i + 1]],
                                     AT.indices[AT.indptr[i]:AT.indptr[i + 1]]])
                fin = np.isfinite(s[nb])
                s[nb[fin]] *= (1.0 - nms_gamma)
        if not picked:
            break
        add(picked)
        remaining = B - int(inS.sum())

    sel = np.where(inS)[0]
    if len(sel) < B:                                         # safety net (should not occur)
        sel = _fill(rng, sel, n, B)
    return sel


def sel_cubas_strat(rng, n, B, part, y, alpha=None, **_):
    H, _, _ = part
    return _alloc_class_stratified(rng, H, None, B, y, alpha)


def sel_margin_strat(rng, n, B, part, y, alpha=None, **_):
    """k-NN-margin ablation with the same class-stratified allocation."""
    H, _, info = part
    U = info["U"]; own = U[np.arange(n), y]; Uo = U.copy(); Uo[np.arange(n), y] = -1
    order = np.argsort(own - Uo.max(1) + 1e-6 * rng.random(n))
    return _alloc_class_stratified(rng, order[: len(H)], None, B, y, alpha)


METHODS = {
    # baselines
    "random": sel_random,
    "stratified": sel_stratified,
    "enn": sel_enn,
    "cnn": sel_cnn,
    "kcenter": sel_kcenter,
    "entropy": sel_entropy,
    # CuBAS, allocation over H/L only (previous version)
    "cubas_prop": lambda **kw: sel_cubas(alpha=None, **kw),
    "cubas_a0.5": lambda **kw: sel_cubas(alpha=0.5, **kw),
    "cubas_test_a0.5": lambda **kw: sel_cubas(alpha=0.5, **{**kw, "part": kw["part_test"]}),
    "margin_a0.5": lambda **kw: sel_margin(alpha=0.5, **kw),
    # CuBAS, class-stratified inside H and L (new)
    "cubas_strat_prop": lambda **kw: sel_cubas_strat(alpha=None, **kw),
    "cubas_strat_a0.5": lambda **kw: sel_cubas_strat(alpha=0.5, **kw),
    "cubas_test_strat_a0.5": lambda **kw: sel_cubas_strat(alpha=0.5, **{**kw, "part": kw["part_test"]}),
    "margin_strat_a0.5": lambda **kw: sel_margin_strat(alpha=0.5, **kw),
    # improvements (ideas 1-3)
    "cubas_strat_prop_clean": lambda **kw: sel_cubas_strat_clean(alpha=None, **kw),
    "cubas_seq": lambda **kw: sel_cubas_seq(nms_gamma=0.0, **kw),
    "cubas_seq_nms": lambda **kw: sel_cubas_seq(nms_gamma=0.5, **kw),
}


# ---------------------------------------------------------------------------
# Classifiers used for evaluation
# ---------------------------------------------------------------------------
def make_classifier(name, n_train):
    if name == "knn":
        return KNN(n_neighbors=min(5, n_train))
    if name == "svm":
        from sklearn.svm import SVC
        return SVC(kernel="rbf", C=1.0, gamma="scale")
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=1000)
    if name == "nb":
        from sklearn.naive_bayes import GaussianNB
        return GaussianNB()
    if name == "tree":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(random_state=0)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=0)
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(hidden_layer_sizes=(100,), max_iter=100, random_state=0)
    raise ValueError(name)


def fit_predict(name, Xtr, ytr, Xte):
    if len(np.unique(ytr)) < 2:                         # degenerate training set
        return np.full(len(Xte), ytr[0])
    return make_classifier(name, len(ytr)).fit(Xtr, ytr).predict(Xte)


CLASSIFIERS = ("knn", "svm", "logreg", "nb", "tree", "rf", "mlp")


# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------
def run_dataset(X, y, fractions, reps, methods, k=15, test_size=0.3, seed=0, verbose=True,
                classifiers=("knn",)):
    """Every selection is evaluated with every classifier in `classifiers`.
    Returns out[classifier][method][fraction] = list of balanced accuracies."""
    rng = np.random.default_rng(seed)
    out = {c: {m: {p: [] for p in fractions} for m in methods} for c in classifiers}
    diag = {"beta": [], "H_frac_adaptive": [], "H_frac_test": [], "noise_frac": []}
    for r in range(reps):
        t0 = time.time()
        pool, test = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y,
                                      random_state=int(rng.integers(2**31)))
        # preprocessing fitted on the pool only
        imp = SimpleImputer(strategy="median").fit(X[pool])
        sc = StandardScaler().fit(imp.transform(X[pool]))
        Xp = sc.transform(imp.transform(X[pool])); Xt = sc.transform(imp.transform(X[test]))
        yp, yt = y[pool], y[test]
        part, part_test = cubas_partition(Xp, yp, k)
        diag["beta"].append(part[2]["beta"])
        diag["H_frac_adaptive"].append(len(part[0]) / len(yp))
        diag["H_frac_test"].append(len(part_test[0]) / len(yp))
        diag["noise_frac"].append(float(np.mean(part[2]["noise"])))
        q = len(np.unique(yp))
        budgets = {p: max(q, round(p * len(yp))) for p in fractions}
        cache = {}
        for p in fractions:
            B = budgets[p]
            for m in methods:
                idx = METHODS[m](rng=rng, n=len(yp), B=B, X=Xp, y=yp, part=part,
                                 part_test=part_test, cache=cache, B_max=max(budgets.values()))
                for c in classifiers:
                    out[c][m][p].append(bacc(yt, fit_predict(c, Xp[idx], yp[idx], Xt)))
        if verbose:
            print(f"    rep {r + 1}/{reps}  ({time.time() - t0:.1f}s, beta={part[2]['beta']:.3f}, "
                  f"|H|/n={len(part[0]) / len(yp):.2f})", flush=True)
    return out, diag


def _scores_by_classifier(res):
    """New files: scores[classifier][method][fraction]; older files (k-NN only):
    scores[method][fraction]."""
    s = res["scores"]
    first = next(iter(s.values()))
    first_key = next(iter(first))
    try:
        float(first_key)
        return {"knn": s}                          # old format
    except ValueError:
        return s


def summarize(all_results):
    rows = []
    for ds, res in all_results.items():
        for c, sc in _scores_by_classifier(res).items():
            for m, d in sc.items():
                for p, v in d.items():
                    rows.append(dict(dataset=ds, classifier=c, method=m, fraction=float(p),
                                     mean=np.mean(v), std=np.std(v), reps=len(v)))
    df = pd.DataFrame(rows)
    aulc = df.groupby(["classifier", "dataset", "method"])["mean"].mean().unstack("method")
    return df, aulc


PAIRS = [("cubas_strat_prop", "stratified"),
         ("cubas_strat_prop_clean", "stratified"),
         ("cubas_seq", "stratified"),
         ("cubas_seq_nms", "stratified"),
         ("cubas_seq_nms", "cubas_seq"),
         ("cubas_seq_nms", "entropy"),
         ("cubas_strat_prop_clean", "cubas_strat_prop"),
         ("cubas_strat_a0.5", "stratified"),
         ("cubas_strat_a0.5", "margin_strat_a0.5")]


def paired_table(aulc_c):
    from scipy.stats import wilcoxon
    rows = []
    for m1, m2 in PAIRS:
        if m1 in aulc_c and m2 in aulc_c:
            d = (aulc_c[m1] - aulc_c[m2]).dropna()
            p = np.nan
            if len(d) >= 5 and np.any(d != 0):
                p = wilcoxon(d).pvalue
            rows.append(dict(method=m1, vs=m2, datasets=len(d), mean_diff=d.mean(),
                             wins=int((d > 0).sum()), losses=int((d < 0).sum()), wilcoxon_p=p))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--group", choices=list(GROUPS), help="benchmark group of the paper")
    src.add_argument("--datasets", nargs="+",
                     help="OpenML names (name or name@version) or numeric OpenML data ids")
    ap.add_argument("--fractions", nargs="+", type=float,
                    default=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                             0.55, 0.60, 0.65, 0.70, 0.75, 0.80])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--classifier", nargs="+", default=["knn"], choices=list(CLASSIFIERS),
                    help="classifier(s) used to evaluate every selected training set: "
                         "knn, svm (RBF), logreg, nb (Gaussian naive Bayes), tree (decision tree), "
                         "rf (random forest, 100 trees), mlp (one hidden layer of 100 units)")
    ap.add_argument("--noise-frac", type=float, default=0.2,
                    help="cubas_strat_prop_clean: out-voted vertices whose label is held by at most "
                         "this fraction of their k neighbours are discarded as probable label errors")
    ap.add_argument("--k", type=int, default=15, help="neighbors of the CuBAS graph")
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--max-samples", type=int, default=None,
                    help="stratified subsample of datasets larger than this")
    ap.add_argument("--min-class-size", type=int, default=5)
    ap.add_argument("--cache-dir", default=None, help="OpenML download cache (default: ~/scikit_learn_data)")
    ap.add_argument("--out-dir", default="results_v2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true", help="re-run datasets already in --out-dir")
    a = ap.parse_args()
    global NOISE_FRAC
    NOISE_FRAC = a.noise_frac

    specs = GROUPS[a.group] if a.group else (a.datasets or ["iris", "wine", "breast_cancer", "digits"])
    os.makedirs(a.out_dir, exist_ok=True)
    all_results, failures = {}, {}

    for spec in specs:
        fname = os.path.join(a.out_dir, str(spec).replace("/", "_").replace("@", "_v") + ".json")
        if os.path.exists(fname) and not a.overwrite:
            print(f"[skip] {spec}: already in {fname}")
            all_results[spec] = json.load(open(fname))
            continue
        print(f"\n=== {spec} ===", flush=True)
        try:
            X, y, meta = load_dataset(spec, a.cache_dir, a.max_samples, a.min_class_size)
            print(f"  n={meta['n']}  m={meta['m']}  q={meta['q']}  "
                  f"missing={meta['missing_fraction']:.3f}"
                  + (f"  dropped classes={meta['dropped_classes']}" if "dropped_classes" in meta else "")
                  + (f"  subsampled to {meta['subsampled_to']}" if "subsampled_to" in meta else ""),
                  flush=True)
            if meta["n"] * (1 - a.test_size) <= a.k + 1:
                raise ValueError("pool too small for the k-NN graph")
            t0 = time.time()
            scores, diag = run_dataset(X, y, a.fractions, a.reps, a.methods, a.k, a.test_size,
                                       a.seed, classifiers=a.classifier)
            res = dict(meta=meta, settings=vars(a), seconds=time.time() - t0, diagnostics=diag,
                       scores={c: {m: {str(p): v for p, v in d.items()} for m, d in sc.items()}
                               for c, sc in scores.items()})
            json.dump(res, open(fname, "w"))
            all_results[spec] = res
            print(f"  probable label errors (out-voted, own-label share <= {NOISE_FRAC}): "
                  f"{100 * np.mean(diag['noise_frac']):.1f}% of the pool")
            header = "  " + " " * 24 + "".join(f"{c:>10s}" for c in a.classifier)
            print(header)
            for m in a.methods:
                print(f"  {m:24s}" + "".join(
                    f"{np.mean([np.mean(v) for v in scores[c][m].values()]):10.4f}" for c in a.classifier))
        except Exception as e:
            failures[spec] = repr(e)
            print(f"  [error] {spec}: {e}")
            traceback.print_exc()

    if all_results:
        df, aulc = summarize(all_results)
        df.to_csv(os.path.join(a.out_dir, "summary_per_fraction.csv"), index=False)
        aulc.to_csv(os.path.join(a.out_dir, "summary_aulc.csv"))
        all_pairs, all_ranks = [], []
        for c in aulc.index.get_level_values("classifier").unique():
            ac = aulc.xs(c, level="classifier").dropna(axis=1, how="all")
            print(f"\n################ classifier = {c} ################")
            print("AULC (mean balanced accuracy over budgets):")
            print(ac.round(4).to_string())
            ranks = ac.rank(axis=1, ascending=False).mean().sort_values()
            print("\nAverage rank (1 = best):")
            print(ranks.round(2).to_string())
            all_ranks.append(ranks.rename(c))
            pt = paired_table(ac)
            if not pt.empty:
                pt.insert(0, "classifier", c)
                all_pairs.append(pt)
                print("\nPaired comparisons over datasets (AULC):")
                print(pt.drop(columns="classifier").round(4).to_string(index=False))
        pd.concat(all_ranks, axis=1).to_csv(os.path.join(a.out_dir, "average_ranks.csv"))
        if all_pairs:
            pd.concat(all_pairs).to_csv(os.path.join(a.out_dir, "paired_comparisons.csv"), index=False)
    if failures:
        json.dump(failures, open(os.path.join(a.out_dir, "failures.json"), "w"), indent=1)
        print(f"\n{len(failures)} dataset(s) failed; see failures.json")


if __name__ == "__main__":
    main()
