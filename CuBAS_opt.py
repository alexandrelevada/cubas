"""
    Curvature-Aware Adaptive Sampling via Information Geometry for Supervised Classification

    Optimized version – pure-Python loops replaced by NumPy vectorized ops.

    Baselines compared:
      1. CuBAS        – curvature-based adaptive sampling (proposed method)
      2. Random       – standard random holdout
      3. Entropy      – entropy-based uncertainty sampling (k-NN posterior)
"""

import warnings
import numpy as np
import scipy as sp
import scipy.sparse as sp_sparse
import networkx as nx
import matplotlib.pyplot as plt
import sklearn.neighbors as sknn
import sklearn.datasets as skdata
from scipy.stats import iqr
from scipy import optimize
from networkx.convert_matrix import from_numpy_array
from sklearn import preprocessing, metrics
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier as KNN
from sklearn.mixture import GaussianMixture

warnings.simplefilter(action='ignore')

# ---------------------------------------------------------------------------
# Otsu's criterion (vectorized, O(n_bins²) in the worst case but O(n_bins)
# with the cumulative-sum trick — standard efficient implementation)
# ---------------------------------------------------------------------------

def _otsu_threshold(K: np.ndarray, n_bins: int = 256) -> float:
    """
    Compute Otsu's optimal threshold on the normalized curvature array K.

    Maximizes inter-class variance between the low- and high-curvature
    populations using the cumulative-sum formulation (O(n_bins), exact).

    Parameters
    ----------
    K       : 1-D array of normalized curvatures in [0, 1].
    n_bins  : histogram resolution (default 256).

    Returns
    -------
    t_otsu : float — threshold in the original [0, 1] scale of K.
    """
    counts, bin_edges = np.histogram(K, bins=n_bins, range=(0.0, 1.0))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    total = counts.sum()

    # Cumulative sums for efficient inter-class variance computation
    cum_w  = np.cumsum(counts)                        # cumulative weight
    cum_wm = np.cumsum(counts * bin_centers)          # cumulative weighted mean

    w_L = cum_w[:-1] / total                          # fraction left  class
    w_H = 1.0 - w_L                                   # fraction right class

    mu_L = cum_wm[:-1] / np.maximum(cum_w[:-1], 1)   # mean left  class
    mu_H = (cum_wm[-1] - cum_wm[:-1]) / np.maximum(total - cum_w[:-1], 1)

    # Inter-class variance (maximized at T*)
    sigma_B2 = w_L * w_H * (mu_L - mu_H) ** 2

    # Guard: if the histogram is flat, Otsu is unreliable
    if sigma_B2.max() < 1e-10:
        return None

    best = np.argmax(sigma_B2)
    return float(bin_centers[best])


# ---------------------------------------------------------------------------
# Ashman bimodality coefficient D
# (requires a 2-component GMM fit)
# ---------------------------------------------------------------------------

def _ashman_D(K: np.ndarray) -> tuple[float, float, float]:
    """
    Fit a 2-component GMM and return Ashman's D coefficient together
    with the two component means, as a diagnostic for bimodality quality.

    D >= 2  →  well-separated bimodal distribution (Otsu reliable)
    D <  2  →  unimodal or heavily overlapping  (use IQR fallback)
    """
    gmm = GaussianMixture(n_components=2, random_state=42, n_init=5)
    gmm.fit(K.reshape(-1, 1))

    mu1, mu2 = gmm.means_.flatten()
    s1,  s2  = np.sqrt(gmm.covariances_).flatten()
    D = np.sqrt(2) * abs(mu1 - mu2) / np.sqrt(s1**2 + s2**2)
    return float(D), float(mu1), float(mu2)


# ---------------------------------------------------------------------------
# IQR-based fallback (refined from the original heuristic)
# ---------------------------------------------------------------------------

def _iqr_threshold(K: np.ndarray) -> float:
    """
    Tukey-fence inspired threshold:
        T = Q3 + 1.5 * IQR
    Marks as 'high curvature' only the outlier tail of the distribution,
    appropriate when K is approximately unimodal.
    Clipped to [Q3, 0.99] to avoid degenerate cases.
    """
    Q1  = np.quantile(K, 0.25)
    Q3  = np.quantile(K, 0.75)
    IQR = Q3 - Q1
    T   = Q3 + 1.5 * IQR
    return float(np.clip(T, Q3, np.quantile(K, 0.99)))


# ---------------------------------------------------------------------------
# Main adaptive threshold estimator
# ---------------------------------------------------------------------------

def adaptive_threshold(
    K: np.ndarray,
    n_bins: int = 256,
    ashman_min: float = 2.6,
    verbose: bool = False,
) -> tuple[float, str]:
    """
    Estimate an adaptive threshold T* for the normalized curvature array K
    using the following decision cascade:

        1. Attempt Otsu's method (maximizes inter-class variance).
        2. Validate with Ashman's D: if D >= ashman_min, the distribution
           is sufficiently bimodal and Otsu's result is accepted.
        3. If D < ashman_min (near-unimodal), fall back to the Tukey-fence
           IQR criterion, which marks only the outlier tail as high-curvature.

    Parameters
    ----------
    K            : 1-D array of normalized curvatures in [0, 1].
    n_bins       : number of histogram bins for Otsu (default 256).
    ashman_min   : minimum Ashman D to trust the bimodal assumption
                   (default 2.0, the classical threshold from the literature).
    verbose      : if True, print diagnostic information.

    Returns
    -------
    T      : float — adaptive threshold in [0, 1].
    method : str   — 'otsu' | 'iqr', indicating which criterion was used.
    """
    if K.max() - K.min() < 1e-10:
        # Degenerate: all curvatures identical
        if verbose:
            print('[adaptive_threshold] Degenerate K (zero range) → T = 0.95')
        return np.quantile(K, 0.95), 'degenerate'

    # Inter-quartile range
    Q = iqr(K)
    
    # Step 1: Otsu
    t_otsu = _otsu_threshold(K, n_bins=n_bins)

    # Step 2: Ashman D for bimodality validation
    D, mu1, mu2 = _ashman_D(K)

    if verbose:
        print(f'[adaptive_threshold] Otsu T        = {t_otsu:.4f}')
        print(f'[adaptive_threshold] Ashman D      = {D:.4f}  '
              f'(mu1={mu1:.4f}, mu2={mu2:.4f})')

    if t_otsu is not None and D >= ashman_min:
        if mu2 < 0.1:
            #return np.quantile(K, 0.75), 'degenerate'
            T = np.quantile(K, 0.75) if Q > 0.0 else np.quantile(K, 0.95)
            return T, 'degenerate'
        # Bimodal: Otsu is reliable
        if verbose:
            print(f'[adaptive_threshold] Decision      = Otsu  '
                  f'(D={D:.2f} >= {ashman_min})')
        return t_otsu, 'otsu'

    # Step 3: IQR fallback
    #t_iqr = _iqr_threshold(K)
    t_iqr = np.quantile(K, 0.75) if Q > 0.0 else np.quantile(K, 0.95)
    if verbose:
        print(f'[adaptive_threshold] Decision      = IQR fallback  '
              f'(D={D:.2f} < {ashman_min})')
        print(f'[adaptive_threshold] IQR T         = {t_iqr:.4f}')

    # if t_iqr >= 0.99:
    #     return np.quantile(K, 0.75), 'invalid T, fallback to default'

    return t_iqr, 'iqr'


# ---------------------------------------------------------------------------
# Drop-in replacement for the thresholding block in the main pipeline
# ---------------------------------------------------------------------------

def apply_adaptive_threshold(K_norm: np.ndarray, verbose: bool = True):
    """
    Compute T* adaptively and zero-out low-curvature entries in-place.

    Replaces the original fixed block:
        Q = iqr(K)
        T = np.quantile(K, 0.75) if Q > 0.0 else np.quantile(K, 0.95)
        K[K < T] = 0.0

    Parameters
    ----------
    K_norm  : 1-D array of normalized curvatures (modified in-place).
    verbose : print diagnostic information (default True).

    Returns
    -------
    T      : float — threshold applied.
    method : str   — 'otsu' | 'iqr' | 'degenerate'.
    """
    T, method = adaptive_threshold(K_norm, verbose=verbose)
    K_norm[K_norm < T] = 0.0
    return T, method


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def normalize_curvatures(arr):
    lo, hi = arr.min(), arr.max()
    if hi == lo:
        return arr.copy()
    return (arr - lo) / (hi - lo)


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_KNN_Graph(dados, k):
    return sknn.kneighbors_graph(dados, n_neighbors=k, mode='distance')


def _sparse_to_neighbor_list(A_sp):
    A = A_sp.copy()
    A.eliminate_zeros()
    A = A.tocsr()
    n = A.shape[0]
    return [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(n)]


def _label_counts_matrix(neighbors_list, target, c):
    n = len(neighbors_list)
    U = np.zeros((n, c), dtype=np.int32)
    for i, nbrs in enumerate(neighbors_list):
        if len(nbrs):
            np.add.at(U[i], target[nbrs], 1)
    return U


# ---------------------------------------------------------------------------
# Potts model
# ---------------------------------------------------------------------------

def free_energy_fast(U, target):
    return int(U[np.arange(len(target)), target].sum())


def pseudo_likelihood_fast(beta, U, target, c, _free):
    W        = np.exp(beta * U)
    expected = (U * W).sum(axis=1) / W.sum(axis=1)
    return _free - expected.sum()


def FisherInformation_fast(neighbors_list, target, U, beta):
    n    = len(target)
    u_im = U[np.arange(n), target]
    v    = u_im[:, None] - U
    W    = np.exp(beta * U)
    Wsum = W.sum(axis=1)
    Wsum_sq = Wsum ** 2

    PHIs = (v * W).sum(axis=1) ** 2 / Wsum_sq

    Uw   = (U    * W).sum(axis=1)
    U2w  = (U**2 * W).sum(axis=1)
    PSIs = (U2w * Wsum - Uw ** 2) / Wsum_sq

    return PHIs, PSIs


# ---------------------------------------------------------------------------
# Entropy-based sampling
# ---------------------------------------------------------------------------

def entropy_sampling_idx(dados, target, H_nodes, L_nodes, fraction, c,
                          k_neighbors=5, rng=None):
    """
    Selects a training subset of the same size as the CuBAS subset using
    entropy-based uncertainty sampling, for a fair comparison.

    Protocol (mirrors the CuBAS HL strategy):
    ------------------------------------------
    1. Draw a stratified seed set of size n_seed = fraction * n from the
       full dataset (same budget as CuBAS training set).
    2. Fit a k-NN on the seed set.
    3. Score every non-seed sample by predictive entropy H(x).
    4. Fill the remaining budget with the top-entropy samples.

    Parameters
    ----------
    dados     : (n, m) scaled data matrix
    target    : (n,)  integer class labels
    H_nodes   : high-curvature node indices (used only to compute budget)
    L_nodes   : low-curvature node indices  (used only to compute budget)
    fraction  : float in (0, 1) – same fraction used in the CuBAS loop
    c         : number of classes
    k_neighbors: neighbors for the internal k-NN classifier
    rng       : np.random.Generator (for reproducibility)

    Returns
    -------
    train_idx : indices of selected training samples
    test_idx  : indices of remaining (test) samples
    """
    if rng is None:
        rng = np.random.default_rng()

    n = dados.shape[0]

    # Budget = same number of samples CuBAS uses at this fraction
    n_H     = round(fraction * len(H_nodes))
    n_L     = round(fraction * len(L_nodes))
    budget  = n_H + n_L                        # total CuBAS training set size

    # --- Step 1: stratified seed set (at least 1 sample per class) ----------
    classes, counts = np.unique(target, return_counts=True)
    seed_ratio      = budget / n               # seed ≈ 50% of budget
    seed_ratio      = np.clip(seed_ratio * 0.5, 1 / n, 1.0)

    seed_idx = []
    for cls, cnt in zip(classes, counts):
        cls_idx = np.where(target == cls)[0]
        n_cls   = max(1, round(seed_ratio * cnt))
        chosen  = rng.choice(cls_idx, size=min(n_cls, len(cls_idx)), replace=False)
        seed_idx.append(chosen)
    seed_idx = np.concatenate(seed_idx)

    # --- Step 2: pool = everything not in the seed set ----------------------
    all_idx  = np.arange(n)
    pool_idx = np.setdiff1d(all_idx, seed_idx)

    # --- Step 3: fit k-NN on seed set, score pool by entropy ----------------
    k_fit = min(k_neighbors, len(seed_idx))
    clf   = KNN(n_neighbors=k_fit)
    clf.fit(dados[seed_idx], target[seed_idx])

    proba   = clf.predict_proba(dados[pool_idx])          # (n_pool, c)
    proba   = np.clip(proba, 1e-12, None)
    entropy = -np.sum(proba * np.log(proba), axis=1)     # (n_pool,)
    if c > 1:
        entropy /= np.log(c)                              # normalize to [0, 1]

    # --- Step 4: fill remaining budget with top-entropy pool samples --------
    n_remaining = max(0, budget - len(seed_idx))
    top_idx     = np.argsort(entropy)[::-1][:n_remaining]
    selected    = np.concatenate([seed_idx, pool_idx[top_idx]])

    # Test set: everything not selected
    test_idx = np.setdiff1d(all_idx, selected)

    return selected, test_idx


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

_CLASS_COLORS = [
    'blue', 'red', 'green', 'purple', 'orange',
    'magenta', 'darkkhaki', 'brown', 'salmon', 'cyan', 'darkcyan',
]


def plot_KNN_graph(A, target, K=0, pos=0, layout='spring'):
    A_dense = A.toarray() if sp_sparse.issparse(A) else A
    n = A_dense.shape[0]
    G = from_numpy_array(A_dense)

    nc = len(_CLASS_COLORS)
    if isinstance(K, (list, np.ndarray)):
        K_arr = np.asarray(K)
        color_map = [
            'black' if K_arr[i] > 0
            else _CLASS_COLORS[int(target[i]) % nc]
            for i in range(n)
        ]
    else:
        color_map = [_CLASS_COLORS[int(target[i]) % nc] for i in range(n)]

    plt.figure(1)
    if np.isscalar(pos):
        pos = nx.spring_layout(G) if layout == 'spring' else nx.kamada_kawai_layout(G)
    kw = dict(pos=pos, node_color=color_map, with_labels=False,
              alpha=0.4 if n < 1000 else 0.25)
    if n < 1000:
        nx.draw_networkx(G, node_size=25, width=0.2, **kw)
    else:
        nx.draw_networkx(G, node_size=10, width=0.1, **kw)
    plt.show()
    plt.close()
    return pos


# ===========================================================================
# Main script
# ===========================================================================

##### Small datasets
X = skdata.load_iris()
#X = skdata.load_wine()
#X = skdata.load_breast_cancer()
#X = skdata.fetch_openml(name='Engine1', version=1)
#X = skdata.fetch_openml(name='monks-problems-1', version=1)
#X = skdata.fetch_openml(name='credit-g', version=1)
#X = skdata.fetch_openml(name='seeds', version=1)  
#X = skdata.fetch_openml(name='user-knowledge', version=1)
#X = skdata.fetch_openml(name='tic-tac-toe', version=1)
#X = skdata.fetch_openml(name='parkinsons', version=1)
#X = skdata.fetch_openml(name='diabetes', version=1)
#X = skdata.fetch_openml(name='anneal', version=1)
#X = skdata.fetch_openml(name='vehicle', version=1)
#X = skdata.fetch_openml(name='sonar', version=1)
#X = skdata.fetch_openml(name='blood-transfusion-service-center', version=1)
#X = skdata.fetch_openml(name='tecator', version=2)
#X = skdata.fetch_openml(name='qsar-biodeg', version=1)
#X = skdata.fetch_openml(name='arrhythmia', version=1)
#X = skdata.fetch_openml(name='parkinson-speech-uci', version=1)
#X = skdata.fetch_openml(name='cnae-9', version=1)

##### Large datasets
#X = skdata.load_digits()
#X = skdata.fetch_openml(name='semeion', version=1)
#X = skdata.fetch_openml(name='texture', version=1)
#X = skdata.fetch_openml(name='segment', version=1)
#X = skdata.fetch_openml(name='mfeat-morphological', version=1)
#X = skdata.fetch_openml(name='mfeat-fourier', version=1)
#X = skdata.fetch_openml(name='mfeat-factors', version=1)
#X = skdata.fetch_openml(name='mfeat-pixel', version=1)
#X = skdata.fetch_openml(name='satimage', version=1)
#X = skdata.fetch_openml(name='mnist_784', version=1)
#X = skdata.fetch_openml(name='Fashion-MNIST', version=1)
#X = skdata.fetch_openml(name='Kuzushiji-MNIST', version=1)
#X = skdata.fetch_openml(name='madelon', version=1)
#X = skdata.fetch_openml(name='page-blocks', version=1)
#X = skdata.fetch_openml(name='Indian_pines', version=1)
#X = skdata.fetch_openml(name='phoneme', version=1)
#X = skdata.fetch_openml(name='sylvine', version=1)
#X = skdata.fetch_openml(name='eye_movements', version=1)
#X = skdata.fetch_openml(name='GesturePhaseSegmentationProcessed', version=1)
#X = skdata.fetch_openml(name='splice', version=1)
#X = skdata.fetch_openml(name='hill-valley', version=1)
#X = skdata.fetch_openml(name='thyroid-dis', version=1)
#X = skdata.fetch_openml(name='wine-quality-white', version=1)
#X = skdata.fetch_openml(name='wine-quality-red', version=1)
#X = skdata.fetch_openml(name='eeg-eye-state', version=1)
#X = skdata.fetch_openml(name='spambase', version=1)
#X = skdata.fetch_openml(name='scene', version=1)
#X = skdata.fetch_openml(name='har', version=1)
#X = skdata.fetch_openml(name='nursery', version=1)
#X = skdata.fetch_openml(name='isolet', version=1)
#X = skdata.fetch_openml(name='ipums_la_99-small', version=1)
#X = skdata.fetch_openml(name='waveform-5000', version=1) 

##### High-dimensional datasets
#X = skdata.fetch_openml(name='micro-mass', version=1)
#X = skdata.fetch_openml(name='UMIST_Faces_Cropped', version=1)
#X = skdata.fetch_openml(name='Olivetti_Faces', version=1)
#X = skdata.fetch_openml(name='AP_Lung_Kidney', version=1)
#X = skdata.fetch_openml(name='AP_Omentum_Kidney', version=1)
#X = skdata.fetch_openml(name='AP_Breast_Uterus', version=1)
#X = skdata.fetch_openml(name='AP_Ovary_Lung', version=1)
#X = skdata.fetch_openml(name='AP_Ovary_Kidney', version=1)
#X = skdata.fetch_openml(name='leukemia', version=1)
#X = skdata.fetch_openml(name='GLI', version=1)
#X = skdata.fetch_openml(name='MLL', version=1)
#X = skdata.fetch_openml(name='CNS', version=1)
#X = skdata.fetch_openml(name='arcene', version=1)
#X = skdata.fetch_openml(name='tr11.wc', version=1)
#X = skdata.fetch_openml(name='DLBCL', version=1)
#X = skdata.fetch_openml(name='OVA_Breast', version=1)


LAYOUT = 'spring'

dados  = X['data']
target = X['target']

S      = np.array(sorted(set(target)))
target = np.searchsorted(S, np.array(target)).astype(np.int32)

# Sparse matrix
if type(dados) == sp.sparse._csr.csr_matrix:
    dados = dados.todense()
    dados = np.asarray(dados)
else:
    if not isinstance(dados, np.ndarray):
        cat_cols = dados.select_dtypes(['category']).columns
        dados[cat_cols] = dados[cat_cols].apply(lambda x: x.cat.codes)
        dados = dados.to_numpy()

n = dados.shape[0]
m = dados.shape[1]
c = len(np.unique(target))

print(f'N = {n}')
print(f'M = {m}')
print(f'C = {c}')

nn = 15
print(f'K = {nn}')
print()

dados = np.nan_to_num(dados)
dados = preprocessing.scale(dados)

if 'details' in X.keys():    
    if X['details']['name'] == 'mnist_784' or X['details']['name'] == 'Fashion-MNIST' or X['details']['name'] == 'Kuzushiji-MNIST':
        dados, _, target, _ = train_test_split(dados, target, train_size=0.2, random_state=42)

# Build SPARSE KNN graph
A_sparse = build_KNN_Graph(dados, nn)

if n < 2500:
    pos = plot_KNN_graph(A_sparse, target, layout=LAYOUT)

neighbors_list = _sparse_to_neighbor_list(A_sparse)
U     = _label_counts_matrix(neighbors_list, target, c)
_free = free_energy_fast(U, target)

def pl_wrapper(beta):
    return pseudo_likelihood_fast(beta, U, target, c, _free)

sol = optimize.root_scalar(pl_wrapper, method='secant', x0=0, x1=1)
print('MPL estimator:', sol)
print()
beta_mpl = sol.root

PHI, PSI = FisherInformation_fast(neighbors_list, target, U, beta_mpl)
curvatures = -PSI / (PHI + 0.001)
K = normalize_curvatures(curvatures)

T, method = apply_adaptive_threshold(K, verbose=True)
print(f'Adaptive threshold: T = {T:.4f}  (method: {method})')

if n < 2500:
    pos = plot_KNN_graph(A_sparse, target, K=K, pos=pos, layout=LAYOUT)

H_nodes = np.where(K > 0)[0]
L_nodes = np.where(K == 0)[0]

# ---------------------------------------------------------------------------
# Evaluation loop – three methods compared at each fraction
# ---------------------------------------------------------------------------

MAX = 100
Acc_cubas, Acc_random, Acc_entropy = [], [], []
F = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

rng = np.random.default_rng(42)

for fraction in F:

    L_cubas, L_random, L_entropy = [], [], []

    for _ in range(MAX):
        # k-NN
        model_cubas   = KNN()
        model_random  = KNN()
        model_entropy = KNN()

        # ── CuBAS (HL sampling) ──────────────────────────────────────────
        train_H   = rng.choice(H_nodes, size=round(fraction * len(H_nodes)), replace=False)
        train_L   = rng.choice(L_nodes, size=round(fraction * len(L_nodes)), replace=False)
        test_L    = np.setdiff1d(L_nodes, train_L)
        train_idx = np.concatenate([train_L, train_H])

        model_cubas.fit(dados[train_idx], target[train_idx])
        acc = metrics.balanced_accuracy_score(target[test_L], model_cubas.predict(dados[test_L]))
        L_cubas.append(acc)

        # ── Random sampling (holdout) ────────────────────────────────────
        X_tr, X_te, y_tr, y_te = train_test_split(
            dados, target, train_size=fraction, random_state=None
        )
        model_random.fit(X_tr, y_tr)
        acc = metrics.balanced_accuracy_score(y_te, model_random.predict(X_te))
        L_random.append(acc)

        # ── Entropy sampling ─────────────────────────────────────────────
        e_train, e_test = entropy_sampling_idx(
            dados, target, H_nodes, L_nodes, fraction, c, rng=rng
        )
        model_entropy.fit(dados[e_train], target[e_train])
        acc = metrics.balanced_accuracy_score(target[e_test], model_entropy.predict(dados[e_test]))
        L_entropy.append(acc)

    L_cubas   = np.array(L_cubas)
    L_random  = np.array(L_random)
    L_entropy = np.array(L_entropy)

    print(f'\n── Fraction = {fraction:.0%} ──────────────────────────────')
    for name, L in [('Random ', L_random), ('Entropy', L_entropy), ('CuBAS  ', L_cubas)]:
        print(f'  {name}  mean={L.mean():.4f}  min={L.min():.4f}'
              f'  max={L.max():.4f}  std={L.std():.4f}')

    Acc_cubas.append(L_cubas.mean())
    Acc_random.append(L_random.mean())
    Acc_entropy.append(L_entropy.mean())

Acc_cubas = np.array(Acc_cubas)
Acc_random = np.array(Acc_random)
Acc_entropy = np.array(Acc_entropy)

print(f'\n───────────────────────────────────────────────────────────')
print(f'──────────── Global averages and Std. Devs ────────────────')
print(f'───────────────────────────────────────────────────────────')
print('Random: %.4f \u00B1 %.4f' %(Acc_random.mean(), Acc_random.std()))
print('Entropy: %.4f \u00B1 %.4f' %(Acc_entropy.mean(), Acc_entropy.std()))
print('CuBAS: %.4f \u00B1 %.4f' %(Acc_cubas.mean(), Acc_cubas.std()))

print('%.4f \u00B1 %.4f \t %.4f \u00B1 %.4f \t %.4f \u00B1 %.4f' %(Acc_random.mean(), Acc_random.std(), Acc_entropy.mean(), Acc_entropy.std(), Acc_cubas.mean(), Acc_cubas.std()))

# ---------------------------------------------------------------------------
# Plot accuracy curves
# ---------------------------------------------------------------------------

plt.figure(figsize=(8, 5))
plt.plot(F, Acc_cubas,   c='b',  marker='o', label='CuBAS (proposed)')
plt.plot(F, Acc_entropy, c='g',  marker='^', label='Entropy Sampling')
plt.plot(F, Acc_random,  c='r',  marker='s', label='Random Sampling')
plt.xlabel('Training set size (%)')
plt.ylabel('Average balanced accuracy')
plt.xticks(F, [f'{int(f*100)}%' for f in F], rotation=45)
plt.legend()
plt.tight_layout()
plt.show()
plt.close()
