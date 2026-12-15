from .. import _fuel as _fuel
from .._dispatch import _call, _f32_sparse


class KMeansResult:
    """K-means clustering result.

    Parameters
    ----------
    centers : ndarray
        Cluster centers.
    labels : ndarray
        Cluster assignments.
    n_iter : int
        Number of iterations.
    inertia : float
        Final inertia objective.
    inertia_bound : float
        Bound on inertia used during optimization.
    noise_mask : ndarray of uint8, optional
        Trimmed-point mask returned by tkmeans (1=trimmed/outlier, 0=inlier).
        None for plain k-means results.
    """

    def __init__(self, centers, labels, n_iter, inertia, inertia_bound, noise_mask=None):
        self.centers = centers
        self.labels = labels
        self.n_iter = n_iter
        self.inertia = inertia
        self.inertia_bound = inertia_bound
        self.noise_mask = noise_mask

    def __repr__(self):
        return (
            f"KMeansResult(centers={self.centers}, labels={self.labels}, "
            f"n_iter={self.n_iter}, inertia={self.inertia}, "
            f"inertia_bound={self.inertia_bound}, noise_mask={self.noise_mask})"
        )


class FuzzyCMeansResult:
    """Fuzzy c-means clustering result.

    Parameters
    ----------
    centers : ndarray
        Cluster centers.
    membership : ndarray
        Fuzzy membership matrix.
    labels : ndarray
        Hard cluster assignments.
    n_iter : int
        Number of iterations.
    loss : float
        Final objective value.
    """

    def __init__(self, centers, membership, labels, n_iter, loss):
        self.centers = centers
        self.membership = membership
        self.labels = labels
        self.n_iter = n_iter
        self.loss = loss

    def __repr__(self):
        return (
            f"FuzzyCMeansResult(centers={self.centers}, membership={self.membership}, "
            f"labels={self.labels}, n_iter={self.n_iter}, loss={self.loss})"
        )


def _build_fuzzycmeans_result(result):
    if isinstance(result, FuzzyCMeansResult):
        return result
    if not isinstance(result, tuple):
        return result
    if len(result) == 5:
        centers, membership, labels, n_iter, loss = result
        return FuzzyCMeansResult(centers, membership, labels, n_iter, loss)
    return result


def _build_kmeans_result(result):
    if isinstance(result, KMeansResult):
        return result
    if not isinstance(result, tuple):
        return result
    if len(result) == 5:
        centers, labels, n_iter, inertia, inertia_bound = result
        return KMeansResult(centers, labels, n_iter, inertia, inertia_bound)
    if len(result) == 6:
        centers, labels, n_iter, inertia, inertia_bound, noise_mask = result
        return KMeansResult(centers, labels, n_iter, inertia, inertia_bound, noise_mask)
    return result


def _make_kmeans_params(k, max_iter=300, tol=1e-4, seed=None, init=None, init_m=10,
                        init_sample_size=None):
    return _fuel.KMeansParams(
        k,
        max_iter=max_iter,
        tol=tol,
        seed=seed,
        init=init,
        init_m=init_m,
        init_sample_size=init_sample_size,
    )

_KMEANS_VARIANTS = {
    'lloyd':               (_fuel.lloyd_f32,               _fuel.lloyd_f64),
    'lloyd_blas':          (_fuel.lloyd_blas_f32,          _fuel.lloyd_blas_f64),
    'lloyd_naive':         (_fuel.lloyd_naive_f32,         _fuel.lloyd_naive_f64),
    'elkan':               (_fuel.elkan_f32,               _fuel.elkan_f64),
    's_elkan':             (_fuel.simp_elkan_f32,          _fuel.simp_elkan_f64),
    'simp_elkan':          (_fuel.simp_elkan_f32,          _fuel.simp_elkan_f64),
    'simplified_elkan':    (_fuel.simp_elkan_f32,          _fuel.simp_elkan_f64),
    'hamerly':             (_fuel.hamerly_f32,             _fuel.hamerly_f64),
    's_hamerly':           (_fuel.simp_hamerly_f32,        _fuel.simp_hamerly_f64),
    'simp_hamerly':        (_fuel.simp_hamerly_f32,        _fuel.simp_hamerly_f64),
    'simplified_hamerly':  (_fuel.simp_hamerly_f32,        _fuel.simp_hamerly_f64),
    'exponion':            (_fuel.exponion_f32,            _fuel.exponion_f64),
    'shallot':             (_fuel.shallot_f32,             _fuel.shallot_f64),
    'hartigan_wong':       (_fuel.hartigan_wong_f32,       _fuel.hartigan_wong_f64),
    'hartigan_wong_quick': (_fuel.hartigan_wong_quick_f32, _fuel.hartigan_wong_quick_f64),
    'macqueen':            (_fuel.macqueen_f32,            _fuel.macqueen_f64),
    'kmedians':            (_fuel.kmedians_f32,            _fuel.kmedians_f64),
    'minibatch':           (_fuel.minibatch_f32,           _fuel.minibatch_f64),
    'jancey':              (_fuel.jancey_f32,              _fuel.jancey_f64),
}


def kmeans(data, *, k, variant='simp_elkan', max_iter=300, tol=0,
           seed=None, init=None, init_m=10, init_sample_size=None,
           batch_size=1024, alpha=2.0, decay=0.9):
    """K-means clustering (Euclidean space).

    Parameters
    ----------
    data : ndarray (n, d)
        Input data matrix.
    k : int
        Number of clusters.
    variant : {'lloyd', 'lloyd_blas', 'lloyd_naive', 'elkan', 'simp_elkan', 'minibatch',
               'hamerly', 'simp_hamerly', 'exponion', 'shallot',
               'hartigan_wong', 'hartigan_wong_quick', 'macqueen',
               'kmedians', 'jancey'}, default 'simp_elkan'
        Algorithm variant.
    max_iter : int, default 300
        Maximum number of iterations.
    tol : float, default 0
        Convergence tolerance. A value of 0 disables early termination and
        requires actual convergence.
    seed : int or None, default None
        Optional RNG seed for reproducibility.
    init_m : int, default 10
        Markov chain length when ``init='k-mc2'``.
    init_sample_size : int or None, default None
        Number of points used by subsampled k-means++ initialization. Defaults
        to ``10 * k``. The sample size is capped at the number of input points.
    alpha : float, default 2.0
        Jancey reflection factor. Must be at least 1; 2 gives classic reflection.
    decay : float, default 0.9
        Jancey decay factor in [0, 1]. Each iteration updates alpha as
        ``1 + (alpha - 1) * decay``.
    init : str, ndarray, or None, default None
        Initialization method. Supported values are:
        - 'random'
        - 'first'
        - 'kmeans++'
        - 'k-mc2' (assumption-free k-MC2)
        - 'kgeometric++'
        - a 2-D NumPy array of shape (k, d) for fixed initial centers.

    Returns
    -------
    KMeansResult
        Named result object with `centers`, `labels`, `n_iter`, `inertia`,
        and `inertia_bound`.
    """
    if init is None and hasattr(data, 'shape') and data.shape[0] > 1000 * k:
        init = 'subsample_kmeans++'
    params = _make_kmeans_params(k, max_iter=max_iter, tol=tol,
                                 seed=seed, init=init, init_m=init_m,
                                 init_sample_size=init_sample_size)
    v = variant.lower()
    if v not in _KMEANS_VARIANTS:
        raise ValueError(
            f"unknown kmeans variant '{variant}'. Valid: {sorted(_KMEANS_VARIANTS)}"
        )
    f32_fn, f64_fn = _KMEANS_VARIANTS[v]
    if v == 'minibatch':
        return _build_kmeans_result(_call(f32_fn, f64_fn, data, params, batch_size))
    if v == 'jancey':
        return _build_kmeans_result(_call(f32_fn, f64_fn, data, params, alpha, decay))
    return _build_kmeans_result(_call(f32_fn, f64_fn, data, params))


def kmedians(data, *, k, max_iter=300, tol=0, seed=None, init=None):
    """K-medians clustering (Euclidean space).

    Parameters
    ----------
    data : ndarray (n, d)
        Input data matrix.
    k : int
        Number of clusters.
    max_iter : int, default 300
        Maximum number of iterations.
    tol : float, default 0
        Convergence tolerance. A value of 0 disables early termination and
        requires actual convergence.
    seed : int or None, default None
        Optional RNG seed for reproducibility.
    init : str, ndarray, or None, default None
        Initialization method. Supported values are:
        - 'random'
        - 'first'
        - 'kmeans++'
        - 'subsample_kmeans++' (used by default above 1000 * k points)
        - 'k-mc2' for assumption-free k-MC2 initialization
        - 'kgeometric++'
        - a 2-D NumPy array of shape (k, d) for fixed initial centers.

    Returns
    -------
    KMeansResult
        Named result object with `centers`, `labels`, `n_iter`, `inertia`,
        and `inertia_bound`.
    """
    params = _make_kmeans_params(k, max_iter=max_iter, tol=tol,
                                 seed=seed, init=init)
    return _build_kmeans_result(_call(_fuel.kmedians_f32, _fuel.kmedians_f64, data, params))


_KGEOMETRIC_VARIANTS = {
    'default': (_fuel.kgeometric_f32,    _fuel.kgeometric_f64),
    'sh':      (_fuel.kgeometric_sh_f32, _fuel.kgeometric_sh_f64),
}


def kgeometric(data, *, k, steps, variant='default', max_iter=300,
               tol=1e-4, seed=None, init=None):
    """K-geometric-means clustering.

    Parameters
    ----------
    data : ndarray (n, d)
        Input data matrix.
    k : int
        Number of clusters.
    steps : int
        Number of geometric update steps.
    variant : {'default', 'sh'}, default 'default'
        Algorithm variant; 'sh' uses Hamerly-style acceleration.
    max_iter : int, default 300
        Maximum number of iterations.
    tol : float, default 1e-4
        Convergence tolerance.
    seed : int or None, default None
        Optional RNG seed for reproducibility.
    init : str, ndarray, or None, default None
        Initialization method.

    Returns
    -------
    KMeansResult
        Named result object with `centers`, `labels`, `n_iter`, `inertia`,
        and `inertia_bound`.
    """
    params = _make_kmeans_params(k, max_iter=max_iter, tol=tol,
                                 seed=seed, init=init)
    v = variant.lower()
    if v not in _KGEOMETRIC_VARIANTS:
        raise ValueError(
            f"unknown kgeometric variant '{variant}'. Valid: {sorted(_KGEOMETRIC_VARIANTS)}"
        )
    f32_fn, f64_fn = _KGEOMETRIC_VARIANTS[v]
    return _build_kmeans_result(_call(f32_fn, f64_fn, data, params, steps))


def kgmedians(data, *, k, gamma, alpha, max_iter=300, tol=1e-4,
              seed=None, init=None):
    """Generalised k-medians clustering.

    Parameters
    ----------
    data : ndarray (n, d)
        Input data matrix.
    k : int
        Number of clusters.
    gamma : float
        Gamma parameter for the generalised k-medians objective.
    alpha : float
        Alpha parameter for the generalised k-medians objective.
    max_iter : int, default 300
        Maximum number of iterations.
    tol : float, default 1e-4
        Convergence tolerance.
    seed : int or None, default None
        Optional RNG seed for reproducibility.
    init : str, ndarray, or None, default None
        Initialization method.

    Returns
    -------
    KMeansResult
        Named result object with `centers`, `labels`, `n_iter`, `inertia`,
        and `inertia_bound`.
    """
    params = _make_kmeans_params(k, max_iter=max_iter, tol=tol,
                                 seed=seed, init=init)
    return _build_kmeans_result(_call(_fuel.kgmedians_f32, _fuel.kgmedians_f64, data, params, gamma, alpha))


def kharmonic(data, *, k, p, max_iter=300, tol=1e-4,
              seed=None, init=None):
    """K-harmonic means clustering.

    Parameters
    ----------
    data : ndarray (n, d)
        Input data matrix.
    k : int
        Number of clusters.
    p : float
        Harmonic power parameter.
    max_iter : int, default 300
        Maximum number of iterations.
    tol : float, default 1e-4
        Convergence tolerance.
    seed : int or None, default None
        Optional RNG seed for reproducibility.
    init : str, ndarray, or None, default None
        Initialization method.

    Returns
    -------
    KMeansResult
        Named result object with `centers`, `labels`, `n_iter`, `inertia`,
        and `inertia_bound`.
    """
    params = _make_kmeans_params(k, max_iter=max_iter, tol=tol,
                                 seed=seed, init=init)
    return _build_kmeans_result(_call(_fuel.kharmonic_f32, _fuel.kharmonic_f64, data, params, p))


def tkmeans(data, *, k, alpha, max_iter=300, tol=0,
            seed=None, init=None):
    """Trimmed k-means clustering.

    Parameters
    ----------
    data : ndarray (n, d)
        Input data matrix.
    k : int
        Number of clusters.
    alpha : float
        Trimming proportion parameter.
    max_iter : int, default 300
        Maximum number of iterations.
    tol : float, default 0
        Convergence tolerance. A value of 0 disables early termination.
    seed : int or None, default None
        Optional RNG seed for reproducibility.
    init : str, ndarray, or None, default None
        Initialization method.

    Returns
    -------
    KMeansResult
        Named result object with `centers`, `labels`, `n_iter`, `inertia`,
        and `inertia_bound`.
    """
    params = _make_kmeans_params(k, max_iter=max_iter, tol=tol,
                                 seed=seed, init=init)
    return _build_kmeans_result(_call(_fuel.tkmeans_f32, _fuel.tkmeans_f64, data, params, alpha))


def fuzzycmeans(data, *, k, m, max_iter=300, tol=1e-4,
               seed=None, init=None):
    """Fuzzy c-means clustering (Lloyd update).

    Parameters
    ----------
    data : ndarray (n, d)
        Input data matrix.
    k : int
        Number of clusters.
    m : float
        Fuzziness exponent.
    max_iter : int, default 300
        Maximum number of iterations.
    tol : float, default 1e-4
        Convergence tolerance.
    seed : int or None, default None
        Optional RNG seed for reproducibility.
    init : str, ndarray, or None, default None
        Initialization method.

    Returns
    -------
    FuzzyCMeansResult
        Named result object with `centers`, `membership`, `labels`,
        `n_iter`, and `loss`.
    """
    params = _make_kmeans_params(k, max_iter=max_iter, tol=tol,
                                 seed=seed, init=init)
    return _build_fuzzycmeans_result(
        _call(_fuel.fuzzy_lloyd_f32, _fuel.fuzzy_lloyd_f64, data, params, m)
    )


_SPHERICAL_VARIANTS = {
    'lloyd':             (_fuel.spherical_lloyd_f32,       _fuel.spherical_lloyd_f64),
    'elkan':             (_fuel.spherical_elkan_f32,       _fuel.spherical_elkan_f64),
    'selkan':            (_fuel.spherical_simp_elkan_f32,  _fuel.spherical_simp_elkan_f64),
    'simp_elkan':        (_fuel.spherical_simp_elkan_f32,  _fuel.spherical_simp_elkan_f64),
    'simplified_elkan':  (_fuel.spherical_simp_elkan_f32,  _fuel.spherical_simp_elkan_f64),
    'hamerly':           (_fuel.spherical_hamerly_f32,     _fuel.spherical_hamerly_f64),
    's_hamerly':         (_fuel.spherical_simp_hamerly_f32,_fuel.spherical_simp_hamerly_f64),
    'simp_hamerly':      (_fuel.spherical_simp_hamerly_f32,_fuel.spherical_simp_hamerly_f64),
    'simplified_hamerly':(_fuel.spherical_simp_hamerly_f32,_fuel.spherical_simp_hamerly_f64),
}


_SPHERICAL_VARIANTS_SPARSE = {
    'lloyd':              (_fuel.spherical_lloyd_sparse_f32,        _fuel.spherical_lloyd_sparse_f64),
    'elkan':              (_fuel.spherical_elkan_sparse_f32,        _fuel.spherical_elkan_sparse_f64),
    'hamerly':            (_fuel.spherical_hamerly_sparse_f32,      _fuel.spherical_hamerly_sparse_f64),
    'selkan':             (_fuel.spherical_simp_elkan_sparse_f32,   _fuel.spherical_simp_elkan_sparse_f64),
    'simp_elkan':         (_fuel.spherical_simp_elkan_sparse_f32,   _fuel.spherical_simp_elkan_sparse_f64),
    'simplified_elkan':   (_fuel.spherical_simp_elkan_sparse_f32,   _fuel.spherical_simp_elkan_sparse_f64),
    'shamerly':           (_fuel.spherical_simp_hamerly_sparse_f32, _fuel.spherical_simp_hamerly_sparse_f64),
    'simp_hamerly':       (_fuel.spherical_simp_hamerly_sparse_f32, _fuel.spherical_simp_hamerly_sparse_f64),
    'simplified_hamerly': (_fuel.spherical_simp_hamerly_sparse_f32, _fuel.spherical_simp_hamerly_sparse_f64),
}


def spherical_kmeans(data, *, k, variant='simp_elkan', max_iter=300,
                      tol=0, seed=None, init=None):
    """Spherical k-means clustering (cosine distance).

    Accepts either a dense NumPy array or a CSR sparse matrix. The wrapper
    dispatches to the sparse implementation when the provided data has a
    sparse `.data` dtype.

    Parameters
    ----------
    data : ndarray (n, d) or CSR sparse matrix
        Input data matrix.
    k : int
        Number of clusters.
    variant : {'lloyd', 'elkan', 'simp_elkan', 'hamerly', 'simp_hamerly'},
        default 'simp_elkan'
        Algorithm variant.
    max_iter : int, default 300
        Maximum number of iterations.
    tol : float, default 0
        Convergence tolerance. A value of 0 disables early termination and
        requires actual convergence.
    seed : int or None, default None
        Optional RNG seed for reproducibility.
    init : str, ndarray, or None, default None
        Initialization method.

    Returns
    -------
    KMeansResult
        Named result object with `centers`, `labels`, `n_iter`, `inertia`,
        and `inertia_bound`.
    """
    params = _make_kmeans_params(k, max_iter=max_iter, tol=tol,
                                 seed=seed, init=init)
    v = variant.lower()
    if v not in _SPHERICAL_VARIANTS:
        raise ValueError(
            f"unknown spherical_kmeans variant '{variant}'. Valid: {sorted(_SPHERICAL_VARIANTS)}"
        )
    if _f32_sparse(data):
        f32_fn, f64_fn = _SPHERICAL_VARIANTS_SPARSE[v]
        return _build_kmeans_result(f32_fn(data, params))

    f32_fn, f64_fn = _SPHERICAL_VARIANTS[v]
    return _build_kmeans_result(_call(f32_fn, f64_fn, data, params))
