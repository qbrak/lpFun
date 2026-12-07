"""
Evaluation in the Chebyshev basis by fast cosine transforms (FCT), behind `eval` with
``transform="fct"``.

The nodes are the Leja dyadic nodes (`lpfun.basis.nodes.leja_dyadic_nodes`): the first
2^j + 1 of them are the Chebyshev-Lobatto grid of degree 2^j. A polynomial with L Chebyshev
coefficients is evaluated at the first K nodes by one DCT-I: the coefficients are padded
with zeros to the bucket of max(L, K), the smallest 2^j + 1 that is not below it, the
transform gives the values on the whole Chebyshev-Lobatto grid of that size, and the first
K nodes are read from it. Short polynomials, up to `DENSE_MAX` coefficients and nodes, are
multiplied by the leading block of the 1D Vandermonde matrix instead, which is faster.

In m dimensions the directions cannot be evaluated one after another on the index set A
itself, as the triangular LU transforms are: the values of a tube are needed at more nodes
than it has coefficients. So the evaluation recurses over the last direction on pairs of
downward closed sets (K, A), A inside K, both sorted lexicographically with the last
coordinate fastest: the coefficients are given on K, the values are wanted on the grid of
A. At the top K = A is the index set.

* The tubes of K along the last direction are evaluated at the nodes 0, ..., nA - 1, where
  nA is the number of columns of A: column j of A is A_j = {a : (a, j) in A}. This is one
  batch, a single DCT-I along one axis or a single matrix product.
* For every column j the values found so far are the coefficients, on the tubes K_0 of K,
  of a polynomial in one variable less, whose values are wanted on A_j: the pair
  (K_0, A_j), with A_j inside A_0 inside K_0.

A pair in two variables is evaluated at once, by a two-dimensional DCT-I or by two matrix
products. The layout of the recursion depends on the index set only and is computed once,
by `fct_plan`.

The top of the recursion runs in parallel, on the threads of the transforms (pocketfft)
and of numba; everything below runs on one thread. The results do not depend on the
number of threads.
"""

import numpy as np
import numba as nb

# rocket-fft registers numba implementations of scipy.fft: with it imported, the calls of
# scipy.fft inside @njit functions compile to pocketfft
import rocket_fft  # noqa: F401
import scipy.fft as sfft

from lpfun import CACHE, PARALLEL
from lpfun.basis.vander import chebyshev2lagrange_lobatto


def njit(*args, **kwargs):
    kwargs.setdefault("cache", CACHE)
    return nb.njit(*args, **kwargs)


prange = nb.prange


DENSE_MAX = 64  # up to this many coefficients and nodes a matrix product replaces the DCT-I
TILE = 64  # tubes per block of the batched copies and matrix products
PAR_MIN_TUBES = 32  # the top of the recursion runs in parallel from this many tubes on

# columns of the node table of `fct_plan`
_DIM, _NT, _NA, _NAT, _O_TUBE, _O_CSK, _O_A2K, _O_CSA, _O_CHILD = range(9)


# Public functions


@njit
def get_bucket(N: int) -> int:
    """O(log N)

    The smallest 2^j + 1 that is not below N: the size of the Chebyshev-Lobatto grid that
    holds the first N Leja dyadic nodes.
    """
    j = 0
    while (1 << j) + 1 < N:
        j += 1
    return (1 << j) + 1


@njit
def get_lobatto(lidx: np.ndarray, level: int, N: int) -> np.ndarray:
    """O(N)

    Positions of the Leja dyadic nodes in the bucket of N: node i is cos(l_i pi / (M - 1)),
    M = get_bucket(N), l_i the i-th entry of the result. `lidx` holds the positions in the
    grid of degree 2^level, see `lpfun.core.grid.get_leja_dyadic_order`.
    """
    M = get_bucket(N)
    j = 0
    while (1 << j) + 1 < M:
        j += 1
    return lidx[:M] >> (level - j)


def fct_plan(A: np.ndarray, T: np.ndarray, cs_T: np.ndarray, m: int, n: int) -> dict:
    """O(n|A|)

    Layout of the evaluation for the index set `A`, sorted lexicographically with the last
    coordinate fastest, with tube lengths `T` and their running totals `cs_T`.

    Returns a dict, the keyword arguments of `fct_eval`. Its keys:

    m      : number of directions, as given.
    T      : tube lengths, as given.
    cs_T   : their running totals, as given.
    lidx   : positions of the Leja dyadic nodes in the Chebyshev-Lobatto grid of degree
             2^level, for the whole bucket of n + 1.
    level  : that level.
    V      : leading block of the 1D Vandermonde matrix, V[i, k] = T_k(x_i), of
             min(n + 1, DENSE_MAX) rows and columns.
    VT     : its transpose.
    node   : one row per pair (K, A) of the recursion, for m >= 3, the top first: the
             number of variables, the number of tubes of K, the number nA of columns of A,
             the number of tubes of A, and the offsets of the pair in the arrays below.
    RA, RK : per tube of K, its length in A (zero if the tube misses A) and in K.
    csK    : per pair, the running totals of RK.
    a2k    : per tube of A, its rank among the tubes of K.
    csA    : per pair, the running totals of the tube lengths of A.
    child  : per column j < nA of a pair in three or more variables, the row of the pair
             (K_0, A_j).
    """
    from lpfun.core.grid import get_leja_dyadic_order
    from lpfun.basis.nodes import leja_dyadic_level

    m, n = int(m), int(n)
    level = leja_dyadic_level(n + 1)
    lidx = get_leja_dyadic_order(level)
    size = min(n + 1, DENSE_MAX)
    V = chebyshev2lagrange_lobatto(lidx[:size], 1 << level)
    plan = dict(
        m=m,
        T=np.asarray(T, dtype=np.int64),
        cs_T=np.asarray(cs_T, dtype=np.int64),
        lidx=lidx,
        level=level,
        V=V,
        VT=np.ascontiguousarray(V.T),
    )
    ### pairs of the recursion, top first
    keys = ["RA", "RK", "csK", "a2k", "csA", "child"]
    parts = {key: [] for key in keys}
    offset = {key: 0 for key in keys}
    rows = []
    if m >= 3:
        A = np.asarray(A, dtype=np.int64)
        _add_pair(A, A, rows, parts, offset)
    plan["node"] = np.asarray(rows, dtype=np.int64).reshape(-1, 9)
    for key in keys:
        plan[key] = np.concatenate(parts[key] + [np.zeros(0, dtype=np.int64)])
    return plan


def fct_eval(
    coefficients: np.ndarray,
    m: int,
    T: np.ndarray,
    cs_T: np.ndarray,
    lidx: np.ndarray,
    level: int,
    V: np.ndarray,
    VT: np.ndarray,
    node: np.ndarray,
    RA: np.ndarray,
    RK: np.ndarray,
    csK: np.ndarray,
    a2k: np.ndarray,
    csA: np.ndarray,
    child: np.ndarray,
) -> np.ndarray:
    """O(|A| log n) up to the padding of the tubes

    Values on the grid of the polynomial with the given Chebyshev coefficients. The other
    arguments are the layout from `fct_plan`.
    """
    coefficients = np.ascontiguousarray(coefficients, dtype=np.float64)
    threads = nb.get_num_threads()
    if m == 1:
        return eval_tube(coefficients, len(coefficients), lidx, level, V)
    if m == 2:
        return _eval_2d(coefficients, T, cs_T, lidx, level, V, threads)
    values = np.zeros_like(coefficients)
    if node[0, _NT] >= PAR_MIN_TUBES:
        _eval_top(coefficients, values, lidx, level, V, VT, threads, node, RA, RK, csK, a2k, csA, child)
    else:
        _eval_pair(0, coefficients, values, lidx, level, V, VT, threads, node, RA, RK, csK, a2k, csA, child)
    return values


@njit
def eval_tube(c: np.ndarray, K: int, lidx: np.ndarray, level: int, V: np.ndarray) -> np.ndarray:
    """O(M log M), M = get_bucket(max(L, K)), or O(K L) below the size of `V`

    Values at the first K Leja dyadic nodes of the polynomial with the L Chebyshev
    coefficients `c`.
    """
    L = c.shape[0]
    size = max(L, K)
    v = np.zeros(K, dtype=np.float64)
    if size <= V.shape[0]:
        for i in range(K):
            for k in range(L):
                v[i] += V[i, k] * c[k]
        return v
    M = get_bucket(size)
    lob = get_lobatto(lidx, level, size)
    # sum_k c_k cos(k l pi / (M - 1)): the DCT-I counts the inner coefficients twice
    w = np.zeros(M, dtype=np.float64)
    for k in range(L):
        w[k] = c[k] if (k == 0 or k == M - 1) else 0.5 * c[k]
    w = sfft.dct(w, type=1, overwrite_x=True)
    for i in range(K):
        v[i] = w[lob[i]]
    return v


# Private functions


def _tubes(S: np.ndarray):
    """O(m|S|)

    Tubes of the sorted set `S` along its last axis: the set S_0 of their leading
    coordinates, one row per tube, their lengths and the running totals of the lengths.
    """
    heads = S[:, :-1]
    first = np.ones(len(S), dtype=np.bool_)
    first[1:] = np.any(heads[1:] != heads[:-1], axis=1)
    starts = np.flatnonzero(first)
    lengths = np.diff(np.append(starts, len(S)))
    return heads[starts], lengths, np.append(0, np.cumsum(lengths))


def _row_keys(S: np.ndarray) -> np.ndarray:
    """One comparable key per row of the integer array `S`."""
    S = np.ascontiguousarray(S)
    return S.view(np.dtype((np.void, S.dtype.itemsize * S.shape[1]))).ravel()


def _add_pair(K: np.ndarray, A: np.ndarray, rows: list, parts: dict, offset: dict) -> int:
    """Appends the pair (K, A), in two or more variables, and the pairs below it to the
    layout of `fct_plan`; returns the row of the pair."""
    q = len(rows)
    dim = A.shape[1]
    K0, RK, csK = _tubes(K)
    A0, lengths, csA = _tubes(A)
    # rank of every tube of A among the tubes of K
    keys_K, keys_A = _row_keys(K0), _row_keys(A0)
    order = np.argsort(keys_K)
    a2k = order[np.searchsorted(keys_K[order], keys_A)]
    RA = np.zeros(len(K0), dtype=np.int64)
    RA[a2k] = lengths
    nA = int(lengths.max())
    child = np.zeros(nA if dim >= 3 else 0, dtype=np.int64)
    rows.append(
        [dim, len(K0), nA, len(A0), offset["RA"], offset["csK"], offset["a2k"], offset["csA"], offset["child"]]
    )
    for key, part in zip(["RA", "RK", "csK", "a2k", "csA", "child"], [RA, RK, csK, a2k, csA, child]):
        parts[key].append(part)
        offset[key] += len(part)
    # a pair in two variables is evaluated at once: the recursion ends there
    if dim >= 3:
        for j in range(nA):
            child[j] = _add_pair(K0, A0[lengths > j], rows, parts, offset)
    return q


@njit(parallel=PARALLEL)
def _eval_2d(c, T, cs_T, lidx, level, V, threads):
    """Two dimensions, in parallel: the rows (tubes of the last direction) at all column
    nodes, then the columns at the row nodes. Row i has T[i] coefficients, and column j
    keeps the values of the rows with T[i] > j."""
    n_rows = T.shape[0]
    n_cols = T[0]
    dense1 = n_cols <= V.shape[0]  # the rows at the column nodes
    dense2 = n_rows <= V.shape[0]  # the columns at the row nodes
    f = np.zeros_like(c)
    if not dense1 and not dense2:
        # one two-dimensional DCT-I of the padded coefficients; the halving of the inner
        # coefficients of both directions is applied on the way in
        M1 = get_bucket(n_cols)
        M2 = get_bucket(n_rows)
        lob1 = get_lobatto(lidx, level, n_cols)
        lob2 = get_lobatto(lidx, level, n_rows)
        X = np.zeros((M2, M1), dtype=np.float64)
        for i in prange(n_rows):
            si = 1.0 if (i == 0 or i == M2 - 1) else 0.5
            o = cs_T[i]
            for k in range(T[i]):
                X[i, k] = (si if (k == 0 or k == M1 - 1) else 0.5 * si) * c[o + k]
        X = sfft.dct(X, type=1, axis=1, overwrite_x=True, workers=threads)
        X = sfft.dct(X, type=1, axis=0, overwrite_x=True, workers=threads)
        for i in prange(n_rows):
            r = lob2[i]
            o = cs_T[i]
            for j in range(T[i]):
                f[o + j] = X[r, lob1[j]]
        return f
    # Z[i, j]: row i at the column node j
    Z = np.zeros((n_rows, n_cols), dtype=np.float64)
    if dense1:
        VT = np.ascontiguousarray(V[:n_cols, :n_cols].T)
        for i in prange(n_rows):
            o = cs_T[i]
            for k in range(T[i]):
                a = c[o + k]
                for j in range(n_cols):
                    Z[i, j] += a * VT[k, j]
    else:
        M1 = get_bucket(n_cols)
        lob1 = get_lobatto(lidx, level, n_cols)
        X = np.zeros((n_rows, M1), dtype=np.float64)
        for i in prange(n_rows):
            o = cs_T[i]
            for k in range(T[i]):
                X[i, k] = c[o + k] if (k == 0 or k == M1 - 1) else 0.5 * c[o + k]
        X = sfft.dct(X, type=1, axis=1, overwrite_x=True, workers=threads)
        for i in prange(n_rows):
            for j in range(n_cols):
                Z[i, j] = X[i, lob1[j]]
    if dense2:
        # V[:n_rows, :n_rows] @ Z, in blocks of columns
        VR = np.ascontiguousarray(V[:n_rows, :n_rows])
        n_tiles = (n_cols + TILE - 1) // TILE
        for b in prange(n_tiles):
            j0 = b * TILE
            j1 = min(j0 + TILE, n_cols)
            G = np.zeros((n_rows, j1 - j0), dtype=np.float64)
            for i in range(n_rows):
                for k in range(n_rows):
                    a = VR[i, k]
                    for j in range(j0, j1):
                        G[i, j - j0] += a * Z[k, j]
            for i in range(n_rows):
                o = cs_T[i]
                for j in range(j0, min(j1, T[i])):
                    f[o + j] = G[i, j - j0]
    else:
        M2 = get_bucket(n_rows)
        lob2 = get_lobatto(lidx, level, n_rows)
        X = np.zeros((M2, n_cols), dtype=np.float64)
        for i in prange(n_rows):
            s = 1.0 if (i == 0 or i == M2 - 1) else 0.5
            for j in range(n_cols):
                X[i, j] = s * Z[i, j]
        X = sfft.dct(X, type=1, axis=0, overwrite_x=True, workers=threads)
        for i in prange(n_rows):
            o = cs_T[i]
            r = lob2[i]
            for j in range(T[i]):
                f[o + j] = X[r, j]
    return f


@njit(inline="always")
def _batch_size(rk, nt, na):
    """Size of the batch of the tubes of a pair: its longest tube, or the number of nodes
    if that is larger."""
    size = na
    for t in range(nt):
        size = max(size, rk[t])
    return size


@njit(inline="always")
def _multiply_tile(b, C, csk, rk, nt, na, VK, D):
    """Block b of the tubes of a pair at its na nodes by a matrix product:
    D[j, t] = sum_k VK[j, k] C[csk[t] + k]."""
    t0 = b * TILE
    w = min(t0 + TILE, nt) - t0
    kmax = 0
    for tt in range(w):
        kmax = max(kmax, rk[t0 + tt])
    X = np.zeros((kmax, w), dtype=np.float64)
    for tt in range(w):
        o = csk[t0 + tt]
        for k in range(rk[t0 + tt]):
            X[k, tt] = C[o + k]
    for j in range(na):
        for k in range(kmax):
            a = VK[j, k]
            for tt in range(w):
                D[j, t0 + tt] += a * X[k, tt]


@njit(inline="always")
def _copy_tile(b, C, csk, rk, nt, size, M, D):
    """Block b of the tubes of a pair as columns of D, ready for the DCT-I along axis 0:
    D[k, t] = C[csk[t] + k], the inner coefficients halved."""
    t0 = b * TILE
    t1 = min(t0 + TILE, nt)
    for k in range(size):
        s = 1.0 if (k == 0 or k == M - 1) else 0.5
        for t in range(t0, t1):
            if k < rk[t]:
                D[k, t] = s * C[csk[t] + k]


@njit(inline="always")
def _column_size(j, ra, a2k_q, nat):
    """Number of tubes of A longer than j: the size of the column A_j."""
    count = 0
    for s in range(nat):
        if ra[a2k_q[s]] > j:
            count += 1
    return count


@njit(inline="always")
def _scatter_column(j, col, F, ra, a2k_q, csa, nat):
    """Writes the values on the column A_j to their places in F."""
    k = 0
    for s in range(nat):
        if ra[a2k_q[s]] > j:
            F[csa[s] + j] = col[k]
            k += 1


@njit
def _eval_pair2(q, C, F, lidx, level, V, VT, threads, node, RA, RK, csK, a2k, csA):
    """The pair q in two variables, on one thread: C holds the coefficients on K, F
    receives the values on A. As `_eval_2d`: the nt tubes of K at the na column nodes,
    then the columns at the nodes of the tubes of A. The tubes of A are the first tubes of
    K, so tube s of A is node s of every column it meets."""
    nt, na, nat = node[q, _NT], node[q, _NA], node[q, _NAT]
    ra = RA[node[q, _O_TUBE] : node[q, _O_TUBE] + nt]
    rk = RK[node[q, _O_TUBE] : node[q, _O_TUBE] + nt]
    csk = csK[node[q, _O_CSK] : node[q, _O_CSK] + nt + 1]
    a2k_q = a2k[node[q, _O_A2K] : node[q, _O_A2K] + nat]
    csa = csA[node[q, _O_CSA] : node[q, _O_CSA] + nat + 1]
    size1 = _batch_size(rk, nt, na)  # the tubes at the column nodes
    size2 = nt  # a column has nt coefficients and at most nt nodes
    dense1 = size1 <= V.shape[0]
    dense2 = size2 <= V.shape[0]
    if not dense1 and not dense2:
        M1 = get_bucket(size1)
        M2 = get_bucket(size2)
        lob1 = get_lobatto(lidx, level, size1)
        lob2 = get_lobatto(lidx, level, size2)
        X = np.zeros((M2, M1), dtype=np.float64)
        for t in range(nt):
            st = 1.0 if (t == 0 or t == M2 - 1) else 0.5
            o = csk[t]
            for k in range(rk[t]):
                X[t, k] = (st if (k == 0 or k == M1 - 1) else 0.5 * st) * C[o + k]
        X = sfft.dct(X, type=1, axis=1, overwrite_x=True, workers=threads)
        X = sfft.dct(X, type=1, axis=0, overwrite_x=True, workers=threads)
        for s in range(nat):
            r = lob2[s]
            o = csa[s]
            for j in range(ra[a2k_q[s]]):
                F[o + j] = X[r, lob1[j]]
        return
    # Z[t, j]: tube t at the column node j
    Z = np.zeros((nt, na), dtype=np.float64)
    if dense1:
        for t in range(nt):
            o = csk[t]
            for k in range(rk[t]):
                a = C[o + k]
                for j in range(na):
                    Z[t, j] += a * VT[k, j]
    else:
        M1 = get_bucket(size1)
        lob1 = get_lobatto(lidx, level, size1)
        X = np.zeros((nt, M1), dtype=np.float64)
        for t in range(nt):
            o = csk[t]
            for k in range(rk[t]):
                X[t, k] = C[o + k] if (k == 0 or k == M1 - 1) else 0.5 * C[o + k]
        X = sfft.dct(X, type=1, axis=1, overwrite_x=True, workers=threads)
        for t in range(nt):
            for j in range(na):
                Z[t, j] = X[t, lob1[j]]
    if dense2:
        g = np.empty(na, dtype=np.float64)
        for s in range(nat):
            length = ra[a2k_q[s]]
            g[:length] = 0.0
            for t in range(nt):
                a = V[s, t]
                for j in range(length):
                    g[j] += a * Z[t, j]
            o = csa[s]
            for j in range(length):
                F[o + j] = g[j]
    else:
        M2 = get_bucket(size2)
        lob2 = get_lobatto(lidx, level, size2)
        X = np.zeros((M2, na), dtype=np.float64)
        for t in range(nt):
            st = 1.0 if (t == 0 or t == M2 - 1) else 0.5
            for j in range(na):
                X[t, j] = st * Z[t, j]
        X = sfft.dct(X, type=1, axis=0, overwrite_x=True, workers=threads)
        for s in range(nat):
            r = lob2[s]
            o = csa[s]
            for j in range(ra[a2k_q[s]]):
                F[o + j] = X[r, j]


@njit
def _eval_pair(q, C, F, lidx, level, V, VT, threads, node, RA, RK, csK, a2k, csA, child):
    """The pair q, on one thread: C holds the coefficients on K, F receives the values on
    A. In three or more variables the tubes of K are evaluated at the na column nodes in
    one batch, and every column is the pair child[j], with row j of the batch as its
    coefficients."""
    if node[q, _DIM] == 2:
        _eval_pair2(q, C, F, lidx, level, V, VT, threads, node, RA, RK, csK, a2k, csA)
        return
    nt, na, nat = node[q, _NT], node[q, _NA], node[q, _NAT]
    ra = RA[node[q, _O_TUBE] : node[q, _O_TUBE] + nt]
    rk = RK[node[q, _O_TUBE] : node[q, _O_TUBE] + nt]
    csk = csK[node[q, _O_CSK] : node[q, _O_CSK] + nt + 1]
    a2k_q = a2k[node[q, _O_A2K] : node[q, _O_A2K] + nat]
    csa = csA[node[q, _O_CSA] : node[q, _O_CSA] + nat + 1]
    ch = child[node[q, _O_CHILD] : node[q, _O_CHILD] + na]
    size = _batch_size(rk, nt, na)
    n_tiles = (nt + TILE - 1) // TILE
    if size <= V.shape[0]:
        VK = V[:na, :size]
        D = np.zeros((na, nt), dtype=np.float64)
        for b in range(n_tiles):
            _multiply_tile(b, C, csk, rk, nt, na, VK, D)
        rows = np.arange(na)
    else:
        # the values stay in the order of the transform: column j is the row lob[j]
        M = get_bucket(size)
        D = np.zeros((M, nt), dtype=np.float64)
        for b in range(n_tiles):
            _copy_tile(b, C, csk, rk, nt, size, M, D)
        D = sfft.dct(D, type=1, axis=0, overwrite_x=True, workers=threads)
        rows = get_lobatto(lidx, level, size)
    for j in range(na):
        col = np.empty(_column_size(j, ra, a2k_q, nat), dtype=np.float64)
        _eval_pair(ch[j], D[rows[j]], col, lidx, level, V, VT, threads, node, RA, RK, csK, a2k, csA, child)
        _scatter_column(j, col, F, ra, a2k_q, csa, nat)


@njit(parallel=PARALLEL)
def _eval_top(C, F, lidx, level, V, VT, threads, node, RA, RK, csK, a2k, csA, child):
    """The top pair, in three or more variables, in parallel: `_eval_pair` with the batch
    spread over the threads, and then the columns, each on one thread."""
    nt, na, nat = node[0, _NT], node[0, _NA], node[0, _NAT]
    ra = RA[:nt]
    rk = RK[:nt]
    csk = csK[: nt + 1]
    a2k_q = a2k[:nat]
    csa = csA[: nat + 1]
    ch = child[:na]
    size = _batch_size(rk, nt, na)
    n_tiles = (nt + TILE - 1) // TILE
    if size <= V.shape[0]:
        VK = np.ascontiguousarray(V[:na, :size])
        D = np.zeros((na, nt), dtype=np.float64)
        for b in prange(n_tiles):
            _multiply_tile(b, C, csk, rk, nt, na, VK, D)
        rows = np.arange(na)
    else:
        M = get_bucket(size)
        D = np.zeros((M, nt), dtype=np.float64)
        for b in prange(n_tiles):
            _copy_tile(b, C, csk, rk, nt, size, M, D)
        D = sfft.dct(D, type=1, axis=0, overwrite_x=True, workers=threads)
        rows = get_lobatto(lidx, level, size)
    # The columns shrink with j, so consecutive columns on one thread would load the first
    # thread most. The prange gives every thread one run of `per_thread` iterations;
    # iteration i of run r takes column i * threads + r.
    per_thread = (na + threads - 1) // threads
    for it in prange(per_thread * threads):
        j = (it % per_thread) * threads + it // per_thread
        if j < na:
            col = np.empty(_column_size(j, ra, a2k_q, nat), dtype=np.float64)
            _eval_pair(ch[j], D[rows[j]], col, lidx, level, V, VT, 1, node, RA, RK, csK, a2k, csA, child)
            _scatter_column(j, col, F, ra, a2k_q, csa, nat)
