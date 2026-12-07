"""
Interpolation in the Chebyshev basis by fast cosine transforms (FCT), behind `interp` with
``transform="fct_interp"``. The counterpart of the evaluation in `lpfun.core.fct`, with the
same nodes, buckets and pairs of sets (K, A).

One variable (`crop_solve`). The values f at the first N Leja dyadic nodes are given, the
coefficients c of the interpolating polynomial p of degree below N are wanted. The N nodes
are the seen nodes of the bucket of N, a Chebyshev-Lobatto grid of M = get_bucket(N)
nodes; the other M - N nodes are unseen. With Omega the nodal polynomial of the unseen
nodes, p * Omega has degree below M and vanishes at the unseen nodes, so one transform of
the values f * Omega at the seen nodes and zeros at the unseen ones gives its coefficients.
At an unseen node u the product rule gives p(u) = (p * Omega)'(u) / Omega'(u), so the
derivative of p * Omega, by a second transform, gives the values of p at the unseen nodes,
and a third transform of the values of p at all M nodes gives c. One step of iterative
refinement follows. Up to `lpfun.core.fct.DENSE_MAX` nodes the inverse of the leading
block of the 1D Vandermonde matrix is applied instead.

Several variables. The directions cannot be solved one after another on an index set that
is not a full tensor: column j of the last direction also sees the tubes that end before
j, through their values at the node j. So the sweep over the columns j = 0, 1, ... of a
pair (K, A), coefficients known on K outside A and wanted on A, values given on A, goes:

1. the tubes whose part in A ends at column j have their values at the nodes 0, ..., j - 1
   from the columns solved so far: subtract the part of the tube outside A, solve it
   (`crop_solve`), and evaluate the whole tube at the later nodes;
2. column j is the pair (K_0, A_j) in one variable less: its values are column j of the
   given values, its coefficients on K_0 outside A_j are the values at node j of the tubes
   that have ended. Solving it gives the values at node j of the tubes that go on.

Only the tubes that end at the same column are independent, so only they run in parallel.
"""

import numpy as np
import numba as nb

from lpfun import CACHE, PARALLEL
from lpfun.core.fct import get_bucket, get_lobatto, eval_tube, sfft, _tubes, _row_keys


def njit(*args, **kwargs):
    kwargs.setdefault("cache", CACHE)
    return nb.njit(*args, **kwargs)


prange = nb.prange


PAR_MIN_TUBES = 32  # the tubes ending at one column run in parallel from this many on


# Public functions


@njit
def get_omega(nodes: np.ndarray, N_max: int):
    """O(N_max^2)

    Nodal polynomial of the unseen nodes for every N = 1, ..., N_max. For N in the bucket M
    with the seen nodes nodes[:N] and the unseen nodes U = nodes[N:M],

        Omega(x) = prod_{u in U} 2 (x - u).

    Returns (omega, offsets). The row of N is omega[offsets[N] : offsets[N + 1]], of length
    M: its first N entries are Omega at the seen nodes, the others Omega' at the unseen
    nodes. `nodes` holds the Leja dyadic nodes of the whole bucket of N_max.

    Going from N to N - 1 makes the node u = nodes[N - 1] unseen, so Omega gains the factor
    2 (x - u): its values at the seen nodes and its derivative at the unseen nodes are
    multiplied by 2 (x - u), and the derivative at u itself is twice the former value.
    """
    M_top = get_bucket(N_max)
    if nodes.shape[0] < M_top:
        raise ValueError("Not enough nodes for the requested sizes.")
    offsets = np.zeros(N_max + 2, dtype=np.int64)
    for N in range(1, N_max + 1):
        offsets[N + 1] = offsets[N] + get_bucket(N)
    omega = np.empty(offsets[N_max + 1], dtype=np.float64)
    j = 0
    while (1 << j) + 1 <= M_top:
        M = (1 << j) + 1
        N_lo = ((1 << (j - 1)) + 2) if j > 0 else 1
        row = np.ones(M, dtype=np.float64)
        if M <= N_max:
            omega[offsets[M] : offsets[M + 1]] = row
        for N in range(M, N_lo, -1):
            u = nodes[N - 1]
            for i in range(M):
                if i != N - 1:
                    row[i] *= 2.0 * (nodes[i] - u)
            row[N - 1] *= 2.0
            if N - 1 <= N_max:
                omega[offsets[N - 1] : offsets[N]] = row
        j += 1
    return omega, offsets


def fct_interp_plan(A: np.ndarray, T: np.ndarray, cs_T: np.ndarray, m: int, n: int, fct_plan: dict) -> dict:
    """O(n|A|)

    Layout of the interpolation for the index set `A`, on top of the layout `fct_plan` of
    the evaluation (`lpfun.core.fct.fct_plan`), from which it takes T, cs_T, lidx, level
    and V.

    Returns a dict, the keyword arguments of `fct_interp`. Its further keys:

    omega, offsets : nodal polynomials of the unseen nodes, see `get_omega`.
    W, W_off       : W[W_off[N] : W_off[N + 1]] is the inverse of V[:N, :N], row by row.
    node           : one row per pair (K, A) of the recursion, down to one variable, the
                     top first: the number of variables, of tubes of K, of columns of A
                     and of tubes of A, the offsets of the pair in the arrays below, and
                     for a pair in one variable the lengths of A and of K.
    RA, RK, csK, a2k, csA : as in `lpfun.core.fct.fct_plan`.
    finish, fo     : the tubes of K ordered by their length in A; those of length j are
                     finish[fo[j] : fo[j + 1]].
    child          : per column j of a pair in two or more variables, the row of the pair
                     (K_0, A_j).
    """
    from lpfun.basis.nodes import leja_dyadic_nodes

    m, n = int(m), int(n)
    plan = {key: fct_plan[key] for key in ("m", "T", "cs_T", "lidx", "level", "V")}
    plan["omega"], plan["offsets"] = get_omega(leja_dyadic_nodes(get_bucket(n + 1)), n + 1)
    V = plan["V"]
    size = V.shape[0]
    W_off = np.zeros(size + 2, dtype=np.int64)
    for N in range(size + 1):
        W_off[N + 1] = W_off[N] + N * N
    W = np.empty(W_off[-1], dtype=np.float64)
    for N in range(1, size + 1):
        W[W_off[N] : W_off[N + 1]] = np.linalg.inv(V[:N, :N]).ravel()
    plan["W"], plan["W_off"] = W, W_off
    ### pairs of the recursion, top first
    keys = ["RA", "RK", "csK", "a2k", "csA", "finish", "fo", "child"]
    parts = {key: [] for key in keys}
    offset = {key: 0 for key in keys}
    rows = []
    if m >= 3:
        A = np.asarray(A, dtype=np.int64)
        _add_pair(A, A, rows, parts, offset)
    plan["node"] = np.asarray(rows, dtype=np.int64).reshape(-1, 12)
    for key in keys:
        plan[key] = np.concatenate(parts[key] + [np.zeros(0, dtype=np.int64)])
    return plan


def fct_interp(
    values: np.ndarray,
    m: int,
    T: np.ndarray,
    cs_T: np.ndarray,
    lidx: np.ndarray,
    level: int,
    V: np.ndarray,
    omega: np.ndarray,
    offsets: np.ndarray,
    W: np.ndarray,
    W_off: np.ndarray,
    node: np.ndarray,
    RA: np.ndarray,
    RK: np.ndarray,
    csK: np.ndarray,
    a2k: np.ndarray,
    csA: np.ndarray,
    finish: np.ndarray,
    fo: np.ndarray,
    child: np.ndarray,
) -> np.ndarray:
    """O(|A| log n) up to the padding of the tubes

    Chebyshev coefficients of the interpolant of the given values on the grid. The other
    arguments are the layout from `fct_interp_plan`.
    """
    values = np.ascontiguousarray(values, dtype=np.float64)
    if m == 1:
        return crop_solve(values, lidx, level, omega, offsets, W, W_off, V)
    _start_threads()
    par_min = int(PAR_MIN_TUBES)
    if m == 2:
        return _interp_2d(values, T, cs_T, lidx, level, omega, offsets, W, W_off, V, par_min)
    coefficients = np.zeros_like(values)
    _interp_pair(
        0, values, coefficients, lidx, level, omega, offsets, W, W_off, V, par_min,
        node, RA, RK, csK, a2k, csA, finish, fo, child,
    )
    return coefficients


@njit
def crop_solve(f, lidx, level, omega, offsets, W, W_off, V):
    """O(M log M), M = get_bucket(N), or O(N^2) below the size of `V`

    Chebyshev coefficients of the polynomial of degree below N with the values `f` at the
    first N Leja dyadic nodes, see the module docstring; with one step of iterative
    refinement.
    """
    N = f.shape[0]
    if N <= V.shape[0]:
        o = W_off[N]
        return np.dot(W[o : o + N * N].reshape(N, N), f)
    M = get_bucket(N)
    lob = get_lobatto(lidx, level, N)
    if M == N:
        return _coefficients(f, lob)
    om_seen = omega[offsets[N] : offsets[N] + N]
    om_unseen = omega[offsets[N] + N : offsets[N + 1]]
    c = _crop_solve_once(f, N, M, lob, om_seen, om_unseen)
    w = np.zeros(M, dtype=np.float64)
    w[:N] = c[:N]
    r = _values(w, lob)
    for i in range(N):
        r[i] = f[i] - r[i]
    d = _crop_solve_once(r[:N], N, M, lob, om_seen, om_unseen)
    for i in range(N):
        c[i] += d[i]
    return c[:N]


# Private functions


def _start_threads():
    """Starts the threads of numba. A compiled function with ``parallel=True`` starts them
    when it is called from Python, but not when it is called from a function loaded from
    the cache, as `_finish_tubes` is."""
    if PARALLEL:
        from numba.np.ufunc.parallel import _launch_threads

        _launch_threads()


@njit
def _chebyshev_derivative(a):
    """O(n)

    Coefficients b of the derivative of sum_k a_k T_k, of the same length:
    b_{k-1} = b_{k+1} + 2 k a_k for k = n, ..., 1, and b_0 halved.
    """
    n = a.shape[0] - 1
    b = np.zeros(n + 1, dtype=np.float64)
    if n < 1:
        return b
    b[n - 1] = 2 * n * a[n]
    for k in range(n - 1, 0, -1):
        b[k - 1] = b[k + 1] + 2 * k * a[k]
    b[0] *= 0.5
    return b


@njit
def _values(w, lob):
    """Values at the M bucket nodes of the polynomial with the M coefficients `w`, which
    are overwritten."""
    M = w.shape[0]
    for k in range(1, M - 1):
        w[k] *= 0.5
    w = sfft.dct(w, type=1, overwrite_x=True)
    v = np.empty(M, dtype=np.float64)
    for i in range(M):
        v[i] = w[lob[i]]
    return v


@njit
def _coefficients(f, lob):
    """Coefficients of the polynomial with the values `f` at the M bucket nodes; the
    inverse of `_values`."""
    M = f.shape[0]
    v = np.empty(M, dtype=np.float64)
    for i in range(M):
        v[lob[i]] = f[i]
    a = sfft.idct(v, type=1, overwrite_x=True)
    for k in range(1, M - 1):
        a[k] *= 2.0
    return a


@njit
def _crop_solve_once(f, N, M, lob, om_seen, om_unseen):
    """The three transforms of `crop_solve`: all M coefficients, the last M - N of them
    zero up to rounding."""
    h = np.zeros(M, dtype=np.float64)
    for i in range(N):
        h[i] = f[i] * om_seen[i]
    a = _coefficients(h, lob)  # of p * Omega
    d = _values(_chebyshev_derivative(a), lob)  # its derivative at the bucket nodes
    for i in range(N):
        h[i] = f[i]
    for u in range(M - N):
        h[N + u] = d[N + u] / om_unseen[u]  # p at the unseen nodes
    return _coefficients(h, lob)


def _add_pair(K: np.ndarray, A: np.ndarray, rows: list, parts: dict, offset: dict) -> int:
    """Appends the pair (K, A) and the pairs below it to the layout of `fct_interp_plan`;
    returns the row of the pair."""
    q = len(rows)
    dim = A.shape[1]
    if dim == 1:
        rows.append([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, len(A), len(K)])
        return q
    K0, RK, csK = _tubes(K)
    A0, lengths, csA = _tubes(A)
    keys_K, keys_A = _row_keys(K0), _row_keys(A0)
    order = np.argsort(keys_K)
    a2k = order[np.searchsorted(keys_K[order], keys_A)]
    RA = np.zeros(len(K0), dtype=np.int64)
    RA[a2k] = lengths
    nA = int(lengths.max())
    finish = np.argsort(RA, kind="stable")
    fo = np.searchsorted(RA[finish], np.arange(nA + 2))
    child = np.zeros(nA, dtype=np.int64)
    rows.append(
        [dim, len(K0), nA, len(A0), offset["RA"], offset["csK"], offset["a2k"], offset["csA"],
         offset["fo"], offset["child"], 0, 0]
    )
    names = ["RA", "RK", "csK", "a2k", "csA", "finish", "fo", "child"]
    for key, part in zip(names, [RA, RK, csK, a2k, csA, finish, fo, child]):
        parts[key].append(part)
        offset[key] += len(part)
    for j in range(nA):
        child[j] = _add_pair(K0, A0[lengths > j], rows, parts, offset)
    return q


@njit(inline="always")
def _finish_row(i, j, n_cols, c, E, cs_T, lidx, level, omega, offsets, W, W_off, V):
    """Two dimensions: row i ends at column j. Solve it from its values E[:j, i] at the
    column nodes, and evaluate it at the later ones."""
    rhs = np.empty(j, dtype=np.float64)
    for jj in range(j):
        rhs[jj] = E[jj, i]
    c_i = crop_solve(rhs, lidx, level, omega, offsets, W, W_off, V)
    c[cs_T[i] : cs_T[i + 1]] = c_i
    if j < n_cols:
        vals = eval_tube(c_i, n_cols, lidx, level, V)
        for jj in range(j, n_cols):
            E[jj, i] = vals[jj]


@njit(parallel=PARALLEL)
def _finish_rows(lo, hi, j, n_cols, c, E, cs_T, lidx, level, omega, offsets, W, W_off, V):
    for i in prange(lo, hi):
        _finish_row(i, j, n_cols, c, E, cs_T, lidx, level, omega, offsets, W, W_off, V)


@njit
def _interp_2d(f, T, cs_T, lidx, level, omega, offsets, W, W_off, V, par_min):
    """Two dimensions. E[j, i] is the value of row i at the column node j."""
    n_rows = T.shape[0]
    n_cols = T[0]
    L = np.zeros(n_cols, dtype=np.int64)  # L[j]: number of rows with T[i] > j, the first ones
    for i in range(n_rows):
        for j in range(T[i]):
            L[j] += 1
    c = np.zeros_like(f)
    E = np.zeros((n_cols, n_rows), dtype=np.float64)
    for j in range(n_cols + 1):
        # the rows ending at column j
        lo = L[j] if j < n_cols else 0
        hi = L[j - 1] if j > 0 else 0
        if hi - lo >= par_min:
            _finish_rows(lo, hi, j, n_cols, c, E, cs_T, lidx, level, omega, offsets, W, W_off, V)
        else:
            for i in range(lo, hi):
                _finish_row(i, j, n_cols, c, E, cs_T, lidx, level, omega, offsets, W, W_off, V)
        if j == n_cols:
            break
        # column j: its values, minus the rows that have ended
        L_j = L[j]
        rhs = np.empty(L_j, dtype=np.float64)
        for i in range(L_j):
            rhs[i] = f[cs_T[i] + j]
        if L_j < n_rows:
            tail = np.zeros(n_rows, dtype=np.float64)
            tail[L_j:] = E[j, L_j:]
            rhs -= eval_tube(tail, L_j, lidx, level, V)
        E[j, :L_j] = crop_solve(rhs, lidx, level, omega, offsets, W, W_off, V)
    return c


@njit(inline="always")
def _finish_tube(t, j, na, csk, rk, C, D, lidx, level, omega, offsets, W, W_off, V):
    """Tube t of K, whose part in A ends at column j: solve that part from its values
    D[:j, t], minus the known part of the tube, and evaluate the tube at the later nodes."""
    lo, hi = csk[t], csk[t] + rk[t]
    if j > 0:
        rhs = np.empty(j, dtype=np.float64)
        for jj in range(j):
            rhs[jj] = D[jj, t]
        if rk[t] > j:
            tail = np.zeros(rk[t], dtype=np.float64)
            tail[j:] = C[lo + j : hi]
            rhs -= eval_tube(tail, j, lidx, level, V)
        C[lo : lo + j] = crop_solve(rhs, lidx, level, omega, offsets, W, W_off, V)
    if j < na:
        vals = eval_tube(C[lo:hi], na, lidx, level, V)
        for jj in range(j, na):
            D[jj, t] = vals[jj]


@njit(parallel=PARALLEL)
def _finish_tubes(i0, i1, j, na, fin, csk, rk, C, D, lidx, level, omega, offsets, W, W_off, V):
    for idx in prange(i0, i1):
        _finish_tube(fin[idx], j, na, csk, rk, C, D, lidx, level, omega, offsets, W, W_off, V)


@njit
def _interp_pair(
    q, F, C, lidx, level, omega, offsets, W, W_off, V, par_min,
    node, RA, RK, csK, a2k, csA, finish, fo, child,
):
    """The pair q: F holds the values on A; C, known on K outside A, receives the
    coefficients on A."""
    if node[q, 0] == 1:
        la, lk = node[q, 10], node[q, 11]
        rhs = F[:la].copy()
        if lk > la:
            tail = np.zeros(lk, dtype=np.float64)
            tail[la:] = C[la:lk]
            rhs -= eval_tube(tail, la, lidx, level, V)
        C[:la] = crop_solve(rhs, lidx, level, omega, offsets, W, W_off, V)
        return
    nt, na, nat = node[q, 1], node[q, 2], node[q, 3]
    ra = RA[node[q, 4] : node[q, 4] + nt]
    rk = RK[node[q, 4] : node[q, 4] + nt]
    fin = finish[node[q, 4] : node[q, 4] + nt]
    csk = csK[node[q, 5] : node[q, 5] + nt + 1]
    a2k_q = a2k[node[q, 6] : node[q, 6] + nat]
    csa = csA[node[q, 7] : node[q, 7] + nat + 1]
    fo_q = fo[node[q, 8] : node[q, 8] + na + 2]
    ch = child[node[q, 9] : node[q, 9] + na]
    D = np.zeros((na, nt), dtype=np.float64)  # D[j, t]: tube t at the column node j
    for j in range(na + 1):
        i0, i1 = fo_q[j], fo_q[j + 1]  # the tubes whose part in A ends at column j
        if i1 - i0 >= par_min:
            _finish_tubes(i0, i1, j, na, fin, csk, rk, C, D, lidx, level, omega, offsets, W, W_off, V)
        else:
            for idx in range(i0, i1):
                _finish_tube(fin[idx], j, na, csk, rk, C, D, lidx, level, omega, offsets, W, W_off, V)
        if j == na:
            break
        # column j of the values
        count = 0
        for s in range(nat):
            if ra[a2k_q[s]] > j:
                count += 1
        col = np.empty(count, dtype=np.float64)
        k = 0
        for s in range(nat):
            if ra[a2k_q[s]] > j:
                col[k] = F[csa[s] + j]
                k += 1
        _interp_pair(
            ch[j], col, D[j], lidx, level, omega, offsets, W, W_off, V, par_min,
            node, RA, RK, csK, a2k, csA, finish, fo, child,
        )
