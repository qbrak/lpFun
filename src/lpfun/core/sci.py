"""
Slice-correction interpolation (SCI), behind `interp` with ``interpolation="sci"``.

The coefficients are found in the chosen basis itself, for every basis and every choice of
nodes, from the 1D Vandermonde matrix V alone, without the triangular factors of the univariate
DDS transforms.

Terms, for an index set in k variables. A fibre is the set of the indices with the same
first k - 1 coordinates (a tube of the last direction in the other modules). Slice j holds
the fibres longer than j, the active ones; the others are completed, and the active fibres
of length j + 1 terminate at slice j. A prefix solve takes the values at the first L nodes
to L coefficients, by the inverse of V[:L, :L]. A tree node is a node of the tree of the
index set; a node alone is an interpolation node.

The slices j = 0, 1, ... are worked off in turn (`_interp`, in two variables `_interp_2d`):

1. the correction: the completed fibres are evaluated at the node j of the last coordinate
   and their part is subtracted from the values on the slice (`_correct`);
2. what is left is interpolated in k - 1 variables, which gives the value of every active
   fibre at the node j;
3. a prefix solve gives the coefficients of the terminating fibres.

The plan keeps the tree of the index set and the inverses of V[:L, :L] for the lengths L
of the prefix solves; the long lengths are solved with the triangular factors of V, without
pivoting, and one step of iterative refinement instead (`_prefix_solve`). In three and more
variables the completed fibres are evaluated for a window of slices at once (`WINDOW`).

With the package rocket-fft installed (it lets compiled code call `scipy.fft`), for the
Chebyshev basis on the default nodes (`level` given to the plan), the long prefix solves
and evaluations are done by cosine transforms (`_prefix_solve_fct`, `_evaluate_fct`): the
first N nodes lie in a Chebyshev-Lobatto grid of M = 2^j + 1 points, they are its seen
nodes and the other M - N its unseen ones. In two variables this holds from `FCT_MIN`
nodes in a direction on (`_interp_2d_fct`), in three and more from `FCT_MIN_MD`.

Not checked: the index set is downward closed and has no index twice, V has a row and a
column for every node, and the nodes are ordered so that every leading block of V is well
conditioned (a Leja order).
"""

import numpy as np
import numba as nb
import scipy.fft
from typing import Optional, Tuple
from lpfun import CACHE
from lpfun.core.grid import get_leja_dyadic_order

try:
    # rocket-fft registers numba implementations of scipy.fft: with it imported, the calls
    # of scipy.fft inside @njit functions compile
    import rocket_fft  # noqa: F401

    ROCKET_FFT = True
except ImportError:
    ROCKET_FFT = False


def njit(*args, **kwargs):
    kwargs.setdefault("cache", CACHE)
    return nb.njit(*args, **kwargs)


# The kernels with sums in their loops are compiled with fastmath=True, which lets the
# compiler vectorise the sums; the results then depend on the order it chooses, to rounding.

# Thresholds and sizes. BLAS_MIN, BLAS_BLOCK, CHUNK and TAILS are compiled into the kernels:
# changing them at run time has no effect (and CHUNK must not be changed, `_work` reads it
# too). The others are read at every call.
BLAS_MIN = 48  # two variables: a matrix-vector product goes to BLAS from this size on
FCT_MIN = 128  # two variables: a prefix solve of this many values or more is done by transforms
# an evaluation is done by a transform above FCT_COST * M multiply-adds, M the size of its grid
FCT_COST = 60.0
FCT_MIN_MD = 512  # FCT_MIN in three and more variables
SOLVE_MIN = 128  # up to two variables: the lengths from here on are solved with the factors
SOLVE_MIN_MD = 512  # SOLVE_MIN in three and more variables
# a product of a correction, a solve or an evaluation goes to BLAS from this many multiply-adds
BLAS_BLOCK = 4_096
CHUNK = 8_192  # fibres are solved and evaluated in blocks of about this many values
WINDOW = 16  # the completed fibres are evaluated for at most this many slices at once
WINDOW_SHARE = 0.25  # numbers per index of the set that the table of a window may hold
TAILS = 4.0  # a correction sweeps on tails if its box has over TAILS nodes per active fibre


# Public functions


def sci_plan(A: np.ndarray, V: np.ndarray, level: Optional[int] = None) -> dict:
    """O(m^2 |A| log|A|) and about 8/3 n^4 flops for the inverses

    Layout of the interpolation for the downward closed index set `A` in m variables, one
    index per row in any order, with the 1D Vandermonde matrix `V`. `level` is given for
    the Chebyshev basis on the default nodes (`lpfun.basis.nodes.leja_dyadic_level`) and
    allows cosine transforms, see the module docstring.

    The plan inverts V[:L, :L] for the lengths L of the lines of `A` in every direction,
    which are the lengths of all the prefix solves (`_line_lengths`), and improves every
    inverse by a Newton-Schulz step. The flop count holds if every length L = 1, ..., n
    occurs, n the largest index plus 1.

    Returns a dict, the keyword arguments of `sci_interp`:

    V     : the matrix, as given.
    VT    : its transpose (empty below three variables, where it is not read).
    W_flat, W_off : the inverse of V[:L, :L] at W_flat[W_off[L] : W_off[L] + L^2], for
            every length L of a line of A that is inverted; W_off[L] = -1 for the others.
    F     : the factors of V for the lengths that are not inverted, see `_factors` (empty
            if there are none).
    order : the permutation that sorts the rows of A lexicographically, or None if they
            are sorted.
    tree  : the tree of A, see `_tree`.
    fct   : None without cosine transforms, else their arguments: the order and the level
            of the nodes, the rows of `_omega` for the lengths solved by transforms, and
            the thresholds `FCT_MIN` (or `FCT_MIN_MD`) and `FCT_COST`. These lengths are
            not inverted, and no length is solved with the factors of V.
    """
    A = np.asarray(A, dtype=np.int64)
    V = np.ascontiguousarray(V, dtype=np.float64)
    order = np.lexsort(A.T[::-1])
    B = A[order]
    m = B.shape[1]
    lengths = sorted(_line_lengths(B))
    fct = None
    fct_min = FCT_MIN if m == 2 else FCT_MIN_MD
    if ROCKET_FFT and level is not None and m >= 2 and V.shape[0] >= fct_min:
        lidx = get_leja_dyadic_order(level)
        nodes = np.cos(lidx[: _grid_size(V.shape[0])] * np.pi / 2**level)
        omega, offsets = _omega(nodes, V.shape[0])
        omega, offsets = _keep_omega(omega, offsets, [L for L in lengths if L >= fct_min])
        fct = (lidx, int(level), omega, offsets, int(fct_min), float(FCT_COST))
        lengths = [L for L in lengths if L < fct_min]
    # the inverses of all lengths take about n^3 / 3 numbers: the long lengths are solved
    # with the factors of V instead, unless their inverses fit in one number per index of A;
    # with cosine transforms every length below their threshold is inverted
    solve_min = SOLVE_MIN if m <= 2 else SOLVE_MIN_MD
    W_off = np.full(V.shape[0] + 1, -1, dtype=np.int64)
    factored = []
    total = 0
    for L in lengths:
        if fct is not None or L < solve_min or total + L * L <= len(B):
            W_off[L] = total
            total += L * L
        else:
            factored.append(L)
    if factored:
        F = _factors(V[: max(factored), : max(factored)])
    else:
        F = np.zeros((0, 0))
    W_flat = np.empty(total)
    for L in np.flatnonzero(W_off >= 0):
        # the computed inverse, improved by a Newton-Schulz step: its own rounding error
        # would be most of the error of the interpolation
        block = V[:L, :L]
        inverse = np.linalg.inv(block)
        inverse += inverse @ _split_residual(block, inverse)
        W_flat[W_off[L] : W_off[L] + L * L] = inverse.ravel()
    if np.array_equal(order, np.arange(len(A))):
        order = None
    if m >= 3:
        VT = np.ascontiguousarray(V.T)
    else:
        VT = np.zeros((0, 0))  # only the corrections in three and more variables read it
    return {
        "V": V,
        "VT": VT,
        "W_flat": W_flat,
        "W_off": W_off,
        "F": F,
        "order": order,
        "tree": _tree(B),
        "fct": fct,
    }


def sci_interp(
    values: np.ndarray,
    V: np.ndarray,
    VT: np.ndarray,
    W_flat: np.ndarray,
    W_off: np.ndarray,
    F: np.ndarray,
    order: Optional[np.ndarray],
    tree: Tuple[np.ndarray, np.ndarray],
    fct: Optional[tuple],
) -> np.ndarray:
    """O(m n |A|), and O(n) per number of the boxes of the corrections

    Coefficients of the interpolant of the given values on the grid. The other arguments
    are the layout from `sci_plan`.
    """
    values = np.ascontiguousarray(values, dtype=np.float64)
    # the compiled code works in place, on a copy: the values given stay as they are
    result = values[order] if order is not None else values.copy()
    cnt, off = tree
    k = len(off) - 1
    n = V.shape[0]
    if k == 1:
        # one variable: one prefix solve
        L = len(result)
        if W_off[L] >= 0:
            result = W_flat[W_off[L] : W_off[L] + L * L].reshape(L, L) @ result
        else:
            _prefix_solve(F, V, result, np.empty(L))
    else:
        n_fibres = int(off[k] - off[k - 1])
        window = max(1, min(WINDOW, round(WINDOW_SHARE * len(result) / n_fibres)))
        iw, fw, bw, buf = _work(off, n, window)
        boxes = np.empty(0)  # of the corrections: allocated when the first one needs them
        mats = (V, VT, W_flat, W_off, F)
        _interp(k, cnt, off, result, off, iw, fw, bw, 0, 0, 0, buf, boxes, mats, fct, window)
    if order is None:
        return result
    coefficients = np.empty_like(result)
    coefficients[order] = result
    return coefficients


# Private functions: the prefix solves


def _split(M: np.ndarray, scale: np.ndarray, bits: int) -> Tuple[np.ndarray, np.ndarray]:
    """O(size of M)

    M = high + low, high rounded to a multiple of 2^(e - bits), 2^e the power of two
    of `scale` or the next above (per row or per column of M, by broadcasting).
    """
    sigma = 0.75 * 2.0 ** (np.ceil(np.log2(scale)) + 53 - bits)
    high = (M + sigma) - sigma
    return high, M - high


def _split_residual(V: np.ndarray, X: np.ndarray) -> np.ndarray:
    """O(L^3)

    I - V X for square V and X of size L, to about the last bit of I - V X itself. The
    rows of V and the columns of X are split in a high part of `bits` bits and the rest:
    the products of the high parts and their sums are then exact (at most 53 bits), I
    minus their sum too, and the rounding errors of the products with the rest are about
    2^-bits times smaller than those of V X in double.
    """
    L = len(V)
    bits = (52 - int(np.ceil(np.log2(L)))) // 2
    Vh, Vl = _split(V, np.abs(V).max(axis=1, keepdims=True), bits)
    Xh, Xl = _split(X, np.abs(X).max(axis=0, keepdims=True), bits)
    return (np.eye(L) - Vh @ Xh) - (Vh @ Xl + Vl @ X)


def _factors(V: np.ndarray) -> np.ndarray:
    """O(n^3)

    The triangular factors of V without pivoting in one matrix, the lower one below the
    diagonal (its diagonal is 1) and the upper one on and above it. They exist since every
    leading block of V is invertible, and they are nested: the leading blocks of the
    factors are the factors of the leading block of V, so they serve the prefix solves of
    every length.
    """
    F = V.copy()
    for k in range(len(F) - 1):
        F[k + 1 :, k] /= F[k, k]
        F[k + 1 :, k + 1 :] -= np.outer(F[k + 1 :, k], F[k, k + 1 :])
    return F


@njit(fastmath=True)
def _substitute(F: np.ndarray, x: np.ndarray) -> None:
    """O(L^2)

    x = V[:L, :L]^-1 x in place, L the length of x, by two substitutions with the factors
    F of `_factors`. A row is one product of two contiguous vectors, by BLAS (ddot), which
    is faster than the loop in numba.
    """
    L = len(x)
    for a in range(L):
        x[a] -= np.dot(F[a, :a], x[:a])
    for a in range(L - 1, -1, -1):
        x[a] = (x[a] - np.dot(F[a, a + 1 : L], x[a + 1 : L])) / F[a, a]


@njit(fastmath=True)
def _prefix_solve(F: np.ndarray, V: np.ndarray, x: np.ndarray, r: np.ndarray) -> None:
    """O(L^2)

    x = V[:L, :L]^-1 x in place, L the length of x, by substitution with the factors F
    (`_substitute`), followed by one step of iterative refinement with the residual by V.
    r is a work array of length L or more. The step costs 2 L^2 multiply-adds more and
    makes the solve as accurate as the product with the inverse.
    """
    L = len(x)
    r = r[:L]
    r[:] = x
    _substitute(F, x)
    # r = r - V[:L, :L] x by rows: the block is not contiguous, and np.dot would copy it
    for a in range(L):
        r[a] -= np.dot(V[a, :L], x)
    _substitute(F, r)
    for a in range(L):
        x[a] += r[a]


# Private functions: layout


def _line_lengths(B: np.ndarray) -> set:
    """O(m^2 |B| log|B|)

    The lengths of the lines of the downward closed index set `B` in every direction: the
    lengths of the prefix solves. The recursion works on the sets that fix the last
    coordinates of B. A fibre of such a set is a line of B, and so are the active fibres
    at a slice of such a set in two variables (a line along the first coordinate).
    """
    if B.shape[1] == 1:
        return {len(B)}
    lengths = set()
    for i in range(B.shape[1]):
        # a line in direction i: the indices that agree outside coordinate i
        _, counts = np.unique(np.delete(B, i, axis=1), axis=0, return_counts=True)
        lengths.update(int(L) for L in np.unique(counts))
    return lengths


def _tree(B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """O(k|B|)

    The tree of the index set `B` (rows in lexicographic order) as two arrays,
    (cnt, off). Level i = 0, ..., k - 1 holds the distinct beginnings of i coordinates of
    the indices, in order, at cnt[off[i] : off[i + 1]]; the number there is how many
    values the next coordinate takes after this beginning. Level 0 is the empty
    beginning; the numbers of level k - 1 are the lengths of the fibres.
    """
    size, k = B.shape
    new = np.zeros(size, dtype=bool)
    new[0] = True
    cnt, off = [], [0]
    for i in range(1, k + 1):
        # where the first i coordinates differ from those of the row before
        new_next = new.copy()
        new_next[1:] |= B[1:, i - 1] != B[:-1, i - 1]
        cnt.append(np.add.reduceat(new_next.astype(np.int64), np.flatnonzero(new)))
        off.append(off[-1] + len(cnt[-1]))
        new = new_next
    return np.concatenate(cnt), np.asarray(off, dtype=np.int64)


# Private functions: the kernels in two variables


@njit(fastmath=True)
def _interp_2d(
    g: np.ndarray,
    length: np.ndarray,
    start: np.ndarray,
    V: np.ndarray,
    W_flat: np.ndarray,
    W_off: np.ndarray,
    F: np.ndarray,
) -> None:
    """O(n|B|)

    Coefficients on an index set B in two variables from the values g on its grid,
    written over them. Fibre i has the first coordinate i, the length length[i], and
    begins at start[i]. The lengths do not increase with i, so the active fibres at slice
    j are the first L ones (L is also the length of the prefix solve along the first
    coordinate). An active fibre holds its values at its own nodes, a completed one its
    coefficients; slice j reads the values at the node j before it writes there. A prefix
    solve of a length that is not inverted (W_off[L] < 0) is done with F by
    `_prefix_solve`.
    """
    n_f = len(length)
    d = length[0]
    rhs = np.empty(n_f)
    ej = np.empty(n_f)
    z = np.empty(n_f)
    fibre = np.empty(max(d, n_f))
    L = n_f
    for j in range(d):
        while length[L - 1] <= j:
            L -= 1
        for i in range(L):
            rhs[i] = g[start[i] + j]
        # the completed fibres L, ..., n_f - 1 at the node j, and their part at the
        # nodes 0, ..., L - 1 of the first coordinate, by rows of V (no transpose)
        if L < n_f:
            row = V[j]
            for i in range(L, n_f):
                ci = g[start[i] : start[i] + length[i]]
                zi = 0.0
                for s in range(length[i]):
                    zi += row[s] * ci[s]
                z[i] = zi
            for a in range(L):
                row = V[a]
                acc = 0.0
                for i in range(L, n_f):
                    acc += row[i] * z[i]
                rhs[a] -= acc
        # what is left, interpolated in the first coordinate: a prefix solve of length L
        # (the branches here and below are written out: merged they compile to slower code)
        if W_off[L] < 0:
            ej[:L] = rhs[:L]
            _prefix_solve(F, V, ej[:L], fibre)
        elif L >= BLAS_MIN:
            WL = W_flat[W_off[L] : W_off[L] + L * L].reshape(L, L)
            np.dot(WL, rhs[:L], ej[:L])
        else:
            WL = W_flat[W_off[L] : W_off[L] + L * L].reshape(L, L)
            for i in range(L):
                row = WL[i]
                acc = 0.0
                for a in range(L):
                    acc += row[a] * rhs[a]
                ej[i] = acc
        for i in range(L):
            g[start[i] + j] = ej[i]
        # the fibres of length j + 1 terminate: their coefficients, from a copy of their values
        Lj = j + 1
        i = L - 1
        while i >= 0 and length[i] == Lj:
            ei = g[start[i] : start[i] + Lj]
            if W_off[Lj] < 0:
                _prefix_solve(F, V, ei, fibre)
                i -= 1
                continue
            Wj = W_flat[W_off[Lj] : W_off[Lj] + Lj * Lj].reshape(Lj, Lj)
            fi = fibre[:Lj]
            for t in range(Lj):
                fi[t] = ei[t]
            if Lj >= BLAS_MIN:
                np.dot(Wj, fi, ei)
            else:
                for a in range(Lj):
                    row = Wj[a]
                    acc = 0.0
                    for t in range(Lj):
                        acc += row[t] * fi[t]
                    ei[a] = acc
            i -= 1


@njit(fastmath=True)
def _interp_2d_fct(
    g: np.ndarray,
    length: np.ndarray,
    start: np.ndarray,
    V: np.ndarray,
    W_flat: np.ndarray,
    W_off: np.ndarray,
    fct: tuple,
) -> None:
    """O(|B| log n) for long fibres

    As `_interp_2d`, with cosine transforms on the long fibres and the dense products on
    the short ones. A completed fibre is evaluated at all the later nodes at once and the
    values are kept: those of fibre i at the nodes length[i], ..., d - 1 at
    table[at[i] : at[i + 1]], d n_f - |B| numbers in all. `fct` holds the arguments of the
    transforms, see `sci_plan`; no length is solved with the factors of V here.
    """
    lidx, level, omega, offsets, fct_min, fct_cost = fct
    n_f = len(length)
    d = length[0]
    at = np.empty(n_f + 1, dtype=np.int64)
    at[0] = 0
    for i in range(n_f):
        at[i + 1] = at[i] + d - length[i]
    table = np.empty(at[n_f])
    rhs = np.empty(n_f)
    # the completed fibres at the node j: coefficients in the first variable, zero below L
    # (L does not increase)
    z = np.zeros(n_f)
    L = n_f
    for j in range(d):
        while length[L - 1] <= j:
            L -= 1
        for i in range(L):
            rhs[i] = g[start[i] + j]
        # the part of the completed fibres L, ..., n_f - 1 at the nodes 0, ..., L - 1
        if n_f > L:
            for i in range(L, n_f):
                z[i] = table[at[i] + j - length[i]]
            if n_f >= fct_min and L * (n_f - L) >= fct_cost * _grid_size(n_f):
                part = _evaluate_fct(z, L, lidx, level)
                for a in range(L):
                    rhs[a] -= part[a]
            else:
                for a in range(L):
                    row = V[a]
                    acc = 0.0
                    for i in range(L, n_f):
                        acc += row[i] * z[i]
                    rhs[a] -= acc
        if L >= fct_min:
            ej = _prefix_solve_fct(rhs[:L], lidx, level, omega, offsets)
        else:
            ej = np.dot(W_flat[W_off[L] : W_off[L] + L * L].reshape(L, L), rhs[:L])
        for i in range(L):
            g[start[i] + j] = ej[i]
        # the fibres of length j + 1 terminate: their coefficients, and their values at the
        # later nodes
        Lj = j + 1
        i = L - 1
        while i >= 0 and length[i] == Lj:
            ei = g[start[i] : start[i] + Lj]
            if Lj >= fct_min:
                ci = _prefix_solve_fct(ei, lidx, level, omega, offsets)
            else:
                ci = np.dot(W_flat[W_off[Lj] : W_off[Lj] + Lj * Lj].reshape(Lj, Lj), ei)
            ei[:] = ci
            if Lj < d:
                later_i = table[at[i] : at[i + 1]]  # nodes Lj, ..., d - 1
                if d >= fct_min and Lj * (d - Lj) >= fct_cost * _grid_size(d):
                    later = _evaluate_fct(ei, d, lidx, level)
                    for t in range(Lj, d):
                        later_i[t - Lj] = later[t]
                else:
                    for t in range(Lj, d):
                        row = V[t]
                        acc = 0.0
                        for a in range(Lj):
                            acc += row[a] * ei[a]
                        later_i[t - Lj] = acc
            i -= 1


# Private functions: the recursion on the tree of the index set


@njit
def _positions(cnt: np.ndarray, off: np.ndarray, k: int, cs: np.ndarray, par: np.ndarray) -> None:
    """O(size of the tree)

    Per tree node, the number of children of the tree nodes before it on its level: its
    first child on the next level, and for the last level where the values of the fibre
    begin; written to `cs`. The parent of every tree node but the root is written to `par`.
    """
    for i in range(k):
        total = 0
        for u in range(off[i], off[i + 1]):
            cs[u] = total
            if i < k - 1:
                for a in range(cnt[u]):
                    par[off[i + 1] + total + a] = u
            total += cnt[u]


@njit
def _slice_tree(
    off: np.ndarray,
    cs: np.ndarray,
    par: np.ndarray,
    k: int,
    gone: np.ndarray,
    keep: np.ndarray,
    completed: np.ndarray,
    cnt_j: np.ndarray,
    off_j: np.ndarray,
    orig: np.ndarray,
) -> None:
    """O(k * number of fibres that leave + size of the tree of the slice)

    From slice j - 1 to slice j of the set with the tree offsets `off`. The fibres `gone`
    (of length j, they terminated at slice j - 1) leave. Per tree node of the levels
    0, ..., k - 2, `keep` is the number of its children that stay, which are its first
    ones: a fibre stays if it is active at slice j, another tree node if a child of it
    stays. `completed` tells whether a fibre below the tree node is completed. The tree of
    the slice, the tree nodes that stay, is written to (cnt_j, off_j), and the place of
    each of them in the tree of the set to `orig`.
    """
    leaf = off[k - 1]
    for f in gone:
        v = leaf + f
        left = True  # v has left the slice
        while v > 0:
            u = par[v]
            if left:
                keep[u] -= 1
                left = keep[u] == 0
            elif completed[u]:
                break  # flagged before, and with it the tree nodes above
            completed[u] = True
            v = u
    off_j[0] = 0
    off_j[1] = 1
    orig[0] = 0
    cnt_j[0] = keep[0]
    for i in range(1, k - 1):
        total = off_j[i]
        for t in range(off_j[i - 1], off_j[i]):
            u = orig[t]
            s = off[i] + cs[u]
            for a in range(keep[u]):
                orig[total] = s + a
                cnt_j[total] = keep[s + a]
                total += 1
        off_j[i + 1] = total


@njit(inline="always")
def _sweep_fibres(
    cnt: np.ndarray,
    cs: np.ndarray,
    keep: np.ndarray,
    completed: np.ndarray,
    lo: int,
    leaf: int,
    z: np.ndarray,
    VT: np.ndarray,
    X: np.ndarray,
) -> None:
    """O(size of X + R * number of completed fibres), R the number of columns of X

    The first sweep of a correction, coordinate q: per tree node u = lo, ..., leaf - 1 of
    level q - 1, the row u - lo of X gets the numbers `z` of the completed fibres below u
    at the first R nodes of coordinate q. These fibres are the children
    keep[u], ..., cnt[u] - 1 of u: the children that stay are the first ones.
    """
    R = X.shape[1]
    X[:] = 0.0
    for u in range(lo, leaf):
        if completed[u]:
            s = cs[u]
            row = X[u - lo]
            for a in range(keep[u], cnt[u]):
                zi = z[s + a]
                col = VT[a]
                for al in range(R):
                    row[al] += zi * col[al]


@njit(fastmath=True)
def _correct(
    cnt: np.ndarray,
    off: np.ndarray,
    cs: np.ndarray,
    keep: np.ndarray,
    completed: np.ndarray,
    k: int,
    z: np.ndarray,
    V: np.ndarray,
    VT: np.ndarray,
    out: np.ndarray,
    boxes: np.ndarray,
) -> np.ndarray:
    """O(n) per number of the boxes of all sweeps

    Subtracts from `out` (one number per active fibre, in order) the polynomial in the
    first q = k - 1 variables with the coefficients `z` on the completed fibres (`z` has
    one entry per fibre), at the nodes of the active fibres.

    Coordinate q, q - 1, ..., 1 in turn (counted from 1 here) goes from an index to a
    node: after the sweep of coordinate i there is, per tree node of level i - 1, a box of
    numbers over the nodes (alpha_i, ..., alpha_q), as large as the slice needs in every
    direction. If the largest box is more than `TAILS` times the number of active fibres
    (thin sets), `_correct_tails` does the same on the tails of these fibres alone.

    `boxes` holds the box before a sweep at one end, the box after it at the other, and
    behind them the product of one tree node. If it is too small a larger array is
    allocated; the array is returned and serves the next corrections.
    """
    q = k - 1
    box = np.empty(q + 1, dtype=np.int64)
    full = 1
    for i in range(1, q + 1):
        box[i] = keep[off[i - 1]]
        full *= box[i]
    if full > TAILS * len(out):
        return _correct_tails(cnt, off, cs, keep, completed, k, z, V, VT, out, boxes)
    lo, leaf = off[q - 1], off[q]
    # the boxes before and after a sweep together (at most), and the product of one tree node
    size, pair, part, R = (leaf - lo) * box[q], 0, 0, box[q]
    for i in range(q - 1, 0, -1):
        after = (off[i] - off[i - 1]) * box[i] * R
        pair = max(pair, size + after)
        part = max(part, box[i] * R)
        size = after
        R *= box[i]
    if len(boxes) < pair + part:
        boxes = np.empty(pair + part)
    R = box[q]
    X = boxes[: (leaf - lo) * R].reshape((leaf - lo, R))
    _sweep_fibres(cnt, cs, keep, completed, lo, leaf, z, VT, X)
    for i in range(q - 1, 0, -1):
        lo, nxt = off[i - 1], off[i]
        b = box[i]
        size = (nxt - lo) * b * R
        at = pair - size if (q - i) % 2 == 1 else 0  # the other end than X
        Xn = boxes[at : at + size].reshape((nxt - lo, b * R))
        Xn[:] = 0.0
        Y = boxes[pair : pair + b * R].reshape((b, R))
        for u in range(lo, nxt):
            if completed[u]:
                s, c = cs[u], cnt[u]
                block = X[s : s + c]
                if b * c * R >= BLAS_BLOCK:
                    np.dot(np.ascontiguousarray(V[:b, :c]), block, Y)
                    Xn[u - lo] = Y.ravel()
                else:
                    row = Xn[u - lo]
                    for a in range(c):
                        for al in range(b):
                            f = V[al, a]
                            base = al * R
                            for r in range(R):
                                row[base + r] += f * block[a, r]
        X = Xn
        R *= b
    cube = X[0]
    # the active fibres, in order: their places in the box (`stay`: the tree nodes that
    # stay on level i, `base`: where their part of the box begins)
    stay = np.zeros(1, dtype=np.int64)
    base = np.zeros(1, dtype=np.int64)
    stride = R
    for i in range(1, q):
        stride //= box[i]
        total = 0
        for t in range(len(stay)):
            total += keep[off[i - 1] + stay[t]]
        stay_next = np.empty(total, dtype=np.int64)
        base_next = np.empty(total, dtype=np.int64)
        total = 0
        for t in range(len(stay)):
            u = off[i - 1] + stay[t]
            for a in range(keep[u]):
                stay_next[total] = cs[u] + a
                base_next[total] = base[t] + a * stride
                total += 1
        stay, base = stay_next, base_next
    total = 0
    for t in range(len(stay)):
        for a in range(keep[off[q - 1] + stay[t]]):
            out[total] -= cube[base[t] + a]
            total += 1
    return boxes


@njit(fastmath=True)
def _correct_tails(
    cnt: np.ndarray,
    off: np.ndarray,
    cs: np.ndarray,
    keep: np.ndarray,
    completed: np.ndarray,
    k: int,
    z: np.ndarray,
    V: np.ndarray,
    VT: np.ndarray,
    out: np.ndarray,
    boxes: np.ndarray,
) -> np.ndarray:
    """O(n) per number of the tails of all sweeps

    As `_correct`, on tails instead of boxes. The tails (alpha_i, ..., alpha_q) of the
    active fibres are, since the set is downward closed, the active fibres below the
    first tree node of level i - 1: the first S[i] of them, in order. After the sweep of
    coordinate i a tree node of level i - 1 has one number per tail. The sweep reads the
    number of the tail t at (alpha_i, Z[t]), where Z[t] < S[i + 1] is the place of its
    rest (alpha_{i+1}, ..., alpha_q), the same as that of the tail with alpha_i = 0.
    """
    q = k - 1
    n_active = len(out)
    # the tree nodes that stay, level by level in order: their place in the tree, and where
    # their children begin on the next level
    ids = [np.zeros(1, dtype=np.int64)]
    first = []
    for l in range(q):
        stay = ids[l]
        fc = np.empty(len(stay) + 1, dtype=np.int64)
        fc[0] = 0
        for x in range(len(stay)):
            fc[x + 1] = fc[x] + keep[stay[x]]
        first.append(fc)
        if l < q - 1:
            below = np.empty(fc[len(stay)], dtype=np.int64)
            for x in range(len(stay)):
                u = stay[x]
                for a in range(keep[u]):
                    below[fc[x] + a] = off[l + 1] + cs[u] + a
            ids.append(below)
    # S[i]: the number of active fibres below the first tree node of level i - 1
    S = np.empty(q + 1, dtype=np.int64)
    for i in range(1, q + 1):
        E = first[i - 1][1]
        for l in range(i, q):
            E = first[l][E]
        S[i] = E
    lo, leaf = off[q - 1], off[q]
    size, pair, part = (leaf - lo) * S[q], 0, 0
    for i in range(q - 1, 0, -1):
        after = (off[i] - off[i - 1]) * S[i]
        pair = max(pair, size + after)
        part = max(part, first[i - 1][1] * S[i + 1])
        size = after
    if len(boxes) < pair + part:
        boxes = np.empty(pair + part)
    R = S[q]
    X = boxes[: (leaf - lo) * R].reshape((leaf - lo, R))
    _sweep_fibres(cnt, cs, keep, completed, lo, leaf, z, VT, X)
    Z = np.empty(n_active, dtype=np.int64)
    for i in range(q - 1, 0, -1):
        # Z of the tails, from the tree nodes of level i below the first tree node of level
        # i - 1 down to the fibres, in place (the children come after their parent); those
        # below the tree node alpha_i = al are at st[al] : st[al + 1]
        b = first[i - 1][1]
        st = np.arange(b + 1)
        for x in range(b):
            Z[x] = 0
        for l in range(i, q):
            fc = first[l]
            for x in range(st[b] - 1, -1, -1):
                zx = Z[x]
                for a in range(fc[x + 1] - fc[x]):
                    Z[fc[x] + a] = fc[zx] + a
            for al in range(b + 1):
                st[al] = fc[st[al]]
        E = st[b]
        lo, nxt = off[i - 1], off[i]
        size = (nxt - lo) * E
        at = pair - size if (q - i) % 2 == 1 else 0  # the other end than X
        Xn = boxes[at : at + size].reshape((nxt - lo, E))
        Xn[:] = 0.0
        Y = boxes[pair : pair + b * R].reshape((b, R))
        for u in range(lo, nxt):
            if completed[u]:
                s, c = cs[u], cnt[u]
                block = X[s : s + c]
                row = Xn[u - lo]
                if b * c * R >= BLAS_BLOCK:
                    np.dot(np.ascontiguousarray(V[:b, :c]), block, Y)
                    for al in range(b):
                        for t in range(st[al], st[al + 1]):
                            row[t] = Y[al, Z[t]]
                else:
                    for a in range(c):
                        values = block[a]
                        for al in range(b):
                            f = V[al, a]
                            for t in range(st[al], st[al + 1]):
                                row[t] += f * values[Z[t]]
        X = Xn
        R = E
    for t in range(n_active):
        out[t] -= X[0, t]
    return boxes


def _work(off: np.ndarray, n: int, window: int) -> tuple:
    """O(size of the tree + window * number of fibres)

    The work arrays of `_interp` for the set with the tree offsets `off`, n nodes and a
    window of `window` slices: integers, numbers, flags, and a buffer for the solves and
    the evaluations in blocks. The calls in k variables share theirs, sized for every set
    whose tree is a part of this one, as the trees of the slices are; those of k variables
    come before those of k - 1.
    """
    window = min(window, n)
    ints, floats, flags = 0, 0, 0
    for k in range(2, len(off)):
        n_fibres = int(off[k] - off[k - 1])
        if k == 2:
            ints += n_fibres + 1  # start
        else:
            # cs, par: one per tree node; keep, cnt_j, orig: one per tree node above the
            # fibres; by_length: one per fibre; first: n + 2; off_j: k
            ints += 2 * int(off[k]) + 3 * int(off[k - 1]) + n_fibres + n + 2 + k
            # g_j: one per fibre; the table of the window
            floats += n_fibres + window * n_fibres
            flags += int(off[k - 1])  # completed
    # a block of fibres and its coefficients or its values in the window, then V at the
    # nodes of the window: at most min(window, n - L) rows, and the L columns of the
    # fibres of length L
    chunk = max(CHUNK, n)
    buf = np.empty(2 * chunk + min(n * n // 4, window * n) + 1)
    iw = np.empty(ints, dtype=np.int64)
    bw = np.empty(flags, dtype=np.bool_)
    return iw, np.empty(floats), bw, buf


@njit(fastmath=True)
def _solve_terminating(
    fibres: np.ndarray,
    L: int,
    start: np.ndarray,
    out: np.ndarray,
    buf: np.ndarray,
    V: np.ndarray,
    W_flat: np.ndarray,
    W_off: np.ndarray,
    F: np.ndarray,
    fct: Optional[tuple],
) -> None:
    """O(L^2) per fibre, O(L log L) with transforms

    Coefficients of the terminating `fibres`, of length L, from their values in `out`,
    written in their place. A few short fibres are solved one by one, the others in blocks
    with BLAS; a length that is not inverted is solved fibre by fibre, by `_prefix_solve`
    or, from the threshold of the cosine transforms on (`fct` given), by
    `_prefix_solve_fct`.
    """
    n = V.shape[0]
    n_fibres = len(fibres)
    if fct is not None:
        lidx, level, omega, offsets, fct_min, fct_cost = fct
        if L >= fct_min:
            for t in range(n_fibres):
                at = start[fibres[t]]
                out[at : at + L] = _prefix_solve_fct(out[at : at + L], lidx, level, omega, offsets)
            return
    if W_off[L] < 0:
        for t in range(n_fibres):
            at = start[fibres[t]]
            _prefix_solve(F, V, out[at : at + L], buf)
        return
    WL = W_flat[W_off[L] : W_off[L] + L * L].reshape(L, L)
    if n_fibres * L * L < BLAS_BLOCK:
        tmp = buf[:L]
        for t in range(n_fibres):
            at = start[fibres[t]]
            for a in range(L):
                row = WL[a]
                acc = 0.0
                for s in range(L):
                    acc += row[s] * out[at + s]
                tmp[a] = acc
            for a in range(L):
                out[at + a] = tmp[a]
        return
    chunk = max(CHUNK, n)
    per_block = max(1, chunk // L)  # fibres per block
    for t0 in range(0, n_fibres, per_block):
        b = min(per_block, n_fibres - t0)
        E = buf[: L * b].reshape((L, b))  # a block of fibres, one per column
        C = buf[chunk : chunk + L * b].reshape((L, b))
        for t in range(b):
            at = start[fibres[t0 + t]]
            for a in range(L):
                E[a, t] = out[at + a]
        np.dot(WL, E, C)
        for t in range(b):
            at = start[fibres[t0 + t]]
            for a in range(L):
                out[at + a] = C[a, t]


@njit(fastmath=True)
def _evaluate(
    fibres: np.ndarray,
    L: int,
    i0: int,
    j0: int,
    j1: int,
    start: np.ndarray,
    out: np.ndarray,
    table: np.ndarray,
    buf: np.ndarray,
    V: np.ndarray,
) -> None:
    """O((j1 - i0) L) per fibre

    Values of the completed `fibres`, of length L, from their coefficients in `out`, at
    the nodes i0, ..., j1 - 1 of the window that starts at j0: the value at the node i
    goes to the row i - j0 of `table`. A few short fibres are evaluated one by one, the
    others in blocks with BLAS.
    """
    n_fibres = len(fibres)
    w = j1 - i0
    if n_fibres * w * L < BLAS_BLOCK:
        for t in range(n_fibres):
            f = fibres[t]
            at = start[f]
            for i in range(i0, j1):
                row = V[i]
                acc = 0.0
                for a in range(L):
                    acc += row[a] * out[at + a]
                table[i - j0, f] = acc
        return
    chunk = max(CHUNK, V.shape[0])
    per_block = max(1, chunk // max(L, w))  # fibres per block
    Vb = buf[2 * chunk : 2 * chunk + w * L].reshape((w, L))
    Vb[:] = V[i0:j1, :L]
    for t0 in range(0, n_fibres, per_block):
        b = min(per_block, n_fibres - t0)
        C = buf[: L * b].reshape((L, b))  # a block of fibres, one per column
        values = buf[chunk : chunk + w * b].reshape((w, b))
        for t in range(b):
            at = start[fibres[t0 + t]]
            for a in range(L):
                C[a, t] = out[at + a]
        np.dot(Vb, C, values)
        for i in range(w):
            for t in range(b):
                table[i0 - j0 + i, fibres[t0 + t]] = values[i, t]


@njit(fastmath=True)
def _interp(
    k: int,
    cnt: np.ndarray,
    off: np.ndarray,
    out: np.ndarray,
    top: np.ndarray,
    iw: np.ndarray,
    fw: np.ndarray,
    bw: np.ndarray,
    ip: int,
    fp: int,
    bp: int,
    buf: np.ndarray,
    boxes: np.ndarray,
    mats: tuple,
    fct: Optional[tuple],
    window: int,
) -> np.ndarray:
    """O(k n |B|), and the corrections, see `_correct`

    Coefficients on the index set B with the tree (cnt, off) in k >= 2 variables from the
    values on its grid in `out`, written over them: `out` holds the values of a fibre at
    its own nodes until it terminates, then its coefficients.

    top        : tree offsets of the whole set, for which `_work` sized the work arrays.
    iw, fw, bw : the work arrays (integers, numbers, flags); the calls in k variables use
                 them from ip, fp and bp on.
    buf        : buffer of the solves and the evaluations in blocks.
    boxes      : the boxes of the corrections; returned, since `_correct` may replace it by
                 a larger array.
    mats       : V, VT, W_flat, W_off, F of `sci_plan`.
    fct        : None, or the arguments of the cosine transforms of `sci_plan`; with None
                 the code of the transforms is not compiled.
    window     : number of slices for which the completed fibres are evaluated at once.
    """
    V, VT, W_flat, W_off, F = mats
    leaf = off[k - 1]
    n_f = off[k] - leaf
    length = cnt[leaf:]
    if k == 2:
        start = iw[ip : ip + n_f + 1]
        start[0] = 0
        for f in range(n_f):
            start[f + 1] = start[f] + length[f]
        if fct is not None:
            lidx, level, omega, offsets, fct_min, fct_cost = fct
            if max(n_f, length[0]) >= fct_min:
                _interp_2d_fct(out, length, start, V, W_flat, W_off, fct)
                return boxes
        _interp_2d(out, length, start, V, W_flat, W_off, F)
        return boxes
    n = V.shape[0]
    d = length[0]
    # the work arrays, as counted in `_work`
    top_fibres = top[k] - top[k - 1]
    cs = iw[ip : ip + off[k]]
    par = iw[ip + top[k] : ip + top[k] + off[k]]
    at = ip + 2 * top[k]
    keep = iw[at : at + leaf]
    cnt_j = iw[at + top[k - 1] : at + top[k - 1] + leaf]
    orig = iw[at + 2 * top[k - 1] : at + 2 * top[k - 1] + leaf]
    at += 3 * top[k - 1]
    # the fibres by length: those of length L at by_length[first[L] : first[L + 1]]
    by_length = iw[at : at + n_f]
    first = iw[at + top_fibres : at + top_fibres + d + 2]
    off_j = iw[at + top_fibres + n + 2 : at + top_fibres + n + 2 + k]
    ip_next = at + top_fibres + n + 2 + k
    completed = bw[bp : bp + leaf]
    g_j = fw[fp : fp + n_f]  # the values on the slice
    w = min(window, n)
    # table[j - j0, f]: the completed fibre f at the node j of the window j0, ..., j1 - 1
    table = fw[fp + top_fibres : fp + top_fibres + min(w, d) * n_f].reshape((min(w, d), n_f))
    fp_next = fp + top_fibres + w * top_fibres
    _positions(cnt, off, k, cs, par)
    start = cs[leaf:]
    # counting sort of the fibres by length; the last loop shifts `first` back
    for L in range(d + 2):
        first[L] = 0
    for f in range(n_f):
        first[length[f] + 1] += 1
    for L in range(1, d + 2):
        first[L] += first[L - 1]
    for f in range(n_f):
        by_length[first[length[f]]] = f
        first[length[f]] += 1
    for L in range(d + 1, 0, -1):
        first[L] = first[L - 1]
    first[0] = 0
    for u in range(leaf):
        keep[u] = cnt[u]
        completed[u] = False
    j0, j1 = 0, 0
    for j in range(d):
        n_completed = first[j + 1]  # the fibres of length j or less are completed
        if j == j1:
            # a new window: the completed fibres at its nodes, by length
            j0, j1 = j, min(j + w, d)
            for L in range(1, j + 1):
                earlier = by_length[first[L] : first[L + 1]]
                if len(earlier) > 0:
                    _evaluate(earlier, L, j0, j0, j1, start, out, table, buf, V)
        gone = by_length[first[j] : n_completed]  # the fibres that terminated at slice j - 1
        _slice_tree(off, cs, par, k, gone, keep, completed, cnt_j, off_j, orig)
        n_active = n_f - n_completed
        g_s = g_j[:n_active]
        lo, hi = off_j[k - 2], off_j[k - 1]
        t = 0
        for v in range(lo, hi):
            u = orig[v]
            for a in range(keep[u]):
                g_s[t] = out[start[cs[u] + a] + j]
                t += 1
        if n_completed > 0:
            boxes = _correct(cnt, off, cs, keep, completed, k, table[j - j0], V, VT, g_s, boxes)
        boxes = _interp(
            k - 1,
            cnt_j[:hi],
            off_j,
            g_s,
            top,
            iw,
            fw,
            bw,
            ip_next,
            fp_next,
            bp + top[k - 1],
            buf,
            boxes,
            mats,
            fct,
            window,
        )
        t = 0
        for v in range(lo, hi):
            u = orig[v]
            for a in range(keep[u]):
                out[start[cs[u] + a] + j] = g_s[t]
                t += 1
        # the fibres of length j + 1 terminate: their coefficients, and their values at
        # the nodes of the window still to come
        L = j + 1
        terminating = by_length[first[L] : first[L + 1]]
        if len(terminating) > 0:
            _solve_terminating(terminating, L, start, out, buf, V, W_flat, W_off, F, fct)
            if L < j1:
                _evaluate(terminating, L, L, j0, j1, start, out, table, buf, V)
    return boxes


# Private functions: cosine transforms (Chebyshev basis on the default nodes)


@njit
def _grid_size(N: int) -> int:
    """O(log N)

    The smallest M = 2^j + 1 that is not below N: the size of the Chebyshev-Lobatto grid
    that holds the first N default nodes (2^`leja_dyadic_level`(N) + 1).
    """
    M = 2
    while M < N:
        M = 2 * M - 1
    return M


@njit
def _grid_positions(lidx: np.ndarray, level: int, N: int) -> np.ndarray:
    """O(M), M = _grid_size(N)

    Positions of the first M default nodes in the grid of M points: node i is
    cos(l_i pi / (M - 1)), l_i the i-th entry of the result. `lidx` holds the positions in
    the grid of degree 2^level, see `lpfun.core.grid.get_leja_dyadic_order`.
    """
    M = _grid_size(N)
    return lidx[:M] // (2**level // (M - 1))


@njit
def _omega(nodes: np.ndarray, N_max: int) -> Tuple[np.ndarray, np.ndarray]:
    """O(N_max^2)

    Nodal polynomial of the unseen nodes for every N = 1, ..., N_max. For N in the grid of
    M points with the seen nodes nodes[:N] and the unseen nodes U = nodes[N:M],

        Omega(x) = prod_{u in U} 2 (x - u).

    Returns (omega, offsets). The row of N is omega[offsets[N] : offsets[N + 1]], of length
    M: its first N entries are Omega at the seen nodes, the others Omega' at the unseen
    nodes. `nodes` holds the default nodes of the whole grid of N_max.

    Going from N to N - 1 makes the node u = nodes[N - 1] unseen, so Omega gains the factor
    2 (x - u): its values at the seen nodes and its derivative at the unseen nodes are
    multiplied by 2 (x - u), and the derivative at u itself is twice the former value.
    """
    offsets = np.zeros(N_max + 2, dtype=np.int64)
    for N in range(1, N_max + 1):
        offsets[N + 1] = offsets[N] + _grid_size(N)
    omega = np.empty(offsets[N_max + 1], dtype=np.float64)
    M = 2
    while M <= _grid_size(N_max):
        N_lo = (M - 1) // 2 + 2 if M > 2 else 1  # the smallest N of this grid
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
        M = 2 * M - 1
    return omega, offsets


def _keep_omega(omega: np.ndarray, offsets: np.ndarray, lengths: list) -> tuple:
    """O(size of the rows kept)

    The rows of `_omega` for the given lengths alone, the only ones the transforms read,
    with their offsets. The rows are laid out by increasing length, so the end of the row
    of N is also the start of the row of N + 1 where both are kept.
    """
    kept = np.zeros_like(offsets)
    total = 0
    for N in sorted(lengths):
        M = _grid_size(N)
        kept[N] = total
        kept[N + 1] = total + M
        total += M
    rows = np.empty(total)
    for N in lengths:
        rows[kept[N] : kept[N + 1]] = omega[offsets[N] : offsets[N + 1]]
    return rows, kept


@njit
def _chebyshev_derivative(a: np.ndarray) -> np.ndarray:
    """O(n)

    Coefficients b of the derivative of sum_k a_k T_k, of the same length:
    b_{k-1} = b_{k+1} + 2 k a_k for k = n, ..., 1, and b_0 halved.
    """
    n = a.shape[0] - 1
    b = np.zeros(n + 1, dtype=np.float64)
    b[n - 1] = 2 * n * a[n]
    for k in range(n - 1, 0, -1):
        b[k - 1] = b[k + 1] + 2 * k * a[k]
    b[0] *= 0.5
    return b


@njit
def _values(w: np.ndarray, lob: np.ndarray) -> np.ndarray:
    """O(M log M)

    Values at the M nodes of the grid of the polynomial with the M coefficients `w`,
    which are overwritten.
    """
    M = w.shape[0]
    for k in range(1, M - 1):
        w[k] *= 0.5
    w = scipy.fft.dct(w, type=1, overwrite_x=True)
    v = np.empty(M, dtype=np.float64)
    for i in range(M):
        v[i] = w[lob[i]]
    return v


@njit
def _coefficients(f: np.ndarray, lob: np.ndarray) -> np.ndarray:
    """O(M log M)

    Coefficients of the polynomial with the values `f` at the M nodes of the grid; the
    inverse of `_values`.
    """
    M = f.shape[0]
    v = np.empty(M, dtype=np.float64)
    for i in range(M):
        v[lob[i]] = f[i]
    a = scipy.fft.idct(v, type=1, overwrite_x=True)
    for k in range(1, M - 1):
        a[k] *= 2.0
    return a


@njit
def _prefix_solve_fct_once(
    f: np.ndarray,
    N: int,
    M: int,
    lob: np.ndarray,
    om_seen: np.ndarray,
    om_unseen: np.ndarray,
) -> np.ndarray:
    """O(M log M)

    The three transforms of `_prefix_solve_fct`: all M coefficients, the last M - N of
    them zero up to rounding.
    """
    h = np.zeros(M, dtype=np.float64)
    for i in range(N):
        h[i] = f[i] * om_seen[i]
    a = _coefficients(h, lob)  # of p * Omega
    d = _values(_chebyshev_derivative(a), lob)  # its derivative at the nodes of the grid
    for i in range(N):
        h[i] = f[i]
    for u in range(M - N):
        h[N + u] = d[N + u] / om_unseen[u]  # p at the unseen nodes
    return _coefficients(h, lob)


@njit
def _prefix_solve_fct(
    f: np.ndarray,
    lidx: np.ndarray,
    level: int,
    omega: np.ndarray,
    offsets: np.ndarray,
) -> np.ndarray:
    """O(M log M), M = _grid_size(N)

    Chebyshev coefficients of the polynomial p of degree below N with the values `f` at
    the first N default nodes, the seen ones of the M nodes of their grid; `f` is not
    written. With Omega the nodal polynomial of the unseen nodes (`_omega`), p Omega has
    a degree below M, the values f Omega at the seen nodes and 0 at the unseen ones: one
    transform gives its coefficients. Its derivative at an unseen node u is p(u) Omega'(u),
    which gives p(u): a second transform. A third one takes the values of p at all M nodes
    to its coefficients. One step of iterative refinement follows.
    """
    N = f.shape[0]
    M = _grid_size(N)
    lob = _grid_positions(lidx, level, N)
    if M == N:
        return _coefficients(f, lob)
    om_seen = omega[offsets[N] : offsets[N] + N]
    om_unseen = omega[offsets[N] + N : offsets[N + 1]]
    c = _prefix_solve_fct_once(f, N, M, lob, om_seen, om_unseen)
    w = np.zeros(M, dtype=np.float64)
    w[:N] = c[:N]
    r = _values(w, lob)
    for i in range(N):
        r[i] = f[i] - r[i]
    d = _prefix_solve_fct_once(r[:N], N, M, lob, om_seen, om_unseen)
    for i in range(N):
        c[i] += d[i]
    return c[:N]


@njit
def _evaluate_fct(c: np.ndarray, K: int, lidx: np.ndarray, level: int) -> np.ndarray:
    """O(M log M), M = _grid_size(max(L, K))

    Values at the first K default nodes of the polynomial with the L Chebyshev
    coefficients `c`, by one transform.
    """
    L = c.shape[0]
    M = _grid_size(max(L, K))
    lob = _grid_positions(lidx, level, max(L, K))
    # sum_k c_k cos(k l pi / (M - 1)): the DCT-I counts the inner coefficients twice
    w = np.zeros(M, dtype=np.float64)
    for k in range(L):
        w[k] = c[k] if (k == 0 or k == M - 1) else 0.5 * c[k]
    w = scipy.fft.dct(w, type=1, overwrite_x=True)
    v = np.empty(K, dtype=np.float64)
    for i in range(K):
        v[i] = w[lob[i]]
    return v
