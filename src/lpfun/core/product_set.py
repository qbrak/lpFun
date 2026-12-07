"""
Evaluation on product sets, behind `eval` with ``transform="product_set"``.

The LU transforms apply the two triangular factors of the 1D Vandermonde matrix
V[i, k] = phi_k(x_i) along every direction, 2m passes that stay on the index set A. Here V
itself is applied along every direction, m passes, and the passes leave A: the
intermediate results live on product sets that contain A. There are two ways to do this,
and the plan takes the cheaper one.

By matrix products, for every basis and every choice of nodes. Pass d = m - 1, ..., 0
turns the coefficient index k_d of direction d into the node index i_d. Before pass d an
entry is (lo, k_d, hi), where lo holds the coefficient indices of the directions below d
and hi the node indices of the directions above d, already evaluated. The row (lo, hi) has

    a(lo) = number of k with (lo, k) in the projection of A to the directions 0, ..., d,
    b(hi) = number of i with (i, hi) in the projection of A to the directions d, ..., m - 1

coefficients and nodes, so the pass is the product V[:b, :a] @ x on it. No coefficient is
lost by this, and no value that a later pass reads.

The rows of a pass are grouped into blocks: the lengths a are cut into buckets and the
lengths b too, each padded with zeros to the longest length of its bucket, and a block
holds the rows of one bucket of a and one bucket of b as the columns of a matrix. Every
block is one BLAS product (GEMM), from an input buffer into an output buffer. Between two
passes one gather brings the values from the output buffer to the blocks of the next pass
in the input buffer; the pads read a zero slot. All passes share the two buffers, so the
memory in use stays that of the largest pass. On large problems the products of a pass
are cut into pieces of columns that a pool of threads works off.

By cosine transforms, for the Chebyshev basis on nodes that lie in a Chebyshev-Lobatto
grid of degree h = 2^level, like the default nodes `leja_dyadic_nodes`. The product set is
the cube of h + 1 points per direction: the coefficients are written into the cube, a
cosine transform (DCT-I) along every direction gives the values on the full Lobatto grid,
and the values at the nodes of A are read from it. The transform along a direction runs
only on the part of the cube that holds coefficients at that moment. For long tubes this
is cheaper than the products, as the transform costs O(log h) per entry and direction.

In both ways the Vandermonde matrix is applied itself and not through its factors, so the
rounding error does not grow with the condition numbers of the factors.
"""

import os
import numpy as np
import numba as nb
import scipy.fft
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Sequence, Tuple
from lpfun import CACHE, PARALLEL
from lpfun.core.transform import ALIGN, SERIAL, _gather, _scatter, _aligned_zeros


def njit(*args, **kwargs):
    kwargs.setdefault("cache", CACHE)
    return nb.njit(*args, **kwargs)


prange = nb.prange


CHUNK = 1 << 20  # entries per step of the construction of a gather
# cost of one block (a, b) on top of its products, in multiply-adds: PENALTY + SLOT * a * b,
# as if the block were SLOT columns wider (measured, Apple M3 with Accelerate)
PENALTY = 8e4
SLOT = 64
# cost of the cosine transforms, in multiply-adds of the products they replace, per entry
# they transform: DCT_COST, and DCT_COST_2 for m = 2, where the products need a single
# gather (measured, Apple M3 with Accelerate and pocketfft)
DCT_COST = 70.0
DCT_COST_2 = 140.0
# with buffers of POOL_MIN entries or more the products of a pass run from a pool of
# threads, in pieces of about PIECE entries: BLAS alone does not use the cores well on wide
# blocks out of cache (measured, Apple M3 with Accelerate)
# memory: buffers beyond MEMORY * |A| entries are avoided where there is a choice (the cube
# against the products here, the product sets against "lu" in `Function`), unless they hold
# less than SMALL entries
MEMORY = 3.5
SMALL = 1e5
POOL_MIN = 3e6
PIECE = 5e5
_POOL = {}  # the pools, by process and number of threads


# Public functions


def product_set_plan(
    A: np.ndarray,
    V: np.ndarray,
    penalty: Optional[float] = None,
    lobatto: Optional[np.ndarray] = None,
    level: Optional[int] = None,
    cube: Optional[bool] = None,
) -> dict:
    """O(m|A| log|A|) up to the padding

    Layout of the evaluation for the index set `A`, sorted lexicographically, and the full
    1D Vandermonde matrix `V`. `penalty` is the cost of one block, in multiply-adds, that
    the buckets of a pass trade against their padding; None takes PENALTY.

    `lobatto` and `level` allow the cosine transform. They are given, both, for the
    Chebyshev basis on nodes of a Chebyshev-Lobatto grid,
    x_i = cos(lobatto[i] * pi / 2^level), and are None otherwise.
    `cube` chooses between the two ways: True for the cosine transform, False for the
    matrix products, None for the cheaper one by the count of multiply-adds.

    Returns a dict, the keyword arguments of `product_set_eval`. Its keys:

    V       : the Vandermonde matrix, as given.
    blocks  : per pass, in the order of the passes, the rows (a, b, input, output, width):
              the block (a, width) at `input` of the input buffer is multiplied by
              V[:b, :a] into the block (b, width) at `output` of the output buffer.
    n_in    : size of the input buffer, the most inputs of a pass.
    n_out   : size of the output buffer, the most outputs of a pass; the slot after it
              holds a zero.
    first   : slot of every coefficient in the input buffer, for the first pass.
    between : per pass but the first, the gather of its inputs from the outputs of the
              pass before; every pad reads the zero slot.
    final   : slot of every value in the output buffer, after the last pass.
    cube    : shape of the cube of the cosine transform, 2^level + 1 points per
              direction, and () for the matrix products. With a cube the input buffer is
              the cube, there are no passes, `first` is the slot of every coefficient
              and `final` the slot of every value in it.
    """
    A = np.asarray(A, dtype=np.int64)
    V = np.ascontiguousarray(V, dtype=np.float64)
    N, m = A.shape
    n1 = V.shape[0]
    if penalty is None:
        penalty = PENALTY
    if (lobatto is None) != (level is None):
        raise ValueError("`lobatto` and `level` must be given together.")
    if lobatto is None and cube:
        raise ValueError("The cosine transform needs `lobatto` and `level`.")
    # an index without one coordinate is coded as one integer in base n1
    if n1 ** (m - 1) >= 2**63:
        raise ValueError(
            f"The evaluation on product sets needs (n + 1)^(m - 1) < 2^63, "
            f"but got {n1}^{m - 1}."
        )
    ### per direction d: the sets of lo and hi, as sorted codes, their lengths a and b,
    ### and the layout of the pass
    Lo, Hi, a_of, layout = {}, {}, {}, {}
    for d in range(m):
        Lo[d], ilo = np.unique(_codes(A, range(d), n1), return_inverse=True)
        Hi[d], ihi = np.unique(_codes(A, range(d + 1, m), n1), return_inverse=True)
        a = np.zeros(len(Lo[d]), dtype=np.int64)
        np.maximum.at(a, ilo.ravel(), A[:, d] + 1)
        b = np.zeros(len(Hi[d]), dtype=np.int64)
        np.maximum.at(b, ihi.ravel(), A[:, d] + 1)
        a_of[d] = a
        layout[d] = _pass_layout(a, b, penalty)
    n_in = max(layout[d]["n_in"] for d in range(m))
    n_out = max(layout[d]["n_out"] for d in range(m))
    if cube is None and lobatto is not None and m >= 2:
        # multiply-adds of the products against those of the transform
        work = 0.0
        for d in range(m):
            a, b, _, _, width = layout[d]["blocks"].T
            work += float(np.sum(a * b * width))
        # the transform along direction d runs on the slab that holds coefficients: n1
        # indices in the directions below d, all 2^level + 1 in the others
        side = (1 << level) + 1
        slabs = sum((n1 / side) ** d for d in range(m)) * float(side) ** m
        cube = work > (DCT_COST_2 if m == 2 else DCT_COST) * slabs
        # unless the cube is too large, and larger than the buffers of the products
        if float(side) ** m > max(MEMORY * N, SMALL, n_in + n_out):
            cube = False
    if cube:
        return _cube_plan(A, V, np.asarray(lobatto, dtype=np.int64), (1 << level) + 1)
    dtype = np.int32 if max(n_in, n_out + 1, N) < 2**31 - 1 else np.int64
    ### first pass, d = m - 1: lo is the index without its last coordinate, hi is empty
    d = m - 1
    ilo = np.searchsorted(Lo[d], _codes(A, range(d), n1))
    first = _slots(layout[d], ilo, A[:, d], np.zeros(N, dtype=np.int64), False).astype(dtype)
    ### gathers: the inputs of pass e = d - 1 from the outputs of pass d
    between = []
    for d in range(m - 1, 0, -1):
        e = d - 1
        P, Q = layout[e], layout[d]
        idx = np.full(P["n_in"], n_out, dtype=dtype)  # the pads read the zero slot
        n_hi = len(Hi[e])
        a = a_of[e]
        cs_a = np.cumsum(a)
        power = n1 ** (m - d - 1)
        # the entries (lo, k, hi) of pass e, numbered lo first, then k, then hi
        total = int(cs_a[-1]) * n_hi
        for j0 in range(0, total, CHUNK):
            j = np.arange(j0, min(j0 + CHUNK, total), dtype=np.int64)
            lo_k, ihi = np.divmod(j, n_hi)
            ilo = np.searchsorted(cs_a, lo_k, side="right")
            k = lo_k - (cs_a[ilo] - a[ilo])
            # in pass d the same entry is lo = (lo, k) and (i, hi) = hi
            code = Hi[e][ihi]
            src_lo = np.searchsorted(Lo[d], Lo[e][ilo] * n1 + k)
            src_hi = np.searchsorted(Hi[d], code % power)
            idx[_slots(P, ilo, k, ihi, False)] = _slots(Q, src_lo, code // power, src_hi, True)
        between.append(idx)
    ### last pass, d = 0: lo is empty, hi is the index without its first coordinate
    ihi = np.searchsorted(Hi[0], _codes(A, range(1, m), n1))
    final = _slots(layout[0], np.zeros(N, dtype=np.int64), A[:, 0], ihi, True).astype(dtype)
    order = range(m - 1, -1, -1)
    return {
        "V": V,
        "blocks": tuple(layout[d]["blocks"] for d in order),
        "n_in": n_in,
        "n_out": n_out,
        "first": first,
        "between": tuple(between),
        "final": final,
        "cube": (),
    }


def product_set_memory(plan: dict) -> int:
    """O(1)

    Entries of the buffers that `product_set_eval` allocates with this plan.
    """
    if len(plan["cube"]) > 0:
        return int(np.prod(plan["cube"]))
    return plan["n_in"] + plan["n_out"]


def product_set_eval(
    coefficients: np.ndarray,
    V: np.ndarray,
    blocks: Tuple[np.ndarray, ...],
    n_in: int,
    n_out: int,
    first: np.ndarray,
    between: Tuple[np.ndarray, ...],
    final: np.ndarray,
    cube: Tuple[int, ...],
) -> np.ndarray:
    """O(m S n), S = size of the largest buffer, or O(m S log S) with S the size of the cube

    Values on the grid of the polynomial with the given coefficients, in the basis of
    `V`. The other arguments are the layout from `product_set_plan`.
    """
    coefficients = np.ascontiguousarray(coefficients, dtype=np.float64)
    if coefficients.shape != final.shape:
        raise ValueError(
            f"coefficients must have shape {final.shape}, but got {coefficients.shape}."
        )
    if len(cube) > 0:
        return _cube_eval(coefficients, first, final, cube, V.shape[0])
    X = _aligned_zeros(n_in)  # the pads of the first pass are zeros
    B = _aligned_empty(n_out + 1)
    B[n_out] = 0.0  # the zero slot
    _scatter(coefficients, first, X)  # X[first] = coefficients
    threads = nb.get_num_threads()
    pooled = threads > 1 and n_in + n_out >= POOL_MIN
    for p in range(len(blocks)):
        if p > 0:
            _gather(B, between[p - 1], X)  # the inputs of the pass: X[:len(between)] = B[between]
        if pooled:
            _products(V, X, B, blocks[p], threads)
            continue
        for a, b, inp, out, width in blocks[p]:
            Xa = X[inp : inp + a * width].reshape(a, width)
            Bb = B[out : out + b * width].reshape(b, width)
            np.matmul(V[:b, :a], Xa, out=Bb)
    values = np.empty(len(final), dtype=np.float64)
    _gather(B, final, values)  # values = B[final]
    return values


# Private functions


def _products(
    V: np.ndarray, X: np.ndarray, B: np.ndarray, blocks: np.ndarray, threads: int
) -> None:
    """O(S n), S = size of the larger buffer

    The products of one pass, cut into pieces of about PIECE entries (whole columns) that
    a pool of `threads` threads works off. Every thread calls BLAS, which threads on its
    own: on wide blocks out of cache this was measured faster than BLAS alone.
    """

    def product(piece: tuple) -> None:
        a, b, inp, out, width, c0, c1 = piece
        Xa = X[inp : inp + a * width].reshape(a, width)
        Bb = B[out : out + b * width].reshape(b, width)
        np.matmul(V[:b, :a], Xa[:, c0:c1], out=Bb[:, c0:c1])

    pieces = []
    for a, b, inp, out, width in blocks.tolist():
        columns = max(ALIGN, int(PIECE / (a + b)) // ALIGN * ALIGN)
        for c0 in range(0, width, columns):
            pieces.append((a, b, inp, out, width, c0, min(c0 + columns, width)))
    key = (os.getpid(), threads)  # a pool does not survive a fork
    if key not in _POOL:
        _POOL[key] = ThreadPoolExecutor(threads)
    futures = [_POOL[key].submit(product, piece) for piece in pieces]
    for future in futures:
        future.result()


def _cube_plan(A: np.ndarray, V: np.ndarray, lobatto: np.ndarray, side: int) -> dict:
    """O(m|A|)

    The plan of the cosine transform: the coefficient with the index k has the slot k in
    the cube of `side` points per direction, the value at the node with the index i the
    slot (lobatto[i_0], ..., lobatto[i_{m-1}]).
    """
    N, m = A.shape
    dtype = np.int32 if side**m < 2**31 - 1 else np.int64
    first = np.zeros(N, dtype=np.int64)
    final = np.zeros(N, dtype=np.int64)
    for d in range(m):
        first = first * side + A[:, d]
        final = final * side + lobatto[A[:, d]]
    return {
        "V": V,
        "blocks": (),
        "n_in": side**m,
        "n_out": 0,
        "first": first.astype(dtype),
        "between": (),
        "final": final.astype(dtype),
        "cube": (side,) * m,
    }


def _cube_eval(
    coefficients: np.ndarray,
    first: np.ndarray,
    final: np.ndarray,
    cube: Tuple[int, ...],
    n1: int,
) -> np.ndarray:
    """O(m S log S), S = size of the cube

    The evaluation by cosine transforms over all directions; `n1` is the number of
    coefficient indices per direction.
    """
    m = len(cube)
    h = cube[0] - 1
    X = _aligned_zeros((h + 1) ** m)
    _scatter(coefficients, first, X)  # X[first] = coefficients
    X = X.reshape(cube)
    # along one direction the DCT-I of (2 c_0, c_1, ..., c_{h-1}, 2 c_h) is twice the
    # values of sum_k c_k T_k at the Lobatto points cos(i pi / h)
    for d in range(m):
        face = [slice(None)] * m
        for end in (0, h):
            face[d] = end
            X[tuple(face)] *= 2.0
    # direction d = m - 1, ..., 0 on the slab that holds coefficients: the directions
    # below d are not transformed yet, their indices from n1 on are zeros
    workers = nb.get_num_threads()
    for d in range(m - 1, -1, -1):
        slab = (slice(0, n1),) * d
        Y = scipy.fft.dct(X[slab], type=1, axis=d, overwrite_x=True, workers=workers)
        if not np.shares_memory(Y, X):
            X[slab] = Y
    values = np.empty(len(final), dtype=np.float64)
    _gather_scaled(X.reshape(-1), final, values, 0.5**m)  # values = 0.5^m X[final]
    return values


@njit(parallel=PARALLEL)
def _gather_scaled(src: np.ndarray, idx: np.ndarray, dst: np.ndarray, factor: float) -> None:
    """O(len(idx))

    dst[: len(idx)] = factor * src[idx], from `SERIAL` entries on in parallel.
    """
    if idx.shape[0] < SERIAL:
        for i in range(idx.shape[0]):
            dst[i] = factor * src[idx[i]]
    else:
        for i in prange(idx.shape[0]):
            dst[i] = factor * src[idx[i]]


def _aligned_empty(n: int) -> np.ndarray:
    """O(1)

    n uninitialised entries starting on a cache line (64 bytes), as `_aligned_zeros`.
    """
    buf = np.empty(n + 8, dtype=np.float64)
    off = (-buf.ctypes.data % 64) // 8
    return buf[off : off + n]


def _codes(A: np.ndarray, axes: Sequence[int], n1: int) -> np.ndarray:
    """O(|A|) per axis

    One integer per row of `A`, from its coordinates `axes` as digits in base `n1`: sorted
    like the rows.
    """
    code = np.zeros(len(A), dtype=np.int64)
    for axis in axes:
        code = code * n1 + A[:, axis]
    return code


def _bucket_lengths(
    lengths: np.ndarray, weights: np.ndarray, penalty: float, slope: float
) -> np.ndarray:
    """O(K^2), K = number of lengths

    Padded length of each of the sorted distinct `lengths`. They are cut into ranges, each
    padded to its longest length, such that the sum of ``weight * padded length`` over the
    lengths plus ``penalty + slope * padded length`` per range is the least possible.
    """
    K = len(lengths)
    cs = np.r_[0.0, np.cumsum(weights)]
    ### best[j]: least cost of the first j lengths, its last range is lengths[arg[j]:j]
    best = np.zeros(K + 1)
    arg = np.zeros(K + 1, dtype=np.int64)
    for j in range(1, K + 1):
        v = best[:j] + (cs[j] - cs[:j] + slope) * lengths[j - 1] + penalty
        i = int(np.argmin(v))
        best[j], arg[j] = v[i], i
    ###
    tops = np.empty(K, dtype=np.int64)
    j = K
    while j > 0:
        i = arg[j]
        tops[i:j] = lengths[j - 1]
        j = i
    return tops


def _buckets(
    lengths: np.ndarray, work: float, penalty: float, slope: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """O(R log R + K^2), R = number of rows, K = number of distinct lengths

    Buckets of the rows with the given lengths, `work` multiply-adds per unit of length
    and row, `penalty` and `slope` as in `_bucket_lengths`: the bucket of every row, its
    rank among the rows of its bucket, and per bucket its padded length and its number of
    rows."""
    u, inverse, count = np.unique(lengths, return_inverse=True, return_counts=True)
    tops = _bucket_lengths(u, count * work, penalty, slope)
    top, bucket_of_u = np.unique(tops, return_inverse=True)
    bucket = bucket_of_u.ravel()[inverse.ravel()]
    rows = np.bincount(bucket, minlength=len(top)).astype(np.int64)
    order = np.argsort(bucket, kind="stable")  # the rows, bucket by bucket
    first = np.cumsum(rows) - rows
    rank = np.empty(len(bucket), dtype=np.int64)
    rank[order] = np.arange(len(bucket), dtype=np.int64) - first[bucket[order]]
    return bucket, rank, top.astype(np.int64), rows


def _pass_layout(a: np.ndarray, b: np.ndarray, penalty: float) -> dict:
    """O(R log R + K^2), R = number of rows, K = number of distinct lengths

    Layout of one pass from the lengths `a` of its lo and `b` of its hi. The block of
    the buckets (qa, qb) has the rows (lo, hi) of these buckets as columns, lo first: its
    input (a, width) starts at inp[qa, qb] of the input buffer, its output (b, width) at
    out[qa, qb] of the output buffer."""
    # a block (a, b) costs penalty + SLOT * a * b on top of its products. One more bucket
    # of lo is one more block for every bucket of hi, and conversely; the two sets of
    # buckets are found in turns, and four rounds settled them in every case tried
    n_qb, sum_b = 1, float(b.max())
    for _ in range(4):
        qa, ra, top_a, rows_a = _buckets(a, float(b.sum()), penalty * n_qb, SLOT * sum_b)
        n_qa, sum_a = len(top_a), float(top_a.sum())
        qb, rb, top_b, rows_b = _buckets(b, float(a.sum()), penalty * n_qa, SLOT * sum_a)
        n_qb, sum_b = len(top_b), float(top_b.sum())
    # rounded up to a multiple of ALIGN columns, so that every row of a block starts on a
    # cache line; the columns added are pads
    width = -(-np.outer(rows_a, rows_b).astype(np.int64) // ALIGN) * ALIGN
    in_size = top_a[:, None] * width
    out_size = top_b[None, :] * width
    inp = (np.cumsum(in_size) - in_size.ravel()).reshape(width.shape)
    out = (np.cumsum(out_size) - out_size.ravel()).reshape(width.shape)
    blocks = [
        (top_a[i], top_b[j], inp[i, j], out[i, j], width[i, j])
        for i in range(len(top_a))
        for j in range(len(top_b))
    ]
    return {
        "qa": qa, "ra": ra, "qb": qb, "rb": rb, "rows_b": rows_b, "width": width,
        "inp": inp, "out": out, "n_in": int(in_size.sum()), "n_out": int(out_size.sum()),
        "blocks": np.array(blocks, dtype=np.int64).reshape(-1, 5),
    }


def _slots(P: dict, ilo: np.ndarray, k: np.ndarray, ihi: np.ndarray, output: bool) -> np.ndarray:
    """O(len(k))

    Slots of the inputs (lo, k, hi) of the pass `P` in the input buffer, or of its
    outputs (lo, i, hi), with i given as `k`, in the output buffer."""
    qa, qb = P["qa"][ilo], P["qb"][ihi]
    column = P["ra"][ilo] * P["rows_b"][qb] + P["rb"][ihi]
    start = (P["out"] if output else P["inp"])[qa, qb]
    return start + k * P["width"][qa, qb] + column
