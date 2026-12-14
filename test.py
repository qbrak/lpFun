import lpfun
import pytest
import numpy as np
from itertools import product

# Parameters

ms = [1, 2, 3, 4, 5, 6]
ps = [1.0, 2.0, np.inf]
bases = ["newton", "chebyshev", "legendre"]
precomputation = [True, False]
m_p_ba_pr = list(product(ms, ps, bases, precomputation))
NS = [4, 5, 6, 7, 8]


# Tests


@pytest.mark.parametrize("m", ms)
def test_tube_absolute_degree(m: int):
    for n in NS:
        A = lpfun.core.set.lp_set(m, n, 1.0)
        tube = lpfun.core.set.lp_tube(A, m, n, 1.0)
        tube_sum = np.sum(tube)
        cardinality = lpfun.utils.binomial(n + m, m)
        assert tube_sum == cardinality


@pytest.mark.parametrize("m", ms)
def test_tube_euclidean_degree(m: int):
    for n in NS:
        A = lpfun.core.set.lp_set(m, n, 2.0)
        tube = lpfun.core.set.lp_tube(A, m, n, 2.0)
        tube_sum = np.sum(tube)
        cardinality = len(
            [
                point
                for point in product(range(n + 1), repeat=m)
                if np.linalg.norm(point) <= n
            ]
        )
        assert tube_sum == cardinality


@pytest.mark.parametrize("m, p, ba, pr", m_p_ba_pr)
def test_interp_eval(m: int, p: float, ba: str, pr: bool):
    for n in NS:
        fun = lpfun.Function(
            m,
            n,
            p,
            basis=ba,
            precomputation=pr,
            precompilation=False,
            report=False,
        )
        function_values = np.random.rand(len(fun))
        reconstruction = fun.eval(fun.interp(function_values))
        eps = np.linalg.norm(reconstruction - function_values)
        assert eps < 1e-8


@pytest.mark.parametrize("m, p, ba, pr", m_p_ba_pr)
def test_diff(m: int, p: float, ba: str, pr: bool):
    for n in NS:
        fun = lpfun.Function(
            m,
            n,
            p,
            basis=ba,
            precomputation=pr,
            precompilation=False,
            report=False,
        )

        def f(x):
            val = 0.0
            for j in range(m):
                val += (j + 1) * x[j] ** (n - 1)
            return val

        def df(dim, order, x):
            c = dim + 1

            if order == 0:
                return f(x)

            if order == 1:
                return c * (n - 1) * x[dim] ** (n - 2)

            elif order == 2:
                return c * (n - 1) * (n - 2) * x[dim] ** (n - 3)

            elif order == 3:
                return c * (n - 1) * (n - 2) * (n - 3) * x[dim] ** (n - 4)

        function_values = np.array([f(x) for x in fun.grid])
        coeffs = fun.interp(function_values)

        for order in [0, 1, 2, 3]:
            for dim in range(m):
                dx_function_values = np.array([df(dim, order, x) for x in fun.grid])

                dx_reconstruction = (
                    fun.eval(coeffs)
                    if order == 0
                    else fun.eval(fun.diff(coeffs, dim, order))
                )

                eps = np.linalg.norm(dx_reconstruction - dx_function_values)
                assert eps < 1e-6


@pytest.mark.parametrize("m, p, ba, pr", m_p_ba_pr)
def test_diffT(m: int, p: float, ba: str, pr: bool):
    for n in NS:
        fun = lpfun.Function(
            m,
            n,
            p,
            basis=ba,
            precomputation=pr,
            precompilation=False,
            report=False,
        )

        for order in [1, 2, 3]:
            for dim in range(m):
                x = np.random.randn(len(fun))
                y = np.random.randn(len(fun))

                Dx = fun.diff(x, dim, order)
                DTx = fun.diffT(y, dim, order)

                lhs = np.dot(Dx, y)
                rhs = np.dot(x, DTx)

                eps = np.abs(lhs - rhs)
                assert eps < 1e-6


@pytest.mark.parametrize("m, p, ba, pr", m_p_ba_pr)
def test_call(m: int, p: float, ba: str, pr: bool):
    for n in NS:
        fun = lpfun.Function(
            m,
            n + 1,
            p,
            basis=ba,
            precomputation=pr,
            precompilation=False,
            report=False,
        )

        def f(x):
            return np.sum(x**3)

        function_values = np.array([f(x) for x in fun.grid])
        coeffs = fun.interp(function_values)
        points = np.random.rand(10, m)
        function_value = np.array([f(x) for x in points])
        reconstruction = fun(coeffs, points)
        eps = np.max(np.abs(reconstruction - function_value))
        assert eps < 1e-6


# Chebyshev basis on the Chebyshev-Lobatto points: the exact-angle Vandermonde matrix

KW = dict(precompilation=False, report=False)


def _lidx(x: np.ndarray) -> np.ndarray:
    """Lobatto indices of the (reordered) Chebyshev-Lobatto points x = cos(l pi / n)."""
    n = len(x) - 1
    return np.rint(np.arccos(np.clip(x, -1, 1)) * n / np.pi).astype(np.int64)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 12, 32, 33, 100])
def test_chebyshev2lagrange_lobatto(n: int):
    x = lpfun.basis.nodes.cheb2nd_nodes(n + 1)
    x = x[lpfun.core.grid.get_leja_order(x)]
    lidx = _lidx(x)
    V = lpfun.basis.vander.chebyshev2lagrange_lobatto(lidx, n)
    k = np.arange(n + 1)
    # reference: angles reduced to [0, pi] in integers, then one cosine
    r = np.outer(lidx, k) % (2 * n)
    r = np.where(r > n, 2 * n - r, r)
    np.testing.assert_allclose(V, np.cos(r * np.pi / n), rtol=0, atol=5e-16)
    np.testing.assert_allclose(V, lpfun.basis.vander.chebyshev2lagrange(x), rtol=0, atol=1e-13 * max(1, n / 8))


@pytest.mark.parametrize("n", list(range(1, 41)) + [64, 100, 257])
def test_lobatto_detection(n: int):
    # the Chebyshev nodes in Leja order are detected as the Chebyshev-Lobatto points
    fun = lpfun.Function(1, n, basis="chebyshev", nodes=lpfun.basis.nodes.cheb2nd_nodes, **KW)
    lidx = lpfun.function._lobatto_indices(fun.nodes)
    assert lidx is not None and np.array_equal(np.sort(lidx), np.arange(n + 1))
    assert np.array_equal(fun.nodes, np.cos(lidx * np.pi / n))


def test_lobatto_detection_negative():
    detect = lpfun.function._lobatto_indices
    # degree 0: a single node, nothing to detect
    assert detect(np.zeros(1)) is None
    # Leja nodes are Lobatto points of a finer grid (cos(k pi / 24999)), not of degree n
    assert detect(lpfun.basis.nodes.leja_nodes(10)) is None
    # Chebyshev points of the first kind
    assert detect(np.cos((2 * np.arange(10) + 1) * np.pi / 20)) is None
    # perturbed Lobatto points beyond the tolerance (1e-15): the factors would be those of the
    # exact points while the grid is perturbed
    for eps in (1e-9, 1e-12):
        assert detect(lpfun.basis.nodes.cheb2nd_nodes(10) * (1 - eps)) is None
    # the same points from another formula are accepted
    assert detect(np.sin(np.pi / 2 - np.arange(10) * np.pi / 9)) is not None


NODES = [lpfun.basis.nodes.leja_dyadic_nodes, lpfun.basis.nodes.cheb2nd_nodes]


@pytest.mark.parametrize("m, n, p, nodes", list(product([1, 2, 3, 4], [1, 4, 7, 8], ps, NODES)))
def test_chebyshev_roundtrip(m: int, n: int, p: float, nodes):
    # Chebyshev basis on Chebyshev-Lobatto nodes (exact-angle factors): eval inverts interp
    rng = np.random.default_rng(1)
    for pr in precomputation:
        fun = lpfun.Function(m, n, p, nodes=nodes, basis="chebyshev", precomputation=pr, **KW)
        f = rng.uniform(-1, 1, len(fun))
        np.testing.assert_allclose(fun.eval(fun.interp(f)), f, rtol=0, atol=1e-12)


@pytest.mark.parametrize("n", [5, 16, 40])
def test_lu_1d_exact_vs_dense(n: int):
    # 1D: interp equals the dense solve with the exact-node Vandermonde to ~eps*cond
    cheb = dict(basis="chebyshev", nodes=lpfun.basis.nodes.cheb2nd_nodes)
    probe = lpfun.Function(1, n, **cheb, **KW)
    lidx = _lidx(probe.nodes)
    V = np.cos((np.outer(lidx, np.arange(n + 1)) % (2 * n)) * np.pi / n)
    f = np.random.default_rng(n).uniform(-1, 1, n + 1)
    c_dense = np.linalg.solve(V, f)
    for pr in precomputation:
        fun = lpfun.Function(1, n, precomputation=pr, **cheb, **KW)
        np.testing.assert_allclose(fun.interp(f), c_dense, rtol=0, atol=1e-13 * np.abs(c_dense).max())


# Leja ordering: deterministic tie-breaking, no underflow for large node sets

LEJA_ORDER_REFERENCE = {
    9: [0, 8, 4, 2, 6, 3, 5, 1, 7],
    17: [0, 16, 8, 5, 12, 3, 10, 14, 6, 2, 11, 7, 13, 4, 9, 1, 15],
    33: [0, 32, 16, 10, 23, 6, 27, 19, 13, 4, 25, 21, 8, 29, 14, 2, 18, 30, 11, 5, 24, 17, 9, 28, 3, 22, 15, 26, 7, 12, 20, 1, 31],
}


@pytest.mark.parametrize("n", sorted(LEJA_ORDER_REFERENCE))
def test_leja_order_deterministic(n: int):
    x = lpfun.basis.nodes.cheb2nd_nodes(n)
    order = lpfun.core.grid.get_leja_order(x)
    assert list(order) == LEJA_ORDER_REFERENCE[n]
    # ties between x and -x are broken towards the larger node
    assert x[order[3]] > 0


def test_leja_order_no_underflow():
    # the raw product of distances underflows after ~1000 picks on this grid,
    # after which a naive implementation degenerates into ascending array order
    x = lpfun.basis.nodes.cheb2nd_nodes(25_000)
    order = lpfun.core.grid.get_leja_order(x, limit=2000)
    assert len(np.unique(order)) == 2000
    assert not np.all(np.diff(order[1100:]) > 0)


def test_leja_order_large_degree_interp():
    # beyond ~1082 nodes the old ordering degenerated and the (non-pivoted) LU of the
    # Vandermonde matrix blew up: at n = 1500 the 1D interp error was ~1e18
    n = 1500
    fun = lpfun.Function(
        1, n, basis="chebyshev", nodes=lpfun.basis.nodes.cheb2nd_nodes, precompilation=False, report=False
    )
    lidx = np.rint(np.arccos(fun.nodes) * n / np.pi).astype(np.int64)
    V = np.cos((np.outer(lidx, np.arange(n + 1)) % (2 * n)) * np.pi / n)  # T_k at the exact nodes
    c = np.random.default_rng(n).uniform(-1, 1, n + 1)
    assert np.abs(fun.interp(V @ c) - c).max() <= 5e-12


# Leja dyadic nodes: the default, nested, kept in their own order


def _dyadic_lidx(n: int):
    """Lobatto indices and Lobatto degree of the first n + 1 Leja dyadic nodes."""
    level = lpfun.basis.nodes.leja_dyadic_level(n + 1)
    return lpfun.core.grid.get_leja_dyadic_order(level)[: n + 1], 1 << level


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 100, 129])
def test_leja_dyadic_nodes(n: int):
    x = lpfun.basis.nodes.leja_dyadic_nodes(n)
    assert len(np.unique(x)) == n
    # nested: the nodes for n are the first nodes for every larger n
    np.testing.assert_array_equal(x, lpfun.basis.nodes.leja_dyadic_nodes(2 * n + 3)[:n])
    # the first 2^j + 1 nodes are the Chebyshev-Lobatto grid of degree 2^j
    j = 0
    while (1 << j) + 1 <= n:
        grid = np.cos(np.arange((1 << j) + 1) * np.pi / (1 << j))
        np.testing.assert_allclose(np.sort(x[: (1 << j) + 1]), np.sort(grid), rtol=0, atol=1e-15)
        j += 1
    # Leja inside a level: every new node maximises the product of distances to its
    # predecessors among the nodes of its level that are still free
    lidx, degree = _dyadic_lidx(n - 1)
    for i in range(3, n):
        step = lidx[i] & -lidx[i]  # the level of node i: odd multiples of step
        free = np.setdiff1d(np.arange(step, degree, 2 * step), lidx[:i])
        score = [np.sum(np.log(np.abs(np.cos(l * np.pi / degree) - x[:i]))) for l in free]
        assert np.sum(np.log(np.abs(x[i] - x[:i]))) >= max(score) - 1e-9


@pytest.mark.parametrize("n", [1, 2, 5, 12, 16, 33, 100])
def test_default_nodes(n: int):
    # the default nodes are the Leja dyadic nodes, in their own order
    fun = lpfun.Function(1, n, basis="chebyshev", **KW)
    np.testing.assert_array_equal(fun.nodes, lpfun.basis.nodes.leja_dyadic_nodes(n + 1))
    np.testing.assert_array_equal(fun.leja_order, np.arange(n + 1))
    # 1D: interp equals the dense solve with the Vandermonde matrix of the exact nodes
    lidx, degree = _dyadic_lidx(n)
    V = np.cos((np.outer(lidx, np.arange(n + 1)) % (2 * degree)) * np.pi / degree)
    f = np.random.default_rng(n).uniform(-1, 1, n + 1)
    c_dense = np.linalg.solve(V, f)
    np.testing.assert_allclose(fun.interp(f), c_dense, rtol=0, atol=1e-13 * np.abs(c_dense).max())


@pytest.mark.parametrize("m, p, ba", list(product([1, 2, 3], ps, bases)))
def test_embed_default_nodes(m: int, p: float, ba: str):
    # nested grids: every degree embeds into every larger one
    small = lpfun.Function(m, 5, p, basis=ba, **KW)
    large = lpfun.Function(m, 11, p, basis=ba, **KW)
    idx = small.embed(large)
    np.testing.assert_array_equal(large.grid[idx], small.grid)
    coeffs = np.random.default_rng(m).uniform(-1, 1, len(small))
    coeffs_large = np.zeros(len(large))
    coeffs_large[idx] = coeffs
    np.testing.assert_allclose(large.eval(coeffs_large)[idx], small.eval(coeffs), rtol=0, atol=1e-11)


# BLAS backend of the univariate DDS transforms

BLAS_NS = [1, 4, 7]


@pytest.mark.parametrize("m, n, p, ba, pr", list(product([2, 3, 4, 5], BLAS_NS, ps, bases, precomputation)))
def test_function_blas(m: int, n: int, p: float, ba: str, pr: bool):
    rng = np.random.default_rng(0)
    kwargs = dict(basis=ba, transform="udds", precomputation=pr, precompilation=False, report=False)
    fun_blas = lpfun.Function(m, n, p, backend="blas", **kwargs)
    fun_tube = lpfun.Function(m, n, p, backend="tube", **kwargs)
    assert fun_blas._backend == "blas"
    values = rng.random(len(fun_blas))
    coeffs = rng.random(len(fun_blas))
    # the GEMMs sum in a different order than the tube kernels; entries can cancel to
    # well below the vector's scale (|eval| ~ 1e3 at m = 5), so atol scales with it
    for got, ref in ((fun_blas.interp(values), fun_tube.interp(values)), (fun_blas.eval(coeffs), fun_tube.eval(coeffs))):
        np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12 * max(1.0, np.abs(ref).max()))
    # round trip
    np.testing.assert_allclose(fun_blas.eval(fun_blas.interp(values)), values, rtol=0, atol=1e-10)


def test_function_blas_precompilation():
    fun = lpfun.Function(3, 6, 2.0, backend="blas", report=False)
    values = np.random.default_rng(1).random(len(fun))
    np.testing.assert_allclose(fun.eval(fun.interp(values)), values, rtol=0, atol=1e-10)


def test_function_blas_invalid_backend():
    with pytest.raises(ValueError):
        lpfun.Function(2, 3, backend="lapack", precompilation=False, report=False)


@pytest.mark.parametrize("m, p, ba", list(product([2, 3, 4, 5], ps, bases)))
def test_diff_blas(m: int, p: float, ba: str):
    # the BLAS backend also differentiates, in every dimension: same results as tube-wise
    kw = dict(basis=ba, precompilation=False, report=False)
    fun_blas = lpfun.Function(m, 7, p, backend="blas", **kw)
    fun_tube = lpfun.Function(m, 7, p, backend="tube", **kw)
    x = np.random.default_rng(m).uniform(-1, 1, len(fun_blas))
    for dim, order in product(range(m), [1, 2, 3]):
        for T in ("diff", "diffT"):
            got, ref = getattr(fun_blas, T)(x, dim, order), getattr(fun_tube, T)(x, dim, order)
            np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10 * max(1.0, np.abs(ref).max()))


@pytest.mark.parametrize("pr, be", list(product(precomputation, ["tube", "blas"])))
def test_function_state(pr: bool, be: str):
    # both backends keep the same state: the plan and the dense triangular factors in the
    # order of application, each with its flag "lower triangular"
    kw = dict(backend=be, precomputation=pr, precompilation=False, report=False)
    g = lpfun.Function(3, 5, basis="chebyshev", **kw)
    assert set(g._plan) == {"m", "backend", "buckets", "padpos", "between", "final", "serial"}
    assert g._plan["backend"] == be and g._plan["m"] == 3
    assert len(g._eval_factors) == len(g._interp_factors) == 2
    assert g._eval_lower == (False, True) and g._interp_lower == (True, False)
    assert g._interp_solve == (not pr)
    newton = lpfun.Function(3, 5, **kw)
    assert len(newton._eval_factors) == len(newton._interp_factors) == 1
    assert newton._eval_lower == newton._interp_lower == (True,)
    assert len(g._Dx) == len(g._Dx_T) == 3 and g._Dx_lower == (False,) and g._Dx_T_lower == (True,)
    assert be in repr(g)


@pytest.mark.parametrize("m, n, p", [(1, 9, 2.0), (2, 12, 1.0), (3, 7, 2.0), (4, 5, np.inf), (5, 4, 0.5)])
def test_tube_layout(m: int, n: int, p: float):
    """With backend="tube" every tube is a bucket of its own: nothing is padded, the layout
    is the vector itself and the gather between two directions is the transposition."""
    fun = lpfun.Function(m, n, p, backend="tube", precompilation=False, report=False)
    plan, N = fun._plan, len(fun)
    assert np.array_equal(plan["buckets"][:, 0], fun._T)
    assert np.array_equal(plan["buckets"][:, 1], fun._cs_T[:-1])
    assert np.all(plan["buckets"][:, 2] == 1)
    assert np.array_equal(plan["padpos"], np.arange(N)) and len(plan["between"]) == N
    assert np.array_equal(plan["between"], plan["final"])
    assert np.array_equal(plan["between"][fun._pi], np.arange(N))  # the inverse of pi


@pytest.mark.parametrize("m, n, ba, pr", list(product([1, 2, 3, 5], [3, 9], ["newton", "chebyshev"], precomputation)))
def test_tube_serial_kernels(m: int, n: int, ba: str, pr: bool):
    """The tube-wise kernels on one thread give the results of the parallel ones bit for
    bit; a single tube and small problems take them, the BLAS backend never."""
    from lpfun.core import transform as tr
    kw = dict(basis=ba, transform="udds", precomputation=pr, precompilation=False, report=False)
    fun = lpfun.Function(m, n, backend="tube", **kw)
    work = int(np.sum(fun._T.astype(np.int64) ** 2)) // 2
    assert fun._plan["serial"] == (m == 1 or work < tr.SERIAL_TUBES)
    assert tr.transform_plan(fun._T, fun._cs_T, fun._pi, m, "blas")["serial"] is False
    x = np.random.default_rng(n).uniform(-1, 1, len(fun))
    results = []
    for serial in (True, False):
        fun._plan["serial"] = serial
        results.append([fun.interp(x), fun.eval(x), fun.diff(x, m - 1), fun.diffT(x, 0)])
    for a, b in zip(results[0], results[1]):
        np.testing.assert_array_equal(a, b)
    big = lpfun.Function(3, 60, backend="tube", precompilation=False, report=False)
    assert big._plan["serial"] is False


@pytest.mark.parametrize(
    "m, n, p, ba, pr, be",
    list(product([1, 2, 3, 4], [1, 4], [1.0, 2.0, np.inf], bases, precomputation, ["tube", "blas"])),
)
def test_transforms_against_dense(m: int, n: int, p: float, ba: str, pr: bool, be: str):
    """`interp`, `eval`, `diff` and `diffT` against the dense matrices of the operators,
    built entry by entry from the 1D matrices: a reference that shares no code with the
    transforms."""
    kw = dict(basis=ba, backend=be, transform="udds", precomputation=pr, precompilation=False, report=False)
    fun = lpfun.Function(m, n, p, **kw)
    vander = {"newton": "newton2lagrange", "chebyshev": "chebyshev2lagrange", "legendre": "legendre2lagrange"}
    deriv = {"newton": "newton2derivative", "chebyshev": "chebyshev2derivative", "legendre": "legendre2derivative"}
    Vx = getattr(lpfun.basis.vander, vander[ba])(fun.nodes)
    Dx = getattr(lpfun.basis.diff, deriv[ba])(fun.nodes)
    A, N = fun.index_set, len(fun)
    # V[i, j] = prod_d Vx[A[i, d], A[j, d]]: basis function j at grid point i
    V = np.ones((N, N))
    for d in range(m):
        V *= Vx[A[:, d][:, None], A[:, d][None, :]]
    x = np.random.default_rng(m * 10 + n).uniform(-1, 1, N)
    scale = np.abs(V).sum(axis=1).max()
    np.testing.assert_allclose(fun.eval(x), V @ x, rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(fun.interp(V @ x), x, rtol=0, atol=1e-9)
    for dim in range(m):
        # D[i, j] = Dx[A[i, dim], A[j, dim]] where the other coordinates agree, else 0
        others = np.delete(A, dim, axis=1)
        same = np.all(others[:, None, :] == others[None, :, :], axis=2)
        D = np.where(same, Dx[A[:, dim][:, None], A[:, dim][None, :]], 0.0)
        for order, Dk in ((1, D), (2, D @ D), (3, D @ D @ D)):
            tol = 1e-12 * max(1.0, np.abs(Dk).sum(axis=1).max())
            np.testing.assert_allclose(fun.diff(x, dim, order), Dk @ x, rtol=0, atol=tol)
            np.testing.assert_allclose(fun.diffT(x, dim, order), Dk.T @ x, rtol=0, atol=tol)


@pytest.mark.parametrize(
    "m, n, p, ba, pr",
    [(3, 20, 2.0, "chebyshev", True), (3, 16, 1.0, "newton", True), (3, 9, np.inf, "legendre", False),
     (4, 12, 2.0, "chebyshev", False), (4, 9, 1.0, "legendre", True), (5, 8, 2.0, "newton", False),
     (6, 6, 2.0, "chebyshev", True), (2, 60, 0.5, "chebyshev", True), (2, 40, 1.0, "newton", False),
     (2, 48, 2.0, "legendre", True), (2, 30, np.inf, "chebyshev", False)],
)
def test_blas_layout(m: int, n: int, p: float, ba: str, pr: bool):
    """The padded layout: buckets by the DP, aligned blocks, valid index maps; products and
    triangular solves agree with the tube-wise kernels at degrees where the DP takes
    several buckets."""
    from lpfun.core.transform import optimal_bucket_lengths, transform, ALIGN
    kw = dict(basis=ba, precomputation=pr, precompilation=False, report=False)
    fun = lpfun.Function(m, n, p, backend="blas", **kw)
    plan = fun._plan
    N, S, buckets = len(fun), len(plan["between"]), plan["buckets"]
    # the DP's tops cover every tube and are a partition into ranges (padded to the range's
    # longest length); blocks are aligned and tile the buffer
    tops = optimal_bucket_lengths(fun._T)
    assert np.all(tops >= fun._T) and np.all(np.isin(np.unique(tops), fun._T))
    assert plan["m"] == m and len(buckets) == len(np.unique(tops)) <= len(np.unique(fun._T))
    assert np.all(buckets[:, 1:] % ALIGN == 0)
    assert np.array_equal(buckets[:, 1], np.r_[0, np.cumsum(buckets[:, 0] * buckets[:, 2])][:-1])
    assert S == int(np.sum(buckets[:, 0] * buckets[:, 2]))
    assert N <= S <= len(fun._T) * (n + 1) + ALIGN * (n + 1) * len(buckets)
    # every entry has its own slot; the pads read the zero slot; both gathers permute the slots
    padpos = plan["padpos"]
    assert padpos.dtype == np.int32 and plan["between"].dtype == np.int32
    assert len(np.unique(padpos)) == N and padpos.min() >= 0 and padpos.max() < S
    free = np.setdiff1d(np.arange(S), padpos)
    assert np.all(plan["between"][free] == S)
    assert np.array_equal(np.sort(plan["between"][padpos]), np.sort(padpos))
    assert np.array_equal(np.sort(plan["final"]), np.sort(padpos))
    rng = np.random.default_rng(3)
    f = rng.uniform(-1, 1, N)
    ref = lpfun.Function(m, n, p, backend="tube", **kw)
    for got, want in ((fun.interp(f), ref.interp(f)), (fun.eval(f), ref.eval(f))):
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12 * max(1.0, np.abs(want).max()))
    with pytest.raises(ValueError):  # a short input would be read past its end
        transform(fun._eval_factors, fun._eval_lower, f[:-1], **plan)


@pytest.mark.parametrize("size", [1, 1000, 70_000])
def test_gather_scatter(size: int):
    """The gather, scatter and move kernels against numpy, on their serial and parallel paths."""
    from lpfun.core import transform as tr
    assert 1000 < tr.SERIAL < 70_000
    rng = np.random.default_rng(size)
    src, idx = rng.random(size + 5), rng.permutation(size + 5)[:size].astype(np.int32)
    dst = np.full(size + 5, -1.0)
    tr._gather(src, idx, dst)
    assert np.array_equal(dst[:size], src[idx]) and np.all(dst[size:] == -1.0)
    dst = np.full(size + 5, -1.0)
    tr._scatter(src[:size], idx, dst)
    expected = np.full(size + 5, -1.0)
    expected[idx] = src[:size]
    assert np.array_equal(dst, expected)
    idst = rng.permutation(size + 5)[:size]
    dst = np.full(size + 5, -1.0)
    tr._move(src, idx, idst, dst)
    expected = np.full(size + 5, -1.0)
    expected[idst] = src[idx]
    assert np.array_equal(dst, expected)


@pytest.mark.parametrize("m, be", list(product([2, 3, 4], ["tube", "blas"])))
def test_transform_and_itransform(m: int, be: str):
    """`transform` and `itransform` on their own: the identity round-trips bit for bit
    through the gather chain; a lower factor's garbage in the pads never reaches the upper
    factor that follows it."""
    from lpfun.core.transform import transform_plan, transform, itransform
    n = 7
    kw = dict(basis="chebyshev", precompilation=False, report=False)
    fun = lpfun.Function(m, n, 1.0, backend=be, **kw)  # p = 1: many distinct lengths
    other = lpfun.Function(m, n, 1.0, backend="tube" if be == "blas" else "blas", **kw)
    plan = transform_plan(fun._T, fun._cs_T, fun._pi, m, be)
    x = np.random.default_rng(m).uniform(-1, 1, len(fun))
    I = np.eye(n + 1)
    np.testing.assert_array_equal(transform((I,), (True,), x, **plan), x)
    np.testing.assert_array_equal(transform((I, I), (True, False), x, **plan), x)
    np.testing.assert_array_equal(itransform((I,), (True,), x, **plan), x)
    np.testing.assert_array_equal(itransform((I, I), (True, False), x, **plan), x)
    # the factors one at a time and in one call; products with the inverses and solves
    U, L = fun._eval_factors
    inv_L, inv_U = fun._interp_factors
    one_by_one = transform((L,), (True,), transform((U,), (False,), x, **plan), **plan)
    np.testing.assert_allclose(one_by_one, other.eval(x), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(transform((U, L), (False, True), x, **plan), other.eval(x), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(transform((inv_L, inv_U), (True, False), x, **plan), other.interp(x), rtol=1e-10, atol=1e-12)
    solved = itransform((L, U), (True, False), x, **plan)
    np.testing.assert_allclose(solved, other.interp(x), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(transform((U, L), (False, True), solved, **plan), x, rtol=1e-10, atol=1e-12)
    # a single lower factor (the Newton case): the solve against the product with the inverse
    solved = itransform((L,), (True,), x, **plan)
    np.testing.assert_allclose(solved, transform((inv_L,), (True,), x, **plan), rtol=1e-10, atol=1e-12)
    with pytest.raises(ValueError):
        transform_plan(fun._T, fun._cs_T, fun._pi, m, "gemm")


@pytest.mark.parametrize("m, p, be", list(product([2, 3, 4, 5], [1.0, 2.0], ["tube", "blas"])))
def test_dtransform(m: int, p: float, be: str):
    """`dtransform` along every direction, for an upper and a lower triangular matrix,
    against the other backend."""
    from lpfun.core.transform import transform_plan, dtransform
    n = 7
    kw = dict(basis="chebyshev", precompilation=False, report=False)
    fun = lpfun.Function(m, n, p, backend=be, **kw)
    other = lpfun.Function(m, n, p, backend="tube" if be == "blas" else "blas", **kw)
    plan = transform_plan(fun._T, fun._cs_T, fun._pi, m, be)
    x = np.random.default_rng(m).uniform(-1, 1, len(fun))
    D = np.triu(lpfun.basis.diff.chebyshev2derivative(fun.nodes))
    for dim in range(m):
        ref = other.diff(x, dim)
        got = dtransform(D, False, x, fun._permutations[dim], **plan)
        np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11 * np.abs(ref).max())
        ref = other.diffT(x, dim)
        got = dtransform(np.ascontiguousarray(D.T), True, x, fun._permutations[dim], **plan)
        np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11 * np.abs(ref).max())
    with pytest.raises(ValueError):
        dtransform(D, False, x[:-1], fun._permutations[0], **plan)


@pytest.mark.parametrize("call, w0", [(50_000, 32), (50_000, 0), (0, 32), (300, 3), (2_000, 100), (0, 0)])
def test_optimal_bucket_lengths_is_the_exact_minimum(call: int, w0: int):
    """`optimal_bucket_lengths` returns a partition of the sorted lengths into ranges whose modelled
    time, sum of ``call + L^2 (w + w0)``, is the least over all 2^(K-1) such partitions."""
    from itertools import combinations
    from lpfun.core import transform as blas

    def cost(tops, T):
        L, cnt = np.unique(tops, return_counts=True)
        w = -(-cnt // blas.ALIGN) * blas.ALIGN
        return float(np.sum(call + L.astype(float) ** 2 * (w + w0)))

    rng = np.random.default_rng(call + w0)
    for trial in range(6):
        u = np.sort(rng.choice(np.arange(1, 40), size=rng.integers(1, 10), replace=False))
        T = np.repeat(u, rng.integers(1, 60, size=len(u)))[::-1].copy()  # nonincreasing, as in a plan
        tops = blas.optimal_bucket_lengths(T, call=call, w0=w0)
        assert np.all(tops >= T) and np.all(np.isin(tops, u))
        assert np.all(np.diff(tops) <= 0)  # ranges of consecutive lengths
        best = np.inf
        for r in range(len(u)):
            for cuts in combinations(range(1, len(u)), r):
                ends = np.r_[np.array(cuts, dtype=np.int64), len(u)]  # range j ends before u[ends[j]]
                tops_c = u[ends - 1][np.searchsorted(ends, np.searchsorted(u, T), side="right")]
                best = min(best, cost(tops_c, T))
        assert cost(tops, T) == pytest.approx(best, rel=1e-12)


def test_optimal_bucket_lengths_width_term_merges_narrow_buckets(monkeypatch):
    """The pass over the operand, ``L^2 w0`` per bucket, merges buckets of a few columns:
    for m = 2 every length is shared by one or two tubes. The constants come from the
    arguments, else from the module constants at the time of the call."""
    from lpfun.core import transform as blas

    fun = lpfun.Function(2, 300, 2.0, backend="tube", precompilation=False, report=False)
    T = fun._T
    counts = [len(np.unique(blas.optimal_bucket_lengths(T, w0=w0))) for w0 in (0, 32, 10**9)]
    assert counts[0] > counts[1] > counts[2] == 1
    assert blas.W0 == 32 and len(np.unique(blas.optimal_bucket_lengths(T))) == counts[1]
    plans = [blas.transform_plan(T, fun._cs_T, fun._pi, 2, "blas", w0=w0) for w0 in (0, None, 10**9)]
    assert [len(q["buckets"]) for q in plans] == counts
    assert len(blas.transform_plan(T, fun._cs_T, fun._pi, 2, "blas", call=10**12, w0=0)["buckets"]) == 1
    monkeypatch.setattr(blas, "W0", 0)
    assert len(np.unique(blas.optimal_bucket_lengths(T))) == counts[0]
    monkeypatch.setattr(blas, "CALL", 10**12)
    assert len(blas.transform_plan(T, fun._cs_T, fun._pi, 2, "blas")["buckets"]) == 1
    for bad in (dict(call=-1.0), dict(w0=-1.0), dict(w0=float("nan"))):
        with pytest.raises(ValueError):
            blas.optimal_bucket_lengths(T, **bad)


# Evaluation on product sets (transform="product_set")


@pytest.mark.parametrize(
    "m, n, p, ba, penalty",
    list(product([1, 2, 3, 4, 5], [1, 2, 4, 7, 9], [0.5, 1.0, 2.0, np.inf], bases, [None, 0.0])),
)
def test_product_set_eval_against_dense(m: int, n: int, p: float, ba: str, penalty):
    """`eval` with transform="product_set" against the dense matrix of the evaluation, for
    the default buckets and with every length a bucket of its own (penalty = 0), and by
    the cosine transform where the basis allows it."""
    from lpfun.core.product_set import product_set_plan, product_set_eval

    if (n + 1) ** m > 5000:
        pytest.skip("the dense reference is too large")
    fun = lpfun.Function(m, n, p, basis=ba, transform="product_set", **KW)
    vander = {"newton": "newton2lagrange", "chebyshev": "chebyshev2lagrange", "legendre": "legendre2lagrange"}
    Vx = getattr(lpfun.basis.vander, vander[ba])(fun.nodes)
    A = fun.index_set
    V = np.ones((len(A), len(A)))
    for d in range(m):
        V *= Vx[A[:, d][:, None], A[:, d][None, :]]
    x = np.random.default_rng(m * 10 + n).uniform(-1, 1, len(fun))
    scale = np.abs(V).sum(axis=1).max()
    if penalty is None:
        np.testing.assert_allclose(fun.eval(x), V @ x, rtol=0, atol=1e-12 * scale)
        with pytest.raises(ValueError):
            fun.eval(x[:-1])
        # the transform changes eval only
        udds = lpfun.Function(m, n, p, basis=ba, transform="udds", **KW)
        np.testing.assert_array_equal(fun.interp(x), udds.interp(x))
        np.testing.assert_array_equal(fun.diff(x, m - 1), udds.diff(x, m - 1))
    else:
        plan = product_set_plan(A, Vx, penalty)
        assert plan["cube"] == ()
        np.testing.assert_allclose(product_set_eval(x, **plan), V @ x, rtol=0, atol=1e-12 * scale)
        # the inputs of a pass tile the input buffer and its outputs the output buffer,
        # and every row of a block starts on a cache line
        for blocks in plan["blocks"]:
            a, b, inp, out, width = blocks.T
            assert np.array_equal(inp, np.r_[0, np.cumsum(a * width)[:-1]])
            assert np.array_equal(out, np.r_[0, np.cumsum(b * width)[:-1]])
            assert np.all(width % 8 == 0)
            assert np.sum(a * width) <= plan["n_in"] and np.sum(b * width) <= plan["n_out"]
        with pytest.raises(ValueError):
            product_set_plan(A, Vx, cube=True)  # no Lobatto positions
        if ba == "chebyshev":
            lidx, degree = _dyadic_lidx(n)
            level = int(degree).bit_length() - 1
            plan = product_set_plan(A, Vx, lobatto=lidx, level=level, cube=True)
            assert plan["cube"] == (degree + 1,) * m
            np.testing.assert_allclose(product_set_eval(x, **plan), V @ x, rtol=0, atol=1e-12 * scale)


@pytest.mark.parametrize(
    "m, n, p, ba",
    [
        (2, 150, 2.0, "chebyshev"),
        (2, 400, 2.0, "chebyshev"),
        (2, 300, 2.0, "newton"),
        (2, 500, 1.0, "chebyshev"),
        (3, 70, 2.0, "chebyshev"),
        (3, 100, 2.0, "chebyshev"),  # the cube has more points per direction than n + 1
        (3, 128, 2.0, "chebyshev"),
        (3, 40, 1.0, "legendre"),
        (4, 20, 2.0, "chebyshev"),
    ],
)
def test_product_set_eval_large(m: int, n: int, p: float, ba: str):
    # against the univariate DDS evaluation, whichever way the plan takes
    from lpfun.core.product_set import product_set_plan, product_set_eval

    kw = dict(basis=ba, precompilation=False, report=False)
    fun = lpfun.Function(m, n, p, transform="product_set", **kw)
    udds = lpfun.Function(m, n, p, transform="udds", **kw)
    x = np.random.default_rng(n).uniform(-1, 1, len(fun))
    ref = udds.eval(x)
    scale = np.abs(ref).max()
    np.testing.assert_allclose(fun.eval(x), ref, rtol=0, atol=1e-10 * scale)
    if ba == "chebyshev":
        # both ways, each asked for, give the same values
        lobatto, level = fun._dyadic
        values = []
        for cube in (False, True):
            plan = product_set_plan(fun.index_set, fun._Vx, lobatto=lobatto, level=level, cube=cube)
            assert (len(plan["cube"]) > 0) == cube
            values.append(product_set_eval(x, **plan))
        np.testing.assert_allclose(values[0], values[1], rtol=0, atol=1e-12 * scale)


def test_product_set_choice(monkeypatch):
    # the plan takes the cheaper way by its count of multiply-adds
    from lpfun.core import product_set

    fun = lpfun.Function(2, 40, basis="chebyshev", **KW)
    lobatto, level = fun._dyadic
    for cost, cube in ((0.0, True), (np.inf, False)):
        monkeypatch.setattr(product_set, "DCT_COST", cost)
        monkeypatch.setattr(product_set, "DCT_COST_2", cost)
        plan = product_set.product_set_plan(fun.index_set, fun._Vx, lobatto=lobatto, level=level)
        assert (len(plan["cube"]) > 0) == cube
    # without the positions in the grid there is no cosine transform
    assert product_set.product_set_plan(fun.index_set, fun._Vx)["cube"] == ()


def test_product_set_memory(monkeypatch):
    # buffers much larger than |A| are avoided where there is a choice
    from lpfun.core import product_set

    monkeypatch.setattr(product_set, "SMALL", 0.0)
    kw = dict(basis="chebyshev", **KW)
    # n = 40: the cube of 65^2 points holds 3.3 |A| entries, the products 3.0 |A|
    for memory, transform, cube in ((1.0, "udds", False), (3.1, "product_set", False), (3.4, "product_set", True)):
        monkeypatch.setattr(product_set, "MEMORY", memory)
        monkeypatch.setattr(product_set, "DCT_COST_2", 0.0)  # the cube wherever allowed
        fun = lpfun.Function(2, 40, **kw)
        assert fun.transform == transform
        np.testing.assert_allclose(fun.eval(np.ones(len(fun))).max(), len(fun), rtol=1e-12)
        # asked for, the product sets are kept, with the smaller buffers
        fun = lpfun.Function(2, 40, transform="product_set", **kw)
        assert fun.transform == "product_set"
        assert (len(fun._product_set_plan["cube"]) > 0) == cube
        assert product_set.product_set_memory(fun._product_set_plan) <= 3.4 * len(fun)


def test_product_set_plan_checks():
    from lpfun.core.product_set import product_set_plan

    fun = lpfun.Function(2, 8, basis="chebyshev", **KW)
    lobatto, level = fun._dyadic
    with pytest.raises(ValueError):
        product_set_plan(fun.index_set, fun._Vx, cube=True)
    with pytest.raises(ValueError):
        product_set_plan(fun.index_set, fun._Vx, lobatto=lobatto)
    with pytest.raises(ValueError):
        product_set_plan(fun.index_set, fun._Vx, level=level)
    # the indices are coded as integers below 2^63: a thin set in 20 dimensions does not fit
    A = np.zeros((21, 20), dtype=np.int64)
    A[np.arange(1, 21), np.arange(20)] = 10
    with pytest.raises(ValueError):
        product_set_plan(A, np.eye(11))


@pytest.mark.parametrize("cube", [False, True])
def test_product_set_eval_int64(cube: bool):
    # index arrays of 64 bits, as the plan makes them for buffers beyond 2^31 entries
    from lpfun.core.product_set import product_set_plan, product_set_eval

    fun = lpfun.Function(3, 9, basis="chebyshev", **KW)
    lobatto, level = fun._dyadic
    plan = product_set_plan(fun.index_set, fun._Vx, lobatto=lobatto, level=level, cube=cube)
    x = np.random.default_rng(0).uniform(-1, 1, len(fun))
    ref = product_set_eval(x, **plan)
    plan["first"] = plan["first"].astype(np.int64)
    plan["final"] = plan["final"].astype(np.int64)
    plan["between"] = [idx.astype(np.int64) for idx in plan["between"]]
    np.testing.assert_array_equal(product_set_eval(x, **plan), ref)


def test_product_set_pool(monkeypatch):
    # the products of a pass from a pool of threads, in pieces of columns, and serially
    from lpfun.core import product_set

    fun = lpfun.Function(4, 7, basis="newton", transform="product_set", **KW)
    # without the penalty per call the passes have several blocks
    plan = product_set.product_set_plan(fun.index_set, fun._Vx, penalty=0.0)
    assert max(len(blocks) for blocks in plan["blocks"]) > 1
    x = np.random.default_rng(0).uniform(-1, 1, len(fun))
    ref = product_set.product_set_eval(x, **plan)
    monkeypatch.setattr(product_set, "POOL_MIN", 0.0)
    for piece in (5e5, 300.0, 1.0):
        monkeypatch.setattr(product_set, "PIECE", piece)
        # BLAS rounds a piece of a block differently from the whole block
        values = product_set.product_set_eval(x, **plan)
        np.testing.assert_allclose(values, ref, rtol=0, atol=1e-13 * np.abs(ref).max())


def test_product_set_cube_threads():
    # the cosine transform does not depend on the number of threads
    import numba as nb

    from lpfun.core.product_set import product_set_plan, product_set_eval

    fun = lpfun.Function(2, 400, basis="chebyshev", **KW)
    lobatto, level = fun._dyadic
    plan = product_set_plan(fun.index_set, fun._Vx, lobatto=lobatto, level=level, cube=True)
    x = np.random.default_rng(0).uniform(-1, 1, len(fun))
    ref = product_set_eval(x, **plan)
    threads = nb.get_num_threads()
    try:
        for t in sorted({1, min(2, threads), threads}):
            nb.set_num_threads(t)
            np.testing.assert_array_equal(product_set_eval(x, **plan), ref)
    finally:
        nb.set_num_threads(threads)


def test_transform_option():
    cheb2nd = lpfun.basis.nodes.cheb2nd_nodes
    for m in (1, 2, 3, 4, 5):
        for ba in bases:
            # "auto" for p = 2: product sets up to m = 4
            auto = "product_set" if m <= 4 else "udds"
            assert lpfun.Function(m, 5, basis=ba, **KW).transform == auto
            assert lpfun.Function(m, 5, basis=ba, backend="blas", **KW).transform == auto
            # backend="tube" asks for the transform without padded buffers
            assert lpfun.Function(m, 5, basis=ba, backend="tube", **KW).transform == "udds"
            # explicit choices
            assert lpfun.Function(m, 5, basis=ba, transform="udds", **KW).transform == "udds"
            kw = dict(basis=ba, nodes=cheb2nd, transform="product_set", backend="tube")
            assert lpfun.Function(m, 5, **kw, **KW).transform == "product_set"
    # "auto" for thin sets: product sets up to m = 2 only; for p = inf: always
    for m in (1, 2, 3, 4, 5):
        assert lpfun.Function(m, 5, 1.0, **KW).transform == ("product_set" if m <= 2 else "udds")
        assert lpfun.Function(m, 5, np.inf, **KW).transform == "product_set"
    with pytest.raises(ValueError):
        lpfun.Function(2, 5, basis="chebyshev", transform="dct", **KW)
    assert "product_set" in repr(lpfun.Function(2, 5, basis="chebyshev", **KW))


# Refinement of interp


@pytest.mark.parametrize(
    "m, n, p, ba, pr, be",
    list(product([1, 2, 3, 4], [1, 4, 9], [1.0, 2.0, np.inf], bases, precomputation, ["tube", "blas"])),
)
def test_interp_refine(m: int, n: int, p: float, ba: str, pr: bool, be: str):
    kw = dict(basis=ba, backend=be, transform="udds", precomputation=pr, **KW)
    fun = lpfun.Function(m, n, p, **kw)
    ref = lpfun.Function(m, n, p, interpolation="udds_refine", **kw)
    assert (fun.interpolation, ref.interpolation) == ("udds", "udds_refine")
    vander = {"newton": "newton2lagrange", "chebyshev": "chebyshev2lagrange", "legendre": "legendre2lagrange"}
    Vx = getattr(lpfun.basis.vander, vander[ba])(fun.nodes)
    A = fun.index_set
    V = np.ones((len(A), len(A)))
    for d in range(m):
        V *= Vx[A[:, d][:, None], A[:, d][None, :]]
    c = np.random.default_rng(m * 10 + n).uniform(-1, 1, len(fun))
    f = V @ c
    f_before = f.copy()
    plain = fun.interp(f)
    # the layout of the residual is built with the object, and only if it is needed
    assert fun._product_set_plan is None and ref._product_set_plan is not None
    refined = ref.interp(f)
    np.testing.assert_array_equal(f, f_before)
    np.testing.assert_array_equal(ref.eval(c), fun.eval(c))  # eval stays that of "udds"
    # the refined coefficients are those of one more step on the residual of the dense
    # matrix (compared for the Chebyshev basis only: the Newton and Legendre coefficients
    # are determined to the condition number of the interpolation, not to rounding)
    scale = np.abs(V).sum(axis=1).max()
    if ba == "chebyshev":
        step = fun.interp(f - V @ plain)
        np.testing.assert_allclose(refined, plain + step, rtol=0, atol=1e-11 * scale)
    np.testing.assert_allclose(V @ refined, f, rtol=0, atol=1e-12 * scale)


def test_interp_refine_step():
    # the refined coefficients are the plain ones plus the interpolation of the residual
    # of the evaluation on product sets, to the last bit
    from lpfun.core.product_set import product_set_eval

    fun = lpfun.Function(3, 30, basis="chebyshev", transform="udds", **KW)
    ref = lpfun.Function(3, 30, basis="chebyshev", transform="udds",
                         interpolation="udds_refine", **KW)
    f = np.random.default_rng(0).uniform(-1, 1, len(fun))
    plain = fun.interp(f)
    refined = ref.interp(f)
    residual = f - product_set_eval(plain, **ref._product_set_plan)
    assert np.abs(residual).max() > 0.0
    np.testing.assert_array_equal(refined, plain + fun.interp(residual))


@pytest.mark.parametrize(
    "m, n, ba, pr",
    [(1, 300, "chebyshev", True), (1, 300, "chebyshev", False), (2, 150, "chebyshev", True),
     (2, 150, "chebyshev", False), (2, 400, "chebyshev", True), (3, 60, "chebyshev", True),
     (3, 128, "chebyshev", True), (4, 24, "chebyshev", True)],
)
def test_interp_refine_accuracy(m: int, n: int, ba: str, pr: bool):
    # the step brings the residual to rounding level and the coefficients closer, with
    # the residual by matrix products and by cosine transforms (the two largest n)
    kw = dict(basis=ba, transform="product_set", precomputation=pr, **KW)
    fun = lpfun.Function(m, n, **kw)
    c = np.random.default_rng(n).uniform(-1, 1, len(fun))
    f = fun.eval(c)
    plain = fun.interp(f)
    refined = lpfun.Function(m, n, interpolation="udds_refine", **kw).interp(f)
    assert np.abs(fun.eval(refined) - f).max() <= 2e-14 * np.abs(f).max()
    assert np.abs(fun.eval(refined) - f).max() < np.abs(fun.eval(plain) - f).max()
    assert np.abs(refined - c).max() < np.abs(plain - c).max()


def test_interp_refine_every_transform():
    # the refined interp does not depend on the transform of eval
    kw = dict(basis="chebyshev", interpolation="udds_refine", **KW)
    for m in (2, 4):
        fun = lpfun.Function(m, 6, transform="product_set", **kw)
        ref = lpfun.Function(m, 6, transform="udds", **kw)
        f = np.random.default_rng(m).uniform(-1, 1, len(fun))
        np.testing.assert_array_equal(fun.interp(f), ref.interp(f))
    cheb2nd = lpfun.basis.nodes.cheb2nd_nodes
    fun = lpfun.Function(2, 6, nodes=cheb2nd, **kw)  # no cosine transform
    f = np.random.default_rng(0).uniform(-1, 1, len(fun))
    np.testing.assert_allclose(fun.eval(fun.interp(f)), f, rtol=0, atol=1e-13)
    with pytest.raises(ValueError):
        lpfun.Function(2, 6, interpolation="refine", **KW)
    assert "udds_refine" in repr(fun)
    # transform="auto" falls back to "udds" for its memory; the refined interp keeps the plan
    fun = lpfun.Function(4, 20, basis="chebyshev", interpolation="udds_refine", **KW)
    ref = lpfun.Function(4, 20, basis="chebyshev", transform="udds",
                         interpolation="udds_refine", **KW)
    assert fun.transform == "udds"
    f = np.random.default_rng(0).uniform(-1, 1, len(fun))
    np.testing.assert_array_equal(fun.interp(f), ref.interp(f))


# defaults and input checks

KW = dict(precompilation=False, report=False)


@pytest.mark.parametrize("ba", bases)
def test_auto_rule(ba: str):
    for m in range(1, 7):
        assert lpfun.Function(m, 4, basis=ba, **KW).backend == ("tube" if m == 1 else "blas")
    for p in (0.5, 1.0, 2.0, np.inf):  # thin sets included
        assert lpfun.Function(2, 20, p, basis=ba, **KW).backend == "blas"
    assert lpfun.Function(3, 6, 0.5, basis=ba, **KW).backend == "blas"
    # explicit choices are kept
    assert lpfun.Function(4, 5, basis=ba, backend="tube", **KW)._backend == "tube"
    assert lpfun.Function(1, 5, basis=ba, backend="blas", **KW)._backend == "tube"  # a single tube


def test_repr_and_eq():
    g = lpfun.Function(2, 5, basis="chebyshev", **KW)
    u = lpfun.Function(2, 5, basis="chebyshev", backend="tube", **KW)
    assert "blas" in repr(g)
    # the transform changes neither the space nor the meaning of the coefficients
    assert g == u



@pytest.mark.parametrize("T", ["tube", "blas"])
def test_input_length_checked(T: str):
    # a short or long input raises instead of reading past the array on the BLAS path
    fun = lpfun.Function(3, 6, backend=T, **KW)
    for bad in (np.ones(len(fun) - 1), np.ones(len(fun) + 7), np.ones((len(fun), 1))):
        with pytest.raises(ValueError):
            fun.interp(bad)
        with pytest.raises(ValueError):
            fun.eval(bad)
        with pytest.raises(ValueError):
            fun.diff(bad, 0)
        with pytest.raises(ValueError):
            fun.diffT(bad, 0)
    assert fun.interp(list(np.ones(len(fun)))).shape == (len(fun),)


# Slice-correction interpolation (interpolation="sci")


def _sci_reference(B: np.ndarray, g: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Slice-correction interpolation as it is written, in NumPy, with dense corrections
    and solves: the coefficients on the downward closed index set B (rows in any order)
    from the values g."""
    if B.shape[1] == 1:
        L = len(B)
        return np.linalg.solve(V[:L, :L], g[np.argsort(B[:, 0])])[B[:, 0]]
    fibres, fibre = np.unique(B[:, :-1], axis=0, return_inverse=True)
    fibre, last = fibre.ravel(), B[:, -1]
    length = np.bincount(fibre)
    d = length.max()
    at = np.zeros((len(fibres), d), dtype=np.int64)
    at[fibre, last] = np.arange(len(B))
    E = np.zeros((len(fibres), d))  # the values of the fibres at their own nodes
    C = np.zeros((len(fibres), d))  # the coefficients of the fibres
    for j in range(d):
        active, completed = np.flatnonzero(length > j), np.flatnonzero(length <= j)
        g_j = g[at[active, j]]
        if len(completed) > 0:
            z = C[completed] @ V[j, :d]
            M = np.ones((len(active), len(completed)))
            for i in range(B.shape[1] - 1):
                M *= V[fibres[active, i][:, None], fibres[completed, i][None, :]]
            g_j = g_j - M @ z
        E[active, j] = _sci_reference(fibres[active], g_j, V)
        for f in np.flatnonzero(length == j + 1):
            C[f, : j + 1] = np.linalg.solve(V[: j + 1, : j + 1], E[f, : j + 1])
    return C[fibre, last]


def _union_of_boxes(rng, m: int, side: int) -> np.ndarray:
    """A downward closed set in m variables: the union of six boxes with random corners."""
    corners = rng.integers(0, side, size=(6, m))
    grid = np.indices((side,) * m).reshape(m, -1).T
    return grid[np.any(np.all(grid[:, None, :] <= corners[None, :, :], axis=2), axis=1)]


@pytest.mark.parametrize("ba", bases)
def test_sci_against_dense(ba: str):
    vander = {"newton": "newton2lagrange", "chebyshev": "chebyshev2lagrange", "legendre": "legendre2lagrange"}
    cheb2nd = lpfun.basis.nodes.cheb2nd_nodes
    for m, n, p in [(1, 6, 2.0), (2, 0, 2.0), (2, 1, 1.0), (2, 8, 2.0), (2, 7, 1.0), (3, 5, 2.0), (3, 6, 0.5), (3, 3, np.inf), (4, 4, 2.0)]:
        for kw in ({}, {"nodes": cheb2nd} if n >= 1 else {}):
            fun = lpfun.Function(m, n, p, basis=ba, interpolation="sci", **kw, **KW)
            Vx = getattr(lpfun.basis.vander, vander[ba])(fun.nodes)
            A = fun.index_set
            V = np.ones((len(A), len(A)))
            for d in range(m):
                V *= Vx[A[:, d][:, None], A[:, d][None, :]]
            c = np.random.default_rng(m * 10 + n).uniform(-1, 1, len(fun))
            f = V @ c
            f_before = f.copy()
            got = fun.interp(f)
            np.testing.assert_array_equal(f, f_before)
            scale = np.abs(V).sum(axis=1).max()
            np.testing.assert_allclose(V @ got, f, rtol=0, atol=1e-12 * scale)
            np.testing.assert_allclose(fun.eval(got), f, rtol=0, atol=1e-12 * scale)


def test_sci_option():
    # "sci" changes interp alone, for every basis and with every transform of eval
    f = np.random.default_rng(0).uniform(-1, 1, len(lpfun.Function(3, 6, **KW)))
    for ba, tr in product(bases, ("udds", "product_set")):
        fun = lpfun.Function(3, 6, basis=ba, transform=tr, interpolation="sci", **KW)
        ref = lpfun.Function(3, 6, basis=ba, transform=tr, **KW)
        assert (fun.interpolation, fun.transform) == ("sci", tr)
        c = ref.interp(f)
        np.testing.assert_allclose(fun.interp(f), c, rtol=0, atol=1e-12 * np.abs(c).max())
        np.testing.assert_array_equal(fun.eval(c), ref.eval(c))
    with pytest.raises(ValueError):
        lpfun.Function(3, 6, interpolation="slice", **KW)


def test_sci_rows_in_any_order():
    # the plan sorts the indices itself
    from lpfun.core.sci import sci_plan, sci_interp

    fun = lpfun.Function(3, 6, 1.0, basis="chebyshev", transform="udds", **KW)
    A = fun.index_set
    f = np.random.default_rng(0).uniform(-1, 1, len(A))
    ref = sci_interp(f, **sci_plan(A, fun._Vx))
    perm = np.random.default_rng(1).permutation(len(A))
    got = sci_interp(f[perm], **sci_plan(A[perm], fun._Vx))
    np.testing.assert_allclose(got, ref[perm], rtol=0, atol=1e-12 * np.abs(ref).max())


def test_sci_against_reference():
    # the recursion on the tree of the index set against the algorithm as written, and the
    # tree holds few numbers
    from lpfun.core.sci import sci_plan, sci_interp

    rng = np.random.default_rng(3)
    for m, n, p in [(2, 8, 1.0), (3, 6, 2.0), (3, 4, np.inf), (4, 4, 1.0), (5, 3, 2.0)]:
        fun = lpfun.Function(m, n, p, basis="legendre", **KW)
        A, V = fun._A, fun._Vx
        f = rng.uniform(-1, 1, len(A))
        ref = _sci_reference(A, f, V)
        perm = rng.permutation(len(A))
        plan = sci_plan(A[perm], V)
        assert len(plan["tree"][0]) < len(A)
        got = sci_interp(f[perm], **plan)
        np.testing.assert_allclose(got, ref[perm], rtol=0, atol=1e-12 * np.abs(ref).max())


@pytest.mark.parametrize("ba", bases)
def test_sci_factors(monkeypatch, ba: str):
    # the long lengths solved with the factors of V instead of the inverses; in three and
    # more variables only thin sets have inverses of more than one number per index
    from lpfun.core import sci

    monkeypatch.setattr(sci, "SOLVE_MIN", 6)
    monkeypatch.setattr(sci, "SOLVE_MIN_MD", 5)
    rng = np.random.default_rng(4)
    for m, n, p in [(1, 20, 2.0), (2, 30, 2.0), (2, 25, 1.0), (2, 12, np.inf), (3, 14, 0.5), (4, 9, 0.5)]:
        fun = lpfun.Function(m, n, p, basis=ba, transform="udds", **KW)
        A, V = fun._A, fun._Vx
        f = rng.uniform(-1, 1, len(A))
        ref = _sci_reference(A, f, V)
        plan = sci.sci_plan(A, V)
        # the short lengths are inverted, the longer ones while the inverses fit in one
        # number per index (all of them for p = inf in two variables)
        lengths = sci._line_lengths(A)
        assert all(plan["W_off"][L] >= 0 for L in lengths if L < 6)
        assert len(plan["W_flat"]) <= sum(L * L for L in lengths if L < 6) + len(A)
        if p != np.inf:
            assert any(plan["W_off"][L] < 0 for L in lengths)
            assert plan["F"].shape[0] == max(lengths)
        got = sci.sci_interp(f, **plan)
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12 * np.abs(ref).max())


def test_sci_small_sets():
    # single indices, one variable, directions with one node, fibres of length 1, lines
    # along the first or the last axis, against the dense solve; only the lengths of the
    # lines are inverted
    from lpfun.core.sci import sci_plan, sci_interp

    V = lpfun.basis.vander.chebyshev2lagrange(lpfun.basis.nodes.cheb2nd_nodes(7))
    sets = [np.zeros((1, m), dtype=np.int64) for m in (1, 2, 3)]
    sets.append(np.arange(6)[:, None])
    for m in (2, 3):
        for axis in (0, m - 1):
            line = np.zeros((5, m), dtype=np.int64)
            line[:, axis] = np.arange(5)
            sets.append(line)
    # a box with one node in the first or the last direction
    sets.append(np.array(list(product(range(1), range(3), range(4)))))
    sets.append(np.array(list(product(range(3), range(4), range(1)))))
    # all fibres of length 1 (two variables and three)
    sets.append(np.array(list(product(range(5), range(1)))))
    sets.append(np.array(list(product(range(3), range(2), range(1)))))
    # an L shape in three variables: lines of different lengths in every direction
    sets.append(np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 1, 0], [1, 0, 0], [2, 0, 0]]))
    rng = np.random.default_rng(5)
    for A in sets:
        dense = np.ones((len(A), len(A)))
        for d in range(A.shape[1]):
            dense *= V[A[:, d][:, None], A[:, d][None, :]]
        c = rng.uniform(-1, 1, len(A))
        plan = sci_plan(A, V)
        np.testing.assert_allclose(sci_interp(dense @ c, **plan), c, rtol=0, atol=1e-12 * len(A))
        lines = set()
        for d in range(A.shape[1]):
            others = [tuple(np.delete(a, d)) for a in A]
            lines.update(others.count(o) for o in set(others))
        assert {L for L in range(len(plan["W_off"])) if plan["W_off"][L] >= 0} == lines


@pytest.mark.parametrize("ba", bases)
def test_sci_irregular_sets(ba: str):
    # unions of boxes (the fibres terminate at irregular slices) and a set with many long
    # fibres (the terminating fibres are solved with BLAS); the values given stay as they
    # are; a lower triangular V (the Newton basis) is no special case of the kernels
    from lpfun.core.sci import sci_plan, sci_interp

    rng = np.random.default_rng(4)
    V = lpfun.Function(1, 30, basis=ba, **KW)._Vx
    sets = [lpfun.Function(3, 30, 2.0, **KW)._A]
    sets += [_union_of_boxes(rng, m, 9) for m in (2, 3, 4, 5)]
    for A in sets:
        f = rng.uniform(-1, 1, len(A))
        given = f.copy()
        ref = _sci_reference(A, f, V)
        got = sci_interp(f, **sci_plan(A, V))
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12 * np.abs(ref).max())
        assert np.array_equal(f, given)


def test_sci_thin_sets():
    # thin sets, the box of a slice many times larger than the slice: the corrections
    # sweep on the tails of the fibres instead (by products with BLAS and one by one)
    from lpfun.core import sci

    rng = np.random.default_rng(6)
    for m, n, p in [(3, 30, 0.5), (4, 16, 1.0), (5, 10, 1.0), (5, 24, 0.5)]:
        fun = lpfun.Function(m, n, p, basis="chebyshev", **KW)
        A, V = fun._A, fun._Vx
        # the fibres that stay at slice 1, the first with a correction
        fibres, length = np.unique(A[:, :-1], axis=0, return_counts=True)
        stay = fibres[length > 1]
        assert np.prod(stay.max(axis=0) + 1) > sci.TAILS * len(stay)
        f = rng.uniform(-1, 1, len(A))
        ref = _sci_reference(A, f, V)
        got = sci.sci_interp(f, **sci.sci_plan(A, V))
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12 * np.abs(ref).max())


def test_sci_windows(monkeypatch):
    # the completed fibres evaluated for a window of slices at once: windows of one slice,
    # of a few (fibres terminate inside a window and at its ends), and of all slices; and
    # the window set by the share of the memory
    from lpfun.core import sci

    rng = np.random.default_rng(5)
    V = lpfun.Function(1, 30, basis="chebyshev", **KW)._Vx
    sets = [lpfun.Function(3, 30, 2.0, basis="chebyshev", **KW)._A]
    sets.append(lpfun.Function(4, 8, 1.0, basis="chebyshev", **KW)._A)
    sets += [_union_of_boxes(rng, m, 11) for m in (3, 4)]
    for A in sets:
        f = rng.uniform(-1, 1, len(A))
        ref = _sci_reference(A, f, V)
        plan = sci.sci_plan(A, V)
        for window, share in ((1, 1e9), (2, 1e9), (3, 1e9), (8, 1e9), (1000, 1e9), (16, 0.25), (16, 0.01)):
            monkeypatch.setattr(sci, "WINDOW", window)
            monkeypatch.setattr(sci, "WINDOW_SHARE", share)
            got = sci.sci_interp(f, **plan)
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12 * np.abs(ref).max())


def test_sci_inverses():
    # the residual of the Newton-Schulz step without rounding error, against exact rational
    # arithmetic
    from fractions import Fraction
    from lpfun.core.sci import _split_residual

    V = lpfun.Function(1, 40, basis="chebyshev", **KW)._Vx
    for L in (1, 7, 16):
        VL = V[:L, :L]
        X = np.linalg.inv(VL)
        exact = np.empty((L, L))
        for a in range(L):
            for b in range(L):
                s = Fraction(int(a == b))
                for t in range(L):
                    s -= Fraction(VL[a, t]) * Fraction(X[t, b])
                exact[a, b] = float(s)
        got = _split_residual(VL, X)
        np.testing.assert_allclose(got, exact, rtol=0, atol=1e-6 * np.abs(exact).max() + 1e-30)


@pytest.mark.parametrize("ba", ["chebyshev", "legendre"])
def test_sci_two_variables_blas(ba: str):
    # two variables with BLAS_MIN active fibres and more, and fibres as long: the products
    # with the inverses go to BLAS (no other test has 48 fibres in a section)
    from lpfun.core import sci

    rng = np.random.default_rng(7)
    fun = lpfun.Function(2, 60, 1.0, basis=ba, **KW)
    V = fun._Vx
    box = np.array(list(product(range(52), range(50))))
    for A in (fun._A, box):
        length = np.bincount(A[:, 0])
        assert len(length) >= sci.BLAS_MIN and length.max() >= sci.BLAS_MIN
        f = rng.uniform(-1, 1, len(A))
        ref = _sci_reference(A, f, V)
        got = sci.sci_interp(f, **sci.sci_plan(A, V))
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-13 * np.abs(ref).max())


def test_sci_blocks(monkeypatch):
    # more than CHUNK values in the fibres of one length: they are solved and evaluated in
    # several blocks. Fibres of length 1, 2, 3 over three nested squares; the values come
    # from known coefficients (the dense reference would need 200 MB here)
    from lpfun.core import sci

    V = lpfun.Function(1, 99, basis="chebyshev", **KW)._Vx
    length = np.zeros((100, 100), dtype=np.int64)
    length[:, :], length[:70, :70], length[:4, :4] = 1, 2, 3
    assert (length == 1).sum() > sci.CHUNK // 2 and 2 * (length == 2).sum() > sci.CHUNK
    grid = np.indices((100, 100, 3)).reshape(3, -1).T
    A = grid[grid[:, 2] < length[grid[:, 0], grid[:, 1]]]
    at = (A[:, 0], A[:, 1], A[:, 2])
    c = np.random.default_rng(8).uniform(-1, 1, len(A))
    C = np.zeros((100, 100, 3))
    C[at] = c
    f = np.einsum("ia,jb,kc,abc->ijk", V, V, V[:3, :3], C, optimize=True)[at]
    plan = sci.sci_plan(A, V)
    # windows of one slice (the fibres completed before, at the start of a window) and of
    # all three (the fibres that terminate inside a window)
    for share in (sci.WINDOW_SHARE, 1e9):
        monkeypatch.setattr(sci, "WINDOW_SHARE", share)
        got = sci.sci_interp(f, **plan)
        np.testing.assert_allclose(got, c, rtol=0, atol=1e-12)


def test_sci_inverses_accuracy():
    # the stored inverses are improved by the Newton-Schulz step: their residual, without
    # rounding error, is several times smaller than that of the computed inverse
    from lpfun.core import sci

    for ba in ("chebyshev", "legendre"):
        V = lpfun.Function(1, 47, basis=ba, **KW)._Vx
        plan = sci.sci_plan(np.arange(48)[:, None], V)
        W = plan["W_flat"][plan["W_off"][48] :].reshape(48, 48)
        stored = np.abs(sci._split_residual(V, W)).max()
        computed = np.abs(sci._split_residual(V, np.linalg.inv(V))).max()
        assert stored < 0.3 * computed


def test_sci_prefix_solve_accuracy():
    # the refinement step of the solves with the factors: against the solution in exact
    # rational arithmetic, the error is several times smaller than that of the
    # substitutions alone (8 right-hand sides, one elimination)
    from fractions import Fraction
    from lpfun.core import sci

    L, R = 40, 8
    V = lpfun.Function(1, L - 1, basis="chebyshev", **KW)._Vx
    B = np.random.default_rng(9).uniform(-1, 1, (L, R))
    M = [[Fraction(v) for v in row] for row in np.hstack([V, B])]
    for k in range(L):
        for r in range(k + 1, L):
            factor = M[r][k] / M[k][k]
            M[r] = [x - factor * y for x, y in zip(M[r], M[k])]
    exact = np.empty((L, R))
    for k in range(L - 1, -1, -1):
        for t in range(R):
            s = M[k][L + t] - sum(M[k][j] * M[j][L + t] for j in range(k + 1, L))
            M[k][L + t] = s / M[k][k]
            exact[k, t] = float(M[k][L + t])
    F = sci._factors(V)
    plain, refined = B.copy(), B.copy()
    for t in range(R):
        x = plain[:, t].copy()
        sci._substitute(F, x)
        plain[:, t] = x
        x = refined[:, t].copy()
        sci._prefix_solve(F, V, x, np.empty(L))
        refined[:, t] = x
    assert np.linalg.norm(refined - exact) < 0.5 * np.linalg.norm(plain - exact)
    assert np.linalg.norm(refined - exact) < 4e-16 * np.linalg.norm(exact)


def test_sci_factors_thresholds(monkeypatch):
    # SOLVE_MIN holds in one and two variables, SOLVE_MIN_MD in three and more
    from lpfun.core import sci

    monkeypatch.setattr(sci, "SOLVE_MIN", 6)
    monkeypatch.setattr(sci, "SOLVE_MIN_MD", 12)
    for m, n, p, solve_min in [(2, 25, 1.0, 6), (3, 14, 0.5, 12), (3, 20, 0.5, 12)]:
        fun = lpfun.Function(m, n, p, basis="chebyshev", **KW)
        plan = sci.sci_plan(fun._A, fun._Vx)
        lengths = sci._line_lengths(fun._A)
        assert all(plan["W_off"][L] >= 0 for L in lengths if L < solve_min)
        # the inverses of the lengths below 12 do not all fit in one number per index
        assert sum(L * L for L in lengths if L < 12) > len(fun._A)
        assert any(plan["W_off"][L] < 0 for L in lengths if L < 12) == (m == 2)


def test_sci_window_choice(monkeypatch):
    # the window: WINDOW_SHARE numbers per index, at most WINDOW slices, at least one
    from lpfun.core import sci

    seen = []
    work = sci._work

    def spy(off, n, window):
        seen.append(window)
        return work(off, n, window)

    monkeypatch.setattr(sci, "_work", spy)
    V = lpfun.Function(1, 79, basis="chebyshev", **KW)._Vx
    for last, window in [(80, 16), (24, 6), (5, 1), (1, 1)]:
        A = np.array(list(product(range(2), range(2), range(last))))
        sci.sci_interp(np.ones(len(A)), **sci.sci_plan(A, V))
        assert seen[-1] == window


@pytest.fixture
def sci_python(monkeypatch):
    # the kernels of lpfun.core.sci as plain Python: the compiled ones have frozen the
    # constants of the module (BLAS_MIN, BLAS_BLOCK, CHUNK, TAILS), these read them per call
    from lpfun.core import sci

    for name in dir(sci):
        kernel = getattr(sci, name)
        if hasattr(kernel, "py_func"):
            monkeypatch.setattr(sci, name, kernel.py_func)
    return sci


@pytest.mark.parametrize("ba", ["chebyshev", "legendre"])
def test_sci_regimes(sci_python, monkeypatch, ba: str):
    # every regime of the kernels on small sets: loops and BLAS, blocks of a few fibres,
    # corrections on boxes and on tails
    sci = sci_python
    rng = np.random.default_rng(10)
    V = lpfun.Function(1, 8, basis=ba, **KW)._Vx
    sets = [_union_of_boxes(rng, m, 9) for m in (2, 3, 3, 4, 5)]
    sets += [lpfun.Function(m, 8, p, **KW)._A for m, p in [(3, 0.5), (4, 1.0), (4, 2.0)]]
    cases = [(A, rng.uniform(-1, 1, len(A))) for A in sets]
    cases = [(A, f, _sci_reference(A, f, V), sci.sci_plan(A, V)) for A, f in cases]
    tails = []
    correct_tails = sci._correct_tails

    def spy(*args):
        tails.append(1)
        return correct_tails(*args)

    monkeypatch.setattr(sci, "_correct_tails", spy)
    regimes = [
        dict(),
        dict(BLAS_MIN=2, BLAS_BLOCK=1),
        dict(BLAS_MIN=10**9, BLAS_BLOCK=10**9),
        dict(BLAS_BLOCK=1, CHUNK=1, WINDOW_SHARE=1e9),
        dict(BLAS_BLOCK=1, CHUNK=1, WINDOW=1),
        dict(TAILS=0.0, BLAS_BLOCK=1),
        dict(TAILS=0.0, BLAS_BLOCK=10**9),
        dict(TAILS=1e9),
    ]
    for regime in regimes:
        del tails[:]
        with monkeypatch.context() as patch:
            for name, value in regime.items():
                patch.setattr(sci, name, value)
            for A, f, ref, plan in cases:
                got = sci.sci_interp(f, **plan)
                np.testing.assert_allclose(got, ref, rtol=0, atol=1e-13 * np.abs(ref).max())
        if "TAILS" in regime:
            assert (len(tails) > 0) == (regime["TAILS"] == 0.0)


@pytest.mark.parametrize("ba", bases)
@pytest.mark.parametrize("pr", precomputation)
def test_sci_function(ba: str, pr: bool):
    # interpolation="sci" through lpfun.Function: every basis (also the Newton basis, with
    # V lower triangular), with and without precomputed inverses of the factors, which it
    # does not use, against the dense solve
    cheb2nd = lpfun.basis.nodes.cheb2nd_nodes
    cases = [(1, 9, 2.0, {}), (2, 9, 1.0, {}), (3, 6, 2.0, {"nodes": cheb2nd}), (4, 4, np.inf, {})]
    for m, n, p, kw in cases:
        kw = dict(basis=ba, transform="udds", interpolation="sci", precomputation=pr, **kw, **KW)
        fun = lpfun.Function(m, n, p, **kw)
        # no layout of an evaluation on product sets is built for it
        assert fun._sci_plan is not None and fun._product_set_plan is None
        A, Vx = fun.index_set, fun._Vx
        V = np.ones((len(A), len(A)))
        for d in range(m):
            V *= Vx[A[:, d][:, None], A[:, d][None, :]]
        f = np.random.default_rng(11).uniform(-1, 1, len(fun))
        c = np.linalg.solve(V, f)
        got = fun.interp(f)
        np.testing.assert_allclose(got, c, rtol=0, atol=1e-12 * np.abs(c).max())
        np.testing.assert_allclose(fun.eval(got), f, rtol=0, atol=1e-12)


# Cosine transforms in the slice-correction interpolation (need the package rocket-fft)

rocket_fft = pytest.mark.skipif(
    not lpfun.core.sci.ROCKET_FFT, reason="rocket-fft is not installed"
)


@rocket_fft
@pytest.mark.parametrize("N", [1, 2, 3, 4, 5, 6, 9, 10, 17, 33, 34, 100])
def test_sci_fct_grid(N: int):
    from lpfun.core import sci

    M = sci._grid_size(N)
    assert M >= N and M - 1 == 1 << int(np.log2(M - 1)) and (M == 2 or (M - 1) // 2 + 1 < N)
    # the first N default nodes are nodes of the Chebyshev-Lobatto grid of M points
    level = lpfun.basis.nodes.leja_dyadic_level(N)
    lidx = lpfun.core.grid.get_leja_dyadic_order(level)
    lob = sci._grid_positions(lidx, level, N)
    x = lpfun.basis.nodes.leja_dyadic_nodes(M)
    np.testing.assert_allclose(np.cos(lob[:N] * np.pi / (M - 1)), x[:N], rtol=0, atol=1e-15)


sizes = [(1, 1), (1, 9), (9, 1), (5, 5), (7, 12), (12, 7), (33, 33), (20, 70), (70, 20)]


@rocket_fft
@pytest.mark.parametrize("L, K", sizes)
def test_sci_fct_evaluate(L: int, K: int):
    # L coefficients at the first K nodes, by a transform, against the matrix
    from lpfun.core import sci

    size = max(L, K)
    level = lpfun.basis.nodes.leja_dyadic_level(size)
    lidx = lpfun.core.grid.get_leja_dyadic_order(level)
    V = np.cos((np.outer(lidx, np.arange(len(lidx))) % (2 << level)) * np.pi / (1 << level))
    c = np.random.default_rng(L * 100 + K).uniform(-1, 1, L)
    got = sci._evaluate_fct(c, K, lidx, level)
    np.testing.assert_allclose(got, V[:K, :L] @ c, rtol=0, atol=1e-13 * L)


@rocket_fft
@pytest.mark.parametrize("N", [1, 2, 3, 4, 5, 6, 9, 12, 17, 20, 33, 50, 65, 100, 130, 300, 600])
def test_sci_fct_prefix_solve(N: int):
    # N values at the first N nodes, by transforms: the coefficients to a few units of
    # rounding, also for long lengths (which they are only with the refinement step)
    from lpfun.core import sci

    level = lpfun.basis.nodes.leja_dyadic_level(N)
    lidx = lpfun.core.grid.get_leja_dyadic_order(level)
    V = np.cos((np.outer(lidx, np.arange(len(lidx))) % (2 << level)) * np.pi / (1 << level))
    omega, offsets = sci._omega(lpfun.basis.nodes.leja_dyadic_nodes(sci._grid_size(N)), N)
    c = np.random.default_rng(N).uniform(-1, 1, N)
    f = V[:N, :N] @ c
    f_before = f.copy()
    got = sci._prefix_solve_fct(f, lidx, level, omega, offsets)
    np.testing.assert_allclose(got, c, rtol=0, atol=2e-14)
    np.testing.assert_array_equal(f, f_before)
    # the nodal polynomial of the unseen nodes, and its derivative there
    x = lpfun.basis.nodes.leja_dyadic_nodes(sci._grid_size(N))
    row = omega[offsets[N] : offsets[N + 1]]
    for i in range(N):
        np.testing.assert_allclose(row[i], np.prod(2.0 * (x[i] - x[N:])), rtol=1e-12)
    for i in range(N, len(x)):
        others = np.delete(x[N:], i - N)
        np.testing.assert_allclose(row[i], 2.0 * np.prod(2.0 * (x[i] - others)), rtol=1e-12)


@rocket_fft
def test_sci_fct_two_variables(monkeypatch):
    # two variables, Chebyshev basis on the default nodes: cosine transforms on the long
    # fibres, against the dense kernels alone
    from lpfun.core import sci

    for n, p in [(40, 2.0), (37, 1.0), (33, np.inf)]:
        monkeypatch.setattr(sci, "FCT_MIN", 10**6)
        dense = lpfun.Function(2, n, p, basis="chebyshev", interpolation="sci", **KW)
        assert dense._sci_plan["fct"] is None
        f = np.random.default_rng(n).uniform(-1, 1, len(dense))
        ref = dense.interp(f)
        for fct_min, cost in ((8, 0.0), (8, 60.0), (20, 1.0)):
            monkeypatch.setattr(sci, "FCT_MIN", fct_min)
            monkeypatch.setattr(sci, "FCT_COST", cost)
            fun = lpfun.Function(2, n, p, basis="chebyshev", interpolation="sci", **KW)
            plan = fun._sci_plan
            # Omega only for the long lines, inverses only for the short ones, no factors
            long = [L for L in sci._line_lengths(fun._A) if L >= fct_min]
            lidx, level, omega, offsets, plan_min, plan_cost = plan["fct"]
            assert len(omega) == sum(sci._grid_size(L) for L in long)
            assert (plan_min, plan_cost) == (fct_min, cost)
            assert all(plan["W_off"][L] < 0 for L in long) and plan["F"].size == 0
            f_before = f.copy()
            got = fun.interp(f)
            np.testing.assert_array_equal(f, f_before)  # the kernels work on a copy
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-13 * np.abs(ref).max())
            np.testing.assert_allclose(fun.eval(got), f, rtol=0, atol=1e-12 * np.abs(f).max() * n)
    # other bases and nodes keep the dense kernels, and so does a missing rocket-fft
    monkeypatch.setattr(sci, "FCT_MIN", 8)
    cheb2nd = lpfun.basis.nodes.cheb2nd_nodes
    fun = lpfun.Function(2, 20, basis="legendre", interpolation="sci", **KW)
    assert fun._sci_plan["fct"] is None
    fun = lpfun.Function(2, 20, basis="chebyshev", nodes=cheb2nd, interpolation="sci", **KW)
    assert fun._sci_plan["fct"] is None
    monkeypatch.setattr(sci, "ROCKET_FFT", False)
    fun = lpfun.Function(2, 20, basis="chebyshev", interpolation="sci", **KW)
    assert fun._sci_plan["fct"] is None


@rocket_fft
def test_sci_fct_more_variables(monkeypatch):
    # three and four variables: transforms in the index sets in two variables at the
    # bottom and on the long fibres above, against the dense kernels alone
    from lpfun.core import sci

    for m, n, p in [(3, 14, 2.0), (3, 12, np.inf), (3, 16, 1.0), (4, 9, 2.0)]:
        monkeypatch.setattr(sci, "FCT_MIN_MD", 10**6)
        dense = lpfun.Function(m, n, p, basis="chebyshev", interpolation="sci", **KW)
        f = np.random.default_rng(n).uniform(-1, 1, len(dense))
        ref = dense.interp(f)
        for fct_min, cost in ((4, 0.0), (6, 60.0)):
            monkeypatch.setattr(sci, "FCT_MIN_MD", fct_min)
            monkeypatch.setattr(sci, "FCT_COST", cost)
            fun = lpfun.Function(m, n, p, basis="chebyshev", interpolation="sci", **KW)
            assert fun._sci_plan["fct"] is not None
            got = fun.interp(f)
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-13 * np.abs(ref).max())


def test_sci_without_rocket_fft():
    # in a process where rocket-fft cannot be imported, the plan has no transforms and the
    # compiled kernels do not need them
    import os, subprocess, sys, tempfile

    code = (
        "import sys; sys.modules['rocket_fft'] = None\n"
        "import numpy as np, lpfun\n"
        "assert lpfun.core.sci.ROCKET_FFT is False\n"
        "for m, n in ((2, 140), (3, 12)):\n"
        "    kw = dict(basis='chebyshev', precompilation=False, report=False)\n"
        "    fun = lpfun.Function(m, n, interpolation='sci', **kw)\n"
        "    assert fun._sci_plan['fct'] is None\n"
        "    f = np.random.default_rng(0).uniform(-1, 1, len(fun))\n"
        "    c = lpfun.Function(m, n, interpolation='udds_refine', **kw).interp(f)\n"
        "    assert np.abs(fun.interp(f) - c).max() < 1e-11 * np.abs(c).max()\n"
    )
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, NUMBA_CACHE_DIR=cache)
        command = [sys.executable, "-c", code]
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]


@rocket_fft
def test_sci_fct_long_in_one_direction(monkeypatch):
    # index sets that are long in one direction only (two variables: few long fibres, many
    # short ones) and sets in three variables with fibres on both sides of the threshold,
    # against the reference
    from lpfun.core import sci

    monkeypatch.setattr(sci, "FCT_MIN", 8)
    monkeypatch.setattr(sci, "FCT_MIN_MD", 8)
    # with transforms no length is solved with the factors of V, also not a short one
    monkeypatch.setattr(sci, "SOLVE_MIN", 2)
    monkeypatch.setattr(sci, "SOLVE_MIN_MD", 2)
    one = lpfun.Function(1, 19, basis="chebyshev", **KW)
    V, level = one._Vx, one._dyadic[1]
    rng = np.random.default_rng(5)
    grid2 = np.indices((20, 20)).reshape(2, -1).T
    grid3 = np.indices((20, 20, 20)).reshape(3, -1).T
    sets = [
        grid2[(grid2[:, 0] < 3)],  # 3 fibres of length 20
        grid2[(grid2[:, 1] < 3)],  # 20 fibres of length 3
        grid2[(grid2[:, 0] < 8) & (grid2[:, 1] < 7)],  # the threshold in one direction
        grid2[(grid2[:, 0] < 7) & (grid2[:, 1] < 8)],
        grid2[(grid2[:, 0] < 2) | (grid2[:, 1] < 3)],
        grid2[(grid2[:, 0] < 9) & (grid2[:, 1] < 17) | (grid2[:, 1] < 5)],  # bucket sizes
        # thin: the inverses of the short lengths are more numbers than the set has indices
        grid2[grid2[:, 1] < np.array([20, 7, 6, 5, 4, 3, 2, 1] + [0] * 12)[grid2[:, 0]]],
        _union_of_boxes(rng, 2, 20),
        grid3[(np.sort(grid3, axis=1)[:, 1] < 2)],  # three long lines, thin
        grid3[(grid3[:, 0] < 2) & (grid3[:, 1] < 3)],  # long fibres on a short section
        grid3[(grid3[:, 2] < 2) & (grid3[:, 1] < 3)],  # short fibres on a long section
        grid3[(grid3[:, 0] < 8) & (grid3[:, 1] < 4) & (grid3[:, 2] < 9)],
        _union_of_boxes(rng, 3, 12),
    ]
    for A in sets:
        f = rng.uniform(-1, 1, len(A))
        plan = sci.sci_plan(A, V, level=level)
        assert plan["fct"] is not None and plan["F"].size == 0
        long = [L for L in sci._line_lengths(A) if L >= 8]
        assert all(plan["W_off"][L] < 0 for L in long)
        ref = _sci_reference(A, f, V)
        np.testing.assert_allclose(sci.sci_interp(f, **plan), ref, rtol=0, atol=1e-12)
        dense = sci.sci_interp(f, **sci.sci_plan(A, V))
        np.testing.assert_allclose(sci.sci_interp(f, **plan), dense, rtol=0, atol=1e-13)


@rocket_fft
def test_sci_fct_paths(sci_python, monkeypatch):
    # which solves and evaluations go to the transforms, counted on the kernels as plain
    # Python: two variables, 12 fibres of the lengths 12, ..., 1
    sci = sci_python
    solved, evaluated = [], []
    prefix_solve, evaluate = sci._prefix_solve_fct, sci._evaluate_fct

    def spy_solve(f, *args):
        solved.append(len(f))
        return prefix_solve(f, *args)

    def spy_eval(c, K, *args):
        evaluated.append((len(c), K))
        return evaluate(c, K, *args)

    monkeypatch.setattr(sci, "_prefix_solve_fct", spy_solve)
    monkeypatch.setattr(sci, "_evaluate_fct", spy_eval)
    monkeypatch.setattr(sci, "FCT_MIN", 8)
    fun = lpfun.Function(2, 11, 1.0, basis="chebyshev", interpolation="sci", **KW)
    f = np.random.default_rng(0).uniform(-1, 1, len(fun))
    # the active fibres of the slices 0, ..., 4 and the fibres of the lengths 8, ..., 12
    long = sorted([12, 11, 10, 9, 8] * 2)
    # slice j: 12 - j active fibres; the fibre of length l at the nodes l, ..., 11
    part = [(12, 12 - j) for j in range(1, 12)]
    later = [(l, 12) for l in range(1, 12)]
    for cost, expected in [
        (0.0, part + later),
        (1e9, []),
        # 17 = _grid_size(12): transforms where L (12 - L) >= 34, L = 5, 6, 7
        (2.0, [(12, L) for L in (5, 6, 7)] + [(l, 12) for l in (5, 6, 7)]),
    ]:
        monkeypatch.setattr(sci, "FCT_COST", cost)
        fun = lpfun.Function(2, 11, 1.0, basis="chebyshev", interpolation="sci", **KW)
        del solved[:], evaluated[:]
        fun.interp(f)
        assert sorted(solved) == long
        assert sorted(evaluated) == sorted(expected)
    # three variables: the threshold is FCT_MIN_MD, also in the sections in two variables
    monkeypatch.setattr(sci, "FCT_MIN_MD", 10)
    monkeypatch.setattr(sci, "FCT_COST", 1e9)
    fun = lpfun.Function(3, 11, 1.0, basis="chebyshev", interpolation="sci", **KW)
    del solved[:]
    fun.interp(np.random.default_rng(1).uniform(-1, 1, len(fun)))
    # sections with 12, 11, 10 fibres: active fibres 12, 11, 10 | 11, 10 | 10 and as many
    # fibres in them; above, 3 + 2 + 1 fibres of the lengths 12, 11, 10 in the last variable
    assert sorted(solved) == sorted([12, 11, 10, 11, 10, 10] * 2 + [12] * 1 + [11] * 2 + [10] * 3)


@rocket_fft
def test_sci_fct_defaults():
    # the thresholds as they are: transforms from 128 nodes in two variables and from 512
    # in three, against interp with refinement
    from lpfun.core import sci

    for n, p in [(127, np.inf), (140, 1.0), (140, 2.0)]:
        fun = lpfun.Function(2, n, p, basis="chebyshev", interpolation="sci", **KW)
        assert fun._sci_plan["fct"][4:] == (128, 60.0)
        f = np.random.default_rng(n).uniform(-1, 1, len(fun))
        udds = lpfun.Function(2, n, p, basis="chebyshev", interpolation="udds_refine", **KW)
        ref = udds.interp(f)
        np.testing.assert_allclose(fun.interp(f), ref, rtol=0, atol=1e-13 * np.abs(ref).max())
    fun = lpfun.Function(2, 126, np.inf, basis="chebyshev", interpolation="sci", **KW)
    assert fun._sci_plan["fct"] is None
    # one variable: never
    fun = lpfun.Function(1, 520, basis="chebyshev", interpolation="sci", **KW)
    assert fun._sci_plan["fct"] is None and fun._sci_plan["F"].shape == (521, 521)
    # three variables: three lines of 520 indices and a small box
    one = lpfun.Function(1, 519, basis="chebyshev", **KW)
    V, level = one._Vx, one._dyadic[1]
    box = np.indices((4, 4, 4)).reshape(3, -1).T
    assert sci.sci_plan(box, V[:511, :511], level=level)["fct"] is None
    line = np.c_[np.arange(4, 520), np.zeros((516, 2), dtype=np.int64)]
    A = np.concatenate([box] + [np.roll(line, s, axis=1) for s in range(3)])
    plan = sci.sci_plan(A, V, level=level)
    assert plan["fct"][4:] == (512, 60.0) and plan["W_off"][520] < 0 and plan["W_off"][4] >= 0
    f = np.random.default_rng(3).uniform(-1, 1, len(A))
    ref = _sci_reference(A, f, V)
    np.testing.assert_allclose(sci.sci_interp(f, **plan), ref, rtol=0, atol=1e-12)
