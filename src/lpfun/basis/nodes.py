import numpy as np
from lpfun.core.grid import get_leja_order, get_leja_dyadic_order


def cheb2nd_nodes(n: int) -> np.ndarray:
    """O(n)"""
    n = int(n)
    ###
    if n < 0:
        raise ValueError("The parameter ``n`` should be non-negative.")
    if n == 0:
        return np.zeros(1, dtype=np.float64)
    if n == 1:
        return np.array([-1.0, 1.0], dtype=np.float64)
    return np.cos(np.arange(n, dtype=np.float64) * np.pi / (n - 1))


def leja_nodes(n: int, m: int = 25_000) -> np.ndarray:
    """O(n^3)"""
    if n < 0:
        raise ValueError("The parameter ``n`` should be non-negative.")
    if n == 0:
        return np.zeros(1, dtype=np.float64)
    if n == 1:
        return np.array([-1.0, 1.0], dtype=np.float64)
    if n > m:
        raise (
            f"The amount of nodes {n} must be smaller or equal than the sample size {m}."
        )
    sample_nodes = cheb2nd_nodes(m)
    leja_order = get_leja_order(sample_nodes, limit=n)
    return sample_nodes[leja_order]


def leja_dyadic_level(n: int) -> int:
    """The smallest J with 2^J + 1 >= n: the first ``n`` Leja dyadic nodes lie in the
    Chebyshev-Lobatto grid cos(l pi / 2^J), l = 0, ..., 2^J."""
    return max(int(n) - 2, 0).bit_length()


def leja_dyadic_nodes(n: int) -> np.ndarray:
    """O(n^2)

    The first ``n`` nodes of the dyadically nested, Leja ordered Chebyshev-Lobatto
    sequence, see ``get_leja_dyadic_order``. The sequence does not depend on ``n``, so the
    nodes for ``n`` are the first nodes for every larger ``n``, and its first 2^j + 1
    nodes are the Chebyshev-Lobatto grid cos(l pi / 2^j), l = 0, ..., 2^j, for every j.
    The nodes come in their final order: ``Function`` does not reorder them.
    """
    n = int(n)
    if n < 0:
        raise ValueError("The parameter ``n`` should be non-negative.")
    if n == 0:
        return np.zeros(1, dtype=np.float64)
    J = leja_dyadic_level(n)
    order = get_leja_dyadic_order(J)
    return np.cos(order[:n] * np.pi / (1 << J))
