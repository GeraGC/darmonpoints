r"""
The kernel interface as an abstract contract, and its FLINT implementation.

:class:`KernelBackend` lists the kernels with their flat-buffer signatures (``README.md`` in this directory states
the buffers, moduli, sizes, precision and errors of each); :class:`FlintBackend` implements them with the Cython
modules over FLINT. A second backend (e.g. Rust, PLAN §3, Sagebrush requests R1/R2) subclasses
:class:`KernelBackend` with the same buffers (:class:`~darmonpoints.padic.kernels.buffers.FmpzVec`,
``Matrix_integer_dense``) and is added to the read-only table ``_BACKENDS`` of this module (a source change: there is
no run-time registration, so no module-level mutable state), from which :func:`backend` builds it. Nothing above L1
imports a backend module directly.

EXAMPLES::

    sage: from darmonpoints.padic.kernels.contract import KernelBackend, backend
    sage: B = backend(); B.name, isinstance(B, KernelBackend)
    ('flint', True)
    sage: sorted(KernelBackend.__abstractmethods__) == sorted(KernelBackend.KERNELS)
    True
    sage: backend("rust")
    Traceback (most recent call last):
    ...
    ValueError: unknown kernel backend 'rust'; available: ['flint']
"""

from abc import ABC, abstractmethod
from types import MappingProxyType

__all__ = ["KernelBackend", "FlintBackend", "backend"]


class KernelBackend(ABC):
    r"""
    The kernels (see ``README.md``). ``ctx`` is a :class:`~darmonpoints.padic.kernels.threads.KernelContext`.
    """

    name = None
    KERNELS = (
        "moment_matrix", "transform_points", "transform_merge", "power_sums", "accumulate_scaled", "accumulate",
        "edge_data", "reduce_scaled_matrix", "scaled_matvec", "filtration_valuation",
        "filtration_weighted_valuation", "divexact_inplace", "add_block_scaled", "matrix_axpy",
    )

    @abstractmethod
    def moment_matrix(self, a, b, c, d, N, depth):
        """Matrix depth x depth: row i = coefficients of ((b + a z)/(d + c z))^i mod N."""

    @abstractmethod
    def transform_points(self, ctx, mats, coeffs, task_div, xs, ns, dstart, p, N, t0, t1, dK, with_constant=True):
        """(ys, unit): transformed points (FmpzVec, 2 per point) and the product of the constants (or None)."""

    @abstractmethod
    def transform_merge(self, ctx, mats, coeffs, task_div, xs, ns, dstart, p, N, t0, t1, dK):
        """(ys, weights, unit): distinct points (first occurrence), summed nonzero weights; OverflowError bound."""

    @abstractmethod
    def power_sums(self, ctx, ys, class_start, class_w, prob_start, nterms, N, t0, t1, dK, leaf=32):
        """FmpzVec Q dK nterms of the power sums S_m = sum w y^m mod N."""

    @abstractmethod
    def accumulate_scaled(self, ctx, U, mats, tstart, rows, cols, coeffs, p, n, depth):
        """Add the scaled moment matrices of the products to blocks of U (in place)."""

    @abstractmethod
    def accumulate(self, U, r0, c0, coeff, a, b, c, d, p, n, depth):
        """Add coeff times the unscaled moment matrix to a block of U (in place)."""

    @abstractmethod
    def edge_data(self, ctx, mats, points, ns, p, W, n, t0, t1, dK):
        """(status, xs, c0, prec_c0, c0val) per edge."""

    @abstractmethod
    def reduce_scaled_matrix(self, ctx, U, p, n, depth):
        """Reduce the entry (m, m') of each block mod p^(n - m - m') (in place)."""

    @abstractmethod
    def scaled_matvec(self, ctx, U, v, p, n, depth):
        """U diag(p^m') v, row m mod p^(n - m)."""

    @abstractmethod
    def filtration_valuation(self, ctx, v, p, n, depth):
        """Reduce v (in place) and return the smallest valuation of its nonzero entries."""

    @abstractmethod
    def filtration_weighted_valuation(self, ctx, v, p, n, depth):
        """Smallest m + v_p(x) over the nonzero entries."""

    @abstractmethod
    def divexact_inplace(self, v, q):
        """Divide the entries of v by q (in place)."""

    @abstractmethod
    def add_block_scaled(self, U, r0, c0, coeff, S, n, depth):
        """Add coeff times the entries i + j < n of S to a block of U (in place)."""

    @abstractmethod
    def matrix_axpy(self, A, coeff, B):
        """A += coeff B (in place)."""


class FlintBackend(KernelBackend):
    r"""
    The kernels in Cython over FLINT (:mod:`~darmonpoints.padic.kernels.moebius`, ``powersums``, ``accumulate``,
    ``edges``, :mod:`darmonpoints.padic.linalg`).
    """

    name = "flint"

    def __init__(self):
        from darmonpoints.padic import linalg
        from darmonpoints.padic.kernels import accumulate, edges, moebius, powersums

        self._m = {"moebius": moebius, "powersums": powersums, "accumulate": accumulate, "edges": edges,
                   "linalg": linalg}

    def moment_matrix(self, a, b, c, d, N, depth):
        return self._m["moebius"].moment_matrix(a, b, c, d, N, depth)

    def transform_points(self, ctx, mats, coeffs, task_div, xs, ns, dstart, p, N, t0, t1, dK, with_constant=True):
        return self._m["moebius"].transform_points(ctx, mats, coeffs, task_div, xs, ns, dstart, p, N, t0, t1, dK,
                                                   with_constant)

    def transform_merge(self, ctx, mats, coeffs, task_div, xs, ns, dstart, p, N, t0, t1, dK):
        return self._m["moebius"].transform_merge(ctx, mats, coeffs, task_div, xs, ns, dstart, p, N, t0, t1, dK)

    def power_sums(self, ctx, ys, class_start, class_w, prob_start, nterms, N, t0, t1, dK, leaf=32):
        return self._m["powersums"].power_sums(ctx, ys, class_start, class_w, prob_start, nterms, N, t0, t1, dK,
                                               leaf)

    def accumulate_scaled(self, ctx, U, mats, tstart, rows, cols, coeffs, p, n, depth):
        return self._m["accumulate"].accumulate_scaled(ctx, U, mats, tstart, rows, cols, coeffs, p, n, depth)

    def accumulate(self, U, r0, c0, coeff, a, b, c, d, p, n, depth):
        return self._m["accumulate"].accumulate(U, r0, c0, coeff, a, b, c, d, p, n, depth)

    def edge_data(self, ctx, mats, points, ns, p, W, n, t0, t1, dK):
        return self._m["edges"].edge_data(ctx, mats, points, ns, p, W, n, t0, t1, dK)

    def reduce_scaled_matrix(self, ctx, U, p, n, depth):
        return self._m["linalg"].reduce_scaled_matrix(ctx, U, p, n, depth)

    def scaled_matvec(self, ctx, U, v, p, n, depth):
        return self._m["linalg"].scaled_matvec(ctx, U, v, p, n, depth)

    def filtration_valuation(self, ctx, v, p, n, depth):
        return self._m["linalg"].filtration_valuation(ctx, v, p, n, depth)

    def filtration_weighted_valuation(self, ctx, v, p, n, depth):
        return self._m["linalg"].filtration_weighted_valuation(ctx, v, p, n, depth)

    def divexact_inplace(self, v, q):
        return self._m["linalg"].divexact_inplace(v, q)

    def add_block_scaled(self, U, r0, c0, coeff, S, n, depth):
        return self._m["linalg"].add_block_scaled(U, r0, c0, coeff, S, n, depth)

    def matrix_axpy(self, A, coeff, B):
        return self._m["linalg"].matrix_axpy(A, coeff, B)


# read-only (review 1b2): new backends are added here in the source, never at run time
_BACKENDS = MappingProxyType({"flint": FlintBackend})


def backend(name="flint"):
    r"""
    A new instance of the kernel backend ``name``.
    """
    try:
        cls = _BACKENDS[name]
    except KeyError:
        raise ValueError("unknown kernel backend %r; available: %s" % (name, sorted(_BACKENDS)))
    return cls()
