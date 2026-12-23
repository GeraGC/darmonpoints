# distutils: libraries = flint gmp
r"""
Moebius kernels: moment matrices, Moebius transforms of point lists (with the merge of repeated points), and the
arithmetic of ``O = Z[g]/(g^2 - t1 g - t0)`` modulo ``N``.

Successor of ``moments.moebius_moment_matrix`` (:173), ``_OKArith`` (:1003), ``mobius_transform_points`` (:1121),
``mobius_transform_points_many`` (:1881) and ``mobius_transform_merge_many`` (:2049). Flat buffers in and out (see
``README.md``); the old signatures are in :mod:`darmonpoints.padic.kernels.adapters`.

EXAMPLES::

    sage: from darmonpoints.padic.kernels.moebius import moment_matrix
    sage: moment_matrix(1, 2, 5, 3, 5^3, 3)
    [ 1  0  0]
    [84 27 80]
    [56 36 44]
    sage: R.<z> = PowerSeriesRing(Zmod(5^3), default_prec=3)
    sage: [((2 + z) / (3 + 5*z))^i for i in range(3)]
    [1, 84 + 27*z + 80*z^2 + O(z^3), 56 + 36*z + 44*z^2 + O(z^3)]
    sage: moment_matrix(1, 2, 3, 13, 13^5, 4)
    Traceback (most recent call last):
    ...
    ZeroDivisionError: d is not invertible modulo N
"""
from libc.stdlib cimport free, malloc

from darmonpoints.padic.kernels._flint cimport (
    _fmpz_vec_clear,
    _fmpz_vec_init,
    do_func_t,
    fmpz_add_ui,
    fmpz_addmul,
    fmpz_clear,
    fmpz_divexact,
    fmpz_divisible,
    fmpz_equal,
    fmpz_fdiv_ui,
    fmpz_init,
    fmpz_invmod,
    fmpz_mod,
    fmpz_mul,
    fmpz_neg,
    fmpz_one,
    fmpz_set,
    fmpz_sgn,
    fmpz_sub,
    fmpz_swap,
    fmpz_zero,
    from_fmpz,
    ok_conj,
    ok_ctx,
    ok_inv,
    ok_mul,
    ok_mul_pow,
    ok_norm,
    parallel_do,
    prepare_threads,
    to_fmpz,
)
from darmonpoints.padic.kernels.buffers cimport FmpzVec, vec_new
from sage.libs.flint.fmpz_mat_macros cimport fmpz_mat_entry
from sage.libs.flint.types cimport fmpz, fmpz_t, slong, ulong
from sage.matrix.matrix_integer_dense cimport Matrix_integer_dense
from sage.rings.integer cimport Integer

from sage.matrix.matrix_space import MatrixSpace
from sage.rings.integer_ring import ZZ

__all__ = ["moment_matrix", "OKArith", "transform_points", "transform_merge"]


def moment_matrix(a, b, c, d, N, slong depth):
    r"""
    The ``depth`` x ``depth`` integer matrix whose row ``i`` holds the first ``depth`` coefficients of
    `((b + a z)/(d + c z))^i` modulo ``N`` (entries in `[0, N)`); ``d`` must be a unit modulo ``N``.

    Row ``i`` is the truncation of `y_i = r^i`; from `(d + c z) y_i = (b + a z) y_{i-1}`,
    `y_i[j] = \beta y_{i-1}[j] + \alpha y_{i-1}[j-1] + \gamma y_i[j-1]` with `\alpha = a/d`, `\beta = b/d`,
    `\gamma = -c/d`: only coefficients of index `\le j` are involved, so the truncation is exact.
    """
    cdef Integer NN = Integer(N)
    cdef Integer A = Integer(a) % NN
    cdef Integer B = Integer(b) % NN
    cdef Integer C = Integer(c) % NN
    cdef Integer D = Integer(d) % NN
    cdef fmpz_t fn, dinv, alpha, beta, gamma, tmp
    cdef slong i, j
    cdef Matrix_integer_dense M = MatrixSpace(ZZ, depth, depth)()
    if depth <= 0:
        return M
    fmpz_init(fn)
    fmpz_init(dinv)
    fmpz_init(alpha)
    fmpz_init(beta)
    fmpz_init(gamma)
    fmpz_init(tmp)
    try:
        to_fmpz(fn, NN)
        to_fmpz(tmp, D)
        if not fmpz_invmod(dinv, tmp, fn):
            raise ZeroDivisionError("d is not invertible modulo N")
        to_fmpz(tmp, A)
        fmpz_mul(alpha, tmp, dinv)
        fmpz_mod(alpha, alpha, fn)
        to_fmpz(tmp, B)
        fmpz_mul(beta, tmp, dinv)
        fmpz_mod(beta, beta, fn)
        to_fmpz(tmp, C)
        fmpz_mul(gamma, tmp, dinv)
        fmpz_neg(gamma, gamma)
        fmpz_mod(gamma, gamma, fn)
        fmpz_one(fmpz_mat_entry(M._matrix, 0, 0))
        for i in range(1, depth):
            fmpz_mul(tmp, beta, fmpz_mat_entry(M._matrix, i - 1, 0))
            fmpz_mod(fmpz_mat_entry(M._matrix, i, 0), tmp, fn)
            for j in range(1, depth):
                fmpz_mul(tmp, beta, fmpz_mat_entry(M._matrix, i - 1, j))
                fmpz_addmul(tmp, alpha, fmpz_mat_entry(M._matrix, i - 1, j - 1))
                fmpz_addmul(tmp, gamma, fmpz_mat_entry(M._matrix, i, j - 1))
                fmpz_mod(fmpz_mat_entry(M._matrix, i, j), tmp, fn)
    finally:
        fmpz_clear(fn)
        fmpz_clear(dinv)
        fmpz_clear(alpha)
        fmpz_clear(beta)
        fmpz_clear(gamma)
        fmpz_clear(tmp)
    return M


cdef class OKArith:
    r"""
    Arithmetic modulo ``N`` in `O = \ZZ[g]/(g^2 - t_1 g - t_0)` (``dK = 2``) or `\ZZ` (``dK = 1``), on lists of
    ``dK`` coordinates: the inline functions used by all the kernels, exposed for tests and callers.

    Only ``dK <= 2`` (as the old ``_OKArith``); the order may be ramified (the arithmetic does not involve `p`).

    EXAMPLES::

        sage: from darmonpoints.padic.kernels.moebius import OKArith
        sage: O = OKArith(7^5, 3, 1, 2)     # g^2 = g + 3
        sage: a = [2, 5]; O.mul(a, O.inv(a)), O.mul(a, O.conj(a)) == [O.norm(a), 0]
        ([1, 0], True)
        sage: O.pow(a, 3) == O.mul(a, O.mul(a, a)), O.pow(a, -2) == O.inv(O.mul(a, a))
        (True, True)
        sage: O.inv([7, 0])
        Traceback (most recent call last):
        ...
        ZeroDivisionError: not a unit
        sage: OKArith(10, 0, 0, 1).mul([3], [7]), OKArith(10, 0, 0, 1).inv([3])
        ([1], [7])
        sage: OKArith(10, 0, 0, 3)
        Traceback (most recent call last):
        ...
        NotImplementedError: only degree 1 or 2
    """
    cdef fmpz * _v  # N, t0, t1, then scratch: a (2), b (2), r (2), tmp (8)
    cdef ok_ctx O
    cdef readonly slong dK

    def __cinit__(self, N, t0, t1, slong dK):
        self._v = _fmpz_vec_init(17)
        if dK not in (1, 2):
            raise NotImplementedError("only degree 1 or 2")
        to_fmpz(self._v + 0, N)
        if fmpz_sgn(self._v + 0) <= 0:
            raise ValueError("the modulus must be positive")
        to_fmpz(self._v + 1, t0)
        to_fmpz(self._v + 2, t1)
        self.dK = dK
        self.O.dK = dK
        self.O.N = self._v + 0
        self.O.t0 = self._v + 1
        self.O.t1 = self._v + 2

    def __dealloc__(self):
        if self._v != NULL:
            _fmpz_vec_clear(self._v, 17)

    cdef int _load(self, fmpz * r, x) except -1:
        if len(x) != self.dK:
            raise ValueError("expected %s coordinates" % self.dK)
        to_fmpz(r, x[0])
        if self.dK == 2:
            to_fmpz(r + 1, x[1])
        else:
            fmpz_zero(r + 1)
        return 0

    cdef list _out(self, fmpz * r):
        return [from_fmpz(r), from_fmpz(r + 1)] if self.dK == 2 else [from_fmpz(r)]

    def mul(self, a, b):
        self._load(self._v + 3, a)
        self._load(self._v + 5, b)
        ok_mul(self._v + 7, self._v + 8, self._v + 3, self._v + 4, self._v + 5, self._v + 6, &self.O, self._v + 9)
        return self._out(self._v + 7)

    def norm(self, a):
        self._load(self._v + 3, a)
        ok_norm(self._v + 7, self._v + 3, self._v + 4, &self.O, self._v + 9)
        return from_fmpz(self._v + 7)

    def conj(self, a):
        self._load(self._v + 3, a)
        ok_conj(self._v + 7, self._v + 8, self._v + 3, self._v + 4, &self.O, self._v + 9)
        return self._out(self._v + 7)

    def inv(self, a):
        self._load(self._v + 3, a)
        if not ok_inv(self._v + 7, self._v + 8, self._v + 3, self._v + 4, &self.O, self._v + 9):
            raise ZeroDivisionError("not a unit")
        return self._out(self._v + 7)

    def pow(self, a, e):
        r"""
        ``a^e`` (``e`` an integer; negative exponents need a unit).
        """
        e = Integer(e)
        if e < 0:
            a = self.inv(a)
            e = -e
        self._load(self._v + 5, a)
        fmpz_one(self._v + 7)
        fmpz_zero(self._v + 8)
        while e > 0:
            # chunks of 2^62 - 1 so that the exponent fits in a ulong
            k = min(e, 2 ** 62 - 1)
            ok_mul_pow(self._v + 7, self._v + 8, self._v + 5, self._v + 6, <ulong> k, &self.O, self._v + 9)
            e -= k
        fmpz_mod(self._v + 7, self._v + 7, self.O.N)
        return self._out(self._v + 7)


# ---------------------------------------------------------------------------------------------------------------
# Moebius transforms of the points of divisors, in parallel
# ---------------------------------------------------------------------------------------------------------------

ctypedef struct _mobius_args:
    ok_ctx O
    fmpz * p
    fmpz * mats        # a, b, c, d of each task (reduced modulo N)
    slong * coeffs     # coeff of each task
    slong * divisor    # index of the divisor of each task
    slong * dstart     # the points of the divisor k are dstart[k] <= i < dstart[k + 1]
    fmpz * xs          # 2 coordinates of each point of the divisors
    slong * ns         # multiplicity of each point of the divisors
    slong * out_start  # first output point of each task
    fmpz * ys          # 2 coordinates of each output point
    fmpz * units       # 2 coordinates of the constant of each task
    int * status       # 0 ok, 1 not a unit, 2 not in the maximal ideal
    int with_constant  # whether to compute the constants


cdef void _mobius_worker(slong k, void * vargs) noexcept nogil:
    cdef _mobius_args * A = <_mobius_args *> vargs
    cdef slong npts = A.dstart[A.divisor[k] + 1] - A.dstart[A.divisor[k]]
    cdef fmpz * tmp = _fmpz_vec_init(8)
    cdef fmpz * v = _fmpz_vec_init(10)   # beta, e0, e1, num0, num1, den0, den1, ninv, q0, q1
    cdef fmpz * norms = _fmpz_vec_init(npts + 1)
    cdef fmpz * prefix = _fmpz_vec_init(npts + 1)
    A.status[k] = _mobius_task(A, k, tmp, v, norms, prefix)
    _fmpz_vec_clear(tmp, 8)
    _fmpz_vec_clear(v, 10)
    _fmpz_vec_clear(norms, npts + 1)
    _fmpz_vec_clear(prefix, npts + 1)


cdef int _mobius_task(_mobius_args * A, slong k, fmpz * tmp, fmpz * v, fmpz * norms,
                      fmpz * prefix) noexcept nogil:
    r"""
    The points and the constant of the task ``k``. Return 0, or 1 if some element is not a unit, or 2 if some point
    is not in the maximal ideal.
    """
    cdef ok_ctx * O = &A.O
    cdef fmpz * a = A.mats + 4 * k
    cdef slong i0 = A.dstart[A.divisor[k]], npts = A.dstart[A.divisor[k] + 1] - i0
    cdef slong i, nP, out = A.out_start[k]
    cdef fmpz * x
    cdef fmpz * y
    # beta = b / d
    if A.with_constant:
        if not fmpz_invmod(v + 0, a + 3, O.N):
            return 1
        fmpz_mul(v + 0, v + 0, a + 1)
        fmpz_mod(v + 0, v + 0, O.N)
    fmpz_one(v + 3)
    fmpz_one(v + 5)
    fmpz_one(prefix + 0)
    for i in range(npts):
        x = A.xs + 2 * (i0 + i)
        y = A.ys + 2 * (out + i)
        nP = A.ns[i0 + i]
        if A.with_constant:
            # e = 1 - x beta: num / den = prod e^{n_P}
            fmpz_mul(tmp, x, v + 0)
            fmpz_neg(tmp, tmp)
            fmpz_add_ui(tmp, tmp, 1)
            fmpz_mod(v + 1, tmp, O.N)
            fmpz_mul(tmp, x + 1, v + 0)
            fmpz_neg(tmp, tmp)
            fmpz_mod(v + 2, tmp, O.N)
            if nP > 0:
                ok_mul_pow(v + 3, v + 4, v + 1, v + 2, <ulong> nP, O, tmp)
            elif nP < 0:
                ok_mul_pow(v + 5, v + 6, v + 1, v + 2, <ulong> (-nP), O, tmp)
        # q = d - b x (stored in y for now), and the prefix products of the norms
        fmpz_mul(tmp, a + 1, x)
        fmpz_sub(tmp, a + 3, tmp)
        fmpz_mod(y, tmp, O.N)
        fmpz_mul(tmp, a + 1, x + 1)
        fmpz_neg(tmp, tmp)
        fmpz_mod(y + 1, tmp, O.N)
        ok_norm(norms + i, y, y + 1, O, tmp)
        fmpz_mul(tmp, prefix + i, norms + i)
        fmpz_mod(prefix + i + 1, tmp, O.N)
    # one inversion for all the norms (Montgomery's trick)
    if not fmpz_invmod(v + 7, prefix + npts, O.N):
        return 1
    for i in range(npts - 1, -1, -1):
        fmpz_mul(tmp, v + 7, prefix + i)
        fmpz_mul(v + 7, v + 7, norms + i)
        fmpz_mod(v + 7, v + 7, O.N)
        fmpz_mod(norms + i, tmp, O.N)
    for i in range(npts):
        x = A.xs + 2 * (i0 + i)
        y = A.ys + 2 * (out + i)
        # q^-1 = conj(q) / N(q), y = (a x - c) q^-1 / p
        ok_conj(v + 8, v + 9, y, y + 1, O, tmp)
        fmpz_mul(v + 8, v + 8, norms + i)
        fmpz_mod(v + 8, v + 8, O.N)
        fmpz_mul(v + 9, v + 9, norms + i)
        fmpz_mod(v + 9, v + 9, O.N)
        fmpz_mul(tmp + 6, a + 0, x)
        fmpz_sub(tmp + 6, tmp + 6, a + 2)
        fmpz_mul(tmp + 7, a + 0, x + 1)
        ok_mul(y, y + 1, tmp + 6, tmp + 7, v + 8, v + 9, O, tmp)
        if not (fmpz_divisible(y, A.p) and fmpz_divisible(y + 1, A.p)):
            return 2
        fmpz_divexact(y, y, A.p)
        fmpz_divexact(y + 1, y + 1, A.p)
    if not A.with_constant:
        return 0
    # u = (num / den)^coeff
    if A.coeffs[k] < 0:
        fmpz_swap(v + 3, v + 5)
        fmpz_swap(v + 4, v + 6)
    if not ok_inv(v + 5, v + 6, v + 5, v + 6, O, tmp):
        return 1
    ok_mul(v + 1, v + 2, v + 3, v + 4, v + 5, v + 6, O, tmp)
    fmpz_one(A.units + 2 * k)
    fmpz_zero(A.units + 2 * k + 1)
    ok_mul_pow(A.units + 2 * k, A.units + 2 * k + 1, v + 1, v + 2,
               <ulong> (A.coeffs[k] if A.coeffs[k] > 0 else -A.coeffs[k]), O, tmp)
    return 0


cdef class _Transforms:
    r"""
    The C data of one call of :func:`transform_points` / :func:`transform_merge` (freed with the object).
    """
    cdef _mobius_args A
    cdef fmpz * consts      # N, t0, t1, p
    cdef slong ntasks, ndiv, npts, nout
    cdef FmpzVec ys
    cdef FmpzVec xs_ref     # keeps the buffer of the points alive

    def __cinit__(self):
        self.consts = _fmpz_vec_init(4)
        self.A.mats = NULL
        self.A.units = NULL
        self.A.coeffs = NULL
        self.A.divisor = NULL
        self.A.out_start = NULL
        self.A.dstart = NULL
        self.A.ns = NULL
        self.A.status = NULL
        self.ntasks = 0

    def __dealloc__(self):
        _fmpz_vec_clear(self.consts, 4)
        if self.A.mats != NULL:
            _fmpz_vec_clear(self.A.mats, 4 * self.ntasks + 4)
        if self.A.units != NULL:
            _fmpz_vec_clear(self.A.units, 2 * self.ntasks + 2)
        free(self.A.coeffs)
        free(self.A.divisor)
        free(self.A.out_start)
        free(self.A.dstart)
        free(self.A.ns)
        free(self.A.status)

    cdef int setup(self, FmpzVec mats, coeffs, task_div, FmpzVec xs, ns, dstart, p, N, t0, t1, slong dK,
                   int with_constant) except -1:
        cdef slong k, j, m, d
        if dK not in (1, 2):
            raise NotImplementedError("only degree 1 or 2")
        self.ntasks = len(coeffs)
        self.ndiv = len(dstart) - 1
        self.npts = len(ns)
        if self.ndiv < 0:
            raise ValueError("dstart must have at least one entry")
        if mats.length != 4 * self.ntasks or len(task_div) != self.ntasks:
            raise ValueError("inconsistent number of tasks")
        if xs.length != 2 * self.npts:
            raise ValueError("xs must have 2 entries per point")
        to_fmpz(self.consts + 0, N)
        if fmpz_sgn(self.consts + 0) <= 0:
            raise ValueError("the modulus must be positive")
        to_fmpz(self.consts + 1, t0)
        to_fmpz(self.consts + 2, t1)
        to_fmpz(self.consts + 3, p)
        self.A.O.dK = dK
        self.A.O.N = self.consts + 0
        self.A.O.t0 = self.consts + 1
        self.A.O.t1 = self.consts + 2
        self.A.p = self.consts + 3
        self.A.with_constant = with_constant
        self.A.mats = _fmpz_vec_init(4 * self.ntasks + 4)
        self.A.units = _fmpz_vec_init(2 * self.ntasks + 2)
        self.A.coeffs = <slong *> malloc((self.ntasks + 1) * sizeof(slong))
        self.A.divisor = <slong *> malloc((self.ntasks + 1) * sizeof(slong))
        self.A.out_start = <slong *> malloc((self.ntasks + 1) * sizeof(slong))
        self.A.dstart = <slong *> malloc((self.ndiv + 1) * sizeof(slong))
        self.A.ns = <slong *> malloc((self.npts + 1) * sizeof(slong))
        self.A.status = <int *> malloc((self.ntasks + 1) * sizeof(int))
        if (self.A.coeffs == NULL or self.A.divisor == NULL or self.A.out_start == NULL
                or self.A.dstart == NULL or self.A.ns == NULL or self.A.status == NULL):
            raise MemoryError
        for k in range(self.ndiv + 1):
            self.A.dstart[k] = dstart[k]
            if (k == 0 and self.A.dstart[0] != 0) or (k > 0 and self.A.dstart[k] < self.A.dstart[k - 1]):
                raise ValueError("dstart must start at 0 and be non-decreasing")
        if self.A.dstart[self.ndiv] != self.npts:
            raise ValueError("dstart must end at the number of points")
        for k in range(self.npts):
            self.A.ns[k] = ns[k]
        m = 0
        for k in range(self.ntasks):
            for j in range(4):
                fmpz_mod(self.A.mats + 4 * k + j, mats.data + 4 * k + j, self.A.O.N)
            self.A.coeffs[k] = coeffs[k]
            d = task_div[k]
            if d < 0 or d >= self.ndiv:
                raise IndexError("divisor index out of range")
            self.A.divisor[k] = d
            self.A.out_start[k] = m
            m += self.A.dstart[d + 1] - self.A.dstart[d]
        self.nout = m
        self.xs_ref = xs
        self.A.xs = xs.data
        self.ys = vec_new(2 * self.nout)
        self.A.ys = self.ys.data
        return 0

    cdef int run(self, int nthreads) except -1:
        cdef slong k
        cdef int st
        nthreads = prepare_threads(nthreads)
        with nogil:
            parallel_do(<do_func_t> _mobius_worker, &self.A, self.ntasks, nthreads)
        for k in range(self.ntasks):
            st = self.A.status[k]
            if st == 1:
                raise ZeroDivisionError("not a unit")
            if st == 2:
                raise ValueError("the transformed point is not in the maximal ideal")
        return 0

    cdef FmpzVec unit(self):
        r"""
        The product of the constants of the tasks (in the order of the tasks).
        """
        cdef FmpzVec u = vec_new(2)
        cdef fmpz * tmp = _fmpz_vec_init(8)
        cdef slong k
        fmpz_one(u.data + 0)
        for k in range(self.ntasks):
            ok_mul(u.data + 0, u.data + 1, u.data + 0, u.data + 1, self.A.units + 2 * k, self.A.units + 2 * k + 1,
                   &self.A.O, tmp)
        _fmpz_vec_clear(tmp, 8)
        return u


def transform_points(ctx, FmpzVec mats, coeffs, task_div, FmpzVec xs, ns, dstart, p, N, t0, t1, slong dK,
                     bint with_constant=True):
    r"""
    The Moebius transforms of the points of divisors, for many matrices at once, in parallel.

    INPUT (see ``README.md``):

    - ``ctx`` -- a :class:`~darmonpoints.padic.kernels.threads.KernelContext`
    - ``mats`` -- ``FmpzVec`` of length ``4 T``: the matrices `[[a, b], [c, d]]` of the ``T`` tasks
    - ``coeffs``, ``task_div`` -- ``T`` integers each: the coefficient of each task and the index of its divisor
    - ``xs`` -- ``FmpzVec`` of length ``2 NP``: the points of all the divisors (pairs of coordinates, the second
      ignored if ``dK = 1``), divisor after divisor
    - ``ns`` -- ``NP`` integers: the multiplicities; ``dstart`` -- the ``ndiv + 1`` offsets of the divisors in ``xs``
    - ``p``, ``N`` -- the prime and the modulus; ``t0``, ``t1``, ``dK`` -- the ring `O`

    OUTPUT: the pair ``(ys, unit)``: ``ys`` (``FmpzVec``, 2 entries per point) the points
    `y_P = (a x_P - c)/((d - b x_P) p)` modulo ``N`` (the numerators must be divisible by `p`; the residues lie in
    `[0, N/p)`), task after task; ``unit`` (``FmpzVec`` of length 2) the coordinates of
    `\prod_{\rm tasks} (\prod_P (1 - x_P b/d)^{n_P})^{\rm coeff}` modulo ``N``, or ``None`` if ``with_constant`` is
    false (then `d` need not be a unit).

    EXAMPLES::

        sage: from darmonpoints.padic.kernels.buffers import FmpzVec
        sage: from darmonpoints.padic.kernels.moebius import transform_points
        sage: from darmonpoints.padic.kernels.threads import KernelContext
        sage: N = 5^6
        sage: ys, u = transform_points(KernelContext(1), FmpzVec.from_list([2, 3, 5, 1]), [2], [0],
        ....:                          FmpzVec.from_rows([[5], [10]], 2), [1, -1], [0, 2], 5, N, 0, 0, 1)
        sage: ys.rows(2, width=1), [(y[0] * 5 * (1 - 3 * x) - (2 * x - 5)) % N for x, y in zip([5, 10], ys.rows(2))]
        ([[1116], [1293]], [0, 0])
        sage: (u[0] * (1 - 3 * 10)^2 - (1 - 3 * 5)^2) % N
        0
    """
    cdef _Transforms T = _Transforms()
    T.setup(mats, coeffs, task_div, xs, ns, dstart, p, N, t0, t1, dK, with_constant)
    T.run(ctx.threads)
    return T.ys, (T.unit() if with_constant else None)


# ---------------------------------------------------------------------------------------------------------------
# Moebius transforms with the repeated points merged in C
# ---------------------------------------------------------------------------------------------------------------

ctypedef struct _hash_args:
    fmpz * ys
    ulong * hashes
    slong n
    slong chunk


cdef void _hash_worker(slong t, void * vargs) noexcept nogil:
    cdef _hash_args * H = <_hash_args *> vargs
    cdef slong i, lo = t * H.chunk, hi = lo + H.chunk
    cdef ulong h0, h1
    if hi > H.n:
        hi = H.n
    for i in range(lo, hi):
        # 2^61 - 1 is prime: the residues of the two coordinates, mixed
        h0 = fmpz_fdiv_ui(H.ys + 2 * i, <ulong> 2305843009213693951)
        h1 = fmpz_fdiv_ui(H.ys + 2 * i + 1, <ulong> 2305843009213693951)
        h0 = (h0 * <ulong> 0x9E3779B97F4A7C15) ^ (h1 + <ulong> 0x632BE59BD9B4E019 + (h0 << 6) + (h0 >> 2))
        h0 ^= h0 >> 31
        H.hashes[i] = h0


def transform_merge(ctx, FmpzVec mats, coeffs, task_div, FmpzVec xs, ns, dstart, p, N, t0, t1, slong dK):
    r"""
    :func:`transform_points` (with the constants), followed by the merge of the repeated points.

    OUTPUT: the triple ``(ys, weights, unit)``: the distinct transformed points ``ys`` (``FmpzVec``, 2 entries per
    point; equal residues are equal points), in the order of their first occurrence, with ``weights`` (a list of
    ``Integer``) the sums of the weights ``coeff * n_P`` of their occurrences, the points of weight 0 dropped; ``unit``
    as in :func:`transform_points`.

    Raise ``OverflowError`` (before any work) if ``max |coeff| * max |n_P| * (NOUT + 1) >= 2^62`` (the weights are
    added in a C ``long``): the caller then uses :func:`transform_points` and merges the points itself.

    EXAMPLES::

        sage: from darmonpoints.padic.kernels.buffers import FmpzVec
        sage: from darmonpoints.padic.kernels.moebius import transform_merge, transform_points
        sage: from darmonpoints.padic.kernels.threads import KernelContext
        sage: ctx, N = KernelContext(2), 7^5
        sage: args = (FmpzVec.from_list([1, 0, 7, 1] * 3), [1, 2, -3], [0, 0, 0], FmpzVec.from_rows([[7], [14]], 2),
        ....:         [1, -1], [0, 2], 7, N, 0, 0, 1)
        sage: ys, ws, u = transform_merge(ctx, *args); ys.rows(2, width=1), ws
        ([], [])
        sage: transform_points(ctx, *args)[0].rows(2, width=1)
        [[0], [1], [0], [1], [0], [1]]
        sage: transform_merge(ctx, FmpzVec.from_list([1, 0, 7, 1]), [2^40], [0], FmpzVec.from_rows([[7]], 2),
        ....:                 [2^30], [0, 1], 7, N, 0, 0, 1)
        Traceback (most recent call last):
        ...
        OverflowError: weights too large for mobius_transform_merge_many
    """
    cdef _Transforms T
    cdef _hash_args H
    cdef slong i, k, j, m, cap, pos, nuniq, nchunks, wk, maxc = 0, maxn = 0, nout = 0, npts_k
    cdef int found
    cdef ulong h
    cdef slong * table = NULL
    cdef slong * uniq_idx = NULL
    cdef slong * uniq_w = NULL
    cdef ulong * uniq_hash = NULL
    cdef FmpzVec out
    cdef int nthreads
    # the bound on the merged weights, before any work (as the old kernel)
    for n in ns:
        maxn = max(maxn, abs(n))
    for k in range(len(coeffs)):
        maxc = max(maxc, abs(coeffs[k]))
        d = task_div[k]
        if 0 <= d < len(dstart) - 1:
            nout += dstart[d + 1] - dstart[d]
    if Integer(maxc) * Integer(maxn) * Integer(nout + 1) >= Integer(2) ** 62:
        raise OverflowError("weights too large for mobius_transform_merge_many")
    T = _Transforms()
    T.setup(mats, coeffs, task_div, xs, ns, dstart, p, N, t0, t1, dK, 1)
    nthreads = prepare_threads(ctx.threads)
    T.run(nthreads)
    nout = T.nout
    H.hashes = NULL
    try:
        # hashes of the points, in parallel
        H.ys = T.A.ys
        H.n = nout
        H.hashes = <ulong *> malloc((nout + 1) * sizeof(ulong))
        cap = 16
        while cap < 2 * nout:
            cap *= 2
        table = <slong *> malloc(cap * sizeof(slong))
        uniq_idx = <slong *> malloc((nout + 1) * sizeof(slong))
        uniq_w = <slong *> malloc((nout + 1) * sizeof(slong))
        uniq_hash = <ulong *> malloc((nout + 1) * sizeof(ulong))
        if H.hashes == NULL or table == NULL or uniq_idx == NULL or uniq_w == NULL or uniq_hash == NULL:
            raise MemoryError
        H.chunk = 4096
        nchunks = (nout + H.chunk - 1) // H.chunk
        if nchunks > 0:
            with nogil:
                parallel_do(<do_func_t> _hash_worker, &H, nchunks, nthreads)
        # merge, in the order of the points (task by task)
        for pos in range(cap):
            table[pos] = -1
        nuniq = 0
        with nogil:
            for k in range(T.ntasks):
                npts_k = T.A.dstart[T.A.divisor[k] + 1] - T.A.dstart[T.A.divisor[k]]
                for m in range(npts_k):
                    i = T.A.out_start[k] + m
                    wk = T.A.coeffs[k] * T.A.ns[T.A.dstart[T.A.divisor[k]] + m]
                    h = H.hashes[i]
                    pos = <slong> (h & <ulong> (cap - 1))
                    found = 0
                    while table[pos] != -1:
                        j = table[pos]
                        if (uniq_hash[j] == h and fmpz_equal(T.A.ys + 2 * uniq_idx[j], T.A.ys + 2 * i)
                                and fmpz_equal(T.A.ys + 2 * uniq_idx[j] + 1, T.A.ys + 2 * i + 1)):
                            uniq_w[j] += wk
                            found = 1
                            break
                        pos = (pos + 1) & (cap - 1)
                    if not found:
                        table[pos] = nuniq
                        uniq_idx[nuniq] = i
                        uniq_w[nuniq] = wk
                        uniq_hash[nuniq] = h
                        nuniq += 1
        m = 0
        for j in range(nuniq):
            if uniq_w[j] != 0:
                m += 1
        out = vec_new(2 * m)
        weights = []
        m = 0
        for j in range(nuniq):
            if uniq_w[j] == 0:
                continue
            i = uniq_idx[j]
            fmpz_set(out.data + 2 * m, T.A.ys + 2 * i)
            fmpz_set(out.data + 2 * m + 1, T.A.ys + 2 * i + 1)
            weights.append(Integer(uniq_w[j]))
            m += 1
        return out, weights, T.unit()
    finally:
        free(H.hashes)
        free(table)
        free(uniq_idx)
        free(uniq_w)
        free(uniq_hash)
