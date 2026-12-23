# distutils: libraries = flint gmp
r"""
Power sums of points of `O = \ZZ[g]/(g^2 - t_1 g - t_0)` (``dK = 2``) or `\ZZ` (``dK = 1``) modulo ``N``, by weight
class, with product trees, in parallel.

Successor of ``moments.power_sums_many`` (:1465) and ``power_sums_by_class`` (:1444); flat buffers in and out (see
``README.md``), the old signatures in :mod:`darmonpoints.padic.kernels.adapters`.

For each class (weight `w`, points `y_k`) it computes `D_w = \prod (1 - y_k T)` with a product tree (leaves of
``leaf`` points, one product of series per node), and then the sum of the fractions, added in pairs,

.. MATH::

    \sum_m S_{m + 1} T^m = \sum_k \frac{w_k y_k}{1 - y_k T} = - \sum_w w \frac{D_w'}{D_w},

so that one series is inverted per problem. The leaves, the levels of the trees and of the sums, and the quotients
of all the problems are computed in parallel. The result is the unique residue of `S_m` modulo ``N``: it depends
neither on ``leaf`` nor on the number of threads.

EXAMPLES::

    sage: from darmonpoints.padic.kernels.buffers import FmpzVec
    sage: from darmonpoints.padic.kernels.powersums import power_sums
    sage: from darmonpoints.padic.kernels.threads import KernelContext
    sage: ys = FmpzVec.from_rows([[2], [3]], 2)
    sage: power_sums(KernelContext(1), ys, [0, 1, 2], FmpzVec.from_list([1, 5]), [0, 2], 4, 1000, 0, 0, 1).tolist()
    [6, 17, 49, 143]
    sage: [2^m + 5 * 3^m for m in range(4)]
    [6, 17, 49, 143]
"""
from libc.stdlib cimport free, malloc

from darmonpoints.padic.kernels._flint cimport (
    _fmpz_vec_clear,
    _fmpz_vec_init,
    do_func_t,
    fmpz_add_ui,
    fmpz_addmul,
    fmpz_clear,
    fmpz_init,
    fmpz_mod,
    fmpz_mul,
    fmpz_neg,
    fmpz_one,
    fmpz_poly_add,
    fmpz_poly_clear,
    fmpz_poly_derivative,
    fmpz_poly_get_coeff_fmpz,
    fmpz_poly_init,
    fmpz_poly_mullow,
    fmpz_poly_neg,
    fmpz_poly_one,
    fmpz_poly_scalar_addmul_fmpz,
    fmpz_poly_scalar_mod_fmpz,
    fmpz_poly_scalar_mul_fmpz,
    fmpz_poly_set_coeff_fmpz,
    fmpz_poly_sub,
    fmpz_poly_swap,
    fmpz_poly_zero,
    fmpz_set,
    fmpz_set_si,
    fmpz_sgn,
    fmpz_sub,
    fmpz_zero,
    parallel_do,
    prepare_threads,
    to_fmpz,
)
from darmonpoints.padic.kernels.buffers cimport FmpzVec, vec_new
from sage.libs.flint.types cimport fmpz, fmpz_poly_struct, fmpz_t, slong

__all__ = ["power_sums"]


ctypedef struct _ps_args:
    slong dK
    slong len            # series are truncated at T^len
    fmpz * N             # modulus
    fmpz * t0            # g^2 = t1 g + t0
    fmpz * t1
    fmpz * ys            # 2 coordinates of each point
    slong * leaf_start   # the leaf k has the points leaf_start[k] <= i < leaf_start[k + 1]
    fmpz_poly_struct * nodes      # 2 polynomials (coordinates) per node
    fmpz_poly_struct * newnodes
    slong * src1         # node newnodes[k] = nodes[src1[k]] * nodes[src2[k]] (or a copy if src2[k] < 0)
    slong * src2
    slong * roots        # root node of each class
    fmpz * w             # weight of each class
    fmpz_poly_struct * fnum       # fractions: 2 polynomials per numerator
    fmpz_poly_struct * fden       # and per denominator
    fmpz_poly_struct * gnum
    fmpz_poly_struct * gden


cdef void _opoly_mul(fmpz_poly_struct * r, const fmpz_poly_struct * a,
                     const fmpz_poly_struct * b, slong len, _ps_args * C) noexcept nogil:
    r"""
    ``r = a * b`` modulo ``(T^len, N)``, for series with coefficients in `O` (pairs of coordinates), with three
    products of polynomials. ``r`` must not alias ``a`` or ``b``.
    """
    cdef fmpz_poly_struct t[3]
    if C.dK == 1:
        fmpz_poly_mullow(r, a, b, len)
        fmpz_poly_scalar_mod_fmpz(r, r, C.N)
        return
    fmpz_poly_init(t + 0)
    fmpz_poly_init(t + 1)
    fmpz_poly_init(t + 2)
    fmpz_poly_mullow(t + 0, a, b, len)              # a0 b0
    fmpz_poly_mullow(t + 1, a + 1, b + 1, len)      # a1 b1
    fmpz_poly_add(r, a, a + 1)
    fmpz_poly_add(t + 2, b, b + 1)
    fmpz_poly_mullow(r + 1, r, t + 2, len)          # (a0 + a1)(b0 + b1)
    fmpz_poly_sub(r + 1, r + 1, t + 0)
    fmpz_poly_sub(r + 1, r + 1, t + 1)
    fmpz_poly_scalar_addmul_fmpz(r + 1, t + 1, C.t1)
    fmpz_poly_scalar_addmul_fmpz(t + 0, t + 1, C.t0)
    fmpz_poly_swap(r, t + 0)
    fmpz_poly_scalar_mod_fmpz(r, r, C.N)
    fmpz_poly_scalar_mod_fmpz(r + 1, r + 1, C.N)
    fmpz_poly_clear(t + 0)
    fmpz_poly_clear(t + 1)
    fmpz_poly_clear(t + 2)


cdef void _ps_leaf(slong k, void * vargs) noexcept nogil:
    r"""
    The node ``k``: the product of the `1 - y T` over the points of the leaf.
    """
    cdef _ps_args * C = <_ps_args *> vargs
    cdef slong len = C.len
    cdef fmpz * c0 = _fmpz_vec_init(len)
    cdef fmpz * c1 = _fmpz_vec_init(len)
    cdef fmpz_t tmp, r0, r1
    cdef fmpz * y0
    cdef fmpz * y1
    cdef slong i, j, deg = 0
    fmpz_init(tmp)
    fmpz_init(r0)
    fmpz_init(r1)
    fmpz_one(c0 + 0)
    for i in range(C.leaf_start[k], C.leaf_start[k + 1]):
        y0 = C.ys + 2 * i
        y1 = C.ys + 2 * i + 1
        deg = min(deg + 1, len - 1)
        for j in range(deg, 0, -1):
            # c_j <- c_j - y c_{j-1}
            fmpz_mul(tmp, c1 + j - 1, y1)
            fmpz_mul(r0, c0 + j - 1, y0)
            fmpz_addmul(r0, C.t0, tmp)
            fmpz_mul(r1, c0 + j - 1, y1)
            fmpz_addmul(r1, c1 + j - 1, y0)
            fmpz_addmul(r1, C.t1, tmp)
            fmpz_sub(r0, c0 + j, r0)
            fmpz_sub(r1, c1 + j, r1)
            fmpz_mod(c0 + j, r0, C.N)
            fmpz_mod(c1 + j, r1, C.N)
    for j in range(deg + 1):
        fmpz_poly_set_coeff_fmpz(C.nodes + 2 * k, j, c0 + j)
        fmpz_poly_set_coeff_fmpz(C.nodes + 2 * k + 1, j, c1 + j)
    _fmpz_vec_clear(c0, len)
    _fmpz_vec_clear(c1, len)
    fmpz_clear(tmp)
    fmpz_clear(r0)
    fmpz_clear(r1)


cdef void _ps_level(slong k, void * vargs) noexcept nogil:
    cdef _ps_args * C = <_ps_args *> vargs
    if C.src2[k] < 0:
        fmpz_poly_swap(C.newnodes + 2 * k, C.nodes + 2 * C.src1[k])
        fmpz_poly_swap(C.newnodes + 2 * k + 1, C.nodes + 2 * C.src1[k] + 1)
    else:
        _opoly_mul(C.newnodes + 2 * k, C.nodes + 2 * C.src1[k],
                   C.nodes + 2 * C.src2[k], C.len, C)


cdef void _ps_fraction(slong c, void * vargs) noexcept nogil:
    r"""
    The fraction `w D' / D` of the class ``c`` (with `D` its product).
    """
    cdef _ps_args * C = <_ps_args *> vargs
    cdef fmpz_poly_struct * D = C.nodes + 2 * C.roots[c]
    cdef slong r
    for r in range(2):
        fmpz_poly_derivative(C.fnum + 2 * c + r, D + r)
        fmpz_poly_scalar_mul_fmpz(C.fnum + 2 * c + r, C.fnum + 2 * c + r, C.w + c)
        fmpz_poly_scalar_mod_fmpz(C.fnum + 2 * c + r, C.fnum + 2 * c + r, C.N)
        fmpz_poly_swap(C.fden + 2 * c + r, D + r)


cdef void _ps_merge(slong k, void * vargs) noexcept nogil:
    r"""
    ``g[k] = f[src1[k]] + f[src2[k]]`` (or ``f[src1[k]]`` if ``src2[k] < 0``), for the fractions ``f = fnum / fden``.
    """
    cdef _ps_args * C = <_ps_args *> vargs
    cdef slong a = C.src1[k], b = C.src2[k], r
    cdef fmpz_poly_struct t[2]
    if b < 0:
        for r in range(2):
            fmpz_poly_swap(C.gnum + 2 * k + r, C.fnum + 2 * a + r)
            fmpz_poly_swap(C.gden + 2 * k + r, C.fden + 2 * a + r)
        return
    fmpz_poly_init(t + 0)
    fmpz_poly_init(t + 1)
    _opoly_mul(C.gnum + 2 * k, C.fnum + 2 * a, C.fden + 2 * b, C.len, C)
    _opoly_mul(t, C.fnum + 2 * b, C.fden + 2 * a, C.len, C)
    for r in range(2):
        fmpz_poly_add(C.gnum + 2 * k + r, C.gnum + 2 * k + r, t + r)
        fmpz_poly_scalar_mod_fmpz(C.gnum + 2 * k + r, C.gnum + 2 * k + r, C.N)
    _opoly_mul(C.gden + 2 * k, C.fden + 2 * a, C.fden + 2 * b, C.len, C)
    fmpz_poly_clear(t + 0)
    fmpz_poly_clear(t + 1)


cdef void _ps_quotient(slong k, void * vargs) noexcept nogil:
    r"""
    ``gnum[k] = fnum[k] / fden[k]`` (truncated at `T^{len - 1}`), with the inverse of the denominator (constant term
    1) computed by Newton's method.
    """
    cdef _ps_args * C = <_ps_args *> vargs
    cdef fmpz_poly_struct * D = C.fden + 2 * k
    cdef fmpz_poly_struct inv[2]
    cdef fmpz_poly_struct e[2]
    cdef fmpz_poly_struct t[2]
    cdef fmpz_t two
    cdef slong prec = 1, L = C.len - 1, r
    for r in range(2):
        fmpz_poly_init(inv + r)
        fmpz_poly_init(e + r)
        fmpz_poly_init(t + r)
    fmpz_init(two)
    fmpz_poly_one(inv + 0)
    while prec < L:
        prec = min(2 * prec, L)
        _opoly_mul(e, D, inv, prec, C)
        # e <- 2 - D inv
        for r in range(2):
            fmpz_poly_neg(e + r, e + r)
        fmpz_poly_get_coeff_fmpz(two, e + 0, 0)
        fmpz_add_ui(two, two, 2)
        fmpz_poly_set_coeff_fmpz(e + 0, 0, two)
        _opoly_mul(t, inv, e, prec, C)
        for r in range(2):
            fmpz_poly_swap(inv + r, t + r)
    _opoly_mul(C.gnum + 2 * k, C.fnum + 2 * k, inv, L, C)
    for r in range(2):
        fmpz_poly_clear(inv + r)
        fmpz_poly_clear(e + r)
        fmpz_poly_clear(t + r)
    fmpz_clear(two)


cdef class _PSData:
    r"""
    The C data of one call of :func:`power_sums` (freed with the object).
    """
    cdef _ps_args C
    cdef fmpz * consts       # N, t0, t1, scratch
    cdef slong nleaves, nclasses, nprob
    cdef slong * class_nodes
    cdef slong * prob_fracs
    cdef slong * class_size

    def __cinit__(self, slong nleaves, slong nclasses, slong nprob):
        cdef slong i
        self.nleaves = nleaves
        self.nclasses = nclasses
        self.nprob = nprob
        self.consts = _fmpz_vec_init(4)
        self.C.N = self.consts + 0
        self.C.t0 = self.consts + 1
        self.C.t1 = self.consts + 2
        self.C.w = _fmpz_vec_init(nclasses + 1)
        self.C.leaf_start = <slong *> malloc((nleaves + 1) * sizeof(slong))
        self.C.nodes = <fmpz_poly_struct *> malloc((2 * nleaves + 2) * sizeof(fmpz_poly_struct))
        self.C.newnodes = <fmpz_poly_struct *> malloc((2 * nleaves + 2) * sizeof(fmpz_poly_struct))
        self.C.src1 = <slong *> malloc((nleaves + nclasses + 1) * sizeof(slong))
        self.C.src2 = <slong *> malloc((nleaves + nclasses + 1) * sizeof(slong))
        self.C.roots = <slong *> malloc((nclasses + 1) * sizeof(slong))
        self.C.fnum = <fmpz_poly_struct *> malloc((2 * nclasses + 2) * sizeof(fmpz_poly_struct))
        self.C.fden = <fmpz_poly_struct *> malloc((2 * nclasses + 2) * sizeof(fmpz_poly_struct))
        self.C.gnum = <fmpz_poly_struct *> malloc((2 * nclasses + 2) * sizeof(fmpz_poly_struct))
        self.C.gden = <fmpz_poly_struct *> malloc((2 * nclasses + 2) * sizeof(fmpz_poly_struct))
        self.class_nodes = <slong *> malloc((nclasses + 1) * sizeof(slong))
        self.class_size = <slong *> malloc((nclasses + 1) * sizeof(slong))
        self.prob_fracs = <slong *> malloc((nprob + 1) * sizeof(slong))
        if (self.C.leaf_start == NULL or self.C.nodes == NULL or self.C.newnodes == NULL or self.C.src1 == NULL
                or self.C.src2 == NULL or self.C.roots == NULL or self.C.fnum == NULL or self.C.fden == NULL
                or self.C.gnum == NULL or self.C.gden == NULL or self.class_nodes == NULL
                or self.class_size == NULL or self.prob_fracs == NULL):
            raise MemoryError
        for i in range(2 * nleaves + 2):
            fmpz_poly_init(self.C.nodes + i)
            fmpz_poly_init(self.C.newnodes + i)
        for i in range(2 * nclasses + 2):
            fmpz_poly_init(self.C.fnum + i)
            fmpz_poly_init(self.C.fden + i)
            fmpz_poly_init(self.C.gnum + i)
            fmpz_poly_init(self.C.gden + i)

    def __dealloc__(self):
        cdef slong i
        if self.C.nodes != NULL and self.C.newnodes != NULL:
            for i in range(2 * self.nleaves + 2):
                fmpz_poly_clear(self.C.nodes + i)
                fmpz_poly_clear(self.C.newnodes + i)
        if self.C.fnum != NULL and self.C.fden != NULL and self.C.gnum != NULL and self.C.gden != NULL:
            for i in range(2 * self.nclasses + 2):
                fmpz_poly_clear(self.C.fnum + i)
                fmpz_poly_clear(self.C.fden + i)
                fmpz_poly_clear(self.C.gnum + i)
                fmpz_poly_clear(self.C.gden + i)
        _fmpz_vec_clear(self.C.w, self.nclasses + 1)
        _fmpz_vec_clear(self.consts, 4)
        free(self.C.leaf_start)
        free(self.C.nodes)
        free(self.C.newnodes)
        free(self.C.src1)
        free(self.C.src2)
        free(self.C.roots)
        free(self.C.fnum)
        free(self.C.fden)
        free(self.C.gnum)
        free(self.C.gden)
        free(self.class_nodes)
        free(self.class_size)
        free(self.prob_fracs)


def power_sums(ctx, FmpzVec ys, class_start, FmpzVec class_w, prob_start, slong nterms, N, t0, t1, slong dK,
               slong leaf=32):
    r"""
    The power sums `S_m = \sum_k w_k y_k^m` (`0 \le m <` ``nterms``) modulo ``N`` of several problems.

    INPUT (see ``README.md``):

    - ``ctx`` -- a :class:`~darmonpoints.padic.kernels.threads.KernelContext`
    - ``ys`` -- ``FmpzVec``, 2 entries per point (the second ignored if ``dK = 1``): the points of all the classes
    - ``class_start`` -- the ``C + 1`` offsets of the classes in ``ys`` (points); a class may be empty
    - ``class_w`` -- ``FmpzVec`` of length ``C``: the weight of each class
    - ``prob_start`` -- the ``Q + 1`` offsets of the problems in the list of classes
    - ``nterms``, ``N``, ``t0``, ``t1``, ``dK``; ``leaf`` -- the number of points per leaf of the product trees

    OUTPUT: an ``FmpzVec`` of length ``Q dK nterms``; entry ``(q dK + r) nterms + m`` is the coordinate ``r`` of
    `S_m` of problem ``q``, in `[0, N)`. (`S_0 = \sum w_k`, coordinate 1 zero.)

    EXAMPLES:

    In `\ZZ[i]` (`g^2 = -1`), compared with a direct computation, and with other leaf sizes and threads::

        sage: from darmonpoints.padic.kernels.buffers import FmpzVec
        sage: from darmonpoints.padic.kernels.powersums import power_sums
        sage: from darmonpoints.padic.kernels.threads import KernelContext
        sage: S.<g> = ZZ[]; S = S.quotient(g^2 + 1)
        sage: N, n = 7^10, 12
        sage: set_random_seed(1)
        sage: pts = [[ZZ.random_element(N), ZZ.random_element(N)] for _ in range(70)]
        sage: ws = [-1, 3, 4]
        sage: args = (FmpzVec.from_rows(pts, 2), [0, 30, 30, 70], FmpzVec.from_list(ws), [0, 3], n, N, -1, 0, 2)
        sage: ans = power_sums(KernelContext(1), *args, leaf=8)
        sage: direct = [S(sum(w * S(y)^m for w, (a, b) in zip(ws, [(0, 30), (30, 30), (30, 70)]) for y in pts[a:b]))
        ....:           for m in range(n)]
        sage: ans.tolist() == [ZZ(x.lift()[r]) % N for r in range(2) for x in direct]
        True
        sage: power_sums(KernelContext(3), *args, leaf=5) == ans
        True
    """
    cdef slong K, nclasses, nprob, nleaves = 0, i, k, c, q, r, start, size, m, nnew, nnodes, a, b
    cdef int nthreads
    cdef _PSData D
    cdef FmpzVec out
    cdef fmpz * w
    if dK not in (1, 2):
        raise NotImplementedError("only degree 1 or 2")
    if leaf < 1:
        raise ValueError("the leaf size must be positive")
    nclasses = len(class_start) - 1
    nprob = len(prob_start) - 1
    if nclasses < 0 or nprob < 0:
        raise ValueError("the offsets must have at least one entry")
    if class_w.length != nclasses:
        raise ValueError("one weight per class")
    K = ys.length // 2
    if ys.length != 2 * K or class_start[0] != 0 or class_start[nclasses] != K:
        raise ValueError("class_start must go from 0 to the number of points")
    if prob_start[0] != 0 or prob_start[nprob] != nclasses:
        raise ValueError("prob_start must go from 0 to the number of classes")
    for c in range(nclasses):
        if class_start[c + 1] < class_start[c]:
            raise ValueError("class_start must be non-decreasing")
        nleaves += (class_start[c + 1] - class_start[c] + leaf - 1) // leaf
    for q in range(nprob):
        if prob_start[q + 1] < prob_start[q]:
            raise ValueError("prob_start must be non-decreasing")
    out = vec_new(nprob * dK * (nterms if nterms > 0 else 0))
    if nterms <= 0:
        return out
    D = _PSData(nleaves, nclasses, nprob)
    to_fmpz(D.consts + 0, N)
    if fmpz_sgn(D.consts + 0) <= 0:
        raise ValueError("the modulus must be positive")
    to_fmpz(D.consts + 1, t0)
    to_fmpz(D.consts + 2, t1)
    D.C.dK = dK
    D.C.len = nterms
    D.C.ys = ys.data
    # S_0 = sum of the weights of the points (the same for every class, empty ones included)
    w = D.consts + 3
    for q in range(nprob):
        fmpz_zero(w)
        for c in range(prob_start[q], prob_start[q + 1]):
            if class_start[c + 1] > class_start[c]:
                _addmul_si(w, class_w.data + c, class_start[c + 1] - class_start[c])
        fmpz_mod(out.data + q * dK * nterms, w, D.C.N)
    # the leaves of the nonempty classes, which are renumbered 0, ..., nnonempty - 1
    k = 0
    m = 0
    for c in range(nclasses):
        size = class_start[c + 1] - class_start[c]
        if size == 0:
            continue
        fmpz_set(D.C.w + m, class_w.data + c)
        D.class_nodes[m] = 0
        for start in range(class_start[c], class_start[c + 1], leaf):
            D.C.leaf_start[k] = start
            k += 1
            D.class_nodes[m] += 1
        m += 1
    D.C.leaf_start[k] = K
    nclasses = m  # the nonempty classes
    nthreads = prepare_threads(ctx.threads)
    with nogil:
        parallel_do(<do_func_t> _ps_leaf, &D.C, nleaves, nthreads)
    # the product trees, all the classes at the same time
    nnodes = nleaves
    while True:
        nnew = 0
        start = 0
        for c in range(nclasses):
            size = D.class_nodes[c]
            for k in range(0, size - 1, 2):
                D.C.src1[nnew] = start + k
                D.C.src2[nnew] = start + k + 1
                nnew += 1
            if size % 2:
                D.C.src1[nnew] = start + size - 1
                D.C.src2[nnew] = -1
                nnew += 1
            start += size
            D.class_nodes[c] = (size + 1) // 2
        if nnew == nnodes:
            break  # one node per class
        for i in range(2 * nnew):
            fmpz_poly_zero(D.C.newnodes + i)
        with nogil:
            parallel_do(<do_func_t> _ps_level, &D.C, nnew, nthreads)
        D.C.nodes, D.C.newnodes = D.C.newnodes, D.C.nodes
        nnodes = nnew
    for c in range(nclasses):
        D.C.roots[c] = c
    if nterms == 1 or nclasses == 0:
        return out
    # the fractions w D_w' / D_w, and their sums for each problem
    with nogil:
        parallel_do(<do_func_t> _ps_fraction, &D.C, nclasses, nthreads)
    for q in range(nprob):
        D.prob_fracs[q] = 0
        for c in range(prob_start[q], prob_start[q + 1]):
            if class_start[c + 1] > class_start[c]:
                D.prob_fracs[q] += 1
    m = nclasses
    while True:
        nnew = 0
        start = 0
        for q in range(nprob):
            size = D.prob_fracs[q]
            for k in range(0, size - 1, 2):
                D.C.src1[nnew] = start + k
                D.C.src2[nnew] = start + k + 1
                nnew += 1
            if size % 2:
                D.C.src1[nnew] = start + size - 1
                D.C.src2[nnew] = -1
                nnew += 1
            start += size
            D.prob_fracs[q] = (size + 1) // 2
        if nnew == m:
            break  # one fraction per (nonempty) problem
        for i in range(2 * nnew):
            fmpz_poly_zero(D.C.gnum + i)
            fmpz_poly_zero(D.C.gden + i)
        with nogil:
            parallel_do(<do_func_t> _ps_merge, &D.C, nnew, nthreads)
        D.C.fnum, D.C.gnum = D.C.gnum, D.C.fnum
        D.C.fden, D.C.gden = D.C.gden, D.C.fden
        m = nnew
    with nogil:
        parallel_do(<do_func_t> _ps_quotient, &D.C, m, nthreads)
    # S_{m+1} = - (sum_w w D_w' / D_w)_m
    k = 0
    for q in range(nprob):
        if D.prob_fracs[q] == 0:
            continue
        for r in range(dK):
            for i in range(nterms - 1):
                fmpz_poly_get_coeff_fmpz(w, D.C.gnum + 2 * k + r, i)
                fmpz_neg(w, w)
                fmpz_mod(out.data + (q * dK + r) * nterms + i + 1, w, D.C.N)
        k += 1
    return out


cdef inline void _addmul_si(fmpz * r, const fmpz * x, slong n) noexcept:
    # r += x n
    cdef fmpz_t t
    fmpz_init(t)
    fmpz_set_si(t, n)
    fmpz_addmul(r, x, t)
    fmpz_clear(t)
