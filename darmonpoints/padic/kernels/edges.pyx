# distutils: libraries = flint gmp
r"""
The per-edge data of the DP integration (``integrals._locally_analytic_data``), in C, in parallel.

Successor of ``moments.edge_data_many`` (:2407): flat buffers in and out (see ``README.md``); the old signature is in
:mod:`darmonpoints.padic.kernels.adapters`.

For each edge (matrix `[[a, b], [c, d]]`) and each point `P` of the divisor, with `h_P = a P + b = p^{v_P} u_P`
(`u_P` a unit), it computes `x_P = (c P + d)/h_P` modulo `p^n`, the constant `c_0 = \prod_P (-u_P)^{n_P}` modulo
`p^W` and `\sum_P n_P v_P`. The inputs are known modulo `p^W` and all their digits are used as exact integers: `x_P`
is right modulo `p^{W - 2 v_P}` and `u_P` modulo `p^{W - v_P}`, so `c_0` is right modulo `p^{W - \max v_P}`. The
valuations assume an unramified `O` (`v(x_0 + x_1 g) = \min(v(x_0), v(x_1))`).

EXAMPLES:

Compared with the same computation in `\QQ_{7^2}`::

    sage: from darmonpoints.padic.kernels.buffers import FmpzVec
    sage: from darmonpoints.padic.kernels.edges import edge_data
    sage: from darmonpoints.padic.kernels.threads import KernelContext
    sage: p, W, n = 7, 40, 20
    sage: R.<y> = ZZ[]
    sage: K.<g> = Qq(p^2, W, modulus=y^2 - y + 3)
    sage: set_random_seed(3)
    sage: pts = [K([ZZ.random_element(p^W), ZZ.random_element(p^W)]) for _ in range(5)]
    sage: pts.append(p * K([1 + p * ZZ.random_element(p^W), ZZ.random_element(p^W)]))
    sage: ns = [1, -1, 2, -3, 1, 2]
    sage: edges = [(p * ZZ.random_element(p^W), 1 + p * ZZ.random_element(p^W), p * ZZ.random_element(p^W),
    ....:           p * ZZ.random_element(p^W)) for _ in range(3)] + [(1, 0, p^3, p^3)]
    sage: coords = lambda z: ([ZZ(c) for c in z.polynomial().list()] + [0, 0])[:2]
    sage: st, xs, c0, prec, c0val = edge_data(KernelContext(2), FmpzVec.from_list(flatten(edges)),
    ....:                                     FmpzVec.from_rows([coords(P) for P in pts], 2), ns, p, W, n, -3, 1, 2)
    sage: st, prec, c0val
    ([0, 0, 0, 0], [40, 40, 40, 39], [0, 0, 0, 4])
    sage: X = xs.rows(2)
    sage: all((K(X[6 * e + i]) - K(c * P + d) / K(a * P + b)).valuation() >= n
    ....:     for e, (a, b, c, d) in enumerate(edges) for i, P in enumerate(pts))
    True
    sage: all((K(c0.rows(2)[e]) - prod((-K(a * P + b)).unit_part()^m for P, m in zip(pts, ns))).valuation() >= prec[e]
    ....:     for e, (a, b, c, d) in enumerate(edges))
    True

An edge where some `x_P` is not in the maximal ideal (status 1)::

    sage: edge_data(KernelContext(1), FmpzVec.from_list([0, 1, 1, 0]), FmpzVec.from_rows([coords(P) for P in pts], 2),
    ....:           ns, p, W, n, -3, 1, 2)[0]
    [1]
"""
from libc.stdlib cimport free, malloc

from darmonpoints.padic.kernels._flint cimport (
    _fmpz_vec_clear,
    _fmpz_vec_init,
    do_func_t,
    fmpz_add,
    fmpz_clear,
    fmpz_divexact,
    fmpz_divisible,
    fmpz_init,
    fmpz_invmod,
    fmpz_is_zero,
    fmpz_mod,
    fmpz_mul,
    fmpz_neg,
    fmpz_one,
    fmpz_pow_ui,
    fmpz_remove,
    fmpz_zero,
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
from sage.libs.flint.types cimport fmpz, fmpz_t, slong, ulong

__all__ = ["edge_data"]


ctypedef struct _edge_args:
    ok_ctx O           # arithmetic modulo M = p^W
    fmpz * p
    fmpz * NX          # p^n: modulus of the output coordinates
    slong W
    slong n
    slong npts
    fmpz * P           # 2 coordinates of each point of the divisor (reduced modulo p^W)
    slong * ns         # multiplicity of each point
    fmpz * mats        # a, b, c, d of each edge (reduced modulo p^W)
    fmpz * xs          # 2 coordinates (modulo p^n) of x_P for each (edge, point)
    fmpz * c0          # 2 coordinates of the constant of each edge
    slong * c0val      # valuation part of the constant of each edge
    slong * vmax       # largest valuation of a P + b over the points of each edge
    int * status       # 0 ok, 1 subdivide, 2 not handled here


cdef inline slong _vp(const fmpz * x, const fmpz * p, slong cap, fmpz * tmp) noexcept nogil:
    cdef slong v
    if fmpz_is_zero(x):
        return cap
    v = <slong> fmpz_remove(tmp, x, p)
    return v if v < cap else cap


cdef void _edge_worker(slong e, void * vargs) noexcept nogil:
    cdef _edge_args * A = <_edge_args *> vargs
    cdef slong npts = A.npts
    cdef fmpz * tmp = _fmpz_vec_init(8)
    cdef fmpz * w = _fmpz_vec_init(12)
    cdef fmpz * num = _fmpz_vec_init(2 * npts + 2)
    cdef fmpz * norms = _fmpz_vec_init(npts + 1)
    cdef fmpz * prefix = _fmpz_vec_init(npts + 1)
    cdef slong * vs = <slong *> malloc((npts + 1) * sizeof(slong))
    if vs == NULL:
        A.status[e] = 2
    else:
        A.status[e] = _edge_task(A, e, tmp, w, num, norms, prefix, vs)
    free(vs)
    _fmpz_vec_clear(tmp, 8)
    _fmpz_vec_clear(w, 12)
    _fmpz_vec_clear(num, 2 * npts + 2)
    _fmpz_vec_clear(norms, npts + 1)
    _fmpz_vec_clear(prefix, npts + 1)


cdef int _edge_task(_edge_args * A, slong e, fmpz * tmp, fmpz * w, fmpz * num, fmpz * norms,
                    fmpz * prefix, slong * vs) noexcept nogil:
    r"""
    The data of the edge ``e``. Return 0, or 1 if the edge must be subdivided, or 2 if it is not handled here.
    """
    cdef ok_ctx * O = &A.O
    cdef fmpz * a = A.mats + 4 * e
    cdef slong W = A.W, npts = A.npts, i, v, vn, vmax = 0, c0val = 0, nP
    cdef fmpz * P
    cdef fmpz * u
    cdef fmpz * x
    fmpz_one(prefix + 0)
    for i in range(npts):
        P = A.P + 2 * i
        u = A.xs + 2 * (e * npts + i)
        # u = a P + b (made a unit below), num = c P + d
        fmpz_mul(tmp, a + 0, P)
        fmpz_add(tmp, tmp, a + 1)
        fmpz_mod(u, tmp, O.N)
        fmpz_mul(tmp, a + 0, P + 1)
        fmpz_mod(u + 1, tmp, O.N)
        fmpz_mul(tmp, a + 2, P)
        fmpz_add(tmp, tmp, a + 3)
        fmpz_mod(num + 2 * i, tmp, O.N)
        fmpz_mul(tmp, a + 2, P + 1)
        fmpz_mod(num + 2 * i + 1, tmp, O.N)
        v = _vp(u, A.p, W, tmp)
        vn = _vp(u + 1, A.p, W, tmp)
        if vn < v:
            v = vn
        vn = _vp(num + 2 * i, A.p, W, tmp)
        nP = _vp(num + 2 * i + 1, A.p, W, tmp)
        if nP < vn:
            vn = nP
        if vn < W and vn - v <= 0:
            return 1  # x_P is not in the maximal ideal
        if 4 * v >= W or 2 * vn >= W or W - 2 * v < A.n + 1:
            return 2  # not enough precision for a safe answer
        if v > 0:
            fmpz_pow_ui(w + 0, A.p, <ulong> v)
            fmpz_divexact(u, u, w + 0)
            fmpz_divexact(u + 1, u + 1, w + 0)
        vs[i] = v
        if v > vmax:
            vmax = v
        c0val += A.ns[i] * v
        ok_norm(norms + i, u, u + 1, O, tmp)
        fmpz_mul(tmp, prefix + i, norms + i)
        fmpz_mod(prefix + i + 1, tmp, O.N)
    # inverses of the norms (one modular inversion)
    if not fmpz_invmod(w + 1, prefix + npts, O.N):
        return 2
    for i in range(npts - 1, -1, -1):
        fmpz_mul(tmp, w + 1, prefix + i)
        fmpz_mul(w + 1, w + 1, norms + i)
        fmpz_mod(w + 1, w + 1, O.N)
        fmpz_mod(norms + i, tmp, O.N)
    # w + 2, w + 3: product of (-u)^n_P over n_P > 0; w + 4, w + 5: over n_P < 0
    fmpz_one(w + 2)
    fmpz_zero(w + 3)
    fmpz_one(w + 4)
    fmpz_zero(w + 5)
    for i in range(npts):
        u = A.xs + 2 * (e * npts + i)
        nP = A.ns[i]
        # constant: -u
        fmpz_neg(w + 6, u)
        fmpz_mod(w + 6, w + 6, O.N)
        fmpz_neg(w + 7, u + 1)
        fmpz_mod(w + 7, w + 7, O.N)
        if nP > 0:
            ok_mul_pow(w + 2, w + 3, w + 6, w + 7, <ulong> nP, O, tmp)
        elif nP < 0:
            ok_mul_pow(w + 4, w + 5, w + 6, w + 7, <ulong> (-nP), O, tmp)
        # x = num u^-1 / p^v, with u^-1 = conj(u) / N(u)
        ok_conj(w + 8, w + 9, u, u + 1, O, tmp)
        fmpz_mul(w + 8, w + 8, norms + i)
        fmpz_mod(w + 8, w + 8, O.N)
        fmpz_mul(w + 9, w + 9, norms + i)
        fmpz_mod(w + 9, w + 9, O.N)
        x = u  # overwrite u with x
        ok_mul(x, x + 1, num + 2 * i, num + 2 * i + 1, w + 8, w + 9, O, tmp)
        v = vs[i]
        if v > 0:
            fmpz_pow_ui(w + 0, A.p, <ulong> v)
            if not (fmpz_divisible(x, w + 0) and fmpz_divisible(x + 1, w + 0)):
                return 2
            fmpz_divexact(x, x, w + 0)
            fmpz_divexact(x + 1, x + 1, w + 0)
        fmpz_mod(x, x, A.NX)
        fmpz_mod(x + 1, x + 1, A.NX)
    if not ok_inv(w + 4, w + 5, w + 4, w + 5, O, tmp):
        return 2
    ok_mul(A.c0 + 2 * e, A.c0 + 2 * e + 1, w + 2, w + 3, w + 4, w + 5, O, tmp)
    A.c0val[e] = c0val
    A.vmax[e] = vmax
    return 0


def edge_data(ctx, FmpzVec mats, FmpzVec points, ns, p, slong W, slong n, t0, t1, slong dK):
    r"""
    The edge data of several edges at once, in parallel.

    INPUT (see ``README.md``):

    - ``ctx`` -- a :class:`~darmonpoints.padic.kernels.threads.KernelContext`
    - ``mats`` -- ``FmpzVec`` of length ``4 E``: the matrices of the edges, known modulo `p^W`
    - ``points`` -- ``FmpzVec``, 2 entries per point (the second ignored if ``dK = 1``): the points `P` of the divisor,
      known modulo `p^W`; ``ns`` -- their multiplicities
    - ``W`` -- the precision of the inputs; ``n`` -- the precision wanted for the `x_P`; ``t0``, ``t1``, ``dK``

    OUTPUT: the tuple ``(status, xs, c0, prec_c0, c0val)`` of lists of length ``E`` (``status``: 0 ok, 1 subdivide,
    2 not handled here, i.e. `4 v_P \ge W`, `2 v(cP + d) \ge W`, `W - 2 v_P \le n`, or a non-invertible norm), the
    ``FmpzVec`` ``xs`` (2 entries per (edge, point), edge after edge: `x_P` modulo `p^n`) and ``c0`` (2 entries per edge:
    `c_0` modulo `p^W`, right modulo `p^{\rm prec\_c0}`), and the integers ``prec_c0 = W - max v_P`` and
    ``c0val = sum n_P v_P``. The entries of an edge of nonzero status are meaningless.
    """
    cdef _edge_args A
    cdef fmpz * consts
    cdef slong nedges = mats.length // 4, npts = len(ns), i, e, j
    cdef int nthreads
    cdef FmpzVec xs, c0
    if dK not in (1, 2):
        raise NotImplementedError("only degree 1 or 2")
    if mats.length != 4 * nedges or points.length != 2 * npts:
        raise ValueError("inconsistent sizes of the buffers")
    if npts == 0:
        c0 = vec_new(2 * nedges)
        for e in range(nedges):
            fmpz_one(c0.data + 2 * e)
        return [0] * nedges, vec_new(0), c0, [W] * nedges, [0] * nedges
    consts = _fmpz_vec_init(5)  # p^W, p, p^n, t0, t1
    A.P = NULL
    A.mats = NULL
    A.ns = NULL
    A.c0val = NULL
    A.vmax = NULL
    A.status = NULL
    try:
        to_fmpz(consts + 1, p)
        fmpz_pow_ui(consts + 0, consts + 1, <ulong> W)
        fmpz_pow_ui(consts + 2, consts + 1, <ulong> n)
        if dK == 2:
            to_fmpz(consts + 3, t0)
            to_fmpz(consts + 4, t1)
        A.O.dK = dK
        A.O.N = consts + 0
        A.O.t0 = consts + 3
        A.O.t1 = consts + 4
        A.p = consts + 1
        A.NX = consts + 2
        A.W = W
        A.n = n
        A.npts = npts
        A.P = _fmpz_vec_init(2 * npts + 2)
        A.mats = _fmpz_vec_init(4 * nedges + 4)
        A.ns = <slong *> malloc((npts + 1) * sizeof(slong))
        A.c0val = <slong *> malloc((nedges + 1) * sizeof(slong))
        A.vmax = <slong *> malloc((nedges + 1) * sizeof(slong))
        A.status = <int *> malloc((nedges + 1) * sizeof(int))
        if A.ns == NULL or A.c0val == NULL or A.vmax == NULL or A.status == NULL:
            raise MemoryError
        for i in range(npts):
            fmpz_mod(A.P + 2 * i, points.data + 2 * i, A.O.N)
            if dK == 2:
                fmpz_mod(A.P + 2 * i + 1, points.data + 2 * i + 1, A.O.N)
            A.ns[i] = ns[i]
        for j in range(4 * nedges):
            fmpz_mod(A.mats + j, mats.data + j, A.O.N)
        for e in range(nedges):
            A.c0val[e] = 0
            A.vmax[e] = 0
        xs = vec_new(2 * nedges * npts)
        c0 = vec_new(2 * nedges)
        A.xs = xs.data
        A.c0 = c0.data
        nthreads = prepare_threads(ctx.threads)
        with nogil:
            parallel_do(<do_func_t> _edge_worker, &A, nedges, nthreads)
        status = [A.status[e] for e in range(nedges)]
        return status, xs, c0, [W - A.vmax[e] for e in range(nedges)], [A.c0val[e] for e in range(nedges)]
    finally:
        if A.P != NULL:
            _fmpz_vec_clear(A.P, 2 * npts + 2)
        if A.mats != NULL:
            _fmpz_vec_clear(A.mats, 4 * nedges + 4)
        free(A.ns)
        free(A.c0val)
        free(A.vmax)
        free(A.status)
        _fmpz_vec_clear(consts, 5)
