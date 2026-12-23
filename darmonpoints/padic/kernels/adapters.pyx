# distutils: libraries = flint gmp
r"""
The old signatures of ``darmonpoints.moments`` on the new kernels (from/to nested lists, task lists and
``Matrix_integer_dense``).

Used by the equivalence tests (bit for bit with the old module: same values, same containers, same ``Integer`` /
``int`` types) and, from Stage 5, by ``compat/``. Every function takes an optional keyword ``ctx``
(:class:`~darmonpoints.padic.kernels.threads.KernelContext`); without it the context is built from the environment
(``DARMONPOINTS_NUM_THREADS``), as the old module's default. There is no ``set_num_threads`` / ``get_num_threads``
(module state): pass a context instead.

EXAMPLES::

    sage: from darmonpoints.padic.kernels import adapters
    sage: from darmonpoints import moments
    sage: adapters.moebius_moment_matrix(1, 2, 5, 3, 5^3, 3) == moments.moebius_moment_matrix(1, 2, 5, 3, 5^3, 3)
    True
    sage: adapters.power_sums_by_class([(1, [[2]]), (5, [[3]])], 4, 1000, 0, 0, 1)
    [[6, 17, 49, 143]]
"""
from darmonpoints.padic.kernels._flint cimport to_fmpz
from darmonpoints.padic.kernels.buffers cimport FmpzVec, vec_new
from sage.libs.flint.types cimport slong
from sage.rings.integer cimport Integer

from sage.arith.misc import gcd

from darmonpoints.padic import linalg as _linalg
from darmonpoints.padic.kernels import accumulate as _acc
from darmonpoints.padic.kernels import edges as _edges
from darmonpoints.padic.kernels import moebius as _moebius
from darmonpoints.padic.kernels import powersums as _ps
from darmonpoints.padic.kernels.threads import KernelContext

__all__ = [
    "moebius_moment_matrix",
    "moebius_moment_accumulate",
    "moebius_moment_accumulate_scaled",
    "moebius_moment_accumulate_scaled_many",
    "reduce_scaled_matrix",
    "scaled_matvec",
    "filtration_valuation",
    "filtration_weighted_valuation",
    "divexact_inplace",
    "add_block_scaled",
    "matrix_axpy",
    "mobius_transform_points",
    "mobius_transform_points_many",
    "mobius_transform_merge_many",
    "power_sums_by_class",
    "power_sums_many",
    "edge_data_many",
]


cdef _ctx(ctx):
    return KernelContext.from_settings() if ctx is None else ctx


# ---- moments and U_p ------------------------------------------------------------------------------------------

# the same signatures as the old functions (no context): the kernels themselves
moebius_moment_matrix = _moebius.moment_matrix
moebius_moment_accumulate = _acc.accumulate
divexact_inplace = _linalg.divexact_inplace
add_block_scaled = _linalg.add_block_scaled
matrix_axpy = _linalg.matrix_axpy


def moebius_moment_accumulate_scaled(U, slong r0, slong c0, coeff, a, b, c, d, p, slong n, slong depth, ctx=None):
    moebius_moment_accumulate_scaled_many(U, [(a, b, c, d, [(r0, c0, coeff)])], p, n, depth, ctx=ctx)


def moebius_moment_accumulate_scaled_many(U, list products, p, slong n, slong depth, ctx=None):
    cdef slong nprods = len(products), ntargets = 0, k, j, tt
    cdef FmpzVec mats, coeffs
    if depth <= 0 or n <= 0 or nprods == 0:
        return
    for prod in products:
        ntargets += len(prod[4])
    mats = vec_new(4 * nprods)
    coeffs = vec_new(ntargets)
    tstart = [0] * (nprods + 1)
    rows = [0] * ntargets
    cols = [0] * ntargets
    tt = 0
    for k in range(nprods):
        prod = products[k]
        for j in range(4):
            to_fmpz(mats.data + 4 * k + j, prod[j])
        tstart[k] = tt
        for r0, c0, coeff in prod[4]:
            rows[tt] = r0
            cols[tt] = c0
            to_fmpz(coeffs.data + tt, coeff)
            tt += 1
    tstart[nprods] = tt
    _acc.accumulate_scaled(_ctx(ctx), U, mats, tstart, rows, cols, coeffs, p, n, depth)


def reduce_scaled_matrix(U, p, slong n, slong depth, ctx=None):
    _linalg.reduce_scaled_matrix(_ctx(ctx), U, p, n, depth)


def scaled_matvec(U, v, p, slong n, slong depth, ctx=None):
    return _linalg.scaled_matvec(_ctx(ctx), U, v, p, n, depth)


def filtration_valuation(v, p, slong n, slong depth, ctx=None):
    return _linalg.filtration_valuation(_ctx(ctx), v, p, n, depth)


def filtration_weighted_valuation(v, p, slong n, slong depth, ctx=None):
    return _linalg.filtration_weighted_valuation(_ctx(ctx), v, p, n, depth)


# ---- Moebius transforms ---------------------------------------------------------------------------------------

cdef tuple _flatten_divisors(list divisors, slong dK):
    r"""
    ``(xs, ns, dstart, nslists)`` from the old list of pairs ``(xs, ns)``.
    """
    cdef slong npts = 0, i = 0, k, m, ndiv = len(divisors)
    cdef FmpzVec X
    for xs, ns in divisors:
        npts += len(xs)
    X = vec_new(2 * npts)
    flat_ns = [0] * npts
    dstart = [0] * (ndiv + 1)
    for k in range(ndiv):
        xs, ns = divisors[k]
        dstart[k] = i
        for m in range(len(xs)):
            P = xs[m]
            to_fmpz(X.data + 2 * i, P[0])
            if dK == 2:
                to_fmpz(X.data + 2 * i + 1, P[1])
            flat_ns[i] = ns[m]
            i += 1
    dstart[ndiv] = i
    return X, flat_ns, dstart


cdef tuple _flatten_tasks(list tasks):
    cdef slong ntasks = len(tasks), k, j
    cdef FmpzVec M = vec_new(4 * ntasks)
    coeffs = [0] * ntasks
    task_div = [0] * ntasks
    for k in range(ntasks):
        tsk = tasks[k]
        for j in range(4):
            to_fmpz(M.data + 4 * k + j, tsk[j])
        coeffs[k] = tsk[4]
        task_div[k] = tsk[5]
    return M, coeffs, task_div


cdef list _unit_coords(FmpzVec u, slong dK):
    return [u[0], u[1]] if dK == 2 else [u[0]]


def mobius_transform_points(a, b, c, d, list xs, list ns, coeff, p, N, t0, t1, slong dK, ctx=None):
    cdef FmpzVec X, ys
    if gcd(Integer(d) % Integer(N), Integer(N)) != 1:
        raise ZeroDivisionError("d is not a unit")
    X, flat_ns, dstart = _flatten_divisors([(xs, ns)], dK)
    ys, u = _moebius.transform_points(_ctx(ctx), FmpzVec.from_list([a, b, c, d]), [coeff], [0], X, flat_ns, dstart,
                                      p, N, t0, t1, dK, True)
    points = ys.rows(2, width=dK)
    weights = [Integer(coeff) * ns[k] for k in range(len(ns))]
    return points, weights, _unit_coords(u, dK)


def mobius_transform_points_many(list tasks, list divisors, p, N, t0, t1, slong dK, bint with_constant=True,
                                 ctx=None):
    cdef FmpzVec X, M, ys
    cdef slong k, m, i
    X, flat_ns, dstart = _flatten_divisors(divisors, dK)
    M, coeffs, task_div = _flatten_tasks(tasks)
    ys, u = _moebius.transform_points(_ctx(ctx), M, coeffs, task_div, X, flat_ns, dstart, p, N, t0, t1, dK,
                                      with_constant)
    points = ys.rows(2, width=dK)
    weights = []
    for k in range(len(tasks)):
        ns = divisors[task_div[k]][1]
        c = Integer(<slong> coeffs[k])
        for m in range(len(ns)):
            weights.append(c * ns[m])
    if not with_constant:
        return points, weights, None
    return points, weights, _unit_coords(u, dK)


def mobius_transform_merge_many(list tasks, list divisors, p, N, t0, t1, slong dK, ctx=None):
    cdef FmpzVec X, M, ys
    cdef slong j
    X, flat_ns, dstart = _flatten_divisors(divisors, dK)
    M, coeffs, task_div = _flatten_tasks(tasks)
    ys, weights, u = _moebius.transform_merge(_ctx(ctx), M, coeffs, task_div, X, flat_ns, dstart, p, N, t0, t1, dK)
    classes = {}
    pts = ys.rows(2, width=dK)
    for j in range(len(weights)):
        y = tuple(pts[j])
        w = weights[j]
        try:
            classes[w].append(y)
        except KeyError:
            classes[w] = [y]
    return list(classes.items()), _unit_coords(u, dK)


# ---- power sums -----------------------------------------------------------------------------------------------

def power_sums_by_class(list classes, slong n, N, t0, t1, slong dK, slong B=32, ctx=None):
    return power_sums_many([classes], n, N, t0, t1, dK, B, ctx=ctx)[0]


def power_sums_many(list problems, slong n, N, t0, t1, slong dK, slong B=32, ctx=None):
    cdef slong K = 0, i = 0, c = 0, nclasses = 0, q, r
    cdef FmpzVec Y, Wv, S
    if n <= 0:
        return [[[] for _ in range(dK)] for _ in problems]
    for prob in problems:
        for wc, pts in prob:
            K += len(pts)
            nclasses += 1
    Y = vec_new(2 * K)
    Wv = vec_new(nclasses)
    class_start = [0] * (nclasses + 1)
    prob_start = [0] * (len(problems) + 1)
    for q in range(len(problems)):
        prob_start[q] = c
        for wc, pts in problems[q]:
            to_fmpz(Wv.data + c, wc)
            class_start[c] = i
            for y in pts:
                to_fmpz(Y.data + 2 * i, y[0])
                if dK == 2:
                    to_fmpz(Y.data + 2 * i + 1, y[1])
                i += 1
            c += 1
    class_start[nclasses] = i
    prob_start[len(problems)] = c
    S = _ps.power_sums(_ctx(ctx), Y, class_start, Wv, prob_start, n, N, t0, t1, dK, B)
    vals = S.tolist()
    ans = [[vals[(q * dK + r) * n:(q * dK + r + 1) * n] for r in range(dK)] for q in range(len(problems))]
    for q in range(len(problems)):
        if not problems[q]:
            # the old kernel: S_0 = sum(<empty>) % N, a Python int when N is one
            ans[q][0][0] = 0 % N
    return ans


# ---- edge data ------------------------------------------------------------------------------------------------

def edge_data_many(list edges, list points, list ns, p, slong W, slong n, t0, t1, slong dK, ctx=None):
    cdef slong nedges = len(edges), npts = len(points), e, j, i
    cdef FmpzVec M, P, xs, c0
    if npts == 0:
        return [([], [1, 0][:dK], W, 0) for _ in edges]
    M = vec_new(4 * nedges)
    for e in range(nedges):
        for j in range(4):
            to_fmpz(M.data + 4 * e + j, edges[e][j])
    P = vec_new(2 * npts)
    for i in range(npts):
        to_fmpz(P.data + 2 * i, points[i][0])
        if dK == 2:
            to_fmpz(P.data + 2 * i + 1, points[i][1])
    status, xs, c0, prec, c0val = _edges.edge_data(_ctx(ctx), M, P, ns, p, W, n, t0, t1, dK)
    X = xs.rows(2, width=dK)
    C = c0.rows(2, width=dK)
    ans = []
    for e in range(nedges):
        if status[e] == 1:
            ans.append(None)
        elif status[e] == 2:
            ans.append(False)
        else:
            ans.append((X[e * npts:(e + 1) * npts], C[e], prec[e], c0val[e]))
    return ans
