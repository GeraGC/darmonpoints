# distutils: libraries = flint gmp
r"""
Filtration-scaled integer linear algebra modulo powers of `p` (the ``U_p`` lift), on ``Matrix_integer_dense`` (FLINT
``fmpz_mat``) buffers, in parallel by chunks of rows.

Successor of ``moments.reduce_scaled_matrix`` (:661), ``scaled_matvec`` (:757), ``filtration_valuation`` (:806),
``filtration_weighted_valuation`` (:985), ``divexact_inplace`` (:899), ``add_block_scaled`` (:923) and ``matrix_axpy``
(:958); the old signatures are in :mod:`darmonpoints.padic.kernels.adapters`. The parallel functions take a
:class:`~darmonpoints.padic.kernels.threads.KernelContext` first; their result does not depend on the number of
threads. See ``padic/kernels/README.md``.

A matrix ``U`` is *scaled* (as produced by :func:`darmonpoints.padic.kernels.accumulate.accumulate_scaled`) when it
stands for `U \cdot \mathrm{diag}(p^{m'})`, with the entry in row `m` and column `m'` of its ``depth`` x ``depth``
blocks needed only modulo `p^{n - m - m'}`; a column ``v`` is filtered when its entry in row `m` of each block is
needed modulo `p^{n - m}`.

EXAMPLES::

    sage: from darmonpoints.padic.linalg import reduce_scaled_matrix, scaled_matvec
    sage: from darmonpoints.padic.kernels.threads import KernelContext
    sage: U = matrix(ZZ, 4, 4, [10] * 16)
    sage: reduce_scaled_matrix(KernelContext(2), U, 3, 3, 2); U
    [10  1 10  1]
    [ 1  1  1  1]
    [10  1 10  1]
    [ 1  1  1  1]
    sage: p, n, depth = 3, 3, 4
    sage: U = matrix(ZZ, 8, 8, lambda r, c: r + 2 * c + 1)
    sage: v = matrix(ZZ, 8, 1, list(range(1, 9)))
    sage: D = diagonal_matrix(ZZ, [p^(c % depth) for c in range(8)])
    sage: Z = matrix(ZZ, 8, 8, lambda r, c: U[r, c] if (r % depth) + (c % depth) < n else 0)
    sage: w = scaled_matvec(KernelContext(3), U, v, p, n, depth)
    sage: all((w[r, 0] - (Z * D * v)[r, 0]) % p^max(n - r % depth, 0) == 0 for r in range(8))
    True
"""
from libc.stdlib cimport free, malloc

from darmonpoints.padic.kernels._flint cimport (
    _fmpz_vec_clear,
    do_func_t,
    fmpz_addmul,
    fmpz_clear,
    fmpz_divexact,
    fmpz_divisible,
    fmpz_init,
    fmpz_is_zero,
    fmpz_mod,
    fmpz_mul,
    fmpz_zero,
    mat_entry,
    parallel_do,
    powers_vec,
    prepare_threads,
    to_fmpz,
)
from sage.libs.flint.fmpz_mat_macros cimport fmpz_mat_entry
from sage.libs.flint.types cimport fmpz, fmpz_mat_struct, fmpz_t, slong
from sage.matrix.matrix_integer_dense cimport Matrix_integer_dense

from sage.matrix.matrix_space import MatrixSpace
from sage.rings.integer_ring import ZZ

__all__ = [
    "reduce_scaled_matrix",
    "scaled_matvec",
    "filtration_valuation",
    "filtration_weighted_valuation",
    "divexact_inplace",
    "add_block_scaled",
    "matrix_axpy",
]


ctypedef struct _rows_args:
    fmpz_mat_struct * U
    fmpz_mat_struct * v
    fmpz_mat_struct * w
    fmpz * pw
    slong n
    slong depth
    slong nblocks
    slong ncols
    slong nrows
    slong chunk
    int weighted
    slong * best


cdef void _run_on_rows(do_func_t f, _rows_args * args, slong nrows, int nthreads) noexcept:
    r"""
    ``f(t, args)`` for the chunks ``t`` of rows (rows ``t * chunk <= r < (t + 1) * chunk``), in parallel.
    """
    cdef slong nchunks
    if nrows <= 0:
        return
    nthreads = prepare_threads(nthreads)
    nchunks = min(nrows, 8 * nthreads) if nthreads > 1 else 1
    args.nrows = nrows
    args.chunk = (nrows + nchunks - 1) // nchunks
    nchunks = (nrows + args.chunk - 1) // args.chunk
    with nogil:
        parallel_do(f, args, nchunks, nthreads)


cdef void _reduce_rows(slong t, void * vargs) noexcept nogil:
    cdef _rows_args * A = <_rows_args *> vargs
    cdef slong r, c, k
    for r in range(t * A.chunk, min((t + 1) * A.chunk, A.nrows)):
        for c in range(A.ncols):
            k = A.n - (r % A.depth) - (c % A.depth)
            if k <= 0:
                fmpz_zero(mat_entry(A.U, r, c))
            else:
                fmpz_mod(mat_entry(A.U, r, c), mat_entry(A.U, r, c), A.pw + k)


cdef void _matvec_rows(slong t, void * vargs) noexcept nogil:
    cdef _rows_args * A = <_rows_args *> vargs
    cdef slong r, m, L, mp, i
    cdef fmpz_t acc
    fmpz_init(acc)
    for r in range(t * A.chunk, min((t + 1) * A.chunk, A.nrows)):
        m = r % A.depth
        L = A.n - m
        if L <= 0:
            continue
        fmpz_zero(acc)
        for mp in range(L - 1, -1, -1):
            fmpz_mul(acc, acc, A.pw + 1)
            for i in range(A.nblocks):
                fmpz_addmul(acc, mat_entry(A.U, r, i * A.depth + mp), mat_entry(A.v, i * A.depth + mp, 0))
        fmpz_mod(mat_entry(A.w, r, 0), acc, A.pw + L)
    fmpz_clear(acc)


cdef void _valuation_rows(slong t, void * vargs) noexcept nogil:
    r"""
    For the rows of the chunk ``t``: reduce (if ``A.weighted == 0``) and update the smallest valuation, stored in
    ``A.best[t]``.
    """
    cdef _rows_args * A = <_rows_args *> vargs
    cdef slong r, m, val, best = A.n
    cdef fmpz * x
    for r in range(t * A.chunk, min((t + 1) * A.chunk, A.nrows)):
        m = r % A.depth
        x = mat_entry(A.v, r, 0)
        if A.weighted:
            # smallest m + v_p(x)
            if m >= best or fmpz_is_zero(x):
                continue
            if fmpz_divisible(x, A.pw + best - m):
                continue
            val = 0
            while fmpz_divisible(x, A.pw + val + 1):
                val += 1
            best = m + val
        else:
            if m >= A.n:
                fmpz_zero(x)
                continue
            fmpz_mod(x, x, A.pw + A.n - m)
            if best == 0 or fmpz_is_zero(x) or fmpz_divisible(x, A.pw + best):
                continue
            val = 0
            while fmpz_divisible(x, A.pw + val + 1):
                val += 1
            best = val
    A.best[t] = best


def reduce_scaled_matrix(ctx, Matrix_integer_dense U, p, slong n, slong depth):
    r"""
    Reduce, in place, the entry in row `m` and column `m'` of the ``depth`` x ``depth`` blocks of ``U`` modulo
    `p^{n - m - m'}` (to zero if `m + m' \geq n`).
    """
    cdef fmpz_t fp
    cdef _rows_args args
    if depth <= 0:
        raise ValueError("depth must be positive")  # (the old kernel divided by zero in C)
    fmpz_init(fp)
    to_fmpz(fp, p)
    args.pw = powers_vec(fp, max(n, 0))
    args.U = &U._matrix[0]
    args.ncols = U._ncols
    args.n = n
    args.depth = depth
    try:
        _run_on_rows(<do_func_t> _reduce_rows, &args, U._nrows, ctx.threads)
    finally:
        _fmpz_vec_clear(args.pw, max(n, 0) + 1)
        fmpz_clear(fp)


def scaled_matvec(ctx, Matrix_integer_dense U, Matrix_integer_dense v, p, slong n, slong depth):
    r"""
    The product of `U \cdot \mathrm{diag}(p^{m'})` (``U`` scaled) and the column ``v``, with the entry in row `m` of
    each block reduced modulo `p^{n - m}`. Only the entries of ``U`` with `m + m' < n` are used; the sum over `m'` is
    computed with Horner's rule in `p`. Needs ``n <= depth`` (else ``ValueError``; the old kernel read past the
    matrix).
    """
    cdef fmpz_t fp
    cdef _rows_args args
    if U._ncols != v._nrows or v._ncols != 1 or U._ncols % depth != 0:
        raise ValueError("incompatible dimensions")
    cdef Matrix_integer_dense w = MatrixSpace(ZZ, U._nrows, 1)()
    if n <= 0:
        return w
    if n > depth:
        # the columns m' < n - m of each block must exist (the old kernel read past the matrix then)
        raise ValueError("n must not exceed depth")
    fmpz_init(fp)
    to_fmpz(fp, p)
    args.pw = powers_vec(fp, n)
    args.U = &U._matrix[0]
    args.v = &v._matrix[0]
    args.w = &w._matrix[0]
    args.n = n
    args.depth = depth
    args.nblocks = U._ncols // depth
    try:
        _run_on_rows(<do_func_t> _matvec_rows, &args, U._nrows, ctx.threads)
    finally:
        _fmpz_vec_clear(args.pw, n + 1)
        fmpz_clear(fp)
    return w


cdef slong _valuation_scan(ctx, Matrix_integer_dense v, p, slong n, slong depth, int weighted) except -1:
    cdef fmpz_t fp
    cdef _rows_args args
    cdef slong best, t
    if v._ncols != 1:
        raise ValueError("v must be a column")
    if n <= 0:
        if not weighted:
            for t in range(v._nrows):
                fmpz_zero(mat_entry(&v._matrix[0], t, 0))
        return max(n, 0)
    if depth <= 0:
        raise ValueError("depth must be positive")  # (the old kernel divided by zero in C)
    fmpz_init(fp)
    to_fmpz(fp, p)
    args.pw = powers_vec(fp, n)
    args.v = &v._matrix[0]
    args.n = n
    args.depth = depth
    args.weighted = weighted
    args.best = <slong *> malloc((v._nrows + 1) * sizeof(slong))
    try:
        if args.best == NULL:
            raise MemoryError
        for t in range(v._nrows + 1):
            args.best[t] = n
        _run_on_rows(<do_func_t> _valuation_rows, &args, v._nrows, ctx.threads)
        best = n
        for t in range(v._nrows + 1):
            best = min(best, args.best[t])
        return best
    finally:
        free(args.best)
        _fmpz_vec_clear(args.pw, n + 1)
        fmpz_clear(fp)


def filtration_valuation(ctx, Matrix_integer_dense v, p, slong n, slong depth):
    r"""
    Reduce, in place, the entry in row `m` of each block of the column ``v`` modulo `p^{n - m}` (to zero if
    `m \geq n`), and return the smallest valuation of the nonzero entries (or `n` if they are all zero).

    EXAMPLES::

        sage: from darmonpoints.padic.linalg import filtration_valuation
        sage: from darmonpoints.padic.kernels.threads import KernelContext
        sage: v = matrix(ZZ, 6, 1, [9, 18, 4, 27, 54, 1])
        sage: filtration_valuation(KernelContext(1), v, 3, 3, 3), v.list()
        (0, [9, 0, 1, 0, 0, 1])
        sage: v = matrix(ZZ, 6, 1, [9, 18, 3, 27, 54, 0])
        sage: filtration_valuation(KernelContext(2), v, 3, 3, 3), v.list()
        (2, [9, 0, 0, 0, 0, 0])
        sage: filtration_valuation(KernelContext(1), matrix(ZZ, 3, 1, [27, 9, 3]), 3, 3, 3)
        3
    """
    return _valuation_scan(ctx, v, p, n, depth, 0)


def filtration_weighted_valuation(ctx, Matrix_integer_dense v, p, slong n, slong depth):
    r"""
    The smallest value of `m + v_p(x)` over the nonzero entries `x` of the column ``v`` (in row `m` of its ``depth``
    blocks), or `n` if there are none: the valuation of the series whose coefficient of degree `m` is `p^m x`.

    EXAMPLES::

        sage: from darmonpoints.padic.linalg import filtration_weighted_valuation
        sage: from darmonpoints.padic.kernels.threads import KernelContext
        sage: filtration_weighted_valuation(KernelContext(1), matrix(ZZ, 6, 1, [0, 9, 0, 0, 0, 3]), 3, 5, 3)
        3
    """
    return _valuation_scan(ctx, v, p, n, depth, 1)


def divexact_inplace(Matrix_integer_dense v, q):
    r"""
    Divide, in place, all the entries of ``v`` by ``q`` (which must divide them).

    EXAMPLES::

        sage: from darmonpoints.padic.linalg import divexact_inplace
        sage: v = matrix(ZZ, 2, 1, [6, -9])
        sage: divexact_inplace(v, 3); v.list()
        [2, -3]
    """
    cdef fmpz_t fq
    cdef slong r, c
    fmpz_init(fq)
    try:
        to_fmpz(fq, q)
        for r in range(v._nrows):
            for c in range(v._ncols):
                fmpz_divexact(fmpz_mat_entry(v._matrix, r, c), fmpz_mat_entry(v._matrix, r, c), fq)
    finally:
        fmpz_clear(fq)


def add_block_scaled(Matrix_integer_dense U, slong r0, slong c0, coeff, Matrix_integer_dense S, slong n, slong depth):
    r"""
    Add ``coeff`` times the entries `(i, j)` with `i + j < n` of the ``depth`` x ``depth`` matrix ``S`` to the block of
    ``U`` at ``(r0, c0)``.

    EXAMPLES::

        sage: from darmonpoints.padic.linalg import add_block_scaled
        sage: U = matrix(ZZ, 3, 3); S = matrix(ZZ, 2, 2, [1, 2, 3, 4])
        sage: add_block_scaled(U, 1, 0, 5, S, 2, 2); U
        [ 0  0  0]
        [ 5 10  0]
        [15  0  0]
    """
    cdef fmpz_t fk
    cdef slong i, j
    if r0 < 0 or c0 < 0 or r0 + depth > U._nrows or c0 + depth > U._ncols:
        raise IndexError("block out of range")
    if S._nrows < depth or S._ncols < depth:
        raise IndexError("S is too small")
    fmpz_init(fk)
    try:
        to_fmpz(fk, coeff)
        for i in range(min(depth, n)):
            for j in range(min(depth, n - i)):
                if not fmpz_is_zero(fmpz_mat_entry(S._matrix, i, j)):
                    fmpz_addmul(fmpz_mat_entry(U._matrix, r0 + i, c0 + j), fk, fmpz_mat_entry(S._matrix, i, j))
    finally:
        fmpz_clear(fk)


def matrix_axpy(Matrix_integer_dense A, coeff, Matrix_integer_dense B):
    r"""
    ``A += coeff * B``, in place.

    EXAMPLES::

        sage: from darmonpoints.padic.linalg import matrix_axpy
        sage: A = matrix(ZZ, 2, 2, [1, 2, 3, 4]); B = matrix(ZZ, 2, 2, [1, 0, 0, 1])
        sage: matrix_axpy(A, -3, B); A
        [-2  2]
        [ 3  1]
    """
    cdef fmpz_t fk
    cdef slong i, j
    if A._nrows != B._nrows or A._ncols != B._ncols:
        raise ValueError("incompatible dimensions")
    fmpz_init(fk)
    try:
        to_fmpz(fk, coeff)
        for i in range(A._nrows):
            for j in range(A._ncols):
                fmpz_addmul(fmpz_mat_entry(A._matrix, i, j), fk, fmpz_mat_entry(B._matrix, i, j))
    finally:
        fmpz_clear(fk)
