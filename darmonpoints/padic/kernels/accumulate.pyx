# distutils: libraries = flint gmp
r"""
The scaled ``U_p`` accumulation: sums of (scaled) moment matrices of products of matrices, added into blocks of an
integer matrix, in parallel.

Successor of ``moments.moebius_moment_accumulate_scaled_many`` (:505), ``moebius_moment_accumulate_scaled`` (:375) and
``moebius_moment_accumulate`` (:252). The matrix ``U`` is a ``Matrix_integer_dense`` (a FLINT ``fmpz_mat``) modified
in place; the products are flat buffers (see ``README.md``).

Write the moment matrix of :func:`~darmonpoints.padic.kernels.moebius.moment_matrix` as `y_i[j] = p^j z_i[j]`. If `d`
is a unit and `e = c/d` and `w = (ad - bc)/d^2` are divisible by `p` (as for the products of a `U_p` representative
and an element of `\Gamma_0(p)`), the `z_i[j]` are integral. Only the entries with `i + j < n` are computed, each
modulo `p^{n - i - j}` (the precision of the filtration of overconvergent distributions: the moment `i` is meaningful
modulo `p^{n - i}`), with `r(z) = \beta + w z/(1 + e z)`, `\beta = b/d`: `y_i = \beta y_{i-1} + w u`,
`(1 + e z) u = z y_{i-1}`, and with `u_j = p^{j-1} t_j`,

.. MATH::

    t_j = z_{i-1}[j-1] - (e/p) t_{j-1}, \qquad z_i[j] = \beta z_{i-1}[j] + (w/p) t_j.

EXAMPLES::

    sage: from darmonpoints.padic.kernels.accumulate import accumulate_scaled
    sage: from darmonpoints.padic.kernels.buffers import FmpzVec
    sage: from darmonpoints.padic.kernels.moebius import moment_matrix
    sage: from darmonpoints.padic.kernels.threads import KernelContext
    sage: p, n = 5, 6
    sage: a, b, c, d = 5 * 7, 3, 10, 11      # det = 385 - 30 = 355 = 5 * 71
    sage: M = moment_matrix(a, b, c, d, p^n, n + 1)
    sage: U = matrix(ZZ, n + 1, n + 1)
    sage: accumulate_scaled(KernelContext(2), U, FmpzVec.from_list([a, b, c, d]), [0, 1], [0], [0],
    ....:                   FmpzVec.from_list([2]), p, n, n + 1)
    sage: all((p^j * U[i, j] - 2 * M[i, j]) % p^(n - i) == 0 for i in range(n) for j in range(n - i))
    True
    sage: accumulate_scaled(KernelContext(1), U, FmpzVec.from_list([7, 3, 10, 11]), [0, 1], [0], [0],
    ....:                   FmpzVec.from_list([1]), p, n, n + 1)
    Traceback (most recent call last):
    ...
    ValueError: the matrix does not satisfy the divisibility conditions
"""
from libc.stdlib cimport free, malloc

from darmonpoints.padic.kernels._flint cimport (
    _fmpz_vec_clear,
    _fmpz_vec_init,
    _fmpz_vec_zero,
    do_func_t,
    fmpz_add,
    fmpz_addmul,
    fmpz_clear,
    fmpz_divexact,
    fmpz_divisible,
    fmpz_init,
    fmpz_invmod,
    fmpz_mod,
    fmpz_mul,
    fmpz_neg,
    fmpz_one,
    fmpz_pow_ui,
    fmpz_set,
    fmpz_submul,
    fmpz_zero,
    mat_entry,
    parallel_do,
    powers_vec,
    prepare_threads,
    pthread_mutex_destroy,
    pthread_mutex_init,
    pthread_mutex_lock,
    pthread_mutex_t,
    pthread_mutex_unlock,
    to_fmpz,
)
from darmonpoints.padic.kernels.buffers cimport FmpzVec
from sage.libs.flint.fmpz_mat_macros cimport fmpz_mat_entry
from sage.libs.flint.types cimport fmpz, fmpz_mat_struct, fmpz_t, slong
from sage.matrix.matrix_integer_dense cimport Matrix_integer_dense
from sage.rings.integer cimport Integer

__all__ = ["accumulate_scaled", "accumulate"]


ctypedef struct _accumulate_args:
    fmpz_mat_struct * U
    fmpz * params      # beta, e', w' of each product
    slong * tstart     # targets of the product k: tstart[k] <= t < tstart[k + 1]
    slong * rows       # first row of the block of each target
    slong * cols       # first column of the block of each target
    fmpz * coeffs      # coefficient of each target
    fmpz * pw          # p^0, ..., p^n
    slong n
    slong depth
    slong ncolblocks
    slong nlocks
    int aligned        # all the column offsets are multiples of depth
    pthread_mutex_t * locks


cdef inline pthread_mutex_t * _row_lock(_accumulate_args * A, slong row, slong col) noexcept nogil:
    # one lock per (row, block of columns) when the blocks are aligned; else per row (blocks at unaligned
    # offsets overlap two column blocks: the old kernel's per-block lock let two threads add to the same entry)
    if A.aligned:
        return A.locks + ((row * A.ncolblocks + col // A.depth) % A.nlocks)
    return A.locks + (row % A.nlocks)


cdef void _accumulate_worker(slong k, void * vargs) noexcept nogil:
    r"""
    The recurrence for the ``k``-th product, each row added to the blocks of its targets.
    """
    cdef _accumulate_args * A = <_accumulate_args *> vargs
    cdef fmpz * beta = A.params + 3 * k
    cdef fmpz * e1 = A.params + 3 * k + 1
    cdef fmpz * w1 = A.params + 3 * k + 2
    cdef slong n = A.n
    cdef slong depth = A.depth
    cdef slong i, j, L, tt, r0, c0
    cdef fmpz_t tmp, t, tprev
    cdef fmpz * prev
    cdef fmpz * cur
    cdef fmpz * swap
    cdef pthread_mutex_t * lock
    fmpz_init(tmp)
    fmpz_init(t)
    fmpz_init(tprev)
    prev = _fmpz_vec_init(depth)
    cur = _fmpz_vec_init(depth)
    # row 0: z_0 = (1, 0, ..., 0)
    fmpz_one(prev + 0)
    for tt in range(A.tstart[k], A.tstart[k + 1]):
        r0 = A.rows[tt]
        c0 = A.cols[tt]
        lock = _row_lock(A, r0, c0)
        pthread_mutex_lock(lock)
        fmpz_add(mat_entry(A.U, r0, c0), mat_entry(A.U, r0, c0), A.coeffs + tt)
        pthread_mutex_unlock(lock)
    for i in range(1, n):
        L = n - i  # entries j < L, z_i[j] modulo p^(L - j)
        fmpz_mul(tmp, beta, prev + 0)
        fmpz_mod(cur + 0, tmp, A.pw + L)
        fmpz_zero(tprev)
        for j in range(1, L):
            # t_j = z_{i-1}[j-1] - e' t_{j-1}
            fmpz_set(t, prev + j - 1)
            fmpz_submul(t, e1, tprev)
            fmpz_mod(t, t, A.pw + L - j)
            # z_i[j] = beta z_{i-1}[j] + w' t_j
            fmpz_mul(tmp, beta, prev + j)
            fmpz_addmul(tmp, w1, t)
            fmpz_mod(cur + j, tmp, A.pw + L - j)
            fmpz_set(tprev, t)
        for tt in range(A.tstart[k], A.tstart[k + 1]):
            r0 = A.rows[tt]
            c0 = A.cols[tt]
            lock = _row_lock(A, r0 + i, c0)
            pthread_mutex_lock(lock)
            for j in range(L):
                fmpz_addmul(mat_entry(A.U, r0 + i, c0 + j), A.coeffs + tt, cur + j)
            pthread_mutex_unlock(lock)
        # the entries of the previous row beyond L are not used any more
        swap = prev
        prev = cur
        cur = swap
    _fmpz_vec_clear(prev, depth)
    _fmpz_vec_clear(cur, depth)
    fmpz_clear(tmp)
    fmpz_clear(t)
    fmpz_clear(tprev)


def accumulate_scaled(ctx, Matrix_integer_dense U, FmpzVec mats, tstart, rows, cols, FmpzVec coeffs, p, slong n,
                      slong depth):
    r"""
    For each product ``k`` (the matrix ``mats[4k : 4k + 4]``) and each of its targets ``t`` (``tstart[k] <= t <
    tstart[k + 1]``), add ``coeffs[t]`` times its scaled moment matrix to the ``depth`` x ``depth`` block of ``U``
    starting at ``(rows[t], cols[t])``. The entries of ``U`` are not reduced. The products are distributed among
    ``ctx.threads`` threads; the result does not depend on their number.

    Raise ``ValueError``, ``ZeroDivisionError`` or ``IndexError`` (before modifying ``U``) if some product or target
    does not satisfy the hypotheses (see the module docstring), if the number of columns of ``U`` is not a multiple
    of ``depth``, or if ``n > depth`` (the rows ``i < n`` of a block must fit in it; the old kernel wrote past its
    buffers then).
    """
    cdef Integer P = Integer(p)
    cdef _accumulate_args args
    cdef fmpz_t fp, fn, dinv, tmp
    cdef slong nprods = len(tstart) - 1, ntargets, k, tt, r0, c0
    cdef fmpz * m
    cdef int nthreads
    if depth <= 0 or n <= 0 or nprods <= 0:
        return
    if U._ncols % depth != 0:
        raise ValueError("the number of columns is not a multiple of depth")
    if n > depth:
        # the old kernel wrote past its row buffers and its blocks (memory corruption) in this case
        raise ValueError("n must not exceed depth")
    ntargets = len(rows)
    if mats.length != 4 * nprods or len(cols) != ntargets or coeffs.length != ntargets:
        raise ValueError("inconsistent sizes of the buffers")
    if tstart[0] != 0 or tstart[nprods] != ntargets:
        raise ValueError("tstart must go from 0 to the number of targets")
    for k in range(nprods):
        if tstart[k + 1] < tstart[k]:
            raise ValueError("tstart must be non-decreasing")
    args.aligned = 1
    for tt in range(ntargets):
        r0 = rows[tt]
        c0 = cols[tt]
        if r0 < 0 or c0 < 0 or r0 + depth > U._nrows or c0 + depth > U._ncols:
            raise IndexError("block out of range")
        if c0 % depth:
            args.aligned = 0
    args.U = &U._matrix[0]
    args.n = n
    args.depth = depth
    args.ncolblocks = U._ncols // depth
    args.params = NULL
    args.tstart = NULL
    args.rows = NULL
    args.cols = NULL
    args.coeffs = coeffs.data
    args.pw = NULL
    args.locks = NULL
    args.nlocks = 0
    fmpz_init(fp)
    fmpz_init(fn)
    fmpz_init(dinv)
    fmpz_init(tmp)
    try:
        to_fmpz(fp, P)
        args.pw = powers_vec(fp, n)
        fmpz_set(fn, args.pw + n)
        args.params = _fmpz_vec_init(3 * nprods)
        args.tstart = <slong *> malloc((nprods + 1) * sizeof(slong))
        args.rows = <slong *> malloc((ntargets + 1) * sizeof(slong))
        args.cols = <slong *> malloc((ntargets + 1) * sizeof(slong))
        if args.tstart == NULL or args.rows == NULL or args.cols == NULL:
            raise MemoryError
        # the parameters of the recurrence (and the checks), with the GIL
        for k in range(nprods):
            m = mats.data + 4 * k
            fmpz_mod(tmp, m + 3, fn)
            if not fmpz_invmod(dinv, tmp, fn):
                raise ZeroDivisionError("d is not invertible modulo p^n")
            # beta = b/d, e = c/d, w = (ad - bc)/d^2 (mod p^n)
            fmpz_mul(tmp, m + 1, dinv)
            fmpz_mod(args.params + 3 * k, tmp, fn)
            fmpz_mul(tmp, m + 2, dinv)
            fmpz_mod(args.params + 3 * k + 1, tmp, fn)
            fmpz_mul(tmp, m + 0, m + 3)
            fmpz_submul(tmp, m + 1, m + 2)
            fmpz_mul(tmp, tmp, dinv)
            fmpz_mul(tmp, tmp, dinv)
            fmpz_mod(args.params + 3 * k + 2, tmp, fn)
            if not (fmpz_divisible(args.params + 3 * k + 1, fp)
                    and fmpz_divisible(args.params + 3 * k + 2, fp)):
                raise ValueError("the matrix does not satisfy the divisibility conditions")
            fmpz_divexact(args.params + 3 * k + 1, args.params + 3 * k + 1, fp)
            fmpz_divexact(args.params + 3 * k + 2, args.params + 3 * k + 2, fp)
            args.tstart[k] = tstart[k]
        args.tstart[nprods] = tstart[nprods]
        for tt in range(ntargets):
            args.rows[tt] = rows[tt]
            args.cols[tt] = cols[tt]
        nthreads = prepare_threads(ctx.threads)
        args.nlocks = 1 if nthreads == 1 else 4096
        args.locks = <pthread_mutex_t *> malloc(args.nlocks * sizeof(pthread_mutex_t))
        if args.locks == NULL:
            raise MemoryError
        for k in range(args.nlocks):
            pthread_mutex_init(args.locks + k, NULL)
        with nogil:
            parallel_do(<do_func_t> _accumulate_worker, &args, nprods, nthreads)
    finally:
        if args.locks != NULL:
            for k in range(args.nlocks):
                pthread_mutex_destroy(args.locks + k)
            free(args.locks)
        if args.params != NULL:
            _fmpz_vec_clear(args.params, 3 * nprods)
        if args.pw != NULL:
            _fmpz_vec_clear(args.pw, n + 1)
        free(args.tstart)
        free(args.rows)
        free(args.cols)
        fmpz_clear(fp)
        fmpz_clear(fn)
        fmpz_clear(dinv)
        fmpz_clear(tmp)


def accumulate(Matrix_integer_dense U, slong r0, slong c0, coeff, a, b, c, d, p, slong n, slong depth):
    r"""
    Add ``coeff`` times the (unscaled) moment matrix of ``[[a, b], [c, d]]`` to the ``depth`` x ``depth`` block of
    ``U`` at ``(r0, c0)``, row ``i`` computed modulo `p^{n - i}` (entries of ``U`` not reduced).

    Modulo this filtration the moment matrices are multiplicative (for matrices with lower left entry divisible by
    `p` and lower right entry a unit).

    EXAMPLES::

        sage: from darmonpoints.padic.kernels.accumulate import accumulate
        sage: from darmonpoints.padic.kernels.moebius import moment_matrix
        sage: p, n = 5, 4
        sage: M = moment_matrix(1, 2, 5, 3, p^n, n + 1)
        sage: U = matrix(ZZ, 7, 7)
        sage: accumulate(U, 1, 2, 3, 1, 2, 5, 3, p, n, n + 1)
        sage: all((U[1 + i, 2 + j] - 3 * M[i, j]) % p^(n - i) == 0 for i in range(n + 1) for j in range(n + 1))
        True
    """
    cdef fmpz_t fp, fn, mi, dinv, alpha, beta, gamma, al, be, ga, tmp, fk
    cdef fmpz * prev
    cdef fmpz * cur
    cdef fmpz * swap
    cdef slong i, j
    if depth <= 0:
        return
    if r0 < 0 or c0 < 0 or r0 + depth > U._nrows or c0 + depth > U._ncols:
        raise IndexError("block out of range")
    fmpz_init(fp); fmpz_init(fn); fmpz_init(mi); fmpz_init(dinv)
    fmpz_init(alpha); fmpz_init(beta); fmpz_init(gamma)
    fmpz_init(al); fmpz_init(be); fmpz_init(ga); fmpz_init(tmp); fmpz_init(fk)
    prev = _fmpz_vec_init(depth)
    cur = _fmpz_vec_init(depth)
    try:
        to_fmpz(fp, p)
        fmpz_pow_ui(fn, fp, n)
        to_fmpz(fk, coeff)
        to_fmpz(tmp, d)
        fmpz_mod(tmp, tmp, fn)
        if not fmpz_invmod(dinv, tmp, fn):
            raise ZeroDivisionError("d is not invertible modulo p^n")
        to_fmpz(tmp, a)
        fmpz_mul(alpha, tmp, dinv)
        fmpz_mod(alpha, alpha, fn)
        to_fmpz(tmp, b)
        fmpz_mul(beta, tmp, dinv)
        fmpz_mod(beta, beta, fn)
        to_fmpz(tmp, c)
        fmpz_mul(gamma, tmp, dinv)
        fmpz_neg(gamma, gamma)
        fmpz_mod(gamma, gamma, fn)
        # row 0 is (1, 0, ..., 0)
        _fmpz_vec_zero(prev, depth)
        fmpz_one(prev + 0)
        fmpz_add(fmpz_mat_entry(U._matrix, r0, c0), fmpz_mat_entry(U._matrix, r0, c0), fk)
        # row i (the recurrence of moment_matrix), modulo p^(n - i)
        for i in range(1, min(depth, n)):
            fmpz_pow_ui(mi, fp, n - i)
            fmpz_mod(al, alpha, mi)
            fmpz_mod(be, beta, mi)
            fmpz_mod(ga, gamma, mi)
            fmpz_mul(tmp, be, prev + 0)
            fmpz_mod(cur + 0, tmp, mi)
            for j in range(1, depth):
                fmpz_mul(tmp, be, prev + j)
                fmpz_addmul(tmp, al, prev + j - 1)
                fmpz_addmul(tmp, ga, cur + j - 1)
                fmpz_mod(cur + j, tmp, mi)
            for j in range(depth):
                fmpz_addmul(fmpz_mat_entry(U._matrix, r0 + i, c0 + j), fk, cur + j)
            swap = prev
            prev = cur
            cur = swap
    finally:
        _fmpz_vec_clear(prev, depth)
        _fmpz_vec_clear(cur, depth)
        fmpz_clear(fp); fmpz_clear(fn); fmpz_clear(mi); fmpz_clear(dinv)
        fmpz_clear(alpha); fmpz_clear(beta); fmpz_clear(gamma)
        fmpz_clear(al); fmpz_clear(be); fmpz_clear(ga); fmpz_clear(tmp); fmpz_clear(fk)
