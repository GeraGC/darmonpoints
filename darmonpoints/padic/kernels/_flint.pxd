# Shared C declarations and inline helpers of the kernels (darmonpoints.padic.kernels and darmonpoints.padic.linalg).
#
# Declarations only, and ``cdef inline`` functions (compiled into each module that cimports them): no module state.
# The FLINT functions are declared here rather than cimported from ``sage.libs.flint.fmpz``, whose ``.pxd`` is not
# usable in some Sage installations (it cimports a missing ``fmpz_macros.pxd``), as in the old ``moments.pyx``.

from sage.libs.flint.types cimport fmpz, fmpz_mat_struct, fmpz_poly_struct, fmpz_t, slong, ulong
from sage.libs.gmp.types cimport mpz_t
from sage.rings.integer cimport Integer

cdef extern from "flint_wrap.h" nogil:
    void fmpz_init(fmpz_t f) noexcept
    void fmpz_clear(fmpz_t f) noexcept
    void fmpz_set_mpz(fmpz_t f, const mpz_t x) noexcept
    void fmpz_get_mpz(mpz_t x, const fmpz_t f) noexcept
    void fmpz_set(fmpz_t f, const fmpz_t g) noexcept
    void fmpz_one(fmpz_t f) noexcept
    void fmpz_neg(fmpz_t f1, const fmpz_t f2) noexcept
    void fmpz_mul(fmpz_t f, const fmpz_t g, const fmpz_t h) noexcept
    void fmpz_addmul(fmpz_t f, const fmpz_t g, const fmpz_t h) noexcept
    void fmpz_add(fmpz_t f, const fmpz_t g, const fmpz_t h) noexcept
    void fmpz_sub(fmpz_t f, const fmpz_t g, const fmpz_t h) noexcept
    void fmpz_submul(fmpz_t f, const fmpz_t g, const fmpz_t h) noexcept
    void fmpz_mul_ui(fmpz_t f, const fmpz_t g, ulong x) noexcept
    void fmpz_add_ui(fmpz_t f, const fmpz_t g, ulong x) noexcept
    void fmpz_zero(fmpz_t f) noexcept
    int fmpz_is_zero(const fmpz_t f) noexcept
    int fmpz_is_one(const fmpz_t f) noexcept
    int fmpz_sgn(const fmpz_t f) noexcept
    int fmpz_cmp(const fmpz_t f, const fmpz_t g) noexcept
    int fmpz_divisible(const fmpz_t f, const fmpz_t g) noexcept
    void fmpz_divexact(fmpz_t f, const fmpz_t g, const fmpz_t h) noexcept
    void fmpz_mod(fmpz_t f, const fmpz_t g, const fmpz_t h) noexcept
    int fmpz_invmod(fmpz_t f, const fmpz_t g, const fmpz_t h) noexcept
    void fmpz_pow_ui(fmpz_t f, const fmpz_t g, ulong x) noexcept
    void fmpz_set_ui(fmpz_t f, ulong val) noexcept
    void fmpz_set_si(fmpz_t f, slong val) noexcept
    void fmpz_swap(fmpz_t f, fmpz_t g) noexcept
    int fmpz_equal(const fmpz_t f, const fmpz_t g) noexcept
    ulong fmpz_fdiv_ui(const fmpz_t g, ulong h) noexcept
    ulong fmpz_remove(fmpz_t rop, const fmpz_t op, const fmpz_t f) noexcept
    fmpz * _fmpz_vec_init(slong len) noexcept
    void _fmpz_vec_clear(fmpz * vec, slong len) noexcept
    void _fmpz_vec_zero(fmpz * vec, slong len) noexcept
    # the same macro as fmpz_mat_entry, usable without the GIL
    fmpz * mat_entry "fmpz_mat_entry"(fmpz_mat_struct * mat, slong i, slong j)
    # series with coefficients in O_K (power sums)
    void fmpz_poly_init(fmpz_poly_struct * poly)
    void fmpz_poly_clear(fmpz_poly_struct * poly)
    void fmpz_poly_swap(fmpz_poly_struct * a, fmpz_poly_struct * b)
    void fmpz_poly_zero(fmpz_poly_struct * poly)
    void fmpz_poly_one(fmpz_poly_struct * poly)
    void fmpz_poly_add(fmpz_poly_struct * res, const fmpz_poly_struct * a, const fmpz_poly_struct * b)
    void fmpz_poly_sub(fmpz_poly_struct * res, const fmpz_poly_struct * a, const fmpz_poly_struct * b)
    void fmpz_poly_neg(fmpz_poly_struct * res, const fmpz_poly_struct * a)
    void fmpz_poly_mullow(fmpz_poly_struct * res, const fmpz_poly_struct * a, const fmpz_poly_struct * b, slong n)
    void fmpz_poly_scalar_addmul_fmpz(fmpz_poly_struct * res, const fmpz_poly_struct * a, const fmpz_t x)
    void fmpz_poly_scalar_mul_fmpz(fmpz_poly_struct * res, const fmpz_poly_struct * a, const fmpz_t x)
    void fmpz_poly_scalar_mod_fmpz(fmpz_poly_struct * res, const fmpz_poly_struct * a, const fmpz_t x)
    void fmpz_poly_derivative(fmpz_poly_struct * res, const fmpz_poly_struct * a)
    void fmpz_poly_get_coeff_fmpz(fmpz_t x, const fmpz_poly_struct * poly, slong n)
    void fmpz_poly_set_coeff_fmpz(fmpz_poly_struct * poly, slong n, const fmpz_t x)
    # threads
    int flint_get_num_threads()
    void flint_set_num_threads(int num_threads)
    void _flint_set_num_workers(int num_workers)

# FLINT's thread pool (portable, without OpenMP)
cdef extern from "flint/thread_support.h" nogil:
    ctypedef void (*do_func_t)(slong i, void * args) noexcept nogil
    void flint_parallel_do(do_func_t f, void * args, slong n, int thread_limit, int flags)
    int FLINT_PARALLEL_DYNAMIC

cdef extern from "flint/thread_pool.h" nogil:
    ctypedef struct thread_pool_struct:
        pass
    thread_pool_struct global_thread_pool[1]
    int global_thread_pool_initialized
    slong thread_pool_get_size(thread_pool_struct * T)

cdef extern from "<pthread.h>" nogil:
    ctypedef struct pthread_mutex_t:
        pass
    int pthread_mutex_init(pthread_mutex_t * mutex, const void * attr)
    int pthread_mutex_lock(pthread_mutex_t * mutex)
    int pthread_mutex_unlock(pthread_mutex_t * mutex)
    int pthread_mutex_destroy(pthread_mutex_t * mutex)


# ---------------------------------------------------------------------------------------------------------------
# Threads: the count comes from a KernelContext (core.config); nothing is stored here
# ---------------------------------------------------------------------------------------------------------------

cdef inline int prepare_threads(int n) noexcept nogil:
    r"""
    Make FLINT's pool large enough for ``n`` threads (counting the caller), without changing
    ``flint_get_num_threads()`` (the number of threads of the other FLINT functions). Return ``max(n, 1)``.

    The size of the pool is read from FLINT (the old module kept it in a module variable).
    """
    cdef int old
    cdef slong have
    if n <= 1:
        return 1
    have = (thread_pool_get_size(global_thread_pool) + 1) if global_thread_pool_initialized else 1
    if have < n:
        old = flint_get_num_threads()
        flint_set_num_threads(n)  # resizes the pool
        _flint_set_num_workers(old - 1)
    return n


cdef inline void parallel_do(do_func_t f, void * args, slong n, int nthreads) noexcept nogil:
    r"""
    ``flint_parallel_do`` with ``nthreads`` threads (after :func:`prepare_threads`).
    """
    cdef int old = flint_get_num_threads()
    _flint_set_num_workers(nthreads - 1)
    flint_parallel_do(f, args, n, nthreads, FLINT_PARALLEL_DYNAMIC)
    _flint_set_num_workers(old - 1)


# ---------------------------------------------------------------------------------------------------------------
# Conversions (with the GIL)
# ---------------------------------------------------------------------------------------------------------------

cdef inline int to_fmpz(fmpz_t r, x) except -1:
    # fast path for a Sage Integer (no temporary Integer: the small kernels are dominated by these conversions)
    if type(x) is Integer:
        fmpz_set_mpz(r, (<Integer>x).value)
    else:
        fmpz_set_mpz(r, (<Integer>Integer(x)).value)
    return 0


cdef inline Integer from_fmpz(const fmpz_t x):
    cdef Integer z = Integer.__new__(Integer)
    fmpz_get_mpz(z.value, x)
    return z


cdef inline fmpz * powers_vec(const fmpz_t p, slong n) noexcept nogil:
    r"""
    The vector ``(p^0, ..., p^n)`` (free with ``_fmpz_vec_clear(v, n + 1)``).
    """
    cdef fmpz * pw = _fmpz_vec_init(n + 1)
    cdef slong k
    fmpz_one(pw + 0)
    for k in range(1, n + 1):
        fmpz_mul(pw + k, pw + k - 1, p)
    return pw


# ---------------------------------------------------------------------------------------------------------------
# Arithmetic modulo N in O = Z[g]/(g^2 - t1 g - t0) (dK = 2) or Z (dK = 1), on pairs of fmpz
# ---------------------------------------------------------------------------------------------------------------

ctypedef struct ok_ctx:
    slong dK
    fmpz * N
    fmpz * t0
    fmpz * t1


cdef inline void ok_mul(fmpz * r0, fmpz * r1, const fmpz * a0, const fmpz * a1,
                        const fmpz * b0, const fmpz * b1, ok_ctx * O, fmpz * tmp) noexcept nogil:
    # (a0 + a1 g)(b0 + b1 g) modulo N; tmp: 3 entries; r may alias a, b
    if O.dK == 1:
        fmpz_mul(tmp, a0, b0)
        fmpz_mod(r0, tmp, O.N)
        fmpz_zero(r1)
        return
    fmpz_mul(tmp + 2, a1, b1)
    fmpz_mul(tmp + 0, a0, b0)
    fmpz_addmul(tmp + 0, tmp + 2, O.t0)
    fmpz_mul(tmp + 1, a0, b1)
    fmpz_addmul(tmp + 1, a1, b0)
    fmpz_addmul(tmp + 1, tmp + 2, O.t1)
    fmpz_mod(r0, tmp + 0, O.N)
    fmpz_mod(r1, tmp + 1, O.N)


cdef inline void ok_mul_pow(fmpz * r0, fmpz * r1, const fmpz * a0, const fmpz * a1, ulong e,
                            ok_ctx * O, fmpz * tmp) noexcept nogil:
    # r <- r a^e; tmp: 5 entries
    if e == 0:
        return
    fmpz_set(tmp + 3, a0)
    fmpz_set(tmp + 4, a1)
    while True:
        if e & 1:
            ok_mul(r0, r1, r0, r1, tmp + 3, tmp + 4, O, tmp)
        e >>= 1
        if e == 0:
            break
        ok_mul(tmp + 3, tmp + 4, tmp + 3, tmp + 4, tmp + 3, tmp + 4, O, tmp)


cdef inline void ok_norm(fmpz * r, const fmpz * a0, const fmpz * a1, ok_ctx * O, fmpz * tmp) noexcept nogil:
    # N(a0 + a1 g) = a0^2 + t1 a0 a1 - t0 a1^2 (or a0 if dK = 1), modulo N; tmp: 2 entries
    if O.dK == 1:
        fmpz_mod(r, a0, O.N)
        return
    fmpz_mul(tmp + 0, a0, a0)
    fmpz_mul(tmp + 1, a0, a1)
    fmpz_addmul(tmp + 0, tmp + 1, O.t1)
    fmpz_mul(tmp + 1, a1, a1)
    fmpz_submul(tmp + 0, tmp + 1, O.t0)
    fmpz_mod(r, tmp + 0, O.N)


cdef inline void ok_conj(fmpz * r0, fmpz * r1, const fmpz * a0, const fmpz * a1, ok_ctx * O,
                         fmpz * tmp) noexcept nogil:
    # (a0 + t1 a1) - a1 g, so that a conj(a) = N(a) (or 1 if dK = 1); tmp: 2 entries
    if O.dK == 1:
        fmpz_one(r0)
        fmpz_zero(r1)
        return
    fmpz_mul(tmp + 0, a1, O.t1)
    fmpz_add(tmp + 0, tmp + 0, a0)
    fmpz_neg(tmp + 1, a1)
    fmpz_mod(r0, tmp + 0, O.N)
    fmpz_mod(r1, tmp + 1, O.N)


cdef inline int ok_inv(fmpz * r0, fmpz * r1, const fmpz * a0, const fmpz * a1, ok_ctx * O,
                       fmpz * tmp) noexcept nogil:
    # tmp: 6 entries; return 0 (and leave r unchanged) if a is not a unit modulo N
    ok_norm(tmp + 5, a0, a1, O, tmp)
    if not fmpz_invmod(tmp + 5, tmp + 5, O.N):
        return 0
    ok_conj(tmp + 3, tmp + 4, a0, a1, O, tmp)
    fmpz_mul(tmp + 3, tmp + 3, tmp + 5)
    fmpz_mul(tmp + 4, tmp + 4, tmp + 5)
    fmpz_mod(r0, tmp + 3, O.N)
    fmpz_mod(r1, tmp + 4, O.N)
    return 1
