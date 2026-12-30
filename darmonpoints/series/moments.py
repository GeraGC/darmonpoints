r"""
The moments kind of the series layer: the old ``ocmodule.OCVn`` (MAP I.21; WP 3b part i).

A vector of moments of depth `n + 1` stands for the moments `\mu_m = \int t^m d\mu`, `0 \le m \le n`, of a
distribution `\mu` on `\ZZ_p` (or of its image in a chart), with **moment `m` known modulo `p^{n - m}`** (the
filtration of overconvergent distributions: ``padic/kernels/README.md``, ``accumulate``; the last moment carries no
information). The coefficient ring is `\ZZ/p^n`; ``n`` is the ``prec`` of the module.

**Action.** A 2x2 matrix `x = \begin{pmatrix} a & b \\ c & d \end{pmatrix}` acts on the left by the push-forward of
measures along `z \mapsto x \cdot z = (az + b)/(cz + d)`: `(x\mu)_i = \int (x \cdot z)^i d\mu = \sum_j A(x)_{ij}
\mu_j`, where row `i` of the moment matrix `A(x)` holds the coefficients of `((b + az)/(d + cz))^i`
(:func:`darmonpoints.padic.kernels.moebius.moment_matrix`; the old ``OCVn._get_powers``, entries listed as
``x.list() = (a, b, c, d)``). It preserves the filtration, and is certified, exactly for the *admissible* matrices:
`d` a unit, `p | c`, `\det x \ne 0` (the `\Sigma_0(p)`-type condition; `\det x` may be divisible by `p`, as for the
`U_p` representatives). Then `v_p(A_{ij}) \ge j - i` for `j > i`, and moment `i` of `x\mu` is determined modulo
`p^{n - i}`. The actions of `x` and of `\lambda x` agree (Moebius maps), so this is a left action of
`GL_2`-matrices up to scalars.

**Precision guarantee** of every function: entries of matrices are integral p-adic numbers, rationals with
denominator prime to `p`, integers or residues modulo a multiple of `p^n`, and must be known modulo `p^n` (a p-adic
entry of absolute precision `< n` raises :class:`~darmonpoints.core.errors.PrecisionError`: the old code used the
garbage digits of its lift). A matrix that the old ``OCVn.acting_matrix`` rejects raises the same exception type
(``ValueError``: `d` not a unit, a negative valuation, `p` in a denominator; ``IndexError`` for a size beyond the
depth).

No module-level mutable state; the matrices are cached only in the :class:`~darmonpoints.series.module.ActionCache`
of a module object (``module.cache``).

EXAMPLES::

    sage: from darmonpoints.series.moments import MomentModule
    sage: V = MomentModule(5, 6); g = matrix(ZZ, 2, 2, [2, 3, 5, 7])
    sage: v = V([1, 2, 3, 4, 5, 6]); w = v.act(g); w.list(), w.precisions()
    ([1, 2661, 805, 200, 15, 0], [5, 4, 3, 2, 1, 0])
    sage: V.action_matrix(g) == V.action_matrix(g, 6), V.action_matrix(g).is_immutable()
    (True, True)
"""
from sage.matrix.constructor import Matrix
from sage.matrix.matrix_space import MatrixSpace
from sage.rings.finite_rings.integer_mod_ring import Zmod
from sage.rings.infinity import Infinity
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ
from sage.structure.element import Matrix as _SageMatrix

from darmonpoints.core.errors import PrecisionError
from darmonpoints.padic.kernels.buffers import FmpzVec
from darmonpoints.series.module import SeriesElement, SeriesModule

__all__ = [
    "MomentModule",
    "MomentVector",
    "residue",
    "matrix_residues",
    "check_admissible",
    "sigma0_action",
    "accumulate_scaled_products",
]

#: the elements of the moments kind are :class:`~darmonpoints.series.module.SeriesElement` objects
MomentVector = SeriesElement


def residue(x, p, n):
    r"""
    The residue in `[0, p^n)` of ``x``: an integer, a rational with denominator prime to ``p``, a residue modulo a
    multiple of `p^n`, or an element of `\QQ_p` / `\ZZ_p` of valuation `\ge 0` known to absolute precision
    `\ge n`.

    Raise ``ValueError`` (the types of the old code) for a negative valuation or ``p`` in a denominator,
    ``PrecisionError`` for an element known modulo less than `p^n`, ``TypeError`` for anything else, including
    elements of lattice-precision rings (``ZpLC``, ``ZpLF``: their precision is a property of a lattice of several
    elements, which this layer does not track; convert to a capped-relative ring first).

    EXAMPLES::

        sage: from darmonpoints.series.moments import residue
        sage: K = Qp(3, 10)
        sage: residue(-1, 3, 2), residue(QQ(1)/2, 3, 2), residue(K(7), 3, 2), residue(Zmod(81)(10), 3, 2)
        (8, 5, 7, 1)
        sage: residue(K(7).add_bigoh(1), 3, 2)
        Traceback (most recent call last):
        ...
        PrecisionError: 1 + O(3) is known modulo 3^1 only, not 3^2
        sage: residue(K(1)/3, 3, 2)
        Traceback (most recent call last):
        ...
        ValueError: negative valuation
    """
    N = p**n
    if isinstance(x, (int, Integer)):
        return ZZ(x) % N
    try:
        P = x.parent()
    except AttributeError:
        raise TypeError("cannot read %r as a %s-adic integer" % (x, p))
    if P is QQ:
        den = x.denominator()
        if den % p == 0:
            raise ValueError("p divides denominator")
        return (x.numerator() * den.inverse_mod(N)) % N if N > 1 else ZZ(0)
    if P is ZZ:
        return ZZ(x) % N
    if hasattr(P, "characteristic") and P.is_finite() and hasattr(x, "lift") and P.characteristic() > 0:
        m = ZZ(P.characteristic())
        if m % N != 0:
            raise PrecisionError("%s is known modulo %s only, not %s^%s" % (x, m, p, n))
        return ZZ(x.lift()) % N
    if hasattr(x, "precision_absolute") and hasattr(P, "prime"):
        _reject_lattice(P)
        if ZZ(P.prime()) != p:
            raise TypeError("%r is not a %s-adic number" % (x, p))
        if P.absolute_degree() != 1:
            raise TypeError("the entries must lie in Q_p, not in %s" % (P,))
        A = x.precision_absolute()
        if x.valuation() < 0 and not x.is_zero():
            raise ValueError("negative valuation")
        if A < n:
            raise PrecisionError("%s is known modulo %s^%s only, not %s^%s" % (x, p, A, p, n))
        return ZZ(x.lift()) % N if not x.is_zero() else ZZ(0)
    raise TypeError("cannot read %r as a %s-adic integer" % (x, p))


def _reject_lattice(P):
    # lattice-precision rings (ZpLC, ZpLF): a typed refusal (part ii, part i leftover)
    try:
        t = P._prec_type()
    except AttributeError:
        return
    if t in ("lattice-cap", "lattice-float"):
        raise TypeError("lattice-precision rings (ZpLC, ZpLF) are not supported: convert to a capped-relative ring")


def matrix_residues(g, p, n):
    r"""
    ``(a, b, c, d)`` = the :func:`residue` of the entries of the 2x2 matrix ``g`` (``g.list()`` order) modulo
    `p^n`. ``g`` is not modified.

    EXAMPLES::

        sage: from darmonpoints.series.moments import matrix_residues
        sage: matrix_residues(matrix(QQ, 2, 2, [1, -1, 5, 1/2]), 5, 2)
        (1, 24, 5, 13)
    """
    if not isinstance(g, _SageMatrix) or g.nrows() != 2 or g.ncols() != 2:
        raise TypeError("a 2x2 matrix is needed, not %r" % (g,))
    return tuple(residue(x, p, n) for x in g.list())


def _tracked(g, p):
    r"""
    The 2x2 matrix ``g`` with entries whose absolute precision is tracked by arithmetic (3bi follow-up fix): the
    entries of a fixed-modulus ring (Sage's ``ZpFM``: each known modulo `p^{cap}`; its arithmetic does not track lost
    digits, and dividing by `p` lands in a floating-point field that claims digits nobody knows) become
    capped-relative `\QQ_p` elements known modulo `p^{cap}`; the entries of a floating-point ring (``ZpFP``,
    ``QpFP``: cancellation is not tracked) become capped-relative elements known to their ``precision_absolute()``
    (a floating-point zero is exact, as Sage reads it). Any other matrix is returned as it is (not copied).

    EXAMPLES::

        sage: from darmonpoints.series.moments import _tracked
        sage: g = _tracked(matrix(ZpFM(2, 3), 2, 2, [4, 6, 4, 4]), 2); g
        [    2^2 + O(2^3) 2 + 2^2 + O(2^3)]
        [    2^2 + O(2^3)     2^2 + O(2^3)]
        sage: (g / 4)[0, 0].precision_absolute()        # the ZpFM matrix / 4 would claim 4 digits
        1
        sage: h = matrix(ZZ, 2, 2, [1, 2, 3, 4]); _tracked(h, 2) is h
        True
    """
    P = g.base_ring()
    _reject_lattice(P)
    try:
        fm, fp = P.is_fixed_mod(), P.is_floating_point()
        if not (fm or fp) or ZZ(P.prime()) != p or P.absolute_degree() != 1:
            return g  # tracked already, or rejected later (TypeError in residue)
        cap = ZZ(P.precision_cap())
    except AttributeError:
        return g
    from sage.rings.padics.factory import Qp

    K = Qp(p, max(cap, 1))
    if fm:
        out = [K(ZZ(e.lift())).add_bigoh(cap) for e in g.list()]
    else:
        out = [K(0) if e.is_zero() else K(e) for e in g.list()]
    return Matrix(K, 2, 2, out)


def _det_is_zero(g, p, n):
    # three cases: exactly zero (True), certainly nonzero (False), zero to its precision (None); a residue modulo m
    # (Zmod) that is 0 is zero to its precision: its lifts include nonsingular matrices (verify fix round 2);
    # fixed-modulus / floating-point entries are first made precision-tracking (follow-up fix)
    g = _tracked(g, p)
    D = g.determinant()
    P = D.parent()
    if hasattr(P, "characteristic") and P.is_finite() and P.characteristic() > 0:
        return None if D == 0 else False
    try:
        if D.precision_absolute() != Infinity:
            if not D.is_zero():
                return False
            return None
    except AttributeError:
        pass
    return D == 0


def check_admissible(g, p, n):
    r"""
    ``(a, b, c, d)`` (residues modulo `p^n`) if the 2x2 matrix ``g`` is admissible for the certified action on
    moments: `d` a unit, `p | c`, `\det g \ne 0`. Raise ``ValueError`` otherwise (`d` not a unit: as the old code;
    `p \nmid c`: the old code returned digits that the filtration does not determine; `\det g` an exact zero: the
    `\Sigma_0` condition), and ``PrecisionError`` if ``g`` is known modulo less than `p^{\max(n, 1)}`. A determinant
    that is an inexact zero (zero to its precision, also `0` in ``Zmod(m)``) is accepted: the action depends only on
    ``g`` modulo `p^n`. The conditions do not depend on `n`: at `n = 0` (nothing is claimed) the same matrices are
    accepted and rejected as for `n \ge 1` (WP 3b part ii decision on the part i leftover; they are read modulo `p`).

    EXAMPLES::

        sage: from darmonpoints.series.moments import check_admissible
        sage: check_admissible(matrix(ZZ, 2, 2, [5, 1, 5, 2]), 5, 3)     # det = 5: accepted
        (5, 1, 5, 2)
        sage: check_admissible(matrix(ZZ, 2, 2, [1, 1, 1, 2]), 5, 3)
        Traceback (most recent call last):
        ...
        ValueError: the lower left entry is not divisible by p: the action does not preserve the filtration
        sage: check_admissible(matrix(ZZ, 2, 2, [1, 1, 5, 5]), 5, 3)
        Traceback (most recent call last):
        ...
        ValueError: the lower right entry 5 is not a unit
    """
    # the conditions are properties of the Moebius map, the same for every n (part ii decision on the n = 0
    # leftover): they are read modulo p, so at n = 0 the entries must still be known modulo p
    a1, b1, c1, d1 = matrix_residues(g, p, max(n, 1))
    if d1 % p == 0:
        raise ValueError("the lower right entry %s is not a unit" % (d1,))
    if c1 % p != 0:
        raise ValueError("the lower left entry is not divisible by p: the action does not preserve the filtration")
    N = p**n
    a, b, c, d = a1 % N, b1 % N, c1 % N, d1 % N
    if _det_is_zero(g, p, n) is True:
        raise ValueError("the matrix is singular")
    # an inexact determinant that vanishes to its precision is accepted: the action on moments depends only on the
    # residues of the entries modulo p^n and is defined (and certified) for every lift, singular or not
    return a, b, c, d


def sigma0_action(g, p, n=None):
    r"""
    The 4-tuple ``(d, b, c, a)`` of the 2x2 matrix ``g = [[a, b], [c, d]]`` (the old ``ocmodule.our_adjuster``:
    the order in which Sage's ``Sigma0`` reads a matrix, so that its "a" is our `d`), after checking the monoid
    condition of the old ``Sigma0(p, base_ring=ZpCA(p, n), adjuster=our_adjuster())`` of ``OCVn(p, n + 1)`` (found
    by test, ``test_moments.TestSigma0``): `d` a `p`-adic unit, `p | c`, `g` nonsingular; `p | \det g` is allowed.
    As the old ``Sigma0``, the entries are first read as `p`-adic integers (``ValueError`` for `p` in a denominator
    or a negative valuation), then ``TypeError`` when the condition fails. With ``n`` given, "nonsingular" is
    decided as the old one does, in `\ZZ_p` modulo `p^n` (a determinant divisible by `p^n` is singular); with
    ``n = None`` it is `\det g \ne 0`. The entries are returned as given (not reduced).

    EXAMPLES::

        sage: from darmonpoints.series.moments import sigma0_action
        sage: sigma0_action(matrix(ZZ, 2, 2, [5, 1, 0, 1]), 5)
        (1, 1, 0, 5)
        sage: sigma0_action(matrix(ZZ, 2, 2, [1, 1, 1, 2]), 5)
        Traceback (most recent call last):
        ...
        TypeError: level 5 does not divide the lower left entry 1
        sage: sigma0_action(matrix(ZZ, 2, 2, [5, 1, 5, 1]), 5)
        Traceback (most recent call last):
        ...
        TypeError: matrix must be nonsingular
    """
    if not isinstance(g, _SageMatrix) or g.nrows() != 2 or g.ncols() != 2:
        raise TypeError("a 2x2 matrix is needed, not %r" % (g,))
    p = ZZ(p)
    a, b, c, d = g.list()

    def val(x):
        if isinstance(x, (int, Integer)) or (hasattr(x, "parent") and x.parent() in (ZZ, QQ)):
            x = QQ(x)
            if x.denominator() % p == 0:
                raise ValueError("p divides denominator")
            return Infinity if x == 0 else x.valuation(p)
        v = x.valuation()
        if v < 0 and not x.is_zero():
            raise ValueError("negative valuation")
        return v

    vals = [val(x) for x in (a, b, c, d)]
    if vals[2] < 1:
        raise TypeError("level %s does not divide the lower left entry %s" % (p, c))
    if vals[3] != 0:
        raise TypeError("%s is not a unit at %s" % (d, p))
    det = g.determinant()
    if det == 0 or (n is not None and residue(det, p, n) == 0):
        raise TypeError("matrix must be nonsingular")
    return (d, b, c, a)


def filtered_matrix(abcd, p, n):
    r"""
    The ``(n + 1) x (n + 1)`` integer matrix of the old ``OCVn._get_powers_filtered``: row `i` of the moment
    matrix of ``abcd`` reduced to `[0, p^{n - i})` (the last row is 0), from
    :func:`darmonpoints.padic.kernels.accumulate.accumulate`; immutable. ``abcd`` are residues modulo `p^n`;
    ``ValueError`` if `d` is not a unit (the old type).

    EXAMPLES::

        sage: from darmonpoints.series.moments import filtered_matrix
        sage: filtered_matrix((2, 3, 5, 7), 5, 2)
        [1 0 0]
        [4 1 0]
        [0 0 0]
    """
    from darmonpoints.padic.kernels.accumulate import accumulate

    a, b, c, d = abcd
    depth = n + 1
    M = MatrixSpace(ZZ, depth, depth)()
    if n > 0 and d % p == 0:
        raise ValueError("constant term %s is not a unit" % (d,))
    accumulate(M, 0, 0, 1, a, b, c, d, p, n, depth)
    M.set_immutable()
    return M


def unfiltered_matrix_of(abcd, p, n):
    r"""
    The ``(n + 1) x (n + 1)`` moment matrix of ``abcd`` modulo `p^n` (the old ``OCVn._get_powers``), from
    :func:`darmonpoints.padic.kernels.moebius.moment_matrix`; immutable. ``ValueError`` if `d` is not a unit.

    EXAMPLES::

        sage: from darmonpoints.series.moments import unfiltered_matrix_of
        sage: unfiltered_matrix_of((2, 3, 5, 7), 5, 2)
        [ 1  0  0]
        [ 4  1 10]
        [16  8  6]
    """
    from darmonpoints.padic.kernels.moebius import moment_matrix

    a, b, c, d = abcd
    try:
        M = moment_matrix(a, b, c, d, p**n, n + 1)
    except ZeroDivisionError:
        raise ValueError("constant term %s is not a unit" % (d,)) from None
    M.set_immutable()
    return M


def act_on_moments(A, reps, precs, p, n, full):
    r"""
    ``(reps', precs')``: the moments ``reps`` (residues modulo `p^n`, moment `j` known modulo `p^{precs[j]}`) acted
    on by the filtered matrix ``A`` of an admissible matrix. ``reps'`` = ``A * reps`` modulo `p^n`;
    ``precs'[i] = min(n - i, min_j (v_p(A_{ij}) + precs[j]))`` (``A_ij`` known modulo `p^{n-i}`, so this is a
    certified bound; it equals `n - i` when ``full`` is true, i.e. every input moment has its full filtration
    precision, by the admissibility of the matrix).

    EXAMPLES::

        sage: from darmonpoints.series.moments import act_on_moments, filtered_matrix
        sage: A = filtered_matrix((1, 0, 5, 1), 5, 2)
        sage: act_on_moments(A, [1, 2, 3], [2, 1, 0], 5, 2, True)
        ([1, 2, 0], [2, 1, 0])
        sage: act_on_moments(A, [1, 2, 3], [1, 1, 0], 5, 2, False)
        ([1, 2, 0], [1, 1, 0])
    """
    N = p**n
    depth = n + 1
    col = Matrix(ZZ, depth, 1, reps)
    out = [ZZ(x) % N for x in (A * col).list()]
    if full:
        return out, [n - i for i in range(depth)]
    newp = []
    for i in range(depth):
        best = n - i
        row = A[i]
        for j in range(depth):
            aij = row[j]
            if aij != 0:
                best = min(best, aij.valuation(p) + precs[j])
            else:
                # A_ij = 0 modulo p^(n-i): the term is known modulo p^(n-i)
                pass
        newp.append(max(best, 0))
    return out, newp


def accumulate_scaled_products(U, products, p, n, depth, ctx=None):
    r"""
    Add to the integer matrix ``U`` (in place) the SCALED moment matrices of the ``products``, each one times its
    coefficients into its target blocks: ``products`` is a list ``[(a, b, c, d, [(r0, c0, coeff), ...]), ...]``
    (the form of the old ``cohomology_arithmetic._accumulate_products`` with ``scaled=True``, used by
    ``_Up_local_matrix_filtration`` and ``darmonvonk._improve_log``). The scaled matrix of a product with `d` a unit
    and `c/d`, `\det/d^2` divisible by `p` has entry `(i, j)` = (entry `(i, j)` of the moment matrix)`/p^j`, modulo
    `p^{n - i - j}` for `i + j < n` (these are NOT action matrices; see
    :func:`darmonpoints.padic.kernels.accumulate.accumulate_scaled`). The entries of ``U`` are not reduced.

    Flat buffers are built here and :func:`~darmonpoints.padic.kernels.accumulate.accumulate_scaled` is called once
    with the ``KernelContext`` ``ctx`` (default: ``KernelContext.from_settings()``, i.e. the environment's
    ``DARMONPOINTS_NUM_THREADS``); the result does not depend on the number of threads. Exceptions as the kernel
    (``ZeroDivisionError``, ``ValueError``, ``IndexError``), raised before ``U`` is modified.

    EXAMPLES::

        sage: from darmonpoints.series.moments import accumulate_scaled_products
        sage: from darmonpoints.padic.kernels.moebius import moment_matrix
        sage: p, n = 5, 4; U = matrix(ZZ, 5, 5)
        sage: accumulate_scaled_products(U, [(35, 3, 10, 11, [(0, 0, 2)])], p, n, n + 1)
        sage: M = moment_matrix(35, 3, 10, 11, p^n, n + 1)
        sage: all((p^j * U[i, j] - 2 * M[i, j]) % p^(n - i) == 0 for i in range(n) for j in range(n - i))
        True
    """
    from darmonpoints.padic.kernels.accumulate import accumulate_scaled
    from darmonpoints.padic.kernels.threads import KernelContext

    if ctx is None:
        ctx = KernelContext.from_settings()
    products = list(products)
    mats, tstart, rows, cols, coeffs = [], [0], [], [], []
    for prod in products:
        a, b, c, d, targets = prod
        mats.extend((ZZ(a), ZZ(b), ZZ(c), ZZ(d)))
        for r0, c0, coeff in targets:
            rows.append(int(r0))
            cols.append(int(c0))
            coeffs.append(ZZ(coeff))
        tstart.append(len(rows))
    if not products:
        return
    accumulate_scaled(ctx, U, FmpzVec.from_list(mats), tstart, rows, cols, FmpzVec.from_list(coeffs), p, n, depth)


class MomentModule(SeriesModule):
    r"""
    The module of moments of depth ``depth`` (`n` = ``depth - 1``) for the prime ``p``: the old ``OCVn(p, depth)``,
    a :class:`~darmonpoints.series.module.SeriesModule` of kind ``"moments"`` and ``prec`` `n`. Equal to
    ``SeriesModule(None, p, depth - 1, "moments", ...)`` (equality is by value, not by class).

    ``embed`` (optional): a callable mapping a group element to its 2x2 matrix at a precision `\ge n` (used by
    ``act``, ``action_matrix`` and the work hooks when they are given something that is not a matrix); ``cache``
    (optional): an :class:`~darmonpoints.series.module.ActionCache` to use instead of a new one.

    EXAMPLES::

        sage: from darmonpoints.series.moments import MomentModule
        sage: from darmonpoints.series.module import SeriesModule
        sage: V = MomentModule(7, 4); V.prime(), V.depth(), V.prec, V.ring
        (7, 4, 3, Ring of integers modulo 343)
        sage: V == SeriesModule(None, 7, 3, "moments"), V == MomentModule(7, 5)
        (True, False)
    """

    def __init__(self, p, depth, embed=None, cache=None, chart=None):
        depth = ZZ(depth)
        if depth < 1:
            raise ValueError("the depth must be positive")
        SeriesModule.__init__(self, None, p, depth - 1, "moments", chart=chart, embed=embed, cache=cache)
