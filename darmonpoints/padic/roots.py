r"""
Roots in p-adic fields: square, cube and n-th roots in the root order of convention C1, roots of polynomials and
of quadratic equations (successors of ``util.our_sqrt``, ``our_cuberoot``, ``our_nroot``, ``polynomial_roots`` and
``solve_quadratic``).

**Convention C1** (INTERFACE_FREEZE.md §4, bit-for-bit). Write `x = \pi^v u` with `u` a unit. The roots are found
from their residues: ``our_sqrt`` enumerates the residues `a_0 z^{f-1} + \dots + a_{f-1}` (`z` the generator of an
unramified field, `0 \le a_i < p`, in the lexicographic order of `(a_0, \dots, a_{f-1})`) and refines the first
one that is a square root of `u` modulo `\pi`; ``return_all=True`` gives ``[r, -r]``. ``our_nroot`` lists the roots
in the order of their residues in that same enumeration (residues modulo `p^2`, or `2^3`, when `p` divides `n`).
This first root fixes the sign of `\sqrt{D}` of the field model B1 (:mod:`darmonpoints.padic.field_model`).

**Ramified fields with** `p | n` (no old counterpart: the old functions enumerate integer residues, which misses
the roots that are not congruent to an integer, so they raise, return a wrong root, or return only some of the
roots). Let `w = e\, v_p(n)` (the valuation of `n` in units of `\pi`). Newton's method converges from every unit
`y_0` with `v(y_0^n - x) > 2w` (Hensel's lemma), and the truncations modulo `\pi^{2w+1}` of the roots are such
`y_0`; they are found digit by digit, `y_0 = \sum_{i \le 2w} a_i \pi^i` with `0 \le a_i < p`. The roots are
listed in the lexicographic order of their digits `(a_0, a_1, \dots)`, and the list is complete; this needs the
precision cap of `K` to be at least `2w + 1` digits (``PrecisionError`` otherwise). For `e = 1` and `p | n` the
old enumeration modulo `p^2` is kept (convention C1); if it finds some but not all of the roots (possible when
`v_p(n) \ge 2` or `p = 2`, where residues modulo `p^2` are too few for Hensel's lemma), ``return_all`` raises
``PrecisionError`` instead of returning an incomplete list.

**Roots of polynomials** (WP 1b3): :func:`polynomial_roots` certifies every root it returns by Hensel's lemma in its
Newton-polygon form (Sage's roots truncated where Sage over-claimed, ``PrecisionError`` where a root cannot be
certified); the old uncertified behaviour is :func:`polynomial_roots_legacy` (bit for bit), for the compatibility
shim.

**Domain.** Sage p-adic fields and rings `K` with ramification index 1 (`\QQ_p`, `\ZZ_p`, unramified extensions)
or residue degree 1 (Eisenstein extensions of `\QQ_p`); valuations and precisions are in units of the uniformizer
of `K`. Other parents raise ``TypeError`` (not a Sage p-adic parent) or ``NotImplementedError`` (ramified and
residually inert at once), as does ``our_sqrt`` for `p = 2` outside `\QQ_2`, where the old residue test is wrong.

**Precision** (no silent loss; :class:`~darmonpoints.core.errors.PrecisionError` otherwise). Let `u` be known
to relative precision `r`. Its `n`-th roots are determined to relative precision `\rho = r - e\, v_p(n)` when `p`
does not divide `n`, or when `\rho > e/(p-1)` (`e` the ramification index); if `p | n` and `\rho \le e/(p-1)`
the roots are not determined and ``PrecisionError`` is raised. Every root returned has relative precision at most
`\rho`, and is checked (`y^n = x` to the precision of the comparison; ``PrecisionError`` if the Newton iteration
failed). The old functions return the previous Newton iterate, which carries the full precision cap even when
`u` is known to fewer digits (example below): for inputs known to the full precision cap and `p \nmid n` both
agree bit for bit; otherwise the new root is the old one with the honest precision.

A zero known to `O(\pi^N)` has the `n`-th root `O(\pi^{\lceil N/n \rceil})` (the old functions returned the
zero itself, claiming `O(\pi^N)`); the exact zero is its own root; a negative power of zero raises
``ZeroDivisionError`` (the old ``our_nroot`` returned zero).

EXAMPLES::

    sage: from darmonpoints.padic.roots import our_sqrt, our_nroot
    sage: K = Qp(7, 10)
    sage: our_sqrt(K(2))
    3 + 7 + 2*7^2 + 6*7^3 + 7^4 + 2*7^5 + 7^6 + 2*7^7 + 4*7^8 + 6*7^9 + O(7^10)
    sage: our_sqrt(K(2), return_all=True)[1] == -our_sqrt(K(2))
    True
    sage: our_nroot(K(1), 3, return_all=True)
    [1 + O(7^10),
     2 + 4*7 + 6*7^2 + 3*7^3 + 2*7^5 + 6*7^6 + 2*7^7 + 4*7^8 + 3*7^9 + O(7^10),
     4 + 2*7 + 3*7^3 + 6*7^4 + 4*7^5 + 4*7^7 + 2*7^8 + 3*7^9 + O(7^10)]

An input known to fewer digits than the cap gives a root known to as many digits::

    sage: x = Qp(5, 20)(100).add_bigoh(3); x
    4*5^2 + O(5^3)
    sage: our_sqrt(x)
    2*5 + O(5^2)
    sage: from darmonpoints.util import our_sqrt as old_sqrt
    sage: old_sqrt(x)
    2*5 + O(5^21)
    sage: our_sqrt(Qp(5, 20)(0).add_bigoh(3))
    O(5^2)
"""

from itertools import product

from cypari2.handle_error import PariError
from sage.libs.pari import pari
from sage.matrix.constructor import Matrix as matrix
from sage.rings.infinity import Infinity
from sage.rings.integer_ring import Z as ZZ
from sage.rings.padics.padic_generic import pAdicGeneric
from sage.rings.padics.precision_error import PrecisionError as SagePrecisionError
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import Q as QQ

from ..core.errors import PrecisionError

__all__ = ["our_sqrt", "our_cuberoot", "our_nroot", "polynomial_roots", "polynomial_roots_legacy", "solve_quadratic"]


def _parent_and_value(xx, K):
    r"""
    The field ``K`` (default: the parent of ``xx``) and ``xx`` converted into it.
    """
    if K is None:
        K = xx.parent()
    else:
        xx = K(xx)
    if not isinstance(K, pAdicGeneric):
        raise TypeError("not a p-adic field or ring: %s" % (K,))
    return K, xx


def _ramification(K):
    r"""
    The prime, the ramification index and the residue degree of ``K`` over `\QQ_p`, checking the domain (see
    the module documentation).
    """
    e, f = ZZ(K.absolute_e()), ZZ(K.absolute_f())
    if e > 1 and f > 1:
        raise NotImplementedError(
            "roots are implemented in unramified or totally ramified fields only, not in %s" % (K,)
        )
    return ZZ(K.prime()), e, f


def _root_of_zero(z, n, return_all):
    r"""
    The ``n``-th root of the zero ``z``: ``z`` itself if it is exact, `O(\pi^{\lceil N/n \rceil})` if it is
    `O(\pi^N)`.
    """
    if n < 0:
        raise ZeroDivisionError("negative power of zero")
    N = z.precision_absolute()
    if N != Infinity:
        N = ZZ(N)
        z = z.parent()(0).add_bigoh(-((-N) // n))  # ceil(N / n)
    return [z] if return_all else z


def _root_precision(x, n, p, e):
    r"""
    The relative precision `\rho = r - e v_p(n)` to which the ``n``-th roots of the unit ``x`` (relative precision
    `r`) are determined; ``PrecisionError`` if `p | n` and `\rho \le e/(p-1)`.
    """
    r = ZZ(x.precision_relative())
    vn = ZZ(n).valuation(p)
    rho = r - e * vn
    if vn > 0 and rho * (p - 1) <= e:
        raise PrecisionError(
            "the %s-th roots of a unit known to relative precision %s are not determined" % (n, r)
        )
    return rho


def _nroot_newton(y0, n, x, prec):
    r"""
    Newton's iteration for `y^n = x` from ``y0`` (the loop of the old ``our_nroot``): the last iterate, once two
    consecutive ones are equal; ``PrecisionError`` if that does not happen in ``2 prec`` steps, or if an iterate
    becomes zero to its precision (Sage raises its own ``PrecisionError`` or ``ZeroDivisionError`` there, as the
    old function does: possible when `p | n` and the start is not close enough for Hensel's lemma).
    """
    y1 = y0
    y = 0
    num_iters = 0
    try:
        while y != y1 and num_iters < 2 * prec:
            num_iters += 1
            y = y1
            yn = y**n
            y1 = ((n - 1) * yn + x) * y / (n * yn)
    except (SagePrecisionError, ZeroDivisionError) as err:
        raise PrecisionError("the Newton iteration did not converge (%s)" % (err,)) from err
    if y != y1:
        raise PrecisionError("the Newton iteration did not converge")
    return y


def _wild_ramified_roots(x, n, K, p, e, return_all):
    r"""
    The ``n``-th roots of the unit ``x`` (``n > 0``, `p | n`) in the Eisenstein extension ``K`` of `\QQ_p`
    (`e > 1`), in the lexicographic order of their digits `(a_0, a_1, \dots)`, `y = \sum a_i \pi^i`,
    `0 \le a_i < p`; only the first one (or ``[]``) unless ``return_all``. They are the roots of the lift of ``x``
    to the precision cap, as precise as Newton's method gives them; the caller sets the honest precision.

    Let `w = v(n) = e\, v_p(n)`. Hensel's lemma: from a unit `y_0` with `v(y_0^n - x) > 2w` Newton's method
    converges to the only root `y` with `v(y - y_0) > w`. The truncation modulo `\pi^k` of a root `y` satisfies
    `v(y_0^n - x) \ge k`, so the truncations modulo `\pi^{2w+1}` are found digit by digit, keeping at each step
    the candidates with that property. Two roots differ by `y(\zeta - 1)` with `v(\zeta - 1) \le e/(p-1) \le w`:
    their balls `v(y - y_0) > w` are disjoint, so each root is refined once (from the first candidate of its ball),
    and the order of the roots is that of their first `w + 1` digits.

    EXAMPLES::

        sage: from darmonpoints.padic.roots import _wild_ramified_roots
        sage: F.<pi> = Qp(3, 6).extension(x^2 + 3)
        sage: R = _wild_ramified_roots(F(1), 3, F, 3, 2, True); len(R), all(r**3 == 1 for r in R)
        (3, True)
        sage: _wild_ramified_roots(F(2), 3, F, 3, 2, True)  # 2 = -(1 + pi^2); unit cubes are +-1 mod pi^3
        []
    """
    n = ZZ(n)
    w = e * n.valuation(p)
    depth = 2 * w + 1
    xt = x.lift_to_precision()
    if xt.precision_absolute() < depth:
        raise PrecisionError(
            "the %s-th roots in %s need a precision cap of at least %s digits (Hensel's lemma)" % (n, K, depth)
        )
    pi = K.uniformizer()
    cands = [K(0)]
    for k in range(depth):
        pik = pi**k
        cands = [c + K(a) * pik for c in cands for a in range(p) if ((c + K(a) * pik) ** n - xt).valuation() > k]
        if not cands:
            return []
    prec = K.precision_cap()
    roots = []
    for y0 in cands:
        if any((y0 - r).valuation() > w for r in roots):
            continue
        roots.append(_nroot_newton(y0, n, xt, prec))
        if not return_all:
            break
    return roots


def _check_roots(roots, n, xx):
    r"""
    Raise ``PrecisionError`` unless every element of ``roots`` is an ``n``-th root of ``xx`` (to the precision of
    the comparison).
    """
    for y in roots:
        if y**n != xx:
            raise PrecisionError("the Newton iteration did not converge to a %s-th root" % n)


def our_sqrt(xx, K=None, return_all=False):
    r"""
    A square root of ``xx`` in ``K`` (default: its parent), the first in the order of convention C1; with
    ``return_all``, the list ``[r, -r]`` (``[]`` if ``xx`` is not a square). ``ValueError`` if ``xx`` is not a
    square and ``return_all`` is false. See the module documentation for the domain and the precision.

    EXAMPLES::

        sage: from darmonpoints.padic.roots import our_sqrt
        sage: K.<g> = Qp(5, 6).extension(x^2 - 2)
        sage: our_sqrt(K(12))
        g + 3*g*5 + 4*g*5^3 + 2*g*5^4 + g*5^5 + O(5^6)
        sage: our_sqrt(K(12), return_all=True)[1]
        4*g + g*5 + 4*g*5^2 + 2*g*5^4 + 3*g*5^5 + O(5^6)
        sage: our_sqrt(Qp(5, 6)(2), return_all=True)
        []
        sage: our_sqrt(Qp(5, 6)(2))
        Traceback (most recent call last):
        ...
        ValueError: Not a square: 2 + O(5^6)
        sage: F.<pi> = Qp(5, 6).extension(x^2 - 5)
        sage: our_sqrt(pi^2 * 4)
        2*pi + O(pi^13)
        sage: our_sqrt(pi, return_all=True)
        []
    """
    K, xx = _parent_and_value(xx, K)
    if xx == 0:
        return _root_of_zero(xx, 2, return_all)
    p, e, deg = _ramification(K)
    if p == 2 and K.absolute_degree() > 1:
        raise NotImplementedError("square roots for p = 2 are implemented in Q_2 only")
    valp = xx.valuation()
    # (the old code tested valp * e, which is wrong for e > 1: valp is in units of the uniformizer)
    if valp % 2 != 0:
        if return_all:
            return []
        raise ValueError("Not a square")
    x = K.uniformizer() ** (-valp) * xx
    rho = _root_precision(x, 2, p, e)
    z = K.gen()
    found = False
    if p != 2:
        for avec in product(range(p), repeat=deg):
            y0 = K(avec[0])
            for a in avec[1:]:
                y0 = y0 * z + K(a)
            if (y0**2 - x).valuation() >= 1:
                found = True
                break
        if found is False:
            if return_all:
                return []
            raise ValueError("Not a square: %s" % x)
        y = _newton(lambda t: (t + x / t) / 2, y0, K)
    else:
        for avec in product(range(8), repeat=deg):
            y0 = K(avec[0])
            for a in avec[1:]:
                y0 = y0 * z + K(a)
            if (y0**2 - y0 + (1 - x) / 4).valuation() >= 1:
                found = True
                break
        if found is False:
            if return_all:
                return []
            raise ValueError("Not a square: %s" % x)
        y = _newton(lambda t: (t**2 - (1 - x) / 4) / (2 * t - 1), y0, K)
        y = 2 * y - 1
    ans = K.uniformizer() ** (valp // 2) * y.add_bigoh(rho)
    _check_roots([ans], 2, xx)
    return [ans, -ans] if return_all else ans


def _newton(step, y0, K):
    r"""
    Iterate ``step`` from ``y0`` until two consecutive iterates are equal, and return the previous one (as the old
    functions do; the precision is then set by the caller). ``PrecisionError`` if it does not stabilise.

    The old loops started from ``y = 0``, so that a first approximation ``y0 = 0`` (possible for `p = 2` in
    ``our_sqrt``, where the unknown is `(1 + \sqrt{x})/2`) stopped them at once, with a wrong root; here the first
    step is always taken. For ``y0 != 0`` the iterates are the same.
    """
    y, y1 = None, y0
    for _ in range(4 * K.precision_cap() + 20):
        if y is not None and y == y1:
            return y
        try:
            y, y1 = y1, step(y1)
        except (SagePrecisionError, ZeroDivisionError) as err:  # (an iterate zero to its precision)
            raise PrecisionError("the Newton iteration did not converge (%s)" % (err,)) from err
    raise PrecisionError("the Newton iteration did not converge")


def our_cuberoot(xx, K=None, return_all=False):
    r"""
    A cube root of ``xx`` in ``K`` (default: its parent); with ``return_all``, that root followed by its products
    with the roots of `t^2 + t + 1` in ``K``. ``ValueError`` if ``xx`` is not a cube (also with ``return_all``).

    Only ``util.discover_equation`` uses the old function. Differences with it: the valuation of the root is
    `v(x)/3` in units of the uniformizer (the old code used `e\, v(x)/3`, wrong for ramified fields), the Newton
    iteration is bounded, and the precision is honest (module documentation).

    EXAMPLES::

        sage: from darmonpoints.padic.roots import our_cuberoot
        sage: K = Qp(7, 6)
        sage: our_cuberoot(K(8))
        1 + 5*7 + 6*7^3 + 5*7^4 + 2*7^5 + O(7^6)
        sage: our_cuberoot(K(8), return_all=True)
        [1 + 5*7 + 6*7^3 + 5*7^4 + 2*7^5 + O(7^6),
         4 + 7 + 6*7^2 + 7^4 + 4*7^5 + O(7^6),
         2 + O(7^6)]
        sage: our_cuberoot(K(3))
        Traceback (most recent call last):
        ...
        ValueError: Not a cube
    """
    K, xx = _parent_and_value(xx, K)
    if xx == 0:
        return _root_of_zero(xx, 3, return_all)
    p, e, deg = _ramification(K)
    valp = xx.valuation()
    if valp % 3 != 0:
        raise ValueError("Not a cube")
    x = K.uniformizer() ** (-valp) * xx
    rho = _root_precision(x, 3, p, e)
    z = K.gen()
    found = False
    ppow = p if p != 3 else 9
    minval = 1 if p != 3 else 2
    if p == 3 and e > 1:
        # (the integers modulo 9 miss the cube roots that are not congruent to an integer: module documentation)
        ys = _wild_ramified_roots(x, 3, K, p, e, False)
        if not ys:
            raise ValueError("Not a cube")
        y = ys[0]
    else:
        if deg == 1:
            for y0 in range(ppow):
                if (K(y0) ** 3 - x).valuation() >= minval:
                    found = True
                    break
        else:
            for avec in product(range(ppow), repeat=deg):
                y0 = K(0)
                for a in avec:
                    y0 *= z
                    y0 += K(a)
                if (y0**3 - x).valuation() >= minval:
                    found = True
                    break
        if found is False:
            raise ValueError("Not a cube")
        y = _newton(lambda t: (2 * t * t**2 + x) / (3 * t**2), y0, K)
    ans = K.uniformizer() ** (valp // 3) * K(y).add_bigoh(rho)
    if return_all:
        cubicpol = PolynomialRing(K, "t")([1, 1, 1])
        ans = [ans] + [K(o) * ans for o, _ in cubicpol.roots()]
        _check_roots(ans, 3, xx)
        return ans
    _check_roots([ans], 3, xx)
    return ans


def our_nroot(xx, n, K=None, return_all=False):
    r"""
    An ``n``-th root of ``xx`` in ``K`` (default: its parent), the first in the order of convention C1; with
    ``return_all``, the list of all of them in that order (``[]`` if there is none). ``n`` may be negative (roots
    of `1/x`). ``ValueError`` if there is no root and ``return_all`` is false.

    When `p \nmid n` the residues of the roots are computed in the residue field and sorted as the enumeration of
    the old function would find them; one root is refined by Newton's method and the others are its products with
    Teichmueller lifts of roots of unity. When `p | n` and `e = 1` the residues modulo `p^2` (`2^3` for `p = 2`) are
    enumerated and each is refined; when `p | n` and `e > 1` the roots are found by Hensel's lemma from their
    truncations modulo `\pi^{2 e v_p(n) + 1}`. See the module documentation for the domain, the order of the roots
    in ramified fields and the precision.

    EXAMPLES::

        sage: from darmonpoints.padic.roots import our_nroot
        sage: K.<a> = Qq(3^2, 5)
        sage: R = our_nroot(K(1), 8, return_all=True); len(R), R[0]
        (8, 1 + O(3^5))
        sage: R[1]
        2 + 2*3 + 2*3^2 + 2*3^3 + 2*3^4 + O(3^5)
        sage: our_nroot(K(1), -2, return_all=True)
        [1 + O(3^5), 2 + 2*3 + 2*3^2 + 2*3^3 + 2*3^4 + O(3^5)]
        sage: our_nroot(K(8), 3), our_nroot(K(4), 3, return_all=True)
        (2 + O(3^4), [])
        sage: our_nroot(K(8).add_bigoh(1), 3)
        Traceback (most recent call last):
        ...
        PrecisionError: the 3-th roots of a unit known to relative precision 1 are not determined

    Ramified fields with `p | n` (the cube roots of 1 in `\QQ_3(\sqrt{-3})`; a cube root that is not congruent to
    an integer)::

        sage: F.<pi> = Qp(3, 12).extension(x^2 + 3)
        sage: R = our_nroot(F(1), 3, return_all=True); len(R), all(r**3 == 1 for r in R), R[0]
        (3, True, 1 + O(pi^22))
        sage: E.<s> = Qp(3, 12).extension(x^2 - 3)
        sage: our_nroot((1 + s)**3, 3) == 1 + s
        True
    """
    K, xx = _parent_and_value(xx, K)
    n = ZZ(n)
    if n == 0:
        raise ValueError("n must be non-zero")
    if xx == 0:
        return _root_of_zero(xx, n, return_all)
    if n == 1:
        return [xx] if return_all else xx
    elif n == -1:
        return [xx**-1] if return_all else xx**-1
    sgn = n.sign()
    n = n.abs()
    p, e, deg = _ramification(K)
    prec = K.precision_cap()
    valp = xx.valuation()
    if valp % n != 0:
        if return_all:
            return []
        raise ValueError("Not an n-th power")
    x = K.uniformizer() ** (-valp) * xx
    rho = _root_precision(x, n, p, e)
    z = K.gen()
    if n % p == 0:
        minval = 3 if p == 2 else 2
    else:
        minval = 1
    ppow = p**minval
    zetas = None
    wild = None
    if minval > 1 and e > 1:
        # p | n in a ramified field: Hensel's lemma from the truncations modulo pi^(2w+1) (module documentation)
        wild = _wild_ramified_roots(x, n, K, p, e, return_all)
        y0list = wild
    elif minval == 1:
        # n is prime to p: the residues of the roots are the n-th roots of the residue of x, found in the residue
        # field, and they lift uniquely. They are sorted as the enumeration below would find them.
        rbar = x.residue().nth_root(n, all=True)
        if deg == 1:
            key = lambda r: (ZZ(r),)
        else:
            # The enumeration writes y0 = a_0 z^(deg-1) + ... + a_(deg-1)
            zbar = K(z).residue()
            Minv = matrix([(zbar ** (deg - 1 - i))._vector_() for i in range(deg)]).inverse()
            key = lambda r: tuple(ZZ(c) for c in r._vector_() * Minv)
        rbar = sorted(rbar, key=key)
        if not return_all:
            rbar = rbar[:1]
        # (K(r) is only known modulo p: lift it to full precision, or the Newton iteration would stop there)
        y0list = [K(rbar[0]).lift_to_precision()] if rbar else []
        # The roots differ by m-th roots of unity (m = len(rbar)), which are Teichmueller lifts: refine only the
        # first root, and multiply it by the powers of the Teichmueller lift of a generator of the residual m-th
        # roots of unity.
        m = len(rbar)
        if m > 1:
            k = rbar[0].parent()
            omega = k.multiplicative_generator() ** ((k.order() - 1) // m)
            dlog = {}
            w = k.one()
            for i in range(m):
                dlog[w] = i
                w *= omega
            zeta = K.teichmuller(omega)
            zpows = [K.one()]
            for i in range(1, m):
                zpows.append(zpows[-1] * zeta)
            zetas = [zpows[dlog[r / rbar[0]]] for r in rbar]
    elif deg == 1:
        y0list = []
        for y0 in range(ppow):
            if (y0**n - x).valuation() >= minval and y0 not in y0list:
                y0list.append(y0)
                if not return_all:
                    break
    else:
        y0list = []
        for avec in product(range(ppow), repeat=deg):
            y0 = avec[0]
            for a in avec[1:]:
                y0 = y0 * z + a
            if (y0**n - x).valuation() >= minval and y0 not in y0list:
                y0list.append(y0)
                if not return_all:
                    break
    if len(y0list) == 0 and not return_all:
        raise ValueError("Not an n-th power")
    if wild is not None:
        ys = wild  # (already refined)
    else:
        ys = [_nroot_newton(y0, n, x, prec) for y0 in y0list]
    if zetas is not None and ys:
        ys = [ys[0] * zeta for zeta in zetas]
    ans_list = []
    roots = []
    # (with zetas, the roots have distinct residues, so they are distinct; so are the roots of the Hensel enumeration)
    distinct = zetas is not None or wild is not None
    for y in ys:
        ans = K.uniformizer() ** (valp // n) * K(y).add_bigoh(rho)
        roots.append(ans)
        if sgn == 1:
            if distinct or ans not in ans_list:
                ans_list.append(ans)
        else:
            ansinv = ans**-1
            if distinct or ansinv not in ans_list:
                ans_list.append(ansinv)
    _check_roots(roots, n, xx)
    if return_all:
        if ans_list and wild is None and minval > 1:
            # e = 1, p | n: the old enumeration modulo p^2 may miss roots; there are as many roots as n-th roots of
            # unity in K (those of order prime to p, and -1 for p = 2; e = 1 has no others)
            q = p**deg
            expected = n.gcd(q - 1) * (n.gcd(2) if p == 2 else 1)
            if len(ans_list) != expected:
                raise PrecisionError(
                    "the Newton iteration from the residues modulo %s found %s of the %s %s-th roots"
                    % (ppow, len(ans_list), expected, n)
                )
        return ans_list
    return ans_list[0]


def polynomial_roots_legacy(f, K):
    r"""
    Sage's roots of ``f`` in ``K`` (``f.change_ring(K).roots()``, without multiplicities, in Sage's order): the
    old ``util.polynomial_roots`` bit for bit, kept for the Stage 5 compatibility shim. The roots and their
    precisions are **not** certified: even for exact ``f`` Sage can claim a last digit that is wrong when
    `v(f'(r)) > 0` (in ``Qp(2, 12)`` both roots of `x^2 - 9` are wrong at `2^{11}`), and for coefficients known
    only to their precision the roots can be wrong, missing or extra. Use :func:`polynomial_roots`.

    EXAMPLES::

        sage: from darmonpoints.padic.roots import polynomial_roots_legacy
        sage: x = QQ['x'].gen()
        sage: polynomial_roots_legacy(x^2 - 9, Qp(2, 12))
        [1 + 2 + 2^11 + O(2^12), 1 + 2^2 + 2^3 + 2^4 + 2^5 + 2^6 + 2^7 + 2^8 + 2^9 + 2^10 + O(2^12)]
    """
    return [o for o, _ in f.change_ring(K).roots()]


def _exact_in(r, Kb):
    r"""
    The element ``r`` of a p-adic field `K`, its digits beyond its precision taken to be zero, as an element of
    ``Kb`` (the same field with a larger precision cap) known to the full precision of ``Kb``. Eisenstein
    extensions go through the `\pi`-adic digits (Sage's conversion between two caps garbles their last digits).
    """
    if r.is_zero():
        return Kb(0)
    K = r.parent()
    if K.absolute_degree() == 1:
        return Kb(QQ(r.lift()))
    if K.absolute_e() == 1 and K.base_ring().absolute_degree() == 1:
        return Kb([QQ(c.lift()) for c in r.polynomial().list()])
    if K.absolute_f() == 1 and K.base_ring().absolute_degree() == 1:
        pi, v = Kb.uniformizer(), r.valuation()
        return sum((Kb(ZZ(d)) * pi ** (v + i) for i, d in enumerate(r.expansion()) if d != 0), Kb(0))
    raise NotImplementedError("certified roots in two-step extensions: %s" % (K,))


def _lower(b):
    r"""
    A lower bound for the valuation of every lift of the element ``b``: its valuation, or its precision if it
    vanishes modulo it (``+Infinity`` for an exact zero).
    """
    return b.precision_absolute() if b.is_zero() else ZZ(b.valuation())


def _isolate(b, E):
    r"""
    The Newton-polygon test of the module documentation. ``b`` are the Taylor coefficients `b_k = g^{(k)}(r)/k!` of
    a polynomial at a point `r`, ``E[k]`` a lower bound for the valuation of the change of `b_k` over the lifts of
    the coefficients of the polynomial (``+Infinity`` for exact coefficients). Returns ``(t, limited)``: every lift
    has exactly one root `\alpha` with `v(\alpha - r) \ge t` (``t = +Infinity``: `r` itself is the root), or ``None``
    if this cannot be certified; ``limited`` tells whether ``t`` is limited by the working precision (`b_0` vanishes
    modulo the precision of its computation).
    """
    b1 = b[1] if len(b) > 1 else None
    if b1 is None or b1.is_zero():
        return None
    v1 = ZZ(b1.valuation())
    if v1 >= E[1]:
        return None
    lb = [min(_lower(bk), Ek) for bk, Ek in zip(b, E)]
    t = lb[0] - v1
    # the bound on v(b_0) comes from the working precision (not from the digits of r or of the coefficients)
    limited = b[0].is_zero() and b[0].precision_absolute() < E[0]
    for k in range(2, len(b)):
        if lb[k] == Infinity:
            continue
        # need (k - 1) t > v1 - lb[k]
        if t != Infinity and (k - 1) * t <= v1 - lb[k]:
            return None
    return t, limited


def _taylor(g, rb):
    r"""
    The Taylor coefficients of the polynomial ``g`` (over the field of ``rb``) at ``rb``.
    """
    Kb = rb.parent()
    y = PolynomialRing(Kb, "y").gen()
    return g(y + rb).padded_list(g.degree() + 1)


def _independent_root_count(g, K, Kb, W):
    r"""
    The number of roots in ``K`` of the squarefree polynomial ``g`` with rational coefficients, computed
    independently of Sage's root finding when `e = 1` (PARI ``polrootspadic`` over `\QQ_p` or the unramified
    extension `[T, p]`, exact integer input), else by Sage's ``roots(secure=True)`` at the working precision ``W``.
    """
    p = ZZ(K.prime())
    gi = (g * g.denominator()).change_ring(ZZ)
    gp_poly = pari(gi.list()).Polrev("x")
    digits = W // ZZ(K.absolute_e()) + 1
    if K.absolute_degree() == 1:
        roots = pari.polrootspadic(gp_poly, p, digits)
        if not K.is_field():
            roots = [r for r in roots if r.valuation(p) >= 0]
        return len(roots)
    if K.is_field() and K.absolute_e() == 1 and K.base_ring().absolute_degree() == 1:
        # PARI's unramified version needs a unit leading coefficient: the monic a^(n-1) g(y/a) has the roots a x
        c = gi.list()
        n, a = len(c) - 1, c[-1]
        h = [cj * a ** (n - 1 - j) for j, cj in enumerate(c[:-1])] + [1]
        T = K.defining_polynomial(exact=True).change_ring(ZZ)
        return len(pari.polrootspadic(pari(h).Polrev("x"), [pari(T.list()).Polrev("y"), p], digits))
    return len(g.change_ring(Kb).roots(secure=True))


def polynomial_roots(f, K):
    r"""
    The roots of the polynomial ``f`` in the p-adic field ``K`` (without multiplicities, in Sage's order), each
    with a **certified** precision: every digit returned is a digit of a root of ``f`` (of every lift of ``f`` when
    its coefficients are p-adic). The legacy uncertified function is :func:`polynomial_roots_legacy`.

    **Method.** Let `g` be the squarefree part of ``f`` (exact coefficients) or ``f`` itself (p-adic coefficients).
    The candidates are Sage's roots (those of ``f`` when it is squarefree, as the old function, else those of `g`).
    For a candidate `r` (its digits padded with zeros, an exact point) let `b_k = g^{(k)}(r)/k!`, computed in the
    same field with a larger precision cap. If `b_1 \ne 0` and `t = v(b_0) - v(b_1)` satisfies
    `(k-1) t > v(b_1) - v(b_k)` for every `k \ge 2` (the segment of slope `-t` of the Newton polygon of `g(r + y)`
    has length one), then `g` has exactly one root `\alpha` with `v(\alpha - r) \ge t` (Hensel's lemma in its
    Newton-polygon form). The root is returned as `r` with precision `\min(t, \text{Sage's precision of } r)`: Sage's
    root truncated where it was wrong (bit for bit with the old function where it was right). For p-adic
    coefficients known to `N_j`, the change of `b_k` over the lifts has valuation at least
    `\min_{j \ge k} (N_j + (j-k) v(r))`; `v(b_1)` must be determined and the lower bounds of the other `b_k` enter
    the test, so the conclusion holds for every lift.

    **Failures** (:class:`~darmonpoints.core.errors.PrecisionError`, never a wrong digit): a candidate that cannot be
    isolated (a cluster of roots closer than the precision cap, or a wrong candidate); two candidates isolating the
    same root; exact coefficients: a number of certified roots different from an independent count (PARI
    ``polrootspadic`` for `e = 1`, Sage's ``roots(secure=True)`` at the working precision for Eisenstein
    extensions); p-adic coefficients: fewer than `\deg f` certified roots (the set of roots in `K` is then not
    certified for every lift: a lift may have a root that others lack), or a leading coefficient that vanishes
    modulo its precision. A root that is isolated but whose disc does not determine a digit (`t \le v(r)`) is
    returned as `O(\pi^t)`.

    **Domain.** Coefficients rational (``ZZ``, ``QQ``) or in a p-adic ring with the prime of ``K``; ``K`` = `\QQ_p`,
    `\ZZ_p`, an unramified extension or an Eisenstein extension of `\QQ_p` (``NotImplementedError`` for two-step
    extensions, ``TypeError`` for other coefficients).

    EXAMPLES::

        sage: from darmonpoints.padic.roots import polynomial_roots
        sage: x = QQ['x'].gen()
        sage: K.<g> = Qp(5, 20).extension(x^2 - x - 13)
        sage: f = x^8 - 576*x^6 + 86568*x^4 - 731648*x^2 + 3283344
        sage: alpha = polynomial_roots(f, K)[0]
        sage: alpha.precision_absolute(), f(alpha)
        (20, O(5^20))

    Sage's last digit is wrong for both roots of `x^2 - 9` over `\QQ_2` (the roots are `3` and `-3`); the certified
    roots stop before it::

        sage: polynomial_roots(x^2 - 9, Qp(2, 12))
        [1 + 2 + O(2^11), 1 + 2^2 + 2^3 + 2^4 + 2^5 + 2^6 + 2^7 + 2^8 + 2^9 + 2^10 + O(2^11)]

    Repeated roots are found from the squarefree part; p-adic coefficients need a certified complete answer::

        sage: polynomial_roots((x - 3)^2 * (x + 1), Qp(2, 12))
        [1 + 2 + 2^2 + 2^3 + 2^4 + 2^5 + 2^6 + 2^7 + 2^8 + 2^9 + O(2^10),
         1 + 2 + O(2^10)]
        sage: K = Qp(5, 10); t = K['t'].gen()
        sage: polynomial_roots(t^2 - K(1).add_bigoh(3), K)
        [4 + 4*5 + 4*5^2 + O(5^3), 1 + O(5^3)]
        sage: polynomial_roots(t^2 - K(5).add_bigoh(3), K)
        Traceback (most recent call last):
        ...
        PrecisionError: polynomial_roots: 0 certified roots of a polynomial of degree 2 with p-adic coefficients; the roots in K are not determined by the coefficients
    """
    if not isinstance(K, pAdicGeneric):
        raise TypeError("not a p-adic field or ring: %s" % (K,))
    R = f.base_ring()
    if isinstance(R, pAdicGeneric):
        if R.prime() != K.prime():
            raise TypeError("coefficients in a p-adic ring of another prime")
        exact = False
    else:
        try:
            coeffs = [QQ(c) for c in f.list()]
        except (TypeError, ValueError):
            raise TypeError("polynomial_roots: coefficients must be rational or p-adic, not in %s" % (R,))
        exact = True
    if f.degree() < 1:
        raise ValueError("polynomial_roots: a polynomial of positive degree is needed")
    cap = ZZ(K.precision_cap())
    if exact:
        fQ = PolynomialRing(QQ, "x")(coeffs)
        g = fQ // fQ.gcd(fQ.derivative())
        squarefree = g.degree() == fQ.degree()
        try:
            cands = polynomial_roots_legacy(f if squarefree else g, K)
        except SagePrecisionError:
            cands = None
        E = [Infinity] * (g.degree() + 1)
    else:
        fK = f.change_ring(K)
        c = fK.list()
        if c[-1].is_zero():
            raise PrecisionError("polynomial_roots: the leading coefficient vanishes modulo its precision")
        Ncoef = [ci.precision_absolute() for ci in c]
        g = fK
        try:
            cands = polynomial_roots_legacy(fK, K)
        except SagePrecisionError as err:
            raise PrecisionError("polynomial_roots: Sage could not find the roots: %s" % err)
    W = 2 * cap + 16
    for attempt in range(3):
        Kb = K.change(prec=W)
        if not Kb.is_field():
            Kb = Kb.fraction_field()
        if exact:
            gb = g.change_ring(Kb)
        else:
            gb = PolynomialRing(Kb, "x")([_exact_in(ci.add_bigoh(Ni).lift_to_precision() if Ni != Infinity else ci, Kb)
                                          for ci, Ni in zip(c, Ncoef)])
        if cands is None:
            try:
                cands = [K(o) for o, _ in gb.roots()]
            except SagePrecisionError as err:
                if attempt < 2:
                    W = 2 * W
                    continue
                raise PrecisionError("polynomial_roots: the roots could not be separated (%s)" % err)
        out, discs, retry = [], [], False
        for r in cands:
            sage_prec = r.precision_absolute()
            rb = _exact_in(r.lift_to_precision(), Kb)
            if not exact:
                vr = Infinity if rb.is_zero() else ZZ(rb.valuation())
                Ek = []
                for k in range(len(c)):
                    terms = [Ncoef[j] + (j - k) * vr if j > k else Ncoef[j] for j in range(k, len(c))
                             if Ncoef[j] != Infinity and not (j > k and vr == Infinity)]
                    Ek.append(min(terms) if terms else Infinity)
                E = Ek
            res = _isolate(_taylor(gb, rb), E)
            if res is None:
                if attempt < 2:
                    retry = True
                    break
                raise PrecisionError("polynomial_roots: the candidate %s cannot be isolated (clustered roots or not "
                                     "enough precision)" % r)
            t, limited = res
            if limited and t < sage_prec and attempt < 2:
                retry = True
                break
            prec = min(t, sage_prec)
            root = r.lift_to_precision().add_bigoh(prec)
            for s, ts in discs:
                if (rb - s).is_zero() or (rb - s).valuation() >= min(t, ts):
                    raise PrecisionError("polynomial_roots: two candidates isolate the same root (%s)" % root)
            discs.append((rb, t))
            out.append(root)
        if retry:
            W = 2 * W
            continue
        break
    if exact:
        if len(out) < g.degree():
            try:
                count = _independent_root_count(g, K, Kb, W)
            except (PariError, SagePrecisionError) as err:
                raise PrecisionError("polynomial_roots: the number of roots could not be certified (%s)" % err)
            if count != len(out):
                raise PrecisionError("polynomial_roots: %s certified roots, but an independent count gives %s"
                                     % (len(out), count))
    elif len(out) < f.degree():
        raise PrecisionError("polynomial_roots: %s certified roots of a polynomial of degree %s with p-adic "
                             "coefficients; the roots in K are not determined by the coefficients"
                             % (len(out), f.degree()))
    return out


def solve_quadratic(f, K=None, return_all=False):
    r"""
    A root `(-b + \sqrt{b^2 - 4ac}) / 2a` of the quadratic polynomial ``f`` `= a x^2 + b x + c`, with the square
    root of :func:`our_sqrt` (in ``K``, default: the parent of the discriminant); with ``return_all`` the list of
    both roots, that one first. ``ValueError`` if ``f`` does not have degree 2 or the discriminant is not a square.

    EXAMPLES::

        sage: from darmonpoints.padic.roots import solve_quadratic
        sage: x = QQ['x'].gen()
        sage: K = Qp(7, 5)
        sage: solve_quadratic(x^2 - 2, K)
        4 + 5*7 + 4*7^2 + 5*7^4 + O(7^5)
        sage: solve_quadratic(x^2 - 3*x + 2, K, return_all=True)
        [2 + O(7^5), 1 + O(7^5)]
    """
    a, b, c = f[2], f[1], f[0]
    if f.degree() != 2:
        raise ValueError("not a quadratic polynomial")
    disc = b * b - 4 * a * c
    discrt = our_sqrt(disc, K, False)
    if return_all:
        return [(-b + discrt) / (2 * a), (-b - discrt) / (2 * a)]
    return (-b + discrt) / (2 * a)
