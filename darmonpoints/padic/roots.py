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

from sage.matrix.constructor import Matrix as matrix
from sage.rings.infinity import Infinity
from sage.rings.integer_ring import Z as ZZ
from sage.rings.padics.padic_generic import pAdicGeneric
from sage.rings.padics.precision_error import PrecisionError as SagePrecisionError
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing

from ..core.errors import PrecisionError

__all__ = ["our_sqrt", "our_cuberoot", "our_nroot", "polynomial_roots", "solve_quadratic"]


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


def polynomial_roots(f, K):
    r"""
    The roots of the polynomial ``f`` in the p-adic field ``K`` (without multiplicities, in Sage's order).

    The roots and their precisions are Sage's (``f.change_ring(K).roots()``, as in the old function); they are not
    certified. The callers pass polynomials with exact coefficients (defining polynomials, minimal polynomials). Even
    then Sage can claim a last digit that is wrong when `v(f'(r)) > 0`: in ``Qp(2, 12)`` the roots of
    `x^2 - 9` are ``1 + 2 + 2^11 + O(2^12)`` (the root is 3) and ``1 + 2^2 + ... + 2^10 + O(2^12)``; for
    coefficients known only to their precision the roots can be wrong, missing or extra (verify fix round of WP 1b1,
    REVIEW_FIX.md; kept bit for bit with the old function, a fix needs a decision).

    EXAMPLES::

        sage: from darmonpoints.padic.roots import polynomial_roots
        sage: x = QQ['x'].gen()
        sage: K.<g> = Qp(5, 20).extension(x^2 - x - 13)
        sage: f = x^8 - 576*x^6 + 86568*x^4 - 731648*x^2 + 3283344
        sage: alpha = polynomial_roots(f, K)[0]
        sage: alpha.precision_absolute(), f(alpha)
        (20, O(5^20))
    """
    return [o for o, _ in f.change_ring(K).roots()]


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
