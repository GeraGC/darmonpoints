r"""
Number field helpers: inclusion and isomorphism tests, monogenic module generators of quadratic extensions, units of
relative norm one, smoothness and real/imaginary parts.

Old locations: ``darmonpoints.util`` and level-computations ``dvk_wrappers.nf_is_included``/``nf_is_isomorphic``,
``level_computations.lift_free.field_isomorphism``.

EXAMPLES::

    sage: from darmonpoints.fields.numfield import is_included, is_isomorphic
    sage: is_included("x^2 - 5", "x^4 - 6*x^2 + 4"), is_included("x^2 - 7", "x^4 - 6*x^2 + 4")
    (True, False)
    sage: is_isomorphic("x^2 - 5", "x^2 - x - 1"), is_isomorphic("x^2 - 5", "x^2 - 7")
    (True, False)
"""

from itertools import product

from cypari2 import PariError
from sage.arith.misc import valuation
from sage.libs.pari import pari
from sage.matrix.constructor import Matrix
from sage.misc.verbose import verbose
from sage.parallel.decorate import fork
from sage.rings.infinity import Infinity
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ

from darmonpoints.core.errors import PrecisionError

__all__ = [
    "is_smooth",
    "real_part",
    "imag_part",
    "is_included",
    "is_isomorphic",
    "field_isomorphism",
    "module_generators",
    "generates_relative_integers",
    "find_the_unit_of",
]


def is_smooth(x, B):
    r"""
    Whether ``x`` is, up to sign, a product of powers of the primes in ``B``.

    EXAMPLES::

        sage: from darmonpoints.fields.numfield import is_smooth
        sage: [is_smooth(x, [2, 3]) for x in [1, -1, 12, -18, 10, 3/4]]
        [True, True, True, True, False, True]
        sage: is_smooth(0, [])
        False
    """
    for p in B:
        x /= p ** (valuation(x, p))
    return x == 1 or x == -1


def real_part(a):
    r"""
    The real part of ``a``; ``a`` itself if it has none (the point at infinity).

    EXAMPLES::

        sage: from darmonpoints.fields.numfield import real_part
        sage: real_part(CC(1, 2)), real_part(Infinity)
        (1.00000000000000, +Infinity)
    """
    try:
        return a.real()
    except AttributeError:
        return a


def imag_part(a):
    r"""
    The imaginary part of ``a``; ``a`` itself if it is the point at infinity or has no imaginary part.

    EXAMPLES::

        sage: from darmonpoints.fields.numfield import imag_part
        sage: imag_part(CC(1, 2)), imag_part(Infinity)
        (2.00000000000000, +Infinity)
    """
    if a is Infinity:
        return a
    try:
        if a.is_infinity():
            return a
    except AttributeError:
        pass
    try:
        return a.imag()
    except AttributeError:
        return a


_TIMED_OUT = "NO DATA (timed out)"  # what sage.parallel.decorate.fork returns for a killed child


def _run_pari_test(name, f, g):
    """``("ok", bool)`` or ``("error", message)`` for the PARI test ``name`` on the polynomial strings ``f``, ``g``."""
    try:
        return "ok", str(getattr(pari, name)(pari(f), pari(g))) != "0"
    except PariError as e:
        return "error", str(e)


def _pari_field_test(name, poly1, poly2, timeout):
    """``True``/``False`` from ``nfisincl``/``nfisisom``; ``None`` if ``timeout`` seconds pass first.

    With a timeout the test runs in a forked child: interrupting PARI in-process (alarm) corrupts its stack and leads
    to later segfaults."""
    f, g = str(poly1), str(poly2)
    if timeout:
        result = fork(_run_pari_test, timeout=timeout, verbose=False)(name, f, g)
        if result == _TIMED_OUT:
            verbose(f"timed out {name} for {f} and {g}")
            return None
        if not isinstance(result, tuple):
            raise RuntimeError(f"the PARI child process for {name}({f}, {g}) failed: {result}")
    else:
        result = _run_pari_test(name, f, g)
    if result[0] == "error":
        raise ValueError(f"PARI error in {name}({f}, {g}): {result[1]}")
    return result[1]


def is_included(poly1, poly2, timeout=0):
    r"""
    Whether the field defined by ``poly1`` embeds into the field defined by ``poly2`` (``None`` after ``timeout``
    seconds; 0 or ``None`` means no limit). A PARI error raises ``ValueError``.

    EXAMPLES::

        sage: from darmonpoints.fields.numfield import is_included
        sage: x = polygen(QQ)
        sage: is_included(x^2 - 5, x^4 - 6*x^2 + 4)
        True
        sage: is_included("x^2 - 4", "x^2 - 5")
        Traceback (most recent call last):
        ...
        ValueError: PARI error in nfisincl(x^2 - 4, x^2 - 5): ...
    """
    return _pari_field_test("nfisincl", poly1, poly2, timeout)


def is_isomorphic(poly1, poly2, timeout=0):
    r"""
    Whether ``poly1`` and ``poly2`` define isomorphic fields (``None`` after ``timeout`` seconds; 0 or ``None`` means
    no limit). A PARI error raises ``ValueError``.

    EXAMPLES::

        sage: from darmonpoints.fields.numfield import is_isomorphic
        sage: is_isomorphic("x^4 - 6*x^2 + 4", "x^4 - 26*x^2 + 9")
        True
    """
    return _pari_field_test("nfisisom", poly1, poly2, timeout)


def field_isomorphism(K_from, K_to, D, embed_sqrt):
    r"""
    The isomorphism ``K_from -> K_to`` of unramified quadratic extensions of `\QQ_p` (at the precision of ``K_to``)
    sending ``embed_sqrt(K_from, D)`` to ``embed_sqrt(K_to, D)``.

    ``embed_sqrt`` is the convention choosing `\sqrt{D}` in a p-adic field (it belongs to the p-adic layer and is
    passed in). Raises ``ValueError`` if the fields are not isomorphic in this way and
    :class:`~darmonpoints.core.errors.PrecisionError` (an ``ArithmeticError``) if neither of the two embeddings agrees
    with the convention to at least half the precision cap of ``K_to``.

    EXAMPLES::

        sage: from darmonpoints.fields.numfield import field_isomorphism
        sage: K.<g> = Qq(9, 20)
        sage: L.<h> = Qp(3, 20).extension(x^2 + 1)
        sage: sq = lambda F, D: F(D).sqrt()
        sage: phi = field_isomorphism(K, L, -1, sq)
        sage: (phi(sq(K, -1)) - sq(L, -1)).valuation() >= 19
        True
    """
    R = PolynomialRing(K_to, "y")
    roots = [r for r, _ in R(K_from.modulus().change_ring(K_to)).roots()]
    if len(roots) != 2:
        raise ValueError(f"{K_from} and {K_to} are not isomorphic unramified quadratic extensions")
    s_to = embed_sqrt(K_to, D)
    s_from = embed_sqrt(K_from, D)
    best = None
    for r in roots:
        phi = lambda x, r=r: x.polynomial().change_ring(K_to)(r)
        d = (phi(s_from) / s_to - 1).valuation()
        if best is None or d > best[0]:
            best = (d, phi)
    if best[0] < K_to.precision_cap() // 2:
        raise PrecisionError(f"no isomorphism fixes sqrt({D}) (best agreement {best[0]} digits)")
    return best[1]


def generates_relative_integers(K, w):
    r"""
    Whether `O_K = O_F[w]` for the quadratic extension ``K`` of ``F``: ``w`` is integral and the discriminant of
    `(1, w)` generates the relative discriminant.

    EXAMPLES::

        sage: from darmonpoints.fields.numfield import generates_relative_integers
        sage: F.<r> = NumberField(x^2 - 5)
        sage: K.<b> = F.extension(x^2 + 1)
        sage: generates_relative_integers(K, b), generates_relative_integers(K, 2*b), generates_relative_integers(K, b/2)
        (True, False, False)
    """
    F = K.base_field()
    if not w.is_integral():
        return False
    t = w.trace(F)
    n = w.norm(F)
    if t * t - 4 * n == 0:
        return False
    return F.ideal(t * t - 4 * n) == K.relative_discriminant()


def _module_generators_rnf(K):
    """A candidate ``[1, w]`` from the relative HNF basis of PARI (not necessarily correct: the caller checks it)."""
    F = K.base_field()
    a = F.gen()
    b = K.gen()
    y = pari("y")
    FP = F.pari_bnf().subst(pari("x"), y)
    gP = K.pari_rnf()[0]
    BP = pari.rnfhnfbasis(FP, gP)
    A = Matrix(F, 2, 2, 0)
    for jj in range(2):
        for ii in range(2):
            entry = BP[ii, jj]
            if entry.type() == "t_COL":  # coordinates on the integral basis of F
                entry = pari.nfbasistoalg(FP, entry)
            tmp = [QQ(c) for c in pari.lift(entry).Vec()]
            if len(tmp) == 2:
                A[ii, jj] = tmp[0] * a + tmp[1]
            else:
                A[ii, jj] = tmp[0]
    return (Matrix(K, 1, 2, [1, b]) * A).list()


def module_generators(K):
    r"""
    ``[1, w]`` with `O_K = O_F[w]` for a quadratic extension ``K`` of ``F`` (when the ring of integers is monogenic
    over `O_F`; ``NotImplementedError`` if no such ``w`` is found).

    EXAMPLES::

        sage: from darmonpoints.fields.numfield import module_generators
        sage: F.<r> = NumberField(x^3 - x^2 - x + 2)
        sage: K.<b> = F.extension(polygen(F)^2 - (-3*r^2 + 9*r - 6))
        sage: one, w = module_generators(K)
        sage: t, n = w.trace(F), w.norm(F)
        sage: w.is_integral() and F.ideal(t^2 - 4*n) == K.relative_discriminant()
        True
        sage: module_generators(QuadraticField(5))
        [1, 1/2*a + 1/2]
    """
    F = K.base_field()
    if F == QQ:
        return [1, K.maximal_order().ring_generators()[0]]
    try:
        ans = _module_generators_rnf(K)
        if generates_relative_integers(K, ans[1]):
            return ans
    except (TypeError, ValueError, ArithmeticError):
        pass
    # Search small integral combinations of a Z-basis of O_K
    OKbasis = K.maximal_order().basis()
    for bound in range(1, 6):
        for coeffs in product(range(-bound, bound + 1), repeat=len(OKbasis)):
            if max(abs(c) for c in coeffs) != bound:
                continue
            w = sum((c * o for c, o in zip(coeffs, OKbasis)), K(0))
            if generates_relative_integers(K, w):
                return [K(1), w]
    raise NotImplementedError("Could not find a monogenic generator of O_K over O_F")


def find_the_unit_of(F, K):
    r"""
    A non-torsion unit of relative norm one of the quadratic extension ``K`` of ``F``.

    EXAMPLES::

        sage: from darmonpoints.fields.numfield import find_the_unit_of
        sage: F.<r> = NumberField(x^2 - 5)
        sage: K.<b> = F.extension(polygen(F)^2 - r - 7)
        sage: u = find_the_unit_of(F, K)
        sage: u.norm(F), u in F, u.multiplicative_order()
        (1, False, +Infinity)
    """
    GK = K.unit_group()
    OK = K.maximal_order()
    unit_not_in_F = None
    for uK in GK.fundamental_units():
        try:
            is_square, rootNuK = uK.norm(F).is_square(root=True)
        except TypeError:
            is_square = uK.norm(F).is_square()
            rootNuK = uK.norm(F).sqrt() if is_square else None
        if uK not in F:
            unit_not_in_F = uK
        if is_square and uK not in F:
            ans = uK / rootNuK
            unit_not_in_F = OK(ans)
            if ans not in F and ans.multiplicative_order() == Infinity and ans.norm(F) == 1:
                return OK(ans)
    # Not found so far..
    if unit_not_in_F is None:
        raise ArithmeticError(f"every fundamental unit of {K} lies in {F}")
    ans = unit_not_in_F**2 / unit_not_in_F.norm(F)
    if ans in F or ans.multiplicative_order() != Infinity or ans.norm(F) != 1:
        raise ArithmeticError(f"no non-torsion unit of relative norm one found (got {ans})")
    return OK(ans)
