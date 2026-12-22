r"""
Narrow Hilbert and ring class fields of quadratic orders, their composita and Artin maps, and the conjectural field of
definition of Darmon-Vonk values.

This is the single construction of the conjectural field: the compositum of the narrow ring class fields of the orders
of discriminants `D_1, D_2` (the narrow Hilbert class fields if both are fundamental). The older construction with ray
class fields modulo the conductor (``darmonvonk.construct_conjectural_field``) gives a field containing it.

Conventions
-----------
- ``D`` is a discriminant `d_K f^2`, or a squarefree radicand (then `f = 1`), see :func:`discriminant_conductor`.
- A narrow class is given by a primitive form ``[a, b, c]`` of discriminant ``D``, sent to the ideal
  `\langle a, (-b + y)/2\rangle` when `a > 0` and to `y\langle |a|, (-b+y)/2\rangle` when `a < 0` (Rickards' thesis,
  Section 4.5). The Artin element depends on the embedding `K \to H` (the image of `y`); the inverse convention is
  obtained from the other one, so callers testing a reciprocity law try both `g` and `g^{-1}`.

EXAMPLES::

    sage: from darmonpoints.fields.class_fields import conjectural_field
    sage: conjectural_field(5, 8).defining_polynomial()
    x^4 - 6*x^2 + 4
"""

from cypari2 import PariError
from sage.arith.misc import fundamental_discriminant, primes
from sage.libs.pari import pari
from sage.misc.sage_eval import sage_eval
from sage.misc.verbose import verbose
from sage.rings.finite_rings.integer_mod_ring import Zmod
from sage.rings.integer_ring import ZZ
from sage.rings.number_field.number_field import NumberField, QuadraticField
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ

__all__ = [
    "discriminant_conductor",
    "ray_class_field_polynomial",
    "narrow_hcf_poly",
    "narrow_ring_class_group",
    "narrow_ring_class_number",
    "narrow_ring_class_poly",
    "NarrowHCF",
    "Compositum",
    "narrow_class_group_is_cyclic",
    "conjectural_field_poly",
    "conjectural_field",
    "conjectural_field_pari",
    "trivial_subfield_poly",
    "big_field",
]


def _ring():
    return PolynomialRing(QQ, "x")


def _sage_poly(f):
    """A PARI polynomial (or anything whose string is one in ``x``) as an element of ``QQ['x']``."""
    R = _ring()
    return R(sage_eval(str(f), locals={"x": R.gen()}))


def discriminant_conductor(D):
    r"""
    The fundamental discriminant `d_K` of `K = \QQ(\sqrt{D})` and the conductor `f` of the order ``D`` stands for.

    If `D = d_K f^2` is the discriminant of an order it stands for that order; otherwise (a squarefree radicand like
    3) for the maximal order, `f = 1`.

    EXAMPLES::

        sage: from darmonpoints.fields.class_fields import discriminant_conductor
        sage: [discriminant_conductor(D) for D in [12, 3, 5, 8, 2, 27]]
        [(12, 1), (12, 1), (5, 1), (8, 1), (8, 1), (12, 1)]
        sage: [discriminant_conductor(D) for D in [48, 588, 20, 392, -12]]
        [(12, 2), (12, 7), (5, 2), (8, 7), (-3, 2)]
    """
    D = ZZ(D)
    dK = ZZ(fundamental_discriminant(D))
    f2 = D / dK
    if f2 in ZZ and ZZ(f2).is_square():
        return dK, ZZ(f2).sqrt()
    return dK, ZZ(1)


def ray_class_field_polynomial(K, conductor=1):
    r"""
    An absolute defining polynomial (``polredabs``-reduced) of the ray class field of the absolute number field ``K``
    of modulus ``conductor`` times all the real places of ``K``.

    EXAMPLES::

        sage: from darmonpoints.fields.class_fields import ray_class_field_polynomial
        sage: ray_class_field_polynomial(QuadraticField(-23)).degree()
        6
        sage: ray_class_field_polynomial(QuadraticField(3)).degree()
        4
    """
    f = K.defining_polynomial()
    bnf = _bnfinit(pari(f.change_ring(QQ)).subst(f.variable_name(), "y"), 1)
    r1 = K.signature()[0]
    bnr = pari.bnrinit(bnf, [pari(ZZ(conductor)), [1] * r1])
    pol = pari.polredabs(pari.bnrclassfield(bnr, 0, 2))
    return _ring()([QQ(c) for c in pol.Vecrev()])


def _arch(dK):
    """The modulus at infinity: both real places of a real quadratic field, none of an imaginary one."""
    return [1, 1] if dK > 0 else []


def _require_fundamental(D):
    """``ValueError`` if ``D`` is a non-fundamental discriminant (the narrow Hilbert class field tools are those of
    the maximal order)."""
    dK, f = discriminant_conductor(D)
    if f != 1:
        raise ValueError(f"{D} = {dK} * {f}^2 is the discriminant of a non-maximal order; its class field is the "
                         f"narrow ring class field (narrow_ring_class_poly), not the narrow Hilbert class field of "
                         f"Q(sqrt {dK})")


def _bnfinit(pol, flag=0, attempts=3):
    """``pari.bnfinit``, retried on PARI's "bug in Buchmann's algorithm" error.

    It happens for rare states of PARI's random generator (seen for Q(sqrt 77) in PARI 2.17 in the middle of a
    session); a new attempt draws new random numbers. The fields computed do not depend on them."""
    for attempt in range(attempts):
        try:
            return pari.bnfinit(pol, flag)
        except PariError as e:
            if "Buchmann" not in str(e) or attempt == attempts - 1:
                raise
            verbose(f"retrying bnfinit({pol}) after: {e}")


def _narrow_bnr(D):
    """PARI ``bnrinit`` (with generators) of the narrow class group of Q(sqrt D), D the radicand or discriminant."""
    bnf = _bnfinit(pari(f"y^2 - ({ZZ(D)})"))
    return pari.bnrinit(bnf, [1, _arch(ZZ(D))])


def narrow_hcf_poly(D):
    r"""
    ``polredabs`` defining polynomial over `\QQ` of the narrow Hilbert class field of `\QQ(\sqrt{D})` (``ValueError``
    for a non-fundamental discriminant, see :func:`narrow_ring_class_poly`).

    EXAMPLES::

        sage: from darmonpoints.fields.class_fields import narrow_hcf_poly
        sage: narrow_hcf_poly(12) == narrow_hcf_poly(3)
        True
        sage: narrow_hcf_poly(12).degree()
        4
    """
    _require_fundamental(D)
    return _sage_poly(pari.polredabs(pari.bnrclassfield(_narrow_bnr(D), None, 2)))


def narrow_ring_class_group(D):
    r"""
    ``(bnr, H)`` for the narrow ring class field of the order of discriminant `D = d_K f^2`: ``bnr`` the ray class
    group of `K` modulo `f\infty_1\infty_2`, and ``H`` (HNF) the subgroup generated by the classes of the ideals
    `(a)`, `a` an integer prime to `f`, so that the index of ``H`` is the narrow class number of the order.

    EXAMPLES::

        sage: from darmonpoints.fields.class_fields import narrow_ring_class_group
        sage: narrow_ring_class_group(588)[1].matdet()
        4
    """
    dK, f = discriminant_conductor(D)
    bnr = pari.bnrinit(_bnfinit(pari(f"y^2 - ({dK})"), 1), [f, _arch(dK)], 1)
    cyc = bnr[4][1]  # bnr.cyc
    cols = [pari.bnrisprincipal(bnr, ZZ(a.lift()), 0) for a in Zmod(f).unit_gens()] if f > 2 else []
    relations = pari.matdiagonal(cyc)
    return bnr, pari.mathnf(pari.matconcat([pari.matconcat(cols), relations]) if cols else relations)


def narrow_ring_class_number(D):
    r"""
    Narrow class number of the order of discriminant ``D``.

    EXAMPLES::

        sage: from darmonpoints.fields.class_fields import narrow_ring_class_number
        sage: [narrow_ring_class_number(D) for D in [5, 12, 588]]
        [1, 2, 4]
    """
    H = narrow_ring_class_group(D)[1]
    # matdet of the 0 x 0 matrix (trivial ray class group) is 1
    return ZZ(pari.matdet(H))


def narrow_ring_class_poly(D):
    r"""
    ``polredabs`` defining polynomial over `\QQ` of the narrow ring class field of the order of discriminant ``D``.

    EXAMPLES::

        sage: from darmonpoints.fields.class_fields import narrow_ring_class_poly
        sage: narrow_ring_class_poly(588).degree()
        8
    """
    bnr, H = narrow_ring_class_group(D)
    return _sage_poly(pari.polredabs(pari.bnrclassfield(bnr, H, 2)))


def _sqrt_mod(D, ell):
    return [ZZ(r) for r in range(ell) if (r * r - D) % ell == 0]


class NarrowHCF:
    r"""
    The narrow Hilbert class field ``H`` of `K = \QQ(\sqrt{D})`, with its Artin map on forms.

    Attributes: ``D``, ``H`` (absolute number field), ``sqrtD`` (the image of `\sqrt D` in ``H`` used for the Artin
    map), ``automorphisms`` (identity first), ``h`` (narrow class number).

    EXAMPLES::

        sage: from darmonpoints.fields.class_fields import NarrowHCF
        sage: F = NarrowHCF(12)
        sage: F.h, F.H.degree(), F.is_automorphism_class()
        (2, 4, True)
        sage: F.sqrtD^2
        12
        sage: F.artin([1, 2, -2]) == F.automorphisms[0]
        True
        sage: F.artin([-1, 2, 2]) == F.automorphisms[0]
        False
    """

    def __init__(self, D):
        _require_fundamental(D)  # forms of a non-fundamental D are not classes of Q(sqrt D)
        self.D = ZZ(D)
        self.H = NumberField(narrow_hcf_poly(D), "h")
        self.automorphisms = sorted(self.H.automorphisms(), key=lambda s: s(self.H.gen()) != self.H.gen())
        roots = sorted(PolynomialRing(self.H, "t")([-self.D, 0, 1]).roots(multiplicities=False), key=str)
        self.sqrtD = roots[0]
        self.bnf = _bnfinit(pari(f"y^2 - {self.D}"))
        self.bnr = pari.bnrinit(self.bnf, [1, [1, 1]], 1)
        self.h = ZZ(self.bnr[4][0])  # bnr.clgp.no

    def _class_vector(self, ideal):
        return tuple(ZZ(c) for c in pari.bnrisprincipal(self.bnr, ideal, 0))

    def form_class(self, form):
        """Narrow class (discrete logarithm in the PARI narrow class group) of the form ``[a, b, c]``."""
        a, b, _ = (ZZ(v) for v in form)
        ideal = pari.idealhnf(self.bnf, abs(a), pari(f"(-({b}) + y)/2"))
        if a < 0:
            ideal = pari.idealmul(self.bnf, ideal, pari("y"))
        return self._class_vector(ideal)

    def is_automorphism_class(self):
        """Whether ``H`` has the expected number ``2h`` of automorphisms."""
        return len(self.automorphisms) == 2 * self.h

    def artin(self, form, max_prime=2000):
        """The automorphism of ``H`` that is the Artin symbol of the narrow class of ``form`` (relative to
        ``sqrtD``)."""
        target = self.form_class(form)
        disc = ZZ(self.H.defining_polynomial().discriminant())
        for ell in primes(3, max_prime):
            if self.D.kronecker(ell) != 1 or disc % ell == 0:
                continue
            for pr in pari.idealprimedec(self.bnf, ell):
                if self._class_vector(pr) != target:
                    continue
                # pr = (ell, y - r) for the root r of y^2 - D mod ell with y - r in pr
                r = next(r for r in _sqrt_mod(self.D, ell) if pari.idealval(self.bnf, pari(f"y - {r}"), pr) > 0)
                return self._frobenius(ell, r)
        raise ValueError(f"no split prime up to {max_prime} in the class of {form}")

    def _frobenius(self, ell, r):
        """Frobenius in Aut(H) of a prime of ``H`` above the prime ``(ell, y - r)`` of ``K``."""
        z = self.H.gen()
        for P in self.H.primes_above(ell):
            if (self.sqrtD - r) not in P:
                continue
            for s in self.automorphisms:
                if s(z) - z**ell in P:
                    return s
        raise ValueError(f"no Frobenius found above ({ell}, y - {r})")


class Compositum:
    r"""
    `L = H_1 H_2` for the narrow Hilbert class fields of `\QQ(\sqrt{D_1})` and `\QQ(\sqrt{D_2})`, with the embeddings
    `H_i \to L`, the automorphisms of ``L`` (identity first) and their restrictions to `H_1`, `H_2`.

    EXAMPLES::

        sage: from darmonpoints.fields.class_fields import Compositum
        sage: C = Compositum(5, 8)
        sage: C.L.degree(), C.disjoint, C.lift(0, 0)
        (4, True, [0])
        sage: [u.norm() for u in C.quadratic_units()]
        [1, 1]
    """

    def __init__(self, D1, D2):
        self.fields = [NarrowHCF(D1), NarrowHCF(D2)]
        f1, f2 = (F.H.defining_polynomial() for F in self.fields)
        composita = pari.polcompositum(f1, f2)
        self.L = NumberField(_sage_poly(pari.polredabs(composita[0])), "z")
        self.embeddings = [F.H.embeddings(self.L)[0] for F in self.fields]
        z = self.L.gen()
        self.automorphisms = sorted(self.L.automorphisms(), key=lambda s: s(z) != z)
        self.restrictions = [[self._restrict(s, k) for k in range(2)] for s in self.automorphisms]

    def quadratic_units(self):
        r"""The fundamental units of `\QQ(\sqrt{D_1})`, `\QQ(\sqrt{D_2})` as elements of ``L``."""
        units = []
        for F, e in zip(self.fields, self.embeddings):
            u = QuadraticField(F.D, "y").units()[0]
            a, b = u.list()
            units.append(e(a + b * F.sqrtD))
        return units

    @property
    def disjoint(self):
        """Whether `H_1` and `H_2` are linearly disjoint."""
        return self.L.degree() == self.fields[0].H.degree() * self.fields[1].H.degree()

    def _restrict(self, s, k):
        """Index in ``fields[k].automorphisms`` of the restriction of ``s`` to `H_k`."""
        F, e = self.fields[k], self.embeddings[k]
        image = s(e(F.H.gen()))
        return next(n for n, t in enumerate(F.automorphisms) if e(t(F.H.gen())) == image)

    def lift(self, t1, t2):
        """Indices of the automorphisms of ``L`` restricting to ``fields[0].automorphisms[t1]`` and
        ``fields[1].automorphisms[t2]`` (``None``: no condition on that side)."""
        return [n for n, (r1, r2) in enumerate(self.restrictions)
                if (t1 is None or r1 == t1) and (t2 is None or r2 == t2)]

    def automorphism_index(self, F_index, s):
        """Index of the automorphism ``s`` of `H_i` (``i = F_index``) in ``fields[i].automorphisms``."""
        F = self.fields[F_index]
        return next(n for n, t in enumerate(F.automorphisms) if t(F.H.gen()) == s(F.H.gen()))


def narrow_class_group_is_cyclic(D):
    r"""
    Whether the narrow class group of `\QQ(\sqrt{D})` is cyclic.

    EXAMPLES::

        sage: from darmonpoints.fields.class_fields import narrow_class_group_is_cyclic
        sage: narrow_class_group_is_cyclic(5), narrow_class_group_is_cyclic(140)
        (True, False)
    """
    return len(_narrow_bnr(D)[4][1]) <= 1  # bnr.cyc


def conjectural_field_poly(D1, D2):
    r"""
    Defining polynomial of the compositum of the narrow ring class fields of the orders of discriminants ``D1``,
    ``D2`` (the narrow Hilbert class fields when both are fundamental).

    When both discriminants are fundamental and both narrow class groups are cyclic, the polynomial is the first factor
    of ``polcompositum`` of the two absolute class field polynomials, *not* reduced (stored results use it). Otherwise
    it is ``polredabs``-reduced, so it does not depend on the run.

    EXAMPLES::

        sage: from darmonpoints.fields.class_fields import conjectural_field_poly
        sage: conjectural_field_poly(5, 8)
        x^4 - 26*x^2 + 9
        sage: conjectural_field_poly(5, 140).degree(), conjectural_field_poly(92, 588).degree()
        (8, 16)
    """
    if discriminant_conductor(D1)[1] != 1 or discriminant_conductor(D2)[1] != 1:
        compositum = pari.polcompositum(narrow_ring_class_poly(D1), narrow_ring_class_poly(D2))[0]
        return _sage_poly(pari.polredabs(compositum))
    if narrow_class_group_is_cyclic(D1) and narrow_class_group_is_cyclic(D2):
        polys = []
        for D in (D1, D2):
            bnr = _narrow_bnr(D)
            polys.append(pari.rnfequation(bnr, pari.bnrclassfield(bnr)[0]))
        return _sage_poly(pari.polcompositum(*polys)[0])
    compositum = pari.polcompositum(narrow_hcf_poly(D1), narrow_hcf_poly(D2))[0]
    return _sage_poly(pari.polredabs(compositum))


def conjectural_field_pari(D1, D2):
    r"""
    ``NumberField`` of :func:`conjectural_field_poly` (generator ``z``), the field production computations use.

    EXAMPLES::

        sage: from darmonpoints.fields.class_fields import conjectural_field_pari
        sage: conjectural_field_pari(5, 8).defining_polynomial()
        x^4 - 26*x^2 + 9
    """
    return NumberField(conjectural_field_poly(D1, D2), names="z")


def trivial_subfield_poly(D1, D2):
    r"""
    Defining polynomial of `\QQ(\sqrt{D_1}, \sqrt{D_2})`.

    EXAMPLES::

        sage: from darmonpoints.fields.class_fields import trivial_subfield_poly
        sage: trivial_subfield_poly(5, 8)
        x^4 - 26*x^2 + 9
    """
    return _sage_poly(pari.polcompositum(pari(f"x^2 - ({ZZ(D1)})"), pari(f"x^2 - ({ZZ(D2)})"))[0])


def _ray_class_compositum(D1, D2, c1, c2, base):
    """The compositum of the ray class fields (the construction over a general base field, where no narrow ring class
    field construction exists), with the quadratic fields ``F1``, ``F2``."""
    R = PolynomialRing(QQ, "x")
    x = R.gen()
    F1 = base.extension(x**2 - D1, names="aaa") if base != QQ else QuadraticField(D1, names="aaa")
    F2 = base.extension(x**2 - D2, names="bbb") if base != QQ else QuadraticField(D2, names="aaa")
    F1 = F1.absolute_field(names="aaa")
    F2 = F2.absolute_field(names="bbb")
    H1 = NumberField(ray_class_field_polynomial(F1, c1), names="a")
    H2 = NumberField(ray_class_field_polynomial(F2, c2), names="b")
    M = NumberField(_sage_poly(pari.polredabs(H1.composite_fields(H2)[0].polynomial())), names="z")
    return M, F1, F2


def _order_discriminant(D, extra_conductor):
    """The discriminant of the order of conductor ``f * extra_conductor``, ``(d_K, f)`` that of ``D``. (``D`` times
    the square of ``extra_conductor`` is not a discriminant for a radicand ``D``.)"""
    if ZZ(extra_conductor) == 1:
        return ZZ(D)
    dK, f = discriminant_conductor(D)
    return dK * (f * ZZ(extra_conductor)) ** 2


def conjectural_field(D1, D2, magma=None, return_units=False, *, extra_conductor_1=1, extra_conductor_2=1, base=None):
    r"""
    The conjectural field of definition of the values for the pair ``(D1, D2)``, with generator ``z`` and defining
    polynomial ``polredabs`` of :func:`conjectural_field_poly`.

    INPUT:

    - ``D1``, ``D2`` -- discriminants (or radicands); elements of a number field ``base`` for the relative case, where
      the compositum of the ray class fields modulo the extra conductors is returned.
    - ``magma`` -- ignored (kept so that the old signature ``(D1, D2, magma, return_units)`` still works).
    - ``return_units`` -- a ``bool``: also return the images of the fundamental units of the two quadratic fields.
    - ``extra_conductor_1``, ``extra_conductor_2`` -- multiply the conductors (keyword only, as ``base``).

    The fourth positional argument of ``darmonvonk.construct_conjectural_field`` was ``extra_conductor_1``; here it
    is ``return_units``, and anything but a ``bool`` there raises ``TypeError``.

    EXAMPLES::

        sage: from darmonpoints.fields.class_fields import conjectural_field
        sage: M, units = conjectural_field(5, 12, None, return_units=True)
        sage: M.degree(), len(units), all(u.is_unit() and u.parent() is M for u in units)
        (8, 2, True)
        sage: conjectural_field(5, 12, extra_conductor_2=7) == conjectural_field(5, 588)
        True
        sage: conjectural_field(5, 12, None, 7)
        Traceback (most recent call last):
        ...
        TypeError: return_units must be a bool, not 7 (the conductors are keyword arguments)
    """
    if not isinstance(return_units, bool):
        raise TypeError(f"return_units must be a bool, not {return_units!r} (the conductors are keyword arguments)")
    if base is None:
        try:
            QQ(D1), QQ(D2)
            base = QQ
        except TypeError:
            base = D1.parent()
    if base != QQ:
        M, F1, F2 = _ray_class_compositum(D1, D2, extra_conductor_1, extra_conductor_2, base)
    else:
        orders = [_order_discriminant(D1, extra_conductor_1), _order_discriminant(D2, extra_conductor_2)]
        M = NumberField(_sage_poly(pari.polredabs(conjectural_field_poly(*orders))), names="z")
        if return_units:
            F1 = QuadraticField(D1, names="aaa").absolute_field(names="aaa")
            F2 = QuadraticField(D2, names="aaa").absolute_field(names="bbb")
    if not return_units:
        return M
    phi1, phi2 = F1.embeddings(M)[0], F2.embeddings(M)[0]
    return M, list(set([phi1(o) for o in F1.units()] + [phi2(o) for o in F2.units()]))


def big_field(Dlist, magma=None, base=None, ringclassfield=True):
    r"""
    The compositum of the narrow Hilbert class fields of the `\QQ(\sqrt{D})`, `D` in ``Dlist`` (of the quadratic
    fields themselves if ``ringclassfield`` is false). ``magma`` is ignored.

    EXAMPLES::

        sage: from darmonpoints.fields.class_fields import big_field
        sage: big_field([5, 12], ringclassfield=False).degree(), big_field([5, 12]).degree()
        (4, 8)
    """
    if base is None:
        base = QQ
    x = PolynomialRing(QQ, "x").gen()
    Hlist = []
    for D in Dlist:
        F1 = base.extension(x**2 - D, names="a") if base != QQ else QuadraticField(D)
        F1 = F1.absolute_field(names="a")
        Hlist.append(NumberField(ray_class_field_polynomial(F1, 1), names="a") if ringclassfield else F1)
    H = Hlist[0]
    for H2 in Hlist[1:]:
        H = NumberField(_sage_poly(pari.polredabs(H.composite_fields(H2)[0].polynomial())), names="z")
    return H
