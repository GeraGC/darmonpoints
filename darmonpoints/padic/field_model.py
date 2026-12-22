r"""
The p-adic field model of the J values: the convention B1, field records, and p-adic embeddings and maps of number
fields (successor of level-computations ``field_convention.py``, ``lift_free.embed_sqrt``, ``util.padic_field_maps``
and ``field_automorphisms``, ``class_fields.padic_embeddings`` and ``embed``; bit for bit).

**Convention B1** (INTERFACE_FREEZE.md §4, C1/B1). For `p` odd, `K = \QQ_p[x]/(x^2 - \delta)` with `\delta` the
least positive quadratic non-residue modulo `p`, generator ``g``. The sign of `\sqrt{D}` is the one of
``embed_order`` with ``padic_field=K``: ``our_sqrt(K(4D)) / 2`` (:func:`embed_sqrt`), with the root order of
:func:`darmonpoints.padic.roots.our_sqrt`. Then `\sqrt{4D} = c \sqrt{\delta}` with `c` mod `p` in
`[1, (p-1)/2]` for every `D` with `p` inert in `\QQ(\sqrt D)`: the sign is fixed by residues, not by the field.
``legacy`` is the field used before: the model of `\QQ(\sqrt{D_{co}})` given by the minimal polynomial of the
generator of its maximal order. Signs are recorded relative to B1 (:func:`sqrt_sign`).

Every field is built by :func:`field_from_poly` (``Qp(p, prec).extension(poly, names="g")``), so a field rebuilt
from a stored polynomial is the parent of the stored values (Sage parents are unique).

EXAMPLES::

    sage: from darmonpoints.padic import field_model as fm
    sage: K = fm.convention_field(7, 20); K
    7-adic Unramified Extension Field in g defined by x^2 - 3
    sage: fm.embed_sqrt(K, 5)
    5*g + 2*g*7 + 3*g*7^2 + 2*g*7^3 + 5*g*7^4 + 3*g*7^5 + 3*g*7^6 + g*7^7 + g*7^8 + 3*g*7^9 + 4*g*7^10 + 6*g*7^11 + 3*g*7^12 + g*7^13 + 4*g*7^14 + 5*g*7^15 + 3*g*7^16 + 4*g*7^17 + 5*g*7^18 + 3*g*7^19 + O(7^20)
    sage: fm.sqrt_sign(K, 5), [fm.sqrt_sign(fm.legacy_field(7, 24, 20), D) for D in (5, 24, 69)]
    (1, [-1, -1, 1])
"""

from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.integer_ring import Z as ZZ
from sage.rings.padics.factory import Qp
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import Q as QQ

from ..core.errors import FieldMismatchError
from .roots import our_sqrt

__all__ = [
    "CONVENTION",
    "CONVENTIONS",
    "FieldMismatchError",
    "least_nonresidue",
    "convention_field",
    "legacy_field",
    "field_from_poly",
    "field_poly",
    "sqrt_sign",
    "field_record",
    "stored_field_polys",
    "stored_field_poly",
    "check_same_field",
    "embed_sqrt",
    "field_maps",
    "automorphisms",
    "padic_embeddings",
    "embed",
]

CONVENTION = "B1"
CONVENTIONS = ("B1", "legacy")

_Qx = PolynomialRing(QQ, "x")


def least_nonresidue(p):
    r"""
    The least positive quadratic non-residue modulo the odd prime ``p`` (``ValueError`` for other ``p``).

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import least_nonresidue
        sage: [least_nonresidue(p) for p in (3, 5, 7, 11, 13, 17, 23)]
        [2, 2, 3, 2, 2, 3, 5]
        sage: least_nonresidue(2)
        Traceback (most recent call last):
        ...
        ValueError: p must be an odd prime, not 2
    """
    p = ZZ(p)
    if p == 2 or not p.is_prime():
        raise ValueError(f"p must be an odd prime, not {p}")
    return next(a for a in range(2, p) if not GF(p)(a).is_square())


def convention_field(p, precision, convention=CONVENTION, cocycle_disc=None):
    r"""
    The p-adic field of a computation under ``convention`` ("B1" or "legacy"; ``cocycle_disc`` is needed for
    "legacy" only).

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import convention_field
        sage: convention_field(5, 30).defining_polynomial(exact=True)
        x^2 - 2
        sage: convention_field(5, 30, "legacy", cocycle_disc=77).defining_polynomial(exact=True)
        x^2 - x - 19
        sage: convention_field(5, 30, "A")
        Traceback (most recent call last):
        ...
        ValueError: Unknown field convention 'A'; known: ('B1', 'legacy')
    """
    if convention == "B1":
        return field_from_poly(p, [-least_nonresidue(p), 0, 1], precision)
    if convention == "legacy":
        if cocycle_disc is None:
            raise ValueError("the legacy field depends on the cocycle discriminant")
        return legacy_field(p, cocycle_disc, precision)
    raise ValueError(f"Unknown field convention {convention!r}; known: {CONVENTIONS}")


def legacy_field(p, cocycle_disc, precision):
    r"""
    The field used before the B1 convention: the model of `\QQ(\sqrt{D})` (`D` = ``cocycle_disc``) given by the
    minimal polynomial of the generator of its maximal order.

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import legacy_field
        sage: legacy_field(7, 5, 20).defining_polynomial(exact=True)
        x^2 - x - 1
        sage: legacy_field(5, 92, 20).defining_polynomial(exact=True)
        x^2 - 23
    """
    t = PolynomialRing(QQ, names="t").gen()
    F = QQ.extension(t * t - cocycle_disc, names="beta")
    w = F.maximal_order().ring_generators()[0]
    QQp = Qp(p, precision)
    return QQp.extension(w.minpoly().change_ring(QQp), names="g")


def field_from_poly(p, poly, precision):
    r"""
    `\QQ_p[x]/(\mathrm{poly})` at ``precision`` with generator ``g`` (the construction of every J value field),
    from a polynomial over `\QQ` or its list of coefficients (constant term first).

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import field_from_poly, convention_field
        sage: field_from_poly(5, [-2, 0, 1], 20) is convention_field(5, 20)
        True
    """
    QQp = Qp(p, precision)
    return QQp.extension(_Qx(poly).change_ring(QQp), names="g")


def field_poly(K):
    r"""
    The defining polynomial of ``K`` over `\QQ_p` as a tuple of rationals (constant term first), or ``None`` if
    ``K`` has degree 1.

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import field_poly, convention_field
        sage: field_poly(convention_field(7, 10)), field_poly(Qp(7, 10))
        ((-3, 0, 1), None)
    """
    if not hasattr(K, "defining_polynomial"):
        return None
    f = K.defining_polynomial(exact=True)
    if f.degree() <= 1:  # Q_p itself (its defining polynomial is x)
        return None
    return tuple(QQ(c) for c in f.list())


def sqrt_sign(K, D):
    r"""
    The sign of `\sqrt{D}` that ``embed_order`` uses in ``K`` (``our_sqrt(K(4D)) / 2``), relative to the
    convention B1: `+1` iff ``our_sqrt(K(4D)) / our_sqrt(K(delta))`` has residue in `[1, (p-1)/2]`.
    ``ValueError`` if that quotient is not a unit of `\QQ_p` (`p` not inert in `\QQ(\sqrt D)`).

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import sqrt_sign, convention_field, legacy_field
        sage: [sqrt_sign(convention_field(7, 20), D) for D in (5, 24, 69)]
        [1, 1, 1]
        sage: [sqrt_sign(legacy_field(7, 24, 20), D) for D in (5, 24, 69)]
        [-1, -1, 1]
        sage: sqrt_sign(convention_field(7, 20), 8)
        Traceback (most recent call last):
        ...
        ValueError: sqrt(4*8) / sqrt(3) is not in Q_p (is p = 7 inert in Q(sqrt 8)?)
    """
    p = ZZ(K.prime())
    delta = least_nonresidue(p)
    c = our_sqrt(K(4 * ZZ(D))) / our_sqrt(K(delta))
    coefficients = c.polynomial().list()
    if (
        len(coefficients) > 1
        and not coefficients[1].is_zero()
        and coefficients[1].valuation() < K.precision_cap() // 2
    ):
        raise ValueError(f"sqrt(4*{D}) / sqrt({delta}) is not in Q_p (is p = {p} inert in Q(sqrt {D})?)")
    r = ZZ(coefficients[0].residue())
    if r == 0:
        raise ValueError(f"sqrt(4*{D}) / sqrt({delta}) is not a unit")
    return 1 if r <= (p - 1) // 2 else -1


def field_record(K, discriminants, convention):
    r"""
    What a J values file records about its field (plain Python types, for JSON): the defining polynomial (integer
    coefficients, constant term first), the convention ("B1", "legacy" or "given"), `\delta`, and the sign of
    `\sqrt{D}` relative to B1 for each discriminant.

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import field_record, convention_field
        sage: field_record(convention_field(5, 30), [8, 12, 53, 12], "B1")
        {'delta': 2,
         'padic_field_poly': [-2, 0, 1],
         'sqrt_convention': 'B1',
         'sqrt_signs': {8: 1, 12: 1, 53: 1}}
    """
    poly = field_poly(K)
    return {
        "padic_field_poly": None if poly is None else [int(c) if c in ZZ else str(c) for c in poly],
        "sqrt_convention": convention,
        "delta": int(least_nonresidue(K.prime())),
        "sqrt_signs": {int(D): int(sqrt_sign(K, D)) for D in sorted({int(D) for D in discriminants})},
    }


# FIELDS OF STORED VALUES (J values and Hecke files of level-computations)

_VALUE_KEYS = ("Jeven", "Jodd", "J0")


def _values(obj):
    r"""
    The stored p-adic values in a J values or Hecke file dict, or in a dict of evaluation dicts.
    """
    if not isinstance(obj, dict):
        return
    for key, entry in obj.items():
        if key == "generic_data" or not isinstance(entry, dict):
            continue
        if any(k in entry for k in _VALUE_KEYS):
            for k in _VALUE_KEYS:
                if entry.get(k) is not None:
                    yield entry[k]
        else:
            yield from _values(entry)


def stored_field_polys(obj):
    r"""
    The set of field polynomials (:func:`field_poly`) of the values stored in ``obj`` (a J values file dict:
    entries with keys ``Jeven``, ``Jodd``, ``J0``, possibly nested); ``None`` stands for degree 1.

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import stored_field_polys, convention_field
        sage: K = convention_field(5, 20)
        sage: stored_field_polys({"generic_data": {}, 0: {"Jeven": K(2), "Jodd": K(3), "J0": K(7)}})
        {(-2, 0, 1)}
    """
    return {field_poly(x.parent()) for x in _values(obj)}


def stored_field_poly(obj):
    r"""
    The single field polynomial of the values in ``obj``; ``ValueError`` if they live in different fields,
    ``None`` if ``obj`` holds no values.

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import stored_field_poly, field_from_poly
        sage: KA, KB = field_from_poly(5, [-2, 0, 1], 20), field_from_poly(5, [-3, 0, 1], 20)
        sage: stored_field_poly({0: {"Jeven": KA(1)}}), stored_field_poly({"generic_data": {}})
        ((-2, 0, 1), None)
        sage: stored_field_poly({0: {"Jeven": KA(1)}, 1: {"Jeven": KB(1)}})
        Traceback (most recent call last):
        ...
        ValueError: values stored in different p-adic fields: ['(-2, 0, 1)', '(-3, 0, 1)']
    """
    polys = stored_field_polys(obj)
    if len(polys) > 1:
        raise ValueError(f"values stored in different p-adic fields: {sorted(map(str, polys))}")
    return next(iter(polys)) if polys else None


def check_same_field(existing, new, where=""):
    r"""
    Raise :class:`~darmonpoints.core.errors.FieldMismatchError` if the values of ``new`` do not live in the
    field of the values of ``existing`` (dicts as in :func:`stored_field_polys`; nothing to check if either holds
    no values). Fields that differ only in their precision cap are the same field.

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import check_same_field, field_from_poly
        sage: KA, KB = field_from_poly(5, [-2, 0, 1], 20), field_from_poly(5, [-3, 0, 1], 20)
        sage: check_same_field({0: {"J0": KA(1)}}, {1: {"J0": field_from_poly(5, [-2, 0, 1], 40)(1)}})
        sage: check_same_field({0: {"J0": KA(1)}}, {1: {"J0": KB(1)}}, "test")
        Traceback (most recent call last):
        ...
        FieldMismatchError: test: new values in the field(s) ['(-3, 0, 1)'], stored values in ['(-2, 0, 1)']. ...
    """
    old_polys, new_polys = stored_field_polys(existing), stored_field_polys(new)
    if old_polys and new_polys and old_polys != new_polys:
        raise FieldMismatchError(
            f"{where}: new values in the field(s) {sorted(map(str, new_polys))}, stored values in "
            f"{sorted(map(str, old_polys))}. Values of different p-adic fields (field conventions) must not be "
            f"mixed; compute with the stored field (padic_field=...) or in a new session."
        )


# EMBEDDINGS AND MAPS


def embed_sqrt(K, D):
    r"""
    `\sqrt{D}` in ``K`` as ``embed_order`` chooses it when ``padic_field=K`` is given: ``our_sqrt(K(4D)) / 2``.

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import embed_sqrt, convention_field
        sage: K = convention_field(5, 10)
        sage: s = embed_sqrt(K, 53); s^2 == K(53)
        True
        sage: s
        3*g + g*5 + g*5^2 + 4*g*5^3 + 3*g*5^4 + 2*g*5^5 + 3*g*5^7 + g*5^8 + 3*g*5^9 + O(5^10)
    """
    return our_sqrt(K(4 * ZZ(D))) / 2


def field_maps(K_from, K_to):
    r"""
    The embeddings of the unramified p-adic field ``K_from`` into ``K_to`` (e.g. two presentations of
    `\QQ_{p^2}`), as functions on elements: they send the generator of ``K_from`` to the roots of its modulus in
    ``K_to`` (in Sage's order). If ``K_from is K_to``, only the identity (successor of lc ``padic_field_maps``).

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import field_maps, field_from_poly
        sage: KA, KB = field_from_poly(5, [-2, 0, 1], 20), field_from_poly(5, [-3, 0, 1], 20)
        sage: maps = field_maps(KA, KB); len(maps)
        2
        sage: all(f(KA.gen())^2 == KB(2) for f in maps)
        True
        sage: len(field_maps(KA, KA))
        1
    """
    if K_from is K_to:
        return [lambda a: a]
    R = PolynomialRing(K_to, "x")
    roots = [r for r, _ in R(K_from.modulus()).roots()]
    return [lambda a, r=r: a.polynomial()(r) for r in roots]


def automorphisms(K):
    r"""
    The automorphisms of the unramified p-adic field ``K`` (for `\QQ_{p^2}`: the identity and the Frobenius),
    identity first, as functions on elements (successor of lc ``field_automorphisms``).

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import automorphisms, convention_field
        sage: K = convention_field(7, 10)
        sage: [s(K.gen()) == K.gen() for s in automorphisms(K)]
        [True, False]
        sage: automorphisms(K)[1](K.gen()) == -K.gen()
        True
    """
    R = PolynomialRing(K, "x")
    roots = sorted(
        (r for r, _ in R(K.modulus()).roots()),
        key=lambda r: (r - K.gen()).valuation(),
        reverse=True,
    )
    return [lambda a, r=r: a.polynomial()(r) for r in roots]


def padic_embeddings(L, K):
    r"""
    The roots in the p-adic field ``K`` of the defining polynomial of the number field ``L`` (each gives an
    embedding `L \to K`), sorted by their printed form for reproducibility (successor of lc
    ``class_fields.padic_embeddings``).

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import padic_embeddings, embed, convention_field
        sage: L.<w> = NumberField(x^2 - 53)
        sage: K = convention_field(5, 10)
        sage: roots = padic_embeddings(L, K); len(roots)
        2
        sage: embed(w + 1, roots[0])^2 == embed((w + 1)^2, roots[0])
        True
    """
    return sorted(PolynomialRing(K, "t")(L.defining_polynomial()).roots(multiplicities=False), key=str)


def embed(alpha, root):
    r"""
    The image of ``alpha`` (an element of a number field `L`) under the p-adic embedding sending ``L.gen()`` to
    ``root`` (successor of lc ``class_fields.embed``).

    EXAMPLES::

        sage: from darmonpoints.padic.field_model import embed
        sage: L.<w> = NumberField(x^2 + 1)
        sage: K = Qp(5, 6); i = K(-1).sqrt()
        sage: embed(3 + 2*w, i) == 3 + 2*i
        True
    """
    return alpha.polynomial()(root)
