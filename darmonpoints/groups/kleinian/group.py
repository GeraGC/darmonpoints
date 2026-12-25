r"""
The group class :class:`KleinianGroup` (WP 2b): successor of ``ArithGroup_nf_kleinian`` (arithgroup.py:2846-3300, the
PARI branch; the Magma branch is discarded) and of the Kleinian side of ``ArithGroup_nf_generic``.

It is the group of units (or norm one elements, modulo the centre when the grouptype is projective) of an order in a
quaternion algebra over a number field with one complex place, with the presentation and word problem of the
normalized basis (Page's algorithm, :mod:`.basis`). A plain class that satisfies the parent protocol of
``groups/README.md`` by itself (``F``, ``base_field()``, ``B``, ``_grouptype``, ``level``, ``Ugens``, ``gens()``,
``gen(i)``, ``get_word_rep``, ``get_relation_words``, ``_is_in_order``); its elements are
:class:`darmonpoints.groups.element.GroupElement`. It derives from :class:`~darmonpoints.groups.base.NFArithGroup` (WP
2a4), which supplies the members that are not Kleinian-specific (``base_field``, ``one``, ``gen``, ``ngens``,
``relation_lattice``, ``_quaternion_to_list``, ``_is_in_order``, the order data, and the arithmetic ``element_of_norm``,
``non_positive_unit``, ``compute_quadratic_embedding``, ``embed_order``). The arithmetic needs the qalg algebra and
order: they are set by :meth:`KleinianGroup.from_order`; a group built from an explicit ``basis`` has no qalg data, and
the members that need it (``compute_quadratic_embedding``, ``embed_order``, ``element_of_prime_norm`` and the search
of ``element_of_norm``) raise ``NotImplementedError``; ``non_positive_unit`` and the shortcut of ``element_of_norm`` work.

The word problem is the old one (``get_word_rep``: Sage quaternions over ``RealField``, the *first* improving face,
``eps = 2^(-prec/2)``, the check ``> 5.0``), not ``reduce_element``. ``magma=`` other than ``None`` is refused.

EXAMPLES:

`PSL_2(\ZZ[i])`: the matrix algebra over `\QQ(i)` with its standard maximal order::

    sage: from darmonpoints.groups.kleinian.group import KleinianGroup
    sage: F.<w> = NumberField(x^2 + 1)
    sage: B = QuaternionAlgebra(F, 1, 1)
    sage: i, j, k = B.gens()
    sage: basis = [w^e * o for o in [(1 + i)/2, (j + k)/2, (j - k)/2, (1 - i)/2] for e in range(2)]
    sage: G = KleinianGroup(B, basis, level=F.ideal(1), seed=1, timeout=600)
    sage: from darmonpoints.groups.element import GroupElement
    sage: q = G.Ugens[0] * G.Ugens[1]
    sage: w = G.get_word_rep(q)
    sage: len(G.gens()), GroupElement(G, word_rep=w) == GroupElement(G, quaternion_rep=q)   # equal up to the centre
    (4, True)
    sage: G.gen(0) * G.gen(1) == G.gen(1) * G.gen(0)
    False
"""

from sage.matrix.constructor import matrix
from sage.matrix.matrix_space import MatrixSpace
from sage.algebras.quatalg.quaternion_algebra import QuaternionAlgebra
from sage.rings.complex_mpfr import ComplexField
from sage.rings.infinity import Infinity
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ
from sage.rings.real_mpfr import RealField
from sage.matrix.constructor import Matrix

from ...core.errors import Timeout
from ...qalg.algebra import QuaternionAlgebra as _QalgAlgebra
from ...qalg.orders import Order
from ..base import NFArithGroup
from ..element import GroupElement
from ..relations import simplify_presentation
from ..words import multiply_out, syllables_to_tietze
from .basis import normalized_basis, presentation
from .geometry.upper import act_h3, jtop
from .order import order_data

__all__ = ["KleinianGroup"]


class _QalgView:
    r"""
    The three methods that :func:`~.order.order_data` asks of ``QA`` (the old duck type: ``maximal_order_matrix``,
    ``order_basis``, ``is_in_order``), on a :class:`~darmonpoints.qalg.algebra.QuaternionAlgebra`: the maximal order is
    the one whose basis is PARI's (the coordinates of ``to_basis`` are those of the old ``QA``).

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.group import _QalgView
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: F.<w> = NumberField(x^2 - x + 2)
        sage: V = _QalgView(QuaternionAlgebra(F, -1 - 4*w, -33 + 12*w)); V.maximal_order_matrix().is_one()
        True
    """

    def __init__(self, QA):
        self.QA = QA

    def maximal_order_matrix(self):
        return matrix(ZZ, self.QA.dim, self.QA.dim, 1)

    def order_basis(self, M):
        return [self.QA.from_basis(c) for c in M.columns()]

    def is_in_order(self, M, x):
        v = M.solve_right(self.QA.to_basis(x))
        return all(c in ZZ for c in v)


class KleinianGroup(NFArithGroup):
    r"""
    The arithmetic Kleinian group of an order.

    INPUT:

    - ``B`` -- the quaternion algebra (over a field with exactly one complex place, ramified at the real places)
    - ``basis`` -- a `\ZZ`-basis of the order (elements of ``B``)
    - ``contains`` -- membership test of the order (default: the test of the group itself, from ``basis``)
    - ``level`` -- an ideal of the base field (default: the unit ideal); decides, for `B = M_2(F)`, whether the order
      is maximal (:func:`~.order.order_data`)
    - ``QA``, ``O_mat`` -- the algebra with PARI data and the matrix of the order in PARI's maximal order basis
      (division algebras; ``None`` for `M_2(F)`). ``QA`` is a :class:`~darmonpoints.qalg.algebra.QuaternionAlgebra` or
      anything with ``maximal_order_matrix()``, ``order_basis(M)`` and ``is_in_order(M, x)`` (the old algebra); only a
      qalg algebra becomes ``self.QA`` (and, with ``O_mat``, ``self._order``), so that the arithmetic of the base class
      works; the old kind stays in ``self._QA`` and is used for the geometry only
    - ``center`` -- the point (3 or 4 rational coordinates) of the ball model used (default `(1/3, -1/2, 17/5, 0)`)
    - ``grouptype`` -- ``"SL2"``, ``"PSL2"``, ``"GL2"`` or ``"PGL2"``
    - ``precision`` -- digits of the fundamental domain computation (old ``kleinian_prec``, 60)
    - ``periodenum`` -- period of the enumeration (100)
    - ``seed`` -- seed of the enumeration (``None``: from Sage's random state)
    - ``timeout`` -- seconds (0: none); :class:`~darmonpoints.core.errors.Timeout` with the message
      ``Timed out (<timeout> sec) in NormalizedBasis``
    - ``magma`` -- must be ``None`` (``ValueError`` otherwise)
    - ``log`` -- an optional :class:`~darmonpoints.core.logging.Log` (silent by default)
    - ``simplify_method`` -- ``"gap"`` (default: the words of the old group) or ``"tietze"`` (own Tietze simplification of
      :func:`~darmonpoints.groups.relations.simplify_presentation`, no GAP; another presentation)

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.group import KleinianGroup
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, 1, 1)
        sage: KleinianGroup(B, [], magma=1)
        Traceback (most recent call last):
        ...
        ValueError: Magma is not supported: pass magma=None
        sage: KleinianGroup(B, [], grouptype="PSU2")
        Traceback (most recent call last):
        ...
        ValueError: grouptype must be one of SL2, PSL2, GL2, PGL2
    """

    def __init__(
        self,
        B,
        basis,
        contains=None,
        level=None,
        QA=None,
        O_mat=None,
        center=None,
        grouptype="PSL2",
        precision=60,
        periodenum=100,
        seed=None,
        timeout=0,
        magma=None,
        log=None,
        simplify_method="gap",
    ):
        if magma is not None:
            raise ValueError("Magma is not supported: pass magma=None")
        if grouptype not in ["SL2", "PSL2", "GL2", "PGL2"]:
            raise ValueError("grouptype must be one of SL2, PSL2, GL2, PGL2")
        super().__init__()
        self.algorithm = "aurel"  # (as _init_nf, which is not called: it would change the errors of a bad input)
        self._grouptype = grouptype
        self.B = B
        self.F = B.base_ring()
        self.a, self.b = self.F(B.invariants()[0]), self.F(B.invariants()[1])
        self.abtuple = (self.a, self.b)
        self.level = self.F.ideal(1) if level is None else self.F.ideal(level)
        self._basis = list(basis)
        self._QA = QA
        self._O_mat = O_mat
        self._contains = contains
        qalg_algebra = isinstance(QA, _QalgAlgebra)
        if qalg_algebra:
            self.QA = QA
        order = Order(QA, O_mat) if qalg_algebra and O_mat is not None else None
        discriminant = self.level if B.invariants() == (1, 1) else B.discriminant() * self.level
        self._set_order(None, self._basis, order, discriminant)
        self._init_geometric_data(
            center=center,
            timeout=timeout,
            precision=precision,
            periodenum=periodenum,
            seed=seed,
            log=log,
            simplify_method=simplify_method,
        )

    @classmethod
    def from_order(cls, order, level=None, grouptype="PSL2", **kwargs):
        r"""
        The group of the :class:`~darmonpoints.qalg.orders.Order` ``order`` (of a qalg algebra over a field with one
        complex place): the basis is ``order.basis()``, ``QA`` its algebra and ``O_mat`` its matrix, so that the
        arithmetic (``element_of_norm``, ``compute_quadratic_embedding``, ``embed_order``) is available. ``level``
        (an ideal of `F`) defaults to ``order.level`` (the unit ideal if that is ``None``). The other keywords are
        those of the constructor.

        EXAMPLES::

            sage: from darmonpoints.groups.kleinian.group import KleinianGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
            sage: from darmonpoints.qalg.orders import maximal_order
            sage: F.<w> = NumberField(x^2 - x + 2)
            sage: G = KleinianGroup.from_order(maximal_order(QuaternionAlgebra(F, -1 - 4*w, -33 + 12*w)), seed=1, timeout=600)
            sage: G.level, G.QA is not None, G._order is not None, G.ngens()
            (Fractional ideal (1), True, True, 3)
        """
        if level is None:
            level = order.level
        QA = order.algebra
        return cls(
            QA.B,
            order.basis(),
            level=level,
            QA=QA,
            O_mat=order.matrix,
            grouptype=grouptype,
            **kwargs,
        )

    def __repr__(self):
        return NFArithGroup.__repr__(self)

    _repr_ = __repr__

    def gens(self):
        r"""
        The generators, as elements with word ``[i + 1]`` (a copy of the list).

        EXAMPLES: see the module docstring.
        """
        return list(self._gens)

    def fix_sign(self, x, N):
        r"""
        ``x``: no sign conditions for fields with a complex place (``NFArithGroup._element_of_norm`` calls it).

        EXAMPLES::

            sage: from darmonpoints.groups.kleinian.group import KleinianGroup
            sage: KleinianGroup.fix_sign(None, 5, 3)
            5
        """
        return x

    def _fix_sign(self, x, N):
        # No sign conditions for fields with a complex place
        return x

    def _init_geometric_data(
        self, center=None, timeout=0, precision=60, periodenum=100, seed=None, log=None, simplify_method="gap"
    ):
        r"""
        Fundamental domain and presentation through the Python port of Aurel Page's algorithm
        (:mod:`darmonpoints.groups.kleinian.basis`). Sets ``F_units``, ``_fundom_data``, ``_RR``, ``_vC``, ``_HH``,
        ``_center``, ``_Pmat``, ``_Pmatinv``, ``_simplification_iso``, ``Ugens``, ``F_unit_offset``,
        ``_relation_words``, ``_gens``, ``_kleinian_result``.
        """
        self.F_units = self.F.unit_group()
        if center is None:
            center = [QQ(1) / 3, QQ(-1) / 2, QQ(17) / 5, 0]
        center = [QQ(c) for c in center]
        if len(center) == 3:
            center = center + [QQ(0)]
        grouptype = "Units" if "GL" in self._grouptype else "NormOne"
        contains = self._contains if self._contains is not None else self._is_in_order
        data = order_data(
            self.B, self._basis, contains, self.level, QA=_QalgView(self._QA) if isinstance(self._QA, _QalgAlgebra) else self._QA,
            O_mat=self._O_mat, center=center[:3]
        )
        try:
            res = normalized_basis(
                data,
                grouptype=grouptype,
                pr=precision,
                period_enum=periodenum,
                max_time=timeout,
                seed=seed,
                log=log,
            )
        except Timeout:
            raise Timeout("Timed out (%s sec) in NormalizedBasis" % timeout)
        faces = res["faces"]
        if log is not None:
            log.verbose("Done normalizedbasis (%s faces)" % len(faces))
        gens, rels = presentation(
            faces, res["finite_edges"], data, res["ctx"], res["embedding"]
        )
        if log is not None:
            log.verbose("Computing presentation")
        new_rels, images, preimages = simplify_presentation(len(gens), rels, method=simplify_method)
        self._simplification_iso = images

        bits = res["ctx"].bits
        self._RR = RR = RealField(bits)
        CC = ComplexField(bits)
        self._vC = data.complex_place(bits)
        self._HH = QuaternionAlgebra(RR, -1, -1)
        ih, jh, kh = self._HH.gens()
        self._center = self._HH(center)
        self._Pmat, self._Pmatinv = jtop(self._HH, MatrixSpace(CC, 2, 2), self._center)

        def toHH(q):
            return self._HH([RR(o) for o in q])

        with res["ctx"].local():
            self._fundom_data = [
                (
                    toHH(f.center),
                    RR(f.radius),
                    Matrix(self._HH, 2, 2, [toHH(o) for o in f.matrix]),
                )
                for f in faces
            ]
        self._kleinian_result = res
        self.Ugens = [multiply_out(w, gens, self.B.one()) for w in preimages]
        self.F_unit_offset = len(self.Ugens)
        if "P" not in self._grouptype:
            self.Ugens.extend([self.B(self.F(u)) for u in self.F_units.gens()])
            temp_relation_words = [list(r) for r in new_rels] + [
                [self.F_unit_offset + i + 1] * ZZ(u.multiplicative_order())
                for i, u in enumerate(self.F_units.gens())
                if u.multiplicative_order() != Infinity
            ]
            relation_words = []
            for rel in temp_relation_words:
                remaining_unit = self.F_units(
                    self.F(multiply_out(rel, self.Ugens, self.B.one()))
                )
                if remaining_unit.multiplicative_order() == Infinity:
                    raise AssertionError("a relator multiplies out to a unit of infinite order")
                ulist = remaining_unit.exponents()
                newrel = rel + syllables_to_tietze(
                    [(self.F_unit_offset + i, a) for i, a in enumerate(ulist) if a != 0]
                )
                if multiply_out(newrel, self.Ugens, self.B.one()) != 1:
                    raise AssertionError("a corrected relator does not multiply out to 1")
                relation_words.append(newrel)
            self._relation_words = relation_words
        else:
            self._relation_words = [list(r) for r in new_rels]
        self._gens = [
            GroupElement(self, quaternion_rep=g, word_rep=[i + 1], check=False)
            for i, g in enumerate(self.Ugens)
        ]

    def _kleinianmatrix(self, gamma):
        r"""
        The matrix of ``gamma`` (a quaternion of ``B``) in `M_2(\mathbb{H})` over ``RealField(bits)`` acting on the
        ball (Sage arithmetic, as in the old word problem).
        """
        B = gamma.parent()
        CC = ComplexField(self._RR.precision())
        vC = self._vC
        aa, bb = (vC(o) for o in B.invariants())
        sa = aa.sqrt()
        bsa = bb * sa
        P, Pinv = self._Pmat, self._Pmatinv
        x1, x2, x3, x4 = (vC(o) for o in gamma.coefficient_tuple())
        hi = self._HH.gen(0)
        hj = self._HH.gen(1)
        phi = lambda x: self._HH(x.real()) + hi * x.imag()
        m = (
            Pinv
            * Matrix(
                CC, 2, 2, [x1 + x2 * sa, x3 + x4 * sa, x3 * bb - x4 * bsa, x1 - x2 * sa]
            )
            * P
        )
        if gamma.reduced_norm() != 1:
            scal = 1 / m.determinant().sqrt()
            m *= scal
        a, b, c, d = m.apply_map(phi).list()
        A = (a + d.conjugate()) + (b - c.conjugate()) * hj
        B = (b + c.conjugate()) + (a - d.conjugate()) * hj
        C = (c + b.conjugate()) + (d - a.conjugate()) * hj
        D = (d + a.conjugate()) + (c - b.conjugate()) * hj
        return Matrix(self._HH, 2, 2, [A, B, C, D])

    def fundamental_domain(self):
        r"""
        Not implemented (as in the old class).

        EXAMPLES: ``NotImplementedError`` always.
        """
        raise NotImplementedError

    def get_word_rep(self, gamma):
        r"""
        The word problem: a Tietze word in the generators (``Ugens``) representing ``gamma`` up to a central unit
        (modulo the unit letters, which are not appended; see the report). The loop is the old one: the first face
        that brings the image closer to 0 is applied, until none does; ``RuntimeError`` ("Error in word problem from
        Aurel 1") if the point does not end up within `10^{-5}` of 0 in squared norm, ("... Aurel 2") if a face index
        is outside the simplification map. ``RuntimeError("Empty boundary")`` for an empty domain.

        EXAMPLES: see the module docstring.
        """
        HH = self._HH
        R = HH.base_ring()
        boundary = self._fundom_data
        eps = 2 ** -(R(HH.base_ring().precision()) / R(2))
        correct = False
        B = self.B
        deltaword = []
        gammainv = gamma**-1
        while not correct:
            z = HH(0)
            mat_gamma = self._kleinianmatrix(gammainv)
            gammaz = act_h3(mat_gamma, z)
            if len(boundary) == 0:
                raise RuntimeError("Empty boundary")
            lengthw = 0
            delta = B.one()
            while True:
                d = R(1)
                i0 = None
                for i, (center, radius, mat) in enumerate(boundary):
                    d1 = (
                        sum(o**2 for o in (gammaz - center).coefficient_tuple())
                        / radius**2
                    )
                    if d >= (1 + eps) * d1:
                        d = d1
                        i0 = i
                        break  # This might yield longer words, but should be faster!
                if i0 is None:
                    break
                gammaz = act_h3(boundary[i0][2], gammaz)
                deltaword.append(i0 + 1)
                lengthw += 1
            correct = -(sum(o**2 for o in gammaz.coefficient_tuple())).log(10) > 5.0
            if not correct:
                raise RuntimeError("Error in word problem from Aurel 1")
        deltaword.reverse()
        try:
            c = sum((self._simplification_iso[o - 1] for o in deltaword), [])
        except IndexError:
            raise RuntimeError("Error in word problem from Aurel 2")
        return c


# the MAP names these in ``group`` (they live in ``order`` so that ``basis`` does not import ``group``)
from .order import (  # noqa: E402,F401
    Embedding,
    OrderData,
    cmatrix_to_ball,
    isometric_sphere,
    order_data,
    reduce_element,
    reduce_point,
)
