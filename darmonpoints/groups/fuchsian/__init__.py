r"""
Fuchsian groups of quaternion algebras (WP 2a2): successor of ``arithgroup.ArithGroup_fuchsian_generic`` and
``ArithGroup_rationalquaternion``.

:class:`FuchsianGroup` is the group `O^1/\pm 1` (or `O^1`) of an order `O` of a quaternion algebra over `\QQ` split
at infinity, with a fundamental domain, a presentation and a word problem. It derives from
:class:`darmonpoints.groups.base.ArithGroup` and has two *layouts* of the presentation data behind one interface:

**Layout A (stored groups, Magma era).** ``Ugens``, ``Uside``, ``gquats`` (side pairings; index `1..2n`, index 0
unused), ``findex``, ``fdargs``, ``translate``, ``translate_inv`` (``[-o for o in reversed(w)]``), ``minus_one_long``,
``ngquats``, the stored fundamental domain, the relation words, and the splitting at infinity at the stored
precision (1000 bits). Built by :meth:`FuchsianGroup.from_data` from the dictionary of ``groups.store`` (schema 1 and
2). The word problem is the angular algorithm of ``mixed_extension.get_word_rep_fast`` (:mod:`._worda`), and the
reduction to the domain is the angular one of ``find_fundom_rep``.

**Layout B (built by PARI/afuch).** Built by :meth:`FuchsianGroup.from_order` from a
:class:`~darmonpoints.qalg.orders.Order`: Rickards' algorithm (``_afuch.group_data``) gives the generators ``Ugens``
(the generator `-1` is appended: ``minus_one_long``), the relation words (with `-1` appended where the product is
`-1`), the side pairings ``gquats`` / ``embgquats`` (no ``findex``, ``fdargs``, ``translate``: they are not computed),
the vertices of the domain (1000 bits) and its centre ``_fundom_center``. The word problem is ``afuchword`` (then the
word of `-1` appended if the product differs from ``delta``, then ``reduce_word_tietze``) and the reduction to the
domain is the greedy descent towards the centre. The splitting at infinity is computed by ``qalg.arch`` and is
**stateful** as in the old code: ``_prec_inf`` is the largest precision computed so far, and a ``prec`` not above it
returns that splitting (the matrices of the highest precision computed when that ``prec`` was first asked).
``NFQuaternionGroup`` is the same over a totally real field (or one with one complex place).

Precisions (constructor parameters of ``from_data``, recorded on the object; the old values are the defaults):
``word_prec`` = 800 bits for `x, y`, the base point and the angles of the word problem (the matrices of the side
pairings come from the *stored* splitting, 1000 bits: ``_splitting_at_infinity(800)`` returns it, see below),
``_prec_inf`` = 1000 (the stored splitting and the stored domain), base point `P = 0.9 i`.

Caches (per object, plain dictionaries keyed explicitly; none is shared between objects):

- ``_cache["gammas_inv"]``: ``[None] + conjugates of the side pairings`` (one entry);
- ``_cache["twisted", P]``: ``get_embgquats_twisted(P)``, keyed by the base point (``None`` for the default);
- ``_cache["arch", prec]``: the embedding of `B` into `M_2(\RR)` returned by ``get_archimedean_embedding(prec)``,
  keyed by the precision asked;
- ``_domain``: the :class:`~darmonpoints.groups.fuchsian.domain.FundamentalDomain` (with its own two caches);
- the failed-actions memo and the relation lattice of :class:`~darmonpoints.groups.base.ArithGroup`.

Splitting at infinity. For a stored group ``_splitting_at_infinity(prec)`` returns the stored matrices ``(1, I, J, K)``
at the stored precision for every ``prec <= 1000`` (also 53 and 800, as the old code), and raises
:class:`~darmonpoints.core.errors.PrecisionError` for a larger ``prec`` (the old code called Magma: named deviation).

Old defects found (ported, listed in the WP report): the word problem ignores its ``P`` argument; the VERY RARE
branch uses a stale ``z0`` (ported) and its loop could run forever (fixed: it advances); ``find_fundom_rep``
with ``return_alternative=True`` for a point already in the domain raises ``IndexError``; the interior point of the
stored domains is the 53-bit `0.9 i` because no centre is stored.

EXAMPLES::

    sage: from darmonpoints.groups.fuchsian import FuchsianGroup
    sage: FuchsianGroup.__mro__[1].__name__
    'ArithGroup'
"""

from sage.algebras.quatalg.quaternion_algebra import QuaternionAlgebra as _SageQuaternionAlgebra
from sage.matrix.constructor import Matrix as matrix
from sage.rings.complex_mpfr import ComplexField
from sage.rings.infinity import Infinity
from sage.rings.integer_ring import Z as ZZ
from sage.rings.rational_field import Q as QQ
from sage.rings.real_mpfr import RealField

from ...core.errors import (
    DomainReductionError,
    NotInOrderError,
    PrecisionError,
    StoredGroupMismatch,
)
from ...padic.points import is_infinity
from ...qalg import _pari_alg
from ...qalg import arch as _qarch
from ...qalg import search as _qsearch
from ...qalg.algebra import QuaternionAlgebra as _PariQuaternionAlgebra
from ...qalg.orders import order_from_basis
from ..base import ArithGroup, NFArithGroup
from ..hyperbolic import intersect_geodesic_arcs, perturb_point_on_arc
from ..schema import FuchsianRecord, fuchsian_invariants, validate_fuchsian
from ..words import multiply_out, reduce_word_tietze
from . import _codec
from ._afuch import group_data as _group_data
from ._afuch import word_problem as _word_problem
from ._worda import word_rep_angular
from .domain import FundamentalDomain

__all__ = ["FuchsianGroup", "NFQuaternionGroup", "act_flt", "act_flt_in_disc"]


def act_flt(g, x):
    r"""
    The Moebius transformation of the matrix ``g`` on ``x`` (private copy of ``util.act_flt``): ``Infinity`` if the
    denominator vanishes.

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import act_flt
        sage: act_flt(matrix(QQ, 2, [1, 2, 0, 1]), QQ(3)), act_flt(matrix(QQ, 2, [1, 2, 1, 0]), QQ(0))
        (5, +Infinity)
    """
    a, b, c, d = g.list()
    K = x.parent()
    if not K.is_field():
        try:
            K = K.base_ring()
        except AttributeError:
            pass
    if is_infinity(x):
        return a / c
    if K(c) * x + K(d) == 0:
        return Infinity
    else:
        return (K(a) * x + K(b)) / (K(c) * x + K(d))


def act_flt_in_disc(g, x, P):
    r"""
    The action of the matrix ``g`` on ``x`` in the disc model centred at ``P`` (private copy of
    ``util.act_flt_in_disc``).

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import act_flt_in_disc
        sage: CC = ComplexField(53); P = CC(0, 1)
        sage: act_flt_in_disc(matrix(CC, 2, [1, 0, 0, 1]), CC(0.5, 2), P)
        0.500000000000000 + 2.00000000000000*I
    """
    Pconj = P.conjugate()
    z = (Pconj * x - P) / (x - 1)
    z1 = (g[0, 0] * z + g[0, 1]) / (g[1, 0] * z + g[1, 1])
    return (z1 - P) / (z1 - Pconj)


class _ArchimedeanEmbedding:
    r"""
    The map `q \mapsto \sum \phi(q_i) M_i` of ``get_archimedean_embedding`` (a class, so that groups holding it pickle).

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import _ArchimedeanEmbedding
        sage: B = QuaternionAlgebra(QQ, 6, 5); M = [matrix(RR, 2, 2, [k, 0, 0, 1]) for k in (1, 2, 3, 4)]
        sage: f = _ArchimedeanEmbedding(RR.coerce_map_from(QQ), M); loads(dumps(f))(B([1, 1, 0, 0]))[0, 0] == f(B([1, 1, 0, 0]))[0, 0]
        True
    """

    def __init__(self, phi, mats):
        self.phi, self.mats = phi, mats

    def __call__(self, q):
        phi = self.phi
        return sum(phi(o) * m for o, m in zip(q.coefficient_tuple(), self.mats))


class FuchsianGroup(ArithGroup):
    r"""
    A Fuchsian group of a quaternion algebra over `\QQ` (see the module docstring for the layouts and caches).

    Build with :meth:`from_data`. Attributes of a stored group (layout A): ``F``, ``B``, ``O`` (Sage order),
    ``_order`` (:class:`~darmonpoints.qalg.orders.Order`), ``discriminant``, ``level``, ``abtuple``, ``_grouptype``,
    ``Ugens``, ``Uside``, ``F_unit_offset``, ``ngquats``, ``gquats``, ``embgquats``, ``findex``, ``fdargs``,
    ``translate``, ``translate_inv``, ``minus_one_long``, ``_fundamental_domain``, ``pi``, ``_prec_inf``,
    ``word_prec``.

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: FuchsianGroup().layout is None
        True
    """

    def __init__(self):
        super().__init__()
        self.layout = None
        self.F = QQ
        self._fundom_center = None
        self._domain = None
        self.word_prec = 800
        self._prec_inf = -1
        self.QA = None
        self._order = None
        self.O = None

    def __repr__(self):
        return "Arithmetic Group attached to rational quaternion algebra, disc = %s, level = %s" % (
            self.discriminant,
            self.level,
        )

    # ------------------------------------------------------------------ construction (layout B)

    @classmethod
    def from_order(
        cls, order, level=None, grouptype="PSL2", compute_presentation=True, bitprec=128, word_prec=800, seed=None
    ):
        r"""
        The group `O^1 / \pm 1` (``grouptype`` ``"PSL2"``; ``"SL2"``, ``"PGL2"``) of the
        :class:`~darmonpoints.qalg.orders.Order` ``order`` of a quaternion algebra over `\QQ` split at infinity, with its
        fundamental domain and presentation computed by Rickards' algorithm (layout B, no Magma). The successor of
        ``ArithGroup_rationalquaternion(D, N, magma=None)``: the algebra and the order are the arguments instead of
        the discriminant and the level (``level``: default ``order.level``, set by ``eichler_order``).

        ``compute_presentation=False`` builds the arithmetic only (no domain, no generators): the data are
        computed by :meth:`_init_geometric_data`. ``bitprec`` is the precision (128 bits in the old code) of the
        fundamental domain algorithm and ``word_prec`` is recorded as for layout A. Rickards' algorithm makes random
        choices (the generators are determined up to sign): they use PARI's global generator, as the old code, unless
        ``seed`` is given (then ``setrand(seed)`` for the call, and the previous state restored).

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
            sage: from darmonpoints.qalg.orders import eichler_order
            sage: QA = QuaternionAlgebra(QQ, 6, 5)
            sage: G = FuchsianGroup.from_order(eichler_order(QA, 1))
            sage: G.layout, G.discriminant, G.level, len(G.gens()), G.ngquats
            ('B', 6, 1, 4, 8)
            sage: G.get_word_rep(G.Ugens[1]**-1 * G.Ugens[0])
            [-2, 1]
        """
        if order.algebra.F is not QQ:
            raise ValueError("the base field is not QQ: use NFQuaternionGroup.from_order")
        G = cls()
        G._init_from_order(order, level, grouptype, compute_presentation, bitprec, word_prec, seed)
        return G

    def _init_from_order(self, order, level, grouptype, compute_presentation, bitprec, word_prec, seed=None):
        QA = order.algebra
        F = QA.F
        if grouptype is None:
            grouptype = "PSL2"
        if F is QQ:
            if grouptype not in ("SL2", "PSL2", "PGL2"):
                raise ValueError("unknown grouptype %r" % (grouptype,))
        elif grouptype not in ("SL2", "PSL2", "GL2", "PGL2"):
            raise ValueError("unknown grouptype %r" % (grouptype,))
        if QA.B.invariants() == (1, 1):
            raise NotImplementedError("a matrix algebra has no Fuchsian group of this kind (WP 2a3: MatrixGroup)")
        if level is None:
            level = order.level
        if level is None:
            raise ValueError("the level of the order is unknown: pass level=")
        self.layout = "B"
        self._grouptype = grouptype
        self.word_prec = word_prec
        self.bitprec = bitprec
        self.QA = QA
        self._order = order
        self.F = F
        self.B = QA.B
        self.abtuple = list(QA.B.invariants()) if F is QQ else tuple(QA.B.invariants())
        self._gens = []
        if F is QQ:
            self.discriminant = ZZ(self.B.discriminant())
            self.level = ZZ(level)
        else:
            self.discriminant = self.B.discriminant()
            self.level = F.ideal(level)
        self._prec_inf = -1
        basis = order.basis()
        self._set_order(
            self.B.quaternion_order(basis) if F is QQ else None,
            basis,
            order,
            self.B.discriminant() * self.level,
        )
        if compute_presentation:
            self._init_geometric_data(bitprec, seed)

    def _init_geometric_data(self, bitprec=128, seed=None):
        r"""
        Compute the fundamental domain, the generators, the relation words and the side pairings (Rickards'
        algorithm at ``bitprec`` bits; the old ``_init_geometric_data_pari``). Layout B only. ``seed`` as in
        :meth:`from_order`.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
            sage: from darmonpoints.qalg.orders import eichler_order
            sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1), compute_presentation=False)
            sage: G.ngens()
            0
            sage: G._init_geometric_data(); G.ngens()
            4
        """
        if self.layout != "B":
            raise NotImplementedError("the geometric data of layout %s are stored" % (self.layout,))
        self.bitprec = bitprec
        with _pari_alg.pari_seed(seed):
            dat = _group_data(self.QA, self._order.matrix, bitprec=bitprec)
        self._afuch_data = dat
        self.pi = 4 * RealField(800)(1).arctan()
        self._fundom_center = dat["center"]
        self._fundamental_domain = [ComplexField(1000)(z.real(), z.imag()) for z in dat["vertices"]]
        self._domain = FundamentalDomain(self._fundamental_domain, self._fundom_center)
        self.Ugens = list(dat["gens"])
        self.F_unit_offset = len(self.Ugens)
        sides = dat["side_elements"]
        self.ngquats = ZZ(len(sides))
        # The side pairing elements are closed under inverses
        self.gquats = [None] + sides
        emb = self.get_archimedean_embedding(1000)
        self.embgquats = [None] + [emb(g) for g in sides]
        self.minus_one_long = [len(self.Ugens) + 1]
        self.Ugens.append(self.B(-1))
        self._gens = [
            self.element_class(self, quaternion_rep=g, word_rep=[i + 1], check=False) for i, g in enumerate(self.Ugens)
        ]
        temp_relation_words = list(dat["relations"]) + [[len(self.Ugens), len(self.Ugens)]]
        relation_words = []
        for rel in temp_relation_words:
            sign = multiply_out(rel, self.Ugens, self.B.one())
            if sign == 1 or "P" in self._grouptype:
                relation_words.append(rel)
            else:
                if sign != -1:
                    raise StoredGroupMismatch("a relation of the presentation multiplies to %s, not +-1" % (sign,))
                newrel = rel + self.minus_one_long
                if multiply_out(newrel, self.Ugens, self.B.one()) != 1:
                    raise StoredGroupMismatch("a relation with the generator -1 appended does not multiply to 1")
                relation_words.append(newrel)
        self._relation_words = relation_words

    # ------------------------------------------------------------------ construction (layout A)

    @classmethod
    def from_data(cls, data, validate=True, word_prec=800):
        r"""
        The group described by ``data`` (the dictionary of ``groups.store``, schema 1 or 2, kind
        ``fuchsian_rational_quaternion``), built without Magma and without PARI group structures.

        With ``validate`` (default) the checks of :func:`~darmonpoints.groups.schema.validate_fuchsian` are run on the new object
        (``StoredGroupMismatch`` if one fails). ``word_prec`` is the precision of the word problem (old value 800).

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: FuchsianGroup.from_data({"kind": "wrong"})
            Traceback (most recent call last):
            ...
            StoredGroupMismatch: ...
        """
        G = cls()
        G._init_from_data(data, word_prec)
        if validate:
            validate_fuchsian(G)
        return G

    @classmethod
    def from_store(cls, data, validate=True, check_invariants=False, expected_order_basis=None, word_prec=800):
        r"""
        The group of a stored file: ``data`` is the dictionary read from the file (schema 1 or 2, see
        ``groups.store``) or a :class:`~darmonpoints.groups.schema.FuchsianRecord`. The successor of
        ``_restore_from_data``.

        The checks of :func:`~darmonpoints.groups.schema.validate_fuchsian` run on the new object when ``validate``
        is true, **or** when ``expected_order_basis`` is given (a requested order check is never dropped).
        ``expected_order_basis`` is the basis the stored order must span. With ``check_invariants`` the object must
        also reproduce the stored ``checks`` (``fuchsian_invariants``; data without ``checks`` is a mismatch),
        independently of ``validate``. ``StoredGroupMismatch`` if a check fails.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: FuchsianGroup.from_store({"kind": "wrong"})
            Traceback (most recent call last):
            ...
            StoredGroupMismatch: ...
        """
        if isinstance(data, FuchsianRecord):
            data = data.to_data()
        G = cls()
        G._init_from_data(data, word_prec)
        if validate or expected_order_basis is not None:
            validate_fuchsian(G, expected_order_basis=expected_order_basis)
        if check_invariants:
            stored = data.get("checks")
            if stored is None:
                raise StoredGroupMismatch("the data has no stored checks to compare with")
            computed = fuchsian_invariants(G)
            if computed != stored:
                raise StoredGroupMismatch("the invariants of the rebuilt group differ from the stored checks")
        return G

    def _init_from_data(self, data, word_prec):
        d = _codec
        if data.get("kind") != "fuchsian_rational_quaternion":
            raise StoredGroupMismatch("expected data of kind fuchsian_rational_quaternion, got %r" % (data.get("kind"),))
        self.layout = "A"
        if data["grouptype"] not in ("SL2", "PSL2", "PGL2"):  # the old constructor asserts the same list
            raise StoredGroupMismatch("unknown grouptype %r" % (data["grouptype"],))
        self._grouptype = data["grouptype"]
        self.word_prec = word_prec
        self.abtuple = [d.decode_rational(x) for x in data["abtuple"]]
        a, b = self.abtuple
        self.level = ZZ(data["level"])
        B = _SageQuaternionAlgebra(QQ, a, b)
        self.B = B
        self.discriminant = ZZ(B.discriminant())  # (the stored "discriminant" field is not read: as in the old import)
        self._stored_O_basis = [d.decode_quaternion(B, v) for v in data["O_basis"]]
        self._stored_Omax_basis = [d.decode_quaternion(B, v) for v in data["Omax_basis"]]
        # an ideal of ZZ, as the old group computed it from the Magma order
        odisc = ZZ.ideal(ZZ(data["order_discriminant"]))
        QA = _PariQuaternionAlgebra(QQ, a, b)
        if QA.B is not B:
            raise StoredGroupMismatch("the algebras of the data and of qalg are different objects")
        self.QA = QA
        order = order_from_basis(QA, self._stored_O_basis)
        self._set_order(B.quaternion_order(self._stored_O_basis), self._stored_O_basis, order, odisc)

        # the splitting at infinity (stored precision), set before anything asks for it
        split = data["splitting_at_infinity"]
        prec = int(split["prec"])
        RRp = RealField(prec)
        self._II_inf = d.decode_real_matrix(split["I"], prec)
        self._JJ_inf = d.decode_real_matrix(split["J"], prec)
        self._KK_inf = d.decode_real_matrix(split["K"], prec)
        self._11_inf = matrix(RRp, 2, 2, 1)
        self.rimg = RRp(1)
        self.F_into_RR = self.F.hom([self.rimg], check=False)
        self._prec_inf = prec

        self.pi = 4 * RealField(800)(1).arctan()
        self._fundamental_domain = [d.decode_complex(v) for v in data["fundamental_domain"]]
        self._domain = FundamentalDomain(self._fundamental_domain, None)
        self.Ugens = [d.decode_quaternion(B, v) for v in data["Ugens"]]
        self.Uside = [d.decode_quaternion(B, v) for v in data["Uside"]]
        self.F_unit_offset = ZZ(data["F_unit_offset"])
        self.ngquats = ZZ(data["ngquats"])
        self.gquats = [None] + [d.decode_quaternion(B, v) for v in data["gquats"]]
        self.findex = [ZZ(i) for i in data["findex"]]
        self.fdargs = [d.decode_real(v) for v in data["fdargs"]]
        self.minus_one_long = [ZZ(i) for i in data["minus_one_long"]]
        self.translate = [None] + [[ZZ(i) for i in w] for w in data["translate"]]
        self.translate_inv = [None] + [[-o for o in reversed(trans)] for trans in self.translate[1:]]
        self._relation_words = [[ZZ(i) for i in w] for w in data["relation_words"]]
        emb = self.get_archimedean_embedding(prec)
        self.embgquats = [None] + [emb(g) for g in self.gquats[1:]]
        self._gens = [
            self.element_class(self, quaternion_rep=g, word_rep=[i + 1], check=False) for i, g in enumerate(self.Ugens)
        ]

    # ------------------------------------------------------------------ splitting at infinity

    def _splitting_at_infinity(self, prec):
        r"""
        The matrices ``(1, I, J, K)`` of the splitting of `B` at the real place, at the precision of the group.

        A stored group has the splitting of its data (``_prec_inf`` bits): it is returned for every ``prec`` up to
        that precision (also for a smaller one, as the old code), and ``PrecisionError`` is raised above it.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: FuchsianGroup()._splitting_at_infinity(53)
            Traceback (most recent call last):
            ...
            PrecisionError: ...
        """
        if self.layout == "B":
            return self._splitting_at_infinity_b(prec)
        if prec > self._prec_inf:
            raise PrecisionError(
                "the splitting at infinity of this group is stored at %s bits; %s bits were asked (the old code "
                "called Magma)" % (self._prec_inf, prec)
            )
        return self._11_inf, self._II_inf, self._JJ_inf, self._KK_inf

    def _splitting_at_infinity_b(self, prec):
        r"""
        Layout B: the splitting is computed by ``qalg.arch`` when ``prec`` is above ``_prec_inf`` (the largest
        precision computed so far; then ``_prec_inf``, the four matrices, ``F_into_RR`` and, over a number field,
        ``rimg`` are replaced), and returned as it is otherwise. The result is cached per ``prec`` (as the old
        ``cached_method``): a ``prec`` asked once keeps the matrices it first received, even if a higher precision
        is computed later.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
            sage: from darmonpoints.qalg.orders import eichler_order
            sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1), compute_presentation=False)
            sage: G._prec_inf, G._splitting_at_infinity(53)[1].base_ring().precision(), G._prec_inf
            (-1, 53, 53)
            sage: G._splitting_at_infinity(30)[1].base_ring().precision(), G._splitting_at_infinity(100)[1].base_ring().precision()
            (53, 100)
        """
        key = ("split", prec)
        if key not in self._cache:
            if prec > self._prec_inf:
                phi, (one, II, JJ, KK) = _qarch.splitting_at_infinity(self.QA, prec)
                self._prec_inf = prec
                self._11_inf, self._II_inf, self._JJ_inf, self._KK_inf = one, II, JJ, KK
                self.F_into_RR = phi
                if self.F is not QQ:
                    self.rimg = phi(self.F.gen())
            self._cache[key] = (self._11_inf, self._II_inf, self._JJ_inf, self._KK_inf)
        return self._cache[key]

    def get_archimedean_embedding(self, prec):
        r"""
        The map `B \to M_2(\RR)` (a function of a quaternion), at precision ``prec`` (see
        :meth:`_splitting_at_infinity`); one function object per ``prec`` and per group.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: G = FuchsianGroup()
            sage: G.get_archimedean_embedding(53)
            Traceback (most recent call last):
            ...
            PrecisionError: ...
        """
        key = ("arch", prec)
        if key not in self._cache:
            mats = self._splitting_at_infinity(prec)
            self._cache[key] = _ArchimedeanEmbedding(self.F_into_RR, mats)
        return self._cache[key]

    # ------------------------------------------------------------------ the fundamental domain

    @property
    def domain(self):
        r"""
        The :class:`~darmonpoints.groups.fuchsian.domain.FundamentalDomain` of the group.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: FuchsianGroup().domain is None
            True
        """
        return self._domain

    def fundamental_domain(self):
        r"""
        The vertices of the fundamental domain (the stored list).

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: G = FuchsianGroup(); G._fundamental_domain = [1]
            sage: G.fundamental_domain()
            [1]
        """
        return self._fundamental_domain

    def fundamental_domain_data(self):
        r"""
        The list of sides ``(v1, v2)`` of the fundamental domain.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
            sage: G = FuchsianGroup(); G._domain = FundamentalDomain([1, 2, 3])
            sage: G.fundamental_domain_data()
            [(1, 2), (2, 3), (3, 1)]
        """
        return self._domain.data()

    def fundamental_domain_interior_data(self):
        r"""
        For each side, the geodesic circle and whether the domain lies inside it (see
        :meth:`FundamentalDomain.interior_data`). Layout A: the reference point is the 53-bit `0.9 i`.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
            sage: CC = ComplexField(100)
            sage: G = FuchsianGroup(); G._domain = FundamentalDomain([CC(-1, 1), CC(1, 1), CC(0, 5)], centre=CC(0, 2))
            sage: len(G.fundamental_domain_interior_data())
            3
        """
        return self._domain.interior_data()

    def is_in_fundom(self, z):
        r"""
        Whether ``z`` is in the fundamental domain.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
            sage: CC = ComplexField(100)
            sage: G = FuchsianGroup(); G._domain = FundamentalDomain([CC(-1, 1), CC(1, 1), CC(0, 5)], centre=CC(0, 2))
            sage: G.is_in_fundom(CC(0, 2)), G.is_in_fundom(CC(0, 7))
            (True, False)
        """
        return self._domain.is_in(z)

    def is_in_fundom_interior(self, z, tol=None):
        r"""
        Whether ``z`` is in the interior of the fundamental domain (``tol`` default ``10^-5``).

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
            sage: CC = ComplexField(100)
            sage: G = FuchsianGroup(); G._domain = FundamentalDomain([CC(-1, 1), CC(1, 1), CC(0, 5)], centre=CC(0, 2))
            sage: G.is_in_fundom_interior(CC(0, 2))
            True
        """
        return self._domain.is_in_interior(z, tol)

    def is_in_fundom_exterior(self, z, tol=None):
        r"""
        Whether ``z`` is outside the fundamental domain (by more than ``tol``).

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
            sage: CC = ComplexField(100)
            sage: G = FuchsianGroup(); G._domain = FundamentalDomain([CC(-1, 1), CC(1, 1), CC(0, 5)], centre=CC(0, 2))
            sage: G.is_in_fundom_exterior(CC(0, 7))
            True
        """
        return self._domain.is_in_exterior(z, tol)

    def is_in_fundom_boundary(self, z, tol=None):
        r"""
        Whether ``z`` lies on a side of the fundamental domain (within ``tol``).

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
            sage: CC = ComplexField(100)
            sage: G = FuchsianGroup(); G._domain = FundamentalDomain([CC(-1, 1), CC(1, 1), CC(0, 5)], centre=CC(0, 2))
            sage: G.is_in_fundom_boundary(CC(0, 2))
            False
        """
        return self._domain.is_in_boundary(z, tol)

    # ------------------------------------------------------------------ the word problem (layout A)

    def get_embgquats_twisted(self, P=None):
        r"""
        ``[None] +`` the tuples of the entries of the side-pairing matrices conjugated by the Moebius map that sends
        the base point ``P`` to 0 (default `P = 0.9 i` at 800 bits). Cached per object and per ``P``.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: G = FuchsianGroup(); G.embgquats = [None]
            sage: G.get_embgquats_twisted()
            [None]
        """
        key = ("twisted", P)  # by value, as the old @cached_method: equal P of another precision share the entry
        if key not in self._cache:
            Q = P
            if Q is None:
                CC = ComplexField(800)
                Q = CC(90) / CC(100) * CC.gen()
            Pconj = Q.conjugate()
            m = matrix([[Pconj, -Q], [1, -1]])
            madj = m.adjugate()
            self._cache[key] = [None] + [tuple((madj * o * m).list()) for o in self.embgquats[1:]]
        return self._cache[key]

    def _gammas_inv(self):
        if "gammas_inv" not in self._cache:
            self._cache["gammas_inv"] = [None] + [o.conjugate() for o in self.gquats[1:]]
        return self._cache["gammas_inv"]

    def get_word_rep(self, delta, P=None, _trace=None, _max_steps=None):
        r"""
        The word of ``delta`` (a quaternion of the order of reduced norm 1) in the generators, up to sign (the word of
        `-1` is ``[]``), not reduced: the angular algorithm of ``get_word_rep_fast``.

        ``NotInOrderError`` if ``delta`` is not in the order or its reduced norm is not 1 (the old function then
        returned a wrong word or never returned). ``P`` is accepted and ignored (as in the old code, which fixed the
        base point `0.9 i` at 800 bits). ``_trace`` (a dictionary) is a test hook counting the branches taken.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: G = FuchsianGroup(); G.layout = "A"
            sage: G.get_word_rep(1)
            Traceback (most recent call last):
            ...
            AttributeError: ...
        """
        if self.layout == "B":
            return self._get_word_rep_b(delta)
        if self.layout != "A":
            raise NotImplementedError("the word problem of layout %s is not implemented" % (self.layout,))
        if not self._is_in_order(delta):
            raise NotInOrderError("delta (= %s) is not in the order" % (delta,))
        if delta.reduced_norm() != 1:
            raise NotInOrderError("delta (= %s) does not have reduced norm 1" % (delta,))
        CC = ComplexField(self.word_prec)
        P = CC(0, 0.9)
        return word_rep_angular(
            delta,
            self.gquats,
            self._gammas_inv(),
            self.translate,
            self.translate_inv,
            int(self.ngquats),
            self.fdargs,
            self.findex,
            self.embgquats,
            self.get_embgquats_twisted(P),
            self._splitting_at_infinity(self.word_prec),
            self.F_into_RR,
            self.pi,
            P=P,
            realprec=self.word_prec,
            _trace=_trace,
            _max_steps=_max_steps,
        )

    word_rep = get_word_rep

    def _get_word_rep_b(self, delta):
        r"""
        Layout B: the word of ``delta`` by ``afuchword`` (up to sign: the word of `-1` is appended if the product of
        the word differs from ``delta``, unless the group is projective), reduced by ``reduce_word_tietze``.
        ``RuntimeError`` if ``delta`` is not in the order (the old error class); an element of another norm gives
        whatever ``afuchword`` gives (the old code does not check it).

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
            sage: from darmonpoints.qalg.orders import eichler_order
            sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
            sage: G._get_word_rep_b(G.B(1/2))
            Traceback (most recent call last):
            ...
            RuntimeError: delta (= 1/2) is not in order!
        """
        if not self._is_in_order(delta):
            raise RuntimeError("delta (= %s) is not in order!" % delta)
        ans = _word_problem(self.QA, self._afuch_data["X"], delta)
        if "P" not in self._grouptype:
            if multiply_out(ans, self.Ugens, self.B.one()) != delta:
                ans = ans + self.minus_one_long
        return reduce_word_tietze(ans)

    # ------------------------------------------------------------------ reduction to the domain (layout A)

    def find_fundom_rep(self, z0_H, v0=None, return_alternative=False, max_iters=100):
        r"""
        ``t0, g`` with ``g * t0 = z0_H`` and ``t0`` in the fundamental domain (``g`` a quaternion), by the angular
        algorithm of the old ``find_fundom_rep``. With ``return_alternative`` the pair ``((t0, g), (t1, g'))`` of the
        last two candidates. ``ValueError`` if ``z0_H`` is not in the upper half plane, ``RuntimeError`` after
        ``max_iters`` steps, ``DomainReductionError`` (an ``AssertionError``, as the old ``assert``) if no candidate
        is in the domain.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: G = FuchsianGroup(); G.layout = "A"; G.B = QuaternionAlgebra(6)
            sage: G.find_fundom_rep(ComplexField(53)(0, -1))
            Traceback (most recent call last):
            ...
            ValueError: z0_H must be in the upper half plane
        """
        if self.layout == "B":
            # as the old method: ``max_iters`` and ``v0`` are ignored (the descent has its own bound, 1000)
            if z0_H.imag() < 0:
                raise ValueError("z0_H must be in the upper half plane")
            t0, g = self._find_fundom_rep_greedy(z0_H)
            if return_alternative:
                return (t0, g), (t0, g)
            return t0, g
        if self.layout != "A":
            raise NotImplementedError("the reduction of layout %s is not implemented" % (self.layout,))
        B = self.B
        CC = z0_H.parent()
        if z0_H.imag() < 0:
            raise ValueError("z0_H must be in the upper half plane")
        emb = self.get_archimedean_embedding(CC.precision())
        P = CC(90) / CC(100) * CC.gen()
        Pconj = P.conjugate()
        z0 = (z0_H - P) / (z0_H - Pconj)
        ngquats = self.ngquats
        gammas = self.gquats
        embgammas = self.embgquats
        findex = self.findex
        fdargs = self.fdargs
        wd = []
        oldji = 0
        oldgg = B.one()
        gg = B.one()
        delta = B.one()
        n_iters = 0
        t0 = z0_H
        t1 = z0_H
        while not self.is_in_fundom(t0) and not self.is_in_fundom(t1):
            n_iters += 1
            if n_iters >= max_iters:
                raise RuntimeError("Reached maximum number of iterations (%s)" % max_iters)
            az0 = CC(z0).argument()
            if az0 < fdargs[0]:
                az0 += 2 * self.pi
            if az0 > fdargs[-1]:
                ji = findex[0]
                embgg = embgammas[ji]
                if act_flt_in_disc(embgg, z0, P).abs() >= z0.abs():
                    ji = findex[1]
                    embgg = embgammas[ji]
            else:
                i = next((j for j, fda in enumerate(fdargs) if az0 <= fda), None)
                ji = findex[i + 1]
                embgg = embgammas[ji]

            if ji is not None and ji == -oldji:
                my_range = list(range(-ngquats, 0)) + list(range(1, ngquats + 1))
                ji = next(
                    (
                        j
                        for j in my_range
                        if j != -oldji and act_flt_in_disc(embgammas[j], z0, P).abs() <= z0.abs()
                    ),
                    None,
                )
            if ji is None or gammas[ji] * oldgg == -1:
                break
            else:
                embgg = embgammas[ji]
            gg = gammas[ji]
            delta = gg * delta
            z0 = act_flt_in_disc(embgg, z0, P)
            oldji, oldgg = ji, gg
            wd.append(gg)
            t0 = act_flt(emb(delta), z0_H)
            t1 = act_flt(emb(wd[-1] ** -1 * delta), z0_H)
        delta_inv = delta**-1
        if return_alternative:
            return (t0, delta_inv), (t1, delta_inv * wd[-1])
        else:
            if self.is_in_fundom(t0) or self.is_in_fundom_boundary(t0):
                return t0, delta_inv
            else:
                if not (self.is_in_fundom(t1) or self.is_in_fundom_boundary(t1)):
                    raise DomainReductionError("neither candidate is in the fundamental domain")
                return t1, delta_inv * wd[-1]

    reduce_to_fundom = find_fundom_rep

    def _find_fundom_rep_greedy(self, z0_H, max_iters=1000):
        r"""
        Layout B: ``t0, g`` with ``g * t0 = z0_H`` and ``t0`` in the fundamental domain, by descending towards the
        centre of the (Dirichlet) domain: at each step the side pairing that decreases the distance to the centre
        by more than the relative amount `10^{-20}` (the last one found among those that do) is applied.
        ``RuntimeError`` after ``max_iters`` steps (the old limit, 1000). The images of the side pairings are cached
        per precision.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
            sage: from darmonpoints.qalg.orders import eichler_order
            sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
            sage: z = ComplexField(100)(3.2, 0.01)
            sage: t0, g = G._find_fundom_rep_greedy(z)
            sage: G.is_in_fundom(t0) or G.is_in_fundom_boundary(t0)
            True
            sage: G._find_fundom_rep_greedy(z, max_iters=1)
            Traceback (most recent call last):
            ...
            RuntimeError: Reached maximum number of iterations (1)
        """
        CC = z0_H.parent()
        key = ("embsides", CC.precision())
        if key not in self._cache:
            emb = self.get_archimedean_embedding(CC.precision())
            self._cache[key] = [emb(g) for g in self.gquats[1:]]
        embsides = self._cache[key]
        p = CC(self._fundom_center)
        pc = p.conjugate()
        sides = self.gquats[1:]

        def dist(z):  # monotone in the hyperbolic distance to p
            return ((z - p) / (z - pc)).abs()

        z = z0_H
        delta = self.B.one()
        for _ in range(max_iters):
            dz = dist(z)
            best = None
            for g, m in zip(sides, embsides):
                w = act_flt(m, z)
                dw = dist(w)
                if dw < dz * (1 - 10 ** (-20)):
                    best, dz, zbest = g, dw, w
            if best is None:
                return z, delta**-1
            z = zbest
            delta = best * delta
        raise RuntimeError("Reached maximum number of iterations (%s)" % max_iters)

    # ------------------------------------------------------------------ signs and units (layout B, number fields)

    def fix_sign(self, x, N):
        r"""
        ``x`` times a unit of the order, if needed, so that its reduced norm has the right sign at the split real
        place: the sign of ``N`` over `\QQ`, and positive (so that the reduced norm is totally positive) over a
        totally real field of higher degree. At the ramified real places the reduced norm is positive, so this
        determines it up to totally positive units, and so the Hecke operators `T_\ell` (which commute with the
        involution at infinity). Port of ``_fix_sign``. ``RuntimeError("Error in fix_sign")`` if the unit does not fix
        the sign.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
            sage: from darmonpoints.qalg.orders import eichler_order
            sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
            sage: x = G.element_of_norm(5, force_sign=False)
            sage: G.fix_sign(x, -5).reduced_norm(), G.fix_sign(x, 5).reduced_norm()
            (-5, 5)
        """
        if self.F.signature()[1] == 1 or self.F.signature()[0] == 0:
            return x
        elif self.F.signature()[0] > 1:
            self.get_archimedean_embedding(200)
            v = self.F_into_RR  # the split real place
            if v(x.reduced_norm()) > 0:
                return x
            x = x * self.unit_negative_at_split_place()
            if v(x.reduced_norm()) < 0:
                raise RuntimeError("Error in fix_sign")
            return x
        emb = self.F.embeddings(RealField(800))[0]
        try:
            N = N.gens_reduced()[0]
        except AttributeError:
            pass
        if emb(x.reduced_norm()).sign() != emb(N).sign():
            x = x * self.non_positive_unit()
        if emb(x.reduced_norm()).sign() != emb(N).sign():
            raise RuntimeError("Error in fix_sign")
        return x

    def unit_negative_at_split_place(self):
        r"""
        An element of the order whose reduced norm is a unit of the base field, negative at the split real place (and
        positive at the ramified ones, as all reduced norms): the first one found by
        :func:`~darmonpoints.qalg.search.search_elements_of_norm`. Cached per group. ``RuntimeError`` if there is
        none. (The old method had a brute-force branch for the Magma backend, not needed: PARI is the only backend.)

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import NFQuaternionGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
            sage: from darmonpoints.qalg.orders import eichler_order
            sage: F.<r> = QuadraticField(5)
            sage: G = NFQuaternionGroup.from_order(eichler_order(QuaternionAlgebra(F, r, -1), 1), compute_presentation=False)
            sage: x = G.unit_negative_at_split_place(); G.F_into_RR(x.reduced_norm()) < 0, G.F.ideal(x.reduced_norm()) == G.F.ideal(1)
            (True, True)
        """
        if "unit_negative" not in self._cache:
            F = self.F
            self.get_archimedean_embedding(200)
            v = self.F_into_RR

            # The reduced norm generates the unit ideal and is negative at v.
            # (The norms of such elements are only determined up to squares of
            # units, so this is tested directly rather than against chosen units.)
            def good(x):
                n = x.reduced_norm()
                return n != 0 and v(n) < 0

            x = _qsearch.search_elements_of_norm(self._order, F(1), good)
            if x is None:
                raise RuntimeError("No element of the order of norm a unit negative at the split place")
            self._cache["unit_negative"] = x
        return self._cache["unit_negative"]

    # ------------------------------------------------------------------ geodesics: mat_list

    def mat_list(self, x1, x2, check_fundom=True, _trace=None):
        r"""
        A list of quaternions `S` such that the geodesic from ``x1`` to ``x2`` is contained in the union of the
        translates `s D` (`s \in S`) of the fundamental domain `D`. The candidates when several sides can be crossed
        are chosen with ``ZZ.random_element`` (the global Sage generator, as the old code). ``_trace`` (a dictionary) is a
        test hook counting the branches taken (``fundom_rep``, ``vertex``, ``single``, ``several``, ``several_distinct``).

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: FuchsianGroup.mat_list.__name__
            'mat_list'
        """
        CC = x1.parent()
        emb = self.get_archimedean_embedding(CC.precision())
        g = self.B.one()
        if check_fundom and not self.is_in_fundom(x1):
            t0, g = self.find_fundom_rep(x1)
            x1, x2 = t0, act_flt(emb(g**-1), x2)
            if _trace is not None:
                _trace["fundom_rep"] = _trace.get("fundom_rep", 0) + 1
        ans = [g]
        while not self.is_in_fundom(x2):
            intersection_candidates = []
            for i, (v1, v2) in enumerate(self.fundamental_domain_data()):
                z = intersect_geodesic_arcs(v1, v2, x1, x2)
                if z is not None:
                    # We take a perturbation of z to avoid boundary problems
                    eps = 10**-4
                    z1, z2 = perturb_point_on_arc(x1, x2, z, eps)
                    if not self.is_in_fundom(z1):
                        z1, z2 = z2, z1
                    if self.is_in_fundom(z1) and not self.is_in_fundom(z2):
                        intersection_candidates.append(((z1, z2), i, (v1, v2)))
            if len(intersection_candidates) == 0:
                # The geodesic leaves the domain through a vertex: continue from the point just past it
                z2 = self._point_past_vertex(x1, x2)
                if z2 is None:
                    raise DomainReductionError("No intersection candidates!!")
                if _trace is not None:
                    _trace["vertex"] = _trace.get("vertex", 0) + 1
                t0, g = self.find_fundom_rep(z2)  # g * t0 = z2
                x1 = t0
                x2 = act_flt(emb(g**-1), x2)
                ans.append(ans[-1] * g)
                continue
            if _trace is not None:
                _trace["several" if len(intersection_candidates) > 1 else "single"] = (
                    _trace.get("several" if len(intersection_candidates) > 1 else "single", 0) + 1
                )
                if len({(c[0][0], c[0][1]) for c in intersection_candidates}) > 1:
                    _trace["several_distinct"] = _trace.get("several_distinct", 0) + 1
            z1, z2 = intersection_candidates[ZZ.random_element(len(intersection_candidates))][0]
            found = False
            for g in self.gquats[1:]:
                t0 = act_flt(emb(g**-1), z2)
                if self.is_in_fundom(t0):
                    if found:
                        raise DomainReductionError("Found more than one!")
                    found = True
                    x1 = t0
                    x2 = act_flt(emb(g**-1), x2)
                    ans.append(ans[-1] * g)
                    break
            if not found:
                raise DomainReductionError("No side pairing moves the geodesic past the side")
        return ans

    def _point_past_vertex(self, x1, x2, eps=10**-4, tol=10**-10):
        r"""
        The point of the geodesic arc from ``x1`` to ``x2`` just past the vertex of the fundamental domain that lies
        on it, or ``None`` if no vertex lies on it (used by :meth:`mat_list` when the geodesic leaves the domain
        through a vertex). The vertex is the one with the smallest `d(x_1, v) + d(v, x_2) - d(x_1, x_2)`, which must
        be below ``tol``; the point is at distance about ``eps`` from it, on the side of ``x2``.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
            sage: CC = ComplexField(100)
            sage: rho = (1 + CC(-3).sqrt()) / 2
            sage: G = FuchsianGroup(); G._fundamental_domain = [rho - 1, rho, CC(0, 10)]
            sage: G._point_past_vertex(CC(0.1, 2), CC(0.2, 3)) is None
            True
        """
        CC = x1.parent()

        def dist(a, b):
            return (1 + (a - b).norm() / (2 * a.imag() * b.imag())).arccosh()

        d12 = dist(x1, x2)
        best = None
        for v in self.fundamental_domain():
            v = CC(v)
            defect = dist(x1, v) + dist(v, x2) - d12
            if best is None or defect < best[0]:
                best = (defect, v)
        if best is None or best[0] > tol:
            return None
        z1, z2 = perturb_point_on_arc(x1, x2, best[1], eps)
        if dist(z1, x2) < dist(z2, x2):
            z1, z2 = z2, z1
        return z2


class NFQuaternionGroup(NFArithGroup, FuchsianGroup):
    r"""
    A Fuchsian group of a quaternion algebra over a number field (the old ``ArithGroup_nf_fuchsian``): the
    quaternion algebra is split at exactly one real place. Layout B only. It is a
    :class:`~darmonpoints.groups.base.NFArithGroup` (arithmetic over `F`) and a :class:`FuchsianGroup` (domain, word
    problem, ``fix_sign``).

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import NFQuaternionGroup
        sage: [c.__name__ for c in NFQuaternionGroup.__mro__[:4]]
        ['NFQuaternionGroup', 'NFArithGroup', 'FuchsianGroup', 'ArithGroup']
    """

    @classmethod
    def from_order(
        cls, order, level=None, grouptype="PSL2", compute_presentation=True, bitprec=128, word_prec=800, seed=None
    ):
        r"""
        The group of the :class:`~darmonpoints.qalg.orders.Order` ``order`` over a number field `F` (as
        :meth:`FuchsianGroup.from_order`; ``level``: an ideal of `F`, default ``order.level``).

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import NFQuaternionGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
            sage: from darmonpoints.qalg.orders import eichler_order
            sage: F.<r> = QuadraticField(5)
            sage: G = NFQuaternionGroup.from_order(eichler_order(QuaternionAlgebra(F, r, -1), 1))
            sage: G.layout, G.F, G.level, G.ngens(), G.ngquats
            ('B', Number Field in r with defining polynomial x^2 - 5 with r = 2.236067977499790?, Fractional ideal (1), 3, 5)
        """
        if order.algebra.F is QQ:
            raise ValueError("the base field is QQ: use FuchsianGroup.from_order")
        G = cls()
        G._init_from_order(order, level, grouptype, compute_presentation, bitprec, word_prec, seed)
        return G

    def _init_from_order(self, order, level, grouptype, compute_presentation, bitprec, word_prec, seed=None):
        F = order.algebra.F
        if F.signature()[1] > 1:
            raise NotImplementedError("At most one complex place!")
        # the arithmetic (set by NFArithGroup._init_nf) and the order data (set by FuchsianGroup)
        self._init_nf(F, order.algebra.B.invariants()[0], order.algebra.B.invariants()[1], 1, grouptype or "PSL2")
        FuchsianGroup._init_from_order(self, order, level, grouptype, compute_presentation, bitprec, word_prec, seed)
