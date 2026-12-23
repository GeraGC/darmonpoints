r"""
Matrix groups (WP 2a3): the successor of ``arithgroup.ArithGroup_rationalmatrix`` and of
``arithgroup_generic.ArithGroup_matrix_generic`` (the congruence subgroups `\Gamma_0(N)` of `SL_2(\ZZ)`).

:class:`MatrixGroup` is a plain class: no Sage coercion framework. Its elements are
:class:`~darmonpoints.groups.element.GroupElement` objects. It implements the parent protocol of
``groups/README.md`` (``F``, ``base_field()``, ``B``, ``discriminant``, ``_grouptype``, ``gens()``, ``gen(i)``,
``Ugens``, ``get_word_rep(q)``, ``get_relation_words()``, ``_is_in_order(q)``, ``get_archimedean_embedding(prec)``);
``embed`` and ``embedding_precision`` are assigned from outside (``BigArithGroup``), never defined here.

**To move to ``groups.base``.** The block marked below holds the members that ``groups.base.ArithGroup`` (WP 2a2)
will provide for every group class: ``base_ring``, ``quaternion_algebra``, ``one``, ``__call__``,
``relation_matrix`` / ``get_relation_matrix``, ``check_word``, ``enumerate_elements``. They are here so that the class
works on its own; once the base exists the block is deleted where the base has the member with the same behaviour.

The three cusp algorithms (:func:`find_matrix_from_cusp`, :func:`compute_cusp_stabiliser`,
:func:`cusp_reduction_table`) are module functions that take the projective line `\mathbb{P}^1(O_F/N)` object; the
class methods call them with Sage's ``P1List(N)`` (the level is an integer). A level that is a number-field ideal
needs a ``P1NFList`` and a lift to `SL_2(O_K)`, which nobody provides yet: the module functions accept them as
arguments (``lift_to_sl2``), and :meth:`MatrixGroup.get_P1List` raises ``NotImplementedError`` for such a level.

Every comparison with the old class is by value, type and exception class (the tests of WP 2a3), with a few named
deviations:

- ``mat_list(debug=True)`` (plotting) raises ``NotImplementedError``;
- ``enumerate_elements(max_length=...)`` stops where the old generator raised ``RuntimeError``;
- ``embed_order``: for an imaginary quadratic field the old code always failed (``IndexError`` from
  ``F.units()``, or ``TypeError`` from a float), the new one raises some exception;
- ``cusp_reduction_table`` prints no progress and does not touch the verbosity level.

EXAMPLES::

    sage: from darmonpoints.groups.matrix import MatrixGroup
    sage: G = MatrixGroup(11, grouptype="PSL2")
    sage: G
    Matrix Arithmetic Group of level = 11
    sage: [g.quaternion_rep.list() for g in G.gens()]
    [[1, 1, 0, 1], [7, -2, 11, -3], [8, -3, 11, -4], [-1, 0, 0, -1]]
    sage: G.get_relation_words()
    [[4, 4]]
    sage: G.get_word_rep(G.B([1, 0, 11, 1]))
    [-2, 3, 2, -3, 1]
"""

from sage.matrix.constructor import Matrix as matrix
from sage.matrix.matrix_space import MatrixSpace
from sage.misc.misc_c import prod
from sage.modular.arithgroup.congroup_gammaH import GammaH_constructor
from sage.modular.arithgroup.congroup_sl2z import SL2Z
from sage.modular.modsym.p1list import P1List, lift_to_sl2z
from sage.modules.free_module_element import free_module_element as vector
from sage.rings.finite_rings.integer_mod_ring import IntegerModRing as Zmod
from sage.rings.infinity import Infinity
from sage.rings.integer import Integer
from sage.rings.integer_ring import Z as ZZ
from sage.rings.padics.factory import Qp
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.qqbar import AA
from sage.rings.rational_field import Q as QQ

from ..core.errors import MatrixGroupError, WordProblemError
from ..core.logging import fwrite
from ..padic.points import is_infinity
from ..padic.roots import our_sqrt
from ..qalg.embeddings import initial_embedding_list, optimal_embeddings, order_and_unit
from ..qalg.splitting import trivial_splitting
from . import relations
from .element import GroupElement
from .hyperbolic import intersect_geodesic_arcs, perturb_point_on_arc
from .words import cantor_diagonal, enumerate_words, multiply_out, syllables_to_tietze, tietze_to_syllables

__all__ = [
    "MatrixGroup",
    "find_matrix_from_cusp",
    "compute_cusp_stabiliser",
    "cusp_reduction_table",
]


def _set_immutable(x):
    # private copy of util.set_immutable (util.py:350)
    try:
        x.set_immutable()
        return x
    except AttributeError:
        return x


def _our_algdep(z, degree, prec=None, algorithm="pari"):
    # private copy of util.our_algdep (util.py:623): not ported anywhere else; used for the line of the output text
    from sage.libs.pari import pari
    from sage.misc.verbose import get_verbose, set_verbose

    if prec is None:
        prec = z.precision_relative()
    field_deg = z.parent().degree()
    p = z.parent().prime()
    pn = p**prec
    R = PolynomialRing(ZZ, names="x")
    RQ = PolynomialRing(QQ, names="y")
    x = R.gen()
    n = degree + 1
    zval = z.valuation()
    ptozval = p**zval
    z /= ptozval
    assert z.valuation() == 0
    r = 1
    M = matrix(ZZ, n + field_deg, field_deg)
    M[0, -1] = 1  # Encodes 1
    unramified = field_deg == 1 or z.parent().absolute_e() == 1
    for k in range(1, degree + 1):
        r *= z
        if field_deg == 1:
            M[k, 0] = ZZ(r.lift()) % pn
        elif unramified:
            for i, u in enumerate(r.polynomial().list()):
                M[k, -1 - i] = ZZ(u) % pn
        else:
            for j, o in enumerate(r.expansion()):
                for i, u in enumerate(o):
                    M[k, -1 - i] += (p**j * u) % pn
    for i in range(field_deg):
        M[n + i, -1 - i] = pn
    verb_lev = get_verbose()
    set_verbose(0)
    if algorithm == "pari":
        K = pari(M.transpose()).matkerint()
        if len(K) == 0:
            set_verbose(verb_lev)
            return R(0)
        tmp = [ZZ(c) for c in K[0]]
    else:
        tmp = M.transpose().right_kernel_matrix().change_ring(ZZ).LLL().row(0)
    set_verbose(verb_lev)
    f = RQ(list(tmp[:n]))(x / ptozval)
    if f.leading_coefficient() < 0:
        f = -f
    ans = R(f.denominator() * f)
    for fact, _ in ans.factor():
        if R(fact)(z).valuation() >= prec:
            return R(fact / fact.content())
    return R(ans / ans.content())


def _our_sqrt_2adic(xx):
    # Private copy of the p = 2 branch of util.our_sqrt (util.py:1177): padic.roots.our_sqrt raises NotImplementedError
    # for p = 2 over extensions, and embed_order must accept p = 2 (inert primes) as the old method did. Used only
    # when the prime is 2. Ported as it is (the Newton loop starts from y = 0, so a first approximation y0 = 0 gives
    # a wrong root, which the final check rejects with an AssertionError, as in the old code).
    from itertools import product

    K = xx.parent()
    if xx == 0:
        return xx
    valp = xx.valuation()
    try:
        eK = K.ramification_index()
    except AttributeError:
        eK = 1
    if valp * eK % 2 != 0:
        raise ValueError("Not a square")
    x = K.uniformizer() ** (-valp) * xx
    try:
        z = K.unramified_generator()
    except AttributeError:
        z = K.gen()
    deg = K.residue_class_field().degree()
    found = False
    for avec in product(range(8), repeat=deg):
        y0 = K(avec[0])
        for a in avec[1:]:
            y0 = y0 * z + K(a)
        if (y0**2 - y0 + (1 - x) / 4).valuation() >= 1:
            found = True
            break
    if found is False:
        raise ValueError("Not a square: %s" % x)
    y, y1 = 0, y0
    while y != y1:
        y, y1 = y1, (y1**2 - (1 - x) / 4) / (2 * y1 - 1)
    y = 2 * y - 1
    ans = K.uniformizer() ** (ZZ(valp / 2)) * y
    if ans**2 != xx:
        raise MatrixGroupError("the square root of %s computed at p = 2 is wrong" % xx)
    return ans


def _sqrt_in_cp(x):
    if x.parent().base_ring().prime() == 2:
        return _our_sqrt_2adic(x)
    return our_sqrt(x)


class MatrixGroup:
    r"""
    The group `\Gamma_0(N)` (or `\Gamma_H(N)` for a level ``(N, nebentypus)``) of `SL_2(\ZZ)` (``"SL2"``) or its
    image in `PSL_2` (``"PSL2"``; in the old presentation `-1` is still a non-trivial element, see below), with the
    presentation from Sage's Farey symbol: the generators are the non-trivial generators of
    ``GammaH_constructor(N, H).farey_symbol()``.

    INPUT:

    - ``level`` -- an integer `N`, or a pair ``(N, nebentypus)``
    - ``grouptype`` -- ``"SL2"``, ``"PSL2"`` (``"GL2"`` and ``"PGL2"`` are turned into these); anything else raises
      :class:`~darmonpoints.core.errors.MatrixGroupError`
    - ``info_magma``, ``magma``, ``compute_presentation``, ``**kwargs`` -- accepted and ignored (no Magma here; the old
      signature is kept)

    EXAMPLES::

        sage: from darmonpoints.groups.matrix import MatrixGroup
        sage: G = MatrixGroup(5, grouptype="PGL2")
        sage: G._grouptype, G.level, G.discriminant
        ('PSL2', 5, 1)
        sage: [g.quaternion_rep.list() for g in G.gens()]
        [[1, 1, 0, 1], [2, -1, 5, -2], [3, -2, 5, -3]]
        sage: G.get_relation_words()
        [[2, 2, 2, 2], [3, 3, 3, 3], [-3, -3, 2, 2]]
        sage: MatrixGroup(5, grouptype="GL3")
        Traceback (most recent call last):
        ...
        MatrixGroupError: grouptype must be 'SL2' or 'PSL2', not 'GL3'
    """

    def __init__(self, level, info_magma=None, grouptype=None, magma=None, compute_presentation=True, **kwargs):
        if grouptype == "PGL2":
            grouptype = "PSL2"
        elif grouptype == "GL2":
            grouptype = "SL2"
        if grouptype not in ["SL2", "PSL2"]:
            raise MatrixGroupError("grouptype must be 'SL2' or 'PSL2', not %r" % (grouptype,))
        self._grouptype = grouptype
        self._compute_presentation = compute_presentation
        self.magma = magma  # kept as an attribute (the old class had it); never used
        self.F = QQ
        self.discriminant = ZZ(1)
        try:
            self.level = ZZ(level)
            self._Gamma0_farey = GammaH_constructor(self.level, 0).farey_symbol()
        except TypeError:
            self.level = ZZ(level[0])
            self.nebentypus = level[1]
            self._Gamma0_farey = GammaH_constructor(self.level, level[1]).farey_symbol()
        self.F_units = []
        self._prec_inf = -1
        self.B = MatrixSpace(QQ, 2, 2)
        self.Ugens = []
        self._gens = []
        self._cache = {}
        temp_relation_words = []
        I = SL2Z([1, 0, 0, 1])
        E = SL2Z([-1, 0, 0, -1])
        minus_one = None
        for i, g in enumerate(self._Gamma0_farey.generators()):
            newg = self.B([g.a(), g.b(), g.c(), g.d()])
            if newg == I:
                continue
            newg.set_immutable()
            self.Ugens.append(newg)
            self._gens.append(GroupElement(self, quaternion_rep=newg, word_rep=[i + 1], check=False))
            if g.matrix() ** 2 == I.matrix():
                temp_relation_words.append([(i, 2)])
                if minus_one is not None:
                    temp_relation_words.append([(i, -1)] + minus_one)
                minus_one = [(i, 1)]
            elif g.matrix() ** 2 == E.matrix():
                temp_relation_words.append([(i, 4)])
                if minus_one is not None:
                    temp_relation_words.append([(i, -2)] + minus_one)
                minus_one = [(i, 2)]
            elif g.matrix() ** 3 == I.matrix():
                temp_relation_words.append([(i, 3)])
            elif g.matrix() ** 3 == E.matrix():
                temp_relation_words.append([(i, 6)])
                if minus_one is not None:
                    temp_relation_words.append([(i, -3)] + minus_one)
                minus_one = [(i, 3)]
            else:
                if g.matrix() ** 24 == I.matrix():
                    raise MatrixGroupError("a generator of finite order not in {2, 3, 4, 6}: %s" % g.matrix())
        self.F_unit_offset = len(self.Ugens)
        if minus_one is not None:
            self.minus_one_long = syllables_to_tietze(minus_one)
        self._relation_words = []
        for rel in temp_relation_words:
            sign = prod((self._gens[g].quaternion_rep ** a for g, a in rel), z=self.B.one())
            if sign == self.B.one() or "P" in self._grouptype:
                self._relation_words.append(syllables_to_tietze(rel))
            else:
                if sign != self.B(-1):
                    raise MatrixGroupError("a relation word multiplies out to %s, not to +-1" % sign)
                newrel = rel + tietze_to_syllables(self.minus_one_long)
                sign = prod((self._gens[g].quaternion_rep ** a for g, a in newrel), z=self.B.one())
                if sign != self.B.one():
                    raise MatrixGroupError("a relation word times minus_one_long is %s, not 1" % sign)
                self._relation_words.append(syllables_to_tietze(newrel))

    def __repr__(self):
        r"""
        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: MatrixGroup(7, grouptype="SL2")
            Matrix Arithmetic Group of level = 7
        """
        return "Matrix Arithmetic Group of level = %s" % (self.level)

    # ------------------------------------------------------------------ the parent protocol

    def base_field(self):
        r"""
        The base field `\QQ`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: MatrixGroup(3, grouptype="SL2").base_field()
            Rational Field
        """
        return self.F

    def gen(self, i):
        r"""
        The ``i``-th generator (0-based).

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: MatrixGroup(3, grouptype="SL2").gen(0).quaternion_rep.list()
            [1, 1, 0, 1]
        """
        return self._gens[i]

    def gens(self):
        r"""
        The generators (a list of :class:`~darmonpoints.groups.element.GroupElement`).

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: len(MatrixGroup(3, grouptype="SL2").gens())
            2
        """
        return self._gens

    def get_relation_words(self):
        r"""
        The relation words (Tietze words in the generators).

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: MatrixGroup(2, grouptype="SL2").get_relation_words()
            [[2, 2, 2, 2]]
        """
        return self._relation_words

    def get_word_rep(self, delta):
        r"""
        A Tietze word of the matrix ``delta`` in the generators (Sage's ``FareySymbol.word_problem``; the word of
        ``-delta`` followed by ``minus_one_long`` if only ``-delta`` has one). The word is checked by multiplying it
        out. Raises :class:`~darmonpoints.core.errors.WordProblemError` if ``delta`` is in neither case, and
        :class:`~darmonpoints.core.errors.WordCheckError` if the checked product is wrong.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(7, grouptype="PSL2")
            sage: d = G.B([1, 0, 7, 1])
            sage: w = G.get_word_rep(d); G.check_word(d, w) == w
            True
            sage: G.get_word_rep(G.B([1, 0, 1, 1]))
            Traceback (most recent call last):
            ...
            ValueError: Matrix ( [1 0]
            [1 1] ) is not in group ( Congruence Subgroup Gamma0(7) )
        """
        try:
            ans = list(self._Gamma0_farey.word_problem(SL2Z(delta.list()), output="standard"))
        except (RuntimeError, AssertionError):
            try:
                ans = list(self._Gamma0_farey.word_problem(SL2Z((-delta).list()), output="standard"))
            except (RuntimeError, AssertionError) as e:
                raise WordProblemError("Delta = %s. Message: %s" % (delta, e))
        tmp = multiply_out(ans, self.Ugens, self.B.one())
        delta = SL2Z(delta.list())
        err = delta * tmp**-1
        I = SL2Z([1, 0, 0, 1])
        E = SL2Z([-1, 0, 0, -1])
        if err == I:
            return self.check_word(delta.matrix(), ans)
        else:
            if err != E:
                raise WordProblemError("the word of %s multiplies out to %s" % (delta, tmp))
            ans = self.minus_one_long + ans
            return self.check_word(delta.matrix(), ans)

    def _is_in_order(self, x):
        r"""
        Whether the matrix ``x`` is integral with lower left entry divisible by the level (and, with a nebentypus,
        upper left entry in it).

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(5, grouptype="SL2")
            sage: G._is_in_order(matrix(QQ, 2, [1, 1, 5, 6])), G._is_in_order(matrix(QQ, 2, [1, 1, 1, 2]))
            (True, False)
        """
        entries = x.list()
        if all([o.denominator() == 1 for o in entries]):
            if entries[2] % self.level == 0:
                if hasattr(self, "nebentypus"):
                    return ZZ(entries[0]) % self.level in self.nebentypus
                else:
                    return True
            else:
                return False
        else:
            return False

    def _quaternion_to_list(self, x):
        r"""
        The entries of ``x``.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: MatrixGroup(5, grouptype="SL2")._quaternion_to_list(matrix(QQ, 2, [1, 2, 3, 4]))
            [1, 2, 3, 4]
        """
        return x.list()

    def get_archimedean_embedding(self, prec=None):
        r"""
        The identity (a matrix group acts through its matrices); ``prec`` is ignored.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: MatrixGroup(5, grouptype="SL2").get_archimedean_embedding(53)(3)
            3
        """
        return lambda x: x

    # ------------------------------------------------------------------ to move to groups.base (begin)

    def base_ring(self):
        r"""
        The base field `\QQ` (the base class will provide it).

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: MatrixGroup(5, grouptype="SL2").base_ring()
            Rational Field
        """
        return self.F

    def quaternion_algebra(self):
        r"""
        The matrix algebra `M_2(\QQ)` (the base class will provide it).

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: MatrixGroup(5, grouptype="SL2").quaternion_algebra()
            Full MatrixSpace of 2 by 2 dense matrices over Rational Field
        """
        return self.B

    def one(self):
        r"""
        The identity (empty word, identity matrix).

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: e = MatrixGroup(5, grouptype="SL2").one(); e.word_rep, e.is_one()
            ([], True)
        """
        return GroupElement(self, word_rep=[], quaternion_rep=self.B.one(), check=False)

    def __call__(self, x):
        r"""
        An element of this group from ``x`` (the port of ``_element_constructor_``): the Python or Sage integer
        ``1`` (the identity), a list (a word), a :class:`GroupElement` of this group (returned as it is, as Sage's
        ``Parent.__call__`` did) or of another group (the word is translated through the word problem), an element of `M_2(\QQ)`, or anything
        with a ``quaternion_rep``. ``0`` and other integers raise (the old code called a missing ``zero()``:
        ``AttributeError``; other integers: ``ValueError``); a free-module element needs the abelianization
        (WP 3a): ``NotImplementedError``.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(5, grouptype="SL2")
            sage: G(1).is_one(), G([1, 1]).quaternion_rep.list(), G(G.B([1, 0, 5, 1])).word_rep
            (True, [1, 2, 0, 1], [2, 3, 1])
        """
        if isinstance(x, (int, Integer)):
            if x == 0:
                return self.zero()  # AttributeError, as in the old class (it has no zero())
            elif x == 1:
                return self.one()
            else:
                raise ValueError("Wrong input")
        if isinstance(x, list):
            return GroupElement(self, word_rep=x, check=False)
        elif isinstance(x, GroupElement):
            if x.parent() is self:
                # Sage's Parent.__call__ returned the element itself (the branch of _element_constructor_ that copied
                # it was never reached)
                return x
            elif not x.has_word_rep:
                return GroupElement(self, quaternion_rep=x.quaternion_rep, word_rep=None, check=False)
            else:
                Gx = x.parent()
                word_rep = sum(
                    (self.get_word_rep(Gx.gen(ZZ(i).abs() - 1).quaternion_rep ** ZZ(i).sign()) for i in x.word_rep), []
                )
                return GroupElement(self, quaternion_rep=x.quaternion_rep, word_rep=word_rep, check=False)
        elif _is_free_module(x.parent()):
            raise NotImplementedError("elements of a free module need the abelianization (WP 3a)")
        elif x.parent() is self.B:
            return GroupElement(self, quaternion_rep=x, check=False)
        else:
            try:
                x = x.quaternion_rep
            except AttributeError:
                pass
            return GroupElement(self, quaternion_rep=x, check=False)

    def relation_matrix(self):
        r"""
        The (abelian) relation matrix: one row per relation word.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: MatrixGroup(5, grouptype="PSL2").relation_matrix()
            [ 0  4  0]
            [ 0  0  4]
            [ 0  2 -2]
        """
        return self._relation_lattice().matrix

    get_relation_matrix = relation_matrix

    def _relation_lattice(self):
        L = self._cache.get("relation_lattice")
        if L is None:
            L = relations.RelationLattice(self.get_relation_words(), len(self.gens()))
            self._cache["relation_lattice"] = L
        return L

    def check_word(self, delta, wd):
        r"""
        ``wd`` if it multiplies out to ``delta`` in the generators, else
        :class:`~darmonpoints.core.errors.WordCheckError`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(5, grouptype="SL2")
            sage: G.check_word(G.B([1, 2, 0, 1]), [1, 1])
            [1, 1]
        """
        return relations.check_word(self, delta, wd)

    def enumerate_elements(self, **kwargs):
        r"""
        The elements (as matrices) given by the words in the generators and their inverses: by increasing length, or
        with ``random=True`` words of random length (Sage's generator ``ZZ.random_element``, gaussian lengths; the
        sequence is the old one under the same seed). With ``max_length`` the generator stops after that length (the
        old one raised ``RuntimeError``).

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(5, grouptype="SL2")
            sage: [m.list() for m in G.enumerate_elements(max_length=1)]
            [[1, 0, 0, 1], [1, 1, 0, 1], [2, -1, 5, -2], [3, -2, 5, -3], [1, -1, 0, 1], [-2, 1, -5, 2], [-3, 2, -5, 3]]
        """
        gens = self.gens()
        Ugens = [o.quaternion_rep for o in gens] + [o.quaternion_rep**-1 for o in gens if o.quaternion_rep != 1]
        ngens = len(Ugens)
        random = kwargs.get("random", False)
        max_length = kwargs.get("max_length", None)
        if random:
            my_iter = (
                [ZZ.random_element(ngens) for _ in range(1 + ZZ.random_element(10, distribution="gaussian").abs())]
                for _ in ZZ
            )
        else:
            my_iter = enumerate_words(range(ngens))
        for v in my_iter:
            if max_length is not None and len(v) > max_length:
                return
            yield prod([Ugens[i] for i in v], self.B.one())

    # ------------------------------------------------------------------ to move to groups.base (end)

    # ------------------------------------------------------------------ fundamental domain

    def fundamental_domain(self):
        r"""
        The vertices ``[10^6 i, rho, rho + 1]`` (`\rho = (-1 + \sqrt{-3})/2`) of the standard fundamental domain of
        `SL_2(\ZZ)`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: MatrixGroup(5, grouptype="SL2").fundamental_domain()[1:]
            [-0.50000000000000000? + 0.866025403784439?*I, 0.50000000000000000? + 0.866025403784439?*I]
        """
        ans = self._cache.get("fundamental_domain")
        if ans is None:
            rho = (-1 + AA(-3).sqrt()) / 2
            ans = [10**6 * AA(-1).sqrt(), rho, rho + 1]
            self._cache["fundamental_domain"] = ans
        return ans

    def fundamental_domain_data(self):
        r"""
        A list of triples ``(v_i, v_{i+1}, g_i)``: the vertices of the fundamental domain `D` and elements `g_i` with
        `(g_i D) \cap D = (v_i, v_{i+1})`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: [g.quaternion_rep.list() for _, _, g in MatrixGroup(5, grouptype="SL2").fundamental_domain_data()]
            [[1, -1, 0, 1], [0, -1, 1, 0], [1, 1, 0, 1]]
        """
        ans = self._cache.get("fundamental_domain_data")
        if ans is None:
            ans = []
            rho = (-1 + AA(-3).sqrt()) / 2
            S = self(matrix(ZZ, 2, 2, [0, -1, 1, 0]))
            T = self(matrix(ZZ, 2, 2, [1, 1, 0, 1]))
            ans.append((Infinity, rho, T**-1))
            ans.append((rho, rho + 1, S))
            ans.append((rho + 1, Infinity, T))
            self._cache["fundamental_domain_data"] = ans
        return ans

    def is_in_fundom(self, t, v0=None):
        r"""
        Whether the point ``t`` of the upper half plane (or infinity) is in the standard fundamental domain
        `|\mathrm{Re}\, t| \le 1/2`, `|t| \ge 1`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(5, grouptype="SL2")
            sage: G.is_in_fundom(CC(0.5, 2)), G.is_in_fundom(CC(0.6, 2)), G.is_in_fundom(Infinity)
            (True, False, True)
        """
        if is_infinity(t):
            return True
        else:
            return 2 * t.real_part().abs() <= 1 and t.norm() >= 1

    def find_fundom_rep(self, tau, v0=None):
        r"""
        ``(t0, g)`` with `g t_0 = \tau` and `t_0` in the fundamental domain (``g`` a matrix over `\ZZ`).

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(5, grouptype="SL2")
            sage: t0, g = G.find_fundom_rep(CC(3.2, 0.5)); g.list(), G.is_in_fundom(t0)
            ([3, -4, 1, -1], True)
        """
        g = matrix(ZZ, 2, 2, [1, 0, 0, 1])
        if hasattr(tau, "norm"):
            nrm = lambda x: x.norm()
        else:
            nrm = lambda x: x**2
        while not self.is_in_fundom(tau, v0):
            t = tau.real_part().floor()
            tau -= t
            if tau.real_part() > 0.5:
                tau -= 1
                g = g * matrix(ZZ, 2, 2, [1, t + 1, 0, 1])
            else:
                g = g * matrix(ZZ, 2, 2, [1, t, 0, 1])
            if nrm(tau) < 1:
                tau = -1 / tau
                g = g * matrix(ZZ, 2, 2, [0, -1, 1, 0])
        return tau, g

    def mat_list(self, x1, x2, v0=None, check_fundom=True, debug=False):
        r"""
        A list of group elements `S` such that the geodesic `(x_1, x_2)` is contained in the union of the translates
        `sD` (`s \in S`) of the standard fundamental domain `D`. The endpoints are first perturbed at random
        (``CC.random_element(0.1)``, as the old code: same seed, same result); the actions are left actions
        (``g.act(x)``). ``debug=True`` (plotting) raises ``NotImplementedError``.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(5, grouptype="SL2")
            sage: set_random_seed(1)
            sage: L = G.mat_list(ComplexField(53)(0.3, 0.7), ComplexField(53)(1.4, 0.2))
            sage: len(L), [type(g).__name__ for g in L][:1]
            (6, ['GroupElement'])
        """
        CC = x1.parent()
        x1 += CC.random_element(0.1) * x1.imag() ** 2
        x2 += CC.random_element(0.1) * x2.imag() ** 2
        if debug:
            raise NotImplementedError("mat_list(debug=True) (plotting) is not ported")
        # We first deal with the case of x1 or x2 being Infinity
        if is_infinity(x1) or is_infinity(x2):
            raise NotImplementedError
        g = 1
        if check_fundom and not self.is_in_fundom(x1):
            t0, g = self.find_fundom_rep(x1)
            x1, x2 = t0, self(g**-1).act(x2)
        # Here we can assume that x1 is in the fundamental domain
        ans = [self(g)]
        while not self.is_in_fundom(x2):
            found = False
            candidate_list = []
            for v1, v2, g in self.fundamental_domain_data():
                z = intersect_geodesic_arcs(v1, v2, x1, x2)
                if z is not None:
                    candidate_list.append((z, g))
            if len(candidate_list) == 0:
                raise MatrixGroupError("mat_list: the geodesic meets no side of the fundamental domain")
            found = False
            for z, g in candidate_list:
                # We take a perturbation of z to avoid boundary problems
                eps = 10**-3
                z1, z2 = perturb_point_on_arc(x1, x2, z, eps)
                if not self.is_in_fundom(z1):
                    z1, z2 = z2, z1
                if not self.is_in_fundom(z1) or self.is_in_fundom(z2):
                    # z is close to a vertex (both perturbed points on the same side of the boundary): handled below
                    # if no other candidate works
                    continue
                t0 = (g**-1).act(z2)
                if self.is_in_fundom(t0):
                    x1 = t0
                    x2 = (g**-1).act(x2)
                    ans.append(ans[-1] * g)
                    found = True
                    break
            if not found:
                # The geodesic leaves the domain so close to a vertex that the point just past the exit lies beyond
                # the neighbouring tile g*D (seen when the geodesic passes through an elliptic point). Take that point
                # (on the side of x2 of the exit, the candidate farthest from x1), reduce it to the domain exactly,
                # h*t0 = z2, and keep both tiles g*D and h*D.
                z, g = max(candidate_list, key=lambda o: (o[0] - x1).abs())
                z1, z2 = perturb_point_on_arc(x1, x2, z, 10**-3)
                if (z1 - x2).abs() < (z2 - x2).abs():
                    z1, z2 = z2, z1
                t0, h = self.find_fundom_rep(z2)
                h = self(h)
                x1, x2 = t0, (h**-1).act(x2)
                prev = ans[-1]
                ans.append(prev * g)
                ans.append(prev * h)
        return ans

    # ------------------------------------------------------------------ p-adic splitting, matrices

    def local_splitting(self, P, prec):
        r"""
        ``((I, J, K), F_to_local)``: the trivial splitting ``I = diag(1, -1)``, ``J = [[0, 1], [1, 0]]``,
        ``K = I J`` over ``Qp(p, prec + 10)`` (``p`` the norm of ``P``, or ``P`` itself), by
        :func:`~darmonpoints.qalg.splitting.trivial_splitting`. As the old ``_compute_padic_splitting`` it also
        stores ``_II``, ``_JJ``, ``_KK`` and ``_prec`` on the group (``BigArithGroup`` reads and deletes them).

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(5, grouptype="SL2")
            sage: (I, J, K), f = G.local_splitting(3, 10)
            sage: I[0, 0], J[0, 1], I.base_ring()
            (1 + O(3^20), 1 + O(3^20), 3-adic Field with capped relative precision 20)
        """
        (II, JJ, KK), F_to_local = trivial_splitting(self.F, P, prec)
        self._II = II
        self._JJ = JJ
        self._KK = KK
        self._prec = prec
        return (self._II, self._JJ, self._KK), F_to_local

    def matrix_to_quaternion(self, x):
        r"""
        The element of `M_2(\QQ)` with the entries of ``x``.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(5, grouptype="SL2")
            sage: G.matrix_to_quaternion(matrix(ZZ, 2, [1, 2, 3, 4])).parent() is G.B
            True
        """
        a, b, c, d = x.list()
        return self.B([a, b, c, d])

    def quaternion_to_matrix(self, x):
        r"""
        The matrix of the element ``x`` (a group element or a matrix of the algebra), in the basis of
        :meth:`matrix_basis`; immutable.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(5, grouptype="SL2")
            sage: m = G.quaternion_to_matrix(G.gen(1)); m, m.is_immutable()
            ((2, 5), True)
        """
        try:
            x = x.quaternion_rep
        except AttributeError:
            pass
        ans = sum((a * b for a, b in zip(list(self.B(x)), self.matrix_basis())))
        _set_immutable(ans)
        return ans

    def matrix_basis(self):
        r"""
        The four matrix units of `M_2(F)`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: [m.list() for m in MatrixGroup(5, grouptype="SL2").matrix_basis()]
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        """
        ans = self._cache.get("matrix_basis")
        if ans is None:
            F = self.F
            M = MatrixSpace(F, 2, 2)
            ans = [M([1, 0, 0, 0]), M([0, 1, 0, 0]), M([0, 0, 1, 0]), M([0, 0, 0, 1])]
            self._cache["matrix_basis"] = ans
        return ans

    # ------------------------------------------------------------------ cusps

    def get_P1List(self):
        r"""
        The projective line `\mathbb{P}^1(\ZZ/N)` (Sage's ``P1List(N)``). A level that is a number-field ideal needs
        a ``P1NFList`` (nobody's work package): ``NotImplementedError``.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: len(MatrixGroup(6, grouptype="SL2").get_P1List())
            12
        """
        ans = self._cache.get("P1List")
        if ans is None:
            N = self.level
            if hasattr(N, "number_field"):
                raise NotImplementedError("number-field levels need p1list_nf (not ported)")
            ans = P1List(N)
            self._cache["P1List"] = ans
        return ans

    def cusp_reduction_table(self):
        r"""
        ``(reduction_table, cusp_set)``, see :func:`cusp_reduction_table`; cached on the group.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: table, cusps = MatrixGroup(6, grouptype="SL2").cusp_reduction_table()
            sage: len(cusps)
            4
        """
        ans = self._cache.get("cusp_reduction_table")
        if ans is None:
            ans = cusp_reduction_table(self.get_P1List())
            self._cache["cusp_reduction_table"] = ans
        return ans

    def find_matrix_from_cusp(self, cusp):
        r"""
        ``(gamma, A)`` for the cusp ``(a, c)``, see :func:`find_matrix_from_cusp`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(6, grouptype="SL2")
            sage: gamma, A = G.find_matrix_from_cusp((1, 3)); gamma[1, 0] % 6
            0
        """
        reduction_table, _ = self.cusp_reduction_table()
        return find_matrix_from_cusp(cusp, self.get_P1List(), reduction_table)

    def compute_cusp_stabiliser(self, cusp_matrix):
        r"""
        Generators of a finite index subgroup of the stabiliser of a cusp, see :func:`compute_cusp_stabiliser`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(6, grouptype="SL2")
            sage: table, cusps = G.cusp_reduction_table()
            sage: [m.list() for m in G.compute_cusp_stabiliser(cusps[0])][0][2] % 6
            0
        """
        return compute_cusp_stabiliser(cusp_matrix, self.get_P1List())

    # ------------------------------------------------------------------ Atkin-Lehner, quadratic orders

    def wp_candidates(self, p, ideal_p, **kwargs):
        r"""
        A generator of candidates for the Atkin-Lehner-like element at ``p``: at level 1 the single matrix
        `[0, -1; p, 0]`; else products `v_1 w v_2` of random elements of the group with the starting matrices `w` of
        Atkin and Li (``initial_wp``: a given starting matrix). The random elements use Sage's generator, as the old
        code; the sequence is the old one under the same seed.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: [m.list() for m in MatrixGroup(1, grouptype="SL2").wp_candidates(5, 5)]
            [[0, -1, 5, 0]]
            sage: set_random_seed(3)
            sage: from itertools import islice
            sage: [m.determinant() for m in islice(MatrixGroup(11, grouptype="SL2").wp_candidates(5, 5), 3)]
            [5, 5, 5]
        """
        initial_wp = kwargs.get("initial_wp")
        if self.level == 1:
            try:
                ans = matrix(QQ, 2, 2, [0, -1, ideal_p.gens_reduced()[0], 0])
            except AttributeError:
                ans = matrix(QQ, 2, 2, [0, -1, ideal_p, 0])
            yield ans
        else:
            # Follow Atkin--Li
            if initial_wp is None:
                p = ideal_p
                m = self.level
                g, w, z = ZZ(p).xgcd(-m)
                ans = matrix(QQ, 2, 2, [p, 1, p * m * z, p * w])
                all_initial = []
                for t in sorted(range(-8, 7)):
                    g, tinv, k = ZZ(t).xgcd(-p * m)
                    if g == 1:
                        new_initial = ans * matrix(QQ, 2, 2, [t, k, p * m, tinv])
                        all_initial.append(new_initial)
            else:
                all_initial = [initial_wp]
            for v1, v2 in cantor_diagonal(self.enumerate_elements(random=True), self.enumerate_elements(random=True)):
                for tmp in all_initial:
                    yield v1 * tmp * v2

    def embed_order(
        self,
        p,
        D,
        prec,
        orientation=None,
        use_magma=True,
        outfile=None,
        return_all=False,
        extra_conductor=1,
        **kwargs,
    ):
        r"""
        An embedding of the order of discriminant ``D * extra_conductor^2`` of `\QQ(\sqrt{D})` into the matrix
        group, with the fixed points in `\mathbb{C}_p`: ``(gamma, tau1)``, or ``(gamma, tau1, tau2)`` with
        ``return_all``. ``use_magma=True`` (the default; no Magma is used) selects the reduced binary quadratic
        forms (one per class) to build the optimal embeddings, also for ``extra_conductor = 1``; ``False`` uses the
        ideal classes (class number one: the companion matrix). Only the first embedding is used.

        The old code failed for every `D < 0` (and for class number > 1 with ``use_magma=False`` and `D < 0`); here
        an exception is raised too. Failures of the helper functions in ``qalg.embeddings`` where ``limits`` used an
        ``assert`` are turned into :class:`~darmonpoints.core.errors.MatrixGroupError`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(11, grouptype="PSL2")
            sage: gamma, tau = G.embed_order(3, 5, 20, outfile="/dev/null")
            sage: gamma.quaternion_rep.charpoly(), tau.parent().degree()
            (x^2 - 3*x + 1, 2)
        """
        M = self.level
        extra_conductor = ZZ(extra_conductor)
        F = self.base_ring()
        t = PolynomialRing(F, names="t").gen()
        K = F.extension(t * t - D, names="beta")
        w = K.maximal_order().ring_generators()[0]
        r0, r1 = w.coordinates_in_terms_of_powers()(K.gen())
        QQp = Qp(p, prec)
        Cp = QQp.extension(w.minpoly(), names="g")
        v0 = K.hom([r0 + r1 * Cp.gen()])
        try:
            W = optimal_embeddings(K, extra_conductor=extra_conductor, use_reduced_forms=use_magma is True)[0]
            OD, u = order_and_unit(K, extra_conductor)
            wD = OD.ring_generators()[0]
            wDvec = w.coordinates_in_terms_of_powers()(wD)
            WD = wDvec[0] + wDvec[1] * W
            tau, gamma = initial_embedding_list(v0, M, WD, orientation, OD, u)[0]
        except (ArithmeticError, ValueError) as e:
            raise MatrixGroupError("embed_order: %s" % e)
        gamma.set_immutable()

        padic_field = kwargs.pop("padic_field", None)
        if padic_field is not None:
            Cp = padic_field

        a, b, c, d = gamma.list()
        DD = _sqrt_in_cp(Cp((a + d) ** 2 - 4))
        tau1 = (Cp(a - d) + DD) / Cp(2 * c)
        tau2 = (Cp(a - d) - DD) / Cp(2 * c)

        fwrite("# gamma_psi = %s" % gamma, outfile)
        fwrite("# tau_psi satisfies %s = 0" % (_our_algdep(tau1, 8).factor()), outfile)
        fwrite("# tau_psi = %s" % tau1, outfile)
        fwrite(
            "# (where {g} satisfies: {defpoly})".format(
                g=Cp._names[0], defpoly=Cp.defining_polynomial(exact=True)
            ),
            outfile,
        )
        if return_all:
            return self(gamma), tau1, tau2
        else:
            return self(gamma), tau1

    def element_of_norm(
        self, N, use_magma=False, return_all=False, radius=None, max_elements=None, force_sign=None
    ):
        r"""
        The matrix `\mathrm{diag}(N, 1)` (or the list of it with ``return_all``); cached on the group by
        ``(N, return_all)`` (the same object is returned every time, as the old cached method did). The other
        arguments are ignored.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: G = MatrixGroup(5, grouptype="SL2")
            sage: G.element_of_norm(3).list(), G.element_of_norm(3, return_all=True)[0].list()
            ([3, 0, 0, 1], [3, 0, 0, 1])
            sage: G.element_of_norm(3) is G.element_of_norm(3)
            True
        """
        key = (N, return_all)
        table = self._cache.setdefault("element_of_norm", {})
        if key not in table:
            candidate = self.B([N, 0, 0, 1])
            _set_immutable(candidate)
            table[key] = [candidate] if return_all else candidate
        return table[key]

    def non_positive_unit(self):
        r"""
        A matrix of determinant `-1` in `GL_2(\ZZ)` (a fresh one each time): `\mathrm{diag}(-1, 1)`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix import MatrixGroup
            sage: MatrixGroup(5, grouptype="SL2").non_positive_unit().list()
            [-1, 0, 0, 1]
        """
        return self.B([-1, 0, 0, 1])


def _is_free_module(parent):
    from sage.modules.free_module import FreeModule_generic

    return isinstance(parent, FreeModule_generic)


# ---------------------------------------------------------------------- the cusp algorithms


def _number_field_of(P):
    N = P.N()
    if hasattr(N, "number_field"):
        return N.number_field()
    return QQ


def find_matrix_from_cusp(cusp, P, reduction_table):
    r"""
    ``(gamma, A)``: ``A`` is the cusp representative (a matrix of the cusp set of the table) of the class of the
    cusp ``(a, c)`` (a pair over `\QQ`, or in the number field of ``P``), and ``gamma = A T g`` where `g` maps the cusp
    to infinity and `T` is the table entry: `\gamma` maps the cusp to the chosen representative.

    INPUT: ``cusp`` -- ``(a, c)``; ``P`` -- ``P1List(N)`` (or ``P1NFList``); ``reduction_table`` -- the first output
    of :func:`cusp_reduction_table` for ``P``.

    EXAMPLES::

        sage: from darmonpoints.groups.matrix import find_matrix_from_cusp, cusp_reduction_table
        sage: P = P1List(6); table, cusps = cusp_reduction_table(P)
        sage: gamma, A = find_matrix_from_cusp((1, 3), P, table); gamma.determinant(), gamma[1, 0] % 6
        (1, 0)
    """
    a, c = cusp
    K = _number_field_of(P)

    # Find a matrix g = [a,b,c,d] in SL2(O_K) such that g * a/c = oo
    # Define (c1:d1) to be the rep in P1(O_K/N) such that (c1:d1) == (c:d).
    if c == 0:  ## case cusp infinity: (a,c) should equal (1,0)
        a = 1
        g = matrix(2, 2, [1, 0, 0, 1])
        c1, d1 = P.normalize(0, 1)
    else:
        if K == QQ:
            g0, d, b = ZZ(a).xgcd(-c)
            if g0 != 1:
                a /= g0
                c /= g0
        else:
            if a.parent() != c.parent():
                raise ValueError("a,c not in the same field.")
            if a.gcd(c) != 1:
                raise ValueError("a,c not coprime.")

            d = next(o for o in K.ideal(c).residues() if a * o - 1 in K.ideal(c))
            b = (a * d - 1) / c

        g = matrix(2, 2, [[d, -b], [-c, a]])  # the inverse
        c1, d1 = P.normalize(c, d)
    if g.determinant() != 1:
        raise MatrixGroupError("find_matrix_from_cusp: the matrix g has determinant %s" % g.determinant())

    A, T = reduction_table[(c1, d1)]
    gamma = A.parent()(A * T * g)
    return gamma, A


def compute_cusp_stabiliser(cusp_matrix, P):
    r"""
    Generators of a finite index subgroup of the stabiliser in `\Gamma_0(N)` of a cusp (in `\QQ` or in an imaginary
    quadratic field): conjugates of the generators `(1, 1; 0, 1)` (and `(1, \alpha; 0, 1)`) of a finite index subgroup
    of the stabiliser of infinity by the matrix ``cusp_matrix`` (as in the cusp set), raised to the least power that
    lies in `\Gamma_0(N)`.

    INPUT: ``cusp_matrix`` -- a matrix of the cusp set; ``P`` -- ``P1List(N)`` (or ``P1NFList``).

    EXAMPLES::

        sage: from darmonpoints.groups.matrix import compute_cusp_stabiliser, cusp_reduction_table
        sage: P = P1List(6); table, cusps = cusp_reduction_table(P)
        sage: all(g[1, 0] % 6 == 0 for c in cusps for g in compute_cusp_stabiliser(c, P))
        True
    """
    if hasattr(P.N(), "number_field"):
        K = P.N().number_field()
        ## Write down generators of a finite index subgroup in Stab_Gamma(infinity)
        infinity_gens = [matrix(K, [[1, 1], [0, 1]]), matrix(K, [[1, K.gen()], [0, 1]])]
        N_ideal = P.N()
    else:
        K = QQ
        infinity_gens = [matrix([[1, 1], [0, 1]])]
        N_ideal = ZZ.ideal(P.N())

    ## Initialise (empty) list of generators of Stab_Gamma(cusp)
    cusp_gens = []

    ## Loop over all the generators of stab at infinity, conjugate into stab at cusp
    for T in infinity_gens:
        T_conj = cusp_matrix * T * cusp_matrix.adjugate()
        gen = T_conj

        ## Now take successive powers until the result is in Gamma_0(N)
        while gen[1][0] not in N_ideal:
            gen *= T_conj

        ## We've found an element in Stab_Gamma(cusp): add to our list of generators
        cusp_gens.append(gen)
    return cusp_gens


def cusp_reduction_table(P, lift_to_sl2=None):
    r"""
    ``(reduction_table, cusp_set)``: a dictionary and the list of cusp representatives (matrices).

    Assumes a finite set surjecting to the cusps (namely `\mathbb{P}^1(O_F/N)`, the object ``P``). Runs through it
    and computes a subset which represents the cusps, and shows how to go from any element of `\mathbb{P}^1(O_F/N)`
    to the chosen equivalent cusp:

    - take a remaining element `C = (c:d)` of `\mathbb{P}^1(O_F/N)`;
    - add this to the set of cusps, declaring it to be our chosen representative;
    - run through every translate `C' = (c':d')` of `C` under the stabiliser of infinity, and remove this translate
      from the set of remaining elements;
    - store the matrix `T` in the stabiliser such that `C' T = C` in the dictionary, with key `C'`.

    The representatives depend on the order in which ``set.pop`` returns the elements. Over `\QQ` the lift to
    `SL_2(\ZZ)` is Sage's ``lift_to_sl2z``; over a number field ``lift_to_sl2`` (called as
    ``lift_to_sl2(N, c, d)``) is required: ``NotImplementedError`` without it.

    EXAMPLES::

        sage: from darmonpoints.groups.matrix import cusp_reduction_table
        sage: table, cusps = cusp_reduction_table(P1List(5)); len(table), len(cusps)
        (6, 2)
    """
    K = _number_field_of(P)
    if K.degree() == 1:
        lift_to_matrix = lambda c, d: lift_to_sl2z(c, d, P.N())
    else:
        if lift_to_sl2 is None:
            raise NotImplementedError("a lift to SL_2(O_K) is needed for a number-field level")
        lift_to_matrix = lambda c, d: lift_to_sl2(P.N(), c, d)

    ## Put all the points of P^1(O_F/N) into a list; these will corr. to our dictionary keys
    remaining_points = set(list(P)) if K == QQ else set([c.tuple() for c in P])
    reduction_table = {}
    cusp_set = []

    ## Loop over all points of P^1(O_F/N)
    while len(remaining_points) > 0:
        ## Pick a new cusp representative
        c = remaining_points.pop()
        ## Represent the cusp as a matrix, add to list of cusps, and add to dictionary
        new_cusp = matrix(2, 2, lift_to_matrix(c[0], c[1]))
        new_cusp.set_immutable()
        cusp_set.append(new_cusp)
        reduction_table[c] = (new_cusp, matrix(2, 2, 1))  ## Set the value to I_2
        ## Now run over the whole orbit of this point under the stabiliser at infinity.
        ## For each elt of the orbit, explain how to reduce to the chosen cusp.

        ## Run over lifts of elements of O_F/N:
        if K == QQ:
            residues = Zmod(P.N())
            units = [1, -1]
        else:
            residues = P.N().residues()
            units = K.roots_of_unity()

        for hh in residues:
            h = K(hh)  ## put into the number field
            ## Run over all finite order units in the number field
            for u in units:
                ## Now have the matrix (u,h; 0,u^-1). Compute the action of this matrix on c
                new_c = P.normalize(u * c[0], u**-1 * c[1] + h * c[0])
                if K != QQ:
                    new_c = new_c.tuple()
                if new_c not in reduction_table:
                    ## We've not seen this point before! But it's equivalent to c, so kill it!
                    ## (and also store the matrix we used to get to it)
                    remaining_points.remove(new_c)
                    T = matrix(2, 2, [u, h, 0, u**-1])  ## we used this matrix to get from c to new_c
                    reduction_table[new_c] = (new_cusp, T)  ## update dictionary with the new_c + the matrix
                    if K != QQ:
                        if P.normalize(*(vector(c) * T)).tuple() != new_c:  ## sanity check
                            raise MatrixGroupError("cusp_reduction_table: inconsistent normalisation")
                    else:
                        if P.normalize(*(vector(c) * T)) != new_c:  ## sanity check
                            raise MatrixGroupError("cusp_reduction_table: inconsistent normalisation")
    return reduction_table, cusp_set
