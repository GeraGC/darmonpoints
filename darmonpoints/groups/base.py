r"""
The base class of the arithmetic groups (WP 2a2, part i): successor of ``arithgroup_generic.ArithGroup_generic``.

:class:`ArithGroup` is the common interface of the groups of ``groups`` (Fuchsian groups of quaternion algebras;
later the matrix and Kleinian groups). It is a plain Python class (no Sage parent, no coercion). It satisfies the
parent protocol of :mod:`darmonpoints.groups.element` and owns, per group object, the two caches that the old group
classes could not share between calls (author decisions 6a and 6e):

- **one** :class:`~darmonpoints.groups.relations.RelationLattice`, built on first use by :meth:`relation_lattice`
  from the relation words and the number of generators and never rebuilt (``_lattice_builds`` counts the builds);
  :meth:`relation_matrix`, :meth:`calculate_weight_zero_word`, :meth:`decompose_into_commutators`,
  :meth:`is_trivial_in_abelianization` use it. The relation words are fixed: they are stored as a tuple of tuples
  and :meth:`get_relation_words` returns a fresh list of lists, so that no caller can desynchronise the lattice;
  assigning ``G._relation_words`` rebuilds the tuple and drops the lattice;
- the set ``failed_actions`` of the pairs (matrix space, point space) for which ``matrix * x`` raised ``TypeError``;
  ``GroupElement.act`` reads it from the parent when its caller gives no memo.

Both are attributes of the object (no module state): two groups never share them.

A subclass sets, before use: ``F`` (the base field), ``B`` (the quaternion algebra), ``discriminant``, ``level``,
``_grouptype``, ``Ugens`` (the quaternions of the generators), ``_gens`` (the generators, as elements),
``_relation_words`` and the order data through :meth:`_set_order` (the Sage order ``O``, its ``Z``-basis, its
:class:`~darmonpoints.qalg.orders.Order`), and implements ``get_word_rep(q)``.

The members that were in ``ArithGroup_generic`` and are here under the same names: ``base_field``, ``base_ring``,
``quaternion_algebra``, ``one``, ``__call__`` (the old ``_element_constructor_``), ``gen``, ``gens``,
``get_relation_words``, ``get_relation_matrix`` (alias ``relation_matrix``), ``check_word``,
``calculate_weight_zero_word``, ``decompose_into_commutators``, ``_calculate_relation``, ``enumerate_elements``,
``_get_O_basis``, ``_get_basis_invmat``, ``_quaternion_to_list``, ``_is_in_order``, ``_denominator``,
``_denominator_valuation``, ``order_discriminant`` (``_is_in_order`` and the denominators use the inverse matrix of the
basis, as the old code, rather than ``Order.contains`` / ``Order.denominator``: same values, faster; ``_order`` is the
:class:`~darmonpoints.qalg.orders.Order` for the qalg-facing methods of part ii). Not here: ``abelianization``, ``find_bounding_cycle`` (3a),
the Magma helpers (discarded). ``get_hecke_reps`` (a callable object with ``set_cache``), ``get_hecke_data`` and ``get_hecke_ti``
are delegations to :mod:`darmonpoints.groups.hecke_reps` (WP 2c part ii).

Cached state and its keys (all per object, plain dictionaries; no ``cached_method``): ``_cache["invmat"]`` (the
inverse of the matrix of the basis of the order, one entry), ``failed_actions``, ``_lattice``,
``_cache["hecke_ti", gk1, gamma, l, use_magma, reps, embedding, conservative]`` (the arguments of ``get_hecke_ti``, as
the old ``cached_method``) and ``_cache["hecke_data", ell, reps, g0]``; these two are not pickled.

EXAMPLES::

    sage: from darmonpoints.groups.base import ArithGroup
    sage: from darmonpoints.groups.element import GroupElement
    sage: G = ArithGroup(); G._gens = []
    sage: G.failed_actions
    set()
    sage: G.get_relation_words()
    []
    sage: G.relation_lattice() is G.relation_lattice()
    True
"""

from itertools import product

from sage.arith.functions import lcm
from sage.matrix.constructor import Matrix as matrix
from sage.misc.misc_c import prod
from sage.misc.verbose import verbose
from sage.modules.free_module import FreeModule_generic
from sage.modules.free_module_element import vector
from sage.rings.integer import Integer
from sage.rings.integer_ring import Z as ZZ
from sage.rings.padics.factory import Qp
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import Q as QQ

from ..core.errors import EmbeddingError
from ..core.logging import fwrite
from ..fields.numfield import find_the_unit_of, module_generators
from ..qalg import embeddings as _qemb
from ..qalg import search as _qsearch
from ..qalg.orders import Order, maximal_order
from ._algdep import our_algdep
from .element import GroupElement
from . import hecke_reps as _hecke
from .relations import (
    RelationLattice,
    calculate_relation,
    calculate_weight_zero_word,
    check_word,
    decompose_into_commutators,
    weight_in_relation_lattice,
)
from .words import cantor_diagonal, enumerate_words

__all__ = ["ArithGroup", "NFArithGroup"]


class ArithGroup:
    r"""
    Abstract arithmetic group of a quaternion algebra (see the module docstring).

    EXAMPLES::

        sage: from darmonpoints.groups.base import ArithGroup
        sage: G = ArithGroup()
        sage: G._relation_words = [[1, 1], [2, 2, 2]]
        sage: G.get_relation_words()
        [[1, 1], [2, 2, 2]]
        sage: G._relation_words
        ((1, 1), (2, 2, 2))
        sage: G.get_relation_words().append([3])   # a copy: the group does not change
        sage: G.get_relation_words()
        [[1, 1], [2, 2, 2]]
    """

    element_class = GroupElement

    def __init__(self):
        self.failed_actions = set()
        self._lattice = None
        self._lattice_builds = 0
        self._rel_words = ()
        self._cache = {}
        self.QA = None  # the qalg algebra (with its PARI data), set with the order
        self._order = None  # the qalg Order

    # ---- relation words and the cached lattice ----

    @property
    def _relation_words(self):
        return self._rel_words

    @_relation_words.setter
    def _relation_words(self, words):
        self._rel_words = tuple(tuple(w) for w in words)
        self._lattice = None  # the lattice is rebuilt on first use: it can never disagree with the words

    def get_relation_words(self):
        r"""
        The relation words (Tietze words), as a new list of lists.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G._relation_words = [[1, -2]]
            sage: G.get_relation_words()
            [[1, -2]]
        """
        return [list(w) for w in self._rel_words]

    def relation_lattice(self):
        r"""
        The :class:`~darmonpoints.groups.relations.RelationLattice` of the group, built on the first call (from the
        relation words and the number of generators) and reused by every later call.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G._relation_words = [[1, 1], [2, 2, 2]]
            sage: G._gens = [None, None]
            sage: L = G.relation_lattice()
            sage: L is G.relation_lattice(), G._lattice_builds
            (True, 1)
        """
        if self._lattice is None:
            self._lattice = RelationLattice(self.get_relation_words(), len(self.gens()))
            self._lattice_builds += 1
        return self._lattice

    def relation_matrix(self):
        r"""
        The (abelian) relation matrix (one row per relation word, one column per generator).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G._relation_words = [[1, 1], [2, 2, 2]]
            sage: G._gens = [None, None]
            sage: G.relation_matrix()
            [2 0]
            [0 3]
        """
        return self.relation_lattice().matrix

    def get_relation_matrix(self):
        r"""
        Alias of :meth:`relation_matrix` (the name of the old class).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G._relation_words = [[1, -2]]
            sage: G._gens = [None, None]
            sage: G.get_relation_matrix()
            [ 1 -1]
        """
        return self.relation_matrix()

    def check_word(self, delta, wd):
        r"""
        Check that the word ``wd`` multiplies out to ``delta`` (``WordCheckError``, an ``AssertionError``, if not).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: from darmonpoints.groups.element import GroupElement
            sage: G = ArithGroup(); G.B = MatrixSpace(QQ, 2)
            sage: G._gens = [GroupElement(G, word_rep=[1], quaternion_rep=matrix(QQ, 2, [1, 1, 0, 1]))]
            sage: G.check_word(matrix(QQ, 2, [1, 2, 0, 1]), [1, 1])
            [1, 1]
        """
        return check_word(self, delta, wd)

    def _calculate_relation(self, wt, separated=False):
        r"""
        The word (or list of ``(multiplicity, relation)`` pairs if ``separated``) made of relation words and their
        inverses whose weight is ``-wt`` (as the old method: it is appended to a word of weight ``wt`` to make the
        weight zero). ``ValueError`` if ``wt`` is not in the lattice; ``[]`` if there are no relators.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G._relation_words = [[1, 1], [2, 2, 2]]
            sage: G._gens = [None, None]
            sage: G._calculate_relation([0, 3])
            [-2, -2, -2]
            sage: from darmonpoints.groups.words import get_weight_vector
            sage: get_weight_vector(G._calculate_relation([2, -3]), 2)
            [-2, 3]
        """
        return calculate_relation(self.relation_lattice(), wt, separated)

    def calculate_weight_zero_word(self, xlist, separated=False):
        r"""
        A word of weight zero for the formal combination ``xlist`` of group elements, appending the relations
        needed (see :func:`~darmonpoints.groups.relations.calculate_weight_zero_word`); uses the cached lattice.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: from darmonpoints.groups.element import GroupElement
            sage: G = ArithGroup(); G._relation_words = [[1, 1]]
            sage: G.B = MatrixSpace(QQ, 2)
            sage: G._gens = [GroupElement(G, word_rep=[1], quaternion_rep=matrix(QQ, 2, [0, 1, -1, 0]))]
            sage: g = G.gen(0)
            sage: G.calculate_weight_zero_word([(g, 2), (g, -2)])
            [1, 1, -1, -1]
        """
        return calculate_weight_zero_word(self, xlist, separated=separated, lattice=self.relation_lattice())

    def decompose_into_commutators(self, gamma, n=1):
        r"""
        ``gamma^n`` (of weight zero) as a list of commutator pairs (see
        :func:`~darmonpoints.groups.relations.decompose_into_commutators`); uses the cached lattice.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G._relation_words = []
            sage: G._gens = []
            sage: G.relation_lattice().matrix.nrows()
            0
        """
        return decompose_into_commutators(self, gamma, n, lattice=self.relation_lattice())

    def is_trivial_in_abelianization(self, g):
        r"""
        Whether the element ``g`` is trivial in the abelianization (its weight vector lies in the relation
        lattice); uses the cached lattice.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: from darmonpoints.groups.element import GroupElement
            sage: G = ArithGroup(); G._relation_words = [[1, 1], [2, 2, 2]]
            sage: G._gens = [None, None]
            sage: [G.is_trivial_in_abelianization(GroupElement(G, word_rep=w)) for w in ([1, 1], [2], [2, 2, 2])]
            [True, False, True]
        """
        return weight_in_relation_lattice(self.relation_lattice(), g.word_rep)

    # ---- elements ----

    def base_field(self):
        r"""
        The base field `F` of the quaternion algebra.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G.F = QQ
            sage: G.base_field(), G.base_ring()
            (Rational Field, Rational Field)
        """
        return self.F

    def base_ring(self):
        r"""
        The base field (as :meth:`base_field`).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G.F = QQ
            sage: G.base_ring()
            Rational Field
        """
        return self.F

    def quaternion_algebra(self):
        r"""
        The quaternion algebra `B`.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G.B = QuaternionAlgebra(6)
            sage: G.quaternion_algebra()
            Quaternion Algebra (-1, 3) with base ring Rational Field
        """
        return self.B

    def gen(self, i):
        r"""
        The ``i``-th generator (0-based).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G._gens = ["a", "b"]
            sage: G.gen(1), G.gens(), G.ngens()
            ('b', ['a', 'b'], 2)
        """
        return self._gens[i]

    def gens(self):
        r"""
        The list of generators (elements of :attr:`element_class`).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G._gens = ["a"]
            sage: G.gens()
            ['a']
        """
        return self._gens

    def ngens(self):
        r"""
        The number of generators.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G._gens = ["a", "b", "c"]
            sage: G.ngens()
            3
        """
        return len(self._gens)

    def an_element(self):
        r"""
        The first generator (the old ``_an_element_``).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G._gens = ["a"]
            sage: G.an_element()
            'a'
        """
        return self.gen(0)

    def one(self):
        r"""
        The identity: the empty word and ``B.one()``.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G.B = QuaternionAlgebra(6)
            sage: g = G.one(); g.word_rep, g.quaternion_rep, type(g).__name__
            ([], 1, 'GroupElement')
        """
        return self.element_class(self, word_rep=[], quaternion_rep=self.B.one(), check=False)

    def __call__(self, x):
        r"""
        The element of the group given by ``x`` (the old ``_element_constructor_``, same accepted inputs):

        - ``1``: the identity; ``0`` and a free-module element: ``NotImplementedError`` (the old code called the
          missing methods ``zero`` and ``abelianization``); another integer: ``ValueError``;
        - a list: the element with that word;
        - an element of this group: a copy (with its word, if it has one); an element of another group: with its
          quaternion, and, when it has a word, a word of ours (the word problem applied to its generators);
        - a quaternion (an element of ``B``) or a matrix: the element with that quaternion.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G.B = QuaternionAlgebra(6)
            sage: G(1).word_rep, G([1, 2]).word_rep
            ([], [1, 2])
            sage: G(2)
            Traceback (most recent call last):
            ...
            ValueError: Wrong input
            sage: G(0)
            Traceback (most recent call last):
            ...
            NotImplementedError: ...
        """
        # NOTE: sage integers are not python ints, so both have to be caught here (as in the old code)
        if isinstance(x, (int, Integer)):
            if x == 0:
                raise NotImplementedError("the zero element does not exist (the old code called a missing zero())")
            elif x == 1:
                return self.one()
            else:
                raise ValueError("Wrong input")
        if isinstance(x, list):
            return self.element_class(self, word_rep=x, check=False)
        elif hasattr(x, "has_word_rep") and hasattr(x, "quaternion_rep"):  # a group element, of ours or of another group
            if x.parent() is self:
                word_rep = x.word_rep if x.has_word_rep else None
                return self.element_class(self, quaternion_rep=x.quaternion_rep, word_rep=word_rep, check=False)
            elif not x.has_word_rep:
                return self.element_class(self, quaternion_rep=x.quaternion_rep, word_rep=None, check=False)
            else:
                Gx = x.parent()
                word_rep = sum(
                    (self.get_word_rep(Gx.gen(ZZ(i).abs() - 1).quaternion_rep ** ZZ(i).sign()) for i in x.word_rep),
                    [],
                )
                return self.element_class(self, quaternion_rep=x.quaternion_rep, word_rep=word_rep, check=False)
        elif isinstance(x.parent(), FreeModule_generic):
            raise NotImplementedError(
                "elements of the abelianization are converted by the abelianization of the group (WP 3a)"
            )
        elif x.parent() is self.B:
            return self.element_class(self, quaternion_rep=x, check=False)
        else:
            try:
                x = x.quaternion_rep
            except AttributeError:
                pass
            return self.element_class(self, quaternion_rep=x, check=False)

    def enumerate_elements(self, **kwargs):
        r"""
        A generator of elements (quaternions) of the group: products of the generators and their inverses, by
        increasing word length (``random=False``, the default), or random words (``random=True``, drawn from the
        Sage random number generator exactly as the old code did, so that the same ``set_random_seed`` gives the
        same elements). ``max_length`` bounds the word length; at the bound the generator stops (the old
        generator ended in a ``RuntimeError``, by a ``raise StopIteration`` inside a generator: PEP 479).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: from darmonpoints.groups.element import GroupElement
            sage: G = ArithGroup(); G.B = MatrixSpace(QQ, 2)
            sage: G._gens = [GroupElement(G, word_rep=[1], quaternion_rep=matrix(QQ, 2, [1, 1, 0, 1]))]
            sage: [q.list() for q in G.enumerate_elements(max_length=2)]
            [[1, 0, 0, 1], [1, 1, 0, 1], [1, -1, 0, 1], [1, 2, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1], [1, -2, 0, 1]]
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

    # ---- the order ----

    def _set_order(self, O, basis, order, order_discriminant):
        r"""
        Record the order: ``O`` (the Sage quaternion order), ``basis`` (its ``Z``-basis, a list of quaternions: the
        basis that :meth:`_get_O_basis` and :meth:`_quaternion_to_list` refer to), ``order`` (a
        :class:`~darmonpoints.qalg.orders.Order`, used for membership and denominators) and
        ``order_discriminant`` (what :meth:`order_discriminant` returns).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G._set_order("O", [1, 2], "order", 7)
            sage: G.O, G._get_O_basis(), G.order_discriminant()
            ('O', [1, 2], 7)
        """
        self.O = O
        self._O_basis = tuple(basis)
        self._order = order
        self._order_discriminant = order_discriminant
        self._cache.pop("invmat", None)

    def _get_O_basis(self):
        r"""
        The `\ZZ`-basis of the order (a new list of quaternions).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G._set_order(None, [1, 2], None, 7)
            sage: G._get_O_basis()
            [1, 2]
        """
        return list(self._O_basis)

    def order_discriminant(self):
        r"""
        The discriminant of the order, in the type of the group's data (an ideal of `\ZZ` for a stored group, an
        integer for a group built by PARI).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G._set_order(None, [], None, ZZ.ideal(6))
            sage: G.order_discriminant()
            Principal ideal (6) of Integer Ring
        """
        return self._order_discriminant

    def _get_basis_invmat(self):
        r"""
        The inverse of the matrix whose columns are the coordinates (over `\QQ`, 4 per degree) of the basis of
        the order.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: B = QuaternionAlgebra(6)
            sage: G = ArithGroup(); G.F = QQ; G.B = B
            sage: G._set_order(None, [B(1), B.gen(0), B.gen(1), B.gen(2)], None, 6)
            sage: G._get_basis_invmat() == 1
            True
        """
        if "invmat" not in self._cache:
            n = 4 * self.F.degree()
            rows = [[u for o in elt.coefficient_tuple() for u in o.list()] for elt in self._get_O_basis()]
            self._cache["invmat"] = matrix(QQ, n, n, rows).transpose().inverse()
        return self._cache["invmat"]

    def _quaternion_to_list(self, x):
        r"""
        The coordinates of ``x`` in the basis of the order.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: B = QuaternionAlgebra(6)
            sage: G = ArithGroup(); G.F = QQ; G.B = B
            sage: G._set_order(None, [B(1), B.gen(0), B.gen(1), B.gen(2)], None, 6)
            sage: G._quaternion_to_list(B([1, 2, 3, 4]))
            [1, 2, 3, 4]
        """
        return (self._get_basis_invmat() * matrix(QQ, 4 * self.F.degree(), 1, self._flat(x))).list()

    def _flat(self, x):
        return [u for o in x.coefficient_tuple() for u in (o.list() if self.F is not QQ else [o])]

    def _is_in_order(self, x):
        r"""
        Whether the quaternion ``x`` lies in the order: its coordinates in the basis of the order are integers (the
        formula of the old code, kept for speed: ``self._order.contains`` solves a linear system at every call and
        gives the same answer, which the tests compare).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra as QA
            sage: from darmonpoints.qalg.orders import maximal_order
            sage: Q = QA(QQ, -1, 3); O = maximal_order(Q)
            sage: G = ArithGroup(); G.F = QQ; G.B = Q.B; G._set_order(None, O.basis(), O, 6)
            sage: G._is_in_order(Q.B.gen(0)), G._is_in_order(Q.B.gen(0) / 5)
            (True, False)
        """
        return all(c.denominator() == 1 for c in self._quaternion_to_list(x))

    def _denominator(self, x):
        r"""
        The least positive integer `d` with `d x` in the order.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra as QA
            sage: from darmonpoints.qalg.orders import maximal_order
            sage: Q = QA(QQ, -1, 3); O = maximal_order(Q)
            sage: G = ArithGroup(); G.F = QQ; G.B = Q.B; G._set_order(None, O.basis(), O, 6)
            sage: G._denominator(Q.B.gen(0) / 6)
            6
        """
        return lcm([ZZ(c.denominator()) for c in self._quaternion_to_list(x)])

    def _denominator_valuation(self, x, l):
        r"""
        The valuation at `l` of :meth:`_denominator` (the maximum, over the coordinates, of the valuation of the
        denominator).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra as QA
            sage: from darmonpoints.qalg.orders import maximal_order
            sage: Q = QA(QQ, -1, 3); O = maximal_order(Q)
            sage: G = ArithGroup(); G.F = QQ; G.B = Q.B; G._set_order(None, O.basis(), O, 6)
            sage: G._denominator_valuation(Q.B.gen(0) / 12, 2)
            2
        """
        return max(c.denominator().valuation(l) for c in self._quaternion_to_list(x))

    # ---- elements of given norm, units, Atkin-Lehner candidates ----

    def _basis_order(self):
        r"""
        The :class:`~darmonpoints.qalg.orders.Order` whose ``basis()`` is exactly the ``Z``-basis :meth:`_get_O_basis`
        (the enumerations of the old code run over that basis, in that order; for a stored group it is not the echelon
        basis of ``self._order``).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra as QA
            sage: from darmonpoints.qalg.orders import maximal_order
            sage: Q = QA(QQ, -1, 3); O = maximal_order(Q)
            sage: G = ArithGroup(); G.F = QQ; G.B = Q.B; G.QA = Q; G._set_order(None, O.basis()[::-1], O, 6)
            sage: G._basis_order().basis() == O.basis()[::-1], G._basis_order() is G._basis_order()
            (True, True)
        """
        if "basis_order" not in self._cache:
            basis = self._get_O_basis()
            if self._order is not None and list(self._order.basis()) == basis:
                order = self._order
            else:
                QA = self.QA
                if QA is None:
                    raise NotImplementedError("this group has no qalg algebra (no PARI data): no order to enumerate")
                order = Order(QA, matrix(QQ, [QA.to_basis(b) for b in basis]).transpose())
            self._cache["basis_order"] = order
        return self._cache["basis_order"]

    def fix_sign(self, x, N):
        r"""
        ``x`` times a unit of the order, if needed, so that the sign of its reduced norm at the split real place is
        the one required (see ``FuchsianGroup.fix_sign``; the old ``_fix_sign``). Defined by the Fuchsian groups.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: ArithGroup().fix_sign(1, 1)
            Traceback (most recent call last):
            ...
            NotImplementedError: ...
        """
        raise NotImplementedError("%s has no fix_sign" % type(self).__name__)

    def element_of_norm(self, N, use_magma=True, return_all=False, radius=-1, max_elements=-1, force_sign=None):
        r"""
        An element of the order of reduced norm ``N`` (over `\QQ`; the number-field version is
        :meth:`NFArithGroup.element_of_norm`).

        - ``use_magma=True`` (the old default; no Magma is used any more) is the PARI search of
          :func:`darmonpoints.qalg.search.element_of_norm` (an element whose reduced norm generates `(N)`), then
          ``fix_sign`` if ``force_sign`` (default: unless the group is projective, ``"P"`` in the group type);
          ``radius``, ``max_elements`` and ``force_sign`` are used only by the other branch (``force_sign`` is
          ignored there, as in the old code);
        - ``use_magma=False`` is the long enumeration over the `\ZZ`-basis of the order
          (:func:`darmonpoints.qalg.search.enumerate_elements_of_norm`): the first element of reduced norm exactly
          ``N`` found, or with ``return_all`` the list of those found (at most ``max_elements``, boxes up to size
          ``radius``). When nothing is found within ``radius`` it raises ``SearchExhaustedError`` (a
          ``RuntimeError``, as the old ``RuntimeError("Not found")``).

        The answer is cached per group object, keyed on **all** the arguments (the old cache was keyed on ``N``,
        ``return_all`` and ``max_elements`` only, so that a second call with another ``use_magma``, ``radius`` or
        ``force_sign`` returned the first answer: named deviation). A list is returned as a fresh copy.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra as QA
            sage: from darmonpoints.qalg.orders import maximal_order
            sage: Q = QA(QQ, -1, -1); O = maximal_order(Q)
            sage: G = ArithGroup(); G.F = QQ; G.B = Q.B; G.QA = Q; G._grouptype = "PSL2"; G._set_order(None, O.basis(), O, 2)
            sage: G.element_of_norm(5, use_magma=False).reduced_norm()
            5
            sage: [x.reduced_norm() for x in G.element_of_norm(5, use_magma=False, return_all=True, max_elements=2)]
            [5, 5]
        """
        N = ZZ(N)
        key = ("element_of_norm", N, use_magma, return_all, radius, max_elements, force_sign)
        if key not in self._cache:
            if force_sign is None:
                force_sign = "P" not in self._grouptype
            if use_magma:
                candidate = _qsearch.element_of_norm(self._order, N)
                if force_sign:
                    candidate = self.fix_sign(candidate, N)
                ans = [candidate] if return_all else candidate
            else:
                verbose("Doing long enumeration...")
                ans = _qsearch.enumerate_elements_of_norm(
                    self._basis_order(), N, radius=radius, max_elements=max_elements, return_all=return_all
                )
            self._cache[key] = ans
        ans = self._cache[key]
        return list(ans) if return_all else ans

    def non_positive_unit(self, radius=-1):
        r"""
        An element of reduced norm `-1` of the order, by enumeration over the `\ZZ`-basis (boxes of size `M`, up to
        ``radius``; ``None`` if none is found within ``radius``; with ``radius=-1`` the search does not stop). Cached
        per group and ``radius`` (the old cache ignored ``radius``: named deviation).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra as QA
            sage: from darmonpoints.qalg.orders import maximal_order
            sage: Q = QA(QQ, 2, 3); O = maximal_order(Q)   # (2, 3) is ramified at 2, 3 (and not at infinity): norm -1 exists
            sage: G = ArithGroup(); G.F = QQ; G.B = Q.B; G.QA = Q; G._set_order(None, O.basis(), O, 6)
            sage: G.non_positive_unit(radius=1) is None
            True
        """
        key = ("non_positive_unit", radius)
        if key not in self._cache:
            v = self._get_O_basis()
            verbose("Doing long enumeration...")
            ans = None
            M = 0
            while M != radius and ans is None:
                M += 1
                for a0, an in product(range(M), product(range(-M + 1, M), repeat=len(v) - 1)):
                    candidate = self.B(sum(ai * vi for ai, vi in zip([a0] + list(an), v)))
                    if candidate.reduced_norm() == -1:
                        ans = candidate
                        break
            self._cache[key] = ans
        return self._cache[key]

    def wp_candidates(self, p, ideal_p, **kwargs):
        r"""
        The generator of candidates for the Atkin-Lehner element at `p` (the old ``generate_wp_candidates``):
        the products `v_1 t v_2`, with `t` the initial elements of norm ``ideal_p`` (one, from
        :meth:`element_of_norm`) and `(v_1, v_2)` running over the pairs of :meth:`enumerate_elements` in the
        Cantor-diagonal order. ``RuntimeError`` (at the first ``next``) if no initial element is found.

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: from darmonpoints.groups.element import GroupElement
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra as QA
            sage: from darmonpoints.qalg.orders import maximal_order
            sage: Q = QA(QQ, -1, -1); O = maximal_order(Q)
            sage: G = ArithGroup(); G.F = QQ; G.B = Q.B; G.QA = Q; G._grouptype = "PSL2"; G._set_order(None, O.basis(), O, 2)
            sage: G._gens = [GroupElement(G, word_rep=[1], quaternion_rep=Q.B.gen(0))]
            sage: x = next(G.wp_candidates(5, 5)); x.reduced_norm()
            5
        """
        if self.F == QQ:
            all_elts = self.element_of_norm(ideal_p, use_magma=False, return_all=True, radius=-1, max_elements=1)
        else:
            all_elts = self.element_of_norm(
                ideal_p.gens_reduced()[0], use_magma=True, return_all=True, radius=-1, max_elements=1
            )
        all_initial = all_elts
        if len(all_initial) == 0:
            raise RuntimeError("Found no initial candidates for wp")
        verbose("Found %s initial candidates for wp" % len(all_initial))
        verbose("Initial candidates: %s" % all_initial)
        for v1, v2 in cantor_diagonal(self.enumerate_elements(), self.enumerate_elements()):
            for tmp in all_initial:
                yield v1 * tmp * v2

    # ---- Hecke representatives (WP 2c part ii: the functions are in groups/hecke_reps.py) ----

    _wp_hook = None  # set by BigArithGroup._attach_to_groups (the Atkin-Lehner element, for get_hecke_reps(-oo))

    @property
    def get_hecke_reps(self):
        r"""
        The callable ``get_hecke_reps(l, use_magma=True, g0=None, progress=False)`` of the group, with ``set_cache`` and
        ``clear_cache`` (:class:`~darmonpoints.groups.hecke_reps.HeckeRepsCache`).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G.get_hecke_reps is G.get_hecke_reps
            True
        """
        try:
            return self.__dict__["_hecke_cache_obj"]
        except KeyError:
            self.__dict__["_hecke_cache_obj"] = _hecke.HeckeRepsCache(self)
            return self.__dict__["_hecke_cache_obj"]

    def __getstate__(self):
        r"""
        The attributes, without the entries of ``_cache`` of ``get_hecke_ti`` and ``get_hecke_data`` (the old
        ``cached_method`` caches were not pickled either; their keys are elements of this very group, which cannot be
        hashed while the group is being unpickled).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G._cache["hecke_ti", 1] = 2; G._cache["invmat"] = 3
            sage: G.__getstate__()["_cache"], len(G._cache)
            ({'invmat': 3}, 2)
        """
        state = dict(self.__dict__)
        state["_cache"] = {
            k: v for k, v in self._cache.items() if not (type(k) is tuple and k[0] in ("hecke_ti", "hecke_data"))
        }
        return state

    def get_hecke_data(self, ell, hecke_reps=None, use_magma=True, g0=None):
        r"""
        See :func:`darmonpoints.groups.hecke_reps.hecke_data`.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
            sage: from darmonpoints.qalg.orders import eichler_order
            sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
            sage: len(G.get_hecke_data(7)) == len(G.gens()) * 8
            True
        """
        return _hecke.hecke_data(self, ell, hecke_reps=hecke_reps, use_magma=use_magma, g0=g0)

    def get_hecke_ti(self, gk1, gamma, l=None, use_magma=False, reps=None, embedding=None, conservative=False):
        r"""
        See :func:`darmonpoints.groups.hecke_reps.hecke_ti`.

        Cached per group on all the arguments (as the old ``cached_method``; the group elements compare as usual, so
        ``g`` and ``-g`` share an entry in a projective group): the same element is returned. The arguments must be
        hashable (``TypeError`` for a list of representatives), except that mutable matrices are accepted and left
        mutable.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import FuchsianGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
            sage: from darmonpoints.qalg.orders import eichler_order
            sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
            sage: reps = G.get_hecke_reps(7)
            sage: G.get_hecke_ti(reps[0], G.gen(0), 7, reps=reps).quaternion_rep in [reps[0]**-1 * G.gen(0).quaternion_rep * r for r in reps]
            True
        """
        gk1, reps = _hecke.frozen(gk1), _hecke.frozen(reps)
        key = ("hecke_ti", gk1, gamma, l, use_magma, reps, embedding, conservative)
        try:
            return self._cache[key]
        except KeyError:
            pass
        ans = self._cache[key] = _hecke.hecke_ti(
            self, gk1, gamma, l=l, use_magma=use_magma, reps=reps, embedding=embedding, conservative=conservative
        )
        return ans

    # ---- quadratic embeddings ----

    def compute_quadratic_embedding(self, D, **kwargs):
        r"""
        The image of `\sqrt{D}` under an optimal embedding of the maximal order of `\QQ(\sqrt{D})` into the order
        (PARI through :func:`darmonpoints.qalg.embeddings.compute_quadratic_embedding`; the old method also had a
        Magma branch, which a stored group used: a stored group now uses PARI here, so the answer is another valid
        embedding, not necessarily the one Magma found).

        A non-fundamental `D = d_K f^2` stands for the order of conductor `f`, which is not embedded:
        ``NotImplementedError`` (an optimal embedding of it is passed to :meth:`embed_order` as
        ``quadratic_embedding``).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: ArithGroup().compute_quadratic_embedding(588)
            Traceback (most recent call last):
            ...
            NotImplementedError: Only the maximal order of Q(sqrt(588)) is embedded, not the order of discriminant 588 (conductor 7); pass an optimal embedding of it as quadratic_embedding
        """
        return _qemb.compute_quadratic_embedding(self._order, D)

    def embed_order(self, p, D, prec, outfile=None, return_all=False, extra_conductor=1, **kwargs):
        r"""
        The generator ``gamma`` (a group element) of the stabilizer, in the group, of an embedding of a quadratic
        order of `K = \QQ(\sqrt{D})`, and its fixed point ``tau1`` (also ``tau2`` with ``return_all``) in the
        `p`-adic field (the old ``ArithGroup_rationalquaternion.embed_order``; the work is
        :func:`darmonpoints.qalg.embeddings.embed_order`, to which the group binds ``gamma``).

        Keywords: ``quadratic_embedding`` (the image of `\sqrt{D}`; else :meth:`compute_quadratic_embedding`),
        ``orientation`` (``-1``: the conjugate embedding), ``padic_field``. The group must have the `p`-adic
        splitting ``get_embedding(prec)`` (assigned by ``BigArithGroup``). The lines of commentary that the old
        method wrote are appended to ``outfile`` (standard output if ``None``): those of ``info`` of the ``qalg``
        function, with ``gamma_psi`` printed as the group element, then the three ``tau_psi`` lines. (If the
        embedding is not one into the order, ``EmbeddingError`` is raised before anything is written; the old method
        had already written four header lines.)

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: ArithGroup().embed_order(5, 20, 20, quadratic_embedding=1)
            Traceback (most recent call last):
            ...
            AttributeError: ...
        """
        mu = kwargs.get("quadratic_embedding", None)
        if mu is None:
            mu = self.compute_quadratic_embedding(D, **kwargs)
        iotap = self.get_embedding(prec)
        gamma_q, tau1, tau2, info = _qemb.embed_order(
            self._order,
            p,
            D,
            prec,
            iotap,
            quadratic_embedding=mu,
            padic_field=kwargs.get("padic_field", None),
            orientation=kwargs.get("orientation", 1),
            extra_conductor=extra_conductor,
        )
        gamma = self(gamma_q)
        info = list(info[:-1]) + ["# gamma_psi = %s" % gamma]
        for line in info:
            fwrite(line, outfile)
        Cp = tau1.parent()
        fwrite("# tau_psi satisfies %s = 0" % (our_algdep(tau1, 8).factor()), outfile)
        fwrite("# tau_psi = %s" % tau1, outfile)
        fwrite(
            "# (where {g} satisfies: {defpoly})".format(g=Cp._names[0], defpoly=Cp.defining_polynomial(exact=True)),
            outfile,
        )
        if return_all:
            return gamma, tau1, tau2
        return gamma, tau1

    def __repr__(self):
        return "Arithmetic group (%s)" % type(self).__name__



class NFArithGroup(ArithGroup):
    r"""
    The arithmetic groups of a quaternion algebra over a number field `F` (the old ``ArithGroup_nf_generic``): the
    members of :class:`ArithGroup` that differ over `F`.

    **Interface offered to the subclasses** (``NFQuaternionGroup`` and, in WP 2a4, ``KleinianGroup``): the attributes
    ``F`` (the base field), ``B``, ``QA`` (the :class:`~darmonpoints.qalg.algebra.QuaternionAlgebra` with its PARI
    data), ``_order`` (the :class:`~darmonpoints.qalg.orders.Order`), ``_grouptype``, ``level`` (an ideal of `F`) and
    ``a, b`` (the invariants), set by :meth:`_init_nf` and :meth:`ArithGroup._set_order`; the members
    ``_quaternion_to_list`` (a list of 4 elements of `F`, the coordinates of the old code), ``_is_in_order``,
    ``element_of_norm`` (an element whose norm generates the ideal `(N)`), ``element_of_prime_norm``,
    ``non_positive_unit``, ``compute_quadratic_embedding``, ``embed_order``; and the hooks ``fix_sign(x, N)``,
    ``unit_negative_at_split_place()`` (a Fuchsian group defines them) and ``get_embedding(prec)`` (a ``BigArithGroup``
    assigns it). The state ``_elements_of_prime_norm`` lists the elements that :meth:`element_of_prime_norm` has
    produced (the old attribute).

    EXAMPLES::

        sage: from darmonpoints.groups.base import NFArithGroup
        sage: NFArithGroup.__mro__[1].__name__
        'ArithGroup'
    """

    def __init__(self):
        super().__init__()
        self._elements_of_prime_norm = []
        self.algorithm = None

    def _init_nf(self, F, a, b, level, grouptype="PSL2"):
        r"""
        Set the fields of the old ``ArithGroup_nf_generic.__init__``: ``algorithm`` (``"jv"`` for a totally real
        field, ``"aurel"`` with one complex place), ``a``, ``b``, ``abtuple``, ``F``, ``level``, ``_grouptype``.
        ``NotImplementedError`` for more than one complex place, ``ValueError`` for another group type.

        EXAMPLES::

            sage: from darmonpoints.groups.base import NFArithGroup
            sage: G = NFArithGroup(); F.<r> = QuadraticField(5)
            sage: G._init_nf(F, r, -1, 3); G.algorithm, G.level, G.abtuple
            ('jv', Fractional ideal (3), (r, -1))
        """
        if F.signature()[1] == 0:
            self.algorithm = "jv"
        elif F.signature()[1] == 1:
            self.algorithm = "aurel"
        else:
            raise NotImplementedError("At most one complex place!")
        if grouptype not in ["SL2", "PSL2", "GL2", "PGL2"]:
            raise ValueError("unknown group type %r" % (grouptype,))
        self._grouptype = grouptype
        self.F = F
        self.a, self.b = F(a), F(b)
        self.abtuple = (self.a, self.b)
        self.level = F.ideal(level)

    def __repr__(self):
        a, b = self.B.invariants()
        return f"Arithmetic Group attached to quaternion algebra with a = {a}, b = {b} and level = {self.level}"

    def _quaternion_to_list(self, x):
        r"""
        The four elements of `F` obtained by cutting into pieces of length ``[F:Q]`` the coordinates of ``x`` in the
        `\ZZ`-basis of the order (the old convention: these are *not* the coordinates of ``x`` over `F`).

        EXAMPLES::

            sage: from darmonpoints.groups.base import NFArithGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra as QA
            sage: from darmonpoints.qalg.orders import maximal_order
            sage: F.<r> = QuadraticField(5); Q = QA(F, -1, -1); O = maximal_order(Q)
            sage: G = NFArithGroup(); G.F = F; G.B = Q.B; G._set_order(None, O.basis(), O, 1)
            sage: len(G._quaternion_to_list(Q.B.one())), G._quaternion_to_list(Q.B.one())[0].parent() is F
            (4, True)
        """
        xlist = self._flat(x)
        V = (self._get_basis_invmat() * vector(QQ, xlist)).list()
        d = self.F.degree()
        return [self.F(y) for y in zip(*[iter(V)] * d)]

    def _is_in_order(self, x):
        r"""
        Whether ``x`` is in the order: its coordinates in the `\ZZ`-basis of the order are all integers (not the
        integrality of the elements of `F` of :meth:`_quaternion_to_list`).

        EXAMPLES::

            sage: from darmonpoints.groups.base import NFArithGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra as QA
            sage: from darmonpoints.qalg.orders import maximal_order
            sage: F.<r> = QuadraticField(5); Q = QA(F, -1, -1); O = maximal_order(Q)
            sage: G = NFArithGroup(); G.F = F; G.B = Q.B; G._set_order(None, O.basis(), O, 1)
            sage: G._is_in_order(Q.B.one()), G._is_in_order(Q.B.one() / 2)
            (True, False)
        """
        return (self._get_basis_invmat() * vector(QQ, self._flat(x))).denominator() == 1

    # ---- quadratic embeddings ----

    def compute_quadratic_embedding(self, D, return_generator=False, **kwargs):
        r"""
        The image of `\sqrt{D}` under an embedding of the maximal order of `K = F(\sqrt{D})` into the *maximal* order of
        `B` (PARI through ``qalg``; ``(image, w)`` with ``return_generator``, `w` the generator of `O_K` over `O_F`). The
        old method also had a Magma branch, not ported; a matrix algebra (no PARI data) is not supported here.

        EXAMPLES::

            sage: from darmonpoints.groups.base import NFArithGroup
            sage: NFArithGroup().compute_quadratic_embedding(5)
            Traceback (most recent call last):
            ...
            NotImplementedError: no PARI data for this group (a matrix algebra, or a basis given without its algebra)
        """
        if self.QA is None:
            raise NotImplementedError("no PARI data for this group (a matrix algebra, or a basis given without its algebra)")
        F = self.base_ring()
        t = PolynomialRing(F, names="t").gen()
        K = F.extension(t * t - D, names="beta")
        w = module_generators(K)[1]
        wl = K(w).list()
        x = _qemb.element_with_minpoly(maximal_order(self.QA), w.trace(F), w.norm(F))
        # K.gen() = (w - wl[0]) / wl[1]
        ans = (x - wl[0]) / wl[1]
        if ans.reduced_norm() != K.gen().norm(F) or ans.reduced_trace() != K.gen().trace(F):
            raise EmbeddingError("the element found does not have the norm and trace of the generator of K")
        if return_generator:
            return ans, w
        return ans

    def embed_order(self, p, D, prec, outfile=None, return_all=False, extra_conductor=1, F_to_Qp=None, **kwargs):
        r"""
        The generator ``gamma`` of the stabilizer, in the group, of the optimal embedding of the maximal order of
        `K = F(\sqrt{D})` and its fixed point ``tau1`` (also ``tau2`` with ``return_all``) in the `p`-adic field
        (the old ``ArithGroup_nf_generic.embed_order``). ``F_to_Qp`` is the map `F \to \QQ_p`; the group needs
        ``get_embedding(prec)``. The embedding is
        :meth:`compute_quadratic_embedding` (``orientation=-1``: its negative); ``extra_conductor`` is an element of
        `F`. The commentary lines go to ``outfile``.

        EXAMPLES::

            sage: from darmonpoints.groups.base import NFArithGroup
            sage: NFArithGroup().embed_order(3, 5, 10)
            Traceback (most recent call last):
            ...
            AttributeError: ...
        """
        verbose("Computing quadratic embedding to precision %s" % prec)
        F = self.base_ring()
        t = PolynomialRing(F, names="t").gen()
        K = F.extension(t * t - D, names="beta")
        mu = self.compute_quadratic_embedding(D, return_generator=False)
        # See ArithGroup.embed_order for the orientation
        if kwargs.get("orientation", 1) == -1:
            mu = -mu
        verbose("Finding module generators")
        w = module_generators(K)[1]
        verbose("Done")
        w_minpoly = PolynomialRing(Qp(p, prec), names="x")([F_to_Qp(o) for o in w.minpoly().coefficients(sparse=False)])
        verbose("w_minpoly = %s" % w_minpoly)
        wl = w.list()
        if len(wl) != 2:
            raise EmbeddingError("the generator w of O_K is not of degree 1 over F")
        r0 = -wl[0] / wl[1]
        r1 = 1 / wl[1]
        if r0 + r1 * w != K.gen():
            raise EmbeddingError("w does not generate K over F")
        try:
            fwrite(
                "# d_K = %s, h_K = %s, h_K^- = %s" % (K.discriminant(), K.class_number(), len(K.narrow_class_group())),
                outfile,
            )
        except NotImplementedError:
            pass
        fwrite("# w_K satisfies: %s" % w.minpoly(), outfile)
        if K.gen(0).trace(K.base_ring()) != mu.reduced_trace() or K.gen(0).norm(K.base_ring()) != mu.reduced_norm():
            raise EmbeddingError("the embedding does not preserve the trace and the norm")

        coords = lambda x: K(x).list()  # noqa: E731
        u0 = find_the_unit_of(self.F, K)
        if not (u0.is_integral() and (1 / u0).is_integral()):
            raise EmbeddingError("find_the_unit_of did not return a unit")
        u = u0
        # Deal with nontrivial conductor
        while not self.F.ideal(extra_conductor).divides(self.F.ideal(coords(u)[1])):
            u *= u0
        gammalst = coords(u)
        verbose("gammalst = %s (length = %s)" % (gammalst, len(gammalst)))
        if len(gammalst) != 2:
            raise EmbeddingError("the unit is not of degree 1 over F")
        gammaquatrep = self.B(gammalst[0]) + self.B(gammalst[1]) * mu  # phi(u)
        verbose("gammaquatrep trd = %s and nrd = %s" % (gammaquatrep.reduced_trace(), gammaquatrep.reduced_norm()))
        if gammaquatrep.reduced_trace() != u.trace(self.F) or gammaquatrep.reduced_norm() != u.norm(self.F):
            raise EmbeddingError("the image of the unit has the wrong trace or norm")

        gammaq = gammaquatrep
        while True:
            try:
                gamma = self(gammaq)
                break
            except ValueError:
                gammaq *= gammaquatrep

        iotap = self.get_embedding(prec)
        a, b, c, d = iotap(gamma.quaternion_rep).list()
        padic_field = kwargs.pop("padic_field", None)
        if padic_field is not None:
            Cp = padic_field
        else:
            Cp = Qp(p, prec).extension(w_minpoly, names="g")
        verbose("Cp is %s" % Cp)

        DD = _qemb.our_sqrt(Cp((a + d) ** 2 - 4))
        tau1 = (Cp(a - d) + DD) / Cp(2 * c)
        tau2 = (Cp(a - d) - DD) / Cp(2 * c)

        wlist = coords(w)
        if len(wlist) != 2:
            raise EmbeddingError("w is not of degree 1 over F")
        wquatrep = self.B(wlist[0]) + self.B(wlist[1]) * mu  # phi(w)

        fwrite("# O_K to R_0 given by w_K |-> %s" % wquatrep, outfile)
        fwrite("# gamma_psi = %s" % gamma, outfile)
        fwrite("# tau_psi satisfies %s = 0" % (our_algdep(tau1, 8).factor()), outfile)
        fwrite("# tau_psi = %s" % tau1, outfile)
        fwrite(
            "# (where {g} satisfies: {defpoly})".format(g=Cp._names[0], defpoly=Cp.defining_polynomial(exact=True)),
            outfile,
        )
        if return_all:
            return gamma, tau1, tau2
        return gamma, tau1

    # ---- elements of given norm ----

    def element_of_prime_norm(self, max_norm, radius=-1):
        r"""
        The generator of the elements of the order whose reduced norm generates a prime ideal of absolute norm below
        ``max_norm`` (boxes of size up to ``radius``; :func:`darmonpoints.qalg.search.elements_of_prime_norm` over the
        `\ZZ`-basis of the group). Each element yielded is also appended to ``_elements_of_prime_norm``.

        EXAMPLES::

            sage: from darmonpoints.groups.base import NFArithGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra as QA
            sage: from darmonpoints.qalg.orders import maximal_order
            sage: F.<r> = QuadraticField(5); Q = QA(F, -1, -1); O = maximal_order(Q)
            sage: G = NFArithGroup(); G.F = F; G.B = Q.B; G.QA = Q; G._set_order(None, O.basis(), O, 1)
            sage: x = next(G.element_of_prime_norm(100)); F.ideal(x.reduced_norm()).is_prime(), len(G._elements_of_prime_norm)
            (True, 1)
        """
        for candidate in _qsearch.elements_of_prime_norm(self._basis_order(), max_norm, radius):
            self._elements_of_prime_norm.append(candidate)
            yield candidate

    def element_of_norm(self, N, use_magma=True, return_all=False, radius=-1, max_elements=-1, force_sign=None):
        r"""
        An element of the order whose reduced norm generates the ideal `(N)` of `F` (the old
        ``ArithGroup_nf_generic.element_of_norm``): first the shortcut `\phi(\mathfrak{p})` of a generator of a prime
        of `F(\sqrt{a})` or `F(\sqrt{b})` above `(N)` (kept: it is the first thing the old code tried), then the PARI
        search of ``qalg``; then ``fix_sign`` if ``force_sign`` (default: unless the group is projective). The
        arguments ``use_magma``, ``radius`` and ``max_elements`` are ignored (as in the old code), except that
        ``return_all`` needs a ``radius`` or ``max_elements`` (``ValueError``) and returns a list of one element.

        Cached per group object, keyed on all the arguments (the old cache ignored ``use_magma``, ``radius`` and
        ``force_sign``: named deviation).

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian import NFQuaternionGroup
            sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
            sage: from darmonpoints.qalg.orders import eichler_order
            sage: F.<r> = QuadraticField(5)
            sage: G = NFQuaternionGroup.from_order(eichler_order(QuaternionAlgebra(F, r, -1), 1), compute_presentation=False)
            sage: x = G.element_of_norm(F(3), force_sign=False)
            sage: F.ideal(x.reduced_norm()) == F.ideal(3), G._is_in_order(x)
            (True, True)
            sage: G.element_of_norm(F(3), force_sign=False) is x
            True
        """
        key = ("element_of_norm", N, use_magma, return_all, radius, max_elements, force_sign)
        if key not in self._cache:
            self._cache[key] = self._element_of_norm(N, return_all, radius, max_elements, force_sign)
        ans = self._cache[key]
        return list(ans) if return_all else ans

    def _element_of_norm(self, N, return_all, radius, max_elements, force_sign):
        Nideal = self.F.ideal(N)
        try:
            N = N.gens_reduced()[0]
        except AttributeError:
            pass
        if force_sign is None:
            force_sign = "P" not in self._grouptype
        if return_all and radius < 0 and max_elements < 0:
            raise ValueError("Radius must be positive")

        x = QQ["x"].gen()
        B = self.B
        F = self.B.base_ring()
        try:
            K1 = F.extension(x * x - B.invariants()[0], names="y1")
            phi1 = lambda z: list(z)[0] + list(z)[1] * B.gen(0)  # noqa: E731
            NK1f = K1.ideal(Nideal.gens_reduced()[0]).factor()
        except ValueError:
            NK1f = []
        try:
            K2 = F.extension(x * x - B.invariants()[1], names="y2")
            phi2 = lambda z: list(z)[0] + list(z)[1] * B.gen(1)  # noqa: E731
            NK2f = K2.ideal(Nideal.gens_reduced()[0]).factor()
        except ValueError:
            NK2f = []
        found_candidate = False
        if len(NK1f) == 2:
            gr = NK1f[0][0].gens_reduced()
            if len(gr) == 1:
                candidate = phi1(gr[0])
                if self._is_in_order(candidate):
                    found_candidate = True
        if not found_candidate and len(NK2f) == 2:
            gr = NK2f[0][0].gens_reduced()
            if len(gr) == 1:
                candidate = phi2(gr[0])
                if self._is_in_order(candidate):
                    found_candidate = True
        if not found_candidate:
            if self._order is None:
                raise NotImplementedError("no PARI data for this order")
            candidate = _qsearch.element_of_norm(self._order, N)
        if force_sign:
            candidate = self.fix_sign(candidate, N)
        if return_all:
            return [candidate]
        return candidate

    def non_positive_unit(self, radius=-1):
        r"""
        An element of the order whose reduced norm is a unit of `F` other than 1: for a Fuchsian group the element of
        ``unit_negative_at_split_place`` (found by PARI; if that raises ``RuntimeError`` the enumeration is used), else
        by enumeration over the `\ZZ`-basis (boxes up to ``radius``; ``None`` if none). Cached per group and ``radius``
        (the old cache ignored ``radius``: named deviation).

        EXAMPLES::

            sage: from darmonpoints.groups.base import NFArithGroup
            sage: NFArithGroup.non_positive_unit.__name__
            'non_positive_unit'
        """
        key = ("non_positive_unit", radius)
        if key not in self._cache:
            self._cache[key] = self._non_positive_unit(radius)
        return self._cache[key]

    def _non_positive_unit(self, radius):
        if hasattr(self, "unit_negative_at_split_place"):
            # Fuchsian groups: an element whose norm is a unit, negative at the split real place (found by PARI
            # rather than by enumeration)
            try:
                return self.unit_negative_at_split_place()
            except RuntimeError:
                pass
        v = self._get_O_basis()
        verbose("Doing long enumeration...")
        M = 0
        ideal_one = self.F.ideal(1)
        while M != radius:
            M += 1
            for a0, an in product(range(M), product(range(-M + 1, M), repeat=len(v) - 1)):
                candidate = self.B(sum(ai * vi for ai, vi in zip([a0] + list(an), v)))
                if self.F.ideal(candidate.reduced_norm()) == ideal_one and candidate.reduced_norm() != 1:
                    return candidate
        return None
