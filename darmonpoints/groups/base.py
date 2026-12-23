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
``get_hecke_*`` (2c), the Magma helpers (discarded).

Cached state and its keys (all per object, plain dictionaries; no ``cached_method``): ``_cache["invmat"]`` (the
inverse of the matrix of the basis of the order, one entry), ``failed_actions``, ``_lattice``.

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

from sage.arith.functions import lcm
from sage.matrix.constructor import Matrix as matrix
from sage.misc.misc_c import prod
from sage.modules.free_module import FreeModule_generic
from sage.rings.integer import Integer
from sage.rings.integer_ring import Z as ZZ
from sage.rings.rational_field import Q as QQ

from .element import GroupElement
from .relations import (
    RelationLattice,
    calculate_relation,
    calculate_weight_zero_word,
    check_word,
    decompose_into_commutators,
    weight_in_relation_lattice,
)
from .words import enumerate_words

__all__ = ["ArithGroup"]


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

    def __repr__(self):
        return "Arithmetic group (%s)" % type(self).__name__

