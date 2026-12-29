r"""
Elements of arithmetic groups (WP 2a1): the successor of ``arithgroup_element.ArithGroupElement``.

:class:`GroupElement` is a plain Python class: no Sage coercion framework, no ``MultiplicativeGroupElement``. An
element is given by a word in the generators of its parent, by a quaternion (or a 2x2 matrix, for the matrix
groups), or by both; the missing one is computed on demand (the quaternion from the word by multiplying the
generators, the word from the quaternion by the word problem of the parent). Which representations an element has
is part of the behaviour and is ported exactly:

- ``g * h`` multiplies the quaternions and **discards the words**; the word of a product comes later from the word
  problem of the parent (no concatenation).
- ``~g`` keeps whichever representations exist.
- ``g ** n``: ``n = 0`` is the identity (both representations); ``n = 1`` is ``g`` itself; ``n < 0`` is
  ``(~g) ** -n``; ``n > 1`` is a quaternion-only element (and materialises the quaternion of ``g``).
- :meth:`GroupElement.conjugate_by` concatenates words only where the old code does.

**Parent protocol.** The parent is any object with:

- ``F`` (the base field, used by ``_scalar_part``), ``base_field()`` (same field), ``B`` (the algebra: ``B.one()``;
  for matrix groups the matrix ring), ``discriminant`` (``1`` for matrix groups over `\QQ`), ``_grouptype``
  (a string such as ``"PSL2"``; a ``"P"`` in it makes the group projective: equality up to base-field units);
- ``gens()`` and ``gen(i)`` (elements with a ``quaternion_rep``), ``Ugens`` (the list of the quaternions of the
  generators), ``get_relation_words()`` (for :meth:`GroupElement.is_trivial_in_abelianization`);
- ``get_word_rep(q)`` (the word problem: a Tietze word of the quaternion ``q``), ``_is_in_order(q)`` (used by
  ``check=True``);
- optionally, only for the S-arithmetic groups: ``embed(q, prec)`` and ``embedding_precision()`` (used by
  :meth:`GroupElement.embed`, :meth:`GroupElement.matrix` and the p-adic action; they are set on `Gn` and `Gpn`
  by ``BigArithGroup``), and ``get_archimedean_embedding(prec)`` (only for the action on complex numbers).

The code builds elements of its own class only (``type(self)(parent, ...)``); it never calls ``parent(x)``,
``parent.element_class`` or ``parent.one()``, and of ``parent.gen(i)`` it reads only ``quaternion_rep``. So an old
group (whose ``gens()`` are old elements) can serve as parent of new elements.

Not carried over: the set ``_no_matrix_action`` of the old module (state of the module). :meth:`GroupElement.act`
takes the set of failed (matrix space, point space) pairs from its caller (``failed=``) when the caller wants that
memo.

``g * x`` for a non-element ``x`` (a point, a divisor) returns ``NotImplemented``: use ``g.act(x)``
(``act`` is the logic of the old ``_act_on_``).

EXAMPLES (a stub parent: the free group on two matrices)::

    sage: from darmonpoints.groups.element import GroupElement
    sage: class Stub:
    ....:     F = QQ
    ....:     B = MatrixSpace(QQ, 2)
    ....:     discriminant = 1
    ....:     _grouptype = "SL2"
    ....:     Ugens = [matrix(QQ, 2, [1, 1, 0, 1]), matrix(QQ, 2, [1, 0, 1, 1])]
    ....:     def base_field(self):
    ....:         return QQ
    ....:     def gens(self):
    ....:         return []
    sage: P = Stub()
    sage: g = GroupElement(P, word_rep=[1, 2]); h = GroupElement(P, word_rep=[-2])
    sage: g.has_quaternion_rep, g.quaternion_rep.list()
    (False, [2, 1, 1, 1])
    sage: x = g * h
    sage: x.has_word_rep, x.quaternion_rep.list()
    (False, [1, 1, 0, 1])
    sage: (~g).word_rep, (g**2).has_word_rep, (g**-1 == ~g), g**0 == GroupElement.identity(P)
    ([-2, -1], False, True, True)
"""

from sage.misc.misc_c import prod
from sage.rings.integer import Integer
from sage.rings.integer_ring import Z as ZZ
from sage.rings.rational_field import Q as QQ
from sage.structure.richcmp import op_GE, op_GT, op_LE, op_LT, richcmp

from ..core.errors import InconsistentElementError, MissingRepresentationError
from ..padic.points import is_infinity
from .words import tietze_to_syllables

__all__ = ["GroupElement"]


def _set_immutable(x):
    # private copy of util.set_immutable (util.py:350): objects that cannot be frozen are left alone
    try:
        x.set_immutable()
        return x
    except AttributeError:
        return x


def _example_parent():
    r"""
    For the doctests of this package only: a parent for `PSL_2(\ZZ) = <S, T | S^2, (ST)^3>`, with the word problem
    solved by a search over short words and a 5-adic embedding of precision 20.
    """
    from sage.matrix.constructor import Matrix
    from sage.matrix.matrix_space import MatrixSpace
    from sage.rings.complex_mpfr import ComplexField
    from sage.rings.padics.factory import Qp

    class ExampleParent:
        F = QQ
        B = MatrixSpace(QQ, 2)
        discriminant = 1
        _grouptype = "PSL2"
        Ugens = [_set_immutable(Matrix(QQ, 2, m)) for m in ([0, -1, 1, 0], [1, 1, 0, 1])]

        def base_field(self):
            return QQ

        def gen(self, i):
            return GroupElement(self, word_rep=[i + 1], quaternion_rep=self.Ugens[i])

        def gens(self):
            return [self.gen(0), self.gen(1)]

        def get_relation_words(self):
            return [[1, 1], [1, 2, 1, 2, 1, 2]]

        def get_word_rep(self, q):
            words = [[]]
            while words:
                w = words.pop(0)
                x = prod([self.Ugens[abs(a) - 1] ** (1 if a > 0 else -1) for a in w], z=self.B.one())
                if q == x or q == -x:
                    return w
                if len(w) < 4:
                    words += [w + [a] for a in (1, 2, -1, -2)]
            raise ValueError("word not found")

        def _is_in_order(self, q):
            return all(c in ZZ for c in q.list())

        def embedding_precision(self):
            return 20

        def embed(self, q, prec):
            return q.change_ring(Qp(5, prec))

        def get_archimedean_embedding(self, prec):
            return lambda q: q.change_ring(ComplexField(prec))

    return ExampleParent()


class GroupElement:
    r"""
    An element of an arithmetic group (see the module docstring for the representations and the parent protocol).

    INPUT:

    - ``parent`` -- the group (a parent following the protocol of the module)
    - ``word_rep`` -- a Tietze word (list of non-zero integers) or ``None``
    - ``quaternion_rep`` -- a quaternion (or matrix) or ``None``
    - ``check`` -- if ``True`` (and a quaternion is given) check that it lies in the order and has norm one (unit
      norm over fields other than `\QQ`), and consistency with the word if both are given

    At least one of ``word_rep`` and ``quaternion_rep`` is needed (``ValueError``).

    EXAMPLES::

        sage: from darmonpoints.groups.element import GroupElement, _example_parent
        sage: G = _example_parent()
        sage: GroupElement(G, word_rep=[2, 2]).quaternion_rep.list()
        [1, 2, 0, 1]
        sage: GroupElement(G, quaternion_rep=matrix(QQ, 2, [2, 0, 0, 1]), check=True)
        Traceback (most recent call last):
        ...
        ValueError: Quaternion must be of norm 1
    """

    def __init__(self, parent, word_rep=None, quaternion_rep=None, check=False):
        self._parent = parent
        self._word_rep = None
        self._quaternion_rep = None
        init_data = False
        if word_rep is not None:
            self._word_rep = word_rep
            init_data = True
        if quaternion_rep is not None:
            if check:
                if not parent._is_in_order(quaternion_rep):
                    raise ValueError("Quaternion (= %s) must be in order" % quaternion_rep)
                if parent.base_field() == QQ:
                    rednrm = quaternion_rep.reduced_norm() if parent.discriminant != 1 else quaternion_rep.determinant()
                    if rednrm != 1:
                        raise ValueError("Quaternion must be of norm 1")
                else:
                    rednrm = quaternion_rep.reduced_norm()
                    if not rednrm.is_integral() or not (1 / rednrm).is_integral():
                        raise ValueError("Quaternion must be of unit norm")
                if self.has_word_rep:
                    self.check_consistency(quaternion_rep, self._word_rep)
            self._quaternion_rep = quaternion_rep
            _set_immutable(self._quaternion_rep)
            init_data = True
        if init_data is False:
            raise ValueError("Must pass either quaternion_rep or word_rep")

    @classmethod
    def identity(cls, parent):
        r"""
        The identity of ``parent``: the empty word and ``parent.B.one()``.

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: e = GroupElement.identity(G)
            sage: e.word_rep, e.is_one()
            ([], True)
        """
        return cls(parent, word_rep=[], quaternion_rep=parent.B.one(), check=False)

    def parent(self):
        r"""
        The group this element belongs to.

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: GroupElement.identity(G).parent() is G
            True
        """
        return self._parent

    @property
    def has_word_rep(self):
        r"""
        Whether the word is already known.

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: g = GroupElement(G, quaternion_rep=G.Ugens[1])
            sage: g.has_word_rep
            False
            sage: g.word_rep, g.has_word_rep
            ([2], True)
        """
        return self._word_rep is not None

    @property
    def has_quaternion_rep(self):
        r"""
        Whether the quaternion is already known.

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: g = GroupElement(G, word_rep=[2])
            sage: g.has_quaternion_rep
            False
            sage: _ = g.quaternion_rep
            sage: g.has_quaternion_rep
            True
        """
        return self._quaternion_rep is not None

    @property
    def word_rep(self):
        r"""
        A word in the generators representing the element; computed by the word problem of the parent if it was not
        given.

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: GroupElement(G, quaternion_rep=matrix(QQ, 2, [1, 2, 0, 1])).word_rep
            [2, 2]
        """
        if self._word_rep is None:
            self._word_rep = self._parent.get_word_rep(self.quaternion_rep)
        return self._word_rep

    @word_rep.setter
    def word_rep(self, value):
        self._word_rep = value

    @property
    def quaternion_rep(self):
        r"""
        The quaternion (or matrix) of the element; the product of the generators of the word if it was not given.

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: GroupElement(G, word_rep=[-2]).quaternion_rep.list()
            [1, -1, 0, 1]
        """
        if self._quaternion_rep is None:
            Gamma = self._parent
            q = prod([Gamma.Ugens[g] ** a for g, a in tietze_to_syllables(self._word_rep)], z=Gamma.B.one())
            _set_immutable(q)
            self._quaternion_rep = q
        return self._quaternion_rep

    @quaternion_rep.setter
    def quaternion_rep(self, value):
        self._quaternion_rep = value

    def size(self):
        r"""
        The length of the word of the element.

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: GroupElement(G, word_rep=[1, 2, 2]).size()
            3
        """
        return len(self.word_rep)

    def _is_projective(self):
        r"""
        Whether the ambient group is a projective one, in which case elements are only well defined up to scalars.
        """
        return "P" in (self._parent._grouptype or "")

    def __hash__(self):
        # Elements are immutable, so the hash is computed only once
        try:
            return self._cached_hash
        except AttributeError:
            pass
        self._cached_hash = self._compute_hash()
        return self._cached_hash

    def __getstate__(self):
        r"""
        The attributes without the cached hash: it contains ``hash(parent)``, which for the new groups is the identity
        of the object and changes when the parent is pickled and loaded. The loaded element computes it again.

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: g = GroupElement(G, word_rep=[2]); _ = hash(g)
            sage: "_cached_hash" in g.__dict__, "_cached_hash" in g.__getstate__()
            (True, False)
        """
        state = dict(self.__dict__)
        state.pop("_cached_hash", None)
        return state

    def _compute_hash(self):
        try:
            coeffs = tuple(self.quaternion_rep.coefficient_tuple())
        except (TypeError, ValueError, AttributeError):
            coeffs = tuple(self.quaternion_rep.list())
        if self._is_projective():
            # Elements are only defined up to scalars, so hash a normalized representative. This is coarser than
            # equality (which is up to units), but a coarser hash is still consistent with it.
            for c in coeffs:
                # is_zero() rather than != 0: Sage's coefficient_tuple() over number fields can return
                # non-normalized zeros (with a denominator), which compare as nonzero.
                if not c.is_zero():
                    cinv = ~c
                    coeffs = tuple(o * cinv for o in coeffs)
                    break
            coeffs = tuple(tuple(o.list()) if hasattr(o, "list") else o for o in coeffs)
        return hash((hash(self._parent), hash(coeffs)))

    def __repr__(self):
        return str(self.quaternion_rep)

    def is_scalar(self):
        r"""
        Whether the quaternion lies in the base field (matrices: whether the ring of the base field accepts it).

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: GroupElement(G, word_rep=[2]).is_scalar()
            False
        """
        try:
            self._parent.base_field()(self.quaternion_rep)
            return True
        except TypeError:
            return False

    def __mul__(left, right):
        if not isinstance(right, GroupElement) or right._parent is not left._parent:
            return NotImplemented
        # the words of the factors are discarded: the word of a product comes from the word problem
        return type(left)(left._parent, word_rep=None, quaternion_rep=left.quaternion_rep * right.quaternion_rep, check=False)

    def is_one(self):
        r"""
        Whether the quaternion is equal to 1 (not up to scalars).

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: GroupElement(G, word_rep=[1, -1]).is_one(), GroupElement(G, word_rep=[1, 1]).is_one()
            (True, False)
        """
        return self.quaternion_rep == 1

    def __invert__(self):
        word_rep = None
        quaternion_rep = None
        if self.has_word_rep:
            word_rep = [-i for i in reversed(self._word_rep)]
        if self.has_quaternion_rep:
            quaternion_rep = self._quaternion_rep ** (-1)
        return type(self)(self._parent, word_rep=word_rep, quaternion_rep=quaternion_rep, check=False)

    def __pow__(self, n, modulo=None):
        r"""
        ``self ** n`` for an integer ``n`` (representations as in the old code, see the module docstring);
        ``TypeError`` for other exponents and for a modulus.
        """
        if modulo is not None or not isinstance(n, (int, Integer)):
            return NotImplemented
        if n == 0:
            return type(self).identity(self._parent)
        if n == 1:
            return self
        if n < 0:
            return (~self) ** (-n)
        return type(self)(self._parent, quaternion_rep=self.quaternion_rep**n, check=False)

    def _eq(self, right):
        selfquatrep = self.quaternion_rep
        rightquatrep = right.quaternion_rep
        if not self._is_projective():
            return selfquatrep == rightquatrep
        # In a projective group the two elements are equal as soon as they differ by a unit scalar. The (cached)
        # hash is invariant under scalars, so it gives a quick negative answer.
        if hash(self) != hash(right):
            return False
        if selfquatrep == rightquatrep:
            return True
        tmp = self._scalar_part(selfquatrep / rightquatrep)
        if tmp is None:
            return False
        if not tmp.is_integral():
            return False
        elif not (1 / tmp).is_integral():
            return False
        else:
            return True

    def _scalar_part(self, x):
        r"""
        Return ``x`` as an element of the base field if it is a scalar, and ``None`` otherwise. ``x`` may be a
        quaternion or, when the group is given by matrices, a matrix.
        """
        F = self._parent.F
        try:
            return F(x)
        except (TypeError, ValueError):
            pass
        try:
            if not x.is_scalar():
                return None
            return F(x[0, 0])
        except (AttributeError, TypeError, ValueError):
            return None

    def __eq__(self, right):
        if not isinstance(right, GroupElement) or right._parent is not self._parent:
            return NotImplemented
        return self._eq(right)

    def __ne__(self, right):
        if not isinstance(right, GroupElement) or right._parent is not self._parent:
            return NotImplemented
        return not self._eq(right)

    def _order(self, right, op):
        if not isinstance(right, GroupElement) or right._parent is not self._parent:
            return NotImplemented
        if self._is_projective():
            # No meaningful order on a projective group; report the elements as incomparable
            return False
        return richcmp(self.quaternion_rep, right.quaternion_rep, op)

    def __lt__(self, right):
        return self._order(right, op_LT)

    def __le__(self, right):
        return self._order(right, op_LE)

    def __gt__(self, right):
        return self._order(right, op_GT)

    def __ge__(self, right):
        return self._order(right, op_GE)

    def check_consistency(self, q=None, wd=None, txt=""):
        r"""
        Check that the word and the quaternion agree up to a scalar of the base field; raises
        :class:`~darmonpoints.core.errors.InconsistentElementError` (a ``RuntimeError``) if not.

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: g = GroupElement(G, word_rep=[2])
            sage: g.check_consistency()  # only one representation is known: nothing to check

        For matrix groups the comparison of the two representations always fails (old defect, kept)::

            sage: g.check_consistency(matrix(QQ, 2, [1, 1, 0, 1]), [2])
            Traceback (most recent call last):
            ...
            InconsistentElementError: ...
        """
        if q is None and wd is None:
            if not self.has_quaternion_rep or not self.has_word_rep:
                return
        if q is None:
            q = self.quaternion_rep
        if wd is None:
            wd = self.word_rep
        Gamma = self._parent
        F = Gamma.base_field()
        try:
            q1 = prod([Gamma.Ugens[g] ** a for g, a in tietze_to_syllables(wd)], z=ZZ(1))
            F(q * q1**-1)
        except (TypeError, IndexError):
            raise InconsistentElementError("Word and quaternion are inconsistent! (%s)" % txt)
        return

    def embed(self, prec):
        r"""
        The image of the quaternion under the p-adic embedding of the parent at precision ``prec`` (cached per
        precision; the cache never caps a higher precision asked later).

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: g = GroupElement(G, quaternion_rep=G.Ugens[1])
            sage: g.embed(5)[0, 1].precision_absolute(), g.embed(10).base_ring().precision_cap()
            (5, 10)
        """
        if not self.has_quaternion_rep:
            raise MissingRepresentationError("the element has no quaternion representation")
        try:
            cache = self._embed_cache
        except AttributeError:
            cache = self._embed_cache = {}
        try:
            return cache[prec]
        except KeyError:
            val = cache[prec] = self._parent.embed(self._quaternion_rep, prec)
            return val

    def __iter__(self):
        return self.matrix().list().__iter__()

    def matrix(self, prec=-1):
        r"""
        The image of ``self`` under the `p`-adic embedding, with precision ``prec``.

        The default ``prec = -1`` means the current precision of the embedding of the group. It is resolved here,
        before calling the cached ``embed``: otherwise ``embed(-1)`` would cache the matrix computed at the
        precision of its first call, and keep returning it after the precision of the embedding has been raised.

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: g = GroupElement(G, quaternion_rep=G.Ugens[1])
            sage: g.matrix().base_ring().precision_cap()
            20
        """
        if prec == -1:
            try:
                prec = self._parent.embedding_precision()
            except AttributeError:  # groups not attached to a BigArithGroup
                pass
        return self.embed(prec)

    def act(self, x, failed=None):
        r"""
        The action of the element on ``x``: a complex number, a p-adic number or the point at infinity (Moebius
        transformation), or any other object on which the matrix acts (the logic of the old ``_act_on_``).

        ``failed`` is an optional set owned by the caller: the pairs (matrix space, space of ``x``) for which
        ``matrix * x`` raised a ``TypeError`` are recorded in it and not tried again. If it is not given, the set
        ``failed_actions`` of the parent is used when the parent has one (``groups.base.ArithGroup`` owns one per
        group object).

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: T = G.gen(1)
            sage: T = GroupElement(G, quaternion_rep=T.quaternion_rep)
            sage: T.act(ComplexField(53)(0, 1))
            1.00000000000000 + 1.00000000000000*I
            sage: T.act(Qp(5, 20)(3))
            4 + O(5^20)
            sage: class X:
            ....:     def parent(self):
            ....:         return ZZ
            ....:     def _acted_upon_(self, g, left):
            ....:         return "acted" if left else None
            sage: G.failed_actions = set()
            sage: T.act(X()), T.act(X()), len(G.failed_actions)
            ('acted', 'acted', 1)
        """
        if hasattr(x, "imag"):  # x is a complex number
            mat = self._parent.get_archimedean_embedding(x.parent().precision())(self.quaternion_rep)
        else:
            mat = self.matrix()
        try:
            is_field = x.parent().is_field()
        except AttributeError:
            is_field = False
        if is_field:
            a, b, c, d = mat.list()
            if is_infinity(x):
                if c == 0:
                    return x
                else:
                    return a / c
            else:
                return (a * x + b) / (c * x + d)
        else:
            if failed is None:
                failed = getattr(self._parent, "failed_actions", None)
            key = (mat.parent(), x.parent())
            if failed is None or key not in failed:
                try:
                    return mat * x
                except TypeError:
                    if failed is not None:
                        failed.add(key)
            return x._acted_upon_(self, True)

    def conjugate_by(self, w):
        r"""
        The conjugate ``w**-1 * self * w`` (``w`` a quaternion or matrix, not necessarily in the group).

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: g = GroupElement(G, quaternion_rep=G.Ugens[1])
            sage: g.conjugate_by(G.Ugens[0]).quaternion_rep.list()
            [1, 0, -1, 1]
        """
        P = self._parent
        cls = type(self)
        word_rep = None
        quat_rep = None
        if self.has_word_rep:
            if len(self._word_rep) == 0:
                return self
            elif len(self._word_rep) == 1:
                i = self._word_rep[0]
                if i > 0:
                    return cls(P, quaternion_rep=w**-1 * P.gen(i - 1).quaternion_rep * w, check=False)
                else:
                    return cls(P, quaternion_rep=w**-1 * P.gen(-i - 1).quaternion_rep * w, check=False) ** -1
            else:
                word_rep = []
                for i in self._word_rep:
                    if i > 0:
                        word_rep += self._generator(i - 1).conjugate_by(w).word_rep
                    else:
                        word_rep += (self._generator(-i - 1) ** -1).conjugate_by(w).word_rep
        if self.has_quaternion_rep:
            quat_rep = w**-1 * self._quaternion_rep * w
        return cls(P, word_rep=word_rep, quaternion_rep=quat_rep, check=False)

    def _generator(self, i):
        # the i-th generator as an element of our own class: from the parent only the quaternion is read
        return type(self)(self._parent, word_rep=[i + 1], quaternion_rep=self._parent.gen(i).quaternion_rep, check=False)

    def is_trivial_in_abelianization(self, lattice=None):
        r"""
        Whether the element is trivial in the abelianization of the parent: its weight vector lies in the row
        lattice of the relation matrix (a free group, with no relators, has only the weight 0 trivial).

        ``lattice`` (optional): a :class:`~darmonpoints.groups.relations.RelationLattice` of the parent, built once
        and reused (otherwise the parent's own ``relation_lattice()`` if it has one, else it is rebuilt at every call).

        EXAMPLES::

            sage: from darmonpoints.groups.element import GroupElement, _example_parent
            sage: G = _example_parent()
            sage: [GroupElement(G, word_rep=w).is_trivial_in_abelianization() for w in ([1, 1], [2], [2] * 6)]
            [True, False, True]
        """
        from .relations import weight_in_relation_lattice

        if lattice is None:
            # a parent that owns a cached lattice (groups.base.ArithGroup) gives it; other parents are rebuilt per call
            relation_lattice = getattr(self._parent, "relation_lattice", None)
            lattice = relation_lattice() if relation_lattice is not None else self._parent
        return weight_in_relation_lattice(lattice, self.word_rep)

