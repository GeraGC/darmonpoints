r"""
The Bruhat-Tits tree of `\mathrm{PGL}_2(\QQ_p)` and its edges (WP 2c, part i).

Successor of ``sarithgroup.BTEdge`` and of the part of ``sage.modular.btquotients.btquotient.BruhatTitsTree`` that the
S-arithmetic group uses. Vertices are the homothety classes of `\ZZ_p`-lattices, edges the Iwahori classes; both are
represented by a normal form, an immutable `2 \times 2` integer matrix (the same normal forms as Sage's tree, so the
matrices are equal to Sage's, which the tests compare). The port is pure Python on integers: it does not import
``sage.modular.btquotients`` (it carries mutable caches and is slower) and it accepts `p = 2` (no splitting is involved).

The normal form of an edge of a matrix `M` (with `M` scaled to have a unit entry) is `[[p^a, 0], [r, p^k]]` if the
first entry of the first row has the smaller valuation, and `[[0, p^b], [p^k, r]]` otherwise; a vertex is
`[[p^a, 0], [r, p^k]]`.

EXAMPLES::

    sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree, Edge
    sage: T = BruhatTitsTree(5)
    sage: m = matrix(ZZ, 2, 2, [5^5, 5^2, 5^3, 1 + 5 + 5*3])
    sage: e = T.edge(m); e
    [  0  25]
    [625  21]
    sage: T.origin(e)
    [ 25   0]
    [ 21 125]
    sage: T.target(e)
    [ 25   0]
    [ 21 625]
    sage: T.origin(T.opposite(e)) == T.target(e)
    True
    sage: e.is_immutable(), T.p, T._p
    (True, 5, 5)
    sage: rev, gamma = Edge(False, 7); rev, gamma
    (False, 7)
"""

from sage.all import ZZ, matrix


class Edge:
    r"""
    An edge of the Bruhat-Tits tree attached to an S-arithmetic group: an element ``gamma`` of the group of level
    `N` and a flag ``reverse`` that says whether the edge is the opposite of the one represented by ``gamma``
    (``sarithgroup.BTEdge``). Iterating gives ``reverse, gamma`` (callers unpack ``rev, gamma = e``).

    Immutable (the attributes cannot be assigned) and hashable: two edges with the same flag and the same element are
    equal (the old class compared by identity).

    EXAMPLES::

        sage: from darmonpoints.sgroups.bt_tree import Edge
        sage: e = Edge(True, 5)
        sage: rev, gamma = e
        sage: (rev, gamma), list(e), repr(e), repr(Edge(False, 5))
        ((True, 5), [True, 5], '(5)^-', '(5)^+')
        sage: e == Edge(True, 5), e == Edge(False, 5), hash(e) == hash(Edge(True, 5))
        (True, False, True)
        sage: e.reverse = False
        Traceback (most recent call last):
        ...
        AttributeError: Edge is immutable
    """

    __slots__ = ("_reverse", "_gamma")

    def __init__(self, reverse, gamma):
        try:
            gamma.set_immutable()
        except AttributeError:
            pass
        object.__setattr__(self, "_reverse", reverse)
        object.__setattr__(self, "_gamma", gamma)

    @property
    def reverse(self):
        r"""
        EXAMPLES::

            sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree, Edge
            sage: Edge(True, 1).reverse
            True
        """
        return self._reverse

    @property
    def gamma(self):
        r"""
        EXAMPLES::

            sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree, Edge
            sage: Edge(True, 1).gamma
            1
        """
        return self._gamma

    def __setattr__(self, name, value):
        raise AttributeError("Edge is immutable")

    def __delattr__(self, name):
        raise AttributeError("Edge is immutable")

    def __iter__(self):
        return iter([self._reverse, self._gamma])

    def __repr__(self):
        return "(%s)^%s" % (self._gamma, "+" if self._reverse is False else "-")

    _repr_ = __repr__

    def __eq__(self, other):
        return isinstance(other, Edge) and self._reverse == other._reverse and self._gamma == other._gamma

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash((self._reverse, self._gamma))


def _val(n, p):
    r"""
    The `p`-adic valuation of the Python integer ``n`` (``None`` for 0, standing for infinity).

    EXAMPLES::

        sage: from darmonpoints.sgroups.bt_tree import _val
        sage: _val(48, 2), _val(0, 2), _val(7, 3)
        (4, None, 0)
    """
    if n == 0:
        return None
    v = 0
    while n % p == 0:
        n //= p
        v += 1
    return v


def _lift(a):
    r"""
    The integer that a `p`-adic number (or an integer) stands for, as Sage's tree takes it: ``ZZ(a.lift())``.

    EXAMPLES::

        sage: from darmonpoints.sgroups.bt_tree import _lift
        sage: _lift(Qp(5, 10)(7)), _lift(-3)
        (7, -3)
    """
    try:
        return int(ZZ(a.lift()))
    except AttributeError:
        return int(ZZ(a))


def _entries(M):
    r"""
    The four entries ``a, b, c, d`` of a `2 \times 2` matrix (a Sage matrix over `\ZZ`, `\QQ_p` or ..., or a sequence
    of four numbers or two rows) as Python integers.

    EXAMPLES::

        sage: from darmonpoints.sgroups.bt_tree import _entries
        sage: _entries(matrix(ZZ, 2, 2, [1, 2, 3, 4])), _entries([[1, 2], [3, 4]]), _entries(matrix(Qp(3, 5), 2, 2, [1, 3, 0, 1]))
        ((1, 2, 3, 4), (1, 2, 3, 4), (1, 3, 0, 1))
    """
    if hasattr(M, "base_ring") and hasattr(M, "list"):
        lst = M.list()
        if M.base_ring() is ZZ:
            return tuple(int(x) for x in lst)
        return tuple(_lift(x) for x in lst)
    lst = list(M)
    if len(lst) == 2:
        lst = [x for row in lst for x in row]
    return tuple(_lift(x) for x in lst)


class BruhatTitsTree:
    r"""
    The `(p+1)`-regular tree of `\mathrm{PGL}_2(\QQ_p)`, for a prime ``p`` (including 2).

    EXAMPLES::

        sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree
        sage: T = BruhatTitsTree(3)
        sage: T.edge(matrix(ZZ, 2, 2, [0, -1, 3, 0]))
        [0 1]
        [3 0]
        sage: T.edges_leaving_origin()
        [
        [0 1]  [3 0]  [0 1]  [0 1]
        [3 0], [0 1], [3 1], [3 2]
        ]
        sage: v = T.vertex(matrix(ZZ, 2, 2, [7, 5, 8, 9])); v
        [1 0]
        [0 1]
        sage: len(T.leaving_edges(v)), len(set(T.entering_edges(v)))
        (4, 4)
        sage: BruhatTitsTree(4)
        Traceback (most recent call last):
        ...
        ValueError: input (4) must be prime
        sage: BruhatTitsTree(2).edge(matrix(ZZ, 2, 2, [4, 1, 2, 3]))
        [0 1]
        [2 1]
    """

    def __init__(self, p):
        if not ZZ(p).is_prime():
            raise ValueError("input (%s) must be prime" % p)
        self._p = ZZ(p)
        self._ip = int(self._p)
        self._leaving_origin = None

    @property
    def p(self):
        return self._p

    def __eq__(self, other):
        return isinstance(other, BruhatTitsTree) and self._p == other._p

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(("BruhatTitsTree", int(self._p)))

    def __repr__(self):
        return "Bruhat-Tits tree of PGL_2(Q_%s)" % self._p

    _repr_ = __repr__

    @staticmethod
    def _mat(a, b, c, d):
        r"""
        EXAMPLES::

            sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree, Edge
            sage: BruhatTitsTree._mat(1, 2, 3, 4).is_immutable()
            True
        """
        m = matrix(ZZ, 2, 2, [a, b, c, d])
        m.set_immutable()
        return m

    def _scaled(self, M):
        r"""
        The entries of ``M`` divided by the largest power of `p` that divides them all; ``NotImplementedError`` if
        the matrix is not invertible.

        EXAMPLES::

            sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree, Edge
            sage: BruhatTitsTree(3)._scaled(matrix(ZZ, 2, 2, [3, 6, 9, 3]))
            (1, 2, 3, 1, -5)
        """
        p = self._ip
        a, b, c, d = _entries(M)
        det = a * d - b * c
        if det == 0:
            raise NotImplementedError("matrix must be invertible")
        v = min(_val(x, p) for x in (a, b, c, d) if x != 0)
        if v:
            q = p**v
            a, b, c, d = a // q, b // q, c // q, d // q
            det //= q * q
        return a, b, c, d, det

    def edge(self, M):
        r"""
        The normal form of the edge of the matrix ``M`` (invertible, with entries in `\ZZ` or `\QQ_p`; `p`-adic
        entries are lifted to integers).

        EXAMPLES::

            sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree
            sage: BruhatTitsTree(7).edge(matrix(ZZ, 2, 2, [1, 0, 0, 1]))
            [1 0]
            [0 1]
            sage: BruhatTitsTree(7).edge(matrix(ZZ, 2, 2, [7, 0, 0, 1]))
            [7 0]
            [0 1]
            sage: BruhatTitsTree(7).edge(matrix(ZZ, 2, 2, [0, 0, 0, 0]))
            Traceback (most recent call last):
            ...
            NotImplementedError: matrix must be invertible
        """
        p = self._ip
        a, b, c, d, det = self._scaled(M)
        vdet = _val(det, p)
        m00 = _val(a, p)
        m01 = _val(b, p)
        if m01 is None or (m00 is not None and m00 <= m01):
            tmp = vdet - m00
            bigpower = p ** (1 + tmp)
            r = a // p**m00
            s = pow(r, -1, bigpower)
            r = (c * s) % bigpower
            return self._mat(p**m00, 0, r, bigpower // p)
        tmp = vdet - m01
        bigpower = p**tmp
        r = b // p**m01
        s = pow(r, -1, bigpower)
        r = (d * s) % bigpower
        return self._mat(0, p**m01, bigpower, r)

    def vertex(self, M):
        r"""
        The normal form of the vertex of the matrix ``M``.

        EXAMPLES::

            sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree
            sage: BruhatTitsTree(7).vertex(matrix(ZZ, 2, 2, [7, 1, 0, 1]))
            [1 0]
            [1 7]
        """
        p = self._ip
        a, b, c, d, det = self._scaled(M)
        m00 = _val(a, p)
        m01 = _val(b, p)
        if m01 is not None and (m00 is None or m01 < m00):
            a, b, c, d = b, a, d, c
            m00 = m01
        tmp = _val(det, p) - m00
        bigpower = p**tmp
        r = a // p**m00
        s = pow(r, -1, bigpower)
        r = ((c % bigpower) * s) % bigpower
        return self._mat(p**m00, 0, r, bigpower)

    def target(self, e, normalized=False):
        r"""
        The target vertex of the edge ``e``.

        EXAMPLES::

            sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree, Edge
            sage: T = BruhatTitsTree(5); e = T.edge(matrix(ZZ, 2, 2, [1, 0, 0, 5]))
            sage: T.target(e) == T.target(e, normalized=True) == T.vertex(e)
            True
        """
        return e if normalized else self.vertex(e)

    def _opposite_entries(self, e, normalized):
        r"""
        EXAMPLES::

            sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree, Edge
            sage: BruhatTitsTree(5)._opposite_entries(matrix(ZZ, 2, 2, [1, 2, 3, 4]), True)
            (10, 1, 20, 3)
        """
        if not normalized:
            e = self.edge(e)
        a, b, c, d = _entries(e)
        return b * self._ip, a, d * self._ip, c

    def origin(self, e, normalized=False):
        r"""
        The origin vertex of the edge ``e``.

        EXAMPLES::

            sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree, Edge
            sage: T = BruhatTitsTree(5); e = T.edge(matrix(ZZ, 2, 2, [1, 0, 0, 5]))
            sage: T.origin(e) == T.origin(e, normalized=True), T.origin(e) == T.target(T.opposite(e))
            (True, True)
        """
        return self.vertex(self._opposite_entries(e, normalized))

    def opposite(self, e):
        r"""
        The edge with the opposite orientation.

        EXAMPLES::

            sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree
            sage: T = BruhatTitsTree(7); e = matrix(ZZ, 2, 2, [1, 0, 0, 1])
            sage: T.opposite(e), T.opposite(T.opposite(e)) == T.edge(e)
            (
            [0 1]
            [7 0], True
            )
        """
        return self.edge(self._opposite_entries(e, True))

    def edges_leaving_origin(self):
        r"""
        The `p + 1` edges leaving the vertex of `\ZZ_p^2`.

        EXAMPLES::

            sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree, Edge
            sage: len(BruhatTitsTree(7).edges_leaving_origin())
            8
        """
        if self._leaving_origin is None:
            p = self._ip
            lst = [self.edge(self._mat(0, -1, p, 0))]
            lst.extend(self.edge(self._mat(p, i, 0, 1)) for i in range(p))
            self._leaving_origin = lst
        return list(self._leaving_origin)

    def leaving_edges(self, M):
        r"""
        The `p + 1` edges leaving the vertex of ``M`` (a Sage matrix).

        EXAMPLES::

            sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree, Edge
            sage: T = BruhatTitsTree(3); T.leaving_edges(T.vertex(matrix(ZZ, 2, 2, [3, 0, 0, 1])))[0]
            [0 1]
            [1 0]
        """
        return [self.edge(M * A) for A in self.edges_leaving_origin()]

    def entering_edges(self, v):
        r"""
        The `p + 1` edges entering the vertex ``v``.

        EXAMPLES::

            sage: from darmonpoints.sgroups.bt_tree import BruhatTitsTree, Edge
            sage: T = BruhatTitsTree(3); v = T.vertex(matrix(ZZ, 2, 2, [3, 0, 0, 1]))
            sage: all(T.target(e) == v for e in T.entering_edges(v))
            True
        """
        return [self.opposite(e) for e in self.leaving_edges(v)]
