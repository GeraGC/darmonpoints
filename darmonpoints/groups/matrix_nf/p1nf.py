r"""
The projective line `\mathbb{P}^1(O_F/N)` over the ring of integers of a number field (WP 2a4 part ii): the successor of
``my_p1list_nf.py`` (``MyMSymbol``, ``P1NFList``, ``my_p1NFlist``, ``lift_to_sl2_Ok``, ``make_coprime``, ``psi``,
``normalize_tuple``, ``new_is_coprime``, ``new_is_zero``).

The code is a faithful port: the representatives of the list, their order (they enter the cusp tables) and the
normalization are those of the old module, which in turn is Maite Aranes' ``sage.modular.modsym.p1list_nf`` with the
checks removed (there is **no check** of the arguments of :func:`normalize_tuple`: a pair that is not coprime to the
level either raises an arithmetic error from the ideal arithmetic or is normalized to something meaningless; the zero
pair is normalized to the cusp `(0 : 1)`).

Differences from the old module (named deviations):

- The old global ``_level_cache`` (a module-level dictionary keyed by the level) is gone. The data that the
  normalization needs for a level is cached in a dictionary that the caller owns: :class:`P1NF` keeps one for its level;
  :func:`normalize_tuple` takes it as the optional argument ``cache`` (no cache by default).
- ``P1NFList.lift_to_sl2_Ok(i)`` of the old class called ``self[i].lift_to_sl2_Ok()``, a method that its symbol class
  (``MyMSymbol``, "gutted" in 2019) does not have: it always raised ``AttributeError``. :meth:`P1NF.lift_to_sl2_Ok`
  raises ``NotImplementedError`` (use :func:`lift_to_sl2_Ok` on ``(N, c, d)``). Old defect, listed in the report.
- The symbol class (:class:`P1NFSymbol`) can be unpacked (``c, d = symbol``): the old ``MyMSymbol`` could not (it only had
  ``tuple()``), so the old ``find_matrix_from_cusp`` of a number field, which unpacks the result of ``normalize``, always
  raised ``TypeError`` (old defect, pinned by the 2a3 tests for the module function, which keeps that behaviour when it is
  given an old ``P1NFList``). With a :class:`P1NF` it works, which is what :class:`BianchiMatrixGroup` relies on.

EXAMPLES::

    sage: from darmonpoints.groups.matrix_nf.p1nf import P1NF, lift_to_sl2_Ok
    sage: F.<w> = NumberField(x^2 + 1)
    sage: P = P1NF(F.ideal(2 + w))
    sage: P
    The projective line over the ring of integers modulo the Fractional ideal (w + 2)
    sage: len(P), [s.tuple() for s in P]
    (6, [(0, 1), (1, -2*w), (1, -w), (1, 0), (1, w), (1, 2*w)])
    sage: P.normalize(3, 1 + w).tuple()
    (1, w)
    sage: P.apply_S(1), P.apply_TS(1), P.apply_T_alpha(2, w), P.apply_J_epsilon(2, w, 1)
    (5, 0, 3, 1)
    sage: a, b, c, d = lift_to_sl2_Ok(P.N(), F(1), w); a * d - b * c
    1
"""

from sage.arith.misc import divisors
from sage.misc.misc_c import prod
from sage.structure.richcmp import richcmp, richcmp_method

__all__ = [
    "P1NFSymbol",
    "P1NF",
    "p1nf_list",
    "lift_to_sl2_Ok",
    "make_coprime",
    "psi",
    "normalize_tuple",
    "is_coprime_ideals",
    "is_zero_ideal",
]


class P1NFSymbol:
    r"""
    A point `(c : d)` of the projective line, as the pair of its coordinates (the old ``MyMSymbol``: it does
    essentially nothing but hold the pair; this class can also be unpacked).

    EXAMPLES::

        sage: from darmonpoints.groups.matrix_nf.p1nf import P1NFSymbol
        sage: s = P1NFSymbol(1, 2)
        sage: s, s.tuple(), s == P1NFSymbol(1, 2), s == (1, 2), hash(s) == hash((1, 2))
        ((1, 2), (1, 2), True, False, True)
        sage: c, d = s; c, d
        (1, 2)
    """

    def __init__(self, c, d):
        self._c = c
        self._d = d

    def __repr__(self):
        return "{}".format(self.tuple())

    def __iter__(self):
        # (a deviation from the old MyMSymbol, which had none: see the module docstring)
        return iter(self.tuple())

    def tuple(self):
        r"""
        The pair `(c, d)`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.p1nf import P1NFSymbol
            sage: P1NFSymbol(3, 4).tuple()
            (3, 4)
        """
        return (self._c, self._d)

    def __eq__(self, other):
        return isinstance(other, P1NFSymbol) and self.tuple() == other.tuple()

    def __hash__(self):
        return hash(self.tuple())


@richcmp_method
class P1NF:
    r"""
    The projective line `\mathbb{P}^1(R/N)`, `R` the ring of integers of a number field and `N` an integral ideal: the
    list of its normalized points (:func:`p1nf_list`) with the right action of the matrices `S`, `TS`, `T_\alpha`,
    `J_\epsilon` on the indices. The points are :class:`P1NFSymbol` objects; ``P[i]`` is the i-th, ``P.list()`` the
    list, ``len(P)`` its length. Two lines compare like their levels.

    EXAMPLES::

        sage: from darmonpoints.groups.matrix_nf.p1nf import P1NF
        sage: F.<a> = NumberField(x^2 + 5)
        sage: P = P1NF(F.ideal(3, a - 1)); P
        The projective line over the ring of integers modulo the Fractional ideal (3, a + 2)
        sage: len(P), P.N()
        (4, Fractional ideal (3, a + 2))
        sage: P < P1NF(F.ideal(a)), P == P1NF(F.ideal(3, a - 1))
        (True, True)
    """

    def __init__(self, N):
        self._N = N
        self._cache = {}
        self._list = p1nf_list(N, cache=self._cache)
        # The list is not sorted, so positions are found with a dictionary (the first occurrence of a symbol)
        self._positions = {}
        for i, sym in enumerate(self._list):
            self._positions.setdefault(sym, i)

    def _position(self, sym):
        r"""
        The position in the list of the normalized symbol ``sym``; ``ValueError`` if it is not there.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.p1nf import P1NF
            sage: F.<w> = NumberField(x^2 + 1)
            sage: P = P1NF(F.ideal(3)); P._position(P[4]), P._position(P.normalize(0, 5))
            (4, 0)
            sage: P._position((0, 1))
            Traceback (most recent call last):
            ...
            ValueError: (0, 1) is not in the list of M-symbols
        """
        try:
            return self._positions[sym]
        except KeyError:
            raise ValueError("%s is not in the list of M-symbols" % (sym,))

    def __richcmp__(self, other, op):
        if not isinstance(other, P1NF):
            raise ValueError("You can only compare with another P1NF")
        return richcmp(self._N, other._N, op)

    def __hash__(self):
        return hash(self._N)

    def __getitem__(self, n):
        return self._list[n]

    def __len__(self):
        return len(self._list)

    def __repr__(self):
        return "The projective line over the ring of integers modulo the %s" % self._N

    def list(self):
        r"""
        The underlying list (not a copy).

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.p1nf import P1NF
            sage: F.<w> = NumberField(x^2 + 1)
            sage: P = P1NF(F.ideal(2 + w)); P.list() is P.list(), len(P.list())
            (True, 6)
        """
        return self._list

    def N(self):
        r"""
        The level.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.p1nf import P1NF
            sage: F.<w> = NumberField(x^2 + 1)
            sage: P1NF(F.ideal(2 + w)).N()
            Fractional ideal (w + 2)
        """
        return self._N

    def normalize(self, c, d, with_scalar=False):
        r"""
        The normalized representative of the class of ``(c, d)`` (:func:`normalize_tuple` at the level of this line,
        with the cache of the line). With ``with_scalar`` the pair ``(u, symbol)``: a scalar `u` with `(u c', u d')`
        congruent to `(c, d)` modulo `N`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.p1nf import P1NF
            sage: F.<w> = NumberField(x^2 + 1)
            sage: P = P1NF(F.ideal(3)); P.normalize(2, 4 + w).tuple(), P.normalize(2, 4 + w, with_scalar=True)
            ((1, -w - 1), (-1, (1, -w - 1)))
        """
        return normalize_tuple(self._N, (c, d), with_scalar, cache=self._cache)

    def lift_to_sl2_Ok(self, i):
        r"""
        Not implemented: the old method called a method that its symbol class does not have (``AttributeError``
        always). Use :func:`lift_to_sl2_Ok` on ``(P.N(), c, d)``.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.p1nf import P1NF
            sage: F.<w> = NumberField(x^2 + 1)
            sage: P1NF(F.ideal(3)).lift_to_sl2_Ok(2)
            Traceback (most recent call last):
            ...
            NotImplementedError: the old P1NFList.lift_to_sl2_Ok always failed; use lift_to_sl2_Ok(N, c, d)
        """
        raise NotImplementedError("the old P1NFList.lift_to_sl2_Ok always failed; use lift_to_sl2_Ok(N, c, d)")

    def apply_S(self, i):
        r"""
        The index of the image of the i-th point under the right action of `S = [0, -1; 1, 0]`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.p1nf import P1NF
            sage: F.<w> = NumberField(x^2 + 1)
            sage: P = P1NF(F.ideal(2 + w)); P.apply_S(1), all(P.apply_S(P.apply_S(j)) == j for j in range(len(P)))
            (5, True)
        """
        c, d = self._list[i].tuple()
        return self._position(self.normalize(d, -c))

    def apply_TS(self, i):
        r"""
        The index of the image of the i-th point under the right action of `TS = [1, -1; 0, 1]`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.p1nf import P1NF
            sage: F.<w> = NumberField(x^2 + 1)
            sage: P = P1NF(F.ideal(2 + w)); P.apply_TS(1), all(P.apply_TS(P.apply_TS(P.apply_TS(j))) == j for j in range(len(P)))
            (0, True)
        """
        c, d = self._list[i].tuple()
        return self._position(self.normalize(c + d, -c))

    def apply_T_alpha(self, i, alpha=1):
        r"""
        The index of the image of the i-th point under the right action of `T_\alpha = [1, \alpha; 0, 1]`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.p1nf import P1NF
            sage: F.<w> = NumberField(x^2 + 1)
            sage: P = P1NF(F.ideal(2 + w)); P.apply_T_alpha(2, w), P.apply_T_alpha(2, 2 + w), P.apply_T_alpha(0)
            (3, 2, 0)
        """
        c, d = self._list[i].tuple()
        return self._position(self.normalize(c, alpha * c + d))

    def apply_J_epsilon(self, i, e1, e2=1):
        r"""
        The index of the image of the i-th point under the right action of `J_\epsilon = [e_1, 0; 0, e_2]` (units).

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.p1nf import P1NF
            sage: F.<w> = NumberField(x^2 + 1)
            sage: P = P1NF(F.ideal(2 + w)); P.apply_J_epsilon(2, w, 1), P.apply_J_epsilon(2, -1), P.apply_J_epsilon(2, 1, w)
            (1, 4, 5)
        """
        c, d = self._list[i].tuple()
        return self._position(self.normalize(c * e1, d * e2))


def is_coprime_ideals(I, J):
    r"""
    Whether the ideals ``I`` and ``J`` are coprime (their sum has the generator 1; the old ``new_is_coprime``).

    EXAMPLES::

        sage: from darmonpoints.groups.matrix_nf.p1nf import is_coprime_ideals
        sage: F.<w> = NumberField(x^2 + 5)
        sage: is_coprime_ideals(F.ideal(3), F.ideal(2)), is_coprime_ideals(F.ideal(3), F.ideal(3, w + 1))
        (True, False)
    """
    return (I + J).gens_reduced()[0] == 1


def is_zero_ideal(I):
    r"""
    Whether the ideal ``I`` is zero (the old ``new_is_zero``).

    EXAMPLES::

        sage: from darmonpoints.groups.matrix_nf.p1nf import is_zero_ideal
        sage: F.<w> = NumberField(x^2 + 1)
        sage: is_zero_ideal(F.ideal(0)), is_zero_ideal(F.ideal(w))
        (True, False)
    """
    return I.gens_reduced()[0] == 0


def p1nf_list(N, cache=None):
    r"""
    The list of the normalized points of `\mathbb{P}^1(R/N)` (:class:`P1NFSymbol` objects, in the order of the old
    ``my_p1NFlist``): `(0 : 1)`, the points `(1 : r)` for `r` in ``N.residues()``, then, for each divisor `D` of `N`
    other than 1 and `N`, the points with associated divisor `D`. Its length is :func:`psi` of `N`. ``cache`` is the
    dictionary of :func:`normalize_tuple`.

    EXAMPLES::

        sage: from darmonpoints.groups.matrix_nf.p1nf import p1nf_list, psi
        sage: F.<a> = NumberField(x^2 + 23)
        sage: N = F.ideal(3)
        sage: len(p1nf_list(N)) == psi(N)
        True
        sage: F.<w> = NumberField(x^2 + 1)
        sage: L = p1nf_list(F.ideal(6)); len(L) == psi(F.ideal(6)), [s.tuple() for s in L][:3]
        (True, [(0, 1), (1, -2*w - 2), (1, -w - 2)])
    """
    k = N.number_field()

    L = [P1NFSymbol(0, 1)]
    # N.residues() = iterator through the residues mod N
    L = L + [P1NFSymbol(k(1), r) for r in N.residues()]

    for D in divisors(N):
        if not D.is_trivial() and D != N:
            # we find Dp ideal coprime to N, in inverse class to D

            Dp = k.ideal(1)
            c = D.gens_reduced()[0]

            # now we find all the (c,d)'s which have associated divisor D
            J = N / D
            I = D + J
            for d in J.residues():
                if is_coprime_ideals(I, k.ideal(d)):
                    M = D.prime_to_idealM_part(J)
                    u = (Dp * M).element_1_mod(J)
                    d1 = u * d + (1 - u)
                    L.append(normalize_tuple(N, (c, d1), cache=cache))
    return L


def lift_to_sl2_Ok(N, c, d):
    r"""
    Lift a pair `(c, d)` to an element of `SL_2(O_k)`: a list ``[a, b, c', d']`` of integral elements, the entries of a
    matrix of determinant 1 whose lower row is congruent to `(c, d)` modulo the ideal ``N``. ``ValueError`` if `(c, d)`
    is `(0, 0)` or if ``<c> + <d>`` is not coprime to ``N``. (Elements of the number field, or Python ``int``: a Sage ``Integer`` may fail inside the ideal
    arithmetic, as in the old function; the special cases return the Python integer 1 in the list, as the old function
    did.)

    EXAMPLES::

        sage: from darmonpoints.groups.matrix_nf.p1nf import lift_to_sl2_Ok
        sage: F.<a> = NumberField(x^2 + 23)
        sage: N = F.ideal(3)
        sage: M = matrix(F, 2, lift_to_sl2_Ok(N, F(1), a)); M.det(), M[1, 0], M[1, 1]
        (1, 1, a)
        sage: M = matrix(F, 2, lift_to_sl2_Ok(N, F(0), a)); M.det(), (M[1][0] in N) and (M[1][1] - a in N)
        (1, True)
        sage: lift_to_sl2_Ok(N, F(0), F(0))
        Traceback (most recent call last):
        ...
        ValueError: Cannot lift (0, 0) to an element of Sl2(Ok).
        sage: lift_to_sl2_Ok(N, F(3), F(6))
        Traceback (most recent call last):
        ...
        ValueError: <3> + <6> and the Fractional ideal (3) are not coprime.
    """
    k = N.number_field()
    if type(c) is int:
        c = k(c)
    if type(d) is int:
        d = k(d)

    # check the input
    if c == 0 and d == 0:
        raise ValueError("Cannot lift (%s, %s) to an element of Sl2(Ok)." % (c, d))
    if not is_coprime_ideals(N, k.ideal(c, d)):
        raise ValueError("<%s> + <%s> and the %s are not coprime." % (c, d, N))
    # a few special cases
    if (c - 1).mod(N) == 0:
        return [k(0), k(-1), 1, d]
    if (d - 1).mod(N) == 0:
        return [k(1), k(0), c, 1]
    if c == 0:  # and d!=1, so won't happen for normalized M-symbols (c: d)
        it = k.primes_of_degree_one_iter()
        q = k.ideal(1)
        while not (is_coprime_ideals(q, d) and (q * N).is_principal()):
            q = next(it)
        m = (q * N).gens_reduced()[0]
        B = k.ideal(m).element_1_mod(k.ideal(d))
        return [(1 - B) / d, -B / m, m, d]
    if d == 0:  # and c!=1, so won't happen for normalized M-symbols (c: d)
        it = k.primes_of_degree_one_iter()
        q = k.ideal(1)
        while not (is_coprime_ideals(q, c) and (q * N).is_principal()):
            q = next(it)
        m = (q * N).gens_reduced()[0]
        B = k.ideal(c).element_1_mod(k.ideal(m))
        return [(1 - B) / m, -B / c, c, m]

    c, d = make_coprime(N, c, d)

    B = k.ideal(c).element_1_mod(k.ideal(d))
    b = -B / c
    a = (1 - B) / d
    return [a, b, c, d]


def make_coprime(N, c, d):
    r"""
    ``(c, d')`` with `d'` congruent to `d` modulo ``N`` and `\langle c \rangle + \langle d' \rangle = R`.

    EXAMPLES::

        sage: from darmonpoints.groups.matrix_nf.p1nf import make_coprime, is_coprime_ideals
        sage: F.<a> = NumberField(x^2 + 23)
        sage: N = F.ideal(3, a - 1)
        sage: c, dp = make_coprime(N, 2*a, a + 1)
        sage: F.ideal(c).is_coprime(dp), (dp - (a + 1)) in N
        (True, True)
    """
    k = N.number_field()
    if is_coprime_ideals(k.ideal(c), k.ideal(d)):
        return c, d
    else:
        q = k.ideal(c).prime_to_idealM_part(d)
        it = k.primes_of_degree_one_iter()
        r = k.ideal(1)
        qN = q * N
        while not (is_coprime_ideals(r, c) and (r * qN).is_principal()):
            r = next(it)
        m = (r * qN).gens_reduced()[0]
        d1 = d + m
        return c, d1


def psi(N):
    r"""
    The index `[\Gamma : \Gamma_0(N)]`, `\Gamma = GL(2, R)`: the number of points of `\mathbb{P}^1(R/N)`.
    ``ValueError`` if ``N`` is not integral.

    EXAMPLES::

        sage: from darmonpoints.groups.matrix_nf.p1nf import psi
        sage: F.<a> = NumberField(x^2 + 23)
        sage: psi(F.ideal(3, a - 1)), psi(F.ideal(5))
        (4, 26)
        sage: psi(F.ideal(1/2))
        Traceback (most recent call last):
        ...
        ValueError: psi only defined for integral ideals
    """
    if not N.is_integral():
        raise ValueError("psi only defined for integral ideals")

    return prod([(np + 1) * np ** (e - 1) for np, e in [(p.absolute_norm(), e) for p, e in N.factor()]])


def normalize_tuple(N, elt, with_scalar=False, cache=None):
    r"""
    The normalized representative of the class of the pair ``elt = (c, d)`` in `\mathbb{P}^1(R/N)`, as a
    :class:`P1NFSymbol`; with ``with_scalar`` the pair ``(u, symbol)`` with `(u c', u d')` congruent to `(c, d)`
    modulo `N`. **No check**: see the module docstring. ``cache`` is an optional dictionary (the caller's) in which
    the factorization data of ``N`` is kept between calls. The data is keyed by the level, so one dictionary may be used
    for several levels.

    EXAMPLES::

        sage: from darmonpoints.groups.matrix_nf.p1nf import normalize_tuple
        sage: F.<w> = NumberField(x^2 + 1)
        sage: N = F.ideal(3)
        sage: normalize_tuple(N, (2, 4 + w)), normalize_tuple(N, (0, 3)), normalize_tuple(N, (3, 2))
        ((1, -w - 1), (0, 1), (0, 1))
        sage: normalize_tuple(N, (2, 4 + w), with_scalar=True)
        (-1, (1, -w - 1))
        sage: cache = {}
        sage: a = normalize_tuple(F.ideal(6), (2, 3), cache=cache)
        sage: normalize_tuple(F.ideal(15), (3, 5), cache=cache) == normalize_tuple(F.ideal(15), (3, 5))
        True
    """
    k = N.number_field()
    R = k.ring_of_integers()
    # (plain integers, such as a coordinate 1 of an M-symbol, would not be
    # accepted by the ideal arithmetic below)
    c, d = (k(o) for o in elt)

    if c.mod(N) == 0:
        if with_scalar:
            return N.reduce(d), P1NFSymbol(k(0), k(1))
        else:
            return P1NFSymbol(k(0), k(1))
    if d.mod(N) == 0:
        if with_scalar:
            return N.reduce(c), P1NFSymbol(k(1), k(0))
        else:
            return P1NFSymbol(k(1), k(0))
    if is_coprime_ideals(N, c):
        cinv = R(c).inverse_mod(N)
        if with_scalar:
            return N.reduce(c), P1NFSymbol(1, N.reduce(d * cinv))
        else:
            return P1NFSymbol(1, N.reduce(d * cinv))

    data = None if cache is None else cache.get("level_data", {}).get(N)
    if data is not None:
        Lfacs, Lxs = data
    else:
        Lfacs = [p**e for p, e in N.factor()]
        Lxs = [(N / p).element_1_mod(p) for p in Lfacs]
        # Lfacs, Lxs only depend of the ideal: same lists every time we
        # call normalize for a given level, so the caller may store the lists.
        if cache is not None:
            cache.setdefault("level_data", {})[N] = (Lfacs, Lxs)
    u = 0  # normalizer factor
    p_i = 0
    for p in Lfacs:
        if is_coprime_ideals(p, c):
            inv = c.inverse_mod(p)
        else:
            inv = d.inverse_mod(p)
        u = u + inv * Lxs[p_i]
        p_i = p_i + 1
    c, d = (N.reduce(u * c), N.reduce(u * d))
    if (c - 1).mod(N) == 0:
        c = R(1)
    if with_scalar:
        return u.inverse_mod(N), P1NFSymbol(c, d)
    else:
        return P1NFSymbol(c, d)
