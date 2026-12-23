r"""
Relations of a presentation and what can be computed from them (WP 2a1): successor of
``ArithGroup_generic.get_relation_words``, ``get_relation_matrix``, ``check_word``, ``_calculate_relation``,
``calculate_weight_zero_word`` and ``decompose_into_commutators`` (arithgroup_generic.py), and of
``kleinian.simplify_presentation``.

The functions take either a **parent** following the protocol of :mod:`darmonpoints.groups.element` (``gens()``,
``get_relation_words()``, ``B``) or, where they only need the relators, the list of **relation words** (Tietze words)
and the number of generators. Elements are built with :class:`~darmonpoints.groups.element.GroupElement` only; this
module does not need a group class.

Old behaviours worth knowing:

- With no relators, the old ``_calculate_relation`` returns ``[]`` for *any* weight vector
  (arithgroup_generic.py:704). :func:`calculate_relation` keeps that, but :func:`weight_in_relation_lattice` (and so
  :meth:`GroupElement.is_trivial_in_abelianization` and :func:`calculate_weight_zero_word`) does not build on it: the
  lattice of a free group is zero, so only the weight 0 is trivial.
- The relation matrix is returned immutable (the old one was a cached mutable matrix).
- The old ``verbose`` messages of ``decompose_into_commutators`` are not written.
"""

from collections import Counter

from sage.matrix.constructor import Matrix as matrix
from sage.modules.free_module_element import free_module_element as vector
from sage.rings.integer_ring import Z as ZZ

from ..core.errors import WordCheckError
from .element import GroupElement
from .words import get_weight_vector, multiply_out

__all__ = [
    "RelationLattice",
    "relation_words",
    "relation_matrix",
    "weight_in_relation_lattice",
    "check_word",
    "calculate_relation",
    "calculate_weight_zero_word",
    "decompose_into_commutators",
    "simplify_presentation",
]


def _presentation(rels, ngens=None):
    r"""
    ``(relation words, number of generators)`` of a parent or of a list of relation words.
    """
    if isinstance(rels, RelationLattice):
        return rels.rel_words, rels.ngens
    if hasattr(rels, "get_relation_words"):
        return rels.get_relation_words(), (len(rels.gens()) if ngens is None else ngens)
    return rels, ngens


def _lattice(rels, ngens=None):
    if isinstance(rels, RelationLattice):
        return rels
    rel_words, ngens = _presentation(rels, ngens)
    _need_ngens(ngens)
    return RelationLattice(rel_words, ngens)


def _need_ngens(ngens):
    if ngens is None:
        raise ValueError("the number of generators is needed when the relators are given as a list of words")


class RelationLattice:
    r"""
    The row lattice of the relation matrix of a presentation, built once: ``contains(wt)`` is membership of a weight
    vector, ``express(wt)`` the coefficients of the relators (``ValueError`` if ``wt`` is not in the lattice). All
    the functions of this module also take a :class:`RelationLattice` where they take ``rels``; reusing one avoids
    recomputing the relation matrix and its lattice at every call (the old group class cached them).

    EXAMPLES::

        sage: from darmonpoints.groups.relations import RelationLattice
        sage: L = RelationLattice([[1, 1], [2, 2, 2]], 2)
        sage: L.contains([4, 3]), L.contains([1, 0]), L.ngens
        (True, False, 2)
    """

    def __init__(self, rel_words, ngens):
        self.rel_words = [list(r) for r in rel_words]
        self.ngens = ngens
        self.matrix = relation_matrix(self.rel_words, ngens)
        self._submodule = None
        self._hom = None

    def contains(self, wt):
        r"""
        Whether the weight vector ``wt`` lies in the row lattice of the relation matrix.

        EXAMPLES::

            sage: from darmonpoints.groups.relations import RelationLattice
            sage: L = RelationLattice([[1, 1], [1, 2, 1, 2, 1, 2]], 2)
            sage: L.contains([2, 0]), L.contains([0, 1]), L.contains([0, 6])
            (True, False, True)
        """
        if len(self.rel_words) == 0:
            return not any(wt)
        if self._submodule is None:
            self._submodule = (ZZ**self.ngens).submodule(self.matrix.rows())
        return vector(ZZ, wt) in self._submodule

    def express(self, wt):
        r"""
        The coefficients of the relators giving ``wt`` (``ValueError`` if ``wt`` is not in the lattice).

        EXAMPLES::

            sage: from darmonpoints.groups.relations import RelationLattice
            sage: L = RelationLattice([[1, 1], [1, 2, 1, 2, 1, 2]], 2)
            sage: L.express([0, 6])
            (-3, 2)
        """
        if self._hom is None:
            self._hom = (ZZ ** len(self.rel_words)).hom(self.matrix.rows())
        try:
            return self._hom.lift(wt)
        except ValueError:
            raise ValueError(
                "The weight vector %s is not in the lattice spanned by the relations (relation matrix = %s)" % (wt, self.matrix)
            )


def relation_words(parent):
    r"""
    The relation words (Tietze words) of the presentation of ``parent``.

    EXAMPLES::

        sage: from darmonpoints.groups.relations import relation_words
        sage: class P:
        ....:     def get_relation_words(self):
        ....:         return [[1, 1], [2, 1, 2, -1]]
        sage: relation_words(P())
        [[1, 1], [2, 1, 2, -1]]
    """
    return parent.get_relation_words()


def relation_matrix(rels, ngens=None):
    r"""
    The (abelian) relation matrix: one row per relator, the exponent sum of the relator in each generator.

    INPUT: ``rels`` -- a parent, or a list of relation words (then ``ngens`` is required).

    EXAMPLES::

        sage: from darmonpoints.groups.relations import relation_matrix
        sage: relation_matrix([[1, 1], [2, 1, 2, -1], [-3]], 3)
        [ 2  0  0]
        [ 0  2  0]
        [ 0  0 -1]
    """
    rel_words, ngens = _presentation(rels, ngens)
    _need_ngens(ngens)
    relation_matrix = matrix(ZZ, len(rel_words), ngens, 0)
    for i, rel in enumerate(rel_words):
        for j in rel:
            relation_matrix[i, ZZ(j).abs() - 1] += ZZ(j).sign()
    relation_matrix.set_immutable()
    return relation_matrix


def weight_in_relation_lattice(rels, word, ngens=None):
    r"""
    Whether the weight vector of the Tietze word ``word`` lies in the row lattice of the relation matrix: whether
    ``word`` is trivial in the abelianization. With no relators only the weight 0 is.

    EXAMPLES::

        sage: from darmonpoints.groups.relations import weight_in_relation_lattice
        sage: weight_in_relation_lattice([[1, 1], [2, 2, 2]], [1, 1, 1, 1, 2, 2, 2], 2)
        True
        sage: weight_in_relation_lattice([[1, 1], [2, 2, 2]], [1, 2], 2)
        False
        sage: weight_in_relation_lattice([], [1], 2), weight_in_relation_lattice([], [1, -1], 2)
        (False, True)
    """
    L = _lattice(rels, ngens)
    return L.contains(get_weight_vector(word, L.ngens))


def check_word(parent, delta, wd):
    r"""
    Check that the word ``wd`` multiplies out to the quaternion ``delta`` in the generators of ``parent``; returns
    ``wd``, raises :class:`~darmonpoints.core.errors.WordCheckError` (an ``AssertionError``) otherwise.

    EXAMPLES::

        sage: from darmonpoints.groups.relations import check_word
        sage: from darmonpoints.groups.element import GroupElement
        sage: class P:
        ....:     B = MatrixSpace(QQ, 2)
        ....:     def gens(self):
        ....:         return [GroupElement(self, quaternion_rep=matrix(QQ, 2, [1, 1, 0, 1]))]
        sage: check_word(P(), matrix(QQ, 2, [1, 2, 0, 1]), [1, 1])
        [1, 1]
        sage: check_word(P(), matrix(QQ, 2, [1, 2, 0, 1]), [1])
        Traceback (most recent call last):
        ...
        WordCheckError: ...
    """
    Ugens = [o.quaternion_rep for o in parent.gens()]
    tmp = multiply_out(wd, Ugens, parent.B.one())
    if not tmp == delta:
        raise WordCheckError("tmp = %s, delta = %s, wd = %s" % (tmp, delta, wd))
    return wd


def calculate_relation(rels, wt, separated=False, ngens=None):
    r"""
    Write the weight vector ``wt`` as a combination of the relation words, and return the corresponding
    combination of the relators: a list of words (as pairs ``(multiplicity, word)``) if ``separated`` is true, or a
    single word.

    ``ValueError`` if ``wt`` is not in the lattice spanned by the rows of the relation matrix. With no relators the
    answer is ``[]`` whatever ``wt`` is (old behaviour, see the module docstring: use
    :func:`weight_in_relation_lattice` to decide triviality).

    EXAMPLES::

        sage: from darmonpoints.groups.relations import calculate_relation
        sage: rels = [[1, 1], [2, 1, 2, -1]]
        sage: calculate_relation(rels, [2, 2])
        [-1, -1, 1, -2, -1, -2]
        sage: calculate_relation(rels, [2, 2], separated=True)
        [(1, [-1, -1]), (1, [1, -2, -1, -2])]
    """
    if ngens is None and not isinstance(rels, (RelationLattice,)) and not hasattr(rels, "get_relation_words"):
        ngens = len(wt)
    L = _lattice(rels, ngens)
    relwords = L.rel_words
    if len(relwords) == 0:
        return []
    linear_combination = L.express(wt)
    ans = []
    for i, lam in enumerate(linear_combination):
        relation = relwords[i]
        if lam == 0:
            continue
        else:
            if separated:
                if lam < 0:
                    ans.append((ZZ(-lam), relation))
                else:
                    ans.append((ZZ(lam), [-j for j in reversed(relation)]))
            else:
                if lam < 0:
                    ans += ZZ(-lam) * relation
                else:  # lam > 0
                    ans += ZZ(lam) * [-j for j in reversed(relation)]
    return ans


def calculate_weight_zero_word(parent, xlist, separated=False, lattice=None):
    r"""
    Write the formal combination ``xlist`` (pairs ``(element, multiplicity)`` of
    :class:`~darmonpoints.groups.element.GroupElement`) as a word of weight zero, by appending the relations needed
    to kill its weight. ``ValueError`` if the combination is not trivial in the abelianization; ``TypeError`` for an
    empty ``xlist`` (as the old code).

    With ``separated=True`` the answer is a list of ``(multiplicity, word)`` pairs; otherwise a single word.
    ``lattice`` (optional) is a :class:`RelationLattice` of ``parent``, to reuse across calls.

    EXAMPLES::

        sage: from darmonpoints.groups.relations import calculate_weight_zero_word, decompose_into_commutators
        sage: from darmonpoints.groups.element import GroupElement, _example_parent
        sage: G = _example_parent()
        sage: T = GroupElement(G, word_rep=[2])
        sage: calculate_weight_zero_word(G, [(T, 6)], separated=True)
        [(6, [2]), (3, [1, 1]), (2, [-2, -1, -2, -1, -2, -1])]
        sage: w = calculate_weight_zero_word(G, [(T, 6)])
        sage: w.count(1) - w.count(-1), w.count(2) - w.count(-2)
        (0, 0)
    """
    if len(xlist) == 0:
        # the old code fails here (vector(0)): kept, as a TypeError
        raise TypeError("the combination xlist is empty")
    L = lattice if lattice is not None else RelationLattice(parent.get_relation_words(), len(parent.gens()))
    weight_vector = sum(n * vector(ZZ, get_weight_vector(x.word_rep, L.ngens)) for x, n in xlist)
    if not L.contains(weight_vector):
        raise ValueError("Must yield trivial element in the abelianization (%s)" % (weight_vector,))
    rel = calculate_relation(L, weight_vector, separated=separated)
    if separated:
        return [(n, x.word_rep[:]) for x, n in xlist] + rel
    # Here the answer is a single word, so the words of xlist have to be concatenated (inverting them when the
    # multiplicity is negative, since ``n * word`` would silently give the empty word for n < 0).
    oldword = []
    for x, n in xlist:
        word = x.word_rep[:]
        if n < 0:
            word = [-i for i in reversed(word)]
            n = -n
        oldword += ZZ(n) * word
    return oldword + rel


def decompose_into_commutators(parent, gamma, n=1, lattice=None):
    r"""
    Write ``gamma ** n`` (``gamma`` a :class:`~darmonpoints.groups.element.GroupElement`) as a product of
    commutators: returns the list of pairs ``(g, w)`` of elements (words of length one and the word between) whose
    commutators are used, as the old method.

    EXAMPLES::

        sage: from darmonpoints.groups.relations import calculate_weight_zero_word, decompose_into_commutators
        sage: from darmonpoints.groups.element import GroupElement, _example_parent
        sage: G = _example_parent()
        sage: T = GroupElement(G, word_rep=[2])
        sage: [(g.word_rep, w.word_rep) for g, w in decompose_into_commutators(G, T, n=6)]
        [([-2], [2, 2, 2, 2, 1, 1, 1, 1, 1, 1, -1]),
         ([-2], [2, 2, 1, 1, 1, 1, 1, 1, -1, -1, -1]),
         ([-2], [1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1])]
    """
    oldword = calculate_weight_zero_word(parent, [(gamma, n)], lattice=lattice)
    # At this point oldword has weight vector 0
    # We use the identity:
    # C W0 g^a W1 = C [W0,g^a] g^a W0 W1
    cls = GroupElement
    commutator_list = []
    while len(oldword) > 0:
        g0 = oldword[0]
        idx = oldword.index(-g0)
        w0 = oldword[1:idx]
        g = oldword[idx]
        w1 = oldword[idx + 1 :]
        w0q = cls(parent, word_rep=w0, check=False).quaternion_rep
        gq = cls(parent, word_rep=[g], check=False).quaternion_rep
        if w0q * gq != gq * w0q:
            commutator_list.append((cls(parent, word_rep=[g], check=False), cls(parent, word_rep=w0, check=False)))
        oldword = w0 + w1
    return commutator_list


def simplify_presentation(ngens, rels, method="tietze", max_image_length=10**5):
    r"""
    Simplify the presentation with ``ngens`` generators and relators ``rels`` (Tietze words). Returns
    ``(new_rels, images, preimages)``: ``images[i]`` is the word in the new generators of the old generator
    ``i + 1``, and ``preimages[j]`` is the word in the old generators of the new generator ``j + 1`` (entries are
    Sage integers).

    - ``method="tietze"`` (default; no GAP): Tietze transformations (:func:`_tietze_simplify`): relators are
      freely and cyclically reduced, put in a canonical rotation and orientation, empty and repeated relators are
      removed, and a generator that occurs exactly once in a relator is eliminated with it. Deterministic; it
      terminates because every pass removes a generator or a relator or changes a relator towards its canonical
      form. The new generators are a subset of the old ones, so every preimage is a single letter. The output
      presentation is *not* the one of GAP. The private function also returns the log of the elementary moves that
      proves that the output presents the same group, with the stated maps (see its docstring).
      The image words of eliminated generators can grow exponentially with the number of eliminations (relators
      ``x_i = x_{i+1}^3``): an elimination that could make an image longer than ``max_image_length`` letters (bound
      counted before free cancellation) is not made, so the result is then less simplified, but still a
      presentation of the same group with the stated maps. ``max_image_length`` is not used by ``"gap"``.
    - ``method="gap"``: GAP's ``IsomorphismSimplifiedFpGroup`` (the old function of ``kleinian.py``, same output).

    ``ValueError`` (tietze) if a relator has a letter ``0`` or a letter of absolute value above ``ngens``.

    EXAMPLES::

        sage: from darmonpoints.groups.relations import simplify_presentation
        sage: simplify_presentation(2, [[1, 1], [1, 2, 1, 2, 1, 2]])
        ([[1, 1], [1, 2, 1, 2, 1, 2]], [[1], [2]], [[1], [2]])
        sage: simplify_presentation(3, [[1, 2], [2, 3, -2, -3]])
        ([[1, 2, -1, -2]], [[-1], [1], [2]], [[2], [3]])
        sage: simplify_presentation(2, [])
        ([], [[1], [2]], [[1], [2]])
        sage: chain = [[i, -(i + 1), -(i + 1), -(i + 1)] for i in range(1, 14)]
        sage: max(len(w) for w in simplify_presentation(14, chain, max_image_length=100)[1])
        81
    """
    if method == "tietze":
        new_rels, images, preimages, _ = _tietze_simplify(ngens, rels, max_image_length)
        return new_rels, images, preimages
    if method == "gap":
        return _simplify_gap(ngens, rels)
    raise ValueError("method must be 'tietze' or 'gap'")


def _simplify_gap(ngens, rels):
    from sage.libs.gap.libgap import libgap

    Fr = libgap.FreeGroup(ngens)
    gens = Fr.GeneratorsOfGroup()

    def word(w):
        ans = Fr.One()
        for i in w:
            ans = ans * (gens[abs(i) - 1] if i > 0 else gens[abs(i) - 1] ** -1)
        return ans

    G = Fr / [word(r) for r in rels]
    iso = G.IsomorphismSimplifiedFpGroup()
    H = iso.Range()
    Ggens = G.GeneratorsOfGroup()
    Hgens = H.GeneratorsOfGroup()
    images = [[ZZ(o) for o in iso.Image(g).UnderlyingElement().LetterRepAssocWord()] for g in Ggens]
    preimages = [[ZZ(o) for o in iso.PreImagesRepresentative(h).UnderlyingElement().LetterRepAssocWord()] for h in Hgens]
    new_rels = [[ZZ(o) for o in r.LetterRepAssocWord()] for r in H.RelatorsOfFpGroup()]
    return new_rels, images, preimages


# ---------------------------------------------------------------------------------------------------------------
# Tietze simplification with a log of elementary moves
# ---------------------------------------------------------------------------------------------------------------


def _inverse(w):
    return [-a for a in reversed(w)]


def _reduce(w):
    out = []
    for a in w:
        if out and out[-1] == -a:
            out.pop()
        else:
            out.append(a)
    return out


def _conj_word(c, r, eps):
    r"""The free reduction of ``c * r^eps * c^-1``."""
    return _reduce(list(c) + (list(r) if eps == 1 else _inverse(r)) + _inverse(c))


def _canonical(r):
    r"""
    ``(canon, eps, c)`` with ``canon = reduce(c * r^eps * c^-1)`` the lexicographically smallest cyclically reduced
    rotation of ``r`` or of ``r^-1`` (``r`` freely reduced).
    """
    k = 0
    while len(r) - 2 * k >= 2 and r[k] == -r[len(r) - 1 - k]:
        k += 1
    c1 = _inverse(r[:k])
    w = r[k : len(r) - k]
    best = None
    for eps, ww in ((1, w), (-1, _inverse(w))):
        for t in range(max(1, len(ww))):
            rot = ww[t:] + ww[:t]
            key = tuple(2 * abs(a) + (a < 0) for a in rot)  # smaller generators first, positive before negative
            if best is None or key < best[0]:
                best = (key, rot, eps, t, ww)
    _, rot, eps, t, ww = best
    c2 = _inverse(ww[:t])
    c = _reduce(c2 + c1)
    return rot, eps, c


def _substitute(w, x, s):
    out = []
    sinv = None
    for a in w:
        if a == x:
            out.extend(s)
        elif a == -x:
            if sinv is None:
                sinv = _inverse(s)
            out.extend(sinv)
        else:
            out.append(a)
    return _reduce(out)


def _tietze_simplify(ngens, rels, max_image_length=10**5):
    r"""
    The Tietze simplification of ``<x_1, ..., x_ngens | rels>``: ``(new_rels, images, preimages, log)``.

    **The log.** The generators keep their original labels ``1..ngens`` during the process; relators are lists of
    non-zero integers, always freely reduced, and the *current relators* are a list ``R``. The initial ``R`` is the
    list of the freely reduced input relators (a word is an element of the free group). The moves:

    - ``("replace", i, eps, c, others, result)``: ``eps`` is ``1`` or ``-1``, ``c`` a word, ``others`` a list of
      ``(j, delta, cj)`` with ``j != i`` indices of current relators, ``delta = +-1``, ``cj`` words. Precondition
      (checked by the replay): ``result`` is the free reduction of
      ``c * R[i]^eps * c^-1 * prod_j cj * R[j]^delta * cj^-1`` (product in the order of ``others``). Effect: ``R[i]``
      is replaced by ``result``; if ``result`` is empty, it is deleted from ``R`` (indices after ``i`` drop by one).
      (The group is unchanged: ``R[i]`` and ``result`` lie in the normal closure of each other and the others.)
    - ``("eliminate", i, x, e, u, v, s)``: precondition: ``R[i] == u + [e*x] + v`` with ``e = +-1`` and no letter
      ``+-x`` in ``u`` and ``v``, ``x`` still a generator, and ``s`` is ``reduce(u^-1 v^-1)`` if ``e = 1`` and
      ``reduce(v u)`` if ``e = -1`` (so that ``x = s`` in the group). Effect: ``R[i]`` is deleted, ``x`` is replaced
      by ``s`` in all the other relators (and freely reduced), and the generator ``x`` is removed.
    - ``("renumber", survivors)``: the last move; ``survivors`` is the increasing list of the remaining generators;
      they become ``1..m`` in this order.

    ``images`` of a generator that was eliminated is its ``s`` with the later eliminations substituted; of a
    survivor, its new letter. ``preimages[j]`` is the single letter of the old generator that became ``j + 1``.
    """
    ngens = int(ngens)
    rels0 = []
    for r in rels:
        r = [int(a) for a in r]
        if any(a == 0 or abs(a) > ngens for a in r):
            raise ValueError("relator %s has a letter 0 or a generator outside 1..%d" % (r, ngens))
        rels0.append(_reduce(r))
    R = rels0
    alive = set(range(1, ngens + 1))
    log = []
    elim = []  # (x, s) in order
    # eliminated generator -> {current generator: number of letters in its image word, before cancellation}
    occ = {}

    def image_lengths_ok(x, s):
        if len(s) > max_image_length:
            return False
        return all(sum(c.values()) + c[x] * (len(s) - 1) <= max_image_length for c in occ.values() if x in c)

    def canonicalize_all():
        i = 0
        while i < len(R):
            canon, eps, c = _canonical(R[i])
            if canon != R[i]:
                log.append(("replace", i, eps, c, [], canon))
                if canon:
                    R[i] = canon
                    i += 1
                else:
                    R.pop(i)
            elif not canon:  # the empty relator
                log.append(("replace", i, 1, [], [], []))
                R.pop(i)
            else:
                i += 1
        i = 1
        while i < len(R):
            j = next((j for j in range(i) if R[j] == R[i]), None)
            if j is not None:
                log.append(("replace", i, 1, [], [(j, -1, [])], []))
                R.pop(i)
            else:
                i += 1

    while True:
        canonicalize_all()
        total = sum(len(r) for r in R)
        best = None
        for i, r in enumerate(R):
            counts = {}
            for a in r:
                counts[abs(a)] = counts.get(abs(a), 0) + 1
            for x, cnt in counts.items():
                if cnt != 1:
                    continue
                pos = next(t for t, a in enumerate(r) if abs(a) == x)
                u, v, e = r[:pos], r[pos + 1 :], (1 if r[pos] > 0 else -1)
                s = _reduce(_inverse(u) + _inverse(v)) if e == 1 else _reduce(v + u)
                new_total = total - len(r) + sum(len(q) + sum(1 for a in q if abs(a) == x) * (len(s) - 1) for j, q in enumerate(R) if j != i)
                key = (new_total, i, x)
                if (best is None or key < best[0]) and image_lengths_ok(x, s):
                    best = (key, i, x, e, u, v, s)
        if best is None or best[0][0] > 2 * total + 10:
            break
        _, i, x, e, u, v, s = best
        log.append(("eliminate", i, x, e, u, v, s))
        R.pop(i)
        R[:] = [_substitute(q, x, s) for q in R]
        alive.discard(x)
        elim.append((x, s))
        cs = Counter(abs(a) for a in s)
        for c in occ.values():
            k = c.pop(x, 0)
            if k:
                for g, m in cs.items():
                    c[g] += k * m
        occ[x] = cs

    survivors = sorted(alive)
    newlabel = {g: k + 1 for k, g in enumerate(survivors)}
    log.append(("renumber", list(survivors)))

    def relabel(w):
        return [newlabel[abs(a)] * (1 if a > 0 else -1) for a in w]

    new_rels = [relabel(r) for r in R]
    img = {g: [newlabel[g]] for g in survivors}
    for x, s in reversed(elim):
        word = []
        for a in s:
            word.extend(img[a] if a > 0 else _inverse(img[-a]))
        img[x] = _reduce(word)
    images = [[ZZ(a) for a in img[g]] for g in range(1, ngens + 1)]
    preimages = [[ZZ(g)] for g in survivors]
    return [[ZZ(a) for a in r] for r in new_rels], images, preimages, log
