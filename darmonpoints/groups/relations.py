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

from sage.matrix.constructor import Matrix as matrix
from sage.modules.free_module_element import free_module_element as vector
from sage.rings.integer_ring import Z as ZZ

from ..core.errors import WordCheckError
from .element import GroupElement
from .words import get_weight_vector, multiply_out

__all__ = [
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
    if hasattr(rels, "get_relation_words"):
        return rels.get_relation_words(), (len(rels.gens()) if ngens is None else ngens)
    return rels, ngens


def _need_ngens(ngens):
    if ngens is None:
        raise ValueError("the number of generators is needed when the relators are given as a list of words")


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
    rel_words, ngens = _presentation(rels, ngens)
    wt = vector(ZZ, get_weight_vector(word, ngens))
    if len(rel_words) == 0:
        return wt.is_zero()
    relmat = relation_matrix(rel_words, ngens)
    return wt in (ZZ**ngens).submodule(relmat.rows())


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
    rel_words, ngens = _presentation(rels, ngens)
    if ngens is None:
        ngens = len(wt)
    relmat = relation_matrix(rel_words, ngens)
    relwords = rel_words
    num_rels = len(relwords)
    if num_rels == 0:
        return []
    f = (ZZ**num_rels).hom(relmat.rows())
    try:
        linear_combination = f.lift(wt)
    except ValueError:
        raise ValueError(
            "The weight vector %s is not in the lattice spanned by the relations (relation matrix = %s)" % (wt, relmat)
        )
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


def calculate_weight_zero_word(parent, xlist, separated=False):
    r"""
    Write the formal combination ``xlist`` (pairs ``(element, multiplicity)`` of
    :class:`~darmonpoints.groups.element.GroupElement`) as a word of weight zero, by appending the relations needed
    to kill its weight. ``ValueError`` if the combination is not trivial in the abelianization; ``TypeError`` for an
    empty ``xlist`` (as the old code).

    With ``separated=True`` the answer is a list of ``(multiplicity, word)`` pairs; otherwise a single word.
    """
    if len(xlist) == 0:
        # the old code fails here (vector(0)): kept, as a TypeError
        raise TypeError("the combination xlist is empty")
    ngens = len(parent.gens())
    rel_words = parent.get_relation_words()
    weight_vector = sum(n * vector(ZZ, get_weight_vector(x.word_rep, ngens)) for x, n in xlist)
    if not _weight_is_trivial(rel_words, ngens, weight_vector):
        raise ValueError("Must yield trivial element in the abelianization (%s)" % (weight_vector,))
    rel = calculate_relation(rel_words, weight_vector, separated=separated, ngens=ngens)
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


def _weight_is_trivial(rel_words, ngens, wt):
    if len(rel_words) == 0:
        return not any(wt)
    return vector(ZZ, wt) in (ZZ**ngens).submodule(relation_matrix(rel_words, ngens).rows())


def decompose_into_commutators(parent, gamma, n=1):
    r"""
    Write ``gamma ** n`` (``gamma`` a :class:`~darmonpoints.groups.element.GroupElement`) as a product of
    commutators: returns the list of pairs ``(g, w)`` of elements (words of length one and the word between) whose
    commutators are used, as the old method.
    """
    oldword = calculate_weight_zero_word(parent, [(gamma, n)])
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


def simplify_presentation(ngens, rels, method="tietze"):
    raise NotImplementedError
