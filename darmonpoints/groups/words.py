r"""
Words in the generators of a group (WP 2a1): the successor of the word helpers of ``util.py`` (``enumerate_words``,
``cantor_diagonal``, ``translate_into_twosided_list``, ``multiply_out``, ``tietze_to_syllables``,
``syllables_to_tietze``, ``get_weight_vector``, ``reduce_word_tietze``, ``reduce_word``) and of the two word
functions of ``schottky.py``.

Two formats of words are used.

- *Tietze words*: lists of non-zero integers; ``i > 0`` is the generator ``gens[i - 1]`` and ``-i`` its inverse.
- *Syllables*: lists of pairs ``(g, a)``, the generator ``gens[g]`` to the power ``a``.

The Schottky words of ``schottky.py`` are a third format (tuples of indices in which ``2k`` and ``2k + 1`` are
mutually inverse); they are reduced by :func:`reduce_word_paired`. (The mapping table of the rewrite lists them as
duplicates of the util functions: they are not.)

This module depends on nothing but Sage's integers. The free reductions are stack based (linear time); they return
what the old quadratic functions return (the free reduction is unique).

Old behaviours worth knowing (all kept):

- ``get_weight_vector(x)`` of the empty word without ``ngens`` raises ``ValueError`` (``max`` of nothing).
- ``enumerate_words`` modifies the list passed as ``n``.

Deviation (the only one): ``enumerate_words`` with a ``max_length`` and :func:`cantor_diagonal` on finite iterators
*stop* when they are exhausted. The old generators raised ``StopIteration`` inside a generator, which Python turns
into a ``RuntimeError``.
"""

from itertools import groupby

from sage.functions.generalized import sgn

__all__ = [
    "enumerate_words",
    "cantor_diagonal",
    "translate_into_twosided_list",
    "multiply_out",
    "tietze_to_syllables",
    "syllables_to_tietze",
    "get_weight_vector",
    "reduce_word_tietze",
    "reduce_word",
    "reduce_word_paired",
    "invert_word_paired",
]


def enumerate_words(v, n=None, max_length=-1):
    r"""
    The words in the letters ``v``, by increasing length (the letters ``v[x]`` for the successive lists of
    indices ``n`` in a little-endian odometer), as lists; the empty word first.

    With ``max_length != -1`` the generator stops after the words of that length.

    EXAMPLES::

        sage: from darmonpoints.groups.words import enumerate_words
        sage: list(enumerate_words(['a', 'b'], max_length=2))
        [[], ['a'], ['b'], ['a', 'a'], ['b', 'a'], ['a', 'b'], ['b', 'b']]
        sage: from itertools import islice
        sage: list(islice(enumerate_words([1, -1]), 4))
        [[], [1], [-1], [1, 1]]
    """
    if n is None:
        n = []
    while True:
        yield [v[x] for x in n]
        add_new = True
        for jj in range(len(n)):
            n[jj] += 1
            if n[jj] != len(v):
                add_new = False
                break
            else:
                n[jj] = 0
        if add_new:
            if max_length == -1 or len(n) < max_length:
                n.append(0)
            else:
                return


_END = object()


def cantor_diagonal(iter1, iter2):
    r"""
    The pairs ``(x, y)`` of the iterators ``iter1`` and ``iter2``, diagonal by diagonal (Cantor's enumeration of
    the product). Stops when one of the iterators is exhausted.

    EXAMPLES::

        sage: from darmonpoints.groups.words import cantor_diagonal
        sage: from itertools import islice, count
        sage: list(islice(cantor_diagonal(count(), count()), 6))
        [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0)]
        sage: list(cantor_diagonal(iter(range(2)), iter(range(5))))
        [(0, 0), (0, 1), (1, 0)]
    """
    first = next(iter1, _END)
    second = next(iter2, _END)
    if first is _END or second is _END:
        return
    v1 = [first]
    v2 = [second]
    while True:
        yield from zip(v1, v2)
        x = next(iter1, _END)
        if x is _END:
            return
        v1.append(x)
        y = next(iter2, _END)
        if y is _END:
            return
        v2.insert(0, y)


def translate_into_twosided_list(V):
    r"""
    ``[None] + vp + reversed(vm)`` for ``V = (vp, vm)``: the list indexed by the integers (the index ``-k`` is
    ``vm[k - 1]``, ``0`` is ``None``).

    EXAMPLES::

        sage: from darmonpoints.groups.words import translate_into_twosided_list
        sage: translate_into_twosided_list(([1, 2], [-1, -2, -3]))
        [None, 1, 2, -3, -2, -1]
    """
    vp, vm = V
    return [None] + vp + list(reversed(vm))


def multiply_out(word, genlist, z=1):
    r"""
    The product ``z * g_{i1}^{e1} * ...`` of the Tietze word ``word`` in the elements ``genlist`` (``genlist[i - 1]``
    for ``i > 0`` and the inverse of ``genlist[-i - 1]`` for ``i < 0``), starting from ``z``.

    EXAMPLES::

        sage: from darmonpoints.groups.words import multiply_out
        sage: multiply_out([1, 2, -1], [matrix(ZZ, 2, [1, 1, 0, 1]), matrix(ZZ, 2, [1, 0, 1, 1])])
        [ 2 -1]
        [ 1  0]
        sage: multiply_out([], [], 7)
        7
    """
    ans = z
    for i in word:
        if i > 0:
            ans = ans * genlist[i - 1]
        else:
            ans = ans * genlist[-i - 1] ** -1
    return ans


def tietze_to_syllables(wd):
    r"""
    Converts a Tietze word (Magma format) into syllables ``(g, a)``, ``g`` counted from 0.

    EXAMPLES::

        sage: from darmonpoints.groups.words import tietze_to_syllables
        sage: tietze_to_syllables([1,1,-3,-3,-3,2,2,2,2,2,-1,-1,-1])
        [(0, 2), (2, -3), (1, 5), (0, -3)]
        sage: tietze_to_syllables([])
        []
    """
    return [(a - 1, len(list(g))) if a > 0 else (-a - 1, -len(list(g))) for a, g in groupby(wd)]


def syllables_to_tietze(wd):
    r"""
    The Tietze word of the syllables ``wd`` (inverse of :func:`tietze_to_syllables` on reduced words).

    EXAMPLES::

        sage: from darmonpoints.groups.words import syllables_to_tietze
        sage: syllables_to_tietze([(0, 2), (2, -3), (1, 5), (0, -3)])
        [1, 1, -3, -3, -3, 2, 2, 2, 2, 2, -1, -1, -1]
    """
    return [sgn(a) * (i + 1) for i, a in wd for _ in range(abs(a))]


def get_weight_vector(x, ngens=None):
    r"""
    The exponent sums of the Tietze word ``x`` in each generator, as a list of length ``ngens`` (by default the
    largest generator index used; ``ValueError`` for the empty word then).

    EXAMPLES::

        sage: from darmonpoints.groups.words import get_weight_vector
        sage: get_weight_vector([1, 1, -3, 2, -1])
        [1, 1, -1]
        sage: get_weight_vector([2, -2], 4)
        [0, 0, 0, 0]
        sage: get_weight_vector([])
        Traceback (most recent call last):
        ...
        ValueError: ...
    """
    weight_vector = dict()
    for i in x:
        if i > 0:
            weight_vector[i - 1] = weight_vector.get(i - 1, 0) + 1
        else:
            weight_vector[-i - 1] = weight_vector.get(-i - 1, 0) - 1
    if ngens is None:
        ngens = max(weight_vector.keys()) + 1
    return [weight_vector.get(i, 0) for i in range(ngens)]


def reduce_word_tietze(word):
    r"""
    The free reduction of a Tietze word: ``[g, -g] -> []`` until no pair is left. Returns a new list.

    EXAMPLES::

        sage: from darmonpoints.groups.words import reduce_word_tietze
        sage: reduce_word_tietze([1, 2, -2, -1, 3])
        [3]
        sage: reduce_word_tietze([1, 2, 3])
        [1, 2, 3]
    """
    stack = []
    for i in word:
        if stack and stack[-1] == -i:
            stack.pop()
        else:
            stack.append(i)
    return stack


def reduce_word(word):
    r"""
    The reduction of a word in syllables: ``[g^a, g^b] -> [g^(a+b)]`` and ``[g^0] -> []``, until no two neighbours
    share a generator. The syllables of the result are tuples.

    EXAMPLES::

        sage: from darmonpoints.groups.words import reduce_word
        sage: reduce_word([(0, 2), (0, -2), (1, 3), (1, 0), (2, 1)])
        [(1, 3), (2, 1)]
        sage: reduce_word([(0, 1), (1, 1), (1, -1), (0, 4)])
        [(0, 5)]
    """
    stack = []
    for g, a in word:
        if a == 0:
            continue
        if stack and stack[-1][0] == g:
            new_exp = stack[-1][1] + a
            top = stack.pop()
            if new_exp != 0:
                stack.append((top[0], new_exp))
        else:
            stack.append((g, a))
    return stack


def reduce_word_paired(w):
    r"""
    The free reduction of a Schottky word: a tuple of indices in which ``2k`` and ``2k + 1`` are mutually inverse
    letters (successor of ``schottky.reduce_word``). Returns a tuple.

    EXAMPLES::

        sage: from darmonpoints.groups.words import reduce_word_paired
        sage: reduce_word_paired((0, 2, 3, 1, 4))
        (4,)
        sage: reduce_word_paired((0, 0, 1))
        (0,)
    """
    r = []
    for i in w:
        if len(r) == 0:
            r.append(i)
        else:
            if i != r[-1] and i // 2 == r[-1] // 2:
                r.pop()
            else:
                r.append(i)
    return tuple(r)


def invert_word_paired(w):
    r"""
    The inverse of a Schottky word (successor of ``schottky.invert_word``): reversed, each letter replaced by its
    partner (``2k <-> 2k + 1``). Returns a tuple.

    EXAMPLES::

        sage: from darmonpoints.groups.words import invert_word_paired
        sage: invert_word_paired((0, 2, 5))
        (4, 3, 1)
    """
    return tuple([i + (-1) ** i for i in reversed(w)])
