r"""
Reduction in the amalgam `G_n *_{G_{pn}} G_n^{\sim}` (WP 2c, part i): successor of ``get_amalgam_reps``,
``reduce_in_amalgam``, ``coset_reps``, ``get_coset_ti``, ``_reduce_fast`` and ``_reduce_in_amalgam`` of
``sarithgroup.BigArithGroup_class``.

Pure functions of a :class:`~darmonpoints.sgroups.bigarith.BigArithGroup` ``G`` (the methods of the same names of the
group delegate here). The algorithm is the old local one, step by step: embed the element at precision 10, find the
representative of the twisted cosets that lowers the denominator valuation, multiply, recurse. A quaternion of the
order of level `N` is reduced to an element of the order of level `pN` times a word in the BT representatives; the
word is a list of pairs ``(i, j)`` (``j = 0``: representative ``i`` of ``get_BT_reps()``, ``j = 1``: of
``get_BT_reps_twisted()``), so that ``x == a * reps[j1][i1] * reps[j2][i2] * ...``.

The recursion is kept (as the old code): an element that needs more than about 900 steps raises ``RecursionError``,
which ``reduce_in_amalgam`` turns into a ``RuntimeError`` on the fast path (not on the ``return_word`` path, as old).

EXAMPLES: see ``darmonpoints/tests/sgroups/test_amalgam.py`` (they need the stored groups).
"""

from ._local import is_in_gamma0loc, set_immutable

PREC = 10  # the local precision at which the reduction runs (the old code hardcodes it)


def amalgam_reps(G):
    r"""
    ``[[g^-1 for g in BT reps], [g^-1 for g in twisted BT reps]]``.

    EXAMPLES::

        sage: from darmonpoints.sgroups.amalgam import amalgam_reps, coset_reps, reduce_fast, reduce_with_word, reduce_in_amalgam, coset_ti
        sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
        sage: G = BigArithGroup.from_parts(*Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1))
        sage: [len(x) for x in amalgam_reps(G)]
        [6, 6]
    """
    return [[o**-1 for o in G.get_BT_reps()], [o**-1 for o in G.get_BT_reps_twisted()]]


def coset_reps(G):
    r"""
    The representatives of `G_n / G_{pn}` (the BT representatives).

    EXAMPLES::

        sage: from darmonpoints.sgroups.amalgam import amalgam_reps, coset_reps, reduce_fast, reduce_with_word, reduce_in_amalgam, coset_ti
        sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
        sage: G = BigArithGroup.from_parts(*Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1))
        sage: coset_reps(G) == G.get_BT_reps()
        True
    """
    return G.get_BT_reps()


def reduce_fast(G, x, xl=None):
    r"""
    The reduction of ``x`` (a quaternion of the order of level `N`) without the word: an element of the order of
    level `pN` (the old ``_reduce_fast``). ``xl`` is the local image of ``x`` at precision 10 if known.

    EXAMPLES::

        sage: from darmonpoints.sgroups.amalgam import amalgam_reps, coset_reps, reduce_fast, reduce_with_word, reduce_in_amalgam, coset_ti
        sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
        sage: G = BigArithGroup.from_parts(*Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1))
        sage: x = G.get_BT_reps()[1] * G.get_BT_reps_twisted()[2]
        sage: a = reduce_fast(G, x); G.is_in_Gpn_order(a)
        True
    """
    p = G.p
    prec = PREC
    if xl is None:
        xl = G.embed(x, prec)

    def dval(y, z):
        return -min([o.valuation(p) for o in (y * z).list()])

    if is_in_gamma0loc(xl):
        return x
    gis = G.get_gis()
    gis_local = G.get_gis_local(prec)
    gitildes = G.get_gitildes()
    gitildes_local = G.get_gitildes_local(prec)
    wp = G.embed_wp(prec)
    xtilde = -(p**-1) * wp * xl * wp
    valx = dval(xtilde, 1)
    if valx == 0:
        valx = 1
    i = next((i for i, gl in enumerate(gitildes_local) if dval(xtilde, gl) < valx), False)
    if i:
        x = x * gis[i]
        xl = xl * gis_local[i]
    if is_in_gamma0loc(xl):
        return set_immutable(x)
    valx = dval(xl, 1)
    if valx == 0:
        valx = 1
    i, g, gl = next(
        ((i, g, gl) for i, (g, gl) in enumerate(zip(gitildes, gitildes_local)) if dval(xl, gl) < valx),
        (False, None),  # old defect, ported: a 2-tuple default for a 3-unpacking (ValueError if nothing improves)
    )
    if i:
        x = set_immutable(x * g)
        xl = xl * gl
    a = reduce_fast(G, x, xl)
    return set_immutable(a)


def reduce_with_word(G, x):
    r"""
    ``(a, wd)``: the reduction of ``x`` and the word, a list of pairs ``(i, j)``, with ``x = a * prod reps[j][i]``
    (the old ``_reduce_in_amalgam``). ``RuntimeError`` (after printing ``Offending input``, as old) if a step makes no
    progress.

    EXAMPLES::

        sage: from darmonpoints.sgroups.amalgam import amalgam_reps, coset_reps, reduce_fast, reduce_with_word, reduce_in_amalgam, coset_ti
        sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
        sage: G = BigArithGroup.from_parts(*Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1))
        sage: x = G.get_BT_reps()[1] * G.get_BT_reps_twisted()[2]
        sage: a, wd = reduce_with_word(G, x); len(wd), G.is_in_Gpn_order(a)
        (2, True)
    """
    p = G.p
    prec = PREC

    def dval(y):
        return -min([o.valuation(p) for o in G.embed(y, prec).list()])

    def test_order(y):
        return is_in_gamma0loc(G.embed(y, prec))

    if test_order(x):
        return x, []
    gis = G.get_gis()
    gitildes = G.get_gitildes()
    xtilde = G.do_tilde(x)
    valx = dval(xtilde)
    if valx == 0:
        valx = 1
    i = next((i for i, g in enumerate(gitildes) if dval(xtilde * g) < valx), False)
    x, new_wd = (x * gis[i], [(i, 0)]) if i else (x, [])
    if test_order(x):
        return set_immutable(x), new_wd
    valx = dval(x)
    if valx == 0:
        valx = 1
    i, g = next(((i, g) for i, g in enumerate(gitildes) if dval(x * g) < valx), (False, None))
    x, new_wd = (set_immutable(x * g), [(i, 1)] + new_wd) if i else (x, new_wd)
    if len(new_wd) == 0:
        print("Offending input: %s" % x)
        raise RuntimeError
    a, wd = reduce_with_word(G, x)
    return set_immutable(a), wd + new_wd


def reduce_in_amalgam(G, x, return_word=False, check=False):
    r"""
    Reduce the quaternion ``x`` in the amalgam: ``a`` in the order of level `pN`, or ``(a, wd)`` with
    ``return_word`` (see the module). With ``check``, verify that ``a`` is in the order of level `pN` and that the
    word rebuilds ``x`` (``AssertionError`` otherwise).

    Old defect, ported: ``check=True`` without ``return_word`` reads the word before it is assigned
    (``UnboundLocalError``). ``RecursionError`` of the fast path becomes ``RuntimeError``.

    EXAMPLES::

        sage: from darmonpoints.sgroups.amalgam import amalgam_reps, coset_reps, reduce_fast, reduce_with_word, reduce_in_amalgam, coset_ti
        sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
        sage: G = BigArithGroup.from_parts(*Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1))
        sage: x = G.get_BT_reps()[1] * G.get_BT_reps_twisted()[2]
        sage: a, wd = reduce_in_amalgam(G, x, return_word=True, check=True)
        sage: reduce_in_amalgam(G, x) == a
        True
        sage: reduce_in_amalgam(G, x, check=True)
        Traceback (most recent call last):
        ...
        UnboundLocalError: ...
    """
    if return_word:
        a, wd = reduce_with_word(G, set_immutable(x))
    else:
        try:
            a = reduce_fast(G, set_immutable(x))
        except RecursionError:
            raise RuntimeError("Error in reduce_in_amalgam: %s" % x)
    if check:
        if not G.is_in_Gpn_order(a):
            raise AssertionError("the reduced element is not in the order of level pN")
        tmp = a
        reps = [G.get_BT_reps(), G.get_BT_reps_twisted()]
        for i, j in wd:
            tmp = tmp * reps[j][i]
        if tmp != x:
            raise AssertionError("the word does not rebuild the element")
    if return_word:
        return a, wd
    return a


def coset_ti(G, x):
    r"""
    ``(a, i)`` with ``x = a * reps[i]`` for ``x`` in the order of level `N`, ``a`` in the order of level `pN` and
    ``reps = G.get_BT_reps()`` (the old ``get_coset_ti``, without its cache: the group caches it).

    EXAMPLES::

        sage: from darmonpoints.sgroups.amalgam import amalgam_reps, coset_reps, reduce_fast, reduce_with_word, reduce_in_amalgam, coset_ti
        sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
        sage: G = BigArithGroup.from_parts(*Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1))
        sage: coset_ti(G, G.get_BT_reps()[2])
        (1, 2)
    """
    a, wd = reduce_in_amalgam(G, x, return_word=True)
    if len(wd) > 1:
        raise AssertionError("the word has length %s" % len(wd))
    if len(wd) == 0:
        return a, 0
    if wd[0][1] != 0:
        raise AssertionError("the word is in the twisted representatives")
    return a, wd[0][0]
