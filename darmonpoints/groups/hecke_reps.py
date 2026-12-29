r"""
Hecke representatives, Hecke data and the elements `t_g(\gamma)` of an arithmetic group (WP 2c part ii).

Successor of ``ArithGroup_generic.{get_hecke_reps, _stored_hecke_g0, get_hecke_data, get_hecke_ti}``
(``arithgroup_generic.py:489-700``; MAP rows 86 and I.7). The functions take the group as first argument; the
methods of :class:`~darmonpoints.groups.base.ArithGroup` of the same names delegate to them (one additive line
each), so ``Gn.get_hecke_reps(l)``, ``Gn.get_hecke_data(l)`` and ``Gn.get_hecke_ti(g, gamma, l)`` work as before.

What is the same as the old code (and tested against it, value for value):

- the representatives of `T_\ell` are ``[g0] + [next(I) * g0 ...]`` where ``I`` is ``enumerate_elements()`` and a
  candidate is kept when it lies in a new coset (``new_inv * old`` not in the order for all kept ``old``), until
  ``num_reps`` are found; ``g0`` is the hint, or ``element_of_norm(l, force_sign=True)``;
- ``l = oo`` gives ``(non_positive_unit,)`` and ``l = -oo`` gives ``(wp,)``;
- the result is a tuple of immutable quaternions;
- ``t_g(gamma)`` is the first (the only, with ``conservative``) ``ti = g^-1 gamma g'`` of the order, ``g'`` in the
  representatives.

What differs (named):

- **ramified `\ell \mid D`**: the old loop asks for `\ell` cosets of norm-`\ell` elements where there is only one,
  so it does not terminate (probed: `\ell = 2, 3` at `5\_6\_1` over 60 s). The new :func:`hecke_reps` raises
  ``ValueError`` at once (the message names `\ell` and the discriminant and points to the `U_\ell` / `W_\ell`
  representatives, ``darmonpoints.sgroups.hecke.atkin_lehner_rep``). For `\ell \mid N`, `\ell \nmid D`, the old
  behaviour is kept (author decision 12): `\ell` representatives of `U_\ell`, the same as the old ones (and with the
  characteristic polynomial of ``orbit_reps_U``); only the case where the old loop could not end (the first element
  normalises the order) raises ``ValueError``;
- ``l = -oo`` needs the Atkin-Lehner element of the S-arithmetic object: the group provides it through
  ``G._wp_hook`` (set by ``BigArithGroup._attach_to_groups``). The old base method called ``self.wp()`` on a group
  that has none (``AttributeError: no attribute wp``): the new one raises ``AttributeError`` with a clear message;
- ``use_magma`` is accepted and ignored (there is no Magma): the cache key uses ``False``;
- ``get_hecke_ti`` is not cached (a pure function of its arguments); :func:`hecke_data` is cached per
  ``(ell, hecke_reps, g0)`` by the group.

EXAMPLES::

    sage: from darmonpoints.groups.fuchsian import FuchsianGroup
    sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
    sage: from darmonpoints.qalg.orders import eichler_order
    sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
    sage: reps = G.get_hecke_reps(7)
    sage: len(reps), all(r.reduced_norm() == 7 and G._is_in_order(r) for r in reps)
    (8, True)
"""

import sys

from sage.rings.infinity import Infinity
from sage.rings.integer_ring import Z as ZZ
from sage.rings.rational_field import Q as QQ

__all__ = ["HeckeData", "HeckeRepsCache", "frozen", "hecke_reps", "hecke_data", "hecke_ti", "number_of_hecke_reps", "stored_hecke_g0"]


def _set_immutable(x):
    try:
        x.set_immutable()
    except AttributeError:
        pass
    return x


def frozen(x):
    r"""
    ``x`` with every mutable matrix (also inside tuples) replaced by an immutable copy, so that it can be a cache key or
    a dictionary key. The caller's objects are not changed; immutable objects and quaternions are returned as they are
    (quaternions are never copied: a copied Sage quaternion crashes on use). Lists are returned as they are
    (unhashable, as for the old ``cached_method``).

    EXAMPLES::

        sage: from darmonpoints.groups.hecke_reps import frozen
        sage: m = matrix(QQ, 2, 2, [1, 2, 3, 4]); y = frozen((m, (m,)))
        sage: m.is_mutable(), y[0].is_mutable(), y[1][0].is_mutable(), y[0] == m
        (True, False, False, True)
        sage: m.set_immutable(); frozen(m) is m
        True
    """
    if type(x) is tuple:
        return tuple(frozen(o) for o in x)
    is_mutable = getattr(x, "is_mutable", None)
    if is_mutable is not None and is_mutable():
        x = x.__copy__()
        x.set_immutable()
    return x


class HeckeData(dict):
    r"""
    The dictionary returned by :func:`hecke_data`. Its keys hold immutable matrices; a key made of (equal) mutable
    matrices is looked up as well, without changing them. (The old method made the caller's representatives immutable,
    and old callers, e.g. ``darmonvonk``, index the dictionary with those same objects.)

    EXAMPLES::

        sage: from darmonpoints.groups.hecke_reps import HeckeData, frozen
        sage: m = matrix(QQ, 2, 2, [1, 2, 3, 4]); d = HeckeData({(frozen(m), 1): 7})
        sage: d[(m, 1)], (m, 1) in d, d.get((m, 1)), d.get((m, 2), 0), m.is_mutable()
        (7, True, 7, 0, True)
    """

    def __getitem__(self, key):
        return dict.__getitem__(self, frozen(key))

    def __contains__(self, key):
        return dict.__contains__(self, frozen(key))

    def get(self, key, default=None):
        return dict.get(self, frozen(key), default)


def _is_infinity(l, sign=1):
    try:
        return bool(l == sign * Infinity)
    except (TypeError, ValueError):
        return False


def number_of_hecke_reps(G, l):
    r"""
    The number of representatives of `T_\ell`: `\ell + 1` (the norm of the ideal `(\ell)` plus one over a number
    field); `\ell` when `\ell` divides the reduced discriminant of the order but not the discriminant `D` of the
    algebra (the level: these are representatives of `U_\ell`). ``ValueError`` when `\ell` shares a factor with `D`
    and divides the reduced discriminant (ramified: the old loop never ended there).

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.groups.hecke_reps import number_of_hecke_reps
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
        sage: number_of_hecke_reps(G, 7), number_of_hecke_reps(G, -11)
        (8, 12)
        sage: number_of_hecke_reps(FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 7)), 7)
        7
        sage: number_of_hecke_reps(G, 3)
        Traceback (most recent call last):
        ...
        ValueError: l = 3 divides the reduced discriminant 6 of the order: T_l is not defined by cosets of norm-l elements (use U_l / W_l reps for such l)
    """
    disc = G.order_discriminant()
    if G.F == QQ:
        lnorm = ZZ(l).abs()
        try:
            disc = ZZ(disc)
        except TypeError:
            disc = ZZ(disc.gen())
        if lnorm != 0 and disc % lnorm != 0:
            return lnorm + 1
        D = getattr(G, "discriminant", None)
        if lnorm != 0 and D is not None and lnorm.gcd(ZZ(D)) == 1:
            return lnorm  # l divides the level only: U_l, with l cosets (author decision 12)
    else:
        ideal = G.F.ideal(l)
        if not ideal.divides(disc):
            return ideal.norm() + 1
        D = getattr(G, "discriminant", None)
        if D is not None and ideal + G.F.ideal(D) == G.F.ideal(1):
            return ideal.norm()
    raise ValueError(
        "l = %s divides the reduced discriminant %s of the order: T_l is not defined by cosets of norm-l "
        "elements (use U_l / W_l reps for such l)" % (l, disc)
    )


def _normalises_order(G, x):
    """Whether ``x`` normalises the order of ``G``: then ``Gamma x Gamma`` is the single coset ``x Gamma``."""
    xi = x**-1
    return all(G._is_in_order(x * b * xi) and G._is_in_order(xi * b * x) for b in G._get_O_basis())


def stored_hecke_g0(G, l):
    r"""
    The element of norm ``l`` of the order of ``G`` taken from the hints stored on the group (``G._stored_hecke_g0_hints``,
    a dictionary ``{l: tuple of quaternions}`` set by
    :func:`darmonpoints.sgroups.hecke.install_stored_hecke_reps` on the group of level `pN` under Shapiro: a group
    that has no stored representatives of its own), or ``None``. The first hint lying in the order is returned.

    EXAMPLES::

        sage: from darmonpoints.groups.base import ArithGroup
        sage: from darmonpoints.groups.hecke_reps import stored_hecke_g0
        sage: G = ArithGroup(); stored_hecke_g0(G, 7) is None
        True
    """
    hints = G.__dict__.get("_stored_hecke_g0_hints")
    if not hints:
        return None
    try:
        l = ZZ(l)
    except TypeError:
        return None
    for g in hints.get(l, ()):
        if G._is_in_order(g):
            return g
    return None


def hecke_reps(G, l, g0=None, progress=False, use_magma=None):
    r"""
    The representatives of the Hecke operator `T_\ell` of ``G``: a tuple of immutable quaternions of the order of
    reduced norm `\ell` in pairwise distinct cosets `x \Gamma`; `\ell + 1` of them. They start with ``g0`` (default:
    the hint of :func:`stored_hecke_g0` if there is one, else ``G.element_of_norm(l, use_magma=False, force_sign=True)``,
    the Magma-free path of the old code) and continue with the first products ``next(I) * g0`` that lie in a new
    coset, ``I`` being ``G.enumerate_elements()`` (the same random draws as the old code).

    For `\ell` dividing the level (but not `D`) there are `\ell` of them, the representatives of `U_\ell`, found by the
    same loop (as old). ``l = oo``: ``(G.non_positive_unit(),)``; ``l = -oo``: ``(wp,)``. ``ValueError`` for `\ell` sharing
    a factor with `D`, and when the first element of norm `\ell` normalises the order although `\ell` divides the level
    (there is then one coset only: the old loop never ended). ``progress`` prints a counter to ``stderr`` every 100 iterations. ``use_magma`` is ignored.

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.groups.hecke_reps import hecke_reps
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
        sage: reps = hecke_reps(G, 7)
        sage: reps == G.get_hecke_reps(7), reps[0] == G.element_of_norm(7, use_magma=False, force_sign=True)
        (True, True)
        sage: other = hecke_reps(G, 7, g0=reps[1])
        sage: other[0] == reps[1], other == reps
        (True, False)
        sage: hecke_reps(G, 2)
        Traceback (most recent call last):
        ...
        ValueError: l = 2 divides the reduced discriminant 6 of the order: T_l is not defined by cosets of norm-l elements (use U_l / W_l reps for such l)
    """
    if _is_infinity(l):
        return (_set_immutable(G.non_positive_unit()),)
    if _is_infinity(l, -1):
        hook = getattr(G, "_wp_hook", None)
        if hook is None:
            raise AttributeError(
                "l = -oo needs the Atkin-Lehner element wp of the S-arithmetic group: this group has none "
                "(it is attached by BigArithGroup)"
            )
        return (_set_immutable(hook()),)
    g0 = frozen(g0)
    num_reps = number_of_hecke_reps(G, l)
    if g0 is None:
        g0 = stored_hecke_g0(G, l)
    if g0 is None:
        g0 = G.element_of_norm(l, use_magma=False, force_sign=True)
    lnorm = ZZ(l).abs() if G.F == QQ else G.F.ideal(l).norm()
    if 1 < num_reps == lnorm and _normalises_order(G, g0):  # l divides the level only
        raise ValueError(
            "l = %s divides the level and %s normalises the order, so there is one coset only and U_l cannot be "
            "built from it: give another g0 (over QQ: darmonpoints.sgroups.hecke.orbit_reps_U)" % (l, g0)
        )
    reps = [g0]
    I = G.enumerate_elements()
    n_iters = 0
    while len(reps) < num_reps:
        n_iters += 1
        new_candidate = next(I) * g0
        new_inv = new_candidate**-1
        if not any(G._is_in_order(new_inv * old) for old in reps):
            reps.append(new_candidate)
        if progress and n_iters % 100 == 0:
            sys.stderr.write("Getting Hecke representatives: %s/%s (%s iterations)\n" % (len(reps), num_reps, n_iters))
    if progress:
        sys.stderr.write("Getting Hecke representatives: done (%s iterations)\n" % n_iters)
    return tuple(_set_immutable(o) for o in reps)


def hecke_ti(G, gk1, gamma, l=None, use_magma=False, reps=None, embedding=None, conservative=False):
    r"""
    `t_{g_{k1}}(\gamma)`: the element `g_{k1}^{-1} \gamma g_{k2}` of the order, where `g_{k2}` is the representative
    (of ``reps``; default: the `U_p` representatives of the S-arithmetic group if ``l`` is None, else the Hecke
    representatives of ``l``) for which it lies in the order. For ``l = None`` (the operator `U_p`) the candidate must also
    satisfy ``embedding(ti, 20)[1, 0].valuation() > 0`` (``embedding`` defaults to ``G.embed``). Returns the
    element of ``G`` (``G(ti)``). With ``conservative`` all representatives are tried and the match must be unique
    (``AssertionError``). ``RuntimeError`` if none matches.

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.groups.hecke_reps import hecke_ti
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
        sage: reps = G.get_hecke_reps(7)
        sage: t = hecke_ti(G, reps[0], G.gen(0), 7, reps=reps)
        sage: t.quaternion_rep in [reps[0]**-1 * G.gen(0).quaternion_rep * r for r in reps]
        True
    """
    elt = gk1**-1 * gamma.quaternion_rep
    if reps is None:
        reps = G.get_Up_reps() if l is None else G.get_hecke_reps(l)
    if embedding is None:

        def embedding(g, prec):
            return G.embed(g, prec)

    ans = None
    for gk2 in reps:
        ti = elt * gk2
        if G._is_in_order(ti):
            if l is None and embedding(_set_immutable(ti), 20)[1, 0].valuation() > 0:
                assert ans is None
                ans = G(ti)
                if not conservative:
                    return ans
            else:
                assert ans is None
                ans = G(ti)
                if not conservative:
                    return ans
    if ans is None:
        raise RuntimeError("ti not found. gk1 = %s, gamma = %s, l = %s" % (gk1, gamma, l))
    return ans


def hecke_data(G, ell, hecke_reps=None, use_magma=True, g0=None):
    r"""
    The elements `t_g(\gamma)` of the Hecke operator at ``ell`` for the generators `\gamma` of ``G``, as a dictionary
    ``{(g, gamma.quaternion_rep): t_g(gamma)}`` over the representatives ``g`` (default ``G.get_hecke_reps(ell, g0=g0)``).
    Cached per ``(ell, representatives, g0)``: the same dictionary is returned (do not modify it). Mutable matrices in
    ``hecke_reps`` or ``g0`` are accepted and left mutable (the cache and the keys hold immutable copies, see
    :class:`HeckeData`). The elements come from ``G.get_hecke_ti``, as in the old method.

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
        sage: reps = G.get_hecke_reps(7)
        sage: d = G.get_hecke_data(7)
        sage: len(d) == len(reps) * len(G.gens()), d is G.get_hecke_data(7)
        (True, True)
    """
    if hecke_reps is None:
        hecke_reps = G.get_hecke_reps(ell, g0=g0)
    hecke_reps = frozen(tuple(hecke_reps))
    key = ("hecke_data", ell, hecke_reps, frozen(g0))
    cache = G._cache
    if key in cache:
        return cache[key]
    data = HeckeData()
    for gamma in G.gens():
        for g in hecke_reps:
            ti = G.get_hecke_ti(g, gamma, ell, use_magma, reps=hecke_reps)
            data[(g, gamma.quaternion_rep)] = ti
    cache[key] = data
    return data


class HeckeRepsCache:
    r"""
    The callable ``G.get_hecke_reps`` of a group: ``G.get_hecke_reps(l, use_magma=True, g0=None, progress=False)`` with a
    cache of its own, keyed on ``(l, False, g0)`` (``use_magma`` is mapped to ``False``, so that a result seeded
    with ``use_magma=True`` is found by a default call, as the old ``_effective_use_magma``), and the methods of
    the old ``cached_method`` that level-computations uses: :meth:`set_cache` (``hecke_killers.install_hecke_reps``) and
    :meth:`clear_cache`.

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
        sage: reps = tuple(G.get_hecke_reps(7))
        sage: G.get_hecke_reps.set_cache(reps[::-1], 7, True, None, False)
        sage: G.get_hecke_reps(7) == reps[::-1], G.get_hecke_reps(7, g0=reps[0]) == reps[::-1]
        (True, False)
        sage: G.get_hecke_reps.clear_cache(); G.get_hecke_reps(7) == reps
        True
    """

    def __init__(self, G):
        self._G = G
        self._store = {}

    @staticmethod
    def _key(l, g0):
        return (l, False, g0)

    def __call__(self, l, use_magma=True, g0=None, progress=False):
        g0 = frozen(g0)
        key = self._key(l, g0)
        if key not in self._store:
            self._store[key] = hecke_reps(self._G, l, g0=g0, progress=progress)
        return self._store[key]

    def set_cache(self, value, l, use_magma=True, g0=None, progress=False):
        r"""
        Seed the cache: ``G.get_hecke_reps(l, g0=g0)`` returns ``value`` (as the old ``cached_method.set_cache``).

        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup()
            sage: G.get_hecke_reps.set_cache((1, 2), 5, True, None, False)
            sage: G.get_hecke_reps(5)
            (1, 2)
        """
        self._store[self._key(l, frozen(g0))] = value

    def clear_cache(self):
        r"""
        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G.get_hecke_reps.set_cache((1,), 5); G.get_hecke_reps.clear_cache()
            sage: G.get_hecke_reps.is_in_cache(5)
            False
        """
        self._store.clear()

    def is_in_cache(self, l, use_magma=True, g0=None, progress=False):
        r"""
        EXAMPLES::

            sage: from darmonpoints.groups.base import ArithGroup
            sage: G = ArithGroup(); G.get_hecke_reps.set_cache((1,), 5); G.get_hecke_reps.is_in_cache(5), G.get_hecke_reps.is_in_cache(7)
            (True, False)
        """
        return self._key(l, frozen(g0)) in self._store
