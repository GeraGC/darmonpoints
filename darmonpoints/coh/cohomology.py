r"""
``H^1(G, V)`` by Fox calculus (WP 3a; successor of ``cohomology_abstract.CohomologyGroup``).

The group ``G`` needs ``gens()``, ``gen(i)``, ``get_relation_words()`` and elements with ``word_rep``. The object
takes a SNAPSHOT of the generators and relators at construction: changing the group's relation words later does not
change it. The space is built by the same sequence of Sage operations as the old code, so invariants and ``gen(i)`` are
identical (this fixes the signs of eigenclasses).
"""
from sage.matrix.constructor import Matrix, block_matrix
from sage.matrix.matrix_space import MatrixSpace
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ

from .actions import copy_value
from .cocycle import Cocycle, _element, _is_int_zero, word_terms


def _require_free(V):
    if not (V.exact and getattr(V, "finite_free", False)):
        raise NotImplementedError("this needs an exact finite free coefficient module")


def _require_quotient_ring(V):
    r"""
    ``space()`` is built over ``ZZ`` or a field; other exact rings (e.g. ``Zmod(4)``) raise ``NotImplementedError``.
    """
    _require_free(V)
    R = V.base_ring()
    if not (R is ZZ or R.is_field()):
        raise NotImplementedError("H^1 and H_1 need a module over ZZ or a field, not %s" % R)


def _check_homomorphism(G, V, relators):
    r"""
    ``ValueError`` if the action matrices do not give the identity on every relator (or ``M(g) M(g^-1) != 1``).
    """
    one = MatrixSpace(V.base_ring(), V.rank(), V.rank())(1)
    mats = {}

    def letter(a):
        if a not in mats:
            g = G.gen(abs(a) - 1)
            mats[a] = V.action_matrix(g if a > 0 else g**-1)
        return mats[a]

    for i in range(len(G.gens())):
        if letter(i + 1) * letter(-i - 1) != one:
            raise ValueError("the action of generator %d is not invertible by that of its inverse" % i)
    for r in relators:
        P = one
        for a in r:
            P = P * letter(a)
        if P != one:
            raise ValueError("the action matrices are not trivial on the relator %s" % (list(r),))


def fox_gradient(cg, word):
    r"""
    The matrices ``D_i`` with ``Phi(word) = sum_i D_i c(g_i)`` (exact finite free modules).
    """
    V = cg.module
    _require_free(V)
    MS = MatrixSpace(V.base_ring(), V.rank(), V.rank())
    ans = [MS(0) for _ in cg.group.gens()]
    for i, h, sign in word_terms(cg.group, tuple(word)):
        M = MS(1) if h is None else V.action_matrix(h)
        ans[i] = ans[i] + M if sign > 0 else ans[i] - M
    return ans


class CohomologyGroup:
    r"""
    ``H^1(G, V)``. Equality and hash are by identity; compare cocycle values. Without an exact finite free module only
    ``__call__`` and ``zero`` work (``space``, ``dimension``, ``gen`` raise ``NotImplementedError``). The caches are
    per object, and dropped by ``clear_cache`` and by pickling.
    """

    element_class = Cocycle

    def __init__(self, G, V):
        self.group = G
        self.module = V
        self._relators = tuple(tuple(r) for r in G.get_relation_words())
        self._gens = tuple(G.gens())
        self._cache = {}
        if getattr(V, "finite_free", False):
            _check_homomorphism(G, V, self._relators)

    def relator_words(self):
        return [list(r) for r in self._relators]

    def __call__(self, data):
        r"""
        A cocycle from: a list of values; a cocycle or object with ``evaluate(g)``; the integer 0; a module value
        (the constant cocycle); a function ``g -> value``.
        """
        G = self.group
        if isinstance(data, list):
            return self.element_class(self, data)
        if _is_int_zero(data):
            return self.zero()
        if hasattr(data, "evaluate"):
            return self.element_class(self, [data.evaluate(g) for g in self._gens])
        if isinstance(data, type(self.module.zero())):
            return self.element_class(self, [data for _ in self._gens])
        if callable(data):
            return self.element_class(self, [data(g) for g in self._gens])
        return self.element_class(self, [self.module.coerce(data) for _ in self._gens])

    def zero(self):
        return self.element_class(self, [self.module.zero() for _ in self._gens])

    def space(self):
        r"""
        Cocycles modulo coboundaries, a ``ZZ``-module (Sage quotient).
        """
        if "space" in self._cache:
            return self._cache["space"]
        V = self.module
        _require_quotient_ring(V)
        R = V.base_ring()
        Vdim = V.rank()
        gens = self._gens
        ambient = R ** (Vdim * len(gens))
        A = Matrix(R, Vdim * len(gens), 0)
        for r in self._relators:
            Alist = [MatrixSpace(R, Vdim, Vdim)(D) for D in fox_gradient(self, r)]
            newA = block_matrix(Alist, nrows=1)
            A = A.augment(newA.transpose())
        A = A.transpose()
        cocycles = ambient.submodule([ambient(o) for o in A.right_kernel_matrix().rows()])
        gmat = block_matrix([V.action_matrix(g) - 1 for g in gens], nrows=len(gens))
        coboundaries = cocycles.submodule([ambient(o) for o in gmat.columns()])
        ans = self._cache["space"] = cocycles.quotient(coboundaries)
        return ans

    def dimension(self):
        r"""
        The number of free invariants of ``space()``.
        """
        try:
            return len([o for o in self.space().invariants() if o == 0])
        except AttributeError:
            return self.space().rank()

    def gen(self, i):
        r"""
        The cocycle of the ``i``-th generator of ``space()`` (as old; with torsion, the first ones are torsion).
        """
        key = ("gen", int(Integer(i)))
        if key in self._cache:
            return self._cache[key]
        S = self.space()
        V = self.module
        vi = S.gen(i)
        if V.base_ring() is not ZZ:
            # a quotient vector space: its elements are quotient coordinates (and ``vi.lift()`` over GF(p) only lifts
            # those to ZZ), so lift through the space
            vi = S.lift(vi)
        else:
            try:
                vi = vi.lift()
            except AttributeError:
                pass
        vi = list(vi)
        n = V.rank()
        ans = self._cache[key] = self.element_class(self, [V.from_vector(vi[j : j + n]) for j in range(0, len(vi), n)])
        return ans

    def gens(self):
        return [self.gen(i) for i in range(self.dimension())]

    def clear_cache(self):
        self._cache = {}
        clear = getattr(self.module, "clear_cache", None)
        if clear is not None:
            clear()

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_cache"] = {}
        return d

    def __repr__(self):
        return "H^1(G,V), with G being %s and V = %s" % (self.group, type(self.module).__name__)
