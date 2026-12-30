r"""
``H_1(G, V)`` and the abelianization (WP 3a; successor of ``homology_abstract.HomologyGroup`` / ``Abelianization``),
with the same Sage constructions and iteration order as the old code, so that coordinates are identical. ``V`` is an
exact finite free module. The object takes a snapshot of the generators and relators at construction.
"""
from sage.matrix.constructor import Matrix
from sage.modules.free_module_element import vector
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ

from ..groups.element import GroupElement
from ..groups.words import tietze_to_syllables
from .actions import TrivialModule, copy_of, same_module
from .cocycle import _is_int_zero
from .cohomology import _check_homomorphism, _require_free, _require_quotient_ring


class HomologyClass:
    r"""
    A 1-cycle given by one value per generator. ``==`` compares the value lists (``== 0``: all values zero); hash as
    :class:`~darmonpoints.coh.cocycle.Cocycle`, never of the parent. Iteration gives ``(generator, value)``.
    """

    def __init__(self, parent, data):
        if not isinstance(data, list):
            raise TypeError("a list of values is expected")
        V = parent.module
        if len(data) != len(parent._gens):
            raise ValueError("expected %d values, got %d" % (len(parent._gens), len(data)))
        self._parent = parent
        self._val = tuple(copy_of(V, V.coerce(o)) for o in data)

    def parent(self):
        return self._parent

    def values(self):
        V = self._parent.module
        return [copy_of(V, v) for v in self._val]

    def __iter__(self):
        return iter(list(zip(self._parent._gens, self.values())))

    def vector(self):
        V = self._parent.module
        ambient = self._parent.space()
        ans = vector(sum([list(V.to_vector(o)) for o in self._val], []))
        W = ambient
        try:
            W = W.V()
        except AttributeError:
            pass
        return ambient(W(ans))

    def _new(self, values):
        return type(self)(self._parent, values)

    def _compatible(self, other):
        P, Q = self._parent, other._parent
        if P is not Q and (P.group is not Q.group or not same_module(P.module, Q.module)):
            raise TypeError("homology classes of different groups")

    def __add__(self, other):
        if _is_int_zero(other):
            return self._new(list(self._val))
        if not isinstance(other, HomologyClass):
            return NotImplemented
        self._compatible(other)
        return self._new([a + b for a, b in zip(self._val, other._val)])

    __radd__ = __add__

    def __sub__(self, other):
        if not isinstance(other, HomologyClass):
            return NotImplemented
        self._compatible(other)
        return self._new([a - b for a, b in zip(self._val, other._val)])

    def __neg__(self):
        return self._new([-a for a in self._val])

    def __rmul__(self, n):
        n = ZZ(n)
        return self._new([n * a for a in self._val])

    __mul__ = __rmul__

    def __eq__(self, other):
        if isinstance(other, HomologyClass):
            return list(self._val) == list(other._val)
        if _is_int_zero(other):
            return all(self._parent.module.is_zero(v) for v in self._val)
        return NotImplemented

    def __hash__(self):
        V = self._parent.module
        return hash(tuple(tuple(V.to_vector(v)) for v in self._val))

    def valuation(self, p=None):
        return min([u.valuation(p) for u in self._val])

    def order(self):
        return self.vector().order()

    def __repr__(self):
        return str(self.values())


class HomologyGroup:
    r"""
    ``H_1(G, V)`` for an exact finite free module ``V``. Equality and hash are by identity.
    """

    element_class = HomologyClass

    def __init__(self, G, V):
        _require_free(V)
        self.group = G
        self.module = V
        self._relators = tuple(tuple(r) for r in G.get_relation_words())
        self._gens = tuple(G.gens())
        self._cache = {}
        _check_homomorphism(G, V, self._relators)

    def space(self):
        r"""
        Cycles modulo boundaries (Sage quotient).
        """
        if "space" in self._cache:
            return self._cache["space"]
        V = self.module
        _require_quotient_ring(V)
        R = V.base_ring()
        Vdim = V.rank()
        gens = self._gens
        ambient = R ** (Vdim * len(gens))
        A = Matrix(R, Vdim, 0)
        for g in gens:
            ginv = g**-1
            for v in V.basis():
                A = A.augment(Matrix(R, Vdim, 1, list(vector(V.act(ginv, v) - v))))
        K = A.right_kernel_matrix()
        cycles = ambient.submodule([ambient(list(o)) for o in K.rows()])
        boundaries = []
        for r in self._relators:
            grad = self.twisted_fox_gradient(list(r))
            boundaries.extend(cycles(ambient(sum([list(a * vector(v)) for a in grad], []))) for v in V.basis())
        boundaries = cycles.submodule(boundaries)
        ans = self._cache["space"] = cycles.quotient(boundaries)
        return ans

    def twisted_fox_gradient(self, word):
        r"""
        The matrices ``D_i`` with boundary ``(D_i v)_i`` of the word; syllable by syllable, as old: for a positive
        letter ``x_i`` add ``h`` to ``D_i`` and set ``h = M(x_i^-1) h``; for an inverse letter set ``h = M(x_i) h`` and
        subtract ``h`` from ``D_i``. Touched entries are over ``ZZ`` (as old).
        """
        V = self.module
        Vdim = V.rank()
        one = Matrix(V.base_ring(), Vdim, Vdim, 1)
        zero = Matrix(V.base_ring(), Vdim, Vdim, 0)
        ans = [zero.__copy__() for _ in self._gens]
        h = one
        for i, a in tietze_to_syllables(list(word)):
            g = self._gens[i]
            A = V.action_matrix(g)
            Ainv = V.action_matrix(g**-1)
            for _ in range(abs(a)):
                if a > 0:
                    ans[i] += h
                    h = Ainv * h
                else:
                    h = A * h
                    ans[i] -= h
            ans[i] = ans[i].change_ring(ZZ)
        return ans

    def rank(self):
        try:
            return len([o for o in self.space().invariants() if o == 0])
        except AttributeError:
            return self.space().rank()

    def zero(self):
        return self.element_class(self, [self.module.zero() for _ in self._gens])

    def _from_coordinates(self, vi):
        vi = list(vi)
        V = self.module
        n = V.rank()
        return self.element_class(self, [V.from_vector(vi[j : j + n]) for j in range(0, len(vi), n)])

    def __call__(self, x):
        r"""
        From 0, a list of values, a pair ``(g, v)`` (the class of ``g|v``) or coordinates in ``space()``.
        """
        if not isinstance(x, GroupElement) and x == 0:
            return self.zero()
        if isinstance(x, list):
            return self.element_class(self, x)
        if isinstance(x, tuple) and len(x) == 2:
            g, v = x
            G = self.group
            V = self.module
            v = V.coerce(v)
            if not (isinstance(g, GroupElement) and g.parent() is G):
                g = G(g)
            grad = self.twisted_fox_gradient(g.word_rep)
            return self.element_class(self, [V.coerce(a * vector(v)) for a in grad])
        return self._from_coordinates(self._lift(self.space()(x)))

    def _lift(self, vi):
        r"""
        The vector in the ambient module of the class ``vi`` of :meth:`space`. Over ``ZZ`` the old second ``lift`` is
        kept; over a field it is skipped (it sends a vector over ``GF(p)`` to a representative that is not a cycle
        mod ``p``, so that ``space()(x)`` raised ``TypeError``).
        """
        try:
            vi = self.space().lift(vi)
        except AttributeError:
            pass
        if self.module.base_ring() is ZZ:
            try:
                vi = vi.lift()
            except AttributeError:
                pass
        return vi

    def gen(self, i):
        key = ("gen", int(Integer(i)))
        if key in self._cache:
            return self._cache[key]
        ans = self._cache[key] = self._from_coordinates(self._lift(self.space().gen(i)))
        return ans

    def free_gens(self):
        ans = []
        for i, g in enumerate(self.space().gens()):
            try:
                good = self.space().invariants()[i] == 0
            except AttributeError:
                good = True
            if good:
                ans.append(self.gen(i))
        return ans

    def ngens(self):
        return self.space().ngens()

    def gens(self):
        return [self.gen(i) for i in range(self.ngens())]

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
        return "H_1(G,V), with G being %s and V = %s" % (self.group, type(self.module).__name__)


class Abelianization(HomologyGroup):
    r"""
    ``H_1(G, ZZ)``, the abelianization of ``G``.
    """

    def __init__(self, G):
        HomologyGroup.__init__(self, G, TrivialModule(ZZ, 1))

    def ambient(self):
        return self.space().V()

    def abelian_group(self):
        return self.space()

    def abelian_invariants(self):
        return self.space().invariants()

    def __call__(self, x):
        r"""
        From a group element ``g``, a pair ``(g, n)``, or anything :class:`HomologyGroup` accepts.
        """
        if isinstance(x, tuple):
            if isinstance(x[1], tuple):
                return HomologyGroup.__call__(self, x)
            return HomologyGroup.__call__(self, (x[0], self.module.coerce([x[1]])))
        if isinstance(x, GroupElement) and x.parent() is self.group:
            return HomologyGroup.__call__(self, (x, self.module.coerce([1])))
        return HomologyGroup.__call__(self, x)

    def ab_to_G(self, x):
        r"""
        ``prod g_i^{x_i}`` (a group element of ``self.group``). ``x`` may come from any object with the same
        presentation (another instance, or an unpickled copy). A class of a different presentation or module raises
        ``TypeError``; as old, something that is not a homology class gives the integer 1.
        """
        if not isinstance(x, HomologyClass):
            return 1
        P = x.parent()
        if P is not self and not (
            same_module(self.module, P.module)
            and self._relators == P._relators
            and len(self._gens) == len(P._gens)
            and all(a.quaternion_rep == b.quaternion_rep for a, b in zip(self._gens, P._gens))
        ):
            raise TypeError("a homology class of a different presentation")
        ans = self.group.one()
        for g, (v,) in zip(self._gens, x.values()):
            ans = ans * g ** ZZ(v)
        return ans

    def __repr__(self):
        return "Abelianization of %s, with invariants %s" % (self.group, self.abelian_invariants())
