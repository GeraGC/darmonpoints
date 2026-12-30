r"""
Cocycles of a finitely presented group with values in a coefficient module (WP 3a; successor of
``cohomology_abstract.CohomologyElement``), and :func:`word_terms`.

The value on a word is DEFINED as ``Phi(w) = sum_k s_k h_k . c(g_{i_k})`` with ``(i_k, h_k, s_k) = word_terms(G, w)``.
A module with ``composable = False`` computes exactly that (``h_k`` composed in the group); with ``composable = True``
it is computed by Horner from the right, which is equal for exact modules. For inexact values the two differ in
precision (iterating divisor actions loses digits), so ``composable`` must be declared truthfully.
"""
from sage.modules.free_module_element import vector
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ

from ..groups.element import GroupElement
from .actions import add_values, copy_of, same_module


def word_terms(G, word):
    r"""
    The triples ``(i, h, sign)`` with ``Phi(word) = sum sign * h . c(gen i)``; ``h`` is ``None`` (no action) for a
    positive first letter. For a positive letter ``h`` is the prefix before it, for an inverse letter the prefix
    including it. (Port of ``darmonvonk._word_terms``.)

    EXAMPLES::

        sage: from darmonpoints.coh.cocycle import word_terms
        sage: word_terms(None, [])
        []
    """
    terms = []
    if len(word) > 0:
        a = word[0]
        if a > 0:
            terms.append((a - 1, None, 1))
            h = G.gen(a - 1)
        else:
            a0 = -a - 1
            h = G.gen(a0) ** -1
            terms.append((a0, h, -1))
        for a in word[1:]:
            if a > 0:
                terms.append((a - 1, h, 1))
                h = h * G.gen(a - 1)
            else:
                a0 = -a - 1
                h = h * G.gen(a0) ** -1
                terms.append((a0, h, -1))
    return terms


def _element(G, x):
    if isinstance(x, GroupElement) and x.parent() is G:
        return x
    return G(x)


def _is_int_zero(x):
    return isinstance(x, (int, Integer)) and x == 0


class Cocycle:
    r"""
    The cocycle of ``parent`` (a :class:`~darmonpoints.coh.cohomology.CohomologyGroup`) with the given values on the
    generators (``len(values) == len(parent.group.gens())``; coerced by the module and copied).

    ``==`` compares the value lists (``== 0``: all values are zero). The hash never uses the parent: for exact finite
    free modules it hashes the value vectors, else only their number. Note that ``c == 0`` does not imply
    ``hash(c) == hash(0)``. ``c["key"]`` / ``c["key"] = v`` is a per-object attribute dictionary that arithmetic,
    ``==`` and ``hash`` ignore (pickle keeps it).
    """

    def __init__(self, parent, values):
        values = list(values)
        if len(values) != len(parent.group.gens()):
            raise ValueError("expected %d values, got %d" % (len(parent.group.gens()), len(values)))
        V = parent.module
        self._parent = parent
        self._val = tuple(copy_of(V, V.coerce(v)) for v in values)
        self._attributes = {}

    def parent(self):
        return self._parent

    def values(self):
        r"""
        The values on the generators, as a new list of copies.
        """
        V = self._parent.module
        return [copy_of(V, v) for v in self._val]

    def __getitem__(self, key):
        return self._attributes[key]

    def __setitem__(self, key, value):
        self._attributes[key] = value

    # ---- evaluation ----

    def evaluate(self, x, left_act_by=None):
        r"""
        The value on the group element ``x`` (or anything ``group(x)`` accepts), acted on by ``left_act_by``.
        """
        G = self._parent.group
        return self.evaluate_word(_element(G, x).word_rep, left_act_by=left_act_by)

    def evaluate_word(self, word, left_act_by=None):
        r"""
        The value on the Tietze word ``word``; the empty word gives zero and ignores ``left_act_by`` (as old).
        """
        V = self._parent.module
        word = tuple(word)
        if len(word) == 0:
            return V.zero()
        if V.composable:
            return self._horner(word, left_act_by)
        return self._terms_sum(word, left_act_by)

    def _terms_sum(self, word, left_act_by):
        V = self._parent.module
        terms = word_terms(self._parent.group, word)
        i, h, sign = terms[0]
        # the first term is not accumulated in place: a length one value is a copy of the stored one
        ans = copy_of(V, self._val[i]) if h is None else -V.act(h, self._val[i])
        for i, h, sign in terms[1:]:
            t = V.act(h, self._val[i])
            ans = add_values(ans, t, sign)
        return ans if left_act_by is None else V.act(left_act_by, ans)

    def _horner(self, word, left_act_by):
        r"""
        ``Phi(g w) = Phi(g) + g Phi(w)`` and ``Phi(g^-1) = -g^-1 Phi(g)``, from the right; ``reduce_work`` after every
        step, none after ``left_act_by``.
        """
        V = self._parent.module
        G = self._parent.group
        ans = None
        for g in reversed(word):
            if g > 0:
                val = V.to_work(self._val[g - 1])
                ans = val if ans is None else val + V.act_work(G.gen(g - 1), ans)
            else:
                g0 = -g - 1
                gamma = G.gen(g0) ** -1
                val = -V.act_work(gamma, V.to_work(self._val[g0]))
                ans = val if ans is None else val + V.act_work(gamma, ans)
            ans = V.reduce_work(ans)
        if left_act_by is not None:
            ans = V.act_work(left_act_by, ans)
        return copy_of(V, V.from_work(ans))

    def check_cocycle_property(self, g1=None, g2=None, function=None):
        r"""
        As the old method: with ``g1 is None`` the relators are evaluated (``function=-1``: return the values; else
        ``all(function(value))``); otherwise ``Phi(g1 g2) - Phi(g1) - g1 Phi(g2)`` (returned or tested).
        ``function=None`` is the module's ``is_zero``.
        """
        V = self._parent.module
        if function is None:
            function = V.is_zero
        if g1 is None:
            values = (self.evaluate_word(r) for r in self._parent.relator_words())
            if function == -1:
                return list(values)
            return all([function(v) for v in values])
        G = self._parent.group
        g1, g2 = _element(G, g1), _element(G, g2)
        diff = add_values(add_values(self.evaluate(g1 * g2), self.evaluate(g1), -1), V.act(g1, self.evaluate(g2)), -1)
        if function == -1:
            return diff
        return function(diff)

    # ---- arithmetic ----

    def _compatible(self, other):
        P, Q = self._parent, other._parent
        if P is not Q and (P.group is not Q.group or not same_module(P.module, Q.module)):
            raise TypeError("cocycles of different cohomology groups")

    def _new(self, values):
        return type(self)(self._parent, values)

    def __add__(self, other):
        if _is_int_zero(other):
            return self._new(self._val)
        if not isinstance(other, Cocycle):
            return NotImplemented
        self._compatible(other)
        return self._new([add_values(a, b) for a, b in zip(self._val, other._val)])

    __radd__ = __add__

    def __sub__(self, other):
        if not isinstance(other, Cocycle):
            return NotImplemented
        self._compatible(other)
        return self._new([add_values(a, b, -1) for a, b in zip(self._val, other._val)])

    def __neg__(self):
        return self._new([-a for a in self._val])

    def __rmul__(self, n):
        n = ZZ(n)
        return self._new([n * a for a in self._val])

    __mul__ = __rmul__

    def __truediv__(self, other):
        r"""
        The old ``_div_``: the quotient of the first pair of values with a nonzero denominator that divides.
        """
        if not isinstance(other, Cocycle):
            return NotImplemented
        ans = None
        for u, v in zip(self.values(), other.values()):
            if v != 0:
                try:
                    ans = u / v
                    break
                except (IndexError, ZeroDivisionError):
                    pass
        if ans is None:
            raise RuntimeError("It seems that we are trying to divide by 0")
        return ans

    # ---- comparison ----

    def __eq__(self, other):
        if isinstance(other, Cocycle):
            return list(self._val) == list(other._val)
        if _is_int_zero(other):
            return all(self._parent.module.is_zero(v) for v in self._val)
        return NotImplemented

    def __hash__(self):
        V = self._parent.module
        if V.exact and getattr(V, "finite_free", False):
            return hash(tuple(tuple(V.to_vector(v)) for v in self._val))
        return hash(len(self._val))

    def is_zero(self):
        r"""
        For exact finite free modules: the class in H^1 is zero (as old). Else: all values are zero.
        """
        V = self._parent.module
        if V.exact and getattr(V, "finite_free", False):
            return self.vector() == 0
        return all(V.is_zero(v) for v in self._val)

    def valuation(self, p=None):
        try:
            return min([u.valuation(p) for u in self._val])
        except TypeError:
            return min([u.valuation() for u in self._val])

    def vector(self):
        r"""
        The coordinates in ``parent.space()`` (exact finite free modules).
        """
        V = self._parent.module
        ambient = self._parent.space()
        ans = vector(sum([list(V.to_vector(v)) for v in self._val], []))
        return ambient(ambient.V()(ans))

    def __repr__(self):
        return "Cohomology class in %s" % self._parent
