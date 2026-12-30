r"""
1-chains ``sum g|v`` on a finitely presented group (WP 3a part ii; successor of ``homology.OneChains`` without the
Hecke operators), ``zero_degree_equivalent`` and :func:`find_bounding_cycle`.

The module ``V`` is a :class:`~darmonpoints.coh.divisors.Divisors` (then ``g`` acts by ``g.matrix()``, or by
``emb(g.quaternion_rep, prec)`` when ``emb`` is given) or a coefficient module of
:mod:`darmonpoints.coh.actions` (then ``V.act(g, v)``). The group needs
``gens()``, ``gen(i)``, ``relation_lattice()``, ``get_relation_words()``, ``G(x)``, ``B`` (for
:func:`find_bounding_cycle`).
"""
from warnings import warn

from sage.functions.generalized import sgn
from sage.modules.free_module_element import vector
from sage.rings.infinity import Infinity
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ

from ..core.errors import InconsistentElementError
from ..groups.element import GroupElement
from ..groups.relations import calculate_relation
from ..groups.words import get_weight_vector, syllables_to_tietze, tietze_to_syllables
from .actions import add_values, is_empty_value
from .divisors import Divisors, _Accumulator
from .homology import Abelianization


class OneChains:
    r"""
    The group of 1-chains on ``G`` with values in ``V``. ``emb`` is used for divisors only (default: the matrices of
    the elements, :meth:`act`).
    """

    def __init__(self, G, V, emb=None):
        self.group = G
        self.module = V
        self.emb = emb
        self._abelianization = None

    def abelianization(self):
        r"""
        The abelianization of the group, built once per object.
        """
        if self._abelianization is None:
            self._abelianization = Abelianization(self.group)
        return self._abelianization

    def clear_cache(self):
        self._abelianization = None

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_abelianization"] = None
        return d

    def act(self, g, v):
        r"""
        The LEFT action of the group element ``g`` on the value ``v``. Divisors, without an ``emb`` of this object: the
        matrix ``g.matrix()``, at the current precision of the group's embedding, as in the old code (there ``g * v`` is
        the action of the element, not ``ArithGroupAction``, whose matrix at the precision cap of the field loses a
        digit). With ``emb``: ``emb(g.quaternion_rep, precision cap of the field)``.
        """
        if not isinstance(self.module, Divisors):
            return self.module.act(g, v)
        if self.emb is None:
            return v.act(g.matrix())
        try:
            prec = v.parent().base_ring().precision_cap()
        except AttributeError:
            prec = -1
        return v.act(self.emb(g.quaternion_rep, prec))

    def _element(self, g):
        if isinstance(g, GroupElement):
            if g.parent() is self.group:
                return g
            g = g.quaternion_rep
        return self.group(g)

    def __call__(self, data):
        r"""
        From 0, a dict ``{g: v}``, a list of pairs ``(g, v)`` (the last value wins for a repeated ``g``), a chain, or a
        group element ``g`` (the chain ``g|1``; not for divisors). Values are copied.
        """
        if isinstance(data, OneChain):
            data = list(data)
        if isinstance(data, GroupElement):
            if isinstance(self.module, Divisors):
                raise TypeError("a chain with divisor values needs a coefficient for the group element")
            data = {data: self.module.coerce([ZZ(1)])}
        elif not isinstance(data, (dict, list, tuple)) and data == 0:
            data = {}
        if isinstance(data, tuple):
            data = [data]
        V = self.module
        data = dict(data)
        return OneChain(self, {self._element(g): V.copy(V.coerce(v)) for g, v in data.items()})

    def __repr__(self):
        return "Group of 1-chains on %s with values in %s" % (self.group, self.module)


class OneChain:
    r"""
    A 1-chain: values indexed by group elements (in order of first insertion). Sums are raw (divisors keep the
    precision of each point; ``==`` compares the values at their common precision). As in the old code, a zero value given
    for a new element is kept. ``==`` means that ``self - other`` has no value left, except values that are equal on
    both sides; unhashable.
    """

    def __init__(self, parent, data):
        self._parent = parent
        self._dict = data

    def parent(self):
        return self._parent

    @property
    def _data(self):
        if self._dict is None:
            self._dict = dict(self._pairs)
        return self._dict

    def __getstate__(self):
        # pairs, not a dict: an element's hash needs the state of the element and of its parent
        return (self._parent, list(self._data.items()) if self._dict is not None else self._pairs)

    def __setstate__(self, state):
        self._parent, self._pairs = state
        self._dict = None

    def __iter__(self):
        V = self._parent.module
        return iter([(g, V.copy(v)) for g, v in self._data.items()])

    def __repr__(self):
        if not self._data:
            return "0"
        return " + ".join("{%s}|(%s)" % (g, v) for g, v in self._data.items())

    def size_of_support(self):
        return len(self._data)

    def short_rep(self):
        return [(g.size(), v.degree(), v.size()) for g, v in self._data.items()]

    def is_zero(self):
        return len(self._data) == 0

    def _new(self, data):
        return OneChain(self._parent, data)

    def _compatible(self, other):
        P, Q = self._parent, other._parent
        if P is not Q and (P.group is not Q.group or P.module is not Q.module):
            raise TypeError("chains of different groups or modules")

    def __add__(self, other):
        if isinstance(other, (int, Integer)) and other == 0:
            return self._new(dict(self._data))
        if not isinstance(other, OneChain):
            return NotImplemented
        self._compatible(other)
        V = self._parent.module
        newdict = {}
        for g, v in list(self._data.items()) + list(other._data.items()):
            if g in newdict:
                newdict[g] = add_values(newdict[g], v)
                if is_empty_value(V, newdict[g]):
                    del newdict[g]
            else:
                newdict[g] = v
        return self._new(newdict)

    __radd__ = __add__

    def __sub__(self, other):
        if not isinstance(other, OneChain):
            return NotImplemented
        self._compatible(other)
        V = self._parent.module
        newdict = dict(self._data)
        for g, v in other._data.items():
            if g in newdict:
                newdict[g] = add_values(newdict[g], v, -1)
                if is_empty_value(V, newdict[g]):
                    del newdict[g]
            else:
                newdict[g] = -v
        return self._new(newdict)

    def mult_by(self, a):
        a = ZZ(a)
        return self._new({g: a * v for g, v in self._data.items()} if a != 0 else {})

    __rmul__ = mult_by

    def __neg__(self):
        return self.mult_by(-1)

    def __eq__(self, other):
        if not isinstance(other, OneChain):
            return NotImplemented
        diff = self - other
        # the difference is raw: a value present on both sides may still be equal at the common precision
        return all(g in self._data and g in other._data and self._data[g] == other._data[g] for g in diff._data)

    __hash__ = None

    def _degree_map(self, degree_map):
        if isinstance(self._parent.module, Divisors):
            if degree_map is not None:
                warn("Using provided degree_map")
            else:
                degree_map = lambda v: v.degree()
        if degree_map is None:
            raise NotImplementedError("only implemented for divisors, or with a degree_map provided")
        return degree_map

    def is_degree_zero_valued(self, degree_map=None):
        degree_map = self._degree_map(degree_map)
        return all(degree_map(v) == 0 for v in self._data.values())

    def is_cycle(self, return_residue=False):
        r"""
        Whether ``d(self) = sum (g^-1 v - v)`` is zero (``(answer, d(self))`` with ``return_residue``).
        """
        HH = self._parent
        res = HH.module.zero()
        for g, v in self._data.items():
            res = add_values(res, add_values(HH.act(g**-1, v), v, -1))
        ans = HH.module.is_zero(res)
        return (ans, res) if return_residue else ans

    def zero_degree_equivalent(self, allow_multiple=False, degree_map=None, return_boundary=False):
        r"""
        A chain with degree-zero values equal to ``x_ord * self`` modulo boundaries, using the relators and

        - ``gh|v = g|v + h|g^-1 v``
        - ``g^a|v = g|(v + g^-1 v + ... + g^-(a-1) v)``
        - ``g^(-a)|v = - g^a|g^a v``

        ``x_ord`` is the order of the degree chain in the abelianization. Returns the chain, or ``(chain, x_ord)``
        with ``allow_multiple``; with ``return_boundary`` also the list of boundaries used by the syllable
        decomposition (the old list: not a complete certificate). Raises ``ValueError`` if the order is infinite (or
        not 1 without ``allow_multiple``), and
        :class:`~darmonpoints.core.errors.InconsistentElementError` if the result is not of degree zero.
        """
        given_degree_map = degree_map
        degree_map = self._degree_map(degree_map)
        HH = self._parent
        V = HH.module
        G = HH.group
        ngens = len(G.gens())
        Gab = HH.abelianization()
        oldvals = list(self._data.values())
        xlist = [(g, degree_map(v)) for g, v in zip(self._data.keys(), oldvals)]
        sum_abxlist = sum([Gab((x, n)) for x, n in xlist])
        x_ord = sum_abxlist.order()
        if x_ord == Infinity or (x_ord > 1 and not allow_multiple):
            raise ValueError("Must yield torsion element in abelianization (%s, order = %s)" % (sum_abxlist, x_ord))
        # scale the values here, not the relation terms appended below (they carry their own multiplicity)
        xlist = [(x, x_ord * n) for x, n in xlist]
        gwordlist = [x.word_rep for x, n in xlist]
        oldvals = [x_ord * v for v in oldvals]
        weight_vector = sum(n * vector(ZZ, get_weight_vector(x.word_rep, ngens)) for x, n in xlist)
        for c, r in calculate_relation(G.relation_lattice(), weight_vector, True):
            gwordlist.append(r)
            oldvals.append(ZZ(c) * V.an_element(degree=1))

        newdict = {}  # g -> sum of the values, in the order of first use
        inplace = isinstance(V, Divisors)
        boundary_list = []
        pows = {}

        def gpow(i, e):
            try:
                return pows[i, e]
            except KeyError:
                x = pows[i, e] = G.gen(i) ** e
                return x

        for gword, v in zip(gwordlist, oldvals):
            newv = V.copy(V.coerce(v))
            for i, a in tietze_to_syllables(gword):  # gi^a|v
                oldv = newv
                g = G.gen(i)
                newv = HH.act(gpow(i, -a), oldv)  # for the next syllable
                sign = 1
                if a < 0:
                    a = -a
                    oldv = newv if a == 1 else HH.act(gpow(i, a), oldv)
                    sign = -1
                for j in range(a):
                    if inplace:
                        try:
                            acc = newdict[g]
                        except KeyError:
                            acc = newdict[g] = _Accumulator(V.zero())
                        acc.add(sign, oldv)
                    else:
                        newdict[g] = add_values(newdict[g] if g in newdict else V.zero(), oldv, sign)
                    if return_boundary:
                        boundary_list.append((i, g, g ** (a - j - 1), HH.act(g, -sign * oldv)))  # negative sign included
                    if j < a - 1:
                        oldv = HH.act(gpow(i, -1), oldv)
        if inplace:
            newdict = {g: acc.divisor() for g, acc in newdict.items()}
        ans = OneChain(HH, newdict)
        if not ans.is_degree_zero_valued(degree_map=given_degree_map):
            raise InconsistentElementError("the chain is not valued in degree-zero divisors: %s" % [degree_map(v) for v in newdict.values()])
        if allow_multiple:
            return (ans, x_ord, boundary_list) if return_boundary else (ans, x_ord)
        return (ans, boundary_list) if return_boundary else ans

    def factor_into_generators(self, prec=None):
        r"""
        The chain rewritten on the generators with the three rules of :meth:`zero_degree_equivalent` (without
        relators, so without changing the degree). ``prec`` is unused (old signature).

        As the old method it raises ``AssertionError`` for a word with a negative syllable ``g^-a`` unless ``g^a``
        fixes the value: its final check compares with the wrong element (ported as is).
        """
        HH = self._parent
        V = HH.module
        G = HH.group
        newdict = {}
        for oldg, v in self._data.items():
            newv = v
            for i, a in tietze_to_syllables(oldg.word_rep):
                g = G.gen(i)
                oldv = newv
                newv = HH.act(g**-a, oldv)
                sign = 1
                if a < 0:
                    a = -a
                    oldv = HH.act(g**a, oldv)
                    sign = -1
                for j in range(a):
                    newdict[g] = add_values(newdict[g] if g in newdict else V.zero(), oldv, sign)
                    oldv = HH.act(g**-1, oldv)
                if a > 0 and not oldv == newv:  # as old: fails for a negative syllable unless g^|a| fixes v
                    raise AssertionError("factor_into_generators: oldv != newv")
        return OneChain(HH, newdict)


def find_bounding_cycle(G, gamma, npow=1):
    r"""
    ``gamma^npow`` written as a sum of boundaries ``del(g|g')``, as the list of ``(multiplicity, [g1, ...], g2)``
    (quaternions), port of ``ArithGroup_generic.find_bounding_cycle``. Uses

    - ``x^a g = a x + g - del(x^a|g) - del(x|(x + x^2 + ... + x^(a-1)))``
    - ``x^(-a) g = -a x + g + del(1|1) + del(x^a|x^-a) - del(x^(-a)|g) + del(x|(x + ... + x^(a-1)))``
    """
    if not npow > 0:
        raise AssertionError("npow should be positive")
    B = G.B
    gamma = G(gamma)
    gprimeq = gamma.quaternion_rep
    gprime = G(gprimeq)
    gword = tietze_to_syllables(gprime.word_rep)
    rels = calculate_relation(G.relation_lattice(), get_weight_vector(npow * gprime.word_rep, ngens=len(G.gens())), True)
    # if npow > 1, add the boundary relating gamma^npow with npow * gamma
    ans = [(-1, [gprimeq**j for j in range(1, npow)], gprimeq)] if npow > 1 else []

    num_terms = len(gword)
    for jj, (i, a) in enumerate(gword, 1):
        g = G.gens()[i]
        gq = g.quaternion_rep
        gaq = gq**a
        if jj < num_terms:
            ans.append((-npow, [gaq], G(syllables_to_tietze(gword[jj:])).quaternion_rep))
        if a < 0:  # g^a = -g^(-a) + del(g^a|g^(-a)) + del(1|1)
            ans.append((npow, [gaq**-1], gaq))
        if abs(a) > 1:
            ans.append((-sgn(a) * npow, [gq**j for j in range(1, abs(a))], gq))
    for m, rel in rels:
        # rel^m is equivalent to m * rel: they differ by a boundary that integrates to 1
        if not m > 0:
            raise AssertionError("positive multiplicity expected")
        rel_syllables = tietze_to_syllables(rel)
        num_terms = len(rel)
        for jj, (i, a) in enumerate(rel_syllables, 1):
            g = G.gens()[i]
            gq = g.quaternion_rep
            gaq = gq**a
            if jj < num_terms:
                ans.append((-m, [gaq], G(syllables_to_tietze(rel_syllables[jj:])).quaternion_rep))
            if a < 0:
                ans.append((m, [gaq**-1], gaq))
            if abs(a) > 1:
                ans.append((-sgn(a) * m, [gq**j for j in range(1, abs(a))], gq))
    # fix the boundaries of the form del(1|1), which were miscounted
    check = 0 if gprimeq != 1 else -npow
    for i, g1list, g2 in ans:
        for g1 in g1list:
            if G(g1).quaternion_rep == 1:
                check += i
            if (G(g1) * G(g2)).quaternion_rep == 1:
                check -= i
            if G(g2).quaternion_rep == 1:
                check += i
    ans.append((-check, [B(1)], B(1)))
    return ans
