"""Shared helpers of the ``coh`` tests (WP 3a part i): the old and new groups of the stored data, the test modules.

Old side: old classes on the old group; new side: ``coh`` on the new group of the same stored data. Loaders and the
dataset-skip rule come from ``tests/groups/_helpers.py`` and ``tests/sgroups/_helpers.py``.
"""
import json
import os
import random

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, identity_matrix, lcm, matrix, vector
from sage.categories.action import Action
from sage.matrix.matrix_space import MatrixSpace
from sage.modules.free_module import FreeModule_ambient_pid

from ..groups._helpers import rng, seed_of, stored_fuchsian  # noqa: F401
from ..sgroups._helpers import PRIMES, SARITH_LEVELS, label, new_group, old_group  # noqa: F401

COUNTS = {}
_CACHE = {}


def count(name, k=1):
    COUNTS[name] = COUNTS.get(name, 0) + k


def dump_counts(module):
    out = os.environ.get("COH_COUNTS_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, module + ".json"), "w") as f:
            json.dump({"counts": COUNTS}, f, indent=1, sort_keys=True, default=str)


# ---- groups: (label, p or None, old group, new group) ----

D1_PRIMES = [3, 5, 7]


def fuchsian_groups():
    if "fuchsian" not in _CACHE:
        from darmonpoints.groups.store import import_arithgroup

        _CACHE["fuchsian"] = [("fuchsian " + n, None, old, import_arithgroup(data, group_class="new")) for n, data, old in stored_fuchsian()]
    return _CACHE["fuchsian"]


def level_pair(level):
    old, new = old_group(level), new_group(level)
    return [("%s Gn" % label(level), level[0], old.Gn, new.Gn), ("%s Gpn" % label(level), level[0], old.Gpn, new.Gpn)]


def d1_pair(p):
    """Matrix groups Gamma0(11), Gamma0(11 p) built without Magma, old and new."""
    if ("d1", p) not in _CACHE:
        from darmonpoints.sarithgroup import BigArithGroup as OldBig
        from darmonpoints.sgroups.bigarith import BigArithGroup

        old = OldBig(p, 1, 11, base=QQ, grouptype="PSL2", use_shapiro=False, outfile="/tmp/darmonpoints_coh.tmp")
        new = BigArithGroup.from_orders(p, 1, 11)
        _CACHE[("d1", p)] = [("D=1 p=%d N=11 Gn" % p, p, old.Gn, new.Gn), ("D=1 p=%d N=11 Gpn" % p, p, old.Gpn, new.Gpn)]
    return _CACHE[("d1", p)]


def sarith_groups():
    return [x for level in SARITH_LEVELS for x in level_pair(level)]


def d1_groups():
    return [x for p in D1_PRIMES for x in d1_pair(p)]


def all_groups():
    return fuchsian_groups() + sarith_groups() + d1_groups()


def is_matrix_group(G):
    return G.gen(0).quaternion_rep.__class__.__name__.startswith("Matrix")


# ---- exact modules ----


class Sym2:
    """g = [a b; c d] acting on the symmetric square (basis e1^2, e1 e2, e2^2); picklable."""

    def __call__(self, g):
        a, b, c, d = (ZZ(o) for o in g.quaternion_rep.list())
        return matrix(ZZ, 3, 3, [a * a, a * b, b * b, 2 * a * c, a * d + b * c, 2 * b * d, c * c, c * d, d * d])


class Conjugation:
    """Conjugation on the trace zero part of an order, in a fixed ZZ-basis of it; picklable."""

    def __init__(self, order_basis):
        B = order_basis[0].parent()
        rows = [list(e) for e in order_basis]
        t = [r[0] for r in rows]
        den = lcm([x.denominator() for x in t])
        ker = matrix(ZZ, len(rows), 1, [ZZ(x * den) for x in t]).left_kernel().basis()
        self.basis = [sum((c * e for c, e in zip(v, order_basis)), B(0)) for v in ker]
        self.M = matrix(QQ, [list(b) for b in self.basis])

    def __call__(self, g):
        B = self.basis[0].parent()
        q = B(list(g.quaternion_rep))
        qi = q**-1
        images = [vector(QQ, list(q * b * qi)) for b in self.basis]
        cols = self.M.solve_left(matrix(QQ, images))
        return cols.transpose().change_ring(ZZ)


def nontrivial_data(label_, newG):
    """(rank, matrix_of) of the nontrivial exact module of the group."""
    if is_matrix_group(newG):
        return 3, Sym2()
    return 3, Conjugation(list(newG._order.basis()))


class OwnAction(Action):
    def __init__(self, G, M):
        Action.__init__(self, G, M, is_left=True, op=__import__("operator").mul)

    def _act_(self, g, v):
        return self.right_domain()(self.right_domain().acting_matrix(g, self.right_domain().rank()) * v)


class OwnModule(FreeModule_ambient_pid):
    """A ZZ-free module with its own parent, ``acting_matrix`` and a registered left action (old-side oracle)."""

    def __init__(self, G, n, matrix_of):
        FreeModule_ambient_pid.__init__(self, ZZ, n)
        self._matrix_of = matrix_of
        # registered on the GROUP: Sage asks it before the generic action of an element (which needs ``embed``)
        G._unset_coercions_used()
        G.register_action(OwnAction(G, self))

    # by identity: two modules of the same rank are otherwise equal and Sage hands out the action of the first
    def __eq__(self, other):
        return self is other

    def __ne__(self, other):
        return self is not other

    def __hash__(self):
        return id(self)

    # no coercion between two such modules: Sage would hand out the registered action of the other one
    def _coerce_map_from_(self, S):
        if isinstance(S, OwnModule):
            return S is self
        return FreeModule_ambient_pid._coerce_map_from_(self, S)

    def acting_matrix(self, g, dim):
        return MatrixSpace(ZZ, dim, dim)(self._matrix_of(g))


class Identity:
    def __init__(self, n):
        self.n = n

    def __call__(self, g):
        return identity_matrix(ZZ, self.n)


def exact_modules(label_, oldG, newG):
    """[(name, old module, new module)]; cached (the registered actions hold weak references to their modules)."""
    key = ("modules", label_)
    if key not in _CACHE:
        _CACHE[key] = _exact_modules(label_, oldG, newG)
    return _CACHE[key]


def _exact_modules(label_, oldG, newG):
    from darmonpoints.coh.actions import MatrixModule, TrivialModule

    n, m = nontrivial_data(label_, newG)
    out = [
        ("ZZ", OwnModule(oldG, 1, Identity(1)), TrivialModule(ZZ, 1)),
        ("ZZ^3", OwnModule(oldG, 3, Identity(3)), TrivialModule(ZZ, 3)),
        ("adjoint", OwnModule(oldG, n, m), MatrixModule(ZZ, n, m)),
    ]
    for name, V_old, V_new in out:  # the registered old action IS the acting matrix (correction C7)
        for g in oldG.gens():
            for h in (g, g**-1):
                for v in V_old.gens():
                    assert h * v == V_old.acting_matrix(h, V_old.rank()) * v, (label_, name)
    return out


# ---- words ----


def random_word(r, ng, maxlen):
    return [r.choice([-1, 1]) * r.randint(1, ng) for _ in range(r.randint(0, maxlen))]


def word_list(label_, newG, n=100, maxlen=20, name="words"):
    r = rng(seed_of(label_ + name))
    ng = len(newG.gens())
    out = [[], [1], [-1], [-ng], [ng, 1], [-1, -1, -1], [-1, 1]]
    while len(out) < n:
        out.append(random_word(r, ng, maxlen))
    return out


def good_prime(G, p):
    for l in (13, 17, 19, 23, 29, 31):
        bad = 11 * 2 * 3 * 5 * 7
        if p is None or l != p:
            return l
    return 37


def hecke_words(label_, newG, l, nmax=40):
    """Words of the ``get_hecke_ti`` elements for l (long realistic words)."""
    reps = newG.get_hecke_reps(l, use_magma=False)
    reps = tuple(reps)
    out = []
    for gamma in newG.gens():
        for g in reps:
            x = newG.get_hecke_ti(g, gamma, l, False, reps=reps)
            out.append(list(newG(x).word_rep) if x.parent() is not newG else list(x.word_rep))
            if len(out) >= nmax:
                return out
    return out


# ---- representations that see precision ----


def rec(v):
    """A comparable record of a value, including the p-adic precision (``==`` of p-adics ignores lost digits). The
    kind is read from the attributes (Sage element classes are called ``<Parent>.element_class``)."""
    if hasattr(v, "_ptdict"):  # old divisors
        return ("div", sorted((str(P), str(P.precision_absolute()) if hasattr(P, "precision_absolute") else "", int(n)) for P, n in v))
    if hasattr(v, "_value") and hasattr(v, "power_series"):  # old meromorphic functions
        return ("mer", [(str(c), str(c.precision_absolute())) for c in v._value])
    if hasattr(v, "_moments"):  # old OCVn
        return ("oc", [(str(c), str(getattr(c, "precision_absolute", lambda: "")())) for c in v._moments.list()])
    assert hasattr(v, "base_ring") and v.base_ring().is_exact(), type(v)
    return ("v", tuple(v))
