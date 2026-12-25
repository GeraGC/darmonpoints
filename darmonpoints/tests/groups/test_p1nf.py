"""WP 2a4 part ii: ``groups.matrix_nf.p1nf`` against the old ``my_p1list_nf`` (the oracle).

Everything is compared with exact structure: the list of the projective line (representatives and their order, since
they enter the cusp tables), ``normalize`` with and without scalar on random pairs that include zero entries and pairs not
coprime to the level, ``lift_to_sl2_Ok`` and ``make_coprime``, the right actions of S, TS, T_alpha, J_epsilon, the errors
(class and message), and independent properties (the normal form is in the list, is invariant under a unit scalar, the
scalar of ``with_scalar`` does what it says, S has order 2 and TS order 3). Every test reports how many inputs it compared.
Fields: Z[w] = O_F for Q(i), Q(sqrt -2), Q(sqrt -3), Q(sqrt -7) and the class number 2 field Q(sqrt -5).
"""
import ast
import json
import os
import random
import subprocess
import sys
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, NumberField, ZZ, polygen

import darmonpoints
from darmonpoints import my_p1list_nf as old
from darmonpoints.groups.matrix_nf import p1nf as new

from ._mnf import FIELDS, count, dump_counts

PKG = os.path.dirname(darmonpoints.__file__)
SEED = 20261225
_F = {}


def tearDownModule():
    dump_counts("test_p1nf")


def field(name):
    if name not in _F:
        F = NumberField(FIELDS[name], "w")
        _F[name] = (F, F.gen())
    return _F[name]


def canon(x):
    """Exact structure: symbols as ('sym', pair), every number with its type and repr."""
    if isinstance(x, (old.MyMSymbol, new.P1NFSymbol)):
        return ("sym", canon(x.tuple()))
    if isinstance(x, (list, tuple)):
        return (type(x).__name__, tuple(canon(y) for y in x))
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    try:
        par = repr(x.parent())
    except AttributeError:
        par = ""
    return (type(x).__name__, par, repr(x))


def outcome(fn, *a, **k):
    try:
        return ("ok", canon(fn(*a, **k)))
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        return ("err", type(e).__name__, str(e))


def levels(name, maxnorm=60):
    """Ideals of F (principal or not) up to ``maxnorm``: 1, the primes above 2, 3, 5, 7, 11, 13, their products and squares."""
    F, w = field(name)
    ps = [P for p in (2, 3, 5, 7, 11, 13) for P in F.primes_above(p)]
    cand = [F.ideal(1)] + ps + [P * Q for i, P in enumerate(ps) for Q in ps[i:]] + [P**3 for P in ps]
    out = []
    for I in cand:
        if I.absolute_norm() <= maxnorm and I not in out:
            out.append(I)
    return out


def relt(F, rng, b=8):
    return F([rng.randint(-b, b) for _ in range(F.degree())])


def pairs(F, N, rng, n):
    """Random pairs: generic, with a zero entry, with entries in N (the level), common factors, both zero."""
    g = N.gens_reduced()[0]
    out = [(F(0), F(0)), (F(0), F(1)), (F(1), F(0)), (g, F(1)), (F(1), g), (g, g), (F(0), g)]
    while len(out) < n:
        k = rng.random()
        c, d = relt(F, rng), relt(F, rng)
        if k < 0.1:
            c = F(0)
        elif k < 0.2:
            d = F(0)
        elif k < 0.35:
            c = c * g
        elif k < 0.5:
            f = relt(F, rng, 3)
            c, d = c * f, d * f
        out.append((c, d))
    return out


class TestList(unittest.TestCase):
    def test_lists_equal_old(self):
        total = 0
        built = 0
        for name in FIELDS:
            for N in levels(name):
                o = outcome(lambda: old.P1NFList(N).list())
                n = outcome(lambda: new.P1NF(N).list())
                self.assertEqual(o, n, (name, N))
                if o[0] == "ok":
                    built += 1
                    P = new.P1NF(N)
                    syms = [s.tuple() for s in P.list()]
                    if N.is_one():
                        # old defect, ported: for the unit ideal the list is [(0 : 1), (1 : 0)] (two names of the one point)
                        self.assertEqual((len(P), new.psi(N)), (2, 1))
                    else:
                        self.assertEqual(len(P), new.psi(N), (name, N))
                        self.assertEqual(len(P), old.psi(N))
                        # independent: the symbols are distinct and fixed by normalization (for non-principal prime
                        # factors the old list has repeated symbols: old defect, ported, only compared with the old list)
                        if all(Q.is_principal() for Q in N.prime_factors()):
                            self.assertEqual(len(set(syms)), len(syms), (name, N))
                            for s in P.list():
                                self.assertEqual(P.normalize(*s.tuple()), s, (name, N, s))
                        else:
                            count("p1nf.list_nonprincipal_primes")
                    total += len(syms)
                else:
                    count("p1nf.list_errors")
                count("p1nf.list")
        self.assertGreater(built, 100)

    def test_error_of_the_old_list_is_reproduced(self):
        """Q(sqrt -23) has class number 3: the old construction of the list for the level 6 fails in the ideal arithmetic
        (``ZeroDivisionError``: it divides by a non-principal divisor's generator); the new one fails alike."""
        F = NumberField(polygen(QQ, "x") ** 2 + 23, "a")
        N = F.ideal(6)
        o = outcome(lambda: old.P1NFList(N).list())
        n = outcome(lambda: new.P1NF(N).list())
        self.assertEqual(o[0], "err")
        self.assertEqual(o, n)
        count("p1nf.list_errors")

    def test_errors_for_non_principal_levels_equal_old(self):
        F, w = field("q5")
        for N in [F.ideal(2, 1 + w), F.ideal(3, 1 + w), F.ideal(3, 1 - w)]:
            o = outcome(lambda: old.P1NFList(N).list())
            n = outcome(lambda: new.P1NF(N).list())
            self.assertEqual(o, n, N)
            count("p1nf.nonprincipal")


def count_of(name):
    from ._mnf import COUNTS

    return COUNTS.get(name, 0)


class TestNormalize(unittest.TestCase):
    def test_normalize_equals_old(self):
        rng = random.Random(SEED)
        ok = err = 0
        for name in FIELDS:
            for N in levels(name, 40)[::3]:
                F, w = field(name)
                if outcome(lambda: old.P1NFList(N).list())[0] != "ok":
                    continue
                Po, Pn = old.P1NFList(N), new.P1NF(N)
                for c, d in pairs(F, N, rng, 40):
                    for ws in (False, True):
                        o = outcome(Po.normalize, c, d, ws)
                        n = outcome(Pn.normalize, c, d, ws)
                        self.assertEqual(o, n, (name, N, c, d, ws))
                        o2 = outcome(old.normalize_tuple, N, (c, d), ws)
                        n2 = outcome(new.normalize_tuple, N, (c, d), ws)
                        self.assertEqual(o2, n2, (name, N, c, d, ws))
                        self.assertEqual(o, o2)
                        ok += o[0] == "ok"
                        err += o[0] == "err"
                        count("p1nf.normalize")
        self.assertGreater(ok, 500)
        self.assertGreater(err, 20, "the error paths (non-coprime pairs) must be compared too")

    def test_plain_integers_and_ints(self):
        for name in ("qi", "q3"):
            F, w = field(name)
            N = F.ideal(3 + w) if name == "qi" else F.ideal(2)
            for c, d in [(1, 2), (0, 1), (2, 0), (5, 7), (-3, 4)]:
                o = outcome(old.normalize_tuple, N, (c, d))
                n = outcome(new.normalize_tuple, N, (c, d))
                self.assertEqual(o, n)
                count("p1nf.normalize_ints")

    def test_properties_independent_of_old(self):
        """For (c, d) coprime to N: the normal form is in the list, equal for all unit multiples, and the scalar does what
        it says."""
        rng = random.Random(SEED + 1)
        checked = 0
        for name in FIELDS:
            F, w = field(name)
            for N in levels(name, 40)[::2]:
                if N.is_one() or outcome(lambda: new.P1NF(N).list())[0] != "ok":
                    continue
                if not all(Q.is_principal() for Q in N.prime_factors()):
                    continue  # (old defect: the list and the normal forms are wrong for non-principal prime factors)
                P = new.P1NF(N)
                for _ in range(25):
                    c, d = relt(F, rng), relt(F, rng)
                    if N.is_one() or not F.ideal(c, d, *N.gens()).is_one():
                        continue
                    u, s = P.normalize(c, d, with_scalar=True)
                    c1, d1 = s.tuple()
                    self.assertIn(s, P.list())
                    self.assertTrue(F(u * c1 - c) in N and F(u * d1 - d) in N, (N, c, d, u, s))
                    self.assertTrue((F.ideal(u) + N).is_one())
                    lam = relt(F, rng)
                    if (F.ideal(lam) + N).is_one():
                        self.assertEqual(P.normalize(lam * c, lam * d), s, (N, c, d, lam))
                    checked += 1
                    count("p1nf.properties")
        self.assertGreater(checked, 300)


class TestLift(unittest.TestCase):
    def test_lift_equals_old_and_is_a_lift(self):
        rng = random.Random(SEED + 2)
        ok = err = 0
        for name in FIELDS:
            F, w = field(name)
            for N in levels(name, 40)[::3]:
                if outcome(lambda: old.P1NFList(N).list())[0] != "ok":
                    continue
                for c, d in pairs(F, N, rng, 12) + [(F(1), F(1)), (F(1) + N.gens_reduced()[0], F(5))]:
                    o = outcome(old.lift_to_sl2_Ok, N, c, d)
                    n = outcome(new.lift_to_sl2_Ok, N, c, d)
                    self.assertEqual(o, n, (name, N, c, d))
                    if o[0] == "ok":
                        a, b, c2, d2 = new.lift_to_sl2_Ok(N, c, d)
                        self.assertEqual(F(a) * F(d2) - F(b) * F(c2), 1)
                        self.assertTrue(F(c2) - c in N and F(d2) - d in N)
                        self.assertTrue(all(F(t).is_integral() for t in (a, b, c2, d2)))
                        ok += 1
                    else:
                        err += 1
                    count("p1nf.lift")
        self.assertGreater(ok, 100)
        self.assertGreater(err, 20)

    def test_lift_python_ints(self):
        F, w = field("qi")
        N = F.ideal(3)
        N2 = F.ideal(2 + w)
        for c, d in [(1, 2), (0, 1), (2, 0), (4, 5), (0, 0), (3, 6), (7, 1)]:
            self.assertEqual(outcome(old.lift_to_sl2_Ok, N, c, d), outcome(new.lift_to_sl2_Ok, N, c, d), (c, d))
            count("p1nf.lift_ints")
        # a Sage Integer is not accepted by the old function in general (for a level whose generator is not an integer
        # the ideal arithmetic fails): same outcomes, and some are errors
        errs = 0
        for M in (N, N2):
            for c, d in [(ZZ(1), w), (ZZ(2), w), (F(2), ZZ(1)), (ZZ(0), F(2)), (ZZ(2), ZZ(5)), (w, ZZ(1))]:
                o = outcome(old.lift_to_sl2_Ok, M, c, d)
                self.assertEqual(o, outcome(new.lift_to_sl2_Ok, M, c, d), (M, c, d))
                errs += o[0] == "err"
                count("p1nf.lift_sage_ints")
        self.assertGreater(errs, 0)

    def test_make_coprime_equals_old(self):
        rng = random.Random(SEED + 3)
        n_ok = 0
        for name in FIELDS:
            F, w = field(name)
            for N in levels(name, 30)[::2]:
                for c, d in pairs(F, N, rng, 10):
                    o = outcome(old.make_coprime, N, c, d)
                    n = outcome(new.make_coprime, N, c, d)
                    self.assertEqual(o, n, (name, N, c, d))
                    if o[0] == "ok":
                        c2, d2 = new.make_coprime(N, c, d)
                        self.assertTrue(F(d2 - d) in N)
                        n_ok += 1
                    count("p1nf.make_coprime")
        self.assertGreater(n_ok, 100)

    def test_psi_and_predicates_equal_old(self):
        for name in FIELDS:
            F, w = field(name)
            for N in levels(name, 80):
                self.assertEqual(old.psi(N), new.psi(N))
                count("p1nf.psi")
            for I in (F.ideal(1) / 2, F.ideal(3) / 5):
                self.assertEqual(outcome(old.psi, I), outcome(new.psi, I))
                self.assertEqual(outcome(new.psi, I)[0], "err")
            rng = random.Random(SEED + 4)
            for _ in range(40):
                I, J = F.ideal(relt(F, rng)), F.ideal(relt(F, rng))
                self.assertEqual(old.new_is_coprime(I, J), new.is_coprime_ideals(I, J))
                self.assertEqual(old.new_is_zero(I), new.is_zero_ideal(I))
                count("p1nf.predicates")


class TestActions(unittest.TestCase):
    def test_actions_equal_old(self):
        rng = random.Random(SEED + 5)
        n = 0
        for name in FIELDS:
            F, w = field(name)
            units = [F(-1), F(1)] + [F(u) for u in F.unit_group().gens_values()] + [F(u) for u in F.roots_of_unity()]
            for N in levels(name, 35)[::4]:
                if N.is_one() or outcome(lambda: old.P1NFList(N).list())[0] != "ok":
                    continue
                Po, Pn = old.P1NFList(N), new.P1NF(N)
                self.assertEqual(len(Po), len(Pn))
                for i in range(len(Pn)):
                    alphas = [F(0), F(1), w, F(-3), relt(F, rng), relt(F, rng), F(1) / 2]
                    for a in alphas:
                        self.assertEqual(outcome(Po.apply_T_alpha, i, a), outcome(Pn.apply_T_alpha, i, a), (name, N, i, a))
                        n += 1
                    self.assertEqual(outcome(Po.apply_T_alpha, i), outcome(Pn.apply_T_alpha, i))
                    self.assertEqual(outcome(Po.apply_S, i), outcome(Pn.apply_S, i), (name, N, i))
                    self.assertEqual(outcome(Po.apply_TS, i), outcome(Pn.apply_TS, i), (name, N, i))
                    for u in units:
                        self.assertEqual(outcome(Po.apply_J_epsilon, i, u), outcome(Pn.apply_J_epsilon, i, u), (name, N, i, u))
                        self.assertEqual(outcome(Po.apply_J_epsilon, i, u, F(-1)), outcome(Pn.apply_J_epsilon, i, u, F(-1)))
                        n += 2
                    count("p1nf.actions")
                # independent: S has order 2, TS has order 3
                for i in range(len(Pn)):
                    self.assertEqual(Pn.apply_S(Pn.apply_S(i)), i)
                    self.assertEqual(Pn.apply_TS(Pn.apply_TS(Pn.apply_TS(i))), i)
        self.assertGreater(n, 1000)

    def test_position_error_equals_old(self):
        F, w = field("qi")
        N = F.ideal(2 + w)
        Po, Pn = old.P1NFList(N), new.P1NF(N)
        for bad in [old.MyMSymbol(0, 5), "x", None]:
            o = outcome(Po._position, bad)
            n = outcome(Pn._position, bad if not isinstance(bad, old.MyMSymbol) else new.P1NFSymbol(0, 5))
            self.assertEqual(o[0], "err")
            self.assertEqual(o[1:], n[1:])
            count("p1nf.position_error")
        # old defect (formatting): the message of a tuple argument raises TypeError in the old code
        self.assertEqual(outcome(Po._position, (0, 1))[1:2], ("TypeError",))
        self.assertEqual(outcome(Pn._position, (0, 1))[1:], ("ValueError", "(0, 1) is not in the list of M-symbols"))
        self.assertEqual(outcome(Po._position, Po[1]), outcome(Pn._position, Pn[1]))


class TestClasses(unittest.TestCase):
    def test_methods_and_comparisons_equal_old(self):
        F, w = field("qi")
        Ns = [F.ideal(2 + w), F.ideal(3), F.ideal(1 + w), F.ideal(1)]
        for N in Ns:
            Po, Pn = old.P1NFList(N), new.P1NF(N)
            self.assertEqual(repr(Po), repr(Pn))
            self.assertEqual(len(Po), len(Pn))
            self.assertEqual(Po.N(), Pn.N())
            self.assertEqual(canon(Po.list()), canon(Pn.list()))
            self.assertIs(Pn.list(), Pn.list())
            self.assertEqual(canon(Po[0]), canon(Pn[0]))
            self.assertEqual(canon(Po[-1]), canon(Pn[-1]))
            self.assertEqual(outcome(Po.__getitem__, len(Po)), outcome(Pn.__getitem__, len(Pn)))
            self.assertEqual(canon(list(Po)), canon(list(Pn)))
            count("p1nf.class")
        for N1 in Ns:
            for N2 in Ns:
                a, b = old.P1NFList(N1), old.P1NFList(N2)
                c, d = new.P1NF(N1), new.P1NF(N2)
                for op in ("__lt__", "__le__", "__eq__", "__ne__", "__gt__", "__ge__"):
                    self.assertEqual(getattr(a, op)(b), getattr(c, op)(d), (N1, N2, op))
                    count("p1nf.richcmp")
        o = outcome(lambda: old.P1NFList(Ns[0]) < 3)
        n = outcome(lambda: new.P1NF(Ns[0]) < 3)
        self.assertEqual(o[:2], n[:2])
        self.assertEqual(o[0], "err")

    def test_lift_method_deviation(self):
        F, w = field("qi")
        N = F.ideal(2 + w)
        o = outcome(old.P1NFList(N).lift_to_sl2_Ok, 2)
        self.assertEqual(o[:2], ("err", "AttributeError"), "the old method always fails: that is the defect")
        n = outcome(new.P1NF(N).lift_to_sl2_Ok, 2)
        self.assertEqual(n[:2], ("err", "NotImplementedError"))
        count("p1nf.lift_method")

    def test_symbol_class(self):
        s, t = old.MyMSymbol(1, 2), new.P1NFSymbol(1, 2)
        self.assertEqual((repr(s), s.tuple(), hash(s)), (repr(t), t.tuple(), hash(t)))
        self.assertEqual((s == old.MyMSymbol(1, 2), s == (1, 2), s == old.MyMSymbol(2, 1)), (t == new.P1NFSymbol(1, 2), t == (1, 2), t == new.P1NFSymbol(2, 1)))
        self.assertEqual((s == t, t == s), (False, False))
        # the old symbol cannot be unpacked or indexed (old defect: it makes the old find_matrix_from_cusp of a number field
        # fail); the new one can be unpacked (named deviation) and is still not indexable
        with self.assertRaises(TypeError):
            c, d = s
        with self.assertRaises(TypeError):
            s[0]
        c, d = t
        self.assertEqual((c, d), (1, 2))
        self.assertEqual(tuple(t), t.tuple())
        with self.assertRaises(TypeError):
            t[0]
        count("p1nf.symbol")

    def test_no_global_state(self):
        """No module-level cache; the data of a level is kept in the dictionary of the caller; results do not depend on it."""
        self.assertFalse(hasattr(new, "_level_cache"))
        self.assertFalse(hasattr(new, "P1NFList_clear_level_cache"))
        F, w = field("qi")
        N = F.ideal(1 + 3 * w)
        P1, P2 = new.P1NF(F.ideal(1 + 3 * w)), new.P1NF(F.ideal(1 + 3 * w))
        self.assertIsNot(P1._cache, P2._cache)
        self.assertIn("level_data", P1._cache)
        rng = random.Random(SEED + 6)
        mine = {}
        for c, d in pairs(F, N, rng, 60):
            self.assertEqual(outcome(new.normalize_tuple, N, (c, d)), outcome(new.normalize_tuple, N, (c, d), False, mine))
            count("p1nf.cache_equal")
        self.assertIn("level_data", mine)
        # a stale cache of another level must not be used: the cache belongs to the caller and one level
        self.assertEqual(new.normalize_tuple(N, (F(2), F(3))), new.normalize_tuple(N, (F(2), F(3)), cache={}))


class TestCacheAcrossLevels(unittest.TestCase):
    def test_one_cache_for_several_levels(self):
        """One dictionary of the caller used for several levels (in both orders): every result is that of no cache and of
        the old code, so the data of a level is never used for another one."""
        rng = random.Random(SEED + 7)
        F, w = field("qi")
        for levels_ in ((6, 15), (15, 6), (9, 6)):
            mine = {}
            todo = [(F.ideal(M), pairs(F, F.ideal(M), rng, 40)) for M in levels_]
            # fill the cache at every level first, so that each later call finds the data of another level there as well
            for N, ps in todo + todo:
                for c, d in ps:
                    for ws in (False, True):
                        cached = outcome(new.normalize_tuple, N, (c, d), ws, mine)
                        self.assertEqual(cached, outcome(new.normalize_tuple, N, (c, d), ws), (levels_, N, c, d, ws))
                        self.assertEqual(cached, outcome(old.normalize_tuple, N, (c, d), ws), (levels_, N, c, d, ws))
                        count("p1nf.cache_across_levels")


class TestRepeatedSymbols(unittest.TestCase):
    def test_actions_equal_old_on_lists_with_repeated_symbols(self):
        """Q(sqrt -5), levels (2), (3), (7): the list has repeated symbols (non-principal prime factors) and the actions
        must return the first position, as the old linear search does."""
        F, w = field("q5")
        for M in (2, 3, 7):
            Po, Pn = old.P1NFList(F.ideal(M)), new.P1NF(F.ideal(M))
            syms = [s.tuple() for s in Pn.list()]
            self.assertLess(len(set(syms)), len(syms), (M, "the level no longer has repeated symbols"))
            for i in range(len(Pn)):
                for meth in ("apply_S", "apply_TS", "apply_T_alpha"):
                    self.assertEqual(outcome(getattr(Po, meth), i), outcome(getattr(Pn, meth), i), (M, meth, i))
                    count("p1nf.actions_repeated")
                for a in (F(0), w, F(-3)):
                    self.assertEqual(outcome(Po.apply_T_alpha, i, a), outcome(Pn.apply_T_alpha, i, a), (M, i, a))
                    count("p1nf.actions_repeated")


class TestIndependence(unittest.TestCase):
    CODE = r"""
import sys, types, json
import sage.all
base = set(sys.modules)
pkg = types.ModuleType("darmonpoints"); pkg.__path__ = [%(path)r]; sys.modules["darmonpoints"] = pkg
import importlib
for m in %(mods)r:
    importlib.import_module(m)
new = set(sys.modules) - base
old = sorted(m for m in new if m.startswith("darmonpoints.") and m.split(".")[1] not in %(newpk)r)
gp = sorted(m for m in new if "interfaces.gp" in m or "interfaces.magma" in m)
print(json.dumps({"old": old, "gp": gp, "loaded": sorted(m for m in new if m.startswith("darmonpoints."))}))
"""
    NEW = ["core", "padic", "fields", "qalg", "groups", "qquadratic"]

    def run_code(self, mods):
        code = self.CODE % {"path": PKG, "mods": mods, "newpk": self.NEW}
        out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        return json.loads(out.stdout.strip().splitlines()[-1])

    def test_import_with_a_stub_package(self):
        res = self.run_code(["darmonpoints.groups.matrix_nf.p1nf", "darmonpoints.groups.matrix_nf.group"])
        # darmonpoints.moments (old Cython module) reaches every module through padic.integers (WP 1b1): not ours
        self.assertEqual([m for m in res["old"] if m != "darmonpoints.moments"], [], res["loaded"])
        self.assertEqual(res["gp"], [])
        self.assertIn("darmonpoints.groups.matrix_nf.group", res["loaded"])
        self.assertIn("darmonpoints.groups.matrix_nf.p1nf", res["loaded"])
        count("p1nf.independence")

    def test_p1nf_alone_loads_only_itself(self):
        res = self.run_code(["darmonpoints.groups.matrix_nf.p1nf"])
        self.assertEqual(res["old"], [])
        self.assertEqual(
            set(res["loaded"]), {"darmonpoints.groups", "darmonpoints.groups.matrix_nf", "darmonpoints.groups.matrix_nf.p1nf"}
        )
        self.assertNotIn("darmonpoints.groups.matrix_nf.group", res["loaded"])

    def test_the_check_detects_an_old_import(self):
        res = self.run_code(["darmonpoints.groups.matrix_nf.p1nf", "darmonpoints.my_p1list_nf"])
        self.assertIn("darmonpoints.my_p1list_nf", res["old"])

    def test_no_function_level_imports_no_star_imports(self):
        found = []
        for f in ("groups/matrix_nf/p1nf.py", "groups/matrix_nf/group.py", "groups/matrix_nf/__init__.py"):
            with open(os.path.join(PKG, f)) as fh:
                src = fh.read()
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for sub in ast.walk(node):
                        if isinstance(sub, (ast.Import, ast.ImportFrom)) and sub is not node:
                            found.append((f, node.name, ast.unparse(sub)))
                if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
                    found.append((f, "star", ast.unparse(node)))
            self.assertNotIn("sage.interfaces", src)
            self.assertNotIn("magma(", src.replace("magma=None", ""))
        self.assertEqual(found, [])
        count("p1nf.ast_scan")


if __name__ == "__main__":
    unittest.main()
