"""Quick tests of the golden switch (WP 2d): ``python -m unittest darmonpoints.tests.golden.test_switch``.

Needs the stored datasets, ``GOLDEN_LC_TREE`` and ``DARMONPOINTS_FORBID_MAGMA=1`` (as golden T1).
"""
import copy
import importlib
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path
from unittest import mock

from sage.all import QQ, ZZ, Qq, set_random_seed

from darmonpoints.tests.golden import check_switch_log, compare_switch, switch

LC = os.environ.get("GOLDEN_LC_TREE", os.path.expanduser("~/DarmonVonk/level-computations-dev"))
if LC not in sys.path:
    sys.path.insert(0, LC)

# directory of the value-dump ``sitecustomize.py`` of the Stage 2 gate (kept outside the repository)
HOOK = os.environ.get("GOLDEN_DUMP_HOOK")
NEW = ("darmonpoints.groups.", "darmonpoints.sgroups.")
COUNTS = Counter()


def _mod(name):
    return importlib.import_module(name)


# ---- check functions run by harness children -----------------------------------------------------------------------
def seam_probe():
    """Which of the three seams and the guard are the originals in this item process."""
    dpm, dvm = _mod("darmonpoints.darmonpoints"), _mod("darmonpoints.darmonvonk")
    sar, gstore = _mod("darmonpoints.sarithgroup"), _mod("darmonpoints.groups.store")
    return {"darmonpoints": dpm.BigArithGroup is sar.BigArithGroup, "darmonvonk": dvm.BigArithGroup is sar.BigArithGroup,
            "load_group": gstore.load_group.__module__ == "darmonpoints.groups.store",
            "guard": sar.BigArithGroup_class.__init__.__module__ == "darmonpoints.sarithgroup"}


def dp_probe(prec, disc):
    """A low-precision Darmon point of T1-12 (30a1 on 5_6_1, one embedding)."""
    from darmonpoints.tests.golden import cases

    set_random_seed(7)
    return cases.dp_points("30a1", (5, 6, 1), [disc], [1], prec, embeddings=[0])


def padic_images(x):
    """A p-adic point, or a divisor, with all its precisions: ``==`` of p-adics only compares up to the lower one."""
    from darmonpoints.tests.golden.cases import padic_json

    if hasattr(x, "_ptdict"):
        return sorted((int(n), json.dumps(padic_json(P))) for P, n in x)
    return padic_json(x)


def run_child(func, params=None, **env):
    """The result of a check item in a fresh harness process, with ``env`` added (None removes a variable)."""
    e = dict(os.environ)
    for k in ("GOLDEN_GROUP_CLASS", "GOLDEN_SWITCH_LOG"):
        e.pop(k, None)
    hook = env.pop("hook", False)
    for k, v in env.items():
        e[k] = v
    if hook:
        e["PYTHONPATH"] = HOOK + os.pathsep + e.get("PYTHONPATH", "")
    item = {"id": "PROBE", "kind": "check", "func": "darmonpoints.tests.golden.test_switch:" + func,
            "params": params or {}}
    p = subprocess.run([sys.executable, "-m", "darmonpoints.tests.golden.harness", "--one", json.dumps(item)],
                       capture_output=True, text=True, env=e, timeout=1200)
    lines = [x for x in p.stdout.splitlines() if x.startswith("GOLDEN_RESULT ")]
    return (json.loads(lines[-1][14:]) if lines else None), p


class TestEnvironment(unittest.TestCase):
    def test_unset_and_old_leave_the_seams(self):
        for env in ({}, {"GOLDEN_GROUP_CLASS": "old"}):
            r, p = run_child("seam_probe", **env)
            self.assertEqual(r["status"], "pass", p.stderr[-2000:])
            self.assertEqual([r[k] for k in ("darmonpoints", "darmonvonk", "load_group", "guard")], [True] * 4, env)

    def test_old_with_dump_log_installs_no_seam(self):
        with tempfile.TemporaryDirectory() as d:
            r, p = run_child("seam_probe", GOLDEN_GROUP_CLASS="old", GOLDEN_SWITCH_LOG=d, hook=bool(HOOK))
            self.assertEqual(r["status"], "pass", p.stderr[-2000:])
            self.assertEqual([r[k] for k in ("darmonpoints", "darmonvonk", "load_group", "guard")], [True] * 4)
            # with GOLDEN_DUMP_HOOK the dump hook ran; in either case the switch did not
            self.assertEqual(sorted(os.listdir(d)), ["PROBE.dump.jsonl"] if HOOK else [])

    def test_no_personal_paths(self):
        here = Path(__file__).resolve().parent
        files = [here / "test_switch.py", here / "compare_switch.py", here / "check_switch_log.py"]
        files += sorted((here / "switch").glob("*.py"))
        for path in files:
            self.assertNotIn("/" + "home" + "/", path.read_text(), path.name)

    def test_new_is_installed_in_the_child(self):
        with tempfile.TemporaryDirectory() as d:
            r, p = run_child("seam_probe", GOLDEN_GROUP_CLASS="new", GOLDEN_SWITCH_LOG=d)
            self.assertEqual(r["status"], "pass", p.stderr[-2000:])
            self.assertEqual([r[k] for k in ("darmonpoints", "darmonvonk", "load_group", "guard")], [False] * 4)
            bad, _, _ = check_switch_log.check(d, items=["PROBE"])
            self.assertEqual(bad, [])

    def test_bad_value_raises(self):
        for value in ("New", "", "1"):
            with mock.patch.dict(os.environ, {"GOLDEN_GROUP_CLASS": value}):
                self.assertRaises(ValueError, switch.requested)
                self.assertRaises(ValueError, switch.install_from_env, "x")
        r, p = run_child("seam_probe", GOLDEN_GROUP_CLASS="yes")
        self.assertIsNone(r)
        self.assertIn("ValueError", p.stderr)
        e = dict(os.environ, GOLDEN_GROUP_CLASS="yes")
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run([sys.executable, "-m", "darmonpoints.tests.golden.run_golden", "--tier", "T1", "--items",
                                "T1-14", "--out", d], capture_output=True, text=True, env=e, timeout=600)
            self.assertNotEqual(p.returncode, 0)
            self.assertEqual(os.listdir(d), [])


class Switched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import arith_group_store as ags

        cls.ags = ags
        cls.gstore = _mod("darmonpoints.groups.store")
        cls.old_load = staticmethod(cls.gstore.load_group)
        cls.tmp = tempfile.TemporaryDirectory()
        with mock.patch.dict(os.environ, {"GOLDEN_SWITCH_LOG": cls.tmp.name}):
            switch.install("unit")

    @classmethod
    def tearDownClass(cls):
        switch.uninstall()
        cls.tmp.cleanup()

    def log(self):
        return [json.loads(x) for x in Path(self.tmp.name, "unit.switch.jsonl").read_text().splitlines()]


class TestSeams(Switched):
    def test_every_stored_level_loads_new(self):
        for level in ((5, 6, 1), (3, 10, 1), (3, 10, 7), (3, 14, 5), (5, 14, 3), (5, 6, 7), (7, 6, 5)):
            G = self.ags.load_arith_group(*level)
            for H in (G.new, G.Gn.new, G.Gpn.new):
                self.assertTrue(type(H).__module__.startswith(NEW), (level, type(H)))
            self.assertIsNot(G.Gn, G.Gpn)
            self.assertIs(G.small_group(), G.Gpn)
            self.assertIs(G.large_group(), G.Gn)
            self.assertEqual((G.Gn.level, G.Gpn.level), (level[2], level[0] * level[2]))
            COUNTS["levels"] += 1
        records = [r for r in self.log() if r.get("event") == "group" and r["how"] == "load"]
        self.assertGreaterEqual(len(records), 7)

    def test_build_gives_new_classes(self):
        for name in ("darmonpoints.darmonpoints", "darmonpoints.darmonvonk"):
            G = _mod(name).BigArithGroup(13, 6, 1, seed=3, magma=None, use_sage_db=False, outfile=None,
                                         use_shapiro=False, cohomological=True, magma_seed=5, nscartan=None, base=QQ)
            for H in (G.new, G.Gn.new, G.Gpn.new):
                self.assertTrue(type(H).__module__.startswith(NEW), type(H))
            self.assertEqual((G.p, G.discriminant, G.level, G.seed), (13, 6, 1, 3))

    def test_guards(self):
        from darmonpoints.sarithgroup import ArithGroup, BigArithGroup

        self.assertFalse(issubclass(switch.SwitchLeak, Exception))
        self.assertFalse(issubclass(switch.SwitchGap, Exception))
        for f in (lambda: BigArithGroup(5, 6, 1), lambda: ArithGroup(QQ, 6, None, 5),
                  lambda: ArithGroup(QQ, 1, None, 5, grouptype="PSL2"),
                  lambda: self.old_load(5, 6, 1, self.ags.read_roots())):
            self.assertRaises(switch.SwitchLeak, f)
        self.assertTrue(any(r.get("event") == "leak" for r in self.log()))

    def test_factory_gaps(self):
        factory = _mod("darmonpoints.darmonvonk").BigArithGroup
        for kwargs in ({"extra": 1}, {"info_magma": None}, {"GnBasis": None}, {"magma": object()},
                       {"use_sage_db": True}, {"nscartan": 3}):
            self.assertRaises(switch.SwitchGap, factory, 5, 6, 1, **kwargs)
        self.assertTrue(any(r.get("event") == "gap" for r in self.log()))

    def test_order_check_reaches_the_new_loader(self):
        from darmonpoints.core.errors import StoredGroupMismatch

        orig = self.ags._order_basis
        for level in ((3, 10, 1), (5, 6, 1)):
            asked = []

            def wrong(D, M):  # the Eichler order of level 7M: a genuine order, but not the stored one
                asked.append(M)
                basis = orig(D, 7 * M)
                self.assertIsNotNone(basis, (D, 7 * M))
                return basis

            with mock.patch.object(self.ags, "_order_basis", wrong):
                self.assertRaises(StoredGroupMismatch, self.ags.load_arith_group, *level)
            self.assertTrue(asked, level)
            COUNTS["order_checks"] += 1

    def test_factory_passes_the_seed(self):
        sbig = _mod("darmonpoints.sgroups.bigarith")
        factory = _mod("darmonpoints.darmonvonk").BigArithGroup
        for p in (2, 3, 5, 7):
            with mock.patch.object(sbig, "make_big_arith_group") as make:
                factory(p, 1, 11, seed=4, outfile=None, use_shapiro=False, logfile=None)
            self.assertEqual(make.call_args.args, (p, 1, 11))
            self.assertEqual(make.call_args.kwargs, {"base": None, "grouptype": None, "seed": 4, "logfile": None,
                                                     "outfile": None, "use_shapiro": False}, p)
            COUNTS["factory_keywords"] += 1
        for p, D, N in ((3, 10, 1), (2, 1, 11)):
            G = factory(p, D, N, seed=4, outfile=None)
            self.assertEqual((G.p, G.discriminant, G.level, G.seed), (p, D, N, 4))

    def test_factory_failure_is_not_caught(self):
        sbig = _mod("darmonpoints.sgroups.bigarith")
        for err in (RuntimeError, TypeError, ValueError, NotImplementedError):
            with mock.patch.object(sbig, "make_big_arith_group", side_effect=err("injected")):
                self.assertRaisesRegex(err, "injected", _mod("darmonpoints.darmonpoints").BigArithGroup, 5, 6, 1)


class TestAdapterAgainstOld(Switched):
    """The adapter against the old classes loaded from the same v2 entry (p = 3 and p = 5 by name)."""

    LEVELS = ((3, 10, 1), (5, 6, 1))

    def pair(self, level):
        new = self.ags.load_arith_group(*level)
        switch.uninstall()
        try:
            old = self.ags.load_arith_group(*level)
        finally:
            with mock.patch.dict(os.environ, {"GOLDEN_SWITCH_LOG": self.tmp.name}):
                switch.install("unit")
        self.assertEqual(type(old).__module__, "darmonpoints.sarithgroup")
        return old, new

    def words(self, H, rnd, n=12):
        gens = [g.quaternion_rep for g in H.gens()]
        out = []
        for _ in range(n):
            q = H.B.one()
            for _ in range(rnd.randint(1, 5)):
                g = rnd.choice(gens)
                q = q * (g if rnd.random() < 0.5 else g**-1)
            out.append(q)
        return out

    def test_elements_words_and_products(self):
        for level in self.LEVELS:
            old, new = self.pair(level)
            for key in ("Gn", "Gpn"):
                O, N = getattr(old, key), getattr(new, key)
                self.assertEqual([g.quaternion_rep for g in O.gens()], [g.quaternion_rep for g in N.gens()])
                self.assertEqual(O.get_relation_words(), N.get_relation_words())
                self.assertIs(N.gen(0), N.gen(0))
                self.assertIs(N(N.gen(0)).parent(), N)
                qs = self.words(O, random.Random(11))
                xo, xn = [O(q) for q in qs], [N(q) for q in qs]
                noncommuting = 0
                for (a, b), (c, d) in zip(zip(xo, xo[1:]), zip(xn, xn[1:])):
                    self.assertIs(c.parent(), N)
                    for f in (lambda g, h: g * h, lambda g, h: ~g, lambda g, h: g**-2, lambda g, h: g**3,
                              lambda g, h: g**0, lambda g, h: g * h**-1, lambda g, h: g.conjugate_by(h.quaternion_rep)):
                        self.assertEqual(f(a, b).quaternion_rep, f(c, d).quaternion_rep, (level, key))
                        self.assertIs(type(f(c, d)), type(c))
                        COUNTS["element_ops"] += 1
                    noncommuting += (a * b).quaternion_rep != (b * a).quaternion_rep
                    self.assertEqual(a == b, c == d)
                    self.assertEqual(a != b, c != d)
                    self.assertTrue(c * d**-1 * d == c)
                    self.assertEqual(hash(c * d**-1 * d), hash(c))
                    self.assertEqual(a.word_rep, c.word_rep)
                    self.assertEqual(O.get_word_rep(a.quaternion_rep), N.get_word_rep(c.quaternion_rep))
                    COUNTS["words"] += 1
                self.assertGreater(noncommuting, 0)
                self.assertEqual(sorted(O.abelianization().abelian_invariants()),
                                 sorted(N.abelianization().abelian_invariants()))

    def test_embeddings_and_actions(self):
        from darmonpoints.divisors import Divisors

        for level in self.LEVELS:
            p = level[0]
            old, new = self.pair(level)
            K = Qq(ZZ(p) ** 2, 200, names="g")
            tau = K.gen()
            D = Divisors(K)(tau) + 2 * Divisors(K)(tau + 1)
            old.get_embedding(30), new.get_embedding(30)
            for key in ("Gn", "Gpn"):
                O, N = getattr(old, key), getattr(new, key)
                for q in self.words(O, random.Random(13), 6):
                    a, b = O(q), N(q)
                    self.assertEqual(a.matrix(20), b.matrix(20))
                    self.assertEqual(O.embed(q, 25), N.embed(q, 25))
                    self.assertEqual(O.embed(q, 25), N.embed(b, 25))
                    self.assertEqual(a * tau, b * tau)
                    self.assertEqual(a * D, b * D)
                    for x in (tau, D):
                        self.assertEqual(padic_images(a * x), padic_images(b * x), (level, key))
                        self.assertEqual(padic_images(b * x), padic_images(b.new.act(x)), (level, key))
                    COUNTS["actions"] += 2
                    if a * D != (a**-1) * D:
                        COUNTS["actions_not_inverse_invariant"] += 1
                    self.assertRaises((AssertionError, TypeError), lambda: D * b)
                self.assertRaises(AssertionError, N.gen(0)._act_on_, tau, False)
        self.assertGreater(COUNTS["actions_not_inverse_invariant"], 0)

    def test_s_arithmetic_members(self):
        for level in self.LEVELS:
            p, D, M = level
            old, new = self.pair(level)
            for name in ("get_BT_reps", "get_BT_reps_twisted", "get_Up_reps", "coset_reps", "wp", "get_gis",
                         "get_gitildes"):
                self.assertEqual(getattr(old, name)(), getattr(new, name)(), (level, name))
                COUNTS["sarith_members"] += 1
            self.assertEqual(old.Gn.get_Up_reps(), new.Gn.get_Up_reps())
            self.assertEqual([tuple(e) for e in old.get_covering(2)], [tuple(e) for e in new.get_covering(2)])
            rnd = random.Random(17)
            bt = old.get_BT_reps() + old.get_BT_reps_twisted()
            for q in self.words(old.Gn, rnd, 6):
                x = q * rnd.choice(bt)
                self.assertEqual(old.reduce_in_amalgam(x, return_word=True), new.reduce_in_amalgam(x, return_word=True))
                self.assertEqual(old.get_coset_ti(q), new.get_coset_ti(q))
                COUNTS["amalgam"] += 2
            for l in (7, 11):
                for key in ("Gn", "Gpn"):
                    O, N = getattr(old, key), getattr(new, key)
                    reps = O.get_hecke_reps(l, use_magma=False)
                    self.assertEqual(reps, N.get_hecke_reps(l, use_magma=False))
                    do, dn = O.get_hecke_data(l), N.get_hecke_data(l)
                    self.assertEqual(sorted((str(k), str(v.quaternion_rep)) for k, v in do.items()),
                                     sorted((str(k), str(v.quaternion_rep)) for k, v in dn.items()))
                    for k, v in dn.items():
                        self.assertIs(v.parent(), N)
                    t = N.get_hecke_ti(reps[0], N.gen(0), l, False, reps=reps)
                    self.assertIs(t.parent(), N)
                    self.assertEqual(t.quaternion_rep, O.get_hecke_ti(reps[0], O.gen(0), l, False, reps=reps).quaternion_rep)
                    COUNTS["hecke"] += len(do)


class TestMatrixAdapterAgainstOld(Switched):
    """D = 1 (p = 2 and p = 3 by name in the Hecke operators): wrapped ``MatrixGroup`` against the old matrix group."""

    def test_matrix_group(self):
        from darmonpoints.sarithgroup import ArithGroup

        factory = _mod("darmonpoints.darmonvonk").BigArithGroup
        S = factory(5, 1, 3, outfile=None)
        switch.uninstall()
        try:
            old = ArithGroup(QQ, 1, None, 3, grouptype="PSL2")
        finally:
            with mock.patch.dict(os.environ, {"GOLDEN_SWITCH_LOG": self.tmp.name}):
                switch.install("unit")
        N = S.Gn
        self.assertEqual(type(N).__mro__[1].__name__, "WMatrixGroup")
        self.assertEqual([g.quaternion_rep for g in old.gens()], [g.quaternion_rep for g in N.gens()])
        rnd = random.Random(19)
        gens = [g.quaternion_rep for g in old.gens()]
        S.get_embedding(30)
        K = Qq(ZZ(5) ** 2, 200, names="g")
        tau = K.gen()
        for _ in range(12):
            q, r = (rnd.choice(gens) * rnd.choice(gens) ** -1 * rnd.choice(gens) for _ in range(2))
            a, b, c, d = old(q), old(r), N(q), N(r)
            self.assertEqual((a * b).quaternion_rep, (c * d).quaternion_rep)
            self.assertEqual((a**-2).quaternion_rep, (c**-2).quaternion_rep)
            self.assertEqual(a == b, c == d)
            self.assertEqual(a.word_rep, c.word_rep)
            self.assertEqual(S.embed(q, 20) * S.embed(r, 20), S.embed(c * d, 20))
            moebius = lambda m: (m[0, 0] * tau + m[0, 1]) / (m[1, 0] * tau + m[1, 1])
            self.assertEqual(c * tau, moebius(S.embed(q, S.embedding_precision())))
            self.assertEqual(padic_images(c * tau), padic_images(c.new.act(tau)))
            COUNTS["matrix_elements"] += 1
        for l in (2, 3, 7):
            reps = old.get_hecke_reps(l, use_magma=False)
            self.assertEqual(reps, N.get_hecke_reps(l, use_magma=False), l)
            do = old.get_hecke_data(l, hecke_reps=tuple(reps))
            dn = N.get_hecke_data(l, hecke_reps=tuple(N.get_hecke_reps(l, use_magma=False)))
            self.assertEqual(sorted((str(k), str(v.quaternion_rep)) for k, v in do.items()),
                             sorted((str(k), str(v.quaternion_rep)) for k, v in dn.items()), l)
            COUNTS["matrix_hecke"] += len(do)
        self.assertEqual(sorted(old.abelianization().abelian_invariants()),
                         sorted(N.abelianization().abelian_invariants()))


class TestBuiltAdapterAgainstOld(Switched):
    """D = 1 built at p = 2 and p = 3 by name: the adapter against the old S-arithmetic group on seeded inputs."""

    def test_p2_and_p3(self):
        from darmonpoints.divisors import Divisors
        from darmonpoints.sarithgroup import BigArithGroup

        factory = _mod("darmonpoints.darmonvonk").BigArithGroup
        for p, N in ((2, 11), (3, 5)):
            set_random_seed(2)
            new = factory(p, 1, N, seed=2, outfile=None)
            switch.uninstall()
            try:
                set_random_seed(2)
                old = BigArithGroup(p, 1, N, seed=2, outfile=None)
            finally:
                with mock.patch.dict(os.environ, {"GOLDEN_SWITCH_LOG": self.tmp.name}):
                    switch.install("unit")
            old.get_embedding(60), new.get_embedding(60)
            K = Qq(ZZ(p) ** 2, 200, names="g")
            for name in ("get_BT_reps", "get_BT_reps_twisted", "get_Up_reps", "wp"):
                self.assertEqual(getattr(old, name)(), getattr(new, name)(), (p, name))
            rnd = random.Random(29 + p)
            bt = old.get_BT_reps() + old.get_BT_reps_twisted()
            for key in ("Gn", "Gpn"):
                O, H = getattr(old, key), getattr(new, key)
                gens = [g.quaternion_rep for g in O.gens()]
                self.assertEqual(gens, [g.quaternion_rep for g in H.gens()])
                for _ in range(6):
                    q, r = (rnd.choice(gens) * rnd.choice(gens) ** -1 * rnd.choice(gens) for _ in range(2))
                    a, c = O(q), H(q)
                    self.assertEqual((a * O(r)).quaternion_rep, (c * H(r)).quaternion_rep)
                    self.assertEqual(O.get_word_rep(q), H.get_word_rep(q))
                    self.assertEqual(O.embed(q, 40), H.embed(c, 40))
                    tau = K(rnd.randrange(p**20)) / p + K(rnd.randrange(1, p**20)) * K.gen()
                    for x in (tau, Divisors(K)(tau) - 3 * Divisors(K)(tau + 1)):
                        self.assertEqual(padic_images(a * x), padic_images(c * x), (p, key, q))
                        self.assertEqual(padic_images(c * x), padic_images(c.new.act(x)), (p, key, q))
                    x = q * rnd.choice(bt)
                    self.assertEqual(old.reduce_in_amalgam(x, return_word=True), new.reduce_in_amalgam(x, return_word=True))
                    COUNTS["built_elements_p%d" % p] += 1


class TestLowPrecisionPoint(unittest.TestCase):
    def test_dp_point_equal_with_the_switch_on_and_off(self):
        results = []
        for value in ("old", "new"):
            r, p = run_child("dp_probe", {"prec": 10, "disc": 53}, GOLDEN_GROUP_CLASS=value)
            self.assertEqual(r["status"], "pass", p.stderr[-3000:] + str(r))
            results.append(r["1"]["53"]["0"])
        for e in results:
            e.pop("seconds")
        self.assertEqual(results[0], results[1])
        COUNTS["points"] += 1


# ---- the comparison and provenance scripts ------------------------------------------------------------------------
def padic(p, coords, val="0"):
    return {"coords": [{"lift": str(c), "prec": str(n)} for c, n in coords], "valuation": val,
            "precision_absolute": str(coords[0][1]), "modulus": "x", "p": p}


class TestCompare(unittest.TestCase):
    def test_negation_random_lifts(self):
        rnd = random.Random(5)
        for p in (2, 3, 5, 7):
            for _ in range(200):
                n = [rnd.randint(1, 8), rnd.randint(1, 8)]
                shift = rnd.choice([0, 0, 1])
                a = [Fraction(rnd.randrange(p**k), p**shift) for k in n]
                b = [(-x) % p**k if shift == 0 else -x + p**k * rnd.randint(-3, 3) for x, k in zip(a, n)]
                A, B = padic(p, list(zip(a, n))), padic(p, list(zip(b, n)))
                self.assertTrue(compare_switch.is_negation(A, B), (p, a, b, n))
                i = rnd.randrange(2)
                bad = list(b)
                bad[i] += Fraction(p) ** (n[i] - 1)  # the last known digit
                self.assertFalse(compare_switch.is_negation(A, padic(p, list(zip(bad, n)))), (p, a, bad, n))
                lower = [n[0] - (i == 0), n[1] - (i == 1)]
                self.assertFalse(compare_switch.is_negation(A, padic(p, list(zip(b, lower)))))
                COUNTS["negations"] += 3
        zero = [{"lift": "0", "prec": "+Infinity"}]
        A = dict(padic(3, [(1, 4)]), coords=zero)
        self.assertTrue(compare_switch.is_negation(A, copy.deepcopy(A)))
        B = copy.deepcopy(A)
        B["coords"][0]["lift"] = "81"
        self.assertFalse(compare_switch.is_negation(A, B))

    def test_negation_of_padic_elements(self):
        """Real elements at p = 2 and p = 3, among them inexact zeros of negative precision (lift ``O(p^n)``)."""
        from darmonpoints.tests.golden.cases import padic_json

        rnd = random.Random(23)
        for p in (2, 3):
            F = Qq(ZZ(p) ** 2, 30, names="g")
            K, g = F.base_ring(), F.gen()

            def coeff():
                if rnd.random() < 0.3:
                    return K(0, rnd.randint(-3, 3))
                v, n = rnd.choice([-2, 0, 1]), rnd.randint(1, 8)
                return K(QQ(rnd.randrange(1, p**n)) * QQ(p) ** v, v + n)

            for x in [F(K(1, 6)) + F(K(0, -1)) * g] + [F(coeff()) + F(coeff()) * g for _ in range(100)]:
                J, minus = padic_json(x), padic_json(-x)
                self.assertTrue(compare_switch.is_negation(J, minus), (p, J, minus))
                other = padic_json(-x + F(K(p) ** 6))
                self.assertEqual(compare_switch.is_negation(J, other), other == minus, (p, J, other))
                COUNTS["padic_negations"] += 1
                COUNTS["inexact_lifts"] += any(c["lift"].startswith("O(") for c in J["coords"])
        self.assertGreater(COUNTS["inexact_lifts"], 0)

    def dumps(self, d, points, items=("T1-12", "T1-16"), drop=()):
        os.makedirs(d)
        for item in items:
            if item in drop:
                continue
            lines = [{"kind": "start", "item": item}]
            if item == "T1-12":
                lines.append({"kind": "value", "name": "dp_points", "params": {"curve": "30a1", "group": [5, 6, 1],
                              "prec": 20}, "value": {"1": {"53": points}}})
            else:
                lines.append({"kind": "value", "name": "darmon_vonk_point", "params": {}, "value": [{"J": points}]})
            lines.append({"kind": "value", "name": "check:x", "params": {}, "value": {"digits": 3, "seconds": 1.0}})
            Path(d, item + ".dump.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))

    def test_compare(self):
        pts = {"0": {"J": padic(5, [(7, 20), (11, 20)]), "nn": "4", "seconds": 1.0}}
        changed = copy.deepcopy(pts)
        changed["0"]["J"]["coords"][1]["lift"] = str(11 + 5**19)
        items = ["T1-12", "T1-16"]
        with tempfile.TemporaryDirectory() as t:
            a, b, c, d, e = (os.path.join(t, x) for x in "abcde")
            self.dumps(a, pts)
            other = copy.deepcopy(pts)
            other["0"]["seconds"] = 99.0
            self.dumps(b, other)
            self.dumps(c, changed)
            self.dumps(d, pts, drop=("T1-16",))
            self.assertEqual(compare_switch.compare(a, b, items).bad, [])
            self.assertEqual(len(compare_switch.compare(a, c, items).bad), 2)  # T1-12 J and T1-16 J
            self.assertIn("missing dump", compare_switch.compare(a, d, items).gaps[0])
            self.assertIn("missing dump", compare_switch.compare(d, d, items).gaps[0])
            self.assertEqual(compare_switch.compare(a, d, items).bad, [])
            self.assertEqual(compare_switch.main([a, d, "--items", *items]), 3)
            self.assertEqual(compare_switch.main([a, c, "--items", *items]), 1)
            self.assertEqual(compare_switch.main([a, b, "--items", *items]), 0)
            # an entry missing on one side, and an item with no value on both sides
            self.dumps(e, pts)
            path = Path(e, "T1-16.dump.jsonl")
            path.write_text("".join(path.read_text().splitlines(True)[:-1]))
            self.assertEqual(compare_switch.compare(a, e, items).status, 3)
            path.write_text(path.read_text().splitlines(True)[0])
            self.assertEqual(compare_switch.compare(e, e, items).status, 3)
            # a value difference wins over a gap
            self.assertEqual(compare_switch.compare(c, e, items).status, 1)

    def test_precision_and_valuation_differences(self):
        J = padic(5, [(7, 20), (11, 20)])
        minus = padic(5, [(5**20 - 7, 20), (5**20 - 11, 20)])
        self.assertTrue(compare_switch.is_negation(J, minus))
        for key, value in (("valuation", "1"), ("precision_absolute", "19"), ("p", 7), ("modulus", "x^2 - 2")):
            self.assertFalse(compare_switch.is_negation(J, dict(minus, **{key: value})), key)
            self.assertFalse(compare_switch.is_negation(dict(J, **{key: value}), minus), key)
        self.assertFalse(compare_switch.is_negation(J, dict(minus, coords=minus["coords"][:1])))

        lower = copy.deepcopy(J)
        lower["coords"][0]["prec"] = "19"
        for other in (dict(J, valuation="1"), dict(J, precision_absolute="19"), lower):
            with tempfile.TemporaryDirectory() as t:
                a, b = os.path.join(t, "a"), os.path.join(t, "b")
                self.dumps(a, {"0": {"J": J}})
                self.dumps(b, {"0": {"J": other}})
                cmp = compare_switch.compare(a, b, ["T1-12", "T1-16"])
                self.assertEqual((cmp.status, len(cmp.bad)), (1, 2), other)  # T1-12 J and T1-16 J

    def test_store_negation_only_at_listed_points(self):
        keys = compare_switch.negated_keys()
        self.assertEqual(len(keys), 32)
        key = "561_p20|30a1|s1|d53|e1"
        self.assertIn(key, keys)
        J, minus = padic(5, [(7, 20), (11, 20)]), padic(5, [(5**20 - 7, 20), (5**20 - 11, 20)])
        def one(emb, x):
            return {emb: {"J": x}}
        for emb, second, allow, ok in (("1", minus, True, True), ("1", J, True, False), ("1", minus, False, False),
                                       ("0", minus, True, False)):
            with tempfile.TemporaryDirectory() as t:
                a, b = os.path.join(t, "a"), os.path.join(t, "b")
                self.dumps(a, one(emb, J), items=("T1-12",))
                self.dumps(b, one(emb, second), items=("T1-12",))
                cmp = compare_switch.Comparison(keys if allow else ())
                compare_switch.compare_item(cmp, "T1-12", "check", compare_switch.read_dump(Path(a, "T1-12.dump.jsonl")),
                                            compare_switch.read_dump(Path(b, "T1-12.dump.jsonl")))
                self.assertEqual(cmp.bad == [], ok, (emb, allow, cmp.bad))
                if allow:  # the other listed points are not in this synthetic dump
                    self.assertTrue(compare_switch.compare(a, b, ["T1-12"], True).gaps)


class TestCheckSwitchLog(unittest.TestCase):
    def test_check(self):
        new = {"event": "group", "how": "load", "p": 5, "D": 6, "N": 1, "G": NEW[1] + "bigarith.BigArithGroup",
               "Gn": NEW[0] + "fuchsian.FuchsianGroup", "Gpn": NEW[0] + "fuchsian.FuchsianGroup"}
        head = {"event": "installed"}
        cases = [("T1-11", [head, new], True), ("T1-11", [head], False), ("T1-11", [new], False),
                 ("T1-14", [head], True), ("T1-14", [head, new], False), ("T1-14", None, False),
                 ("T1-15", [head], True), ("T1-15", [head, new], False),
                 ("T1-18", [head, new, {"event": "leak", "class": "x"}], False),
                 ("T1-18", [head, new, {"event": "gap", "message": "x"}], False)]
        cases += [("T1-18", [head, new, dict(new, **{k: "darmonpoints.arithgroup.ArithGroup_rationalquaternion"})],
                   False) for k in ("G", "Gn", "Gpn")]
        for item, records, ok in cases:
            with tempfile.TemporaryDirectory() as d:
                if records is not None:
                    Path(d, item + ".switch.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
                bad, _, _ = check_switch_log.check(d, items=[item])
                self.assertEqual(bad == [], ok, (item, records, bad))
        self.assertEqual(len(check_switch_log.all_items()), 19)


def tearDownModule():
    print("compared:", dict(sorted(COUNTS.items())), file=sys.stderr)


if __name__ == "__main__":
    unittest.main()
