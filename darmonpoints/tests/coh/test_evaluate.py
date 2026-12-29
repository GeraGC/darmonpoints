"""Test 2: ``evaluate`` / ``evaluate_word`` / ``left_act_by`` / ``check_cocycle_property`` = old, per module kind, and
``test_evaluation_order`` (the probe of the precision difference of the two strategies)."""
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, vector

from darmonpoints.coh.actions import ActionModule
from darmonpoints.coh.cocycle import word_terms
from darmonpoints.coh.cohomology import CohomologyGroup

from . import _padic
from ._helpers import (all_groups, count, d1_groups, dump_counts, exact_modules, good_prime, hecke_words, level_pair, rec, rng, sarith_groups, seed_of,
                       word_list)


def tearDownModule():
    dump_counts("test_evaluate")


def random_values(label_, n, ng):
    r = rng(seed_of(label_ + "vals%d" % n))
    return [[r.randint(-6, 6) for _ in range(n)] for _ in range(ng)]


class Base(unittest.TestCase):
    def words_of(self, lab, p, new, hecke=True, n=100):
        words = word_list(lab, new, n=n, maxlen=16, name="eval")
        words += [list(r) for r in new.get_relation_words()]
        if hecke:
            ls = [good_prime(new, p)] + ([p] if p is not None else [])
            for l in ls:
                hw = hecke_words(lab, new, l, nmax=15)
                self.assertTrue(hw)
                words += hw
                count("hecke words (l=%s)" % ("p" if l == p else "good"), len(hw))
        return words

    def compare(self, lab, kind, oc, nc, words, old, new, recf=rec):
        for k, w in enumerate(words):
            a = oc.evaluate(old(w))
            b = nc.evaluate_word(w)
            self.assertEqual(recf(a), recf(b), (lab, kind, w))
            count("evaluate_word " + kind)
            if k % 7 == 0:
                x = new.gens()[k % len(new.gens())] * new.gen(0) ** -1
                xo = old(x.quaternion_rep)
                self.assertEqual(recf(oc.evaluate(old(w), left_act_by=xo)), recf(nc.evaluate_word(w, left_act_by=x)), (lab, kind, w, "left"))
                count("left_act_by " + kind)
                self.assertEqual(recf(oc.evaluate(old(w))), recf(nc.evaluate(new(w))), (lab, kind, w, "element"))
                count("evaluate " + kind)
                q = x.quaternion_rep  # anything group(x) accepts: the word problem
                self.assertEqual(recf(oc.evaluate(old(q))), recf(nc.evaluate(q)), (lab, kind, "quaternion"))
                count("evaluate quaternion " + kind)


class TestExactModules(Base):
    def run_groups(self, groups):
        from darmonpoints.cohomology_abstract import CohomologyGroup as OldCG

        for lab, p, old, new in groups:
            words = self.words_of(lab, p, new)
            ng = len(new.gens())
            for name, V_old, V_new in exact_modules(lab, old, new):
                n = V_new.rank()
                vals = random_values(lab + name, n, ng)
                oc = OldCG(old, V_old)([V_old(v) for v in vals])
                nc = CohomologyGroup(new, V_new)(vals)
                self.compare(lab, name, oc, nc, words, old, new)
                # check_cocycle_property: all forms of the old method
                self.assertEqual([rec(v) for v in oc.check_cocycle_property(function=-1)], [rec(v) for v in nc.check_cocycle_property(function=-1)], (lab, name))
                self.assertEqual(oc.check_cocycle_property(), nc.check_cocycle_property(), (lab, name))
                r = rng(seed_of(lab + "ccp"))
                for _ in range(8):
                    i, j = r.randrange(ng), r.randrange(ng)
                    g1, g2 = new.gen(i), new.gen(j) ** -1
                    o1, o2 = old.gen(i), old.gen(j) ** -1
                    self.assertEqual(rec(oc.check_cocycle_property(o1, o2, function=-1)), rec(nc.check_cocycle_property(g1, g2, function=-1)), (lab, name, i, j))
                    self.assertEqual(oc.check_cocycle_property(o1, o2), nc.check_cocycle_property(g1, g2))
                    self.assertEqual(oc.check_cocycle_property(o1, o2, function=lambda x: x == 0), nc.check_cocycle_property(g1, g2, function=lambda x: x == 0))
                    count("check_cocycle_property " + name)

    def test_fuchsian(self):
        from ._helpers import fuchsian_groups

        self.run_groups(fuchsian_groups())

    def test_sarith_p3(self):
        self.run_groups([x for x in sarith_groups() if x[1] == 3])

    def test_sarith_p5(self):
        self.run_groups([x for x in sarith_groups() if x[1] == 5])

    def test_sarith_p7(self):
        self.run_groups([x for x in sarith_groups() if x[1] == 7])

    def test_d1(self):
        self.run_groups(d1_groups())


class TestDivisors(Base):
    """OLD divisor values through ``ActionModule`` (not composable), p = 3, 5, 7."""

    def run_groups(self, groups):
        for lab, p, old, new in groups:
            K = _padic.field(p)
            D, vals = _padic.divisor_values(lab, K, len(new.gens()))
            oc = _padic.old_cohomology(old, D, _padic.old_action_map(K))(vals)
            nc = CohomologyGroup(new, ActionModule(D, _padic.act_matrix_flt))(vals)
            words = self.words_of(lab, p, new, n=100)
            self.compare(lab, "divisors", oc, nc, words, old, new)
            a = oc.check_cocycle_property(old.gen(0), old.gen(1), function=-1)
            self.assertEqual(rec(a), rec(nc.check_cocycle_property(new.gen(0), new.gen(1), function=-1)))
            count("check_cocycle_property divisors")

    def test_p3(self):
        self.run_groups(level_pair((3, 10, 1)) + level_pair((3, 10, 7))[1:])

    def test_p5(self):
        self.run_groups(level_pair((5, 6, 1)) + level_pair((5, 14, 3))[1:])

    def test_p7(self):
        self.run_groups(level_pair((7, 6, 5)))

    def test_d1(self):
        from ._helpers import d1_pair

        for p in (3, 5, 7):
            self.run_groups(d1_pair(p)[1:])


class TestNewDivisors(Base):
    """Test 2 rerun with the NEW divisors through ``ActionModule``: new = old capped to the working precision."""

    def run_groups(self, groups):
        from darmonpoints.coh.divisors import Divisors

        from ._chains import same_divisor

        for lab, p, old, new in groups:
            K = _padic.field(p)
            D, vals = _padic.divisor_values(lab, K, len(new.gens()))
            Div = Divisors(K)
            oc = _padic.old_cohomology(old, D, _padic.old_action_map(K))(vals)
            nc = CohomologyGroup(new, ActionModule(Div, act_new_divisor))([Div([(n, P) for P, n in v]) for v in vals])
            stats = {}
            words = self.words_of(lab, p, new, n=100)
            for k, w in enumerate(words):
                same_divisor(self, nc.evaluate_word(w), oc.evaluate(old(w)), (lab, w), stats)
                count("evaluate_word new divisors")
                if k % 7 == 0:
                    x = new.gens()[k % len(new.gens())] * new.gen(0) ** -1
                    same_divisor(self, nc.evaluate_word(w, left_act_by=x), oc.evaluate(old(w), left_act_by=old(x.quaternion_rep)), (lab, w, "left"), stats)
                    count("left_act_by new divisors")
            self.assertEqual(oc.check_cocycle_property(), nc.check_cocycle_property(), lab)
            same_divisor(self, nc.check_cocycle_property(new.gen(0), new.gen(1), function=-1), oc.check_cocycle_property(old.gen(0), old.gen(1), function=-1), lab, stats)
            count("new divisors lowered (%s)" % lab, stats.get("lowered", 0))
            count("new divisors max digits lost (%s)" % lab, stats.get("max_lost", 0))

    def test_p3(self):
        self.run_groups(level_pair((3, 10, 1)) + level_pair((3, 10, 7))[1:])

    def test_p5(self):
        self.run_groups(level_pair((5, 6, 1)) + level_pair((5, 14, 3))[1:])

    def test_p7(self):
        self.run_groups(level_pair((7, 6, 5)))

    def test_d1(self):
        from ._helpers import d1_pair

        for p in (3, 5, 7):
            self.run_groups(d1_pair(p)[1:])


def act_new_divisor(g, v):
    return v.act(g.matrix().change_ring(v.parent().base()))


def check_property(case, lab, kind, oc, nc, old, new):
    """``check_cocycle_property`` = old: all forms (relators and pairs; values, default test)."""
    relators = [rec(v) for v in oc.check_cocycle_property(function=-1)]
    case.assertEqual(relators, [rec(v) for v in nc.check_cocycle_property(function=-1)], (lab, kind))
    case.assertEqual(oc.check_cocycle_property(), nc.check_cocycle_property(), (lab, kind))
    ng = len(new.gens())
    for k in range(4):
        i, j = k % ng, (3 * k + 1) % ng
        g1, g2 = new.gen(i), new.gen(j) ** -1
        o1, o2 = old.gen(i), old.gen(j) ** -1
        case.assertEqual(rec(oc.check_cocycle_property(o1, o2, function=-1)), rec(nc.check_cocycle_property(g1, g2, function=-1)), (lab, kind, i, j))
        case.assertEqual(oc.check_cocycle_property(o1, o2), nc.check_cocycle_property(g1, g2), (lab, kind, i, j))
        count("check_cocycle_property " + kind)


class TestMeromorphic(Base):
    def test_check_cocycle_property(self):
        for level in ((3, 10, 1), (5, 6, 1), (7, 6, 5)):
            lab, p, old, new = level_pair(level)[1]
            K = _padic.field(p)
            Mer, vals = _padic.mer_values(lab, K, p, len(new.gens()))
            oc = _padic.old_cohomology(old, Mer, _padic.old_action_map(K))(vals)
            nc = CohomologyGroup(new, ActionModule(Mer, _padic.act_matrix_flt))(vals)
            check_property(self, lab, "mer", oc, nc, old, new)

    def test_mer_on_gpn(self):
        for level in ((3, 10, 1), (5, 6, 1), (7, 6, 5)):
            lab, p, old, new = level_pair(level)[1]
            K = _padic.field(p)
            Mer, vals = _padic.mer_values(lab, K, p, len(new.gens()))
            oc = _padic.old_cohomology(old, Mer, _padic.old_action_map(K))(vals)
            nc = CohomologyGroup(new, ActionModule(Mer, _padic.act_matrix_flt))(vals)
            words = word_list(lab, new, n=100, maxlen=8, name="mer")
            words += [list(r) for r in new.get_relation_words()]
            for l in (good_prime(new, p), p):
                hw = hecke_words(lab, new, l, nmax=5)
                self.assertTrue(hw)
                words += hw
            self.compare(lab, "mer", oc, nc, words, old, new)


class TestOCVn(Base):
    def test_check_cocycle_property(self):
        from darmonpoints.ocmodule import OCVn

        for level, depth in (((5, 6, 1), 10), ((3, 10, 1), 10), ((7, 6, 5), 6)):
            lab, p, old, new = level_pair(level)[1]
            V = OCVn(p, depth)
            r = rng(seed_of(lab + "occcp"))
            vals = [V([r.randrange(p ** (depth - 1)) for _ in range(depth)]) for _ in new.gens()]
            oc = _padic.old_cohomology(old, V, lambda g, v: V.Sigma0()(g.matrix()) * v)(vals)
            nc = CohomologyGroup(new, _padic.OCAdapter(V))(vals)
            check_property(self, lab, "OCVn", oc, nc, old, new)

    def test_composable_adapter_on_gpn(self):
        from darmonpoints.ocmodule import OCVn

        for level, depth in (((5, 6, 1), 10), ((3, 10, 1), 10), ((7, 6, 5), 6)):
            lab, p, old, new = level_pair(level)[1]
            V = OCVn(p, depth)
            r = rng(seed_of(lab + "oc"))
            vals = [V([r.randrange(p ** (depth - 1)) for _ in range(depth)]) for _ in new.gens()]
            oc = _padic.old_cohomology(old, V, lambda g, v: V.Sigma0()(g.matrix()) * v)(vals)
            nc = CohomologyGroup(new, _padic.OCAdapter(V))(vals)
            words = word_list(lab, new, n=100, maxlen=16, name="oc")
            words += [list(w) for w in new.get_relation_words()][:4]
            for k, w in enumerate(words):
                a, b = oc.evaluate(old(w)), nc.evaluate_word(w)
                self.assertEqual(rec(a), rec(b), (lab, w))
                count("evaluate_word OCVn")
                if k % 5 == 0:
                    x = new.gen(k % len(new.gens())) ** -1
                    xo = old(x.quaternion_rep)
                    self.assertEqual(rec(oc.evaluate(old(w), left_act_by=xo)), rec(nc.evaluate_word(w, left_act_by=x)), (lab, w, "left"))
                    count("left_act_by OCVn")


def iterated(G, V, vals, word):
    """The Horner-like value with divisors: act by the generators only, from the right."""
    ans = None
    for g in reversed(word):
        gamma = G.gen(abs(g) - 1) if g > 0 else G.gen(-g - 1) ** -1
        if g > 0:
            ans = vals[g - 1] if ans is None else vals[g - 1] + V(gamma, ans)
        else:
            val = -V(gamma, vals[-g - 1])
            ans = val if ans is None else val + V(gamma, ans)
    return ans


class TestEvaluationOrder(unittest.TestCase):
    """The probe of the WP prompt: with divisors the iterated action loses precision relative to the composed one."""

    def test_evaluation_order(self):
        summary = {}
        for level in ((5, 6, 1), (3, 10, 1), (7, 6, 5)):
            lab, p, old, new = level_pair(level)[1]
            K = _padic.field(p)
            D, vals = _padic.divisor_values(lab + "probe", K, len(new.gens()))
            nc = CohomologyGroup(new, ActionModule(D, _padic.act_matrix_flt))(vals)
            r = rng(seed_of(lab + "probe"))
            lost = 0
            for _ in range(40):
                w = [r.choice([-1, 1]) * r.randint(1, len(new.gens())) for _ in range(8)]
                it = iterated(new, _padic.act_matrix_flt, vals, w)
                got = nc.evaluate_word(w)
                terms = None
                for i, h, s in word_terms(new, w):
                    t = vals[i] if h is None else _padic.act_matrix_flt(h, vals[i])
                    t = t if s > 0 else -t
                    terms = t if terms is None else terms + t
                self.assertEqual(rec(got), rec(terms), (lab, w))
                pa_got = sorted(P.precision_absolute() for P, n in got)
                pa_it = sorted(P.precision_absolute() for P, n in it)
                if len(pa_got) == len(pa_it):
                    if any(a > b for a, b in zip(pa_got, pa_it)):
                        lost += 1
                    self.assertTrue(all(a >= b for a, b in zip(pa_got, pa_it)), (lab, w, pa_got, pa_it))
                count("evaluation order words")
            summary[lab] = lost
        print("evaluation order: words where the iterated action is less precise:", summary)
        self.assertTrue(sum(summary.values()) > 0, summary)


if __name__ == "__main__":
    unittest.main()
