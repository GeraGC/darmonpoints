"""Test 6 (chains): ``OneChains`` / ``zero_degree_equivalent`` / ``factor_into_generators`` / ``is_cycle`` /
``find_bounding_cycle`` = old, on ``Gn`` and ``Gpn`` of the 7 levels and on the D = 1 groups."""
import io
import pickle
import subprocess
import sys
import unittest
from contextlib import redirect_stdout

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Qq

from darmonpoints.coh.actions import ActionModule, MatrixModule
from darmonpoints.coh.chains import OneChain, OneChains, find_bounding_cycle
from darmonpoints.coh.divisors import Divisors
from darmonpoints.core.errors import InconsistentElementError, PrecisionError
from darmonpoints.divisors import Divisors as OldDivisors
from darmonpoints.homology import OneChains as OldOneChains
from darmonpoints.groups.words import tietze_to_syllables

from ._chains import PREC, embedding, flat_divisor, min_prec, old_pairs, pt_prec, same_divisor
from ._helpers import SARITH_LEVELS, count, d1_pair, dump_counts, exact_modules, level_pair, rec, rng, seed_of


def tearDownModule():
    dump_counts("test_chains")


_FIELDS = {}


def field(p, key):
    if (p, key) not in _FIELDS:
        _FIELDS[p, key] = Qq(ZZ(p) ** 2, PREC, names="c%d%d" % (p, key))
    return _FIELDS[p, key]


def quiet(f, *args, **kwargs):
    with redirect_stdout(io.StringIO()):
        return f(*args, **kwargs)


def old_factor(chain):
    """The steps of the old ``factor_into_generators`` for positive words, without its final ``assert``."""
    H = chain.parent()
    G = H.group()
    out = {}
    for h, v in chain:
        newv = v
        for i, a in tietze_to_syllables(h.word_rep):
            assert a > 0
            g = G.gen(i)
            oldv = newv
            newv = g**-a * oldv
            for _ in range(a):
                out[g] = out[g] + oldv if g in out else oldv
                oldv = g**-1 * oldv
    return H(out)


def commutator(i, j, a=1, b=1):
    return [i] * a + [j] * b + [-i] * a + [-j] * b


def words(new, r):
    """Words in the generators: commutators with several syllables and negative exponents, relators times
    commutators (their weight is a nonzero element of the relation lattice) and random words."""
    ng = len(new.gens())
    rels = [list(x) for x in new.get_relation_words()]
    i, j, k = r.sample(range(1, ng + 1), 3) if ng >= 3 else (1, ng, 1)
    out = [commutator(i, j, 2, 1) + commutator(k, i, 1, 2), commutator(-j, k, 1, 3)]
    if rels:
        long = max(rels, key=len)
        out.append(long + commutator(i, -k))
        out.append([-x for x in reversed(rels[r.randrange(len(rels))])] + commutator(j, k, 2, 2))
    out.append([r.choice([-1, 1]) * r.randint(1, ng) for _ in range(5)])
    return out


def rand_points(K, r):
    a = K.gen()
    p = K.prime()
    return K(r.randint(0, p**4)) + a * r.randint(1, p**3)


class Chains:
    """The same chains on the old and new group, with values from the same random points."""

    def __init__(self, lab, p, old, new, K):
        self.r = rng(seed_of(lab + "chains"))
        self.K, self.old, self.new = K, old, new
        self.DN, self.DO = Divisors(K), OldDivisors(K)
        self.HN, self.HO = OneChains(new, self.DN), OldOneChains(old, self.DO)

    def chain(self, data):
        """``data``: list of (word or (new element, old element), [(n, P)])."""
        new, old = {}, {}
        for w, pairs in data:
            gn, go = (self.new(w), self.old(w)) if isinstance(w, list) else w
            new[gn] = self.DN(pairs)
            old[go] = self.DO(pairs)
        return self.HN(new), self.HO(old)

    def divisor(self, degree=None):
        r = self.r
        pairs = [(r.choice([-2, -1, 1, 2]), rand_points(self.K, r)) for _ in range(r.randint(1, 3))]
        if degree == 0:
            d = sum(n for n, _ in pairs)
            pairs.append((-d, rand_points(self.K, r)))
        return pairs


class Base(unittest.TestCase):
    def setUp(self):
        self.undecided = []

    def check_no_raise(self):
        """No ``zero_degree_equivalent`` call raised for lack of precision."""
        self.assertEqual(self.undecided, [])

    def same_chain(self, new, old, where):
        nk = [(g.quaternion_rep, list(g.word_rep)) for g, _ in new]
        ok = [(g.quaternion_rep, list(g.word_rep)) for g, _ in old]
        self.assertEqual(nk, ok, where)
        for (g, v), (_, w) in zip(new, old):
            self.assertEqual(type(g).__module__, "darmonpoints.groups.element", where)
            same_divisor(self, v, w, where)

    def zde(self, cn, co, where, lab):
        """``zero_degree_equivalent`` = old (term by term, x_ord, boundary list) and the boundary identity."""
        try:
            want = quiet(co.zero_degree_equivalent, allow_multiple=True, return_boundary=True)
        except ValueError:
            with self.assertRaises(ValueError):
                cn.zero_degree_equivalent(allow_multiple=True)
            count("zde infinite order (both raise)")
            return
        try:
            ans, x_ord, bdry = cn.zero_degree_equivalent(allow_multiple=True, return_boundary=True)
        except PrecisionError:
            self.undecided.append(where)
            count("zde undecided pole (new raises)")
            return
        oans, ox, obdry = want
        self.assertEqual(x_ord, ox, where)
        self.same_chain(ans, oans, where)
        self.assertEqual(len(bdry), len(obdry), where)
        for (i, g, h, v), (oi, og, oh, ov) in zip(bdry, obdry):
            self.assertEqual((i, g.quaternion_rep, h.quaternion_rep), (oi, og.quaternion_rep, oh.quaternion_rep), where)
            same_divisor(self, v, ov, where)
        ans2, x2 = cn.zero_degree_equivalent(allow_multiple=True)
        self.assertEqual((x2, flat(ans2)), (x_ord, flat(ans)), where)
        self.assertTrue(ans.is_degree_zero_valued(), where)
        if x_ord == 1:
            self.assertEqual(flat(cn.zero_degree_equivalent()), flat(ans), where)
        else:
            with self.assertRaises(ValueError):
                cn.zero_degree_equivalent()
        count("zero_degree_equivalent")
        count("boundary terms", len(bdry))
        count("x_ord > 1", int(x_ord > 1))
        self.boundary_identity(ans, cn, x_ord, where)

    def boundary_identity(self, ans, chain, x_ord, where):
        """``d(result) = x_ord d(input)`` as divisors, compared modulo ``p^N``."""
        d1 = ans.is_cycle(return_residue=True)[1]
        d2 = chain.is_cycle(return_residue=True)[1]
        precs = [n for n in (d1.working_precision(), d2.working_precision()) if n != Infinity]
        N = min(precs, default=PREC) - 1
        if N < 1:  # nothing to compare modulo p^N (pinned with the precisions)
            count("boundary identity without a digit")
            return
        diff = d1.capped(N) - (x_ord * d2).capped(N)
        self.assertTrue(diff.is_zero(), (where, N, diff.value()))
        count("boundary identity")

    def run_group(self, lab, p, old, new, level=None, inert=True):
        K = field(p, 0)
        C = Chains(lab, p, old, new, K)
        r = C.r
        data = []
        for t in range(2):
            ws = words(new, r)
            data.append([(w, C.divisor()) for w in ws[:2]])  # zero weight
            data.append([(ws[k], C.divisor()) for k in range(2, len(ws) - 1)])  # relators: relation terms
            data.append([(ws[-1], C.divisor(degree=0))])
        ng = len(new.gens())
        for k in range(3):  # positive words with several syllables (the old factor_into_generators works on them)
            w = [i for i in r.sample(range(1, ng + 1), min(3, ng)) for _ in range(r.randint(1, 3))]
            cn, co = C.chain([(w, C.divisor()), ([ng] * (k + 1) + [1, 1], C.divisor())])
            self.factor(cn, co, (lab, "positive", w))
        data.append([([i], C.divisor()) for i in range(1, min(ng, 6) + 1)])
        for i in range(1, ng + 1):
            data.append([([i], C.divisor())])
        for k, d in enumerate(data):
            cn, co = C.chain(d)
            where = (lab, k, [w for w, _ in d])
            self.same_chain(cn, co, where)
            self.zde(cn, co, where, lab)
            self.operations(cn, co, where)
        for k in range(0, len(data) - 1, 3):
            a, ao = C.chain(data[k])
            b, bo = C.chain(data[k + 1])
            self.same_chain(a + b, ao + bo, (lab, "add", k))
            self.same_chain(a - b, ao - bo, (lab, "sub", k))
            self.same_chain(a - a, ao - ao, (lab, "self", k))
            self.assertEqual(a == b, ao == bo, (lab, k))
            self.assertTrue(a == a)
            self.same_chain(a.mult_by(-3), ao.mult_by(-3), (lab, "mult", k))
            self.same_chain(2 * a, 2 * ao, (lab, "rmul", k))
            self.same_chain(-a, ao.mult_by(-1), (lab, "neg", k))
            count("chain arithmetic")
        if level is not None and inert:
            D, go, gn, tau = embedding(lab, level, old, new, split=False)
            L = tau.parent()
            HN, HO = OneChains(new, Divisors(L)), OldOneChains(old, OldDivisors(L))
            conj = tau.trace() - tau
            for name, pairs in (("tau", [(1, tau)]), ("tau - conj", [(1, tau), (-1, conj)])):
                cn, co = HN({gn: Divisors(L)(pairs)}), HO({go: OldDivisors(L)(pairs)})
                self.assertTrue(cn.is_cycle() == co.is_cycle(), (lab, D, name))
                self.zde(cn, co, (lab, D, name), lab)
                self.operations(cn, co, (lab, D, name))
                count("embed_order chains")
        # find_bounding_cycle
        for w in [commutator(1, 2), commutator(2, len(new.gens()), 2, 1), [1], [-2], [len(new.gens())] * 2 + [1]]:
            for npow in (1, 2, 3):
                gn, go = new(w), old(w)
                try:
                    want = old.find_bounding_cycle(go, npow)
                except ValueError:
                    with self.assertRaises(ValueError):
                        find_bounding_cycle(new, gn, npow)
                    count("find_bounding_cycle infinite order (both raise)")
                    continue
                got = find_bounding_cycle(new, gn, npow)
                self.assertEqual([(int(i), list(a), b) for i, a, b in got], [(int(i), list(a), b) for i, a, b in want], (lab, w, npow))
                count("find_bounding_cycle")

    def factor(self, cn, co, where):
        """``factor_into_generators`` = old. The old method ends each positive syllable with ``assert oldv == newv``,
        which its precision-dependent keys also fail for two precisions of one divisor; then the oracle is
        :func:`old_factor` (the same steps with the old classes). With a negative syllable both raise."""
        positive = all(a > 0 for g, _ in cn for a in g.word_rep)
        try:
            fo = co.factor_into_generators(PREC)
        except AssertionError:
            if not positive:
                with self.assertRaises(AssertionError):
                    cn.factor_into_generators(PREC)
                count("factor_into_generators (both raise)")
                return
            fo = old_factor(co)
            count("factor_into_generators: old AssertionError from precision")
        fn = cn.factor_into_generators(PREC)
        self.same_chain(fn, fo, (where, "factor"))
        # independent: the boundary is unchanged (modulo p^N)
        d1, d2 = fn.is_cycle(return_residue=True)[1], cn.is_cycle(return_residue=True)[1]
        N = min([n for n in (d1.working_precision(), d2.working_precision()) if n != Infinity], default=PREC) - 4
        self.assertTrue((d1.capped(N) - d2.capped(N)).is_zero(), (where, N))
        count("factor_into_generators")

    def operations(self, cn, co, where):
        self.factor(cn, co, where)
        yes, res = cn.is_cycle(return_residue=True)
        oyes, ores = co.is_cycle(return_residue=True)
        self.assertEqual((yes, cn.is_cycle()), (oyes, oyes), where)
        same_divisor(self, res, ores, (where, "residue"))
        count("is_cycle")
        self.assertEqual(cn.is_zero(), co.is_zero())
        self.assertEqual(cn.size_of_support(), co.size_of_support())
        self.assertEqual([(a, b, c) for a, b, c in cn.short_rep()], [(a, b, c) for a, b, c in co.short_rep()], where)
        self.assertEqual(cn.is_degree_zero_valued(), co.is_degree_zero_valued())


def flat(chain):
    return [(g.quaternion_rep, list(g.word_rep), [(str(P), str(pt_prec(P)), int(n)) for P, n in v]) for g, v in chain]


class TestSarith(Base):
    def run_level(self, level):
        (lab, p, old, new), (lab2, _, old2, new2) = level_pair(level)
        self.run_group(lab, p, old, new, level=level, inert=True)
        self.run_group(lab2, p, old2, new2)
        self.check_no_raise()

    def test_3_10_1_p3(self):
        self.run_level((3, 10, 1))

    def test_3_10_7_p3(self):
        self.run_level((3, 10, 7))

    def test_3_14_5_p3(self):
        self.run_level((3, 14, 5))

    def test_5_14_3_p5(self):
        self.run_level((5, 14, 3))

    def test_5_6_1_p5(self):
        self.run_level((5, 6, 1))

    def test_5_6_7_p5(self):
        self.run_level((5, 6, 7))

    def test_7_6_5_p7(self):
        self.run_level((7, 6, 5))


class TestD1(Base):
    def run_prime(self, p):
        for lab, q, old, new in d1_pair(p):
            self.run_group(lab, q, old, new)
        self.check_no_raise()

    def test_p3(self):
        self.run_prime(3)

    def test_p5(self):
        self.run_prime(5)

    def test_p7(self):
        self.run_prime(7)


class TestLongWord(unittest.TestCase):
    """The long word of 3_14_5 where capping at every step kept no digit (and once raised): with capping only at the
    edges the values are the old ones, with at least 13 digits."""

    def test_long_word_3_14_5(self):
        lab, p, old, new = level_pair((3, 14, 5))[0]
        C = Chains(lab, p, old, new, field(p, 0))
        ws = words(new, C.r)
        first = [(w, C.divisor()) for w in ws[:2]]
        data = [(ws[k], C.divisor()) for k in range(2, len(ws) - 1)]
        self.assertTrue(first and len(data) == 2)
        cn, co = C.chain(data)
        want, ox = quiet(co.zero_degree_equivalent, allow_multiple=True)
        got, x = cn.zero_degree_equivalent(allow_multiple=True)
        self.assertEqual((x, flat(got)), (ox, flat(want)))
        self.assertGreaterEqual(min(min_prec(v) for _, v in got), 13)


class TestMixedPrecisionChains(unittest.TestCase):
    """Chain sums, ``is_cycle``, ``factor_into_generators`` and ``zero_degree_equivalent`` with points of different
    precisions = old: nothing is capped inside."""

    def run_level(self, level):
        lab, p, old, new = level_pair(level)[0]
        K = field(p, 0)
        C = Chains(lab, p, old, new, K)
        r = C.r
        base = [rand_points(K, r) for _ in range(3)]

        def divisor():
            return [(r.choice([-2, -1, 1, 2]), (r.choice(base) + r.randint(0, 1) * K(p) ** 7).add_bigoh(r.randint(8, 19))) for _ in range(r.randint(1, 3))]

        ng = len(new.gens())
        differ = 0
        for t in range(8):
            ws = [[r.randint(1, ng) for _ in range(3)], [1], [ng, ng]]
            a, ao = C.chain([(w, divisor()) for w in ws[:2]])
            b, bo = C.chain([(w, divisor()) for w in ws[1:]] + [(ws[0], divisor())])
            for x, y in ((a + b, ao + bo), (a - b, ao - bo), (a - a, ao - ao)):
                self.assertEqual(flat(x), flat(y), (level, t))
            s, so = (a + b).is_cycle(return_residue=True)[1], (ao + bo).is_cycle(return_residue=True)[1]
            self.assertEqual(flat_divisor(s), flat_divisor(so), (level, t))
            differ += len({pt_prec(P) for P, _ in s}) > 1
            try:
                fo = ao.factor_into_generators(PREC)
            except AssertionError:
                fo = old_factor(ao)
            self.assertEqual(flat(a.factor_into_generators(PREC)), flat(fo), (level, t))
            count("mixed precision chains")
        self.assertGreater(differ, 0)

    def test_3_10_1_p3(self):
        self.run_level((3, 10, 1))

    def test_5_6_1_p5(self):
        self.run_level((5, 6, 1))


def act_int(g, v):
    return v.act(g.quaternion_rep.change_ring(v.parent().base()))


class TestChainBehaviour(unittest.TestCase):
    def setUp(self):
        self.lab, self.p, self.old, self.new = level_pair((5, 6, 1))[0]
        self.K = field(5, 1)
        self.D = Divisors(self.K)
        self.H = OneChains(self.new, self.D)

    def test_zero_values_kept_as_old(self):
        g, h = self.new.gen(0), self.new.gen(1)
        z = self.D(0)
        a = self.H({g: z})
        b = self.H({h: self.D(self.K(1))})
        self.assertFalse(a.is_zero())
        self.assertFalse(a == self.H(0))
        self.assertEqual((a + b).size_of_support(), 2)
        self.assertEqual((b + b.mult_by(-1)).size_of_support(), 0)
        self.assertEqual((b - b).size_of_support(), 0)
        self.assertEqual(b.mult_by(0).size_of_support(), 0)

    def test_construction(self):
        g = self.new.gen(0)
        v = self.D(self.K(1))
        self.assertEqual(flat(self.H([(g, v)])), flat(self.H({g: v})))
        self.assertEqual(flat(self.H((g, v))), flat(self.H({g: v})))
        self.assertEqual(flat(self.H([(g, self.D(self.K(2))), (g, v)])), flat(self.H({g: v})))
        self.assertEqual(flat(self.H(self.H({g: v}))), flat(self.H({g: v})))
        self.assertEqual(self.H(0).size_of_support(), 0)
        with self.assertRaises(TypeError):
            self.H(g)
        # an element of another group object is rebuilt on this one
        other = level_pair((5, 6, 1))[0][2].gen(0)
        self.assertIs(list(self.H({other: v}))[0][0].parent(), self.new)

    def test_caller_data_not_mutated(self):
        g = self.new.gen(0)
        v = self.D(self.K(1))
        data = {g: v}
        c = self.H(data)
        key = list(v._data)[0]
        c._data[g][key] = c._data[g][key]
        self.assertIsNot(c._data[g], v)
        out = list(c)[0][1]
        self.assertIsNot(out, c._data[g])
        d = c + self.H({g: v})
        self.assertEqual((list(data), v.degree(), c._data[g].degree(), d._data[g].degree()), ([g], 1, 1, 2))

    def test_equality_types(self):
        v = self.D(self.K(1))
        a = self.H({self.new.gen(0): v})
        other = OneChains(self.new, Divisors(self.K))
        with self.assertRaises(TypeError):
            a == other({self.new.gen(0): v})
        with self.assertRaises(TypeError):
            hash(a)
        self.assertTrue(a == OneChains(self.new, self.D)({self.new.gen(0): v}))

    def test_equality_at_the_common_precision(self):
        g = self.new.gen(0)
        q = self.K(7)
        a = self.H({g: self.D(q.add_bigoh(5))})
        b = self.H({g: self.D(q.add_bigoh(12))})
        self.assertTrue(a == b and b == a)
        self.assertEqual((a - b).size_of_support(), 1)  # the difference itself is raw, as old
        self.assertFalse(a == self.H({g: self.D(q.add_bigoh(12) + 5)}))

    def test_degree_map_needed(self):
        V = ActionModule(self.D, act_int)
        c = OneChains(self.new, V)({self.new.gen(0): self.D(self.K(1))})
        with self.assertRaises(NotImplementedError):
            c.zero_degree_equivalent()
        with self.assertRaises(NotImplementedError):
            c.is_degree_zero_valued()

    def test_not_degree_zero_raises(self):
        w = commutator(1, 2)  # zero weight
        c = self.H({self.new(w): self.D([(1, self.K(1)), (-1, self.K(2))])})
        with self.assertWarns(UserWarning):
            with self.assertRaises(InconsistentElementError):
                quiet(c.zero_degree_equivalent, degree_map=lambda v: 1, allow_multiple=True)

    def test_general_module_factor(self):
        """A matrix module (``V.act``) = old chains on a module with a registered action."""
        lab, p, old, new = level_pair((5, 6, 1))[0]
        for name, V_old, V_new in exact_modules(lab, old, new):
            r = rng(seed_of(name))
            n = V_new.rank()
            HN, HO = OneChains(new, V_new), OldOneChains(old, V_old)
            for k in range(8):
                ng = len(new.gens())
                w = [r.randint(1, ng) for _ in range(5)] + [1, 1]
                if k % 4 == 3:
                    w = words(new, r)[0] + [-1, -1, 2]
                vals = [r.randint(-5, 5) for _ in range(n)]
                cn = HN({new(w): vals, new([2]): vals[::-1]})
                co = HO({old(w): V_old(vals), old([2]): V_old(vals[::-1])})
                try:
                    fo = co.factor_into_generators(20)
                except AssertionError:
                    with self.assertRaises(AssertionError):
                        cn.factor_into_generators()
                    count("factor_into_generators (both raise) " + name)
                else:
                    fn = cn.factor_into_generators()
                    self.assertEqual([(g.quaternion_rep, tuple(v)) for g, v in fn], [(g.quaternion_rep, tuple(v)) for g, v in fo], (name, w))
                    self.assertEqual(tuple(fn.is_cycle(return_residue=True)[1]), tuple(cn.is_cycle(return_residue=True)[1]))
                    count("factor_into_generators " + name)
                yes, res = cn.is_cycle(return_residue=True)
                with self.assertRaises(TypeError):  # old defect: ``V([])`` for a free module
                    co.is_cycle()
                ores = sum((g**-1 * v - v for g, v in co), V_old(0))
                self.assertEqual((yes, tuple(res)), (ores == 0, tuple(ores)))

    def test_pickle(self):
        g = self.new.gen(0)
        c = self.H({g: self.D(self.K(1).add_bigoh(9)), self.new.gen(1): self.D(self.K(2))})
        c2 = pickle.loads(pickle.dumps(c))
        self.assertIsNone(c2._dict)  # the dict is rebuilt on first use
        self.assertEqual(flat(c2), flat(c))
        self.assertEqual(flat(pickle.loads(pickle.dumps(c2))), flat(c))
        self.H.abelianization()
        self.assertIsNone(pickle.loads(pickle.dumps(self.H))._abelianization)
        self.assertIs(self.H.abelianization(), self.H.abelianization())
        data = pickle.dumps((c, flat(c)))
        code = "import sys, pickle, sage.all\nfrom darmonpoints.tests.coh.test_chains import flat\n" "c, want = pickle.loads(sys.stdin.buffer.read())\n" "assert flat(c) == want\nc2 = c + c\nassert c2.size_of_support() == 2\nx = c.parent()(c)\nassert x == c\nprint('ok')\n"
        out = subprocess.run([sys.executable, "-c", code], input=data, capture_output=True, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertEqual(out.stdout.split()[-1], b"ok")
        count("pickle chain (fresh process)")


if __name__ == "__main__":
    unittest.main()
