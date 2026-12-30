"""Test 6 (divisors): every ``Divisor`` operation on random divisors = old, with the working-precision rule.

Inside computations (construction, maps, raw sums, pairing) the oracle is the OLD class on the same inputs. At the
edges (``==``, ``+``, ``-``) it is the OLD class applied to inputs capped by hand (``add_bigoh``)."""
import pickle
import unittest
from contextlib import contextmanager

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Integer, Matrix, Qp, Qq, Zp

from darmonpoints import divisors as old_module
from darmonpoints.coh.divisors import Divisors, _Accumulator
from darmonpoints.core.errors import PrecisionError
from darmonpoints.divisors import Divisors as OldDivisors

from ._helpers import count, dump_counts, rng, seed_of


def tearDownModule():
    dump_counts("test_divisors")


def fields(p):
    """Unramified of degree 2 and Q_p, and a ramified field."""
    x = QQ["x"].gen()
    F = Qp(p, 24)
    return [Qq(ZZ(p) ** 2, 20, names="d%d" % p), F, F.extension(x**2 - p, names="r%d" % p)]


def pt_prec(P):
    return P.precision_absolute() if hasattr(P, "precision_absolute") else Infinity


def inexact(P):
    return P is not Infinity and pt_prec(P) != Infinity


def cap(pairs, N=None):
    """Capped by hand: the oracle input."""
    if N is None:
        N = min([pt_prec(P) for n, P in pairs if n != 0 and inexact(P)], default=Infinity)
    return [(n, P.add_bigoh(N) if inexact(P) and pt_prec(P) > N else P) for n, P in pairs], N


def point(K, r, prec=None):
    """A random point, known to ``prec`` digits (full precision if ``None``)."""
    p = K.prime()
    pi = K.uniformizer()
    kind = r.randint(0, 9)
    a = K.gen() if K.absolute_degree() > 1 else K(1)
    if kind == 0:
        x = K(r.randint(0, p - 1))  # reduces into F_p
        x = x + pi * r.randint(0, 3)
    elif kind == 1:
        x = (K(1) + r.randint(0, 3) * a) / pi
    elif kind == 2:
        x = pi ** r.randint(3, 6) * (1 + a)
    else:
        x = K(r.randint(0, p**4)) + a * r.randint(1, p**3) + a * pi ** r.randint(0, 2)
    if prec is not None:
        x = x.add_bigoh(prec)
    return x


def pairs(K, r, uniform=None, special=True):
    out = []
    pool = []
    for _ in range(r.randint(0, 5)):
        n = r.choice([-2, -1, 1, 2, 3, 0])
        if special and r.random() < 0.15:
            P = r.choice([Infinity, K(0), K(0).add_bigoh(r.randint(1, 8))])
        elif pool and r.random() < 0.35:
            P = r.choice(pool)  # the same point again, possibly less precise (merge / cancel)
            if uniform is None and inexact(P) and r.random() < 0.7:
                P = P.add_bigoh(r.randint(4, 15))
            if r.random() < 0.6:
                n = -r.choice([1, 2])
        else:
            P = point(K, r, uniform if uniform is not None else r.choice([None, 6, 11, 17]))
        if uniform is not None and inexact(P) and pt_prec(P) > uniform:
            P = P.add_bigoh(uniform)
        pool.append(P)
        out.append((n, P))
    return out


def flat(D):
    return [(str(P), str(pt_prec(P)), int(n)) for P, n in D]


def value(x):
    return (str(x), str(pt_prec(x)))


def matrices(K, r):
    p = K.prime()
    F = Qp(p, 20)
    out = [Matrix(F, 2, [0, -1, p, 0]), Matrix(F, 2, [1, 1, 0, 1]), Matrix(F, 2, [p, r.randint(0, p), 0, 1]), Matrix(F, 2, [1, 0, 1, 1]), Matrix(F, 2, [r.randint(1, 9), 3, p, 1 + p * r.randint(1, 4)])]
    out.append(Matrix(F, 2, [1, 0, F(0).add_bigoh(6), 1]))  # an inexact zero lower left entry
    out.append(Matrix(ZZ, 2, [2, 1, 1, 1]))
    return out


@contextmanager
def old_keys(K):
    """On Q_p the old key is Python's ``hash``, which ignores the precision and merges DIFFERENT points (the old
    ``1 + O(5)`` and ``O(5)`` have equal hashes, see ``test_old_hash_merges_on_qp``). The oracle gets a key by the
    printed value there; on the extensions the old key is used unchanged."""
    if K.absolute_degree() > 1:
        yield
        return
    saved = old_module._hash
    old_module._hash = lambda x: ("str", str(x)) if hasattr(x, "precision_absolute") else saved(x)
    try:
        yield
    finally:
        old_module._hash = saved


def undecided(g, P):
    """Whether the denominator of the action of ``g`` on ``P`` is an inexact zero."""
    _, _, c, d = g.list()
    den = c if P is Infinity else c * P + d
    return inexact(den) and den.is_zero()


def bound(points):
    """The minimum absolute precision of the inexact points."""
    return min([pt_prec(P) for P in points if inexact(P)], default=Infinity)


class Base(unittest.TestCase):
    def check(self, new, old, where):
        """new (class under test) = old, in order, value and precision; the working precision claims no more."""
        self.assertEqual(flat(new), flat(old), where)
        self.assertLessEqual(new.working_precision(), bound(P for P, _ in new), where)

    def run_prime(self, p, trials=60):
        for K in fields(p):
            with old_keys(K):
                self.run_field(p, K, trials)

    def run_field(self, p, K, trials):
            r = rng(seed_of("div p=%d n=%d e=%d" % (p, K.absolute_degree(), K.absolute_e())))
            Div, Old = Divisors(K), OldDivisors(K)
            unram = K.absolute_e() == 1 and K.absolute_degree() == 2
            for t in range(trials):
                l1, l2 = pairs(K, r), pairs(K, r)
                c1, N1 = cap(l1)
                c2, N2 = cap(l2)
                D1, D2 = Div(l1), Div(l2)
                O1, O2 = Old(l1), Old(l2)
                where = (p, K.absolute_degree(), K.absolute_e(), t, l1, l2)
                self.check(D1, O1, where)
                self.assertEqual(D1.working_precision(), N1, where)
                count("construct p=%d" % p)
                self.assertEqual((D1.degree(), D1.size(), D1.is_empty(), D1.value()), (O1.degree(), O1.size(), O1.is_zero(), O1.value()), where)
                self.assertEqual(D1.is_zero(), Old(c1).is_zero(), where)
                if not D1.is_empty():
                    self.assertEqual(D1.gcd(), O1.gcd(), where)
                self.assertEqual(sorted(map(value, D1.support())), sorted(map(value, O1.support())), where)
                # raw sums: old, at every point's own precision
                self.check(D1.raw_add(D2), O1 + O2, where)
                self.check(D1.raw_add(D2, -1), O1 - O2, where)
                self.assertEqual(D1.raw_add(D2).working_precision(), min(N1, N2), where)
                acc = _Accumulator(D1)
                acc.add(1, D2)
                acc.add(-1, D1)
                self.check(acc.divisor(), (O1 + O2) - O1, where)
                # user sums and comparisons: both operands capped to the common precision
                M = min(N1, N2)
                A = Old(cap(old_list(O1), M)[0])
                B = Old(cap(old_list(O2), M)[0])
                self.check(D1 + D2, A + B, where)
                self.check(D1 - D2, A - B, where)
                self.check(D1 - D1, A - A, where)
                self.check(-D1, -O1, where)
                self.check(3 * D1, O1.scale_by(3), where)
                self.check(D1 * 0, O1.scale_by(0), where)
                self.check(D1.scale_by(-2), O1.scale_by(-2), where)
                self.assertEqual(D1 == D2, A == B, where)
                self.assertEqual(D1 != D2, not (A == B), where)
                self.assertEqual(D1.intersects(D2), A.intersects(B), where)
                if D1 == D2:
                    self.assertEqual(hash(D1), hash(D2), where)
                count("binary ops p=%d" % p)
                self.check(D1.restrict(lambda P: P is Infinity or P.valuation() >= 0), O1.restrict(lambda P: P is Infinity or P.valuation() >= 0), where)
                all_points = [P for n, P in l1 if n != 0 and inexact(P)]
                if D1.size() and all(P is not Infinity for P, _ in D1):
                    f = lambda P: P + 1
                    want = O1.apply_map(f)
                    got = D1.apply_map(f)
                    self.check(got, want, where)
                    self.assertEqual(got.working_precision(), bound([P for P, _ in want] + [f(P) for P in all_points]), where)
                    count("apply_map p=%d" % p)
                for g in matrices(K, r):
                    if any(undecided(g, P) for P in all_points + [P for P, _ in O1]):
                        with self.assertRaises(PrecisionError):
                            D1.act(g)
                        count("act undecided pole p=%d" % p)
                        continue
                    act1 = lambda P: list(Old([(1, P)]).left_act_by_matrix(g))[0][0]
                    want = O1.left_act_by_matrix(g)
                    got = D1.act(g)
                    self.check(got, want, (where, g))
                    if all_points:
                        # the discs of the points that cancelled are mapped too: their images bound the precision
                        N = bound([act1(P) for P, _ in O1] + [act1(P) for P in all_points])
                        self.assertEqual(got.working_precision(), N, (where, g))
                    count("act p=%d" % p)
                # degree zero: differences and pairing
                z1 = D1.raw_add(D1.degree() * Div([(1, K(2))]), -1) if D1.degree() else D1
                if z1.degree() == 0:
                    Z = O_of(Old, z1)
                    self.assertEqual([(value(a), value(b)) for a, b in z1.as_list_of_differences()], [(value(a), value(b)) for a, b in Z.as_list_of_differences()], where)
                    count("as_list_of_differences p=%d" % p)
                l3 = pairs(K, r, special=False)
                D3 = Div(l3)
                D3 = D3 - D3.degree() * Div([(1, K(3) + K.uniformizer() ** 2)])
                base = Div([(n, P) for P, n in D1 if P is not Infinity])
                X, Y = O_of(Old, base), O_of(Old, D3)
                for mult in (True, False):
                    try:
                        want = value(X.pair_with(Y, multiplicative=mult))
                    except (ValueError, ZeroDivisionError, ArithmeticError) as e:
                        with self.assertRaises(type(e)):
                            base.pair_with(D3, multiplicative=mult)
                        continue
                    self.assertEqual(value(base.pair_with(D3, multiplicative=mult)), want, where)
                    count("pair_with p=%d" % p)


class TestRandom(Base):
    def test_p2(self):
        self.run_prime(2)

    def test_p3(self):
        self.run_prime(3)

    def test_p5(self):
        self.run_prime(5)

    def test_p7(self):
        self.run_prime(7)

    def test_old_hash_merges_on_qp(self):
        K = Qp(5, 20)
        lst = [(1, K(1).add_bigoh(1)), (1, K(0).add_bigoh(1))]
        self.assertEqual(len(OldDivisors(K)(lst).support()), 1)  # old defect
        self.assertEqual(len(Divisors(K)(lst).support()), 2)


class TestLifts(unittest.TestCase):
    """Soundness: lift every inexact input point to many more precise completions; whatever is computed with the
    inexact points agrees, to the precision it claims, with what is computed with every lift."""

    def run_prime(self, p):
        for K in [Qq(ZZ(p) ** 2, 40, names="l%d" % p), Qp(p, 40)]:
            Div = Divisors(K)
            r = rng(seed_of("lift p=%d n=%d" % (p, K.absolute_degree())))
            a = K.gen() if K.absolute_degree() > 1 else K(1)
            F = Qp(p, 40)
            for t in range(40):
                def pts():
                    base = [K(r.randint(0, p**5)) + a * r.randint(1, p**5) for _ in range(2)]
                    out = []
                    for _ in range(r.randint(1, 4)):
                        x = r.choice(base) + r.randint(0, 2) * K(p) ** r.randint(3, 9)
                        out.append((r.choice([-1, 1, 2]), x.add_bigoh(r.randint(4, 16))))
                    return out

                l1, l2 = pts(), pts()
                zero = [(1, l2[0][1]), (-1, (K(1) + a * p).add_bigoh(12))]
                g = Matrix(F, 2, [r.randint(1, 9), r.randint(0, 9), p * r.randint(0, 3), 1])
                # merged points are identified by the rule, and the evaluation of a merged divisor claims more than
                # the unmerged one (pinned in ``test_merged_points_claim_precision``): pair only unmerged divisors
                unmerged = len(Div(l1).support()) == len(l1) and len(Div(zero).support()) == 2
                if g.determinant() == 0:
                    continue
                D1, D2, Z = Div(l1), Div(l2), Div(zero)
                got = [D1 + D2, D1 - D2, D1.act(g), (D1 + D2).act(g) - D2.act(g), D1.raw_add(D2).act(g).raw_add(D2.act(g), -1)]
                pair = D1.pair_with(Z, multiplicative=True) if unmerged and all(P - Q != 0 for P, _ in D1 for Q, _ in Z) else None
                for s_ in range(4):
                    def lift(l):
                        return [(n, K(P.lift_to_precision(36)) + K(p) ** P.precision_absolute() * (r.randint(0, p**4) + a * r.randint(0, p**4))) for n, P in l]

                    m1, m2 = lift(l1), lift(l2)
                    mz = [(1, m2[0][1]), (-1, lift(zero[1:])[0][1])]
                    E1, E2 = Div(m1), Div(m2)
                    want = [E1 + E2, E1 - E2, E1.act(g), (E1 + E2).act(g) - E2.act(g), E1.raw_add(E2).act(g).raw_add(E2.act(g), -1)]
                    for i, (x, y) in enumerate(zip(got, want)):
                        N = x.working_precision()
                        if N == Infinity or N < 1 or any(P is Infinity for P, _ in x):
                            continue
                        self.assertEqual(x.capped(N)._data, y.capped(N)._data, (p, K, t, i, l1, l2, x.value(), y.value()))
                        count("lift divisor p=%d" % p)
                    if pair is not None:
                        v = E1.pair_with(Div(mz), multiplicative=True)
                        self.assertGreaterEqual((v - pair).valuation(), pair.precision_absolute(), (p, t, l1, zero, pair, v))
                        count("lift pair_with p=%d" % p)

    def test_p2(self):
        self.run_prime(2)

    def test_p3(self):
        self.run_prime(3)

    def test_p5(self):
        self.run_prime(5)

    def test_p7(self):
        self.run_prime(7)


class TestCancelled(unittest.TestCase):
    """The discs of cancelled points under maps (they bound the precision of what is computed later), the undecided
    pole and capping on ramified fields."""

    def test_expanding_map_after_cancellation(self):
        K = Qp(5, 20)
        Div = Divisors(K)
        P, Q = K(7).add_bigoh(3), (K(7) + K(5) ** 3).add_bigoh(10)
        g = Matrix(K, 2, [1, 0, 0, 5])  # z -> z/5
        D = Div([(1, P), (-1, Q)])
        acc = _Accumulator(Div(P))
        acc.add(-1, Div(Q))
        for name, E in [("construct", D), ("sub", Div(P) - Div(Q)), ("accumulator", acc.divisor()), ("scaled", -3 * D),
                        ("copy", pickle.loads(pickle.dumps(D))), ("call", Div(D)), ("capped", (Div(P) - Div(P)).capped(3))]:
            F = E.act(g)
            self.assertEqual((F.is_zero(), F.working_precision()), (True, 2), name)
            G = F + Div(K(1))
            truth = Div([(1, K(7) / 5), (-1, (K(7) + K(5) ** 3) / 5), (1, K(1))])
            self.assertEqual((G.working_precision(), G), (2, truth.capped(2)), name)
        E = D + Div(K(1).add_bigoh(3))
        self.assertEqual(E.apply_map(lambda z: z / 5).working_precision(), 2)
        self.assertEqual(E.capped(1).act(g).working_precision(), 0)

    def test_cancelled_discs_are_carried(self):
        """By copies, by ``+ 0`` and from the right operand of a sum."""
        import copy

        K = Qp(5, 20)
        Div = Divisors(K)
        P = K(7).add_bigoh(3)
        g = Matrix(K, 2, [1, 0, 0, 5])  # z -> z/5
        Z = Div(P).raw_add(Div(P), -1)
        self.assertTrue(Z.is_empty())
        for name, E in [("copy", copy.copy(Z)), ("deepcopy", copy.deepcopy(Z)), ("add 0", Z + 0), ("sub 0", Z - 0), ("call", Div(Z)),
                        ("right of +", Div(Infinity) + Z), ("right of -", Div(Infinity) - Z), ("right of raw_add", Div(Infinity).raw_add(Z)),
                        ("right of raw_add, precise", Div(K(1)).raw_add(Z))]:
            self.assertEqual(E.act(g).working_precision(), 2, name)
        self.assertEqual(Div(Infinity).raw_add(Z).apply_map(lambda z: z if z is Infinity else z / 5).working_precision(), 2)
        self.assertEqual((-3 * Z).act(g).working_precision(), 2, "scaled")
        self.assertEqual(Div(Infinity).raw_add(Z).scale_by(2).act(g).working_precision(), 2, "scaled with a point")
        self.assertEqual(Z.capped(2).act(g).working_precision(), 1, "capped")
        self.assertEqual(Div(Infinity).raw_add(Z).capped(2).act(g).working_precision(), 1, "capped with a point")

    def test_precision_is_not_forgotten(self):
        K = Qp(5, 20)
        Div = Divisors(K)
        x = K(7).add_bigoh(3)
        one = Matrix(ZZ, 2, [1, 0, 0, 1])
        Z = Div(x) - Div(x)
        for other in (Div(0), Div(Infinity), Div(K(0)), Div(K(3))):
            D = Z + other
            self.assertEqual(D.working_precision(), 3)
            self.assertEqual(D.act(one).working_precision(), 3, other.value())
            self.assertEqual(D.restrict(lambda P: True).working_precision(), 3, other.value())
            self.assertEqual(D.restrict(lambda P: False).working_precision(), 3, other.value())
            self.assertEqual((D.act(one) + Div(K(9))).working_precision(), 3, other.value())
        # a point that comes back is no longer kept apart
        back = Z + Div(x)
        self.assertEqual(back._ghosts, {})
        acc = _Accumulator(Z)
        acc.add(1, Div(x))
        self.assertEqual(acc.divisor()._ghosts, {})
        # cancellation after the two points were capped to a third one
        D = Div(K(7).add_bigoh(9)) + (Div(K(11).add_bigoh(2)) - Div(K(7).add_bigoh(9)))
        self.assertEqual(D.working_precision(), 2)
        self.assertEqual(D.act(Matrix(K, 2, [1, 0, 0, 25])).working_precision(), 0)

    def test_undecided_pole(self):
        for K in [Qp(5, 20), Qq(ZZ(25), 20, names="j")]:
            Div = Divisors(K)
            x = K(7).add_bigoh(3)
            g = Matrix(ZZ, 2, [1, 0, 1, -7])
            for D in (Div(x), Div(x) - Div(x)):  # also the disc of a cancelled point
                with self.assertRaises(PrecisionError):
                    D.act(g)
            z = K(0).add_bigoh(3)
            with self.assertRaises(PrecisionError):
                Div(z).act(Matrix(ZZ, 2, [0, 1, 1, 0]))
            with self.assertRaises(PrecisionError):
                Div(Infinity).act(Matrix(K, 2, [1, 0, K(0).add_bigoh(6), 1]))
            # an exact zero denominator is still infinity
            self.assertEqual(Div(K(0)).act(Matrix(ZZ, 2, [0, 1, 1, 0])).support(), [Infinity])
            self.assertEqual(Div(Infinity).act(Matrix(ZZ, 2, [1, 1, 0, 1])).support(), [Infinity])

    def test_cap_ramified_negative_precision(self):
        x = QQ["x"].gen()
        for p in (2, 3, 5):
            K = Qp(p, 30).extension(x**2 - p, names="s%d" % p)
            Div = Divisors(K)
            pi = K.uniformizer()
            z, far = K(0).add_bigoh(0), (1 / pi**3).add_bigoh(-2)
            D = Div([(1, z), (1, far)])
            self.assertEqual((D.working_precision(), D.degree(), [pt_prec(P) for P in D.support()]), (-2, 2, [0, -2]))
            self.assertEqual([pt_prec(P) for P in D.capped().support()], [-2, -2])
            E = Div(z).capped(-2)
            self.assertEqual((E.working_precision(), E.support()[0].is_zero()), (-2, True))
            self.assertEqual((Div(z) + Div(far)).working_precision(), -2)
            F = Div(far)
            key = list(F._data)[0]
            F[key] = (1 / pi**3).add_bigoh(0)
            self.assertEqual(pt_prec(F[key]), -2)

    def lifts(self, p):
        x = QQ["x"].gen()
        F = Qp(p, 60)
        for name, L in (("unramified", Qq(ZZ(p) ** 2, 60, names="m%d" % p)), ("Qp", F), ("ramified", F.extension(x**2 - p, names="t%d" % p))):
            Div = Divisors(L)
            r = rng(seed_of("cancelled lifts p=%d %s" % (p, name)))
            a = L.gen() if L.absolute_degree() > 1 else L(1)
            pi = L.uniformizer()
            done = 0
            for t in range(60):
                def pt():
                    y = r.choice([L(0), L(1), a, 1 / pi, L(3), pi**4]) + r.randint(0, 3) * pi ** r.randint(0, 8) * (1 + r.randint(0, 2) * a)
                    return y.add_bigoh(r.randint(1, 14))

                l1 = [(r.choice([-2, -1, 1, 1]), pt()) for _ in range(r.randint(1, 4))]
                # partners of the first points: the same disc at a lower precision, so that they cancel
                l2 = [(-n, P.add_bigoh(r.randint(1, 14))) for n, P in l1 if r.random() < 0.7] + [(r.choice([-1, 1]), pt())]
                gs = [[1, 0, 0, p], [p, r.randint(0, 3), 0, 1], [1, 0, r.randint(0, 3), p], [r.randint(-4, 4) for _ in range(4)]]
                gs = [Matrix(ZZ, 2, h) for h in gs if h[0] * h[3] != h[1] * h[2]]
                r.shuffle(gs)

                def run(a1, a2):
                    D1, D2 = Div(a1), Div(a2)
                    C = D1 + D2
                    out = [C, D1.raw_add(D2), D1.raw_add(D2, -1).act(gs[0].change_ring(L))]
                    C = D1.raw_add(D2)
                    for h in gs[:2]:
                        C = C.act(h.change_ring(L))
                        out.append(C)
                    out.append(C - D2.act(gs[0].change_ring(L)))
                    return out

                try:
                    got = run(l1, l2)
                except PrecisionError:
                    continue

                def lift(l):
                    return [(n, L(P.lift_to_precision(50)) + pi ** P.precision_absolute() * (r.randint(0, p**5) + r.randint(0, p**5) * a)) for n, P in l]

                for s_ in range(3):
                    want = run(lift(l1), lift(l2))
                    for i, (y, w) in enumerate(zip(got, want)):
                        N = y.working_precision()
                        if N == Infinity or any(P is Infinity or not inexact(P) for P, _ in y):
                            continue
                        self.assertEqual(y.capped(N)._data, w.capped(N)._data, (p, name, t, i, l1, l2, gs, y.value(), w.value()))
                        done += 1
            self.assertGreater(done, 100, (p, name))
            count("cancelled lifts p=%d" % p, done)

    def test_lifts_p2(self):
        self.lifts(2)

    def test_lifts_p3(self):
        self.lifts(3)

    def test_lifts_p5(self):
        self.lifts(5)

    def test_lifts_p7(self):
        self.lifts(7)


def old_list(D):
    return [(n, P) for P, n in D]


def O_of(Old, D):
    return Old(old_list(D))


class TestRule(Base):
    """The working-precision rule, stated value by value."""

    def rule(self, p):
        for K in [Qp(p, 20), Qq(ZZ(p) ** 2, 20, names="e%d" % p)]:
            Div = Divisors(K)
            a = K(3 if p != 3 else 2)
            lo, hi = a.add_bigoh(5), a.add_bigoh(15)
            b = (a + K(p) ** 7).add_bigoh(15)  # equal to a modulo p^5 only
            D = Div([(1, hi), (1, lo)])
            self.assertEqual((D.working_precision(), D.degree(), len(D.support())), (5, 2, 2))
            self.assertEqual([pt_prec(P) for P in D.support()], [15, 5])
            self.assertEqual([(pt_prec(P), n) for P, n in D.capped()], [(5, 2)])
            E = Div([(1, hi), (-1, b)])
            self.assertEqual((E.working_precision(), len(E.support())), (15, 2))
            F = E + Div(a.add_bigoh(5) + 1)  # caps E: a and b merge and cancel
            self.assertEqual((F.working_precision(), len(F.support()), F.degree()), (5, 1, 1))
            self.assertEqual(Div(hi), Div(lo))
            self.assertEqual(Div(lo), Div(hi))
            self.assertEqual(hash(Div(hi)), hash(Div(lo)))
            self.assertNotEqual(Div(hi), Div(b))
            self.assertEqual(Div(lo), Div(b))  # not transitive across precisions, by the rule
            self.assertEqual((Div(hi) - Div(lo)).degree(), 0)
            self.assertTrue((Div(hi) - Div(lo)).is_zero())
            G = Div(hi) - Div(hi)  # zero modulo p^15 only
            self.assertEqual((G.is_zero(), G.working_precision()), (True, 15))
            self.assertEqual((G + Div(a.add_bigoh(18))).working_precision(), 15)
            L = Div([(1, lo), (-1, lo)])  # zero modulo p^5 only
            self.assertEqual((L.is_zero(), L.working_precision()), (True, 5))
            self.assertEqual((L + Div(hi)).working_precision(), 5)
            self.assertEqual(L.act(Matrix(ZZ, 2, [1, 1, 0, 1])).working_precision(), 5)
            acc = _Accumulator(Div(hi))
            acc.add(-1, Div(lo))
            acc.add(1, Div(b))
            self.assertEqual(acc.divisor().working_precision(), 5)
            self.assertEqual(((Div(hi) - Div(lo)) + Div(b)).working_precision(), 5)
            self.assertEqual((0 * Div(hi)).working_precision(), Infinity)
            self.assertEqual(Div(0).working_precision(), Infinity)
            self.assertEqual((Div(hi) + Div([(1, K(0))])).working_precision(), 15)
            self.assertTrue(Div(hi).intersects(Div(lo)))
            # a point that cancels inside one construction still bounds the precision
            H = Div([(1, lo), (-1, lo), (1, b)])
            self.assertEqual(H.working_precision(), 5)
            # evaluation against each other: both capped
            Q = Div([(1, K(1).add_bigoh(5)), (-1, K(4 if p != 2 else 5).add_bigoh(5))])
            self.assertEqual(value(Div(hi).pair_with(Q, multiplicative=True)), value(Div(lo).pair_with(Q, multiplicative=True)))
            # evaluation against points that agree at the precision of the other divisor: no extra digits claimed
            me = Div(K(1).add_bigoh(5))
            Q = Div([(1, K(0).add_bigoh(15) + p**2), (-1, K(0).add_bigoh(15) + p**2 + K(p) ** 8)])
            got = me.pair_with(Q, multiplicative=True)
            self.assertEqual(value(got), value(OldDivisors(K)([(n, P) for P, n in me]).pair_with(OldDivisors(K)([(n, P) for P, n in Q]), multiplicative=True)))
            self.assertLessEqual(pt_prec(got), 5)
            count("rule p=%d" % p)

    def test_p2(self):
        self.rule(2)

    def test_p3(self):
        self.rule(3)

    def test_p5(self):
        self.rule(5)

    def test_p7(self):
        self.rule(7)

    def test_points_of_different_precision(self):
        """``[q + O(p^5)] - [q + O(p^12)]`` is zero at the edge (its working precision is 5), but keeps both points: the
        evaluation is the old one and claims no more digits than the data give."""
        for p in (2, 3, 5, 7):
            K = Qp(p, 30)
            q = K(1 + p)
            lst = [(1, q.add_bigoh(5)), (-1, q.add_bigoh(12))]
            D = Divisors(K)(lst)
            E = Divisors(K)([(1, K(0).add_bigoh(20)), (-1, K(-1).add_bigoh(20))])
            self.assertEqual((D.is_zero(), D == 0, D.is_empty(), D.working_precision(), len(D.support())), (True, True, False, 5, 2))
            got = D.pair_with(E, multiplicative=True)
            with old_keys(K):
                old = OldDivisors(K)(lst).pair_with(OldDivisors(K)([(n, P) for P, n in E]), multiplicative=True)
            self.assertEqual(value(got), value(old))
            self.assertLessEqual(pt_prec(got), 7)

    def test_p2_last_digit(self):
        K = Qq(ZZ(4), 20, names="f2")
        Div = Divisors(K)
        a = (K.gen() + 1).add_bigoh(10)
        b = a + K(2) ** 9
        self.assertEqual(len((Div(a) - Div(b)).support()), 2)
        self.assertEqual(len((Div(a.add_bigoh(9)) - Div(b)).support()), 0)


class TestConstruction(Base):
    def test_zero_rule(self):
        for K in [Qq(ZZ(25), 20, names="h"), Qp(5, 20)]:
            Div, Old = Divisors(K), OldDivisors(K)
            L = Qp(7, 10)
            for data in (0, ZZ(0), L(0), []):
                self.assertEqual(flat(Div(data)), flat(Old(data)), data)
                self.assertEqual(flat(Div(data)), [])
            self.assertEqual(flat(Div(K(0))), flat(Old(K(0))))
            self.assertEqual(Div(K(0)).degree(), 1)
            self.assertEqual(flat(Div(Infinity)), flat(Old(Infinity)))
            z = K(0).add_bigoh(6)
            self.assertNotEqual(Div(K(0)), Div(z))
            top = K(0).add_bigoh(K.precision_cap())  # also the zero at the precision cap is not the exact zero
            self.assertNotEqual(Div(K(0)), Div(top))
            self.assertEqual(len((Div(K(0)) - Div(top)).support()), 2)
            self.assertEqual(len((Div(K(0)) - Div(z)).support()), 2)
            self.assertEqual(flat(Div(z)), flat(Old(z)))
            self.assertEqual(flat(Div(3)), flat(Old(3)))
            self.assertEqual(flat(Div(Div(K(3)))), flat(Old(Old(K(3)))))
            # a point sent to an exact zero
            g = Matrix(ZZ, 2, [1, -3, 0, 1])
            x = Div([(1, K(3))])
            y = Old([(1, K(3))])
            self.assertEqual(flat(x.act(g)), flat(y.left_act_by_matrix(g)))
            g = Matrix(K, 2, [0, 1, 1, 0])
            self.assertEqual(flat(Div(K(0)).act(g)), flat(Old(K(0)).left_act_by_matrix(g)))
            self.assertEqual(flat(Div(Infinity).act(g)), flat(Old(Infinity).left_act_by_matrix(g)))
            self.assertEqual(flat(Div.an_element()), flat(Old.an_element()))
            self.assertEqual(flat(Div.an_element(degree=1)), flat(Old.an_element(degree=1)))
            count("construction zero/infinity rule")

    def test_equality_with_points_and_zero(self):
        K = Qp(5, 20)
        Div = Divisors(K)
        self.assertTrue(Div(0) == 0)
        self.assertFalse(Div(K(1)) == 0)
        self.assertTrue(Div(K(1)) == K(1))
        self.assertEqual(sum([Div(K(1)), Div(K(2))]).degree(), 2)

    def test_getitem_setitem(self):
        K = Qp(5, 20)
        Div = Divisors(K)
        D = Div(K(7).add_bigoh(8))
        key = list(D._data)[0]
        self.assertEqual(D[key], K(7))
        D[key] = K(7)
        self.assertEqual(pt_prec(D[key]), 8)
        with self.assertRaises(ValueError):
            D[key] = K(8)
        with self.assertRaises(KeyError):
            D[("nothing",)] = K(7)
        with self.assertRaises(KeyError):
            D[("nothing",)]

    def test_copies_and_pickle(self):
        K = Qq(ZZ(9), 20, names="i")
        Div = Divisors(K)
        lst = [(1, K.gen()), (-1, K(1).add_bigoh(9))]
        snapshot = [(n, value(P)) for n, P in lst]
        D = Div(lst)
        E = D
        E += Div(K(2))
        self.assertEqual((D.degree(), E.degree()), (0, 1))
        self.assertEqual([(n, value(P)) for n, P in lst], snapshot)
        F = pickle.loads(pickle.dumps(D))
        self.assertEqual((F, hash(F), flat(F), F.working_precision()), (D, hash(D), flat(D), 9))
        self.assertEqual(flat(F + Div(K(2))), flat(D + Div(K(2))))
        import copy

        G = copy.deepcopy(D)
        key = list(G._data)[0]
        G[key] = G[key]
        self.assertIsNot(G._points, D._points)
        count("pickle divisor")


if __name__ == "__main__":
    unittest.main()
