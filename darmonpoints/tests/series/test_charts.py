"""WP 3b part i: ``series.charts`` (domains, the standard charts e0 / ebar, transition and action matrices).

Independent checks: brute-force valuations for ``contains``; Moebius maps on random points for the transition matrices;
the old ``MeromorphicFunctions.compute_action_data`` (row 1 = the series of the Moebius map) to pin the formula of
``transition`` / ``act_matrix``; the stored levels (wp swaps the two domains, Gpn preserves them). Primes 2, 3, 5, 7 by
name.
"""
import pickle
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Matrix, PowerSeriesRing, Qp, Qq

from darmonpoints.core.errors import PrecisionError
from darmonpoints.padic.affinoid import act_flt
from darmonpoints.series.charts import (Chart, ChartDomain, act_matrix, standard_chart, standard_charts, transition,
                                        vertex_chart)

from ._helpers import count, dump_counts, field, isolated, scaled, seeded


def tearDownModule():
    dump_counts("test_charts")


def fields_for(p, prec):
    out = [Qp(p, prec), Qq(ZZ(p) ** 2, prec, names="a")]
    if p != 2:
        out.append(field("B1", p, prec))
    return out


def rand_elt(K, r, val):
    p = ZZ(K.prime())
    while True:
        x = K(ZZ(r.randrange(1, p**6)))
        if K.absolute_degree() == 2:
            x += K(ZZ(r.randrange(p**6))) * K.gen()
        if x.valuation() == 0:
            return x * K(p) ** val


def brute_in_ball(x, c, rad):
    d = x - c
    return d == 0 or d.valuation() >= rad


def rand_invertible(r, K, p):
    while True:
        M = Matrix(K, 2, 2, [K(ZZ(r.randrange(-p**3, p**3))) * K(p) ** r.randint(-1, 1) for _ in range(4)])
        if M.determinant() != 0 and M.determinant().valuation() <= 4:
            return M


class _Domains:
    P = None

    def test_contains_brute_force(self):
        p = self.P
        r = seeded("contains_p%s" % p)
        for K in fields_for(p, 30):
            for _ in range(scaled(60)):
                balls = [(rand_elt(K, r, r.randint(0, 2)) if r.random() < 0.5 else ZZ(r.randrange(p**2)),
                          r.randint(-1, 3)) for _ in range(r.randint(1, 3))]
                inc = None if r.random() < 0.3 else balls[:1]
                rem = balls[1:]
                D = ChartDomain(p, included=inc, removed=rem, infinity=r.random() < 0.5)
                x = rand_elt(K, r, r.randint(-2, 4))
                if r.random() < 0.3:
                    c = rem[0][0] if rem else balls[0][0]
                    x = K(c) + rand_elt(K, r, r.randint(-1, 4))
                expect = (inc is None or any(brute_in_ball(x, K(c), rad) for c, rad in inc)) and not any(
                    brute_in_ball(x, K(c), rad) for c, rad in rem)
                self.assertEqual(D.contains(x), expect, (D, x))
                self.assertEqual(D.contains(Infinity), D.infinity)
                count("contains.brute_force")

    def test_undecided_raises(self):
        p = self.P
        K = Qp(p, 20)
        D = ChartDomain(p, included=((0, 3),))
        self.assertTrue(D.contains(K(0).add_bigoh(3)))
        self.assertTrue(D.contains(K(p**3).add_bigoh(5)))
        self.assertFalse(D.contains(K(p).add_bigoh(2)))  # known digit below the radius
        with self.assertRaises(PrecisionError):
            D.contains(K(0).add_bigoh(2))
        self.assertFalse(D.contains(K(p**2).add_bigoh(3)))  # v = 2 is known
        with self.assertRaises(PrecisionError):
            ChartDomain(p, included=((1, 3),)).contains(K(1).add_bigoh(2))
        # exact rationals always decide
        self.assertTrue(D.contains(QQ(p**3) / (p + 1)))
        self.assertFalse(D.contains(QQ(1) / p))
        # complement: undecided too
        E = ChartDomain(p, removed=((0, 3),), infinity=True)
        with self.assertRaises(PrecisionError):
            E.contains(K(0).add_bigoh(2))
        self.assertTrue(E.contains(K(p).add_bigoh(2)))
        count("contains.undecided")

    def test_standard_affinoid(self):
        p = self.P
        A0 = ChartDomain.standard_affinoid(p)
        K = Qq(ZZ(p) ** 2, 10, names="a")
        a = K.gen()
        r = seeded("affinoid_p%s" % p)
        for _ in range(scaled(30)):
            u = rand_elt(K, r, 0)
            # brute force: in A0 iff integral and the reduction is not in F_p
            inA0 = u.valuation() >= 0 and all((u - t).valuation() < 1 for t in range(p))
            self.assertEqual(A0.contains(u), inA0)
            self.assertFalse(A0.contains(u / p))
            self.assertFalse(A0.contains(K(r.randrange(p)) + p * u))
            count("affinoid")
        self.assertTrue(A0.contains(a))
        self.assertFalse(A0.contains(Infinity))


class TestDomainsP2(_Domains, unittest.TestCase):
    P = 2


class TestDomainsP3(_Domains, unittest.TestCase):
    P = 3


class TestDomainsP5(_Domains, unittest.TestCase):
    P = 5


class TestDomainsP7(_Domains, unittest.TestCase):
    P = 7


class _Standard:
    P = None

    def test_two_charts_complementary(self):
        p = self.P
        r = seeded("standard_p%s" % p)
        for K in fields_for(p, 20):
            ch = standard_charts(K, p)
            e0, eb = ch["e0"], ch["ebar"]
            self.assertEqual((e0.edge_class, eb.edge_class), ("E0", "E1"))
            self.assertTrue(e0.matrix.is_one())
            self.assertEqual(eb.matrix, Matrix(ZZ, 2, 2, [0, 1, p, 0]))
            for _ in range(scaled(40)):
                x = rand_elt(K, r, r.randint(-4, 4))
                a, b = e0.contains(x), eb.contains(x)
                self.assertNotEqual(a, b)  # exactly one side of the edge
                self.assertEqual(a, x.valuation() >= 0)
                # the chart variable is integral exactly on the domain
                self.assertEqual(eb.coordinate(x).valuation() >= 0, b)
                self.assertEqual(e0.coordinate(x).valuation() >= 0, a)
                # the ebar matrix swaps the two domains
                self.assertEqual(e0.contains(act_flt(eb.matrix, x)), b)
                # the point of the coordinate
                self.assertEqual(eb.point(eb.coordinate(x)), x)
                count("standard.points")
            self.assertTrue(eb.contains(Infinity))
            self.assertFalse(e0.contains(Infinity))
        with self.assertRaises(NotImplementedError):
            vertex_chart(None, p)
        with self.assertRaises(NotImplementedError):
            standard_chart("v", None, p)
        with self.assertRaises(ValueError):
            standard_chart("w", None, p)

    def test_ramified_refused(self):
        p = self.P
        if p == 2:
            from sage.all import PolynomialRing

            K = Qp(2, 10)
            E = K.extension(PolynomialRing(K, "x")([-2, 0, 1]), names="pi")
        else:
            E = field("eis", p, 10)
        with self.assertRaises(NotImplementedError):
            standard_charts(E, p)
        with self.assertRaises(ValueError):
            standard_charts(Qp(p, 10), 11 if p != 11 else 13)

    def test_act_matrix_does_not_mutate(self):
        p = self.P
        ch = standard_charts(None, p)
        g = Matrix(ZZ, 2, 2, [1, 2, p, 3])
        before = g.list()
        M = act_matrix(g, ch["e0"], ch["ebar"])
        self.assertFalse(g.is_immutable())
        self.assertEqual(g.list(), before)
        self.assertTrue(M.is_immutable())
        self.assertEqual(M, ch["e0"].matrix * (ch["ebar"].matrix * g).adjugate())


    def test_transition_round_trip(self):
        p = self.P
        r = seeded("transition_p%s" % p)
        for K in fields_for(p, 30):
            D = ChartDomain(p)
            charts = list(standard_charts(K, p).values())
            charts += [Chart("r%d" % i, rand_invertible(r, K, p), D) for i in range(3)]
            for c0 in charts:
                for c1 in charts:
                    T01, T10 = transition(c0, c1), transition(c1, c0)
                    self.assertTrue(T01.is_immutable())
                    S = T01 * T10
                    self.assertTrue(S[0, 1] == 0 and S[1, 0] == 0 and S[0, 0] == S[1, 1])  # a scalar
                    for _ in range(3):
                        x = rand_elt(K, r, r.randint(-2, 2))
                        try:
                            t0, t1 = c0.coordinate(x), c1.coordinate(x)
                        except (PrecisionError, ZeroDivisionError):
                            continue
                        if t1 is Infinity or t0 is Infinity:
                            continue
                        try:
                            y = act_flt(T01, t1)
                        except PrecisionError:
                            continue
                        if y is Infinity:
                            continue
                        A = min(y.precision_absolute(), t0.precision_absolute())
                        self.assertEqual((y - t0).add_bigoh(A), 0, (c0, c1, x))
                        count("transition.points")


@isolated
class PinnedOldActionData(unittest.TestCase):
    """In a forked child: the old MeromorphicFunctions monkey-patches Sage's p-adic inversion (speed_up_padic_inversion)."""

    def _pin(self, p):
        """transition(c0, c1) and act_matrix(g, c0, c1) are the matrices of the old get_action_data(g, P0, P1): row 1
        of compute_action_data is the series of (a t + b)/(c t + d) for (a, b, c, d) = P0 adj(P1 g)."""
        from darmonpoints.meromorphic import MeromorphicFunctions

        r = seeded("pin_old_p%s" % p)
        K = Qp(p, 40)
        prec = 12
        Mer = MeromorphicFunctions(K, p, prec)
        R = PowerSeriesRing(K, "t", default_prec=prec)
        t = R.gen()
        D = ChartDomain(p)
        for _ in range(scaled(15)):
            c0 = Chart("a", rand_invertible(r, K, p), D)
            c1 = Chart("b", rand_invertible(r, K, p), D)
            for g in (Matrix(K, 2, 2, [1, 0, 0, 1]), rand_invertible(r, K, p)):
                M = act_matrix(g, c0, c1) if not g.is_one() else transition(c0, c1)
                a, b, c, d = M.list()
                if d == 0 or d.valuation() > 3:
                    continue
                try:
                    old = Mer.compute_action_data(g, c0.matrix, c1.matrix, prec)
                except (ZeroDivisionError, PrecisionError, ValueError):
                    continue
                series = ((a * t + b) / (c * t + d)).list()[:prec]
                series += [K(0)] * (prec - len(series))
                for j in range(prec):
                    # the old matrix claims at most prec + 1 digits (add_bigoh(prec + 1)), except that the trailing
                    # coefficients that vanish to that precision are stored as EXACT zeros (old over-claim, listed)
                    A = min(old[1, j].precision_absolute(), series[j].precision_absolute(), prec + 1)
                    if old[1, j].precision_absolute() == Infinity and (series[j] - old[1, j]).add_bigoh(
                            series[j].precision_absolute()) != 0:
                        count("pin.old_exact_zero_overclaim")
                    self.assertEqual((old[1, j] - series[j]).add_bigoh(A), 0, (j,))
                count("pin.old_action_data")

    def test_p2(self):
        self._pin(2)

    def test_p3(self):
        self._pin(3)

    def test_p5(self):
        self._pin(5)

    def test_p7(self):
        self._pin(7)



class TestStandardP2(_Standard, unittest.TestCase):
    P = 2


class TestStandardP3(_Standard, unittest.TestCase):
    P = 3


class TestStandardP5(_Standard, unittest.TestCase):
    P = 5


class TestStandardP7(_Standard, unittest.TestCase):
    P = 7


class TestChartValue(unittest.TestCase):
    """Equality, hash, pickling and immutability of charts and domains (precision-aware matrix comparison)."""

    def test_equality_with_precision(self):
        for p in (3, 5, 7):
            K = Qp(p, 10)
            D = ChartDomain(p, included=((0, 0),))
            M1 = Matrix(K, 2, 2, [1, 0, 0, 1])
            M2 = Matrix(K, 2, 2, [1, 0, 0, K(1).add_bigoh(4)])
            c1, c2 = Chart("c", M1, D), Chart("c", M2, D)
            self.assertNotEqual(c1, c2)
            self.assertEqual(c1, Chart("c", Matrix(K, 2, 2, [1, 0, 0, 1]), D))
            self.assertNotEqual(c1, Chart("c", Matrix(ZZ, 2, 2, [1, 0, 0, 1]), D))  # exact vs p-adic
            self.assertNotEqual(c1, Chart("d", M1, D))
            self.assertNotEqual(c1, Chart("c", M1, D, "E0"))
            self.assertNotEqual(c1, Chart("c", M1, ChartDomain(p, included=((0, 1),))))
            for c in (c1, c2):
                d = pickle.loads(pickle.dumps(c))
                self.assertEqual(d, c)
                self.assertEqual(hash(d), hash(c))
                self.assertTrue(d.matrix.is_immutable())
            for name, c in standard_charts(K, p).items():
                d = pickle.loads(pickle.dumps(c))
                self.assertEqual((d, hash(d)), (c, hash(c)))
            Dd = pickle.loads(pickle.dumps(ChartDomain.standard_affinoid(p)))
            self.assertEqual(Dd, ChartDomain.standard_affinoid(p))
            count("chart.equality")

    def test_immutable_and_caller_matrix(self):
        p = 5
        g = Matrix(QQ, 2, 2, [1, 2, 3, 4])
        c = Chart("c", g, ChartDomain(p))
        self.assertFalse(g.is_immutable())
        g[0, 0] = 7
        self.assertEqual(c.matrix[0, 0], 1)
        with self.assertRaises(AttributeError):
            c._name = "x"
        with self.assertRaises(AttributeError):
            ChartDomain(p)._p = 3
        with self.assertRaises(ValueError):
            Chart("c", Matrix(QQ, 2, 2, [1, 1, 1, 1]), ChartDomain(p))
        with self.assertRaises(ValueError):
            Chart("c", g, ChartDomain(p), "E2")


@isolated
class StoredLevelCharts(unittest.TestCase):
    """B7 on the stored levels (new groups, no Magma): the embedded wp swaps the e0 domain and the ebar domain (it is of
    the type of the ebar matrix), and the embedded Gpn generators and U_p representatives map the e0 domain into itself
    and the ebar domain into itself or (U_p) into e0 as expected for Gamma_0(p)-type matrices. The Atkin-Lehner twist of
    the old phi_tw through transition + act on the Mer kind is checked in part ii."""

    def test_levels(self):
        from ._helpers import new_sgroup

        for level in [(3, 10, 1), (5, 6, 1), (7, 6, 5), (5, 14, 3)]:
            G = new_sgroup(level)
            p = ZZ(level[0])
            r = seeded("stored_charts_%s_%s_%s" % level)
            for K in (Qp(p, 30), Qq(p**2, 30, names="a")):
                ch = standard_charts(K, p)
                e0, eb = ch["e0"], ch["ebar"]
                wp = G.embed(G.wp(), 30)
                gens = [G.embed(g.quaternion_rep, 30) for g in G.small_group().gens()]
                for _ in range(scaled(25)):
                    x = rand_elt(K, r, r.randint(0, 3))
                    y = rand_elt(K, r, -r.randint(1, 3))
                    self.assertTrue(e0.contains(x) and eb.contains(y))
                    self.assertTrue(eb.contains(act_flt(wp.change_ring(K), x)))
                    self.assertTrue(e0.contains(act_flt(wp.change_ring(K), y)))
                    for g in gens:
                        self.assertTrue(e0.contains(act_flt(g.change_ring(K), x)))
                        self.assertTrue(eb.contains(act_flt(g.change_ring(K), y)))
                    count("stored.charts.points")


if __name__ == "__main__":
    unittest.main()
