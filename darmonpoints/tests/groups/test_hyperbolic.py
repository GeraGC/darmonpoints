"""groups.hyperbolic against the functions of arithgroup.py: identical results (value, type, repr, exception class) on
seeded inputs at 53, 100 and 1000 bits, special configurations, recorded calls of the old ``mat_list`` and inputs of
``angle_sign`` built from stored groups as ``DVCocycle.evaluate`` does (darmonvonk.py:1264-1275)."""
import itertools
import random
import unittest

import sage.all  # noqa: F401
from sage.all import AA, ComplexField, Infinity, QQ, RealField, ZZ, matrix, set_random_seed
from sage.geometry.hyperbolic_space.hyperbolic_interface import HyperbolicPlane

from darmonpoints import arithgroup as OLD
from darmonpoints.groups import hyperbolic as H
from darmonpoints.groups.words import multiply_out

from ._helpers import count, dump_counts, outcome, rng, seed_of, stored_fuchsian

PRECS = (53, 100, 1000)
N = 2000  # per function and precision (minimum)


def tearDownModule():
    dump_counts("test_hyperbolic")


class Base(unittest.TestCase):
    def assertSame(self, o, n, msg=None):
        """Outcomes equal: same exception class, or equal values of the same type with the same repr."""
        self.assertEqual(o[0], n[0], (msg, o, n))
        if o[0] == "err":
            self.assertIs(o[1], n[1], (msg, o, n))
        else:
            self.assertSameValue(o[1], n[1], msg)

    def assertSameValue(self, a, b, msg=None):
        if isinstance(a, (list, tuple)):
            self.assertIs(type(a), type(b), msg)
            self.assertEqual(len(a), len(b), msg)
            for x, y in zip(a, b):
                self.assertSameValue(x, y, msg)
            return
        self.assertIs(type(a), type(b), (msg, a, b))
        self.assertEqual(repr(a), repr(b), msg)
        if hasattr(a, "parent") and not isinstance(a, type(None)):
            self.assertEqual(a.parent(), b.parent(), msg)
        self.assertTrue(a == b or repr(a) == repr(b), msg)


def rnd(R, r, lo, hi):
    return R(lo) + (R(hi) - R(lo)) * R(r.getrandbits(R.prec())) / R(2) ** R.prec()


def rnd_point(CC, r, scale=3):
    R = CC.base_ring() if hasattr(CC, "base_ring") else RealField(CC.prec())
    RR_ = RealField(CC.prec())
    return CC(rnd(RR_, r, -scale, scale), rnd(RR_, r, RR_(1) / 1000, scale))


def special_points(CC):
    I = CC.gen()
    return [CC(0, 1), CC(0, 2), CC(1, 1), CC(-1, 1), CC(0, 3), Infinity, CC(2, QQ(1) / 2), CC(1, 2), CC(-1, 2), CC(3, 1), CC(1) / 3 + I]


class TestScalar(Base):
    def test_hyperbolic_distance(self):
        for prec in PRECS:
            CC = ComplexField(prec)
            r = rng(prec)
            for _ in range(N):
                a, b = rnd_point(CC, r), rnd_point(CC, r)
                self.assertSame(outcome(OLD.hyperbolic_distance, a, b), outcome(H.hyperbolic_distance, a, b))
            # same point, and points with real part equal
            for a in (CC(0, 1), CC(2, 3)):
                self.assertSame(outcome(OLD.hyperbolic_distance, a, a), outcome(H.hyperbolic_distance, a, a))
            self.assertSame(outcome(OLD.hyperbolic_distance, CC(0, 1), CC(0, 5)), outcome(H.hyperbolic_distance, CC(0, 1), CC(0, 5)))
            # not points of the upper half plane: same behaviour
            self.assertSame(outcome(OLD.hyperbolic_distance, CC(0, 1), CC(0, -5)), outcome(H.hyperbolic_distance, CC(0, 1), CC(0, -5)))
            self.assertSame(outcome(OLD.hyperbolic_distance, CC(0, 1), Infinity), outcome(H.hyperbolic_distance, CC(0, 1), Infinity))
            count("hyperbolic_distance_%d" % prec, N + 5)

    def test_is_in_open_interval(self):
        r = rng(3)
        k = 0
        for _ in range(3 * N):
            a = QQ(r.randint(-20, 20)) / r.randint(1, 5)
            b = QQ(r.randint(-20, 20)) / r.randint(1, 5)
            lo, hi = min(a, b), max(a, b)
            x = r.choice([lo, hi, (lo + hi) / 2, lo + QQ(1) / 10**10, lo + QQ(1) / 10**11, hi - QQ(1) / 10**10, hi - QQ(1) / 10**11,
                          lo + QQ(2) / 10**10, hi - QQ(2) / 10**10, QQ(r.randint(-30, 30)) / 3, lo - 1, hi + 1])
            args = [(x, a, b), (x, a, b, 0), (x, a, b, QQ(1) / 10**9), (x, b, a), (x, a, Infinity), (x, Infinity, a), (x, a, Infinity, 0)]
            for ar in args:
                self.assertSame(outcome(OLD.is_in_open_interval, *ar), outcome(H.is_in_open_interval, *ar), ar)
                k += 1
        # real field inputs and the eps default
        RR_ = RealField(53)
        for x in (RR_(1) + RR_(10) ** -11, RR_(1) + RR_(10) ** -9, RR_(1)):
            self.assertSame(outcome(OLD.is_in_open_interval, x, 1, 3), outcome(H.is_in_open_interval, x, 1, 3))
        count("is_in_open_interval", k)

    def test_geodesic_circle(self):
        k = 0
        for prec in PRECS:
            CC = ComplexField(prec)
            RR_ = RealField(prec)
            r = rng(10 + prec)
            pairs = [(rnd_point(CC, r), rnd_point(CC, r)) for _ in range(N)]
            # special configurations: infinity (either side), vertical, nearly vertical around the 1e-10 threshold, equal points
            sp = special_points(CC)
            pairs += list(itertools.product(sp, sp))
            for d in (0, RR_(10) ** -12, RR_(10) ** -11, RR_(99) / RR_(10) ** 12, RR_(10) ** -10, RR_(101) / RR_(10) ** 12, RR_(10) ** -9, RR_(10) ** -8):
                pairs.append((CC(1, 1), CC(1 + d, 3)))
                pairs.append((CC(1, 2), CC(1 - d, QQ(1) / 3)))
            for a, b in pairs:
                for eq in (True, False):
                    o = outcome(OLD.geodesic_circle, a, b, eq)
                    n = outcome(H.geodesic_circle, a, b, eq)
                    self.assertSame(o, n, (a, b, eq))
                    k += 1
                self.assertSame(outcome(OLD.geodesic_circle, a, b), outcome(H.geodesic_circle, a, b))
            # exact and real inputs
            for a, b in ((ZZ(1), ZZ(3)), (ZZ(-1), ZZ(1)), (QQ(1) / 2, QQ(3) / 2), (RR_(0.5), RR_(2)), (RR_(1), Infinity), (Infinity, RR_(1)), (AA(2), AA(5))):
                for eq in (True, False):
                    self.assertSame(outcome(OLD.geodesic_circle, a, b, eq), outcome(H.geodesic_circle, a, b, eq), (a, b, eq))
                    k += 1
        count("geodesic_circle", k)

    def test_moebius_transform(self):
        k = 0
        for prec in PRECS:
            CC = ComplexField(prec)
            RR_ = RealField(prec)
            r = rng(20 + prec)
            for _ in range(N):
                entries = [rnd(RR_, r, -3, 3) for _ in range(4)]
                A = matrix(CC, 2, 2, entries)  # real entries: det sign random, so both orientations occur
                z = rnd_point(CC, r)
                self.assertSame(outcome(OLD.moebius_transform, A, z), outcome(H.moebius_transform, A, z))
                self.assertSame(outcome(OLD.moebius_transform, A, Infinity), outcome(H.moebius_transform, A, Infinity))
                k += 2
            # orientation reversing, c = 0, c*z + d == 0, det = 0, wrong shape, complex entries
            I = CC.gen()
            cases = [
                (matrix(CC, 2, 2, [1, 0, 0, -1]), CC(1, 1)),
                (matrix(CC, 2, 2, [2, 1, 0, 3]), CC(1, 1)),
                (matrix(CC, 2, 2, [2, 1, 0, 3]), Infinity),
                (matrix(CC, 2, 2, [1, 2, 1, 0]), CC(0, 1) * 0),
                (matrix(CC, 2, 2, [1, 2, 3, 6]), CC(1, 1)),
                (matrix(CC, 2, 2, [1, 2, 1, -I]), CC(0, 1)),
                (matrix(CC, 2, 2, [1, 2, I, 3]), CC(1, 1)),
                (matrix(CC, 3, 3, [1, 0, 0, 0, 1, 0, 0, 0, 1]), CC(1, 1)),
                (matrix(CC, 2, 3, [1, 0, 0, 0, 1, 0]), CC(1, 1)),
                (matrix(CC, 2, 2, [1, 0, 0, 1]), -CC(1, 1) * 0 + CC(5, 3)),
                (matrix(CC, 2, 2, [0, 1, 1, 0]), Infinity),
                (matrix(QQ, 2, 2, [0, -1, 1, 0]), QQ(1) / 3),
                (matrix(QQ, 2, 2, [0, -1, 1, 0]), Infinity),
                (matrix(QQ, 2, 2, [-1, 0, 0, 1]), QQ(2)),
                (matrix(AA, 2, 2, [1, 2, 3, 5]), AA(2).sqrt()),
            ]
            for A, z in cases:
                self.assertSame(outcome(OLD.moebius_transform, A, z), outcome(H.moebius_transform, A, z), (A, z))
                k += 1
        count("moebius_transform", k)


class TestArcs(Base):
    def test_intersect_geodesic_arcs_random(self):
        k = 0
        none = some = 0
        for prec in PRECS:
            CC = ComplexField(prec)
            r = rng(30 + prec)
            for _ in range(N):
                a = [rnd_point(CC, r, 2) for _ in range(4)]
                o = outcome(OLD.intersect_geodesic_arcs, *a)
                n = outcome(H.intersect_geodesic_arcs, *a)
                self.assertSame(o, n, a)
                if o[0] == "ok":
                    if o[1] is None:
                        none += 1
                    else:
                        some += 1
                k += 1
            # arcs sharing an endpoint, nested/crossing circles with a common endpoint
            for _ in range(200):
                a, b, c = [rnd_point(CC, r, 2) for _ in range(3)]
                for tup in ((a, b, a, c), (a, b, c, a), (a, b, b, c), (a, b, a, b), (a, b, b, a)):
                    self.assertSame(outcome(OLD.intersect_geodesic_arcs, *tup), outcome(H.intersect_geodesic_arcs, *tup), tup)
                    k += 1
        self.assertGreater(none, 100)
        self.assertGreater(some, 100)  # both outcomes are exercised
        count("intersect_geodesic_arcs_random", k)
        count("intersect_geodesic_arcs_none", none)
        count("intersect_geodesic_arcs_some", some)

    def test_intersect_geodesic_arcs_special(self):
        # every 4-tuple of a pool with infinity, vertical lines, shared endpoints, tangent and disjoint arcs
        k = 0
        for prec in PRECS:
            CC = ComplexField(prec)
            pool = special_points(CC)
            pool = [pool[i] for i in (0, 1, 2, 3, 4, 5, 6, 8)]
            for tup in itertools.product(pool, repeat=4):
                self.assertSame(outcome(OLD.intersect_geodesic_arcs, *tup), outcome(H.intersect_geodesic_arcs, *tup), tup)
                k += 1
        # exact inputs (doctests of the old function, and the algebraic numbers)
        I = AA(-1).sqrt()
        for tup in ((ZZ(1), ZZ(3), ZZ(2), ZZ(4)), (ZZ(-1), ZZ(1), ZZ(0), I), (ZZ(-1), ZZ(1), ZZ(0), 2 * I), (ZZ(-3), ZZ(3), 2 * I, Infinity),
                    (ZZ(-3), ZZ(3), Infinity, 2 * I), (ZZ(0), 3 * I, ZZ(0), 2 * I), (ZZ(0), 3 * I, ZZ(1) + I, ZZ(1) + 3 * I),
                    (ZZ(2) + I, ZZ(2) + 3 * I, ZZ(0), 5 * I), (QQ(1) / 2, QQ(5) / 2, ZZ(1), ZZ(3)), (ZZ(1), ZZ(3), ZZ(3), ZZ(5)),
                    (ZZ(0), ZZ(2), ZZ(2), ZZ(4)), (ZZ(0), ZZ(2), ZZ(1), ZZ(2))):
            self.assertSame(outcome(OLD.intersect_geodesic_arcs, *tup), outcome(H.intersect_geodesic_arcs, *tup), tup)
            k += 1
        # real parts closer than 10^-10: nearly vertical geodesics
        CC = ComplexField(100)
        for d in (CC(10) ** -12, CC(10) ** -11, CC(9) / CC(10) ** 11, CC(11) / CC(10) ** 11, CC(10) ** -9):
            for tup in ((CC(1, 1), CC(1 + d, 3), CC(0, 2), CC(2, 2)), (CC(0, 2), CC(2, 2), CC(1, 1), CC(1 + d, 3)),
                        (CC(1, 1), CC(1 + d, 3), CC(1, 2), CC(1 - d, 4))):
                self.assertSame(outcome(OLD.intersect_geodesic_arcs, *tup), outcome(H.intersect_geodesic_arcs, *tup), tup)
                k += 1
        count("intersect_geodesic_arcs_special", k)

    def test_intersect_near_endpoint_vertical_line(self):
        # line/circle case: the intersection is 10^-11 (below the default eps of is_in_open_interval) inside an end of
        # the segment of the line, or of the real range of the arc; the old code tests both with eps = 0
        k = 0
        for prec in PRECS:
            CC = ComplexField(prec)
            RR_ = RealField(prec)
            d = RR_(10) ** -11
            x1, x2 = CC(0, 1), CC(0, 3)
            circles = [(CC(-R), CC(R)) for R in (1 + d, 3 - d)]
            end = CC(-d, (4 - d**2).sqrt())
            other = CC(1, RR_(3).sqrt())
            circles += [(end, other), (CC(d, (4 - d**2).sqrt()), CC(-1, RR_(3).sqrt()))]
            for y1, y2 in circles:
                for tup in ((x1, x2, y1, y2), (y1, y2, x1, x2), (x2, x1, y2, y1)):
                    o = outcome(OLD.intersect_geodesic_arcs, *tup)
                    self.assertEqual(o[0], "ok", tup)
                    self.assertIsNotNone(o[1], tup)
                    self.assertSame(o, outcome(H.intersect_geodesic_arcs, *tup), tup)
                    k += 1
        count("intersect_geodesic_arcs_near_endpoint", k)

    def test_perturb_point_on_arc(self):
        k = 0
        for prec in PRECS:
            CC = ComplexField(prec)
            RR_ = RealField(prec)
            r = rng(40 + prec)
            for _ in range(N):
                x1, x2 = rnd_point(CC, r, 2), rnd_point(CC, r, 2)
                c, r2 = OLD.geodesic_circle(x1, x2, False)
                if r2 is Infinity:
                    z = CC(x1.real(), rnd(RR_, r, QQ(1) / 10, 3))
                else:
                    rad = r2.sqrt()
                    th = rnd(RR_, r, QQ(1) / 20, RR_(3.1))
                    z = CC(c + rad * th.cos(), rad * th.sin())
                eps = r.choice([QQ(1) / 10**3, QQ(1) / 10**4, 1e-2, 1e-6, 0.1, 1])
                o = outcome(OLD.perturb_point_on_arc, x1, x2, z, eps)
                n = outcome(H.perturb_point_on_arc, x1, x2, z, eps)
                self.assertSame(o, n, (x1, x2, z, eps))
                k += 1
            # vertical arcs, nearly vertical geodesics (huge circle), perturbation leaving the circle
            for dx in (0, RR_(10) ** -12, RR_(10) ** -9, RR_(10) ** -6, RR_(10) ** -4):
                x1, x2 = CC(QQ(2) / 5, QQ(11) / 5), CC(QQ(2) / 5 + dx, QQ(1) / 50)
                c, r2 = OLD.geodesic_circle(x1, x2, False)
                if r2 is Infinity:
                    zs = [CC(x1.real(), 1), CC(x1.real(), QQ(1) / 7)]
                else:
                    rad = r2.sqrt()
                    zs = [CC(c + rad * RR_(t).cos(), rad * RR_(t).sin()) for t in (1.5707, 1.57079, 1.5, 3.0, 0.3)]
                for z in zs:
                    for eps in (QQ(1) / 10**3, QQ(1) / 10**4, QQ(1) / 10, 1):
                        self.assertSame(outcome(OLD.perturb_point_on_arc, x1, x2, z, eps), outcome(H.perturb_point_on_arc, x1, x2, z, eps), (dx, z, eps))
                        k += 1
            # z not on the arc, and equal endpoints: same behaviour
            self.assertSame(outcome(OLD.perturb_point_on_arc, CC(0, 1), CC(2, 1), CC(5, 5), QQ(1) / 100),
                            outcome(H.perturb_point_on_arc, CC(0, 1), CC(2, 1), CC(5, 5), QQ(1) / 100))
            self.assertSame(outcome(OLD.perturb_point_on_arc, CC(0, 1), CC(0, 1), CC(0, 1), QQ(1) / 100),
                            outcome(H.perturb_point_on_arc, CC(0, 1), CC(0, 1), CC(0, 1), QQ(1) / 100))
        count("perturb_point_on_arc", k)


def geodesics_from(UHP, r, CC, k):
    out = []
    while len(out) < k:
        a, b = rnd_point(CC, r, 2), rnd_point(CC, r, 2)
        if a != b:
            out.append((a, b))
    return out


class TestGeodesics(Base):
    def test_sorted_ideal_endpoints_and_angle_sign(self):
        UHP = HyperbolicPlane().UHP()
        k = ks = 0
        results = {-1: 0, 0: 0, 1: 0, "err": 0}
        for prec in PRECS:
            CC = ComplexField(prec)
            r = rng(50 + prec)
            sp = special_points(CC)
            pairs = geodesics_from(UHP, r, CC, N) + [(a, b) for a, b in itertools.product(sp, sp) if a != b]
            geos = []
            for a, b in pairs:
                g = outcome(UHP.get_geodesic, a, b)
                if g[0] == "ok":
                    geos.append(g[1])
                    o = outcome(OLD.sorted_ideal_endpoints, g[1])
                    n = outcome(H.sorted_ideal_endpoints, g[1])
                    self.assertEqual(o[0], n[0], (a, b))
                    if o[0] == "ok":
                        self.assertEqual(len(o[1]), len(n[1]))
                        for p, q in zip(o[1], n[1]):
                            self.assertSameValue(p.coordinates(), q.coordinates(), (a, b))
                            self.assertIs(p.parent(), q.parent())
                    else:
                        self.assertIs(o[1], n[1])
                    k += 1
            # angle_sign on random pairs of geodesics (crossing or not: the assertion's class is compared)
            for _ in range(N):
                g1, g2 = r.choice(geos), r.choice(geos)
                o = outcome(OLD.angle_sign, g1, g2)
                n = outcome(H.angle_sign, g1, g2)
                self.assertSame(o, n)
                results[o[1] if o[0] == "ok" else "err"] += 1
                ks += 1
        self.assertTrue(all(results[x] > 50 for x in (-1, 1, "err")) and results[0] > 0, results)
        count("sorted_ideal_endpoints", k)
        count("angle_sign_random", ks)
        for key, v in results.items():
            count("angle_sign_random_result_%s" % key, v)

    def test_angle_sign_from_stored_groups(self):
        # inputs built as DVCocycle.evaluate does: c1 = geodesic(x0, gamma x0), c2 = geodesic(g tau, g tau_bar), tau,
        # tau_bar the fixed points of a hyperbolic element
        UHP = HyperbolicPlane().UHP()
        tot = inter = 0
        for label, data, G in stored_fuchsian():
            for prec in PRECS:
                CC = ComplexField(prec)
                emb = G.get_archimedean_embedding(prec)
                r = rng(seed_of(label) % 1000 + prec)
                gens = G.gens()
                hyp = []
                for g in gens:
                    a, b, c, d = emb(g.quaternion_rep).list()
                    if (a + d).abs() > 2 and c != 0:
                        hyp.append((a, b, c, d))
                if not hyp:
                    continue
                a, b, c, d = hyp[0]
                disc = ((a + d) ** 2 - 4 * (a * d - b * c)).sqrt()
                tau, tau_bar = CC((a - d + disc) / (2 * c)), CC((a - d - disc) / (2 * c))
                # tau may be real (hyperbolic element: fixed points on the boundary): use a Heegner-like axis
                # between two boundary points, as the geodesic (tau, tau_bar) of evaluate
                for _ in range(45 if prec < 1000 else 12):
                    wgam = [r.randint(1, len(gens)) * r.choice([1, -1]) for _ in range(r.randint(1, 3))]
                    wg = [r.randint(1, len(gens)) * r.choice([1, -1]) for _ in range(r.randint(0, 3))]
                    ugens = [x.quaternion_rep for x in gens]
                    gamma, gg = emb(multiply_out(wgam, ugens, G.B.one())), emb(multiply_out(wg, ugens, G.B.one()))
                    x0 = CC(r.uniform(-1, 1), r.uniform(0.2, 2))
                    gx0 = (gamma[0, 0] * x0 + gamma[0, 1]) / (gamma[1, 0] * x0 + gamma[1, 1])
                    gtau = (gg[0, 0] * tau + gg[0, 1]) / (gg[1, 0] * tau + gg[1, 1])
                    gtau_bar = (gg[0, 0] * tau_bar + gg[0, 1]) / (gg[1, 0] * tau_bar + gg[1, 1])
                    try:
                        c1 = UHP.get_geodesic(x0, gx0)
                        c2 = UHP.get_geodesic(gtau, gtau_bar)
                    except Exception:
                        continue
                    oi = outcome(OLD.intersect_geodesic_arcs, x0, gx0, gtau, gtau_bar)
                    ni = outcome(H.intersect_geodesic_arcs, x0, gx0, gtau, gtau_bar)
                    self.assertSame(oi, ni)
                    if oi[0] == "ok" and oi[1] is not None:
                        inter += 1
                    self.assertSame(outcome(OLD.angle_sign, c1, c2), outcome(H.angle_sign, c1, c2))
                    self.assertSame(outcome(OLD.angle_sign, c2, c1), outcome(H.angle_sign, c2, c1))
                    tot += 2
        self.assertGreater(tot, 100)
        count("angle_sign_stored_groups", tot)
        count("angle_sign_stored_groups_intersecting_arcs", inter)


class TestRecordedCalls(Base):
    def test_replay_mat_list(self):
        """Record the real calls of the old mat_list on stored groups and replay them on the new functions."""
        records = {"intersect_geodesic_arcs": [], "perturb_point_on_arc": [], "geodesic_circle": [], "is_in_open_interval": []}
        orig = {k: getattr(OLD, k) for k in records}

        def wrap(name):
            f = orig[name]

            def rec(*a, **kw):
                try:
                    res = ("ok", f(*a, **kw))
                except Exception as e:  # noqa: BLE001
                    res = ("err", type(e))
                records[name].append((a, kw, res))
                if res[0] == "err":
                    raise
                return res[1]

            return rec

        for name in records:
            setattr(OLD, name, wrap(name))
        ngroups = 0
        try:
            set_random_seed(2)
            for label, data, G in stored_fuchsian():
                CC = ComplexField(100)
                r = rng(seed_of(label) % 999)
                done = 0
                for _ in range(10):
                    x1 = CC(r.uniform(-1, 1), r.uniform(0.3, 3))
                    x2 = CC(r.uniform(-3, 3), r.uniform(0.3, 3))
                    try:
                        G.mat_list(x1, x2)
                        done += 1
                    except Exception:
                        continue
                if done:
                    ngroups += 1
        finally:
            for name, f in orig.items():
                setattr(OLD, name, f)
        self.assertGreaterEqual(ngroups, 3)
        n = 0
        for name, recs in records.items():
            for a, kw, res in recs:
                new = getattr(H, name)
                self.assertSame(res, outcome(new, *a, **kw), (name, a))
                n += 1
        self.assertGreater(len(records["intersect_geodesic_arcs"]), 20)
        self.assertGreater(len(records["perturb_point_on_arc"]), 5)
        count("recorded_calls_replayed", n)
        for name, recs in records.items():
            count("recorded_calls_%s" % name, len(recs))
        count("recorded_calls_groups", ngroups)


if __name__ == "__main__":
    unittest.main()
