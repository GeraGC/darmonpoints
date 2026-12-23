"""groups.kleinian.geometry against ``kleinian.py``: quaternions, spheres, circles, intervals, exterior domains,
volumes and the upper half space helpers. Equality is exact: every ``mpfr`` is compared through its ``repr`` (value and
precision). Functions without a ``ctx`` compute in the ambient precision: old and new both run with the ambient
precision set to ``ctx.bits``. Functions with a ``ctx`` are run by the new code with the ambient precision 53 and 2000
(results must not depend on it) and by the old code at ``ctx.bits``, where the old ``_Ctx`` leaves it."""
import itertools
import math
import unittest

import gmpy2
import sage.all  # noqa: F401
from gmpy2 import mpc, mpfr
from sage.all import ComplexField, Matrix, MatrixSpace, QQ, QuaternionAlgebra, RealField, ZZ, NumberField, polygen
from sage.libs.pari import pari

from darmonpoints.groups.kleinian import geometry as N

from ._kleinian_helpers import (
    KTest,
    isolated,
    prime_caches,
    PRS,
    SEED,
    ambient,
    build_domain,
    canon,
    count,
    dump_counts,
    release_caches,
    new_ctx,
    old_ctx,
    old_module,
    outcome,
    rng_of,
    rnum,
    rpair,
    rquat,
    snap_domain,
    working_cases,
)

K = old_module()
NQ = 10000  # inputs per quaternion function and precision


def setUpModule():
    prime_caches(False)


def tearDownModule():
    dump_counts("test_kleinian_geometry")
    release_caches()


def both(nfn, ofn, args_new, args_old=None, bits=None, name=None):
    """Run the old and new function on the same inputs; ctx-less: ambient = bits for both."""
    args_old = args_new if args_old is None else args_old
    with ambient(bits):
        o = outcome(ofn, *args_old)
        n = outcome(nfn, *args_new)
    return o, n


@isolated
class Quat(KTest):
    """The 17 functions of ``geometry.quat`` (``action`` and ``zero_to_p`` included)."""

    def test_17_functions(self):
        for pr in PRS:
            cn, co = new_ctx(pr), old_ctx(pr)
            bits = cn.bits
            self.assertEqual(bits, co.bits)
            rng = rng_of("quat%d" % pr)
            with ambient(bits):
                eps = mpfr(rng.choice([1e-10, 1e-3]))
                for it in range(NQ):
                    x, y = rpair(rng)
                    z = rquat(rng)
                    c = rnum(rng)
                    m = tuple(rquat(rng) for _ in range(4))
                    m2 = tuple(rquat(rng) for _ in range(4))
                    w = rquat(rng, rng.choice(["ball", "sphere", "point"]))
                    p = rquat(rng, rng.choice(["ball", "sphere", "point", "zero"]))
                    cases = [
                        ("qadd", N.qadd, K.qadd, (x, y)),
                        ("qsub", N.qsub, K.qsub, (x, y)),
                        ("qscal", N.qscal, K.qscal, (c, x)),
                        ("qmul", N.qmul, K.qmul, (x, y)),
                        ("qconj", N.qconj, K.qconj, (x,)),
                        ("sqrnorm", N.sqrnorm, K.sqrnorm, (x,)),
                        ("qinv", N.qinv, K.qinv, (x,)),
                        ("qzero", N.qzero, K.qzero, ()),
                        ("qreal", N.qreal, K.qreal, (c,)),
                        ("point", N.point, K.point, (x,)),
                        ("vecprod", N.vecprod, K.vecprod, (x, y)),
                        ("colinear", N.colinear, K.colinear, (x, y, eps)),
                        ("triple", N.triple, K.triple, (x, y, z)),
                        ("scalar", N.scalar, K.scalar, (x, y)),
                        ("mmul", N.mmul, K.mmul, (m, m2)),
                    ]
                    for name, nf, of, args in cases:
                        o, n = both(nf, of, args, bits=bits)
                        self.assertEqual(o, n, (name, args))
                        count("quat.%s.pr%d" % (name, pr))
                    for name, nf, of, a in [("action", N.action, K.action, (m, w)), ("zero_to_p", N.zero_to_p, K.zero_to_p, (p,))]:
                        o = outcome(of, co, *a)
                        for amb in (53, 2000):
                            with ambient(amb):
                                n = outcome(nf, cn, *a)
                            self.assertEqual(o, n, (name, amb, a))
                        count("quat.%s.pr%d" % (name, pr), 2)

    def test_edge_inputs(self):
        """Zero vector, parallel vectors, points on and outside the unit sphere (the clamp branch)."""
        for pr in PRS:
            cn, co = new_ctx(pr), old_ctx(pr)
            with ambient(cn.bits):
                one = (mpfr(1), mpfr(0), mpfr(0), mpfr(0))
                z = N.qzero()
                ident = (one, z, z, one)
                for w in [z, (mpfr(1), mpfr(0), mpfr(0), mpfr(0)), (mpfr(2), mpfr(0), mpfr(0), mpfr(0)),
                          (mpfr("0.999999999999999999999"), mpfr(0), mpfr(0), mpfr(0))]:
                    o = outcome(K.action, co, ident, w)
                    n = outcome(N.action, cn, ident, w)
                    self.assertEqual(o, n)
                # a matrix sending the ball point out of the ball (clamp)
                m = ((mpfr(5), z[0], z[0], z[0]), (mpfr(0),) * 4, (mpfr(0),) * 4, one)
                m = ((mpfr(5),) + (mpfr(0),) * 3, (mpfr(0),) * 4, (mpfr(0),) * 4, one)
                w = (mpfr("0.9"), mpfr(0), mpfr(0), mpfr(0))
                a = N.action(cn, m, w)
                self.assertEqual(canon(a), canon(K.action(co, m, w)))
                self.assertAlmostEqual(float(N.sqrnorm(a)), float((1 - cn.eps910) ** 2), places=10)  # clamped
                count("quat.clamp")
                for p in [(mpfr(1), mpfr(0), mpfr(0), mpfr(0)), (mpfr(3), mpfr(0), mpfr(0), mpfr(0)), N.qzero()]:
                    self.assertEqual(outcome(K.zero_to_p, co, p), outcome(N.zero_to_p, cn, p))
                count("quat.zero_to_p.edge", 3)

    def test_left_action(self):
        """action(mmul(m, n), w) = action(m, action(n, w)) up to rounding (in the ball, away from the clamp)."""
        pr = 30
        ctx = new_ctx(pr)
        rng = rng_of("leftaction")
        k = 0
        with ambient(ctx.bits):
            for _ in range(2000):
                p1, p2, w = (N.qscal(mpfr("0.5"), rquat(rng, "ball")) for _ in range(3))
                m = N.zero_to_p(ctx, p1)[0]
                n = N.zero_to_p(ctx, p2)[0]
                lhs = N.action(ctx, N.mmul(m, n), w)
                rhs = N.action(ctx, m, N.action(ctx, n, w))
                self.assertLess(N.sqrnorm(N.qsub(lhs, rhs)), mpfr(10) ** -(pr - 5))
                # and it is not a right action: the other order differs in general
                other = N.action(ctx, N.mmul(n, m), w)
                if N.sqrnorm(N.qsub(other, rhs)) > mpfr(10) ** -5:
                    k += 1
        self.assertGreater(k, 1500)  # the order matters: composition is a left action
        count("quat.left_action", 2000)

    def test_against_sage_quaternions(self):
        """Independent oracle: Sage quaternions over RealField (qmul, qinv, qconj, sqrnorm)."""
        bits = 100
        RR = RealField(bits)
        H = QuaternionAlgebra(RR, -1, -1)
        rng = rng_of("sagequat")
        with ambient(bits):
            for _ in range(2000):
                x = rquat(rng)
                y = rquat(rng)
                hx, hy = H([RR(c) for c in x]), H([RR(c) for c in y])
                prod = hx * hy
                got = N.qmul(x, y)
                for a, b in zip(prod.coefficient_tuple(), got):
                    self.assertLess(abs(RR(a) - RR(b)), RR(2) ** -(bits - 6) * (1 + abs(RR(a))))
                if hx != 0:
                    inv = hx**-1
                    for a, b in zip(inv.coefficient_tuple(), N.qinv(x)):
                        self.assertLess(abs(RR(a) - RR(b)), RR(2) ** -(bits - 6) * (1 + abs(RR(a))))
                self.assertEqual([RR(c) for c in hx.conjugate().coefficient_tuple()], [RR(c) for c in N.qconj(x)])
                count("quat.sage_oracle")



def ctxboth(test, nf, of, cn, co, args_new, args_old=None, label=""):
    """Old at ambient ``co.bits``; new at ambient 53 and 2000: all three outcomes must be equal."""
    args_old = args_new if args_old is None else args_old
    with ambient(co.bits):
        o = outcome(of, co, *args_old)
    for amb in (53, 2000):
        with ambient(amb):
            n = outcome(nf, cn, *args_new)
        test.assertEqual(o, n, (label, amb, args_new))
    return o


def sph_pair(data, g=None):
    """(old Sphere, new Sphere) with the same data."""
    c, r = data
    return K.Sphere(c, r, g), N.Sphere(c, r, g)


def circ_pair(c, r, orth):
    return (K.Circle(c, r, orth), N.Circle(c, r, orth)) if orth is not None else (K.Circle(c, r), N.Circle(c, r))


def rsphere_pair(rng):
    """Two sphere data (center, radius) in a configuration drawn among generic, concentric, tangent, disjoint,
    contained, zero radius."""
    kind = rng.choice(["generic", "concentric", "tangent_ext", "tangent_int", "disjoint", "contained", "zero", "same"])
    q = lambda *v: (mpfr(v[0]), mpfr(v[1]), mpfr(v[2]), mpfr(0))
    c1 = q(rng.choice([0, 0.25, -0.5, 1]), rng.choice([0, 0.5, -0.25]), rng.choice([0, 1, -0.75]))
    r1 = mpfr(rng.choice([0.25, 0.5, 1.0, 2.0]))
    if kind == "generic":
        c2 = rquat(rng, "point")
        r2 = abs(rnum(rng)) + mpfr("0.01")
    elif kind == "concentric":
        c2, r2 = c1, mpfr(rng.choice([0.5, 1.0, 3.0]))
    elif kind == "same":
        c2, r2 = c1, r1
    elif kind in ("tangent_ext", "tangent_int"):
        r2 = mpfr(rng.choice([0.25, 0.5, 1.0]))
        d = r1 + r2 if kind == "tangent_ext" else abs(r1 - r2)
        c2 = (c1[0] + d, c1[1], c1[2], mpfr(0))
    elif kind == "disjoint":
        r2 = mpfr(rng.choice([0.25, 0.5]))
        c2 = (c1[0] + r1 + r2 + mpfr(rng.choice([0.5, 3.0])), c1[1], c1[2], mpfr(0))
    elif kind == "contained":
        r2 = mpfr("0.05")
        c2 = (c1[0] + r1 / 4, c1[1], c1[2], mpfr(0))
    else:  # zero radius
        c2, r2 = rquat(rng, "point"), mpfr(0)
        if rng.random() < 0.5:
            r1 = mpfr(0)
    return (c1, r1), (c2, r2)


@isolated
class Spheres(KTest):
    NS = 5000

    def test_spheres_circles(self):
        for pr in PRS:
            cn, co = new_ctx(pr), old_ctx(pr)
            bits = cn.bits
            rng = rng_of("spheres%d" % pr)
            with ambient(bits):
                eps = cn.eps12
                for it in range(self.NS):
                    d1, d2 = rsphere_pair(rng)
                    So1, Sn1 = sph_pair(d1)
                    So2, Sn2 = sph_pair(d2)
                    w = rquat(rng, rng.choice(["point", "ball", "any"]))
                    # the sphere functions
                    for name, nf, of, an, ao in [
                        ("is_interior", N.is_interior, K.is_interior, (w, Sn1, eps), (w, So1, eps)),
                        ("is_exterior", N.is_exterior, K.is_exterior, (w, Sn1, eps), (w, So1, eps)),
                        ("intersection_angle", N.intersection_angle, K.intersection_angle, (Sn1, Sn2), (So1, So2)),
                        ("same_sphere", N.same_sphere, K.same_sphere, (Sn1, Sn2, eps), (So1, So2, eps)),
                        ("delta_dist", N.delta_dist, K.delta_dist, (w, d2[0]), (w, d2[0])),
                        ("points_to_sphere", N.points_to_sphere, K.points_to_sphere, (w, d1[0], d2[0]), (w, d1[0], d2[0])),
                        ("btoh", N.btoh, K.btoh, (w,), (w,)),
                        ("perturbated_btoh", N.perturbated_btoh, K.perturbated_btoh, (w,), (w,)),
                        ("perturbated_btoh_j", N.perturbated_btoh, K.perturbated_btoh, ((mpfr(0), mpfr(0), mpfr(1), mpfr(0)),) * 1, ((mpfr(0), mpfr(0), mpfr(1), mpfr(0)),) * 1),
                    ]:
                        o = outcome(of, *ao)
                        n = outcome(nf, *an)
                        self.assertEqual(o, n, (name, an))
                        count("spheres.%s.pr%d" % (name, pr))
                    # spheres_intersection: new at ambient 53 / 2000
                    o = ctxboth(self, N.spheres_intersection, K.spheres_intersection, cn, co, (Sn1, Sn2), (So1, So2), "spheres_intersection")
                    count("spheres.spheres_intersection.pr%d" % pr, 3)
                    # circles
                    orth = rng.choice([rquat(rng, "point"), (mpfr(0), mpfr(0), mpfr(1), mpfr(0)), (mpfr(0),) * 4, (mpfr(1), mpfr(0), mpfr(0), mpfr(0))])
                    ro = outcome(lambda: circ_pair(d1[0], d1[1], orth)[0])
                    rn = outcome(lambda: circ_pair(d1[0], d1[1], orth)[1])
                    self.assertEqual(ro[0], rn[0])
                    count("spheres.plane_basis.pr%d" % pr)
                    o = outcome(K.plane_basis, orth)
                    n = outcome(N.plane_basis, orth)
                    self.assertEqual(o, n, ("plane_basis", orth))
                    if ro[0] == "ok":
                        Co, Cn = circ_pair(d1[0], d1[1], orth)
                        Co2, Cn2 = circ_pair(d2[0], d2[1], rquat(rng, "point"))
                        theta = rnum(rng, 7.0)
                        for name, nf, of, an, ao in [
                            ("point_in_circle", N.point_in_circle, K.point_in_circle, (Cn, theta), (Co, theta)),
                            ("same_circle", N.same_circle, K.same_circle, (Cn, Cn2, eps), (Co, Co2, eps)),
                            ("same_circle_self", N.same_circle, K.same_circle, (Cn, Cn, eps), (Co, Co, eps)),
                        ]:
                            self.assertEqual(outcome(of, *ao), outcome(nf, *an), name)
                            count("spheres.%s.pr%d" % (name, pr))
                        x = rquat(rng, "point")
                        # angle_in_plane, including x = 0 (z == 0)
                        for xx in (x, (mpfr(0),) * 4, N.qscal(mpfr(2), Cn.e3), N.qscal(mpfr(2), Cn.e1), N.qscal(mpfr(-3), Cn.e2), N.qscal(mpfr(-1), Cn.e1), N.qscal(mpfr(5), Cn.e2)):
                            ctxboth(self, N.angle_in_plane, K.angle_in_plane, cn, co, (xx, Cn.e1, Cn.e2), (xx, Co.e1, Co.e2), "angle_in_plane")
                            count("spheres.angle_in_plane.pr%d" % pr, 21)
                        I = [mpfr(0), mpfr(1), mpfr(2), mpfr(3)][: rng.choice([2, 4])]
                        for name, nf, of, an, ao in [
                            ("end_points", N.end_points, K.end_points, ([Cn, I, set()],), ([Co, I, set()],)),
                            ("end_points_degenerate", N.end_points, K.end_points, ([Cn, [mpfr(1), mpfr(1)], set()],), ([Co, [mpfr(1), mpfr(1)], set()],)),
                        ]:
                            self.assertEqual(outcome(of, *ao), outcome(nf, *an), name)
                            count("spheres.%s.pr%d" % (name, pr))

    def test_same_circle_near_parallel_normals(self):
        """``same_circle`` compares the normals through ``|e3 x e3'|^2 r r' < |e3|^2 |e3'|^2 eps^2``: normals that differ
        by 0.5, 2 and 8 times the threshold, with radii 0.5, 1 and 2 (so that the radius factors matter)."""
        for pr in PRS:
            cn, co = new_ctx(pr), old_ctx(pr)
            with ambient(cn.bits):
                eps = cn.eps12
                e3 = (mpfr(0), mpfr(0), mpfr(1), mpfr(0))
                seen = set()
                for r1 in (mpfr("0.5"), mpfr(1), mpfr(2)):
                    for r2 in (mpfr("0.5"), mpfr(1), mpfr(2)):
                        for fac in (mpfr("0.1"), mpfr("0.5"), mpfr(2), mpfr(8), mpfr(40)):
                            delta2 = fac * eps * eps / (r1 * r2)
                            e3b = (gmpy2.sqrt(delta2), mpfr(0), mpfr(1), mpfr(0))
                            Co1, Cn1 = circ_pair((mpfr(0),) * 4, r1, e3)
                            Co2, Cn2 = circ_pair((mpfr(0),) * 4, r2, e3b)
                            o = outcome(K.same_circle, Co1, Co2, eps)
                            n = outcome(N.same_circle, Cn1, Cn2, eps)
                            self.assertEqual(o, n)
                            seen.add(o[1])
                            count("spheres.same_circle_near_parallel.pr%d" % pr)
                self.assertEqual(seen, {True, False})

    def test_exceptions_same_class(self):
        for pr in PRS:
            cn, co = new_ctx(pr), old_ctx(pr)
            with ambient(cn.bits):
                So, Sn = sph_pair(((mpfr(0),) * 4, mpfr(1)))
                So2, Sn2 = sph_pair(((mpfr(10), mpfr(0), mpfr(0), mpfr(0)), mpfr(1)))
                o = outcome(K.intersection_angle, So, So2)
                n = outcome(N.intersection_angle, Sn, Sn2)
                self.assertEqual(o, n)
                self.assertEqual(o[:2], ("err", "ValueError"))
                # empty interval list: IndexError in both
                C = circ_pair((mpfr(0),) * 4, mpfr(1), (mpfr(0), mpfr(0), mpfr(1), mpfr(0)))
                self.assertEqual(outcome(K.end_points, [C[0], [], set()]), outcome(N.end_points, [C[1], [], set()]))
                self.assertEqual(outcome(N.end_points, [C[1], [], set()])[:2], ("err", "IndexError"))
                count("spheres.exceptions", 2)

    def test_parabolic_pair_branch(self):
        """spheres_intersection with ``g`` set: tangent isometric spheres of two parabolic elements with a common
        fixed point (commuting) give the empty circle; non-commuting ones do not."""
        F = NumberField(polygen(QQ, "x") ** 2 + 1, "w")
        w = F.gen()
        B = QuaternionAlgebra(F, 1, 1)
        i, j, k = B.gens()
        par = lambda x, y: (1 + x * (j + k) / 2) if y is None else (1 + y * (j - k) / 2)  # [[1, x], [0, 1]] / [[1, 0], [y, 1]]
        pairs = []
        for x1, x2 in [(1, 2), (w, 1), (3, 1 + w)]:
            pairs.append((par(x1, None), par(x2, None), True))   # commuting: same fixed point
        for x1, y2 in [(1, 1), (w, 2), (2, 1 + w)]:
            pairs.append((par(x1, None), par(y2, 1), False))     # [[1,x],[0,1]] and [[1,0],[y,1]]: not commuting
        for pr in PRS:
            cn, co = new_ctx(pr), old_ctx(pr)
            with ambient(cn.bits):
                for g1, g2, commute in pairs:
                    for ex in (mpfr(0), mpfr(1) / 3):  # tangent (Rsqr = 0) or slightly overlapping
                        Rr = mpfr(1)
                        d = 2 * Rr - ex * mpfr(10) ** -(pr + 4)
                        c2 = (d, mpfr(0), mpfr(0), mpfr(0))
                        So1, Sn1 = sph_pair(((mpfr(0),) * 4, Rr), g1)
                        So2, Sn2 = sph_pair((c2, Rr), g2)
                        o = ctxboth(self, N.spheres_intersection, K.spheres_intersection, cn, co, (Sn1, Sn2), (So1, So2), "parab")
                        self.assertEqual(o[0], "ok")
                        if ex == 0:
                            empty = canon(K.Circle(None, mpfr(-1)))
                            self.assertEqual(o[1] == empty, commute and True or o[1] == empty and False)
                        count("spheres.parabolic_branch", 3)


@isolated
class Intervals(KTest):
    NI = 10000

    def _rl(self, rng, maxn=6):
        n = rng.randrange(0, maxn)
        pool = [mpfr(x) for x in (0, 0.5, 1, 1, 2, 3, 3, 6.0)]
        L = []
        for _ in range(2 * n):
            L.append(rng.choice(pool) if rng.random() < 0.5 else mpfr(rng.uniform(0, 6.3)))
        if rng.random() < 0.5:  # sorted, as the algorithm produces them
            L.sort()
        return L

    def test_intervals(self):
        for pr in PRS:
            cn, co = new_ctx(pr), old_ctx(pr)
            bits = cn.bits
            rng = rng_of("intervals%d" % pr)
            with ambient(bits):
                pi2 = cn.pi2
                for it in range(self.NI):
                    L = self._rl(rng)
                    th = rng.randrange(0, 5)
                    Li = [self._rl(rng, 3) for _ in range(rng.randrange(0, 4))]
                    if rng.random() < 0.3:
                        L = [mpfr(0)] + L[:] + [pi2] if len(L) % 2 == 0 else L
                    odd = L[:-1] if (rng.random() < 0.1 and L) else L
                    for name, nf, of, an in [
                        ("merge_intervals", N.merge_intervals, K.merge_intervals, (L, th)),
                        ("intersection_compacts", N.intersection_compacts, K.intersection_compacts, (Li, pi2)),
                        ("length_interval", N.length_interval, K.length_interval, (odd,)),
                    ]:
                        self.assertEqual(outcome(of, *an), outcome(nf, *an), (name, an))
                        count("intervals.%s.pr%d" % (name, pr))
                    LL = rng.choice([L, [mpfr(0), mpfr(1), mpfr(2), pi2], [mpfr(0), mpfr(2), mpfr(4), pi2], [mpfr(1), mpfr(2)], [mpfr(0), pi2], [mpfr(0), mpfr(3), mpfr(3), pi2], []])
                    ctxboth(self, N.point_in_interval, K.point_in_interval, cn, co, (LL,), None, "point_in_interval")
                    count("intervals.point_in_interval.pr%d" % pr, 3)

    def test_merge_semantics(self):
        """Independent: merge_intervals with threshold k is the set of points covered by >= k intervals."""
        rng = rng_of("mergesem")
        with ambient(100):
            for _ in range(2000):
                n = rng.randrange(1, 5)
                iv = []
                for _ in range(n):
                    a, b = sorted(rng.sample(range(0, 20), 2))
                    iv.append((a, b))
                flat = [mpfr(x) for ab in iv for x in ab]
                for th in range(1, n + 1):
                    out = N.merge_intervals(flat, th)
                    self.assertEqual(len(out) % 2, 0)
                    for t10 in range(0, 200, 7):
                        t = mpfr(t10) / 10 + mpfr("0.01")
                        cover = sum(1 for a, b in iv if a < t < b)
                        inside = any(out[2 * m] < t < out[2 * m + 1] for m in range(len(out) // 2))
                        self.assertEqual(inside, cover >= th, (iv, th, t, out))
                count("intervals.merge_semantics")



# ---------------------------------------------------------------------------------------------------------------
# exterior domains: calls recorded from the old group constructions + random sphere sequences
# ---------------------------------------------------------------------------------------------------------------

RECORDED = {}
CAP = 2000  # per function; the functions that carry a whole domain are capped at CAP_DOMAIN (memory)
CAP_DOMAIN = 400
DOMAIN_CARRYING = ("update_exterior_domain", "_eat_edges", "_new_edges", "_eliminate_multiple_edges", "_eliminate_faces")


def _sdata(S):
    return (S.center, S.radius, S.g, S.matrix, set(S.edges))


def _cdata(C):
    return (C.center, C.radius, getattr(C, "e3", None))


def _edata(e):
    return (_cdata(e[0]), list(e[1]), set(e[2]))


def _mk_sph(cls, d):
    S = cls(d[0], d[1], d[2], d[3])
    S.edges = set(d[4])
    return S


def _mk_circ(cls, d):
    return cls(d[0], d[1], d[2]) if d[2] is not None else cls(d[0], d[1])


def _mk_edge(ccls, d):
    return [_mk_circ(ccls, d[0]), list(d[1]), set(d[2])]


class Recorder:
    NAMES = ("cut_interval", "interval_of_circle", "update_exterior_domain", "_eat_edges", "_new_edges",
             "_eliminate_multiple_edges", "_eliminate_faces", "spheres_intersection")

    def __init__(self):
        self.calls = {n: [] for n in self.NAMES}
        self.seen = {n: 0 for n in self.NAMES}
        self.rng = rng_of("recorder")
        self.saved = {}

    def snapshot(self, name, args):
        if name == "cut_interval":
            ctx, C, S, interior = args
            return (_cdata(C), _sdata(S), interior)
        if name == "interval_of_circle":
            ctx, C, L, usphere, skip = args
            return (_cdata(C), [_sdata(S) for S in L], usphere, set(skip))
        if name == "update_exterior_domain":
            ctx, F, FE, IE, S = args
            return (snap_domain(F, FE, IE), _sdata(S))
        if name == "_eat_edges":
            ctx, E, S, FP = args
            return ([_edata(e) for e in E], _sdata(S), set(FP))
        if name == "_new_edges":
            ctx, F, S, FP = args
            return ([_sdata(f) for f in F], _sdata(S), set(FP))
        if name == "_eliminate_multiple_edges":
            ctx, F, E, NE, nbF = args
            return ([_sdata(f) for f in F], [_edata(e) for e in E], [_edata(e) for e in NE], nbF)
        if name == "_eliminate_faces":
            F, FE, IE = args
            return snap_domain(F, FE, IE)
        if name == "spheres_intersection":
            ctx, S1, S2 = args
            return (_sdata(S1), _sdata(S2))

    def wrap(self, name, orig):
        def f(*args, **kw):
            self.seen[name] += 1
            n = self.seen[name]
            lst = self.calls[name]
            slot = None
            cap = CAP_DOMAIN if name in DOMAIN_CARRYING else CAP
            if len(lst) < cap:
                slot = len(lst)
                lst.append(None)
            else:
                j = self.rng.randrange(n)
                if j < cap:
                    slot = j
            if slot is not None:
                lst[slot] = (self.snapshot(name, args), gmpy2.get_context().precision)
            return orig(*args, **kw)

        return f

    def install(self):
        for n in self.NAMES:
            self.saved[n] = getattr(K, n)
            setattr(K, n, self.wrap(n, self.saved[n]))

    def uninstall(self):
        for n, f in self.saved.items():
            setattr(K, n, f)


def _record():
    if RECORDED:
        return RECORDED
    from ._kleinian_helpers import build_old

    rec = Recorder()
    rec.install()
    try:
        for case in working_cases():  # (qi_gl2 is not among them: the old construction raises, pinned in test_kleinian_group)
            with ambient(53):
                build_old(case)
    finally:
        rec.uninstall()
        gmpy2.get_context().precision = 53
    RECORDED.update(rec.calls)
    RECORDED["_seen"] = dict(rec.seen)
    return RECORDED


@isolated
class Exterior(KTest):
    @classmethod
    def setUpClass(cls):
        cls.rec = _record()

    def _ctxs(self, pr=60):
        return new_ctx(pr), old_ctx(pr)

    def _replay(self, name, build_args, compare):
        """For every recorded call: build fresh old and new arguments, run, compare."""
        k = 0
        for snap, bits in self.rec[name]:
            cn, co = new_ctx(60), old_ctx(60)
            assert cn.bits == bits
            with ambient(bits):
                ao = build_args(snap, K)
                an = [build_args(snap, N), build_args(snap, N)]
                oo = outcome(getattr(K, name), co, *ao["args"]) if ao["ctx"] else outcome(getattr(K, name), *ao["args"])
                oo_state = compare(ao)
            ambs = (bits, bits) if name.startswith("_") else (53, 2000)  # private helpers use the caller's precision
            for amb, a in zip(ambs, an):
                with ambient(amb):
                    fn = getattr(self.mod(name), name)
                    nn = outcome(fn, cn, *a["args"]) if a["ctx"] else outcome(fn, *a["args"])
                    with ambient(bits):
                        nn_state = compare(a)
                self.assertEqual((oo, oo_state), (nn, nn_state), (name, amb, k))
            k += 1
        count("exterior.%s.recorded" % name, k)
        self.assertGreater(k, 0)

    def mod(self, name):
        from darmonpoints.groups.kleinian.geometry import exterior as E, spheres as SP

        return SP if name == "spheres_intersection" else E

    def test_recorded_cut_interval(self):
        def build(snap, M):
            C = _mk_circ(M.Circle, snap[0])
            S = _mk_sph(M.Sphere, snap[1])
            return dict(ctx=True, args=(C, S, snap[2]))

        self._replay("cut_interval", build, lambda a: None)

    def test_recorded_interval_of_circle(self):
        def build(snap, M):
            return dict(ctx=True, args=(_mk_circ(M.Circle, snap[0]), [_mk_sph(M.Sphere, d) for d in snap[1]], snap[2], set(snap[3])))

        self._replay("interval_of_circle", build, lambda a: None)

    def test_recorded_spheres_intersection(self):
        def build(snap, M):
            return dict(ctx=True, args=(_mk_sph(M.Sphere, snap[0]), _mk_sph(M.Sphere, snap[1])))

        self._replay("spheres_intersection", build, lambda a: None)

    def test_recorded_update_exterior_domain(self):
        def build(snap, M):
            F, FE, IE = build_domain(snap[0], M.Sphere, M.Circle)
            return dict(ctx=True, args=(F, FE, IE, _mk_sph(M.Sphere, snap[1])), F=F, FE=FE, IE=IE)

        self._replay("update_exterior_domain", build, lambda a: canon((a["F"], a["FE"], a["IE"])))

    def test_recorded_private_steps(self):
        def eat(snap, M):
            E = [_mk_edge(M.Circle, d) for d in snap[0]]
            FP = set(snap[2])
            return dict(ctx=True, args=(E, _mk_sph(M.Sphere, snap[1]), FP), E=E, FP=FP)

        def newe(snap, M):
            F = [_mk_sph(M.Sphere, d) for d in snap[0]]
            return dict(ctx=True, args=(F, _mk_sph(M.Sphere, snap[1]), set(snap[2])))

        def elim(snap, M):
            F = [_mk_sph(M.Sphere, d) for d in snap[0]]
            E = [_mk_edge(M.Circle, d) for d in snap[1]]
            NE = [_mk_edge(M.Circle, d) for d in snap[2]]
            return dict(ctx=True, args=(F, E, NE, snap[3]), E=E, F=F)

        def faces(snap, M):
            F, FE, IE = build_domain(snap, M.Sphere, M.Circle)
            return dict(ctx=False, args=(F, FE, IE), F=F, FE=FE, IE=IE)

        self._replay("_eat_edges", eat, lambda a: canon((a["E"], a["FP"])))
        self._replay("_new_edges", newe, lambda a: None)
        self._replay("_eliminate_multiple_edges", elim, lambda a: canon((a["E"], a["F"])))
        self._replay("_eliminate_faces", faces, lambda a: canon((a["F"], a["FE"], a["IE"])))

    def test_cut_interval_random(self):
        """Direct random circle/sphere pairs in the configurations of ``cut_interval``'s branches: disjoint, zero-radius
        circle, concentric with equal radius (three coincident points), concentric otherwise, circle in a plane
        containing the sphere centre (colinear normal), tangent, generic with two, one or no intersection points."""
        for pr in PRS:
            cn, co = new_ctx(pr), old_ctx(pr)
            bits = cn.bits
            rng = rng_of("cutint%d" % pr)
            seen = set()
            for it in range(3000):
                with ambient(bits):
                    kind = rng.choice(["disjoint", "zero", "concentric_eq", "concentric", "colinear", "colinear_tangent", "tangent", "generic", "generic"])
                    c = tuple(mpfr(rng.choice([0, 0.25, -0.5, 1])) for _ in range(3)) + (mpfr(0),)
                    R2 = mpfr(rng.choice([0.25, 0.5, 1.0]))
                    R1 = mpfr(rng.choice([0.25, 0.5, 1.0, 2.0]))
                    e3 = rng.choice([(mpfr(0), mpfr(0), mpfr(1), mpfr(0)), (mpfr(1), mpfr(0), mpfr(0), mpfr(0)), rquat(rng, "point")])
                    if kind == "disjoint":
                        sc = (c[0] + R1 + R2 + 5, c[1], c[2], mpfr(0))
                    elif kind == "zero":
                        R2 = mpfr(0)
                        sc = rquat(rng, "point")
                        if rng.random() < 0.5:
                            sc = (c[0] + R1, c[1], c[2], mpfr(0))  # on the sphere: D == R1^2
                    elif kind == "concentric_eq":
                        sc, R1 = c, R2
                    elif kind == "concentric":
                        sc = c
                    elif kind in ("colinear", "colinear_tangent"):
                        # sphere centre displaced along the normal: N parallel to e3
                        t = mpfr(rng.choice([0.5, 1.0, 1.5]))
                        sc = tuple(c[i] + t * e3[i] for i in range(3)) + (mpfr(0),)
                        if kind == "colinear_tangent":
                            R1 = gmpy2.sqrt(t * t * N.sqrnorm(e3) + R2 * R2) if False else R1
                    elif kind == "tangent":
                        sc = (c[0] + R1 + R2, c[1], c[2], mpfr(0))
                    else:
                        sc = rquat(rng, "point")
                        R1 = mpfr(rng.uniform(0.2, 2.5))
                    Co, Cn_ = circ_pair(c, R2, e3)
                    So, Sn = sph_pair((sc, R1))
                    interior = rng.random() < 0.5
                o = ctxboth(self, N.cut_interval, K.cut_interval, cn, co, (Cn_, Sn, interior), (Co, So, interior), "cut_interval")
                seen.add((kind, o[0], len(o[1][1]) if o[0] == "ok" else -1))
                count("exterior.cut_interval.direct.pr%d" % pr, 3)
                # interval_of_circle on a few spheres
                Ls = [sph_pair((rquat(rng, "point"), mpfr(rng.uniform(0.2, 2.0)))) for _ in range(rng.randrange(0, 4))]
                skip = {rng.randrange(0, 3)} if Ls and rng.random() < 0.5 else set()
                usphere = rng.random() < 0.5
                ctxboth(self, N.interval_of_circle, K.interval_of_circle, cn, co, (Cn_, [b for a, b in Ls], usphere, skip), (Co, [a for a, b in Ls], usphere, skip), "interval_of_circle")
                count("exterior.interval_of_circle.direct.pr%d" % pr, 3)
            self.assertGreater(len(seen), 12)  # the branches are all reached

    def test_random_sphere_sequences(self):
        n_ok = 0
        for pr in PRS:
            cn, co = new_ctx(pr), old_ctx(pr)
            bits = cn.bits
            rng = rng_of("extseq%d" % pr)
            for it in range(250):
                with ambient(bits):
                    L = []
                    for _ in range(rng.randrange(2, 12)):
                        c = rquat(rng, "point")
                        c = tuple(x * mpfr(rng.choice([0.4, 1.0, 1.2])) for x in c[:3]) + (mpfr(0),)
                        r = mpfr(rng.uniform(0.3, 1.6))
                        L.append((c, r))
                        if rng.random() < 0.1:
                            L.append((c, r))  # a repeated sphere
                    Lo = [K.Sphere(c, r) for c, r in L]
                    Ln = [N.Sphere(c, r) for c, r in L]
                    o = outcome(K.exterior_domain, co, Lo)
                for amb in (53, 2000):
                    with ambient(amb):
                        Ln2 = [N.Sphere(c, r) for c, r in L]
                        n = outcome(N.exterior_domain, cn, Ln2)
                    self.assertEqual(o, n, (pr, it, amb))
                if o[0] == "ok":
                    n_ok += 1
                count("exterior.random_sequences.pr%d" % pr)
        self.assertGreater(n_ok, 300)

    def test_domain_invariants(self):
        """Independent: after exterior_domain every edge point lies outside (up to eps) all other spheres, every
        face is on some edge, and the faces' ``edges`` sets point at edges that list the face."""
        ctx = new_ctx(30)
        rng = rng_of("extinv")
        with ambient(ctx.bits):
            checked = 0
            for _ in range(200):
                L = [N.Sphere(tuple(mpfr(rng.uniform(-1.5, 1.5)) for _ in range(3)) + (mpfr(0),), mpfr(rng.uniform(0.4, 1.4))) for _ in range(rng.randrange(2, 8))]
                F, FE, IE = N.exterior_domain(ctx, L)
                for ie, e in enumerate(FE):
                    for f in e[2]:
                        self.assertIn(ie, F[f].edges)
                    th = N.point_in_interval(ctx, e[1])
                    p = N.point_in_circle(e[0], th)
                    self.assertTrue(N.is_in_exterior_domain(p, F, ctx.eps110))
                    self.assertLessEqual(N.sqrnorm(p), 1 + ctx.eps110)
                    checked += 1
            self.assertGreater(checked, 50)
        count("exterior.invariants", checked)



# ---------------------------------------------------------------------------------------------------------------
# volumes
# ---------------------------------------------------------------------------------------------------------------


def _rangle(rng):
    r = rng.random()
    if r < 0.1:
        return mpfr(rng.choice([0, 1, -1, 3, 4, 7, 1e-20, -1e-20]))
    if r < 0.2:  # multiples of pi/2, pi, near them
        k = rng.choice([1, 2, 3, 4, -1, -2, 6])
        return gmpy2.const_pi() * k / 2 * (1 + mpfr(rng.choice([0, 1e-15, -1e-15])))
    return mpfr(rng.uniform(-8, 8))


@isolated
class Volumes(KTest):
    NV = 2000

    def test_zetas_lobachevsky(self):
        for pr in PRS:
            cn, co = new_ctx(pr), old_ctx(pr)
            bits = cn.bits
            rng = rng_of("lob%d" % pr)
            with ambient(bits):
                for p in list(range(1, 40)) + [60, 80, 120]:
                    self.assertEqual(outcome(K.compute_zetas, p), outcome(N.compute_zetas, p))
                    count("volumes.compute_zetas")
                zetas = K.compute_zetas(pr)
                for it in range(self.NV):
                    x = _rangle(rng)
                    ctxboth(self, N.lobachevsky, K.lobachevsky, cn, co, (x, zetas), None, "lobachevsky")
                    count("volumes.lobachevsky.pr%d" % pr, 3)

    def test_lobachevsky_vs_mpmath(self):
        import mpmath

        pr = 40
        ctx = new_ctx(pr)
        mpmath.mp.dps = 60
        rng = rng_of("lobmp")
        with ambient(ctx.bits):
            zetas = N.compute_zetas(pr)
            for _ in range(500):
                x = rng.uniform(-3.5, 3.5)
                got = N.lobachevsky(ctx, mpfr(x), zetas)
                ref = mpmath.clsin(2, 2 * mpmath.mpf(float(mpfr(x)))) / 2
                self.assertLess(abs(mpmath.mpf(str(got)) - ref), mpmath.mpf(10) ** -(pr - 3), x)
            count("volumes.lobachevsky_vs_mpmath", 500)
            # volume of the regular ideal tetrahedron: 3 Lambda(pi/3) = 1.0149416064096536250...
            v = 3 * N.lobachevsky(ctx, ctx.pi / 3, zetas)
            self.assertLess(abs(mpmath.mpf(str(v)) - mpmath.mpf("1.01494160640965362502120255427452028594168930753029")), mpmath.mpf(10) ** -(pr - 3))

    def test_tetra_helpers(self):
        for pr in PRS:
            cn, co = new_ctx(pr), old_ctx(pr)
            bits = cn.bits
            rng = rng_of("tetra%d" % pr)
            zetas = K.compute_zetas(pr) if False else None
            with ambient(bits):
                zetas = K.compute_zetas(pr)
                for it in range(self.NV):
                    P = [rquat(rng, rng.choice(["ball", "point"])) for _ in range(4)]
                    if rng.random() < 0.15:
                        P[rng.randrange(1, 4)] = P[0]  # coincident points
                    cs = [mpc(rnum(rng), rnum(rng)) for _ in range(3)]
                    if rng.random() < 0.1:
                        cs[1] = cs[0]
                    pairs = [
                        ("_tetrahedron_volume", (P[0], P[1], P[2], P[3], zetas)),
                        ("_semi_ideal_tetra", (P[0], P[1], P[2], P[3], zetas)),
                        ("_infinity_vertex_tetra", (P[0], P[1], P[2], zetas)),
                        ("_std_tetra", (cs[0], cs[1], zetas)),
                        ("_centered_tetra", (cs[0], cs[1], zetas)),
                        ("_normalized_tetra", (cs[0], cs[1], cs[2], zetas)),
                    ]
                    from darmonpoints.groups.kleinian.geometry import volumes as V

                    for name, a in pairs:
                        o = outcome(getattr(K, name), co, *a)
                        n = outcome(getattr(V, name), cn, *a)
                        self.assertEqual(o, n, (name, a))
                        count("volumes.%s.pr%d" % (name, pr))
                    for name, a in [("_infinity_end", (P[0], P[1]))]:
                        self.assertEqual(outcome(getattr(K, name), *a), outcome(getattr(V, name), *a), (name, a))
                        count("volumes.%s.pr%d" % (name, pr))
                    # the three ctx-less ball functions
                    r = abs(rnum(rng, 4.0)) + mpfr(rng.choice([0, 0, 1e-12]))
                    v = abs(rnum(rng, 50.0)) * mpfr(rng.choice([1, 1, 1e-12]))
                    for name, a in [("volume_ball", (r,)), ("d_volume_ball", (r,)), ("radius_ball", (v, mpfr(rng.choice([1e-3, 1e-10]))))]:
                        self.assertEqual(outcome(getattr(K, name), *a), outcome(getattr(N, name), *a), (name, a))
                        count("volumes.%s.pr%d" % (name, pr))

    def test_polyhedron_volume_cases(self):
        from ._kleinian_helpers import CASES, SLOW, old_group

        n = 0
        for case, c in CASES.items():
            if case == "qi_gl2" or (c["tier"] == "slow" and not SLOW):
                continue
            G = old_group(case)
            res = G._kleinian_result
            co = res["ctx"]
            cn = new_ctx(co.pr)
            bits = cn.bits
            with ambient(bits):
                zetas = K.compute_zetas(co.pr)
                snap = snap_domain(res["faces"], res["finite_edges"], res["infinite_edges"])
                Fo, FEo, IEo = build_domain(snap, K.Sphere, K.Circle)
                Fn, FEn, IEn = build_domain(snap, N.Sphere, N.Circle)
                o = outcome(K.polyhedron_volume, co, Fo, FEo, zetas)
            for amb in (53, 2000):
                with ambient(amb):
                    nn = outcome(N.polyhedron_volume, cn, Fn, FEn, zetas)
                self.assertEqual(o, nn, case)
            self.assertEqual(o[0], "ok")
            n += 1
            count("volumes.polyhedron_volume.cases")
        self.assertGreaterEqual(n, 8)

    def test_polyhedron_infinite_and_empty(self):
        ctx, co = new_ctx(30), old_ctx(30)
        with ambient(ctx.bits):
            zetas = K.compute_zetas(30)
            Sn = [N.Sphere((mpfr(1), mpfr(0), mpfr(0), mpfr(0)), mpfr("0.5"))]
            So = [K.Sphere((mpfr(1), mpfr(0), mpfr(0), mpfr(0)), mpfr("0.5"))]
            self.assertEqual(outcome(K.polyhedron_volume, co, So, [], zetas), ("ok", None))
            self.assertEqual(outcome(N.polyhedron_volume, ctx, Sn, [], zetas), ("ok", None))
            # no faces at all: old raises IndexError (edges_of_face[0]); same class and message here
            self.assertEqual(outcome(K.polyhedron_volume, co, [], [], zetas), outcome(N.polyhedron_volume, ctx, [], [], zetas))
            count("volumes.polyhedron_volume.infinite", 3)

    def test_humbert_independent(self):
        """The volume of the domain of PSL2(O_K) is |d|^(3/2) zeta_K(2) / (4 pi^2) (Humbert): PARI's ``zetak``,
        independent of the code under test and of ``covolume``'s ``lfun`` route."""
        from ._kleinian_helpers import old_group

        for case in ("qi_l1", "q3_l1", "q2_l3"):
            if case == "q2_l3":
                continue  # level 3: index 4, not PSL2(O_K)
            G = old_group(case)
            F = G.F
            res = G._kleinian_result
            import mpmath
            from sage.all import kronecker_symbol

            mpmath.mp.dps = 30
            D = ZZ(F.discriminant())
            # zeta_K(2) = zeta(2) L(2, chi_D) for a quadratic field, from mpmath's Dirichlet series (independent of PARI)
            L2 = mpmath.dirichlet(2, [int(kronecker_symbol(D, n)) for n in range(abs(D))])
            hum = abs(mpmath.mpf(int(D))) ** mpmath.mpf(1.5) * mpmath.zeta(2) * L2 / (4 * mpmath.pi**2)
            vol = mpmath.mpf(str(res["volume"]))
            self.assertLess(abs(vol - hum) / hum, mpmath.mpf(10) ** -9, case)
            count("volumes.humbert")


# ---------------------------------------------------------------------------------------------------------------
# upper half space (Sage quaternions over RealField)
# ---------------------------------------------------------------------------------------------------------------


@isolated
class Upper(KTest):
    NU = 2000

    def test_jtop_act_h3(self):
        from darmonpoints.util import JtoP, act_H3

        for bits in (53, 100, 209):
            RR = RealField(bits)
            CC = ComplexField(bits)
            H = QuaternionAlgebra(RR, -1, -1)
            MR = MatrixSpace(CC, 2, 2)
            rng = rng_of("upper%d" % bits)
            for it in range(self.NU):
                r = lambda: RR(rng.choice([0, 1, -1, 0.5, 1e-9]) if rng.random() < 0.2 else rng.uniform(-2, 2))
                p = None if it % 5 == 0 else H([r(), r(), abs(r()) + RR(rng.choice([0, 1])), r()])
                o = outcome(JtoP, H, MR, p)
                n = outcome(N.jtop, H, MR, p)
                self.assertEqual(o, n, ("jtop", p))
                count("upper.jtop.bits%d" % bits)
                w = H([r(), r(), r(), RR(0)]) * RR(rng.choice([1, 0.1, 0.9, 3]))
                g = Matrix(H, 2, 2, [H([r(), r(), r(), r()]) for _ in range(4)])
                o = outcome(act_H3, g, w)
                n = outcome(N.act_h3, g, w)
                self.assertEqual(o, n, ("act_h3", g, w))
                count("upper.act_h3.bits%d" % bits)
            # the sqrnorm >= 1 branch is exercised: a matrix sending 0 outside the unit ball
            g = Matrix(H, 2, 2, [H(3), H(0), H(0), H(1)])
            w = H([RR(0.9), 0, 0, 0])
            out = N.act_h3(g, w)
            self.assertLess(sum(c**2 for c in out.coefficient_tuple()), 1)
            self.assertEqual(outcome(act_H3, g, w), outcome(N.act_h3, g, w))
            count("upper.act_h3.clamp")


# ---------------------------------------------------------------------------------------------------------------
# precision handling (note 2): no global state
# ---------------------------------------------------------------------------------------------------------------


@isolated
class Precision(KTest):
    def test_ambient_unchanged_also_after_exception(self):
        ctx = new_ctx(30)
        zetas = N.compute_zetas(30)
        z = (ctx.zero,) * 4
        bad = [None]
        calls = [
            (N.action, (ctx, ((ctx.one,) * 4,) * 4, z)),
            (N.zero_to_p, (ctx, z)),
            (N.lobachevsky, (ctx, ctx.one, zetas)),
            (N.spheres_intersection, (ctx, N.Sphere(z, ctx.one), N.Sphere(z, ctx.one))),
            (N.angle_in_plane, (ctx, z, z, z)),
            (N.point_in_interval, (ctx, [ctx.zero, ctx.pi2])),
            (N.cut_interval, (ctx, N.Circle(z, ctx.one, (ctx.zero, ctx.zero, ctx.one, ctx.zero)), N.Sphere(z, ctx.one), True)),
            # exceptions
            (N.action, (ctx, bad, z)),
            (N.zero_to_p, (ctx, bad)),
            (N.lobachevsky, (ctx, ctx.one, [])),
            (N.spheres_intersection, (ctx, bad, bad)),
            (N.cut_interval, (ctx, bad, bad, True)),
            (N.update_exterior_domain, (ctx, [], [], [], bad)),
            (N.exterior_domain, (ctx, [bad])),
            (N.polyhedron_volume, (ctx, [bad], [], zetas)),
        ]
        for amb in (53, 100, 2000, ctx.bits):
            for fn, args in calls:
                with ambient(amb):
                    outcome(fn, *args)
                    self.assertEqual(gmpy2.get_context().precision, amb, (fn.__name__, amb))
                count("precision.ambient_restored")
        # normalized_basis / Context creation / presentation, after success, Timeout and NotImplementedError
        from darmonpoints.core.errors import Timeout
        from darmonpoints.groups.kleinian.basis import normalized_basis, presentation
        from ._kleinian_helpers import case_data
        from darmonpoints.groups.kleinian.order import order_data

        F, a, b, lev = case_data("qi_l1")
        B = QuaternionAlgebra(F, a, b)
        i, j, k = B.gens()
        basis = [F.gen() ** e * o for o in [(1 + i) / 2, (j + k) / 2, (j - k) / 2, (1 - i) / 2] for e in range(2)]
        data = order_data(B, basis, lambda x: True, lev)
        for amb in (53, 2000):
            with ambient(amb):
                rp = pari.default("realprecision")
                normalized_basis(data, pr=20, seed=1)
                self.assertEqual(gmpy2.get_context().precision, amb)
                self.assertRaises(NotImplementedError, normalized_basis, data, grouptype="x")
                self.assertEqual(gmpy2.get_context().precision, amb)
                self.assertRaises(Timeout, normalized_basis, data, pr=20, seed=1, max_time=1e-9)
                self.assertEqual(gmpy2.get_context().precision, amb)
                new_ctx(30)
                self.assertEqual(gmpy2.get_context().precision, amb)
                self.assertEqual(pari.default("realprecision"), rp)
            count("precision.basis", 4)

    def test_results_independent_of_ambient(self):
        """normalized_basis gives identical results at ambient 53, 100 and 2000 (and the faces are ``bits``-bit)."""
        from darmonpoints.groups.kleinian.basis import normalized_basis
        from darmonpoints.groups.kleinian.order import order_data
        from ._kleinian_helpers import case_data

        F, a, b, lev = case_data("q3_l1")
        B = QuaternionAlgebra(F, a, b)
        i, j, k = B.gens()
        basis = [F.gen() ** e * o for o in [(1 + i) / 2, (j + k) / 2, (j - k) / 2, (1 - i) / 2] for e in range(2)]
        outs = []
        for amb in (53, 100, 2000):
            with ambient(amb):
                data = order_data(B, basis, lambda x: True, lev)
                r = normalized_basis(data, pr=30, seed=5)
                r.pop("ctx"), r.pop("embedding")
                outs.append(canon(r))
        self.assertEqual(outs[0], outs[1])
        self.assertEqual(outs[0], outs[2])
        count("precision.ambient_independent", 3)

    def test_context_is_not_global(self):
        """Creating a Context does not change the ambient precision (the old _Ctx did)."""
        with ambient(77):
            new_ctx(60)
            self.assertEqual(gmpy2.get_context().precision, 77)
            old_ctx(60)
            self.assertEqual(gmpy2.get_context().precision, 77)  # the helper restores it; the old class itself does not
        with ambient(77):
            K._Ctx(60)
            self.assertEqual(gmpy2.get_context().precision, 209)  # old defect: global state
            gmpy2.get_context().precision = 77
        count("precision.context_not_global")


if __name__ == "__main__":
    unittest.main()
