"""groups.kleinian.order against ``kleinian.py`` and ``ArithGroup_nf_kleinian._kleinian_order_data``: the order data,
the embedding into M_2(H), isometric spheres, ``reduce_point`` and ``reduce_element``, on the Magma-free cases (the
M_2 cases are named by their level: ``qi_l1pi`` is level (1+i) above 2, ``q3_lsq`` is (2w-1) above 3, ...)."""
import itertools
import unittest

import gmpy2
import sage.all  # noqa: F401
from gmpy2 import mpc, mpfr
from sage.all import ComplexField, NumberField, QQ, QuaternionAlgebra, ZZ, polygen

from darmonpoints.groups.kleinian import geometry as N
from darmonpoints.groups.kleinian import order as NO

from ._kleinian_helpers import (
    KTest,
    isolated,
    prime_caches,
    CASES,
    SEED,
    ambient,
    canon,
    case_data,
    case_elements,
    count,
    dump_counts,
    release_caches,
    new_ctx,
    old_ctx,
    old_group,
    old_module,
    outcome,
    rng_of,
    working_cases,
)

K = old_module()


def setUpModule():
    prime_caches(False)


def tearDownModule():
    dump_counts("test_kleinian_order")
    release_caches()


def old_data(G):
    center = [QQ(1) / 3, QQ(-1) / 2, QQ(17) / 5]
    return G._kleinian_order_data(center), center


def new_data(G, center, QA=True):
    return NO.order_data(G.B, G._get_O_basis(), G._is_in_order, G.level, QA=G._QA, O_mat=G._O_mat, center=center)


def same_order_data(t, od, nd, rng, bits=100):
    t.assertEqual(od.basis, nd.basis)
    t.assertEqual(od.center, nd.center)
    t.assertEqual(od.is_maximal(), nd.is_maximal())
    t.assertEqual(od.discriminant_norm(), nd.discriminant_norm())
    t.assertEqual(od.ramified_primes_norms(), nd.ramified_primes_norms())
    t.assertEqual(repr(od.complex_place(bits)), repr(nd.complex_place(bits)))
    B = od.B
    for _ in range(40):
        member = sum((rng.randrange(-3, 4) * b for b in od.basis), B(0))
        nonmember = member / rng.choice([2, 3, 5]) + B(rng.choice([QQ(1) / 3, QQ(1) / 2]))
        for x in (member, nonmember, B(0), B(1), B(QQ(1) / 2)):
            t.assertEqual(bool(od.contains(x)), bool(nd.contains(x)), x)
            count("order.contains")
    if not od.is_maximal():
        same_order_data(t, od.maximal, nd.maximal, rng, bits)


@isolated
class OrderDataTests(KTest):
    def test_order_data_every_case(self):
        for case in working_cases():
            G = old_group(case)
            od, center = old_data(G)
            nd = new_data(G, center)
            same_order_data(self, od, nd, rng_of("od" + case))
            # without ``center`` (the default, which is the center ``old_data`` passes)
            nd2 = NO.order_data(G.B, G._get_O_basis(), G._is_in_order, G.level, QA=G._QA, O_mat=G._O_mat)
            self.assertEqual(nd2.center, od.center)
            count("order.order_data.cases")

    def test_order_data_non_default_center(self):
        """The center reaches the order data, also that of the maximal order of a non-maximal order."""
        center = [QQ(1) / 5, QQ(1) / 7, QQ(2)]
        for case in ("qi_l3", "q3_lsq", "d7_eich3", "qi_l1"):
            G = old_group(case)
            od = G._kleinian_order_data(center)
            nd = new_data(G, center)
            same_order_data(self, od, nd, rng_of("odc" + case))
            self.assertEqual(nd.center[:3], center, case)
            if not nd.is_maximal():
                self.assertEqual(nd.maximal.center[:3], center, case)
            count("order.order_data.non_default_center")

    def test_maximality_decision(self):
        """QA branch: |det(O_mat)| = 1; M_2 branch: level = (1). The Eichler order of the division algebra is
        non-maximal, the maximal order is not."""
        for case, expect in [("d7", True), ("d7_eich3", False), ("qi_l1", True), ("qi_l3", False), ("q3_lsq", False), ("cubic", True)]:
            G = old_group(case)
            nd = new_data(G, [QQ(1) / 3, QQ(-1) / 2, QQ(17) / 5])
            self.assertEqual(nd.is_maximal(), expect, case)
            self.assertEqual(old_data(G)[0].is_maximal(), expect, case)
            count("order.maximality")

    def test_errors_same(self):
        x = polygen(QQ, "x")
        for pol, ab in [(x**2 - 2, (-1, -1)), (x**3 - 2, (1, 1)), (x**2 + 1, (-1, -1)), (x**4 + 1, (1, 1)), (x**3 + x + 1, (1, 1)), (x**2 + 3, (1, 1))]:
            F = NumberField(pol, "w")
            B = QuaternionAlgebra(F, F(ab[0]), F(ab[1]))
            o = outcome(K.KleinianOrderData, B, [], None)
            n = outcome(NO.OrderData, B, [], None)
            if o[0] == "err":
                self.assertEqual(o, n, pol)
            else:
                self.assertEqual(n[0], "ok")
            count("order.errors")
        # at least one of each error kind occurs
        F = NumberField(x**2 - 2, "w")
        B = QuaternionAlgebra(F, -1, -1)
        self.assertEqual(outcome(NO.OrderData, B, [], None), ("err", "ValueError", "The base field must have exactly one complex place"))
        F = NumberField(x**2 + 1, "w")
        B = QuaternionAlgebra(F, 1, 1)
        self.assertEqual(outcome(NO.OrderData, B, [], None)[0], "ok")
        F = NumberField(x**3 - 2, "c")
        B = QuaternionAlgebra(F, 1, 1)  # M_2 over a field with a real place: not ramified there
        self.assertEqual(outcome(NO.OrderData, B, [], None), ("err", "ValueError", "The algebra must be ramified at all the real places"))
        self.assertEqual(outcome(K.KleinianOrderData, B, [], None), outcome(NO.OrderData, B, [], None))


@isolated
class EmbeddingTests(KTest):
    NEL = 200

    def _setup(self, case):
        G = old_group(case)
        od, center = old_data(G)
        nd = new_data(G, center)
        co = old_ctx(G._kleinian_result["ctx"].pr)
        cn = new_ctx(co.pr)
        with ambient(cn.bits):
            eo = K._Embedding(co, od)
        return G, od, nd, co, cn, eo, NO.Embedding(cn, nd)

    def test_embedding_matrices(self):
        for case in working_cases():
            G, od, nd, co, cn, eo, en = self._setup(case)
            bits = cn.bits
            # constants
            with ambient(bits):
                for a in ("sa", "bb", "bsa", "P", "Pinv"):
                    self.assertEqual(canon(getattr(eo, a)), canon(getattr(en, a)), (case, a))
                self.assertEqual(repr(eo.vC), repr(en.vC))
                self.assertEqual([repr(v) for v in eo.real_places], [repr(v) for v in en.real_places])
            rng = rng_of("emb" + case)
            els = case_elements(G, rng, self.NEL)
            self.assertGreaterEqual(len(els), self.NEL)
            for x in els:
                for normalize in (True, False):
                    with ambient(bits):
                        o1 = outcome(eo.matrix, x, normalize)
                        o2 = outcome(eo.complex_matrix, x, normalize)
                    for amb in (53, 2000):
                        with ambient(amb):
                            n1 = outcome(en.matrix, x, normalize)
                            n2 = outcome(en.complex_matrix, x, normalize)
                            self.assertEqual(gmpy2.get_context().precision, amb)
                        self.assertEqual((o1, o2), (n1, n2), (case, x, normalize, amb))
                    count("embedding.matrix.%s" % case, 2)
            # zero element (non-invertible), and the cache
            zero = G.B(0)
            with ambient(bits):
                self.assertEqual(outcome(eo.complex_matrix, zero, True), outcome(en.complex_matrix, zero, True))
            self.assertIs(en.matrix(els[1]), en.matrix(els[1]))

    def test_cmatrix_to_ball(self):
        rng = rng_of("cmat")
        for pr in (20, 60):
            bits = new_ctx(pr).bits
            with ambient(bits):
                for _ in range(2000):
                    m = tuple(mpc(mpfr(rng.uniform(-2, 2)), mpfr(rng.choice([0, rng.uniform(-2, 2)]))) for _ in range(4))
                    self.assertEqual(outcome(K.cmatrix_to_ball, m), outcome(NO.cmatrix_to_ball, m))
                    count("embedding.cmatrix_to_ball")

    def test_cmatrix_to_ball_is_isometry_action(self):
        """Independent: for a matrix of SL2(C) the ball matrix moves points as the upper half space matrix does, up
        to the Cayley map (the point j goes to j through the identity, and the action composes)."""
        pr = 30
        ctx = new_ctx(pr)
        rng = rng_of("cmat2")
        with ambient(ctx.bits):
            for _ in range(300):
                a, b, c = (mpc(mpfr(rng.uniform(-1, 1)), mpfr(rng.uniform(-1, 1))) for _ in range(3))
                if abs(a) < 0.3:
                    a = a + mpc(1, 0)
                d = (1 + b * c) / a
                m, n = (a, b, c, d), (d, b, c, a)
                M, Nn = NO.cmatrix_to_ball(m), NO.cmatrix_to_ball(n)
                w = N.qscal(mpfr("0.3"), (mpfr(rng.uniform(-1, 1)), mpfr(rng.uniform(-1, 1)), mpfr(rng.uniform(-1, 1)), mpfr(0)))
                lhs = N.action(ctx, N.mmul(M, Nn), w)
                rhs = N.action(ctx, M, N.action(ctx, Nn, w))
                self.assertLess(N.sqrnorm(N.qsub(lhs, rhs)), mpfr(10) ** -(pr - 6))
        count("embedding.cmatrix_action", 300)

    def test_isometric_sphere_and_reduction(self):
        for case in working_cases():
            G, od, nd, co, cn, eo, en = self._setup(case)
            bits = cn.bits
            res = G._kleinian_result
            rng = rng_of("red" + case)
            els = case_elements(G, rng, self.NEL)
            # old faces -> boundary on both sides
            def boundary(M):
                out = []
                for f in res["faces"]:
                    S = M.Sphere(f.center, f.radius, f.g, f.matrix)
                    out.append(S)
                return out

            with ambient(bits):
                bo, bn = boundary(K), boundary(N)
            n_err = 0
            for x in els:
                with ambient(bits):
                    o = outcome(K.isometric_sphere, eo, x)
                for amb in (53, 2000):
                    with ambient(amb):
                        n = outcome(NO.isometric_sphere, en, x)
                    self.assertEqual(o, n, (case, "isometric_sphere", x))
                if o[0] == "err":
                    self.assertEqual(o[1:], ("ValueError", "This element has no isometric sphere."))
                    n_err += 1
                count("embedding.isometric_sphere.%s" % case, 2)
            # parabolic / scalar elements give the error in M_2 cases
            if G.B.invariants() == (1, 1):
                self.assertGreater(n_err, 0, case)
            # reduce_point and reduce_element: all (word, evaluate) combinations, z default and random
            for x in els:
                z = None if rng.random() < 0.5 else (mpfr(rng.uniform(-0.3, 0.3)), mpfr(rng.uniform(-0.3, 0.3)), mpfr(rng.uniform(-0.3, 0.3)), mpfr(0))
                for word, evaluate in itertools.product((True, False), repeat=2):
                    with ambient(bits):
                        o = outcome(K.reduce_element, co, eo, x, bo, z, word, evaluate)
                    for amb in (53, 2000):
                        with ambient(amb):
                            n = outcome(NO.reduce_element, cn, en, x, bn, z, word, evaluate)
                        self.assertEqual(o, n, (case, "reduce_element", x, word, evaluate, amb))
                    count("reduction.reduce_element.%s" % case, 2)
                # reduce_point from a random point of the ball
                p = (mpfr(rng.uniform(-0.9, 0.9)), mpfr(rng.uniform(-0.4, 0.4)), mpfr(rng.uniform(-0.4, 0.4)), mpfr(0))
                if N.sqrnorm(p) < 0.95:
                    for word, evaluate in itertools.product((True, False), repeat=2):
                        with ambient(bits):
                            o = outcome(K.reduce_point, co, eo, p, bo, word, evaluate)
                        with ambient(53):
                            n = outcome(NO.reduce_point, cn, en, p, bn, word, evaluate)
                        self.assertEqual(o, n, (case, "reduce_point", p, word, evaluate))
                        count("reduction.reduce_point.%s" % case)
            # independent: the reduced point of g*0 lies in the exterior domain, and delta*gamma reaches it
            with ambient(bits):
                for x in [e for e in els if e.reduced_norm() == 1][:40]:
                    dw, delta, z1, length = NO.reduce_element(cn, en, x, bn)
                    self.assertTrue(N.is_in_exterior_domain(z1, bn, cn.eps110), case)
                    # delta * gamma maps 0 to z1 (up to rounding)
                    zz = N.action(cn, en.matrix(delta * x), N.qzero())
                    self.assertLess(N.sqrnorm(N.qsub(zz, z1)), mpfr(10) ** -(cn.pr - 8), (case, x))
                count("reduction.independent.%s" % case, 40)


if __name__ == "__main__":
    unittest.main()
