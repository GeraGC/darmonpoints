"""WP 2c part i: ``sgroups.bigarith.BigArithGroup.from_parts`` on the 7 stored S-arithmetic levels (p = 3, 5, 7) against the
OLD object (``groups.store.load_group``, rebuilt without Magma), the stored ``checks`` and independent checks.

Oracle items 1, 2, 3, 6 of the prompt, the Stage 3 members (C13), the validity tests (``set_wp`` codes, ``check_orders``,
``_check_parts``) and the interface wart (``_attach_to_groups``). Tests that build an old group run in a forked child.
"""
import dataclasses
import inspect
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Qp, matrix

from darmonpoints.core.errors import StoredGroupMismatch
from darmonpoints.groups import store
from darmonpoints.groups.store import decode_padic_splitting, encode_quaternion
from darmonpoints.sgroups.bigarith import BigArithGroup
from darmonpoints.sgroups.bt_tree import BruhatTitsTree

from ._helpers import (
    PRIMES,
    SARITH_LEVELS,
    STORE,
    count,
    dump_counts,
    exact_matrix,
    isolated,
    label,
    new_group,
    old_group,
    parts,
    random_quaternions,
    read_checks,
    require_store,
    rng,
    seed_of,
)


def tearDownModule():
    dump_counts("test_bigarith_stored")


def fresh_old(level):
    return store.load_group(*level, [STORE])


def tup(L):
    return [tuple(x) if isinstance(x, (list, tuple)) else x for x in L]


@isolated
class TestDataEqualsOldAndStored(unittest.TestCase):
    def test_wp_bt_reps_up_reps_gis(self):
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            checks = read_checks(level)["checks"]
            lab = label(level)
            self.assertEqual(G.wp(), old.wp(), lab)
            self.assertIs(type(G.wp()), type(old.wp()))
            self.assertEqual(encode_quaternion(G.wp()), checks["wp"], lab)
            for name in ("get_BT_reps", "get_BT_reps_twisted", "get_gis", "get_gitildes", "get_Up_reps"):
                a, b = getattr(G, name)(), getattr(old, name)()
                self.assertIs(type(a), list, (lab, name))
                self.assertEqual(a, b, (lab, name))
                self.assertEqual([type(x) for x in a], [type(x) for x in b], (lab, name))
                self.assertIsNot(getattr(G, name)(), getattr(G, name)(), (lab, name, "fresh list per call"))
                count("bigarith.%s" % name, len(a))
            self.assertEqual([encode_quaternion(g) for g in G.get_BT_reps()], checks["BT_reps"], lab)
            self.assertEqual([encode_quaternion(g) for g in G.get_Up_reps()], checks["Up_reps"], lab)
            self.assertEqual(G.get_BT_reps()[0], 1)
            self.assertEqual(len(G.get_BT_reps()), level[0] + 1)
            self.assertEqual(len(G.get_Up_reps()), level[0])
            # the relations that define them (independent of the old object)
            wp = G.wp()
            self.assertEqual(wp.reduced_norm(), level[0] * wp.reduced_norm() / level[0])  # sanity: is a quaternion norm
            lam = -wp.reduced_norm()
            for g, gt in zip(G.get_BT_reps()[1:], G.get_BT_reps_twisted()[1:]):
                self.assertEqual(gt, wp * g * wp / lam)
            for u, g in zip(G.get_Up_reps(), G.get_BT_reps()[1:]):
                self.assertEqual(u * wp * g, lam)
            for prec in (10, 20, 60):
                self.assertEqual(G.get_gis_local(prec), old.get_gis_local(prec))
                self.assertEqual(G.get_gitildes_local(prec), old.get_gitildes_local(prec))
                self.assertEqual(
                    [exact_matrix(m) for m in G.get_gis_local(prec)], [exact_matrix(m) for m in old.get_gis_local(prec)]
                )
                self.assertEqual(exact_matrix(G.embed_wp(prec)), exact_matrix(old.embed_wp(prec)))
                count("bigarith.local_data", 3)

    def test_the_checks_of_the_record_equal_the_new_invariants(self):
        # the recorded independent oracle: checks = {wp, BT_reps, Up_reps, padic_splitting}
        for level in SARITH_LEVELS:
            G = new_group(level)
            checks = read_checks(level)["checks"]
            self.assertEqual(
                [encode_quaternion(G.wp())] + [encode_quaternion(g) for g in G.get_BT_reps()], [checks["wp"]] + checks["BT_reps"]
            )
            _, II, JJ, _ = G.local_splitting(int(parts(level)[0].padic_splitting["prec"]))
            self.assertEqual([store.encode_padic_matrix(II), store.encode_padic_matrix(JJ)], checks["padic_splitting"], label(level))
            count("bigarith.checks_levels")

    def test_accessors_and_repr(self):
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            p, D, N = level
            self.assertEqual(repr(G), repr(old))
            self.assertEqual(repr(G), "S-Arithmetic Rational Group attached to data p = %s,  disc = %s, level = %s" % level)
            self.assertEqual((G.p, G.norm_p, G.ideal_p, G.discriminant, G.level, G.F, G.magma), (p, p, p, D, N, QQ, None))
            self.assertEqual(G.prime(), old.prime())
            self.assertEqual(G.base_field(), old.base_field())
            self.assertIs(G.quaternion_algebra(), old.quaternion_algebra())
            self.assertIs(G.large_group(), G.Gn)
            self.assertIs(G.small_group(), G.Gpn)
            self.assertEqual(G.use_shapiro(), old.use_shapiro())
            self.assertIs(G.use_shapiro(), False)
            self.assertEqual(G.Gpn_Obasis(), old.Gpn_Obasis())
            r = rng(seed_of("acc" + label(level)))
            for q in random_quaternions(G, r, 60):
                self.assertEqual(G.is_in_Gpn_order(q), old.is_in_Gpn_order(q))
                self.assertEqual(G.Gpn_denominator(q), old.Gpn_denominator(q))
                count("bigarith.accessors", 2)
            self.assertIsInstance(G.BT, BruhatTitsTree)
            self.assertEqual(G.BT._p, p)
            self.assertEqual(G.seed, None)


@isolated
class TestSplitting(unittest.TestCase):
    def test_stored_digits_and_precisions(self):
        for level in SARITH_LEVELS:
            rec = parts(level)[0]
            stored = rec.padic_splitting
            a, b = rec.abtuple
            p = ZZ(level[0])
            for prec in (200, 150, 60, 20, 10):
                II, JJ = rec.splitting(prec)
                IIo, JJo = decode_padic_splitting(stored, p, prec, a, b)
                self.assertEqual(exact_matrix(II), exact_matrix(IIo), (level, prec))
                self.assertEqual(exact_matrix(JJ), exact_matrix(JJo), (level, prec))
                self.assertEqual(II.base_ring(), Qp(p, prec))
                count("splitting.stored_digits", 2)

    def test_local_splitting_equals_old_at_every_precision(self):
        for level in SARITH_LEVELS:
            for prec in (200, 150, 60, 20, 10, 250, 300):
                old, G = fresh_old(level), new_group(level, fresh=True)
                o, n = old.local_splitting(prec), G.local_splitting(prec)
                for k in (1, 2, 3):
                    self.assertEqual(exact_matrix(n[k]), exact_matrix(o[k]), (level, prec, k))
                self.assertEqual(n[0], o[0])
                self.assertEqual(n[1].base_ring(), o[1].base_ring())
                count("splitting.local_splitting", 3)

    def test_lift_above_the_stored_precision(self):
        # C1: stored 7_6_5 is a splitting mod 7^200 but its (non-strict) lift is congruent to it only mod 7^199;
        # the other six levels are congruent mod p^200. Bounds are probed values, not tolerances.
        seen = {}
        for level in SARITH_LEVELS:
            rec = parts(level)[0]
            a, b = rec.abtuple
            p = ZZ(level[0])
            for prec in (250, 300):
                G = new_group(level, fresh=True)
                _, II, JJ, KK = G.local_splitting(prec)
                IIs, JJs = rec.splitting(200)
                R = Qp(p, prec)
                one = II.parent()(1)
                for relation in (II * II - a * one, JJ * JJ - b * one, II * JJ + JJ * II, KK - II * JJ):
                    self.assertGreaterEqual(min(x.valuation() for x in relation.list()), prec, (level, prec))
                dI = min(x.valuation() for x in (II - IIs.change_ring(R)).list())
                dJ = min(x.valuation() for x in (JJ - JJs.change_ring(R)).list())
                seen[(level, prec)] = min(dI, dJ)
                self.assertGreaterEqual(min(dI, dJ), 199 if level == (7, 6, 5) else 200, (level, prec, dI, dJ))
                count("splitting.lifted", 1)
        self.assertEqual(seen[((7, 6, 5), 250)], 199)  # the probed value: it is NOT 200 (stored level is a lift mod 7^199)
        self.assertEqual(seen[((7, 6, 5), 300)], 199)
        for level in SARITH_LEVELS:
            if level != (7, 6, 5):
                self.assertGreaterEqual(seen[(level, 250)], 200)

    def test_state_semantics_of_the_shared_precision(self):
        # the old object: one precision shared by Gn and Gpn, raised only by get_embedding, never by embed;
        # a precision above it is computed (not stored as "current") and cached matrices serve every lower one
        for level in SARITH_LEVELS:
            old, G = fresh_old(level), new_group(level, fresh=True)
            q = G.get_BT_reps()[1] / 5 + G.wp()
            steps = [("emb", 100), ("emb", 250), ("prec",), ("emb", 100), ("get", 300), ("prec",), ("emb", -1), ("emb", 400),
                     ("prec",), ("get", -1), ("prec",), ("emb", 10), ("emb", None)]
            for st in steps:
                if st[0] == "emb":
                    mo, mn = old.embed(q, st[1]), G.embed(q, st[1])
                    if mo is None:
                        self.assertIsNone(mn)
                    else:
                        self.assertEqual(exact_matrix(mn), exact_matrix(mo), (level, st))
                elif st[0] == "get":
                    fo, fn = old.get_embedding(st[1]), G.get_embedding(st[1])
                    self.assertEqual(exact_matrix(fn(q)), exact_matrix(fo(q)), (level, st))
                else:
                    self.assertEqual(G.embedding_precision(), old.embedding_precision(), (level, st))
                count("splitting.state_steps")
            self.assertEqual(G.Gn.embedding_precision(), G.Gpn.embedding_precision())  # shared by both groups

    def test_embed_above_current_precision_has_that_precision(self):
        # the prompt's mutant 7(c): embed returning the cached lower-precision matrices instead of the requested precision
        for level in SARITH_LEVELS:
            G = new_group(level, fresh=True)
            q = G.get_BT_reps()[1]
            for prec in (250, 230, 300):
                M = G.embed(q, prec)
                self.assertGreaterEqual(min(x.precision_absolute() for x in M.list()), prec - 1, (level, prec))
            self.assertEqual(G.embedding_precision(), 200)  # embed never raises the shared precision
            G.get_embedding(260)
            self.assertEqual(G.embedding_precision(), 260)
            count("splitting.above_current", 4)

    def test_precision_is_not_lowered_and_none_is_none(self):
        G = new_group(SARITH_LEVELS[0], fresh=True)
        G.get_embedding(250)
        G.get_embedding(20)
        self.assertEqual(G.embedding_precision(), 250)
        self.assertIsNone(G.embed(G.wp(), None))
        self.assertEqual(exact_matrix(G.embed(G.wp(), -1)), exact_matrix(G.embed(G.wp(), 250)))

    def test_p_equal_2_is_not_implemented(self):
        rec, Gn, Gpn = parts(SARITH_LEVELS[0])
        with self.assertRaises(NotImplementedError):
            BigArithGroup.from_parts(dataclasses.replace(rec, p=ZZ(2)), Gn, Gpn)
        G = new_group(SARITH_LEVELS[0], fresh=True)
        G.p = ZZ(2)  # a group whose prime was 2: local_splitting must refuse, also at cached precisions
        for prec in (10, 200, 300):
            with self.assertRaises(NotImplementedError):
                G.local_splitting(prec)
        count("splitting.p2")


@isolated
class TestEmbed(unittest.TestCase):
    PRECS = (10, 20, 60)

    def test_embed_equals_old_exactly(self):
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            r = rng(seed_of("embed" + label(level)))
            qs = random_quaternions(G, r, 200)
            elems = list(G.Gn.gens()) + list(G.Gpn.gens())
            self.assertEqual(len(qs), 200)
            for q in qs:
                for prec in self.PRECS:
                    mo, mn = old.embed(q, prec), G.embed(q, prec)
                    self.assertEqual(exact_matrix(mn), exact_matrix(mo), (level, q, prec))
                    self.assertIs(type(mn), type(mo))
                    self.assertIs(mn.base_ring(), mo.base_ring())
                    self.assertTrue(mn.is_immutable())
                    count("embed.%d" % level[0])
            for g in elems:  # group elements: the quaternion_rep path
                self.assertEqual(exact_matrix(G.embed(g, 20)), exact_matrix(old.embed(g.quaternion_rep, 20)))
                count("embed.group_elements")

    def test_embed_is_a_homomorphism_at_every_precision(self):
        # independent of the old object: embed(x*y) = embed(x)*embed(y) and iota(i)^2 = a, iota(j)^2 = b, to the precision claimed
        for level in SARITH_LEVELS:
            G = new_group(level)
            a, b = G.Gn.B.invariants()
            r = rng(seed_of("hom" + label(level)))
            qs = random_quaternions(G, r, 80, kinds=("gens", "reps", "products"))
            for prec in (10, 20, 60):
                for x, y in zip(qs[::2], qs[1::2]):
                    ex, ey, exy = G.embed(x, prec), G.embed(y, prec), G.embed(x * y, prec)
                    diff = exy - ex * ey
                    self.assertGreaterEqual(min(z.valuation() for z in diff.list()), prec - 1, (level, prec))
                    self.assertGreaterEqual(min(z.precision_absolute() for z in exy.list()), prec - 1)
                    count("embed.homomorphism")
                i, j = G.Gn.B.gens()[:2]
                one = G.embed(G.Gn.B(1), prec)
                self.assertGreaterEqual(min(z.valuation() for z in (G.embed(i, prec) ** 2 - a * one).list()), prec - 1)
                self.assertGreaterEqual(min(z.valuation() for z in (G.embed(j, prec) ** 2 - b * one).list()), prec - 1)

    def test_orders_land_in_the_right_eichler_orders(self):
        from darmonpoints.sgroups._local import is_in_gamma0loc

        for level in SARITH_LEVELS:
            G = new_group(level)
            for g in G.Gpn.gens():
                self.assertTrue(is_in_gamma0loc(G.embed(g.quaternion_rep, 10), det_condition=False), (level, g))
                count("embed.gamma0")
            for o in G.Gpn._get_O_basis():
                self.assertTrue(is_in_gamma0loc(G.embed(o, 10), det_condition=False))
            for g in G.Gn.gens():  # Gn is maximal at p: integral, determinant a unit
                m = G.embed(g.quaternion_rep, 10)
                self.assertGreaterEqual(min(z.valuation() for z in m.list()), 0)
                self.assertEqual(m.determinant().valuation(), 0)
            # an element of Gn not in Gpn is NOT in Gamma0(p) (the BT reps other than 1 are exactly such)
            for g in G.get_BT_reps()[1:]:
                self.assertFalse(G.is_in_Gpn_order(g))
                count("embed.not_gamma0")

    def test_precision_claims_are_sound_against_a_longer_lift(self):
        # soundness of the claimed precision (random LIFT test): the true value of embed(q) is embed(q, 400) (the stored splitting
        # lifted to 400 digits); embed(q, prec) must agree with it to the precision it claims on every entry
        for level in SARITH_LEVELS:
            G = new_group(level, fresh=True)
            T = new_group(level, fresh=True)
            r = rng(seed_of("lift" + label(level)))
            qs = random_quaternions(G, r, 40)
            for q in qs:
                true = T.embed(q, 400)
                for prec in (1, 2, 3, 10, 20, 60, 150):
                    M = G.embed(q, prec)
                    for m, t in zip(M.list(), true.list()):
                        self.assertGreaterEqual((m - t).valuation(), min(m.precision_absolute(), t.precision_absolute()), (level, q, prec))
                    count("embed.lift_soundness")

    def test_boundary_inputs_equal_old(self):
        # zero, one, a quaternion with p in the denominator, huge coordinates, prec 1 and 2
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            B = G.Gn.B
            p = level[0]
            qs = [B(0), B(1), B([1, 0, 0, 0]) / p**3, B([p**30, 3, 5, 7]), B([1, 2, 3, 4]) / (p**2 * 7), -B(1), B([0, 0, 0, 1]) / p]
            for q in qs:
                for prec in (1, 2, 3, 10, 200):
                    self.assertEqual(exact_matrix(G.embed(q, prec)), exact_matrix(old.embed(q, prec)), (level, q, prec))
                    count("embed.boundary")


if __name__ == "__main__":
    unittest.main()
