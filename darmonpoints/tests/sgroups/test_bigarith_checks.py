"""WP 2c part i: the validity side of ``BigArithGroup``: ``set_wp`` (codes), ``check_orders`` and ``_check_parts`` with
negative controls, the interface members Stage 3 calls (C13: names and signatures), ``_attach_to_groups`` (bound-method
identity), ``clear_cache``, and the old behaviours ported on purpose.
"""
import dataclasses
import inspect
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, matrix

from darmonpoints.core.errors import StoredGroupMismatch
from darmonpoints.groups import store
from darmonpoints.sgroups.bigarith import BigArithGroup

from ._helpers import (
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
    require_store,
    rng,
    seed_of,
)


def tearDownModule():
    dump_counts("test_bigarith_checks")


def outcome(f, *a):
    try:
        return ("ok", f(*a))
    except Exception as e:  # noqa: BLE001
        return ("err", type(e), str(e))


def params(m):
    f = getattr(m, "f", None) or getattr(m, "__wrapped__", None) or m
    ps = list(inspect.signature(f).parameters.values())
    if ps and ps[0].name == "self":
        ps = ps[1:]
    return [(q.name, q.default if q.default is not inspect.Parameter.empty else "<req>", q.kind) for q in ps]


FROZEN = """edge_from_quaternion embed get_embedding embedding_precision wp get_BT_reps get_BT_reps_twisted get_Up_reps get_covering
get_Zp_covering get_edges_upto construct_edge_reps reduce_in_amalgam get_coset_ti use_shapiro is_in_Gpn_order Gpn_Obasis Gpn_denominator
get_gis get_gitildes get_gis_local get_gitildes_local do_tilde local_splitting base_ring_local_embedding set_wp embed_wp subdivide
small_group large_group prime base_field quaternion_algebra coset_reps get_amalgam_reps clear_cache clear_local_splitting
edges_leaving_even_vertex edges_entering_odd_vertex get_Up_reps_bianchi""".split()


@isolated
class TestSetWp(unittest.TestCase):
    def candidates(self, G, r):
        """name -> quaternion: candidates for wp (some valid, some failing each of the checks)."""
        B = G.Gn.B
        wp, p = G.wp(), G.p
        reps = G.get_BT_reps()
        gpn = [g.quaternion_rep for g in G.Gpn.gens()]
        g = r.choice(gpn)
        return {
            "1": B(1), "p": B(p), "-1": B(-1), "wp": wp, "-wp": -wp, "wp^-1": wp**-1, "wp*g": wp * g, "g*wp": g * wp,
            "wp*r1": wp * reps[1], "r1": reps[1], "r1*wp": reps[1] * wp, "wp*wp": wp * wp, "wp*up": wp * G.get_Up_reps()[0],
            "1/p": B(1) / p, "wp/p": wp / p, "wp*(1+i)": wp * B([1, 1, 0, 0]),
        }

    # the code (sum of 1: local image not in the coset of [[0,-1],[p,0]], 2: does not normalise the order of level pN, 4: not in
    # that order) that each candidate gives on every stored level; "ok": accepted. Probed on the 7 levels: the same everywhere
    # except wp*(1+i). Code 4 alone and code 6 alone were not constructed (the elements of Gn outside Gpn that normalise it
    # are not in Gamma_0(p)-position: they fail 1 as well).
    EXPECTED = {"1": 1, "p": "ok", "-1": 1, "wp": "ok", "-wp": "ok", "wp^-1": 5, "wp*g": "ok", "g*wp": "ok", "wp*r1": 3, "r1": 7,
                "r1*wp": 3, "wp*wp": "ok", "wp*up": 2, "1/p": 5, "wp/p": 5}

    def test_codes_and_acceptance_equal_old(self):
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            stored = parts(level)[0].wp
            r = rng(seed_of("setwp" + label(level)))
            for name, c in self.candidates(G, r).items():
                o = outcome(lambda c=c: old.set_wp(c))
                n = outcome(lambda c=c: G.set_wp(c))
                self.assertEqual(o[0], n[0], (level, name))
                if o[0] == "err":
                    self.assertEqual(o[1:], n[1:], (level, name))
                    code = int(n[2].split("code ")[1].rstrip(")"))
                    self.assertIs(n[1], TypeError)
                else:
                    self.assertEqual(o[1], n[1], (level, name))
                    code = "ok"
                if name in self.EXPECTED:
                    self.assertEqual(code, self.EXPECTED[name], (level, name))
                else:
                    self.assertIn(code, (3, 7), (level, name))  # wp*(1+i): 3 or 7 depending on the level
                # old and new keep the same current wp (the accepted one, or the previous one after a rejection)
                self.assertEqual(G.wp(), old.wp(), (level, name))
                old.set_wp(stored)
                G.set_wp(stored)
                count("set_wp.candidates")

    def test_the_codes_are_constructed(self):
        seen = set()
        for level in SARITH_LEVELS:
            G = new_group(level)
            for name, c in self.candidates(G, rng(seed_of("codes" + label(level)))).items():
                res = outcome(lambda c=c: G.set_wp(c))
                G.set_wp(parts(level)[0].wp)
                if res[0] == "err":
                    seen.add(int(res[2].split("code ")[1].rstrip(")")))
        self.assertEqual(seen, {1, 2, 3, 5, 7})
        count("set_wp.codes_seen", len(seen))

    def test_rejection_leaves_wp_unchanged(self):
        for level in SARITH_LEVELS:
            G = new_group(level, fresh=True)
            w = G.wp()
            cached = G.get_BT_reps_twisted()
            with self.assertRaises(TypeError):
                G.set_wp(G.Gn.B(1))
            self.assertEqual(G.wp(), w)
            self.assertEqual(G.get_BT_reps_twisted(), cached)

    def test_old_weakness_ported_set_wp_accepts_p(self):
        # old defect: the three tests do not look at the reduced norm, so wp = p (norm p^2) is accepted, by old and new
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level, fresh=True)
            p = level[0]
            old2 = store.load_group(*level, [STORE])
            self.assertEqual(old2.set_wp(old2.quaternion_algebra()(p)), p)
            self.assertEqual(G.set_wp(G.Gn.B(p)), p)
            count("set_wp.accepts_p")

    def test_set_wp_changes_derived_data(self):
        # a wp replaced by wp * g (g in Gpn) changes the twisted representatives (the cache must not serve the old ones)
        for level in SARITH_LEVELS[:3]:
            G = new_group(level, fresh=True)
            w0 = G.wp()
            tw0 = G.get_BT_reps_twisted()
            g = [x.quaternion_rep for x in G.Gpn.gens()][0]
            G.set_wp(w0 * g)
            self.assertEqual(G.get_BT_reps_twisted(), [G.Gn.B(1)] + [G.do_tilde(x) for x in G.get_BT_reps()[1:]])
            self.assertEqual(G.get_Up_reps()[0], -(w0 * g).reduced_norm() * G.get_BT_reps()[1] ** -1 * (w0 * g) ** -1)
            count("set_wp.recompute")


@isolated
class TestInterface(unittest.TestCase):
    def test_members_and_signatures_equal_old(self):
        for level in SARITH_LEVELS[:2]:
            old, G = old_group(level), new_group(level)
            for name in FROZEN:
                self.assertTrue(hasattr(G, name), name)
                self.assertTrue(callable(getattr(G, name)), name)
                po, pn = params(getattr(type(old), name)), params(getattr(G, name))
                self.assertEqual([x[0] for x in pn][: len(po)], [x[0] for x in po], name)
                self.assertEqual([x[1] for x in pn][: len(po)], [x[1] for x in po], name)
                count("interface.signatures")
            for attr in ("Gn", "Gpn", "F", "p", "norm_p", "ideal_p", "discriminant", "level", "seed", "magma", "BT", "_prec"):
                self.assertTrue(hasattr(G, attr), attr)
            self.assertIsNone(G.magma)
            self.assertEqual(G.BT._p, level[0])
            self.assertEqual(G.BT.p, level[0])

    def test_attach_to_groups_binds_the_objects_own_methods(self):
        for level in SARITH_LEVELS:
            G = new_group(level)
            for H in (G.Gn, G.Gpn):
                for name in ("embed", "get_embedding", "embedding_precision", "get_Up_reps"):
                    m = getattr(H, name)
                    self.assertIs(m.__self__, G, (level, name))
                    self.assertIs(m.__func__, getattr(BigArithGroup, name), (level, name))
                    self.assertEqual(m, getattr(G, name))
                count("attach.names", 4)
            # the group elements resolve their p-adic action through the parent's embedding
            g = G.Gn.gen(0)
            self.assertEqual(exact_matrix(g.embed(20)), exact_matrix(G.embed(g.quaternion_rep, 20)))
            self.assertEqual(G.Gn.embedding_precision(), G.embedding_precision())
            self.assertEqual(exact_matrix(G.Gpn.gen(0).matrix(20)), exact_matrix(G.embed(G.Gpn.gen(0).quaternion_rep, 20)))

    def test_attach_is_idempotent_and_reassigns(self):
        G = new_group(SARITH_LEVELS[0], fresh=True)
        G.Gn.embed = None
        G.Gpn.get_embedding = None
        G._attach_to_groups()
        self.assertEqual(G.Gn.embed, G.embed)
        self.assertEqual(G.Gpn.get_embedding, G.get_embedding)

    def test_clear_cache_recomputes_equal_values(self):
        for level in SARITH_LEVELS:
            G = new_group(level, fresh=True)
            before = {
                "tw": G.get_BT_reps_twisted(), "gis": G.get_gis(), "gt": G.get_gitildes(), "up": G.get_Up_reps(),
                "cov": G.get_covering(2), "edges": G.construct_edge_reps(1), "loc": [exact_matrix(m) for m in G.get_gis_local(10)],
                "emb": exact_matrix(G.embed(G.wp(), 20)), "ti": G.get_coset_ti(G.get_BT_reps()[1]),
            }
            self.assertTrue(len(G._cache) > 0)
            G.clear_cache()
            self.assertEqual(len(G._cache), 0)
            after = {
                "tw": G.get_BT_reps_twisted(), "gis": G.get_gis(), "gt": G.get_gitildes(), "up": G.get_Up_reps(),
                "cov": G.get_covering(2), "edges": G.construct_edge_reps(1), "loc": [exact_matrix(m) for m in G.get_gis_local(10)],
                "emb": exact_matrix(G.embed(G.wp(), 20)), "ti": G.get_coset_ti(G.get_BT_reps()[1]),
            }
            self.assertEqual(before, after, level)
            self.assertEqual(G.wp(), parts(level)[0].wp)  # the stored data survives
            count("clear_cache.levels")

    def test_clear_local_splitting(self):
        G = new_group(SARITH_LEVELS[0], fresh=True)
        a = exact_matrix(G.local_splitting(200)[1])
        G.clear_local_splitting()
        self.assertEqual(exact_matrix(G.local_splitting(200)[1]), a)

    def test_outfile_lines_equal_the_old_constructors_stdout(self):
        # from_parts(outfile=...) writes the commentary lines of the old constructor (which prints them when outfile is None)
        import contextlib
        import io
        import os
        import tempfile

        from darmonpoints.groups.store import Store

        require_store()
        for level in SARITH_LEVELS[:3]:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                store.load_group(*level, [STORE])
            fd, path = tempfile.mkstemp()
            os.close(fd)
            try:
                rec, Gn, Gpn = Store([STORE]).load_parts(*level)
                BigArithGroup.from_parts(rec, Gn, Gpn, outfile=path)
                with open(path) as f:
                    written = f.read()
            finally:
                os.remove(path)
            self.maxDiff = None
            self.assertEqual(written, buf.getvalue(), level)
            self.assertEqual(len(written.splitlines()), 5)
            count("outfile.levels")

    def test_use_shapiro_and_unported_members(self):
        G = new_group(SARITH_LEVELS[0])
        with self.assertRaises(NotImplementedError) as cm:
            G.get_Up_reps_bianchi(1, 1)
        self.assertIn("experimental.plectic", str(cm.exception))
        self.assertIsNone(new_group(SARITH_LEVELS[0]).magma)


@isolated
class TestChecks(unittest.TestCase):
    def test_check_orders_true_on_stored_levels(self):
        for level in SARITH_LEVELS:
            G = new_group(level)
            self.assertIs(G.check_orders(), True)
            Gn, Gpn = G.Gn, G.Gpn
            dn = abs(matrix(QQ, [list(b) for b in Gn._get_O_basis()]).determinant())
            dpn = abs(matrix(QQ, [list(b) for b in Gpn._get_O_basis()]).determinant())
            self.assertEqual(dpn / dn, level[0], level)  # the index of the orders is p (not p + 1), C3
            count("check_orders.levels")

    def test_check_orders_negative_controls(self):
        level = (5, 6, 1)
        rec, Gn, Gpn = parts(level)
        base = new_group(level)
        # (1) the same group twice: index 1, discriminants wrong
        G = BigArithGroup(5, 6, 1, Gn, Gn)
        G._record, G._stored_BT_reps = rec, list(base._stored_BT_reps)
        G._attach_to_groups()
        with self.assertRaises(StoredGroupMismatch):
            G.check_orders()
        # (2) swapped: Gpn of level 5 is not the order of level 1 and not contained in the order of level 5... discriminants
        G = BigArithGroup(5, 6, 1, Gpn, Gn)
        with self.assertRaises(StoredGroupMismatch):
            G.check_orders()
        # (3) a Gpn of the right algebra and discriminant but another level (3_10_1 Gn/Gpn are another algebra: other D)
        other = parts((7, 6, 5))
        G = BigArithGroup(5, 6, 1, Gn, other[2])
        with self.assertRaises(StoredGroupMismatch):
            G.check_orders()
        count("check_orders.negative", 3)

    def test_check_orders_index_must_be_p(self):
        # an order of discriminant D*N*p and contained in Gn's, but with index p^2 / not p: Gn = level 1, "Gpn" = level 25?
        # not stored: use the level-5 order twisted by p (index p^2 inside): basis of Gpn with a basis vector multiplied by p
        level = (5, 6, 1)
        rec, Gn, Gpn = parts(level)
        B = Gn.B

        class Fake:
            pass

        fake = Fake()
        fake.B = B
        basis = list(Gpn._get_O_basis())
        basis[1] = basis[1] * 5
        fake._get_O_basis = lambda: basis
        fake.order_discriminant = lambda: ZZ(6 * 5 * 5)
        fake._is_in_order = Gpn._is_in_order
        fake._denominator = Gpn._denominator
        G = BigArithGroup(5, 6, 1, Gn, fake)
        with self.assertRaises(StoredGroupMismatch) as cm:
            G.check_orders()
        self.assertIn("discriminant", str(cm.exception))
        # the right discriminant but a wrong index cannot be built from a genuine order; the message of the index check
        fake.order_discriminant = lambda: ZZ(6 * 5)
        with self.assertRaises(StoredGroupMismatch) as cm:
            G.check_orders()
        self.assertIn("index", str(cm.exception))
        count("check_orders.index")

    def test_check_orders_rejects_a_splitting_that_does_not_send_the_orders_to_the_eichler_orders(self):
        # a splitting conjugated by [[0,1],[1,0]] (same relations, other embedding) sends Gpn to the OPPOSITE Iwahori order:
        # check_orders (the "same iota_p" invariant) must see it, _check_parts' own Gamma_0(p) test also does
        from sage.all import Qp

        for level in ((5, 6, 1), (7, 6, 5), (3, 14, 5)):
            G = new_group(level, fresh=True)
            rec = G._record
            R = Qp(level[0], 200)
            S = matrix(R, 2, 2, [0, 1, 1, 0])
            II, JJ = rec.splitting(200)
            spl = dict(rec.padic_splitting)
            spl["I"] = store.encode_padic_matrix(S * II * S**-1)
            spl["J"] = store.encode_padic_matrix(S * JJ * S**-1)
            G._record = dataclasses.replace(rec, padic_splitting=spl)
            G.clear_local_splitting()
            G._prec = -1
            G.get_embedding(200)
            with self.assertRaises(StoredGroupMismatch) as cm:
                G.check_orders()
            self.assertIn("Eichler order", str(cm.exception))
            with self.assertRaises(StoredGroupMismatch):
                G._check_parts()
            count("check_orders.wrong_splitting")

    def test_check_orders_is_checked_for_the_level_of_the_order_at_p(self):
        # the Gn order must be in M_2(Z_p) (level p^v_p(N) = 1 here) : a splitting conjugated by diag(1, p) is a splitting
        # of the algebra for which Gn's order has a non-integral image
        from sage.all import Qp

        level = (5, 6, 1)
        G = new_group(level, fresh=True)
        rec = G._record
        R = Qp(5, 200)
        S = matrix(R, 2, 2, [1, 0, 0, 5])
        II, JJ = rec.splitting(200)
        spl = dict(rec.padic_splitting)
        spl["I"] = store.encode_padic_matrix(S * II * S**-1)
        spl["J"] = store.encode_padic_matrix(S * JJ * S**-1)
        G._record = dataclasses.replace(rec, padic_splitting=spl)
        G.clear_local_splitting()
        G._prec = -1
        G.get_embedding(200)
        with self.assertRaises(StoredGroupMismatch) as cm:
            G.check_orders()
        self.assertIn("Eichler order", str(cm.exception))
        count("check_orders.wrong_conjugate")

    def test_from_parts_rejects_tampered_records(self):
        for level in ((5, 6, 1), (3, 10, 1), (7, 6, 5)):
            rec, Gn, Gpn = parts(level)
            p = level[0]
            B = Gn.B
            reps = list(rec.BT_reps)

            def build(**kw):
                return BigArithGroup.from_parts(dataclasses.replace(rec, **kw), Gn, Gpn)

            self.assertIsInstance(build(), BigArithGroup)
            bad = {}
            dup = list(reps)
            dup[2] = dup[1]
            bad["duplicate coset"] = dict(BT_reps=tuple(dup))
            bad["too few reps"] = dict(BT_reps=tuple(reps[:-1]))
            bad["first is not 1"] = dict(BT_reps=(reps[1],) + tuple(reps[1:]))
            bad["non-unit norm"] = dict(BT_reps=tuple([reps[0]] + [reps[1] * p] + reps[2:]))
            bad["not in the order"] = dict(BT_reps=tuple([reps[0]] + [reps[1] / p] + reps[2:]))
            same_coset = list(reps)
            same_coset[1] = G_unit_in_gpn(Gpn, reps[1])
            bad["rep in Gpn"] = dict(BT_reps=tuple(same_coset))
            spl = dict(rec.padic_splitting)
            spl["I"] = list(spl["I"])
            spl["I"][0] = "1"
            bad["not a splitting"] = dict(padic_splitting=spl)
            spl2 = dict(rec.padic_splitting)
            spl2["p"] = int(spl2["p"]) + 2 if int(spl2["p"]) + 2 != 9 else 11
            bad["other prime"] = dict(padic_splitting=spl2)
            for name, kw in bad.items():
                with self.assertRaises((StoredGroupMismatch, TypeError, ValueError, AssertionError)) as cm:
                    build(**kw)
                if name in ("other prime",):
                    self.assertIsInstance(cm.exception, StoredGroupMismatch)
                count("tamper.rejected")
            # validate=False accepts the data that only validation looks at (wp is always checked by set_wp)
            for name in ("duplicate coset", "too few reps", "first is not 1", "rep in Gpn", "non-unit norm"):
                self.assertIsInstance(BigArithGroup.from_parts(dataclasses.replace(rec, **bad[name]), Gn, Gpn, validate=False), BigArithGroup)
            # wp: checked even without validation
            with self.assertRaises(TypeError):
                BigArithGroup.from_parts(dataclasses.replace(rec, wp=B(1)), Gn, Gpn, validate=False)

    def test_swapped_groups_are_rejected(self):
        for level in ((5, 6, 1), (7, 6, 5)):
            rec, Gn, Gpn = parts(level)
            with self.assertRaises((StoredGroupMismatch, TypeError)):
                BigArithGroup.from_parts(rec, Gpn, Gn)
            count("tamper.swapped")

    def test_mismatching_algebra_is_rejected(self):
        rec, Gn, Gpn = parts((5, 6, 1))
        rec2, Gn2, Gpn2 = parts((3, 10, 1))
        with self.assertRaises(StoredGroupMismatch):
            BigArithGroup.from_parts(rec, Gn2, Gpn2)
        with self.assertRaises(StoredGroupMismatch):
            BigArithGroup.from_parts(rec, Gn, Gpn2)


def G_unit_in_gpn(Gpn, q):
    """A quaternion in the order of level pN with reduced norm 1 (the first generator of Gpn): replaces a BT rep by an element of Gpn."""
    return Gpn.gen(0).quaternion_rep


if __name__ == "__main__":
    unittest.main()
