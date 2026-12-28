"""WP 2c part iii: the checker of a stored p-adic splitting (cancelled WP 2c0) with its negative controls, on the 7 stored
levels (p = 3, 5, 7) and on synthetic entries at p = 2 and p = 3 (named explicitly: no p = 2 entry is stored)."""
import dataclasses
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Qp, matrix

from darmonpoints.core.errors import StoredGroupMismatch
from darmonpoints.groups import schema
from darmonpoints.qalg.splitting import lift_splitting
from darmonpoints.sgroups.store import check_stored_splitting, congruence

from ._helpers import SARITH_LEVELS, count, dump_counts, parts, rng, seed_of
from ._store_helpers import conjugated, negated_J, sarith_data, shifted


def tearDownModule():
    dump_counts("test_splitting_check")


def with_splitting(data, spl, checks=True):
    """The data with the splitting replaced, in ``padic_splitting`` and (``checks``) in ``checks.padic_splitting``."""
    out = dict(data)
    out["padic_splitting"] = spl
    if checks:
        out["checks"] = dict(data["checks"])
        out["checks"]["padic_splitting"] = [spl["I"], spl["J"]]
    return out


def reencoded(spl):
    """The splitting as the store writes it: through ``Qp(p, prec)`` and ``encode_padic_matrix``."""
    R = Qp(spl["p"], spl["prec"])
    out = dict(spl)
    for key in ("I", "J"):
        out[key] = schema.encode_padic_matrix(matrix(R, 2, 2, [R(QQ(x)) for x in spl[key]]))
    return out


LEVELS = SARITH_LEVELS


class TestStoredLevels(unittest.TestCase):
    def test_every_criterion_runs_and_passes(self):
        for level in LEVELS:
            data = sarith_data(level)
            rec = parts(level)[0]
            for obj in (data, rec):
                r = check_stored_splitting(obj, reference=data)
                self.assertEqual(
                    (r.ok, r.relations, r.order_Gn, r.order_Gpn, r.agreement, r.congruence, r.p, r.prec),
                    (True, "ok", "ok", "ok", "ok", "ok", level[0], 200),
                    level,
                )
                self.assertGreaterEqual(r.n_rel, 200)
                self.assertIs(r.raise_if_failed(), r)
            self.assertTrue(data["Gn_O_basis"] and data["Gpn_O_basis"])
            count("stored.entries")

    def expect(self, level, data, relations="ok", order_Gpn="ok", agreement="ok", congruence_="ok", field=None, reference=None):
        r = check_stored_splitting(data, reference=reference or sarith_data(level))
        self.assertEqual((r.relations, r.order_Gpn, r.agreement, r.congruence), (relations, order_Gpn, agreement, congruence_), (level, r.failures))
        self.assertFalse(r.ok)
        with self.assertRaises(StoredGroupMismatch) as cm:
            r.raise_if_failed()
        if field:
            self.assertTrue(str(cm.exception).startswith(field + ":"), str(cm.exception))
        count("negative.controls")
        return r

    def test_truncated_copy_fails_the_relations(self):
        for level in LEVELS:
            p = level[0]
            data = sarith_data(level)
            spl = dict(data["padic_splitting"])
            for key in ("I", "J"):
                spl[key] = [str(ZZ(x) % p**150) for x in spl[key]]
            r = check_stored_splitting(with_splitting(data, spl), reference=data)
            self.assertEqual(r.relations, "failed", level)
            self.assertLess(r.n_rel, 200)
            self.assertIn("not a splitting", r.failures[0][1])
            self.assertEqual(r.failures[0][0], "padic_splitting")

            # the previous one lifted to 190 digits and stored with 200
            a, b = (QQ(c) for c in data["abtuple"])
            R = Qp(p, 150)
            I, J = (matrix(R, 2, 2, [R(QQ(x)) for x in spl[key]]) for key in ("I", "J"))
            S = Qp(p, 190)
            I2, J2 = lift_splitting(S(a), S(b), I.change_ring(S), J.change_ring(S), p, 190, strict=False)
            spl2 = dict(spl, I=schema.encode_padic_matrix(I2), J=schema.encode_padic_matrix(J2))
            r = check_stored_splitting(with_splitting(data, spl2))
            self.assertLess(r.n_rel, 200, level)
            self.assertGreaterEqual(r.n_rel, 180, level)
            self.assertEqual(r.relations, "failed")
            count("negative.lifted_190")

    def test_anticommutation_alone(self):
        # J conjugated alone: I^2 = a and J^2 = b still hold, IJ = -JI does not
        for level in LEVELS:
            data = sarith_data(level)
            spl = data["padic_splitting"]
            new = dict(spl, J=conjugated(spl, [1, 1, 0, 1])["J"])
            r = check_stored_splitting({"abtuple": data["abtuple"], "padic_splitting": new})
            self.assertEqual(r.relations, "failed", level)
            self.assertLess(r.n_rel, 10)
            count("negative.anticommutation")

    def test_over_claimed_precision(self):
        for level in LEVELS:
            data = sarith_data(level)
            spl = dict(data["padic_splitting"], prec=250)
            r = check_stored_splitting(with_splitting(data, spl))
            self.assertEqual(r.relations, "failed", level)
            self.assertEqual(r.failures[0][0], "padic_splitting")
            count("negative.over_claim")

    def test_consistent_conjugates_are_seen_by_the_congruence_only(self):
        for level in LEVELS:
            p = level[0]
            data = sarith_data(level)
            for name, S in (("diag(1,2)", [1, 0, 0, 2]), ("unipotent", [1, 1, 0, 1])):
                exact = conjugated(data["padic_splitting"], S)
                for spl in (exact, reencoded(exact)):
                    r = self.expect(level, with_splitting(data, spl), congruence_="failed", field="padic_splitting")
                    self.assertLess(r.congruence_valuation, 10, name)
                    # without a reference this wrong embedding passes: (a)-(c) accept it
                    self.assertTrue(check_stored_splitting(with_splitting(data, spl)).ok, (level, name))

    def test_negated_J(self):
        for level in LEVELS:
            data = sarith_data(level)
            r = check_stored_splitting(with_splitting(data, negated_J(data["padic_splitting"])), reference=data)
            self.assertEqual((r.relations, r.congruence), ("ok", "failed"), level)
            count("negative.minus_J")

    def test_swapped_I_J_and_non_iwahori_conjugate(self):
        for level in LEVELS:
            p = level[0]
            data = sarith_data(level)
            spl = data["padic_splitting"]
            r = check_stored_splitting(with_splitting(data, dict(spl, I=spl["J"], J=spl["I"])))
            self.assertEqual(r.relations, "failed", level)
            r = check_stored_splitting(with_splitting(data, conjugated(spl, [0, 1, p, 0])), reference=data)
            self.assertEqual(r.relations, "failed", level)
            self.assertEqual(r.congruence, "failed")
            count("negative.swap")

    def test_changed_digit_in_checks_only(self):
        # a change far below p^P, past the first 100 digits
        for level in LEVELS:
            p = level[0]
            data = sarith_data(level)
            for key, k in (("I", 3), ("I", 150), ("J", 3), ("J", 150)):
                bad = dict(data)
                spl = shifted(data["padic_splitting"], key, 1, p**k)
                bad["checks"] = dict(data["checks"], padic_splitting=[spl["I"], spl["J"]])
                self.expect(level, bad, agreement="failed", field="checks")

    def test_splitting_of_another_level(self):
        # same algebra (6, 5): 5_6_1 and 5_6_7; same prime and algebra, different embedding
        for level, other in (((5, 6, 1), (5, 6, 7)), ((5, 6, 7), (5, 6, 1)), ((3, 10, 1), (3, 10, 7))):
            data, o = sarith_data(level), sarith_data(other)
            self.assertEqual(data["abtuple"], o["abtuple"])
            r = check_stored_splitting(with_splitting(data, o["padic_splitting"]), reference=data)
            self.assertEqual(r.relations, "ok")
            self.assertEqual(r.congruence, "failed", level)
            count("negative.other_level")

    def test_digit_at_the_recorded_precision_is_the_same_splitting(self):
        for level in LEVELS:
            p = level[0]
            data = sarith_data(level)
            spl = shifted(data["padic_splitting"], "I", 0, p**205)
            r = check_stored_splitting(with_splitting(data, spl), reference=data)
            self.assertTrue(r.ok, (level, r.failures))
            count("positive.beyond_precision")

    def test_skipped_criteria_are_reported(self):
        data = sarith_data((5, 6, 1))
        d = dict(data)
        del d["checks"]
        d["Gn_O_basis"] = []
        del d["Gpn_O_basis"]
        r = check_stored_splitting(d)
        self.assertEqual((r.ok, r.order_Gn, r.order_Gpn, r.agreement, r.congruence), (True, "skipped", "skipped", "skipped", "skipped"))
        count("skipped")

    def test_order_conditions(self):
        # Gn's order must be integral, Gpn's also Iwahori: give the wrong basis to each
        for level in LEVELS:
            p = level[0]
            data = sarith_data(level)
            r = check_stored_splitting(dict(data, Gpn_O_basis=data["Gn_O_basis"]))
            self.assertEqual((r.order_Gn, r.order_Gpn), ("ok", "failed"), level)
            half = [[str(QQ(c) / p) for c in v] for v in data["Gn_O_basis"]]
            r = check_stored_splitting(dict(data, Gn_O_basis=half))
            self.assertEqual((r.order_Gn, r.order_Gpn), ("failed", "ok"), level)
            count("negative.order")

    def test_prime_of_the_splitting(self):
        data = sarith_data((5, 6, 1))
        rec = parts((5, 6, 1))[0]
        bad = dataclasses.replace(rec, p=ZZ(7))
        self.assertEqual(check_stored_splitting(bad).failures[0][0], "padic_splitting.p")
        ref = dict(data["padic_splitting"], p=7)
        self.assertEqual(check_stored_splitting(data, reference=ref).congruence, "failed")
        count("negative.prime")

    def test_malformed(self):
        data = sarith_data((5, 6, 1))
        spl = data["padic_splitting"]
        for bad in (dict(spl, I=spl["I"][:3]), dict(spl, J=["x"] * 4), dict(spl, prec=0), dict(spl, p=6), {"p": 5}, "nonsense"):
            with self.assertRaises(StoredGroupMismatch) as cm:
                check_stored_splitting(dict(data, padic_splitting=bad))
            self.assertIn("padic_splitting", str(cm.exception))
            count("negative.malformed")


def synthetic(p, P):
    """A synthetic entry over (a, b) = (-7, p) at p = 2 (sqrt(-7) in Q_2) or (7, p) at p = 3: I = diag(s, -s), J the
    antidiagonal (1, b)."""
    a, b = (-7, 2) if p == 2 else (7, 3)
    s = ZZ(Qp(p, P + 5)(a).sqrt().lift()) % p ** (P + 3)
    spl = {"p": p, "prec": P, "I": [str(s), "0", "0", str(-s)], "J": ["0", "1", str(b), "0"]}
    return {"abtuple": [str(a), str(b)], "padic_splitting": spl, "checks": {"padic_splitting": [spl["I"], spl["J"]]}}


class TestSyntheticP2AndP3(unittest.TestCase):
    P = 30

    def test_delta_and_boundary_of_the_congruence(self):
        for p, delta in ((2, 1), (3, 0)):
            data = synthetic(p, self.P)
            r = check_stored_splitting(data, reference=data)
            self.assertTrue(r.ok, r.failures)
            self.assertEqual((r.delta, r.order_Gn, r.order_Gpn), (delta, "skipped", "skipped"))
            spl = data["padic_splitting"]
            # the reference differs from the entry exactly at p^k: accepted iff k >= P - delta
            for k in range(self.P - 4, self.P + 3):
                ref = shifted(spl, "J", 1, p**k)
                res = check_stored_splitting(data, reference=ref)
                self.assertEqual(res.congruence, "ok" if k >= self.P - delta else "failed", (p, k))
                self.assertEqual(res.congruence_valuation, k)
                self.assertEqual(congruence(spl, ref, self.P, self.P), (k >= self.P - delta, k))
                # the threshold follows n_rel when it is below P
                self.assertEqual(congruence(spl, ref, self.P - 2, self.P)[0], k >= self.P - 2 - delta)
                # and never exceeds P
                self.assertEqual(congruence(spl, ref, Infinity, self.P)[0], k >= self.P - delta)
                count("synthetic.boundary")

    def test_random_lifts_and_perturbations(self):
        # soundness: whatever completion of the digits beyond P, and only then, the entry is accepted
        for p, delta in ((2, 1), (3, 0)):
            r = rng(seed_of("lifts%s" % p))
            data = synthetic(p, self.P)
            spl = data["padic_splitting"]
            for _ in range(150):
                low = r.choice([self.P, self.P + 1, self.P - delta - 2, self.P - delta - 1, self.P - 6, 3])
                new = dict(spl)
                diff = []
                for key in ("I", "J"):
                    new[key] = []
                    for x in spl[key]:
                        d = p**low * r.randint(-40, 40)
                        diff.append(ZZ(d).valuation(p))
                        new[key].append(str(ZZ(x) + d))
                res = check_stored_splitting({"abtuple": data["abtuple"], "padic_splitting": new}, reference=data)
                if min(diff) >= self.P:
                    self.assertTrue(res.ok, (p, low, res.failures))
                    count("synthetic.accepted")
                elif res.ok:
                    self.assertGreaterEqual(min(diff), self.P - delta, (p, low))
                if min(diff) < self.P - delta - 1:
                    self.assertFalse(res.ok, (p, low, min(diff)))
                    count("synthetic.rejected")

    def test_non_integral_image_with_integral_lower_left_entry(self):
        # i / p maps to diag(s, -s) / p: the lower left entry is 0, only the integrality of all entries sees it
        for p in (2, 3):
            data = synthetic(p, self.P)
            good = [["1", "0", "0", "0"], ["0", "1", "0", "0"]]
            bad = [["1", "0", "0", "0"], ["0", "1/%s" % p, "0", "0"]]
            r = check_stored_splitting(dict(data, Gn_O_basis=good, Gpn_O_basis=[good[0]]))
            self.assertEqual((r.order_Gn, r.order_Gpn), ("ok", "ok"), r.failures)
            r = check_stored_splitting(dict(data, Gn_O_basis=bad))
            self.assertEqual(r.order_Gn, "failed", (p, r.failures))
            r = check_stored_splitting(dict(data, Gpn_O_basis=[bad[1]]))
            self.assertEqual(r.order_Gpn, "failed", (p, r.failures))
            count("synthetic.non_integral")

    def test_conjugate_at_p2_and_p3(self):
        for p in (2, 3):
            data = synthetic(p, self.P)
            spl = data["padic_splitting"]
            unit = 3 if p == 2 else 2
            r = check_stored_splitting(dict(data, padic_splitting=conjugated(spl, [1, 0, 0, unit]), checks={}), reference=data)
            self.assertEqual((r.relations, r.congruence), ("ok", "failed"))
            count("synthetic.conjugate")


if __name__ == "__main__":
    unittest.main()
