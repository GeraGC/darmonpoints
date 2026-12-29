"""WP 2c part ii: the pure Hecke helpers of ``sgroups.hecke`` (C12) against lc ``hecke_killers`` (read-only) on the 7 stored
levels, the compat surface (``set_cache`` replay of ``hecke_killers.install_hecke_reps``, signatures of the frozen members),
the Shapiro hints of the stored Hecke representatives (C9) and ``up_reps_local``.
"""
import inspect
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, prime_divisors

from darmonpoints.groups import store
from darmonpoints.sgroups import hecke as H

from ._helpers import SARITH_LEVELS, STORE, count, dump_counts, isolated, label, new_group, old_group, parts, require_store


def tearDownModule():
    dump_counts("test_hecke_helpers")


def lc_hk():
    from level_computations import hecke_killers

    return hecke_killers


@isolated
class TestHelpersAgainstLc(unittest.TestCase):
    def test_atkin_lehner_and_U_reps_equal_lc(self):
        hk = lc_hk()
        for level in SARITH_LEVELS:
            p, D, N = level
            old, G = old_group(level), new_group(level)
            for l in prime_divisors(D * N):
                try:
                    w_old = hk.atkin_lehner_rep(old.Gn, l)
                except ValueError as e_old:  # none with coordinates up to 4 in this basis: the new function says the same
                    with self.assertRaises(ValueError) as cm:
                        H.atkin_lehner_rep(G.Gn, l)
                    self.assertEqual(str(cm.exception), str(e_old))
                    count("atkin_lehner_rep.none_found")
                    continue
                w_new = H.atkin_lehner_rep(G.Gn, l)
                self.assertEqual(w_new, w_old, (level, l))
                self.assertEqual(w_new.reduced_norm(), l)
                self.assertTrue(H.normalises(G.Gn, w_new) and hk.normalises(old.Gn, w_new))
                count("atkin_lehner_rep")
            for l in prime_divisors(N):
                u_new, u_old = H.orbit_reps_U(G.Gn, l), hk.orbit_reps_U(old.Gn, l)
                self.assertEqual(u_new, u_old, (level, l))
                self.assertEqual(len(u_new), l)
                H.check_coset_reps(G.Gn, u_new, l)
                count("orbit_reps_U")
            # same_coset / normalises / check_coset_reps on random quaternions
            r = rng_for(level)
            els = [G.Gn.element_of_norm(q, use_magma=False) for q in (7, 11, 13) if (D * N) % q]
            for x in els:
                for y in els:
                    self.assertEqual(H.same_coset(G.Gn, x, y), hk.same_coset(old.Gn, x, y))
                    count("same_coset")
                self.assertEqual(H.normalises(G.Gn, x), hk.normalises(old.Gn, x))
            self.assertFalse(H.same_coset(G.Gn, els[0], els[1]))
            with self.assertRaises(ValueError):
                H.check_coset_reps(G.Gn, [els[0], els[0]], els[0].reduced_norm())
            with self.assertRaises(ValueError):
                H.check_coset_reps(G.Gn, els, 5 if 5 != els[0].reduced_norm() else 17)

    def test_elements_of_norm_p_has_the_classes_of_qquadratic(self):
        # lc data_management.elements_of_norm_p (Q-Quadratic qa_orbitreps) gives representatives of Gamma \ {nrd = l}; ours are the
        # conjugates of hecke_reps: the same classes (x Gamma = y Gamma  <=>  conj(x) ~ conj(y)). Needs gp with the Q-Quadratic library.
        try:
            import data_management as dm

            gp = dm.init_gp(seed=1)
            dm.elements_of_norm_p(6, 1, 7, gp)
        except Exception as e:  # noqa: BLE001
            self.skipTest("Q-Quadratic gp not available here: %r" % (e,))
        hk = lc_hk()
        done = 0
        for level in SARITH_LEVELS:
            p, D, N = level
            G = new_group(level)
            for l in (7, 11, 13):
                if (D * N) % l == 0:
                    continue
                try:
                    theirs = [G.Gn.B(e) for e in dm.elements_of_norm_p(D, N, l, gp)]
                except Exception as e:  # noqa: BLE001
                    self.skipTest("qa_orbitreps failed: %r" % (e,))
                ours = H.elements_of_norm_p(G.Gn, l)
                self.assertEqual(len(ours), l + 1)
                self.assertEqual(len(theirs), l + 1)
                if not all(G.Gn._is_in_order(t) for t in theirs):
                    continue  # the stored order differs from the one of lc's data: classes not comparable
                # Gamma x = Gamma y iff x y^-1 in the order
                matched = set()
                for t in theirs:
                    js = [j for j, o in enumerate(ours) if G.Gn._is_in_order(t * o**-1)]
                    self.assertEqual(len(js), 1, (level, l))
                    matched.add(js[0])
                self.assertEqual(len(matched), l + 1)
                done += 1
                count("elements_of_norm_p.levels_primes")
        self.assertGreater(done, 0, "no level could be compared")


def rng_for(level):
    import random

    return random.Random(sum(level) * 7919)


class TestCompat(unittest.TestCase):
    def test_install_hecke_reps_replay_verbatim(self):
        hk = lc_hk()
        for level in ((5, 6, 1), (3, 10, 1)):
            G = new_group(level, fresh=True)
            Gn = G.Gn
            reps = list(reversed(Gn.get_hecke_reps(11)))  # a permutation: not what the search returns
            hk.install_hecke_reps(Gn, 11, reps)  # set_cache(tuple(reps), ell, True, None, False); assert get_hecke_reps(ell) == ...
            self.assertEqual(Gn.get_hecke_reps(11), tuple(reps))
            self.assertEqual(Gn.get_hecke_reps(11, use_magma=False), tuple(reps))
            self.assertEqual(Gn.get_hecke_reps(11, True, None, False), tuple(reps))
            # the hecke operators then use the seeded reps
            self.assertEqual({k[0] for k in Gn.get_hecke_data(11)}, set(reps))
            # a different g0 is not served from the seeded cache (the key includes g0)
            self.assertNotEqual(Gn.get_hecke_reps(11, g0=reps[2]), tuple(reps))
            # other l untouched; clear_cache forgets
            self.assertNotEqual(Gn.get_hecke_reps(13), tuple(reps))
            Gn.get_hecke_reps.clear_cache()
            self.assertNotEqual(Gn.get_hecke_reps(11), tuple(reps))
            count("compat.install_hecke_reps")

    def test_signatures_equal_old(self):
        # the old signatures (arithgroup_generic.py:489, :586, :617; cached_method hides them from inspect), written out
        from darmonpoints.groups.base import ArithGroup

        G = ArithGroup()
        expected = {
            "get_hecke_reps": [("l", inspect._empty), ("use_magma", True), ("g0", None), ("progress", False)],
            "get_hecke_data": [("ell", inspect._empty), ("hecke_reps", None), ("use_magma", True), ("g0", None)],
            "get_hecke_ti": [("gk1", inspect._empty), ("gamma", inspect._empty), ("l", None), ("use_magma", False),
                             ("reps", None), ("embedding", None), ("conservative", False)],
        }
        for name, sig in expected.items():
            new = [(k, v.default) for k, v in inspect.signature(getattr(G, name)).parameters.items()]
            self.assertEqual(new, sig, name)
        # and the source of the old module says the same
        import re

        from darmonpoints import arithgroup_generic

        src = inspect.getsource(arithgroup_generic)
        self.assertIn("def get_hecke_reps(self, l, use_magma=True, g0=None, progress=False)", src)
        self.assertIn("def get_hecke_data(self, ell, hecke_reps=None, use_magma=True, g0=None)", src)
        self.assertTrue(re.search(r"def get_hecke_ti\(\s*self,\s*gk1,\s*gamma,\s*l=None,\s*use_magma=False,\s*reps=None,\s*embedding=None,\s*conservative=False,?\s*\)", src))
        count("compat.signatures", 3)

    def test_set_cache_key_uses_g0_and_effective_use_magma(self):
        G = new_group((5, 6, 1), fresh=True).Gn
        base = G.get_hecke_reps(7)
        G.get_hecke_reps.set_cache(base[::-1], 7, True, None, False)
        self.assertEqual(G.get_hecke_reps(7), base[::-1])
        G.get_hecke_reps.set_cache(base[2:] + base[:2], 7, False, base[3], False)
        self.assertEqual(G.get_hecke_reps(7, g0=base[3]), base[2:] + base[:2])
        self.assertEqual(G.get_hecke_reps(7), base[::-1])  # the g0 entry did not overwrite the default one
        self.assertEqual(G.get_hecke_reps(7, g0=base[1])[0], base[1])  # computed
        count("compat.set_cache")


class TestShapiroHints(unittest.TestCase):
    def test_hints_on_gpn(self):
        # C9: stored reps are hints for Gpn (a group without reps of its own under Shapiro): hecke_reps(Gpn, l) starts with the first hint
        # that lies in Gpn's order; without hints (or none in the order) the behaviour is the old one (element_of_norm of Gpn)
        level = (5, 6, 1)
        G = new_group(level, fresh=True)
        default = {l: G.Gpn.get_hecke_reps(l) for l in (7, 11, 13)}
        for l in default:
            self.assertEqual(default[l][0], G.Gpn.element_of_norm(l, use_magma=False, force_sign=True))
        ls = H.install_stored_hecke_reps(G)
        hints = G.Gpn._stored_hecke_g0_hints
        self.assertEqual(sorted(hints), sorted(ZZ(l) for l in ls))
        self.assertEqual(hints[ZZ(7)], H.decode_hecke_reps(G.Gn.B, parts(level)[0].extra["hecke_reps"]["7"]))
        G.Gpn.get_hecke_reps.clear_cache()
        for l in (7, 11, 13):
            lying = [g for g in hints[l] if G.Gpn._is_in_order(g)]  # the real stored ones may or may not lie in the order of Gpn
            reps = G.Gpn.get_hecke_reps(l)
            self.assertEqual(reps[0], lying[0] if lying else default[l][0], l)
            count("shapiro.real_hints_in_order", len(lying))
        # manufactured hints: [not in Gpn's order, then a rep of Gpn's own]: the first one in the order is used, the other is skipped
        l = 7
        outside = G.Gn.get_hecke_reps(l)[0]
        outside = outside if not G.Gpn._is_in_order(outside) else G.Gn.element_of_norm(l, use_magma=False)
        if G.Gpn._is_in_order(outside):  # find an element of norm 7 of Gn outside Gpn's order
            outside = next(x for x in G.Gn.get_hecke_reps(l) if not G.Gpn._is_in_order(x))
        y = default[l][1]
        G.Gpn.__dict__["_stored_hecke_g0_hints"] = {ZZ(l): (outside, y)}
        G.Gpn.get_hecke_reps.clear_cache()
        reps = G.Gpn.get_hecke_reps(l)
        self.assertEqual(reps[0], y)
        self.assertNotEqual(reps, default[l])
        self.assertEqual(len(reps), l + 1)
        H.validate_hecke_reps(G.Gpn, l, reps, full=True)
        # an explicit g0 wins over the hints
        self.assertEqual(G.Gpn.get_hecke_reps(l, g0=default[l][2])[0], default[l][2])
        # hints for another l are not used; no hints at all: old behaviour
        self.assertEqual(G.Gpn.get_hecke_reps(11), default[11] if not [g for g in hints[ZZ(11)] if G.Gpn._is_in_order(g)] else G.Gpn.get_hecke_reps(11))
        # Gn (no hints on it) is seeded with the stored list itself, a hint-free group computes its own
        self.assertEqual(G.Gn.get_hecke_reps(7), H.decode_hecke_reps(G.Gn.B, parts(level)[0].extra["hecke_reps"]["7"]))
        self.assertNotIn("_stored_hecke_g0_hints", G.Gn.__dict__)
        other = new_group((3, 10, 1), fresh=True)
        self.assertEqual(H.install_stored_hecke_reps(other), [])  # nothing stored: nothing installed
        self.assertNotIn("_stored_hecke_g0_hints", other.Gpn.__dict__)
        # a stored entry that is wrong is refused
        G2 = new_group(level, fresh=True)
        entry = G2._record.extra["hecke_reps"]["7"]
        G2._record.extra["hecke_reps"]["7"] = dict(entry, reps=entry["reps"][:5])
        from darmonpoints.core.errors import StoredGroupMismatch

        with self.assertRaises(StoredGroupMismatch):
            H.install_stored_hecke_reps(G2)
        G2 = new_group(level, fresh=True)
        entry = G2._record.extra["hecke_reps"]["7"]
        G2._record.extra["hecke_reps"]["7"] = dict(entry, reps=[entry["reps"][0]] * 8)  # right number, one coset
        self.assertEqual(H.install_stored_hecke_reps(G2, validate=False)[0], 7)
        with self.assertRaises(StoredGroupMismatch):
            H.validate_hecke_reps(G2.Gn, 7, G2.Gn.get_hecke_reps(7), full=True)
        count("shapiro.rejections", 2)

    def test_up_reps_local(self):
        for level in SARITH_LEVELS:
            G = new_group(level)
            reps = G.get_Up_reps()
            for prec in (5, 20, 60):
                loc = H.up_reps_local(G, prec)
                self.assertEqual(len(loc), level[0])
                self.assertEqual(loc, [G.embed(g, prec) for g in reps])
                self.assertTrue(all(m[1, 0].valuation() > 0 for m in loc), (level, prec))
                wrapped = H.up_reps_local(G, prec, S0=lambda m, check: ("S0", m, check))
                self.assertEqual([w[1] for w in wrapped], loc)
                self.assertTrue(all(w[2] is False for w in wrapped))
            self.assertEqual(H.up_reps_local(G, None), reps)
            count("up_reps_local")

    def test_hecke_ti_up(self):
        # l = None: U_p on the generators of Gpn (the group of level pN), with the embedding test of the old code
        for level in ((5, 6, 1), (3, 10, 1)):
            G = new_group(level)
            reps = tuple(G.get_Up_reps())  # get_hecke_ti takes hashable arguments, as the old cached_method
            Gpn = G.Gpn
            for gamma in Gpn.gens()[:4]:
                for g in reps:
                    ti = Gpn.get_hecke_ti(g, gamma, None, False, reps=reps)
                    self.assertTrue(Gpn._is_in_order(ti.quaternion_rep))
                    self.assertTrue(G.embed(ti.quaternion_rep, 20)[1, 0].valuation() > 0)
                    count("hecke_ti.up")
            # the embedding test is called at precision 20 for l = None and never for a Hecke operator T_l. Old defect, ported: the test
            # never rejects (``if l is None and cond: ... else: ...`` accepts the candidate in both branches)
            calls = []

            def emb(g, prec):
                calls.append(prec)
                return G.embed(g, prec)

            Gpn.get_hecke_ti(reps[0], Gpn.gens()[0], None, False, reps=reps, embedding=emb)
            self.assertTrue(calls and set(calls) == {20}, calls)
            del calls[:]
            Gpn.get_hecke_ti(Gpn.get_hecke_reps(7)[0], Gpn.gens()[0], 7, False, reps=Gpn.get_hecke_reps(7), embedding=emb)
            self.assertEqual(calls, [])
            self.assertEqual(
                Gpn.get_hecke_ti(reps[0], Gpn.gens()[0], None, False, reps=reps, embedding=lambda g, prec: G.embed(g, prec) * 0 + 1).quaternion_rep,
                Gpn.get_hecke_ti(reps[0], Gpn.gens()[0], None, False, reps=reps).quaternion_rep,
            )
            with self.assertRaises(RuntimeError):  # ti not found: no representative gives an element of the order
                Gpn.get_hecke_ti(reps[0] * 5, Gpn.gens()[0], None, False, reps=reps[:1])
            # conservative: all candidates are tried; the match is unique for U_p
            t = Gpn.get_hecke_ti(reps[0], Gpn.gens()[0], None, False, reps=reps, conservative=True)
            self.assertEqual(t.quaternion_rep, Gpn.get_hecke_ti(reps[0], Gpn.gens()[0], None, False, reps=reps).quaternion_rep)


if __name__ == "__main__":
    unittest.main()
