"""WP 2c part ii, oracle item 9: Hecke representatives, data, matrices and characteristic polynomials of the 7 stored
levels, new (``groups.hecke_reps`` through ``Store.load_parts`` + ``BigArithGroup.from_parts``) against the OLD object
(``groups.store.load_group``, rebuilt without Magma), against lc ``hecke_killers`` (read-only), against the stored
``hecke_reps`` of ``5_6_1`` and against PARI's modular forms (Eichler-Shimura, C5).

Only primes ``l`` not dividing ``D * N`` (C2); for ``l | D`` the old loop does not terminate, for ``l | N`` the new code
deliberately raises although the old loop can end (``TestErrors``; ``test_review_fix_ii``). Tests that build an old group run in a forked child.
"""
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, PolynomialRing, divisors, matrix, prime_divisors
from sage.libs.pari import pari

from darmonpoints.groups import store
from darmonpoints.groups.hecke_reps import hecke_reps
from darmonpoints.sgroups import hecke as H

from ._helpers import STORE, count, dump_counts, isolated, label, new_group, parts, read_checks, require_store

# C2: l prime to D * N (l = p allowed); 5_6_1 also the stored primes (below)
LISTS = {
    (3, 10, 1): [3, 7, 11, 13],
    (3, 10, 7): [3, 11, 13],
    (3, 14, 5): [3, 11, 13],
    (5, 14, 3): [5, 11, 13],
    (5, 6, 1): [5, 7, 11, 13, 17],  # 17: the seeded random extra prime of C2
    (5, 6, 7): [5, 11, 13],
    (7, 6, 5): [7, 11, 13],
}
Qx = PolynomialRing(QQ, "x")


def tearDownModule():
    dump_counts("test_hecke_stored")


def fresh_old(level):
    G = store.load_group(*level, [STORE])
    G.Gn.get_hecke_reps.clear_cache()  # the old object seeds the stored reps (5_6_1): compare the search
    return G


def same(tc, a, b, msg=""):
    tc.assertEqual(type(a), type(b), msg)
    tc.assertEqual(a, b, msg)


def es_charpoly(D, N, l):
    """The Eichler-Shimura expectation (C5): prod_{M | N} charpoly(T_l | S_2(Gamma_0(D M))^new)^(2 sigma_0(N/M))."""
    pari.allocatemem(10**9)
    ans = Qx(1)
    for M in divisors(N):
        mf = pari.mfinit([D * M, 2], 0)
        if int(pari.mfdim(mf)) == 0:
            continue
        T = matrix(QQ, pari.mfheckemat(mf, l))
        ans *= Qx(T.charpoly()) ** (2 * len(divisors(N // M)))
    return ans


def lc_hk():
    from level_computations import hecke_killers

    return hecke_killers


def make_level_test(level):
    def test(self):
        require_store()
        D, N, p = level[1], level[2], level[0]
        old, G = fresh_old(level), new_group(level, fresh=True)
        hk = lc_hk()
        Gn_old, Gn = old.Gn, G.Gn
        lab = label(level)
        for l in LISTS[level]:
            ro = Gn_old.get_hecke_reps(l)
            rn = Gn.get_hecke_reps(l)
            self.assertIs(type(rn), tuple)
            same(self, rn, ro, (lab, l, "reps"))
            self.assertTrue(all(type(a) is type(b) for a, b in zip(rn, ro)))
            self.assertTrue(all(hash(r) is not None for r in rn))
            # valid set: number, norm, in the order, distinct cosets
            self.assertEqual(len(rn), l + 1)
            hk.check_coset_reps(Gn_old, rn, l)
            H.check_coset_reps(Gn, rn, l)
            H.validate_hecke_reps(Gn, l, rn, full=True)
            count("reps.levels_primes")
            # the same g0 as the old object's first rep (the default one): the same list
            same(self, Gn.get_hecke_reps(l, g0=rn[0]), Gn_old.get_hecke_reps(l, g0=ro[0]), (lab, l, "g0 = first"))
            # another g0
            ro2, rn2 = Gn_old.get_hecke_reps(l, g0=ro[1]), Gn.get_hecke_reps(l, g0=rn[1])
            same(self, rn2, ro2, (lab, l, "g0"))
            self.assertEqual(rn2[0], rn[1])
            self.assertNotEqual(rn2, rn)
            count("reps.g0")
            # data and ti
            d_old = Gn_old.get_hecke_data(l, hecke_reps=ro)
            d_new = Gn.get_hecke_data(l, hecke_reps=rn)
            self.assertEqual(set(d_old), set(d_new), (lab, l, "hecke_data keys"))
            self.assertEqual(len(d_new), len(Gn.gens()) * (l + 1))
            for k, v in d_old.items():
                w = d_new[k]
                self.assertEqual(w.quaternion_rep, v.quaternion_rep, (lab, l, k))
                self.assertIs(type(w.quaternion_rep), type(v.quaternion_rep))
                self.assertIs(w.parent(), Gn)
                count("hecke_data.entries")
            for k in list(d_old)[:4]:
                self.assertEqual(d_new[k].word_rep, d_old[k].word_rep, (lab, l, "word"))
                count("hecke_data.words")
            gam = Gn.gens()[0]
            t_new = Gn.get_hecke_ti(rn[0], gam, l, False, reps=rn)
            t_old = Gn_old.get_hecke_ti(ro[0], Gn_old.gens()[0], l, True, reps=ro)
            self.assertEqual(t_new.quaternion_rep, t_old.quaternion_rep)
            # the matrix on Z^n (entrywise) and on the free part (charpoly)
            Mo = hk.operator_matrix(Gn_old, "T", l, ro)
            Mn = H.hecke_lift_matrix(Gn, l, rn)
            self.assertEqual(Mn, Mo, (lab, l, "lift matrix"))
            count("hecke_lift_matrix.entries", Mn.nrows() * Mn.ncols())
            ad = hk.abelianization_data(Gn_old)
            Tbar_old = hk.induced_matrix(Mo, ad["A"])
            Tn = H.abelianization_hecke_matrix(G, l)
            P, S = H.free_quotient(Gn)
            self.assertEqual(Tn.nrows(), ad["rank"], (lab, l))
            self.assertEqual(Tn * P, P * Mn, (lab, l, "intertwining"))  # entrywise: a transposed Tn fails here
            self.assertEqual(Qx(Tn.charpoly()), Qx(Tbar_old.charpoly()), (lab, l, "charpoly vs lc"))
            # Eichler-Shimura (C5)
            self.assertEqual(Qx(Tn.charpoly()), es_charpoly(D, N, l), (lab, l, "Eichler-Shimura"))
            count("charpoly.levels_primes")
            count("charpoly.degree", Tn.nrows())
        # T_l and T_l' commute on the free part
        ls = LISTS[level]
        Ts = {l: H.abelianization_hecke_matrix(G, l) for l in ls}
        for l1 in ls:
            for l2 in ls:
                self.assertEqual(Ts[l1] * Ts[l2], Ts[l2] * Ts[l1])
        count("charpoly.commuting_pairs", len(ls) ** 2)

    test.__name__ = "test_level_%s" % label(level)
    return test


class TestStoredLevels(unittest.TestCase):
    pass


for _lv in LISTS:
    _t = make_level_test(_lv)
    setattr(TestStoredLevels, _t.__name__, _t)
isolated(TestStoredLevels)


@isolated
class TestStored561(unittest.TestCase):
    def test_stored_reps_are_installed_and_found(self):
        require_store()
        level = (5, 6, 1)
        G = new_group(level, fresh=True)
        old = store.load_group(*level, [STORE])  # the old object installs the stored reps
        rec = parts(level)[0]
        stored = rec.extra["hecke_reps"]
        ls = H.install_stored_hecke_reps(G)
        self.assertEqual(ls, [int(k) for k in stored])
        self.assertEqual(len(ls), 22)
        for l in ls:
            reps = G.Gn.get_hecke_reps(l)
            self.assertIs(type(reps), tuple)
            self.assertEqual(reps, H.decode_hecke_reps(G.Gn.B, stored[str(l)]))
            self.assertEqual(reps, old.Gn.get_hecke_reps(l))
            # also under use_magma=False / a keyword call
            self.assertEqual(G.Gn.get_hecke_reps(l, use_magma=False), reps)
            self.assertEqual(G.Gn.get_hecke_reps(l, True, None, False), reps)
            # seeded with g0 = the first stored rep: the search gives the stored list again (small l)
            if l <= 31:
                self.assertEqual(hecke_reps(G.Gn, l, g0=reps[0]), reps)
                count("stored.search_from_g0")
            H.validate_hecke_reps(G.Gn, l, reps, full=True)
            count("stored.primes")
        # a g0 different from the stored one is computed, not read from the seeded cache
        other = G.Gn.get_hecke_reps(7, g0=G.Gn.get_hecke_reps(7)[1])
        self.assertNotEqual(other, G.Gn.get_hecke_reps(7))

    def test_gpn_recorded_spectrum(self):
        # golden T0-02: 2 in spec(T_13), -4 in spec(T_7) on the group of level 5 * 6 (S_2(Gamma_0(30))^new = 30a)
        require_store()
        G = new_group((5, 6, 1), fresh=True)
        for l, a in ((7, -4), (13, 2)):
            T = H.abelianization_hecke_matrix(G, l, group="Gpn")
            self.assertEqual(T.nrows(), 2)
            self.assertEqual(Qx(T.charpoly()), (Qx.gen() - a) ** 2, (l, a))
            self.assertEqual(Qx(T.charpoly()), es_charpoly(6, 5, l))
            count("gpn.spectrum")


class TestErrors(unittest.TestCase):
    def test_hecke_reps_errors_for_l_dividing_DN(self):
        # the new code raises at once for ramified l | D (old: an endless loop); l | N is U_l as old (test_l_divides_level)
        for level, ls in (((5, 6, 1), (2, 3)), ((3, 10, 7), (5,)), ((3, 10, 7), (2,)), ((7, 6, 5), (2, 3))):
            G = new_group(level)
            for l in ls:
                with self.assertRaises(ValueError) as cm:
                    G.Gn.get_hecke_reps(l)
                self.assertIn("l = %s" % l, str(cm.exception))
                self.assertIn(str(level[1] * level[2]), str(cm.exception))
                self.assertIn("U_l / W_l", str(cm.exception))
                with self.assertRaises(ValueError):
                    G.Gn.get_hecke_data(l)
                count("errors.l_divides_DN")
        # l = p divides the level of Gpn: there are p representatives (U_p), p + 1 for Gn
        G = new_group((5, 6, 1))
        self.assertEqual(len(G.Gn.get_hecke_reps(5)), 6)
        self.assertEqual(len(G.Gpn.get_hecke_reps(5)), 5)

    def test_wp_hook_and_infinity(self):
        from sage.all import Infinity

        G = new_group((5, 6, 1))
        self.assertEqual(G.Gn.get_hecke_reps(-Infinity), (G.wp(),))
        self.assertEqual(G.Gpn.get_hecke_reps(-Infinity), (G.wp(),))
        from darmonpoints.groups.matrix import MatrixGroup

        u = MatrixGroup(5, grouptype="PSL2").get_hecke_reps(Infinity)
        self.assertEqual(len(u), 1)
        self.assertEqual(u[0].determinant(), -1)
        # a group without wp: a clear AttributeError, not an obscure one
        from darmonpoints.groups.base import ArithGroup

        with self.assertRaises(AttributeError) as cm:
            ArithGroup().get_hecke_reps(-Infinity)
        self.assertIn("wp", str(cm.exception))
        count("infinity")


if __name__ == "__main__":
    unittest.main()
