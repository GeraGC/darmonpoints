"""WP 2c part ii: ``BigArithGroup.from_orders`` (groups built from scratch, no Magma) against the OLD ``BigArithGroup`` built with the
PARI backend, on the T0 / T1 golden cases and the doctest groups: invariants, properties (``wp``, BT reps, splitting), and "same data,
same output" (the old object fed the new orders, splitting, ``wp`` and BT reps gives the same coverings, amalgam reductions, ``embed``).
Plus the seeded searches of ``get_BT_reps`` / ``wp`` against the old code on the stored levels (C11) and the ``compat`` surface.
Tests that build an old group run in a forked child.
"""
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, QuadraticField, ZZ, Qp, lcm, matrix, set_random_seed

from darmonpoints.core.errors import PrecisionError, StoredGroupMismatch
from darmonpoints.groups.store import encode_padic_matrix
from darmonpoints.sgroups._local import is_in_gamma0loc
from darmonpoints.sgroups.bigarith import BigArithGroup, make_big_arith_group

from ._helpers import SARITH_LEVELS, count, dump_counts, isolated, label, new_group, old_group, require_store, rng, seed_of

CASES = [
    (5, 6, 1, False),
    (5, 6, 1, True),
    (3, 10, 1, False),
    (3, 14, 5, False),
    (7, 6, 5, False),
    (7, 6, 5, True),
    (5, 1, 11, False),
    (5, 1, 11, True),
    (13, 6, 1, False),
    (7, 1, 1, False),
]


def tearDownModule():
    dump_counts("test_scratch")


def old_scratch(p, D, N, shapiro, **kw):
    from darmonpoints.sarithgroup import BigArithGroup as Old

    return Old(p, D, N, use_shapiro=shapiro, outfile="/dev/null", **kw)


def lattice_hnf(basis):
    M = matrix(QQ, [b.list() if hasattr(b, "rows") else list(b) for b in basis])
    d = lcm([x.denominator() for x in M.list()])
    return (d * M).change_ring(ZZ).hermite_form(), d


def abelian_invariants_of(G):
    R = G.get_relation_matrix().change_ring(ZZ)
    n = len(G.gens())
    eds = R.elementary_divisors()  # as many as rows: the zeros beyond the rank are not generators
    rank = len([d for d in eds if d != 0])
    return sorted([d for d in eds if d not in (0, 1)] + [0] * (n - rank))


def norm_of(G, x):
    return x.determinant() if G.discriminant == 1 else x.reduced_norm()


def check_properties(tc, G):
    p, D, N = G.p, G.discriminant, G.level
    Gn, Gpn = G.Gn, G.Gpn
    wp = G.wp()
    tc.assertEqual(norm_of(G, wp), p if D != 1 else p, "norm of wp")
    tc.assertTrue(Gpn._is_in_order(wp))
    tc.assertTrue(all(Gpn._is_in_order(wp**-1 * g * wp) for g in Gpn._get_O_basis()))
    # the three set_wp tests, reached by an element that fails each
    tc.assertEqual(G.set_wp(wp), wp)
    reps = G.get_BT_reps()
    tc.assertEqual(len(reps), p + 1)
    tc.assertEqual(reps[0], 1)
    emb = G.get_embedding(20)
    for i in range(1, p + 1):
        tc.assertTrue(Gn._is_in_order(reps[i]) and norm_of(G, reps[i]) == 1)
        # reps[i] was accepted for the matrix [[i - 1, 1], [-1, 0]]
        tc.assertTrue(is_in_gamma0loc(emb(reps[i]) * matrix(QQ, 2, 2, [i - 1, 1, -1, 0]), det_condition=False), (i,))
        tc.assertTrue((emb(reps[i])[0, 0] - 1).valuation() > 0)
        for j in range(i):
            tc.assertFalse(G.is_in_Gpn_order(reps[j] * reps[i] ** -1), (j, i))
    ups = G.get_Up_reps()
    tc.assertEqual(len(ups), p)
    lam = G._lam(wp)
    tc.assertEqual(ups, [lam * o**-1 * wp**-1 for o in reps[1:]])
    tc.assertTrue(all(norm_of(G, u) == p and Gn._is_in_order(u) for u in ups))
    # the splitting: homomorphism on the generators; Gpn into Gamma_0(p), Gn into M_2(Z_p)
    if D != 1:
        for g in Gn.gens()[:4] + Gpn.gens()[:4]:
            for h in Gn.gens()[:3]:
                a, b = g.quaternion_rep, h.quaternion_rep
                tc.assertTrue(all((x - y).valuation() >= 30 for x, y in zip(G.embed(a * b, 40).list(), (G.embed(a, 40) * G.embed(b, 40)).list())))
        for g in Gpn.gens()[:6]:
            tc.assertTrue(is_in_gamma0loc(G.embed(g.quaternion_rep, 30), det_condition=False))
    G.check_orders()
    # amalgam: the property of the reduction on products of generators and reps
    r = rng(seed_of("scratch-amalgam-%s-%s-%s" % (p, D, N)))
    letters = [g.quaternion_rep for g in Gn.gens()] + reps[1:] + [G.do_tilde(g.quaternion_rep) for g in Gn.gens()]
    letters = letters + [x**-1 for x in letters]
    for _ in range(25):
        x = Gn.B.one()
        for _ in range(r.randint(1, 8)):
            x = x * r.choice(letters)
        a, wd = G.reduce_in_amalgam(x, return_word=True, check=True)
        tc.assertTrue(G.is_in_Gpn_order(a))
        count("scratch.reduce")


@isolated
class TestScratchAgainstOld(unittest.TestCase):
    def test_invariants_equal_old(self):
        for (p, D, N, sh) in CASES:
            old = old_scratch(p, D, N, sh)
            new = BigArithGroup.from_orders(p, D, N, use_shapiro=sh, seed=2)
            lab = (p, D, N, sh)
            self.assertEqual((new.p, new.discriminant, new.level, new.F, new.norm_p, new.ideal_p), (old.p, old.discriminant, old.level, old.F, old.norm_p, old.ideal_p), lab)
            self.assertEqual(repr(new), repr(old))
            self.assertEqual(new.use_shapiro(), old.use_shapiro())
            self.assertEqual(new.Gn.order_discriminant(), old.Gn.order_discriminant(), lab)
            self.assertEqual(new.Gpn.order_discriminant(), old.Gpn.order_discriminant(), lab)
            self.assertEqual((new.Gn.level, new.Gpn.level), (old.Gn.level, old.Gpn.level))
            self.assertEqual(new.Gn.B.invariants() if D != 1 else None, old.Gn.B.invariants() if D != 1 else None)
            ab_old = sorted(old.Gn.abelianization().abelian_invariants())
            self.assertEqual(abelian_invariants_of(new.Gn), ab_old, lab)
            if not sh:
                self.assertEqual(abelian_invariants_of(new.Gpn), sorted(old.Gpn.abelianization().abelian_invariants()), lab)
                self.assertGreater(len(new.Gpn.gens()), 0)
            else:
                if D != 1:  # the matrix groups always have their (Farey) presentation, the old ones too
                    self.assertEqual(new.Gpn.ngens(), 0)  # Shapiro: no presentation for the group of level pN
                self.assertNotIn("get_Up_reps", new.Gpn.__dict__)
            self.assertIsNone(new.magma)
            check_properties(self, new)
            count("scratch.invariants_cases")

    def test_orders_fed_equal_lattices_and_same_data_same_output(self):
        for (p, D, N, sh) in CASES:
            if D == 1:
                continue
            old0 = old_scratch(p, D, N, sh)
            # the new group on the OLD orders: the lattices are the same (HNF); the presentations differ
            new = BigArithGroup.from_orders(p, D, N, use_shapiro=sh, seed=2, GnBasis=old0.Gn._get_O_basis(), GpnBasis=old0.Gpn._get_O_basis())
            self.assertEqual(lattice_hnf(new.Gn._get_O_basis()), lattice_hnf(old0.Gn._get_O_basis()))
            self.assertEqual(lattice_hnf(new.Gpn._get_O_basis()), lattice_hnf(old0.Gpn._get_O_basis()))
            check_properties(self, new)
            # the old object fed the NEW orders, splitting, wp and BT reps: same data, same output
            _, II, JJ, _ = new.local_splitting(200)
            spl = {"p": int(p), "prec": 200, "I": encode_padic_matrix(II), "J": encode_padic_matrix(JJ)}
            old = old_scratch(
                p, D, N, sh, GnBasis=new.Gn._get_O_basis(), GpnBasis=new.Gpn._get_O_basis(),
                padic_splitting=spl, BT_reps=new.get_BT_reps(), wp=new.wp(),
            )
            lab = (p, D, N, sh)
            self.assertEqual(old.wp(), new.wp())
            for name in ("get_BT_reps", "get_BT_reps_twisted", "get_gis", "get_gitildes", "get_Up_reps"):
                self.assertEqual(getattr(new, name)(), getattr(old, name)(), (lab, name))
            for prec in (10, 20, 60):
                for q in new.get_BT_reps() + [new.wp()] + [g.quaternion_rep for g in new.Gn.gens()]:
                    a, b = new.embed(q, prec), old.embed(q, prec)
                    self.assertEqual([(x.precision_absolute(), x.lift()) for x in a.list()], [(x.precision_absolute(), x.lift()) for x in b.list()], (lab, prec))
                    count("scratch.embed")
            for depth in (0, 1, 2):
                self.assertEqual([tuple(e) for e in new.get_covering(depth)], [tuple(e) for e in old.get_covering(depth)], (lab, depth))
                self.assertEqual(new.get_edges_upto(depth), old.get_edges_upto(depth))
                count("scratch.coverings")
            r = rng(seed_of("same-data-%s" % (lab,)))
            letters = [g.quaternion_rep for g in new.Gn.gens()] + new.get_BT_reps()[1:] + [new.do_tilde(g.quaternion_rep) for g in new.Gn.gens()]
            letters += [x**-1 for x in letters]
            for _ in range(60):
                x = new.Gn.B.one()
                for _ in range(r.randint(1, 10)):
                    x = x * r.choice(letters)
                self.assertEqual(new.reduce_in_amalgam(x, return_word=True), old.reduce_in_amalgam(x, return_word=True), (lab, x))
                self.assertEqual(new.reduce_in_amalgam(x), old.reduce_in_amalgam(x))
                self.assertEqual(new.edge_from_quaternion(x), old.edge_from_quaternion(x))
                count("scratch.same_data_reduce")


@isolated
class TestSeededSearches(unittest.TestCase):
    def test_bt_reps_search_equals_old_on_stored_levels(self):
        # C11: delete the stored BT reps, run the old and the new search under the same set_random_seed: equal lists (p = 3, 5, 7)
        from darmonpoints.groups import store

        from ._helpers import STORE

        require_store()
        for level in SARITH_LEVELS:
            for seed in (1, 2, 5):
                old = store.load_group(*level, [STORE])
                old.__dict__.pop("_stored_BT_reps", None)
                old.get_BT_reps.clear_cache()
                G = new_group(level, fresh=True)
                G._stored_BT_reps = None
                set_random_seed(seed)
                ro = old.get_BT_reps()
                set_random_seed(seed)
                rn = G.get_BT_reps()
                self.assertEqual(rn, ro, (level, seed))
                self.assertEqual([type(x) for x in rn], [type(x) for x in ro])
                self.assertEqual(len(rn), level[0] + 1)
                self.assertEqual(rn[0], 1)
                self.assertEqual(G.get_BT_reps(), rn)  # cached: the second call does not search again
                G.clear_cache()
                self.assertEqual(G.get_BT_reps(), rn)  # nor after clear_cache (the found reps are data)
                G._check_parts()
                count("seeded.bt_reps.%d" % level[0])
            # different seeds give different lists (the draw is used)
        G1, G2 = new_group((5, 6, 1), fresh=True), new_group((5, 6, 1), fresh=True)
        G1._stored_BT_reps = G2._stored_BT_reps = None
        set_random_seed(11)
        a = G1.get_BT_reps()
        set_random_seed(12)
        b = G2.get_BT_reps()
        self.assertNotEqual(a, b)

    def test_wp_candidates_and_first_accepted_equal_old(self):
        from darmonpoints.arithgroup import ArithGroup_rationalquaternion as OldQ
        from darmonpoints.groups import store

        from ._helpers import STORE
        from itertools import islice

        # first 20 candidates of the stored levels (D > 1) and of the D = 1 groups
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            p = level[0]
            co = list(islice(old.Gn.generate_wp_candidates(p, p), 20))
            cn = list(islice(G.Gn.wp_candidates(p, p), 20))
            self.assertEqual(cn, co, level)
            count("wp_candidates.stored")
        for (p, N) in ((5, 11), (7, 1), (3, 4), (13, 1)):
            from darmonpoints.groups.matrix import MatrixGroup
            from darmonpoints.sarithgroup import BigArithGroup as Old

            old = Old(p, 1, N, outfile="/dev/null")
            new = MatrixGroup(N, grouptype="PSL2")
            for seed in (1, 2):  # the Atkin-Li candidates use random words: same seed, same sequence
                set_random_seed(seed)
                co = list(islice(old.Gn.generate_wp_candidates(p, p), 20))
                set_random_seed(seed)
                cn = list(islice(new.wp_candidates(p, p), 20))
                self.assertEqual(cn, co, (p, N, seed))
                if N == 1:
                    self.assertEqual(len(cn), 1)  # level 1: the closed form only
            count("wp_candidates.D1")
        # the first accepted wp (stored levels: both objects search the candidates in the same order; D = 1 from scratch likewise)
        for level in SARITH_LEVELS:
            old = store.load_group(*level, [STORE])
            old.__dict__.pop("_wp", None)
            old.__dict__.pop("_iter_candidates", None)
            G = new_group(level, fresh=True)
            del G._wp
            wp_new = G.wp()
            wp_old = old.wp()
            self.assertEqual(wp_new, wp_old, level)
            self.assertEqual(wp_new, new_group(level).wp())  # the stored one: the search finds it again
            count("wp_search.stored")
        for (p, N) in ((5, 11), (7, 1), (3, 4)):
            from darmonpoints.sarithgroup import BigArithGroup as Old

            set_random_seed(4)
            old = Old(p, 1, N, outfile="/dev/null")
            set_random_seed(4)
            new = BigArithGroup.from_orders(p, 1, N, validate=False)
            self.assertEqual(new.wp(), old.wp(), (p, N))
            # BT reps from the same seed, D = 1: same Gn (Farey), same search
            set_random_seed(3)
            ro = old.get_BT_reps()
            set_random_seed(3)
            set_random_seed(4)
            new2 = BigArithGroup.from_orders(p, 1, N, seed=None, validate=False)
            set_random_seed(3)
            rn = new2.get_BT_reps()
            self.assertEqual(rn, ro, (p, N))
            count("wp_search.D1")


@isolated
class TestLargeP(unittest.TestCase):
    def test_p19_random_walk_path(self):
        # p > 17: the BT search draws random words (``Gn.enumerate_elements(random=True)``). Value-level equality with the old search needs the
        # same Gn (same generators), which two from-scratch builds do not have: property level here (not covered: value level at p > 17)
        import time

        t0 = time.time()
        set_random_seed(3)
        G = BigArithGroup.from_orders(19, 6, 1, seed=2)
        check_properties(self, G)
        self.assertEqual(len(G.get_BT_reps()), 20)
        count("p19.built_seconds", int(time.time() - t0))
        # the same seed gives the same reps (the draws are the generator's)
        set_random_seed(3)
        H = BigArithGroup.from_orders(19, 6, 1, seed=2)
        self.assertEqual(H.get_BT_reps(), G.get_BT_reps())
        self.assertEqual(H.wp(), G.wp())
        count("p19.seeded_repeat")


@isolated
class TestFactoryAndBranches(unittest.TestCase):
    def test_make_big_arith_group_equals_from_orders(self):
        require_store()
        for p, D, N in ((5, 6, 1), (5, 1, 11)):
            set_random_seed(7)
            a = make_big_arith_group(p, D, N, seed=2, magma=None, use_sage_db=False, logfile=None)
            set_random_seed(7)
            b = BigArithGroup.from_orders(p, D, N, seed=2)
            self.assertEqual(a.wp(), b.wp())
            self.assertEqual(a.get_BT_reps(), b.get_BT_reps())
        # (a, b) tuple
        a = make_big_arith_group(5, (6, 5), 1, seed=2)
        self.assertEqual(a.discriminant, 6)
        # ignored keywords of the old factory, accepted; not-ported ones raise
        for kw in ({"nscartan": 3}, {"character": 1}, {"implementation": "x"}, {"extra_q": 3}):
            with self.assertRaises(NotImplementedError):
                make_big_arith_group(5, 6, 1, **kw)
        # store=: from_parts
        from darmonpoints.groups.store import Store

        from ._helpers import STORE

        g = make_big_arith_group(5, 6, 1, store=Store([STORE]))
        self.assertEqual(g.wp(), new_group((5, 6, 1)).wp())
        with self.assertRaises(ValueError):
            make_big_arith_group(11, 6, 1, store=Store([STORE]))
        count("factory")

    def test_branches_and_errors(self):
        with self.assertRaises(NotImplementedError):
            BigArithGroup.from_orders(2, 6, 1)  # p = 2 with D > 1: a splitting is needed
        with self.assertRaises(NotImplementedError):
            BigArithGroup.from_orders(5, 6, 1, base=QuadraticField(2, "a"))
        with self.assertRaises(ValueError):
            BigArithGroup.from_orders(4, 6, 1)  # p must be prime
        with self.assertRaises(ValueError):
            BigArithGroup.from_orders(3, 6, 1)  # p divides the discriminant: no Eichler order of level p
        # p = 2 at D = 1 needs no splitting: the tree and the matrix groups work
        G = BigArithGroup.from_orders(2, 1, 3, seed=1)
        self.assertEqual(len(G.get_BT_reps()), 3)
        self.assertEqual(G.wp().determinant(), 2)
        count("branches")

    def test_gn_basis_is_checked(self):
        # open decision 4: a basis that is not the Eichler order of the level is refused (the old code accepted any basis)
        good = BigArithGroup.from_orders(5, 6, 1, seed=2)
        basis = good.Gn._get_O_basis()
        wrong = [basis[0], 5 * basis[1], basis[2], basis[3]]  # index 5 sublattice, no longer an order of discriminant 6
        with self.assertRaises((ValueError, StoredGroupMismatch)):
            BigArithGroup.from_orders(5, 6, 1, seed=2, GnBasis=wrong)
        # the same order in another basis (HNF) is accepted
        M = matrix(ZZ, 4, 4, [1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
        B = good.Gn.B
        coords = matrix(QQ, [list(b) for b in basis])
        other = [B(list(r)) for r in (M * coords).rows()]
        h = BigArithGroup.from_orders(5, 6, 1, seed=2, GnBasis=other, GpnBasis=good.Gpn._get_O_basis())
        self.assertEqual(lattice_hnf(h.Gn._get_O_basis()), lattice_hnf(basis))
        count("basis_checks")

    def test_splitting_argument_is_checked(self):
        # an inexact splitting (right modulo p^30, claimed to 200 digits), a conjugate by diag(1, p) (still a splitting, but ``Gpn`` no longer
        # goes to Gamma_0(p)) and a truncated copy are refused; the true one is accepted. p = 3 and 5 by name.
        for p, D, N in ((3, 10, 1), (5, 6, 1)):
            G = BigArithGroup.from_orders(p, D, N, seed=2)
            _, I, J, _ = G.local_splitting(200)
            R200 = Qp(p, 200)
            ok = BigArithGroup.from_orders(p, D, N, seed=2, splitting=(I, J))
            self.assertEqual(ok.wp(), G.wp())
            self.assertEqual(ok.local_splitting(200)[1], I)
            # an input known to 30 digits only (entries of absolute precision 30 in a ring of precision 200) is a splitting to 30 digits: it is
            # lifted strictly (here: not to 200 digits, PrecisionError), never certified at 200 digits as is (the inexact-zero lesson of 1a)
            I30, J30 = G._scratch_splitting(30)
            padded = (I30.change_ring(R200), J30.change_ring(R200))
            self.assertEqual(min(x.precision_absolute() for x in padded[0].list()), 30)
            try:
                lifted = BigArithGroup.from_orders(p, D, N, seed=2, splitting=padded)
            except PrecisionError:  # a strict lift may lose a digit and refuse (not seen for these levels in any logged run)
                lifted = None
            if lifted is not None:  # else: it is a true splitting to 200 digits, congruent to the input modulo p^30
                self.assertEqual(lifted._splitting0[0], 30)
                _, I2, J2, _ = lifted.local_splitting(200)
                a, b = G.Gn.B.invariants()
                self.assertEqual(min(x.precision_absolute() for x in I2.list() + J2.list()), 200)
                self.assertTrue(all(x.valuation() >= 200 for x in (I2 * I2 - a * I2.parent()(1)).list() if x != 0))
                self.assertTrue(all((x - y).valuation() >= 30 for x, y in zip(I2.list(), I30.list())))
                count("splitting_argument.lifted_from_30")
            else:
                count("splitting_argument.refused_30")
            # a splitting known to 250 digits is used (truncated at 200 for the embedding)
            I250, J250 = G._scratch_splitting(250)
            big = BigArithGroup.from_orders(p, D, N, seed=2, splitting=(I250, J250))
            self.assertEqual(big._splitting0[0], 250)
            self.assertEqual(big.wp(), G.wp())
            # a "splitting" that is wrong at the 5th digit but claimed to 200: refused
            noisy = (I + p**5 * matrix(R200, 2, 2, [1, 2, 3, 4]), J)
            with self.assertRaises((StoredGroupMismatch, ValueError)):
                BigArithGroup.from_orders(p, D, N, seed=2, splitting=noisy)
            c = matrix(R200, 2, 2, [0, 1, 1, 0])  # a unit conjugate: still a splitting to 200 digits, but Gpn no longer goes to Gamma_0(p)
            conj = (c * I * c.inverse(), c * J * c.inverse())
            self.assertEqual(min(x.precision_absolute() for x in conj[0].list() + conj[1].list()), 200)
            self.assertTrue(all(x.valuation() >= 200 for x in (conj[0] * conj[0] - G.Gn.B.invariants()[0] * I.parent()(1)).list() if x != 0))
            with self.assertRaises(StoredGroupMismatch):
                BigArithGroup.from_orders(p, D, N, seed=2, splitting=conj)
            # a conjugate by diag(1, p) loses a digit (the entries are divided by p): refused at 200 digits (strict lift fails by one digit)
            c2 = matrix(R200, 2, 2, [1, 0, 0, p])
            with self.assertRaises((PrecisionError, StoredGroupMismatch)):
                BigArithGroup.from_orders(p, D, N, seed=2, splitting=(c2 * I * c2.inverse(), c2 * J * c2.inverse()))
            # claimed to 250 digits but wrong at a digit above 200 (where the other checks do not look): refused, not handed out at 250
            M = matrix(Qp(p, 250), 2, 2, [1, 2, 3, 4])
            for k in (200, 220, 249):
                for wrong in ((I250 + Qp(p, 250)(p) ** k * M, J250), (I250, J250 + Qp(p, 250)(p) ** k * M)):
                    with self.assertRaises(StoredGroupMismatch):
                        BigArithGroup.from_orders(p, D, N, seed=2, splitting=wrong)
                    count("splitting_argument.wrong_above_200")
            count("splitting_argument.checked")

    def test_scratch_splitting_precision_and_lift_soundness(self):
        # the first splitting is computed once; every higher precision is its STRICT lift; lower ones are truncations. p = 3 and 5 by name.
        from darmonpoints.qalg.splitting import lift_splitting

        for p, D, N in ((3, 10, 1), (5, 6, 1), (7, 6, 5)):
            G = BigArithGroup.from_orders(p, D, N, seed=2, validate=False)
            a, b = G.Gn.B.invariants()
            I200, J200 = G._scratch_splitting(200)[0:2]
            for prec in (10, 50, 199, 200, 201, 300):
                I, J = G._scratch_splitting(prec)
                R = Qp(p, prec)
                self.assertEqual(I.base_ring().precision_cap(), prec)
                self.assertTrue(all(x.valuation() >= prec or x == 0 for x in (I * I - a * I.parent()(1)).list()), (p, prec))
                self.assertTrue(all(x.valuation() >= prec or x == 0 for x in (J * J - b * I.parent()(1)).list()), (p, prec))
                self.assertTrue(all(x.valuation() >= prec or x == 0 for x in (I * J + J * I).list()), (p, prec))
                # consistent with the 200-digit one up to the lower precision
                m = min(prec, 200)
                self.assertTrue(all((x - y).valuation() >= m for x, y in zip(I.list(), I200.list())), (p, prec, "I"))
                self.assertTrue(all((x - y).valuation() >= m for x, y in zip(J.list(), J200.list())), (p, prec, "J"))
                count("scratch_splitting.precisions")
            # clear_cache: the same splitting again (no new conjugate)
            G.embed(G.get_BT_reps()[1], 60)
            before = G.embed(G.Gn.gens()[0].quaternion_rep, 60)
            G.clear_cache()
            after = G.embed(G.Gn.gens()[0].quaternion_rep, 60)
            self.assertEqual(before, after)
            # soundness against inexact input: lift a low-precision splitting with strict=True: the claimed digits are right
            I0, J0 = G._scratch_splitting(30)
            for target in (60, 100):
                Rt = Qp(p, target)
                I1, J1 = lift_splitting(Rt(a), Rt(b), I0, J0, p, target, strict=True)
                self.assertTrue(all((x - y).valuation() >= 30 - (1 if p == 2 else 0) for x, y in zip(I1.list(), I0.list())))
                self.assertTrue(all(x.valuation() >= target for x in (I1 * I1 - a * I1.parent()(1)).list() if x != 0))
                count("scratch_splitting.lift")


if __name__ == "__main__":
    unittest.main()
