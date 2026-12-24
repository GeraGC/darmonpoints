"""WP 2a4 (b): (every test runs in a forked child, like the other Kleinian modules: the old groups draw random Eichler orders from PARI's shared generator, and a test must leave its state as it found it, so that the per-function counts of the modules after it do not change)
``KleinianGroup`` derives from ``groups.base.NFArithGroup``. The group of an order (``from_order``) against
the old ``ArithGroup_nf_kleinian`` built on the same order basis with the same seed (bit for bit), and the arithmetic it
inherits (``element_of_norm``, ``non_positive_unit``, ``compute_quadratic_embedding``, ``embed_order``) against the old.

Cases (fields with Z[w] = O_F, division algebras: the qalg algebra cannot represent M_2):
  qr2   F = QQ(sqrt -2), B = (-1, w + 1), level 1 (also grouptype SL2); p = 3 by name (the prime above 3 that is not ramified)
  d7    F = QQ(sqrt -7), B = (-1 - 4w, -33 + 12w), levels 1 and (3)
  q11   F = QQ(sqrt -11), B = (-1, -3), level 1; p = 5 by name (5 splits in F; the prime above 3 are ramified in B)
  cubic F = QQ(2^(1/3)) (signature (1, 1)), B = (-1, 1 - 2c), level 1 (``embed_order`` there does not finish in the old code
        either: ``self(gammaq)`` loops; only ``compute_quadratic_embedding`` and ``element_of_norm`` are compared)
For ``embed_order`` the old group has no ``get_embedding`` (binding correction C9): both get the iota of
``old._compute_padic_splitting`` and ``F_to_Qp = v``. The field/level/p of the prompt (p = 5 over QQ(i)) have no division
algebra whose old group builds quickly (the one tried, B = (-2, 2i + 1), does not finish in 4 minutes), so p = 5 is run over
QQ(sqrt -11): reported.
"""
import contextlib
import io
import random
import unittest

import gmpy2
import sage.all  # noqa: F401
from sage.all import QQ, ZZ, NumberField, polygen
from sage.libs.pari import pari

from darmonpoints.arithgroup import ArithGroup_nf_kleinian
from darmonpoints.core.errors import NoSuchElementError
from darmonpoints.groups.base import ArithGroup, NFArithGroup
from darmonpoints.groups.kleinian.group import KleinianGroup
from darmonpoints.groups.words import multiply_out
from darmonpoints.qalg.algebra import QuaternionAlgebra as QalgAlgebra
from darmonpoints.qalg.orders import order_from_basis

from ._kleinian_helpers import SEED, TIMEOUT, count, dump_counts, fixed_seed, isolated

x = polygen(QQ)


@contextlib.contextmanager
def seeded_pari(seed):
    """PARI's random generator set to ``seed`` for the block and restored after it: the old groups of the other test
    modules draw random Eichler orders from the shared generator, so a test must leave its state as it found it."""
    state = pari.getrand()
    pari.setrand(seed)
    try:
        yield
    finally:
        pari.setrand(state)

# name: (poly, (a, b) as polynomials in w, level as polynomial in w (None: 1), grouptype, p, ideal index of the usable prime)
CASES = {
    "qr2": ([2, 0, 1], ([-1], [1, 1]), None, "PSL2"),
    "qr2_sl2": ([2, 0, 1], ([-1], [1, 1]), None, "SL2"),
    "d7": ([2, -1, 1], ([-1, -4], [-33, 12]), None, "PSL2"),
    "d7_l3": ([2, -1, 1], ([-1, -4], [-33, 12]), [3], "PSL2"),
    "q11": ([3, -1, 1], ([-1], [-3]), None, "PSL2"),
    "cubic": ([-2, 0, 0, 1], ([-1], [1, -2]), None, "PSL2"),
}
_CACHE = {}


def tearDownModule():
    dump_counts("test_kleinian_base")


def build(name):
    """(F, old, new, order): the old group is built by ``ArithGroup_nf_kleinian`` itself (its own Eichler order, PARI seeded
    with the seed of the qalg algebra so that both algebras have the same maximal order basis), the new one by
    ``from_order`` on the order spanned by the old basis; same ``seed`` for the geometry."""
    if name in _CACHE:
        return _CACHE[name]
    poly, ab, level, gt = CASES[name]
    F = NumberField(sum(c * x**i for i, c in enumerate(poly)), "w")
    w = F.gen()
    a, b = [F(sum(c * w**i for i, c in enumerate(p))) for p in ab]
    lev = F.ideal(1) if level is None else F.ideal(F(sum(c * w**i for i, c in enumerate(level))))
    QA = QalgAlgebra(F, a, b)
    saved = gmpy2.get_context().precision
    try:
        with seeded_pari(QA.seed), fixed_seed(SEED):
            old = ArithGroup_nf_kleinian(F, a, b, lev, grouptype=gt, magma=None, compute_presentation=False)
            old._init_geometric_data(timeout=TIMEOUT)
        gmpy2.get_context().precision = saved
        O = order_from_basis(QA, old._get_O_basis())
        with fixed_seed(SEED):
            new = KleinianGroup.from_order(O, level=lev, grouptype=gt, seed=SEED, timeout=TIMEOUT)
    finally:
        gmpy2.get_context().precision = saved
    _CACHE[name] = (F, old, new, O)
    return _CACHE[name]


def outcome(fn, *a, **k):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return ("ok", fn(*a, **k))
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        return ("err", type(e), str(e))


@isolated
class TestDerivation(unittest.TestCase):
    def test_class_and_mro(self):
        self.assertTrue(issubclass(KleinianGroup, NFArithGroup))
        self.assertEqual([c.__name__ for c in KleinianGroup.__mro__[:3]], ["KleinianGroup", "NFArithGroup", "ArithGroup"])
        for name in CASES:
            F, old, new, O = build(name)
            self.assertIsInstance(new, NFArithGroup)
            self.assertIsInstance(new, ArithGroup)
            self.assertIsInstance(new.QA, QalgAlgebra)
            self.assertEqual(new._order, O)
            count("kbase.isinstance")

    def test_same_maximal_order_basis_as_old(self):
        """Precondition of the bit-for-bit comparison: the qalg algebra and the old algebra have the same PARI maximal order."""
        for name in CASES:
            F, old, new, O = build(name)
            self.assertEqual(list(new.QA.Omax_basis), list(old._QA.Omax_basis), name)
            count("kbase.omax_basis")

    def test_from_order_equals_old_bit_for_bit(self):
        for name in CASES:
            F, old, new, O = build(name)
            self.assertEqual(new.Ugens, old.Ugens, name)
            self.assertEqual([list(r) for r in new.get_relation_words()], [list(r) for r in old.get_relation_words()], name)
            self.assertEqual(new._get_O_basis(), old._get_O_basis(), name)
            self.assertEqual(new.order_discriminant(), old.order_discriminant(), name)
            self.assertEqual(new.level, old.level, name)
            self.assertEqual(new._grouptype, old._grouptype, name)
            self.assertEqual(new.relation_matrix(), old.get_relation_matrix(), name)
            self.assertEqual(repr(new), repr(old), name)
            self.assertEqual(new._get_basis_invmat(), old._get_basis_invmat(), name)
            self.assertEqual(new.algorithm, old.algorithm)
            count("kbase.from_order_vs_old")

    def test_level_is_kept_by_from_order(self):
        """``from_order`` takes the level of the order (an ideal) unless given; an explicit level wins."""
        F, old, new, O = build("d7_l3")
        self.assertEqual(new.level, F.ideal(3))
        from darmonpoints.qalg.orders import Order

        O3 = Order(O.algebra, O.matrix, level=F.ideal(3))
        G2 = KleinianGroup.from_order(O3, seed=SEED, timeout=TIMEOUT)  # no level: the order's
        gmpy2.get_context().precision = 53
        self.assertEqual(G2.level, F.ideal(3))
        self.assertEqual(G2.Ugens, new.Ugens)
        G3 = KleinianGroup.from_order(O, seed=SEED, timeout=TIMEOUT)  # an order without level: the unit ideal
        gmpy2.get_context().precision = 53
        self.assertEqual(G3.level, F.ideal(1))
        F1, old1, new1, O1 = build("d7")
        self.assertEqual(new1.level, F1.ideal(1))
        self.assertNotEqual(new.order_discriminant(), new1.order_discriminant())
        count("kbase.level")

    def test_order_data_state(self):
        for name in CASES:
            F, old, new, O = build(name)
            self.assertEqual(list(new._O_basis), list(old._get_O_basis()))
            disc = new.level if new.B.invariants() == (1, 1) else new.B.discriminant() * new.level
            self.assertEqual(new.order_discriminant(), disc)
            # membership in the order: members (basis elements, products) and non-members, against old
            r = random.Random(SEED)
            B = new.B
            els = [B.one(), new.B.gen(0), new.B.gen(1) / 2, (1 + new.B.gen(0)) / 3] + list(new._get_O_basis()) + [g * h for g in new.Ugens[:3] for h in new.Ugens[:3]]
            els += [e / r.choice([2, 3, 5, 7]) for e in new._get_O_basis()]
            for e in els:
                self.assertEqual(new._is_in_order(e), old._is_in_order(e), (name, e))
                self.assertEqual(new._quaternion_to_list(e), old._quaternion_to_list(e), (name, e))
                count("kbase.is_in_order")
            self.assertTrue(any(new._is_in_order(e) for e in els) and not all(new._is_in_order(e) for e in els))

    def test_relation_lattice_built_once_and_state(self):
        F, old, new, O = build("d7")
        L = new.relation_lattice()
        self.assertIs(L, new.relation_lattice())
        self.assertEqual(new.relation_matrix(), old.get_relation_matrix())
        words = new.get_relation_words()
        self.assertIsNot(words, new.get_relation_words())  # a copy: mutating it changes nothing
        words.append([1])
        self.assertEqual(new.get_relation_words(), old.get_relation_words())
        # assigning the words resets the lattice (not stale)
        saved = new._relation_words
        try:
            new._relation_words = [list(r) for r in saved] + [[1, 1]]
            self.assertIsNot(new.relation_lattice(), L)
            self.assertNotEqual(new.relation_matrix(), old.get_relation_matrix())
        finally:
            new._relation_words = saved
        self.assertEqual(new.relation_matrix(), old.get_relation_matrix())
        count("kbase.lattice")

    def test_gens_is_a_copy_and_gen(self):
        F, old, new, O = build("d7")
        g = new.gens()
        self.assertIsNot(g, new.gens())
        g.pop()
        self.assertEqual(len(new.gens()), len(old.gens()))
        self.assertEqual(new.ngens(), len(old.gens()))
        self.assertIs(new.gen(0), new.gens()[0])
        self.assertEqual(new.one().quaternion_rep, new.B.one())
        count("kbase.gens")


@isolated
class TestArithmetic(unittest.TestCase):
    def test_element_of_norm_equals_old(self):
        for name in ("qr2", "d7", "d7_l3", "cubic"):
            F, old, new, O = build(name)
            Ns = [F(1), F(2), F(5), F(7), F(25)] + [F.primes_above(q)[0].gens_reduced()[0] for q in (2, 3, 5, 11, 13)]
            ok = 0
            for N in Ns:
                o = outcome(old.element_of_norm, N, use_magma=False)
                n = outcome(new.element_of_norm, N, use_magma=False)
                self.assertEqual(o[0], n[0], (name, N, o, n))
                if o[0] == "ok":
                    self.assertEqual(o[1], n[1], (name, N))
                    self.assertTrue(new._is_in_order(n[1]))
                    ok += 1
                else:
                    self.assertIs(o[1], n[1], (name, N))
                count("kbase.element_of_norm")
            self.assertGreaterEqual(ok, 3, name)

    def test_sl2_group_element_of_norm_and_wp_candidates(self):
        """C5: ``NFArithGroup._element_of_norm`` calls ``fix_sign`` for SL2/GL2 (also from ``wp_candidates``)."""
        F, old, new, O = build("qr2_sl2")
        self.assertEqual(new.fix_sign(F(5), F(3)), 5)
        for N in (F(5), F(7), F.primes_above(11)[0].gens_reduced()[0]):
            o = outcome(old.element_of_norm, N, use_magma=False)
            n = outcome(new.element_of_norm, N, use_magma=False)
            self.assertEqual(o[0], n[0], (N, o, n))
            if o[0] == "ok":
                self.assertEqual(o[1], n[1])
            count("kbase.sl2_element_of_norm")
        P = F.primes_above(11)[0]
        for kw in ({}, {"initial_wp": None}):
            from sage.all import set_random_seed

            set_random_seed(SEED)
            o = outcome(lambda: list(__import__("itertools").islice(old.generate_wp_candidates(11, P, **{k: v for k, v in kw.items() if v}), 6)))
            set_random_seed(SEED)
            n = outcome(lambda: list(__import__("itertools").islice(new.wp_candidates(11, P, **{k: v for k, v in kw.items() if v}), 6)))
            self.assertEqual(o[0], n[0], (o, n))
            if o[0] == "ok":
                self.assertEqual(o[1], n[1])
                self.assertEqual(len(o[1]), 6)
            else:
                self.assertIs(o[1], n[1])
            count("kbase.sl2_wp_candidates")

    def test_non_positive_unit_equals_old(self):
        """On the division algebras the enumeration may never find a unit of non-trivial norm (the old loop does not
        terminate without ``radius``): boxes up to ``radius = 3``; ``None`` on both sides when there is none."""
        found = 0
        for name in ("qr2", "d7", "cubic", "qr2_sl2", "q11"):
            F, old, new, O = build(name)
            for radius in (2, 3):
                o = outcome(old.non_positive_unit, radius=radius)
                n = outcome(new.non_positive_unit, radius=radius)
                self.assertEqual(o[0], n[0], (name, o, n))
                self.assertEqual(o[1], n[1], (name, radius))
                found += o[1] is not None
                count("kbase.non_positive_unit")
        # explicit M_2 groups (the unit exists and is found without radius)
        from ._kleinian_helpers import old_group
        from .test_kleinian_group import new_from_old

        old = old_group("qi_l1")
        new = new_from_old(old)
        gmpy2.get_context().precision = 53
        self.assertEqual(outcome(old.non_positive_unit)[1], outcome(new.non_positive_unit)[1])
        self.assertIsNotNone(new.non_positive_unit())
        count("kbase.non_positive_unit_m2")

    def test_compute_quadratic_embedding_equals_old(self):
        done = 0
        # cubic: only D = 2 (for D = 3 the old function does not return: old defect (c), and the new one has the same loop)
        for name, Ds in (("qr2", (2, 3, 5, 6, 7, 10, 13)), ("d7", (2, 3, 5, 6, 7, 10, 13)), ("cubic", (2,))):
            F, old, new, O = build(name)
            for D in Ds:
                with seeded_pari(SEED):
                    o = outcome(old.compute_quadratic_embedding, D)
                with seeded_pari(SEED):
                    n = outcome(new.compute_quadratic_embedding, D)
                self.assertEqual(o[0], n[0], (name, D, o, n))
                if o[0] == "ok":
                    self.assertEqual(o[1], n[1], (name, D))
                    done += 1
                elif o[1] is not n[1]:
                    # the old code's ValueError ("F(sqrt D) does not embed") is the named NoSuchElementError (old defect (c))
                    self.assertIs(n[1], NoSuchElementError, (name, D, o, n))
                count("kbase.quadratic_embedding")
        self.assertGreaterEqual(done, 6)

    def _iota(self, old, P):
        def iota_for(prec):
            (I, J, K), v = old._compute_padic_splitting(P, prec)
            return lambda q: sum(v(c) * m for c, m in zip(q.coefficient_tuple(), (1, I, J, K)))

        return iota_for

    def _embed(self, name, p, Ds, n_ok):
        F, old, new, O = build(name)
        disc = old.B.discriminant()
        P = [q for q, e in F.ideal(p).factor() if q.residue_class_degree() == 1 and not q.divides(old.level) and not q.divides(disc)][0]
        (_, _, _), v = old._compute_padic_splitting(P, 30)
        old.get_embedding = new.get_embedding = self._iota(old, P)
        ok = 0
        for D in Ds:
            o = outcome(old.embed_order, p, D, 20, F_to_Qp=v)
            n = outcome(new.embed_order, p, D, 20, F_to_Qp=v)
            self.assertEqual(o[0], n[0], (name, p, D, o, n))
            if o[0] == "ok":
                (g1, t1), (g2, t2) = o[1], n[1]
                self.assertEqual(g1.quaternion_rep, g2.quaternion_rep, (name, p, D))
                # (the old element's word problem can fail here: ``RuntimeError: Error in word problem from Aurel 1``, old
                # defect, not compared; the new element's word multiplies out to its quaternion)
                try:
                    word = g2.word_rep
                except RuntimeError:  # the word problem of the group itself fails on it (ported old defect)
                    count("kbase.embed_order_word_problem_fails")
                else:
                    prod = multiply_out(word, new.Ugens, new.B.one())
                    self.assertIn(prod, (g2.quaternion_rep, -g2.quaternion_rep), (name, p, D))  # PSL2: up to sign
                self.assertEqual(repr(t1), repr(t2), (name, p, D))  # (the extension fields are two objects)
                self.assertEqual(t1.parent().defining_polynomial(), t2.parent().defining_polynomial())
                self.assertEqual(new._is_in_order(g2.quaternion_rep), old._is_in_order(g1.quaternion_rep), (name, p, D))
                ok += 1
            elif o[1] is not n[1]:
                self.assertIs(n[1], NoSuchElementError, (name, p, D, o, n))
            else:
                self.assertEqual(o[2], n[2])
            count("kbase.embed_order_p%d" % p)
        self.assertGreaterEqual(ok, n_ok, (name, p))

    def test_embed_order_p3(self):
        # D = 2 and 5: non-squares mod 3
        self._embed("qr2", 3, [2, 5, 3, 6, 7, 10, 13], 2)

    def test_embed_order_p5(self):
        self._embed("q11", 5, [2, 3, 7, 5, 6, 10], 1)

    def test_embed_order_p11_d7(self):
        self._embed("d7", 11, [2, 6, 7, 8, 10], 1)
        self._embed("d7_l3", 11, [2, 6, 7, 8, 10], 1)

    def test_embed_order_p2_by_name(self):
        """p = 2 is outside the core scope. The old 2-adic splitting of the algebra of ``d7`` (2 splits in QQ(sqrt -7)) fails
        with a bare ``RuntimeError``, so no ``embed_order`` oracle exists at p = 2 for these groups; the new group has no
        splitting of its own (``get_embedding`` comes from outside) and ``embed_order`` without one raises."""
        F, old, new, O = build("d7")
        P = [q for q, e in F.ideal(2).factor() if q.residue_class_degree() == 1][0]
        o = outcome(old._compute_padic_splitting, P, 20)
        self.assertEqual(o[:2], ("err", RuntimeError))
        n = outcome(new.embed_order, 2, 3, 15, F_to_Qp=None)
        self.assertEqual(n[0], "err")
        count("kbase.embed_order_p2")


@isolated
class TestExplicitBasis(unittest.TestCase):
    """C7: a group built from an explicit basis (no qalg algebra) keeps the shortcut of ``element_of_norm`` and
    ``non_positive_unit``; everything that needs the PARI data raises ``NotImplementedError`` with a message (not
    ``AttributeError``)."""

    def explicit(self, name):
        F, old, new, O = build(name)
        G = KleinianGroup(old.B, old._get_O_basis(), level=old.level, QA=old._QA, O_mat=old._O_mat,
                          grouptype=old._grouptype, seed=SEED, timeout=TIMEOUT)
        gmpy2.get_context().precision = 53
        return F, old, new, G

    def test_state(self):
        F, old, new, G = self.explicit("qr2")
        self.assertIsNone(G.QA)
        self.assertIsNone(G._order)
        self.assertIs(G._QA, old._QA)  # an old algebra stays in _QA alone
        self.assertEqual(G.Ugens, old.Ugens)
        self.assertEqual(G.order_discriminant(), old.order_discriminant())
        self.assertEqual(G._get_O_basis(), old._get_O_basis())
        count("kbase.explicit_state")

    def test_shortcut_and_unit_work_without_qalg(self):
        F, old, new, G = self.explicit("qr2")
        self.assertEqual(G.non_positive_unit(), old.non_positive_unit())
        hits = 0
        for N in [F(5), F(7), F(25), F(9), F.primes_above(3)[0].gens_reduced()[0], F.primes_above(11)[0].gens_reduced()[0],
                  F.primes_above(2)[0].gens_reduced()[0]]:
            o = outcome(old.element_of_norm, N, use_magma=False)
            n = outcome(G.element_of_norm, N, use_magma=False)
            if n[0] == "ok":
                self.assertEqual(o, n, N)
                hits += 1
            else:
                self.assertIs(n[1], NotImplementedError, (N, n))
                self.assertIn("PARI", n[2])
            count("kbase.explicit_element_of_norm")
        self.assertGreaterEqual(hits, 3)

    def test_everything_else_raises_not_implemented(self):
        F, old, new, G = self.explicit("qr2")
        for fn, args in ((G.compute_quadratic_embedding, (5,)), (G.embed_order, (3, 5, 10)), (lambda m: next(G.element_of_prime_norm(m)), (10,)),
                         (G._basis_order, ())):
            n = outcome(fn, *args)
            self.assertEqual(n[0], "err", fn)
            self.assertIs(n[1], NotImplementedError, (fn, n))
            self.assertTrue(n[2], fn)
            count("kbase.explicit_not_implemented")


@isolated
class TestMatrixAlgebraGroups(unittest.TestCase):
    """M_2(F) (explicit basis, the cases of ``test_kleinian_group``): derivation, members from the base."""

    def test_m2_group_members(self):
        from ._kleinian_helpers import old_group
        from .test_kleinian_group import new_from_old

        for case in ("qi_l1", "qi_l3"):
            old = old_group(case)
            new = new_from_old(old)
            gmpy2.get_context().precision = 53
            self.assertIsInstance(new, NFArithGroup)
            self.assertEqual(new.order_discriminant(), old.order_discriminant())
            self.assertEqual(new._get_O_basis(), old._get_O_basis())
            self.assertEqual(repr(new), repr(old))
            self.assertEqual(new.relation_matrix(), old.get_relation_matrix())
            self.assertEqual(new.non_positive_unit(), old.non_positive_unit())
            o = outcome(old.compute_quadratic_embedding, 2)
            n = outcome(new.compute_quadratic_embedding, 2)
            # the old code embeds into M_2(F) through ``_matrix_embedding``; the base class raises (WP 2a4 part ii ports it
            # for Bianchi groups): pinned, not silently different
            self.assertEqual(o[0], "ok")
            self.assertEqual((n[0], n[1]), ("err", NotImplementedError))
            count("kbase.m2")


@isolated
class TestQalgView(unittest.TestCase):
    """The membership test that ``order_data`` gets for the maximal order of a qalg algebra."""

    def test_is_in_order(self):
        from darmonpoints.groups.kleinian.group import _QalgView

        x = polygen(QQ, "x")
        F = NumberField(x**2 - x + 2, "w")
        w = F.gen()
        V = _QalgView(QalgAlgebra(F, -1 - 4 * w, -33 + 12 * w))
        M = V.maximal_order_matrix()
        basis = V.order_basis(M)
        for b in basis:
            self.assertTrue(V.is_in_order(M, b))
            self.assertFalse(V.is_in_order(M, b / 2))
        self.assertTrue(V.is_in_order(M, basis[0] + 3 * basis[1]))
        self.assertFalse(V.is_in_order(M, basis[0] + basis[1] / 3))
        count("kbase.qalg_view_is_in_order", 2 * len(basis) + 2)


if __name__ == "__main__":
    unittest.main()
