"""groups.kleinian.group.KleinianGroup against the old ``ArithGroup_nf_kleinian`` (PARI branch) on the Magma-free
cases: same data, same seed -> identical ``Ugens``, relation words, simplification map, fundamental domain data,
abelianization and word problem; plus independent checks (relators and words multiply out to central elements exactly
in B), the protocol, the pinned old defects, timeouts."""
import unittest

import gmpy2
import sage.all  # noqa: F401
from sage.all import Matrix, NumberField, QQ, QuaternionAlgebra, ZZ, polygen

from darmonpoints.core.errors import Timeout
from darmonpoints.groups.element import GroupElement
from darmonpoints.groups.kleinian.group import KleinianGroup
from darmonpoints.groups.relations import RelationLattice
from darmonpoints.groups.words import multiply_out

from ._kleinian_helpers import (
    KTest,
    isolated,
    prime_caches,
    CASES,
    SEED,
    SLOW,
    TIMEOUT,
    ambient,
    build_old,
    build_old_default,
    canon,
    case_data,
    case_elements,
    count,
    dump_counts,
    release_caches,
    fixed_seed,
    old_group,
    outcome,
    rng_of,
    working_cases,
)


def setUpModule():
    prime_caches(True)


def tearDownModule():
    dump_counts("test_kleinian_group")
    release_caches()


def new_from_old(G, seed=SEED, timeout=TIMEOUT, **kw):
    """The new group on the old group's arithmetic data (injected: ``_get_O_basis``, ``_is_in_order``, ``_QA``,
    ``_O_mat``)."""
    return KleinianGroup(
        G.B, G._get_O_basis(), contains=G._is_in_order, level=G.level, QA=G._QA, O_mat=G._O_mat,
        grouptype=G._grouptype, seed=seed, timeout=timeout, **kw
    )


_NEW = {}


def new_group(case):
    if case not in _NEW:
        with ambient(2000 if case == "qi_l1" else 53):  # (the ambient precision must not matter)
            _NEW[case] = new_from_old(old_group(case))
    return _NEW[case]


def is_scalar(q):
    return q == q.conjugate()


def word_ok(G, word, q):
    """multiply_out(word) equals q up to a central element, exactly in B."""
    w = multiply_out(word, G.Ugens, G.B.one())
    return is_scalar(w * q ** -1)


@isolated
class SameAsOld(KTest):
    def test_every_case(self):
        for case in working_cases():
            G = old_group(case)
            N = new_group(case)
            self.assertEqual(list(G.Ugens), list(N.Ugens), case)
            self.assertEqual(G._relation_words, N.get_relation_words(), case)
            self.assertEqual(G._simplification_iso, N._simplification_iso, case)
            self.assertEqual(G.F_unit_offset, N.F_unit_offset, case)
            self.assertEqual(len(G._fundom_data), len(N._fundom_data), case)
            for (c1, r1, m1), (c2, r2, m2) in zip(G._fundom_data, N._fundom_data):
                self.assertEqual((repr(c1), repr(r1), repr(m1)), (repr(c2), repr(r2), repr(m2)))
                self.assertEqual((c1, r1, m1), (c2, r2, m2))
            for a in ("_center", "_Pmat", "_Pmatinv"):
                self.assertEqual(repr(getattr(G, a)), repr(getattr(N, a)), (case, a))
            self.assertEqual(repr(G._vC), repr(N._vC))
            self.assertEqual(G._RR, N._RR)
            self.assertEqual(G._HH, N._HH)
            rg, rn = G._kleinian_result, N._kleinian_result
            self.assertEqual(
                canon({k: rg[k] for k in ("faces", "finite_edges", "infinite_edges", "volume", "covolume", "index", "iterations")}),
                canon({k: rn[k] for k in ("faces", "finite_edges", "infinite_edges", "volume", "covolume", "index", "iterations")}),
                case,
            )
            # abelianization
            ab = lambda X: Matrix(ZZ, X.get_relation_matrix()).elementary_divisors() if hasattr(X, "get_relation_matrix") else None
            from darmonpoints.groups.relations import relation_matrix

            self.assertEqual(
                relation_matrix(G._relation_words, len(G.Ugens)).elementary_divisors(),
                relation_matrix(N._relation_words, len(N.Ugens)).elementary_divisors(),
            )
            self.assertEqual(G.get_relation_matrix().elementary_divisors(), N.relation_lattice().matrix.elementary_divisors())
            self.assertEqual((G.F, G.level, G._grouptype, G.a, G.b), (N.F, N.level, N._grouptype, N.a, N.b))
            self.assertEqual(repr(G), repr(N))
            count("group.construction.%s" % case)

    def test_seed_none_uses_sage_random_state(self):
        """With ``seed=None`` the seed is taken from Sage's ``getrandbits``: the old group (which has no ``seed``)
        and the new one agree under the same patched generator."""
        for case in ("qi_l3", "d7_eich3"):
            with fixed_seed(4242):
                G = build_old(case, seed=4242)
                N = new_from_old(G, seed=None)
            self.assertEqual(list(G.Ugens), list(N.Ugens))
            self.assertEqual(G._relation_words, N.get_relation_words())
            count("group.seed_none")

    def test_word_problem_every_case(self):
        for case in working_cases():
            G, N = old_group(case), new_group(case)
            rng = rng_of("wp" + case)
            els = case_elements(G, rng, 120)
            # random products up to length 20 (including inverses)
            B = G.B
            while len(els) < 240:
                q = B.one()
                for _ in range(rng.randrange(1, 21)):
                    i = rng.randrange(len(G.Ugens))
                    q = q * (G.Ugens[i] if rng.random() < 0.5 else G.Ugens[i] ** -1)
                els.append(q)
            n_err = 0
            for q in els:
                o = outcome(G.get_word_rep, q)
                n = outcome(N.get_word_rep, q)
                self.assertEqual(o, n, (case, q))
                if o[0] == "err":
                    n_err += 1
                else:
                    # independent: the word reproduces q up to a central element, exactly
                    self.assertTrue(word_ok(N, N.get_word_rep(q), q), (case, q))
                count("group.get_word_rep.%s" % case)
            # failing inputs: elements outside the group (norm not a unit, or outside the commensurated group)
            bad = [B(0)] if False else []
            F = G.F
            i, j, k = B.gens()
            for x in [1 + i + j, 2 + i, 3 * j + k + 1, (1 + F.gen()) + j, B([1, 2, 3, 5])]:
                if x.reduced_norm() == 0:
                    continue
                self.assertEqual(outcome(G.get_word_rep, x), outcome(N.get_word_rep, x), (case, x))
                count("group.get_word_rep.failing_inputs")

    def test_failing_inputs_raise_the_old_errors(self):
        n_aurel1 = 0
        for case in working_cases():
            G, N = old_group(case), new_group(case)
            B = G.B
            i, j, k = B.gens()
            for x in [B([1, 2, 3, 5]), 1 + 7 * i + 3 * j, B([QQ(1) / 3, 1, 1, 0]), 5 + j]:
                if x.reduced_norm() == 0:
                    continue
                o = outcome(G.get_word_rep, x)
                n = outcome(N.get_word_rep, x)
                self.assertEqual(o, n)
                if o[0] == "err" and "Aurel 1" in o[2]:
                    n_aurel1 += 1
                    self.assertEqual(o[1], "RuntimeError")
        self.assertGreater(n_aurel1, 3)  # the word problem does fail on non-members (the "Aurel 1" error)
        count("group.failing_inputs_aurel1", n_aurel1)

    def test_aurel2_and_empty_boundary(self):
        G = old_group("qi_l1")
        N = new_from_old(G)
        N2 = new_from_old(G)
        N2._simplification_iso = N2._simplification_iso[:1]
        G2 = build_old("qi_l1")
        G2._simplification_iso = G2._simplification_iso[:1]
        q = G.Ugens[1]
        self.assertEqual(outcome(G2.get_word_rep, q), outcome(N2.get_word_rep, q))
        self.assertEqual(outcome(N2.get_word_rep, q), ("err", "RuntimeError", "Error in word problem from Aurel 2"))
        N3 = new_from_old(G)
        N3._fundom_data = []
        G3 = build_old("qi_l1")
        G3._fundom_data = []
        self.assertEqual(outcome(G3.get_word_rep, q), outcome(N3.get_word_rep, q))
        self.assertEqual(outcome(N3.get_word_rep, q), ("err", "RuntimeError", "Empty boundary"))
        count("group.aurel2_empty", 2)

    def test_unit_letters_not_appended(self):
        """Old behaviour, ported (note 5): ``get_word_rep`` never contains a unit letter (index above
        ``F_unit_offset``), also for SL2/GL2: the word reproduces the element only up to a central unit."""
        for case in working_cases():
            G, N = old_group(case), new_group(case)
            rng = rng_of("unitletters" + case)
            seen_nonproj = 0
            for q in case_elements(G, rng, 80):
                w = outcome(N.get_word_rep, q)
                if w[0] == "ok":
                    word = N.get_word_rep(q)
                    self.assertTrue(all(abs(l) <= N.F_unit_offset for l in word), (case, word))
            if "P" not in N._grouptype:
                seen_nonproj += 1
                # a central unit times a generator: same word, so the element is NOT reproduced exactly
                u = G.F.unit_group().gens_values()
                if u and u[0] != 1:
                    q = N.Ugens[0] * G.B(u[0])
                    word = N.get_word_rep(q)
                    self.assertEqual(word, N.get_word_rep(N.Ugens[0]))
                    self.assertNotEqual(multiply_out(word, N.Ugens, G.B.one()), q)
                count("group.unit_letters_nonprojective")

    def test_relators_and_generators_central_exactly(self):
        for case in working_cases():
            G, N = old_group(case), new_group(case)
            B = N.B
            for r in N.get_relation_words():
                q = multiply_out(r, N.Ugens, B.one())
                self.assertTrue(is_scalar(q), (case, r))
                if "P" not in N._grouptype:
                    self.assertEqual(q, 1, (case, r))  # the corrected relators of SL2/GL2 multiply out to 1 exactly
            count("group.relators_central.%s" % case, len(N.get_relation_words()))
            # the generators lie in the order
            for g in N.gens():
                self.assertIs(type(g), GroupElement)
                self.assertTrue(N._is_in_order(g.quaternion_rep))


@isolated
class PublicDefaults(KTest):
    """Constructor arguments that ``new_from_old`` does not exercise, against the old group."""

    def same_presentation(self, G, N, case):
        self.assertEqual(list(G.Ugens), list(N.Ugens), case)
        self.assertEqual(G._relation_words, N.get_relation_words(), case)
        self.assertEqual(G._simplification_iso, N._simplification_iso, case)
        self.assertEqual(repr(G._center), repr(N._center), case)
        self.assertEqual(repr(G._fundom_data), repr(N._fundom_data), case)

    def test_default_contains_on_non_maximal_orders(self):
        """``contains=None``: the membership test derived from ``basis``."""
        for case in ("qi_l3", "d7_eich3"):
            G = old_group(case)
            N = KleinianGroup(
                G.B, G._get_O_basis(), level=G.level, QA=G._QA, O_mat=G._O_mat,
                grouptype=G._grouptype, seed=SEED, timeout=TIMEOUT,
            )
            self.same_presentation(G, N, case)
            count("group.default_contains")

    def test_non_default_center(self):
        center = [QQ(1) / 5, QQ(1) / 7, QQ(2), 0]
        for case in ("qi_l3", "q3_lsq", "d7_eich3", "d7"):
            G = build_old(case, center=center)
            N = new_from_old(G, center=center[:3])
            self.same_presentation(G, N, case)
            self.assertNotEqual(repr(N._center), repr(new_group(case)._center), case)
            count("group.non_default_center")


@isolated
class RandomAudit(KTest):
    """Verify fix round audit: random seeds and random elements of the order (random integral combinations of the
    Z-basis, unit reduced norm), old vs new, at levels above p = 2 (qi_l1pi) and p = 3 (q3_lsq, q2_l3), plus an
    independent check that the words reproduce the element up to a central unit exactly."""

    def test_random_seeds_and_random_order_elements(self):
        for case in ("qi_l1pi", "q3_lsq", "q2_l3"):
            for seed in (7, 20261223):
                G = build_old(case, seed=seed)
                N = new_from_old(G, seed=seed)
                self.assertEqual(list(G.Ugens), list(N.Ugens), (case, seed))
                self.assertEqual(G._relation_words, N.get_relation_words(), (case, seed))
                self.assertEqual(G._simplification_iso, N._simplification_iso, (case, seed))
                rng = rng_of("audit" + case, seed)
                basis = list(G._get_O_basis())
                F = G.F
                n_unit = 0
                for it in range(400):
                    if it % 4 == 3:  # a random product of generators and inverses (a group element)
                        q = G.B.one()
                        for _ in range(rng.randrange(1, 13)):
                            g = G.Ugens[rng.randrange(len(G.Ugens))]
                            q = q * (g if rng.random() < 0.5 else g ** -1)
                    else:
                        q = sum(rng.randrange(-3, 4) * b for b in basis)
                    if q == 0:
                        continue
                    self.assertEqual(G._is_in_order(q), N._is_in_order(q), (case, q))
                    nm = q.reduced_norm()
                    if nm == 0:
                        continue
                    o = outcome(G.get_word_rep, q)
                    n = outcome(N.get_word_rep, q)
                    self.assertEqual(o, n, (case, seed, q))
                    if nm.is_integral() and (1 / nm).is_integral():
                        n_unit += 1
                        if n[0] == "ok":
                            self.assertTrue(word_ok(N, N.get_word_rep(q), q), (case, seed, q))
                    count("group.random_audit.%s" % case)
                self.assertGreater(n_unit, 0, (case, seed))


@isolated
class TietzeMethod(KTest):
    def test_tietze_simplification_option(self):
        """``simplify_method="tietze"`` gives a valid presentation (relators central exactly, words reproduce the
        element up to the centre) that is in general not the GAP one; an unknown method is a ValueError."""
        for case in ("qi_l1", "q3_l1", "d7", "qi_l3"):
            G = old_group(case)
            T = new_from_old(G, simplify_method="tietze")
            N = new_group(case)
            for r in T.get_relation_words():
                self.assertTrue(is_scalar(multiply_out(r, T.Ugens, T.B.one())), (case, r))
            rng = rng_of("tietze" + case)
            for q in case_elements(G, rng, 60):
                if q.reduced_norm() != 1 or not G._is_in_order(q):
                    continue  # (members of the group only: the others raise the word problem error)
                self.assertTrue(word_ok(T, T.get_word_rep(q), q), (case, q))
                count("group.tietze.get_word_rep")
            count("group.tietze.%s" % case)
        G = old_group("qi_l1")
        self.assertEqual(outcome(new_from_old, G, SEED, TIMEOUT, simplify_method="bogus")[:2], ("err", "ValueError"))


@isolated
class Protocol(KTest):
    def test_parent_protocol(self):
        N = new_group("qi_l3")
        self.assertIs(N.base_field(), N.F)
        self.assertIs(N.base_ring(), N.F)
        self.assertEqual(N.ngens(), len(N.Ugens))
        for i, g in enumerate(N.gens()):
            self.assertIs(type(g), GroupElement)
            self.assertEqual(g.word_rep, [i + 1])
            self.assertEqual(g.quaternion_rep, N.Ugens[i])
            self.assertIs(g.parent(), N)
            self.assertEqual(g, N.gen(i))
        one = N.one()
        self.assertEqual((one.word_rep, one.quaternion_rep), ([], N.B.one()))
        # lazy word representation through get_word_rep, and equality in the projective group
        for g in N.gens():
            h = GroupElement(N, quaternion_rep=g.quaternion_rep)
            self.assertEqual(h.word_rep, N.get_word_rep(g.quaternion_rep))
        self.assertEqual(GroupElement(N, quaternion_rep=N.Ugens[0] * N.Ugens[1] * N.Ugens[0]) * N.gen(0) ** 2, N.gen(0) * N.gen(1) * N.gen(0) ** 3)
        L = N.relation_lattice()
        self.assertIsInstance(L, RelationLattice)
        self.assertIs(L, N.relation_lattice())  # built once
        self.assertEqual(L.ngens, len(N.Ugens))
        self.assertTrue(all(L.contains(__import__("darmonpoints.groups.words", fromlist=["x"]).get_weight_vector(r, L.ngens)) for r in N.get_relation_words()))
        self.assertEqual(N._grouptype, "PSL2")
        self.assertEqual(N.level, N.F.ideal(3))
        self.assertRaises(NotImplementedError, N.fundamental_domain)
        self.assertEqual(N._quaternion_to_list(N.Ugens[0]), old_group("qi_l3")._quaternion_to_list(old_group("qi_l3").Ugens[0]))
        for x in [N.B(1), N.B(QQ(1) / 2), N.B.gen(0) / 3]:
            self.assertEqual(N._is_in_order(x), old_group("qi_l3")._is_in_order(x))
        count("group.protocol")

    def test_input_errors(self):
        F = NumberField(polygen(QQ, "x") ** 2 + 1, "w")
        B = QuaternionAlgebra(F, 1, 1)
        self.assertEqual(outcome(KleinianGroup, B, [], magma=object())[:2], ("err", "ValueError"))
        self.assertEqual(outcome(KleinianGroup, B, [], grouptype="PSU2")[:2], ("err", "ValueError"))
        count("group.input_errors")

    def test_no_old_modules_imported(self):
        """Stub-package import check: the new package pulls in no old module and no GP interface."""
        import subprocess
        import sys
        import os

        code = (
            "import sys, types, os\n"
            "root = os.environ['DP_TREE']\n"
            "pkg = types.ModuleType('darmonpoints'); pkg.__path__ = [os.path.join(root, 'darmonpoints')]\n"
            "sys.modules['darmonpoints'] = pkg\n"
            "import sage.all\n"
            "import darmonpoints.groups.element, darmonpoints.groups.relations, darmonpoints.groups.words  # 2a1\n"
            "before = set(sys.modules)\n"
            "import darmonpoints.groups.kleinian.group, darmonpoints.groups.kleinian.geometry\n"
            "new = sorted(set(sys.modules) - before)\n"
            "old = [m for m in new if m.startswith('darmonpoints.') and m.split('.')[1] not in ('core','padic','fields','qalg','groups')]\n"
            "gp = [m for m in new if 'sage.interfaces.gp' in m or 'magma' in m.lower()]\n"
            "print('OLD', old); print('GP', gp)\n"
            "assert not old and not gp\n"
        )
        import darmonpoints.groups.kleinian as P

        tree = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(P.__file__))))
        env = dict(os.environ, DP_TREE=tree)
        out = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        count("group.import_independence")


@isolated
class PinnedOldDefects(KTest):
    def test_gl2_over_qi_raises_typeerror(self):
        """Old defect: GL2 over QQ(i) (units of order 4 generated by ``w``): the unit-relation loop converts a
        quaternion that multiplies out to ``-w`` with ``F(...)``, a ``TypeError``. New: same class and message."""
        case = "qi_gl2"
        o = outcome(build_old, case)
        F, a, b, lev = case_data(case)
        G = old_group("qi_l1")
        n = outcome(
            KleinianGroup, G.B, G._get_O_basis(), contains=G._is_in_order, level=G.level, grouptype="GL2", seed=SEED, timeout=TIMEOUT
        )
        self.assertEqual(o[0], "err")
        self.assertEqual(o[1:], ("TypeError", "unable to convert -w to Number Field in w with defining polynomial x^2 + 1"))
        self.assertEqual(o, n)
        count("group.pinned.gl2_qi")

    def test_not_maximal_x2_plus_3(self):
        """Old defect (binding correction 1): with ``Z[w] != O_F`` (``x^2 + 3``) the basis ``w^e * o`` spans a
        non-maximal order, ``is_maximal()`` is nevertheless True at level 1, ``Covol`` is too small and the loop does not
        terminate: both old and new stop only through the timeout."""
        F = NumberField(polygen(QQ, "x") ** 2 + 3, "w")
        B = QuaternionAlgebra(F, 1, 1)
        i, j, k = B.gens()
        basis = [F.gen() ** e * o for o in [(1 + i) / 2, (j + k) / 2, (j - k) / 2, (1 - i) / 2] for e in range(2)]
        from darmonpoints.arithgroup import ArithGroup_nf_kleinian

        with fixed_seed(5):
            G0 = ArithGroup_nf_kleinian(F, F(1), F(1), F.ideal(1), grouptype="PSL2", magma=None, compute_presentation=False)
            o = outcome(G0._init_geometric_data, timeout=4)
        gmpy2.get_context().precision = 53
        n = outcome(KleinianGroup, B, basis, level=F.ideal(1), seed=5, timeout=4)
        self.assertEqual(o[:2], ("err", "RuntimeError"))
        self.assertEqual(n[:2], ("err", "Timeout"))
        self.assertEqual(o[2], n[2])
        self.assertEqual(o[2], "Timed out (4 sec) in NormalizedBasis")
        count("group.pinned.x2_plus_3_timeout")


@isolated
class Timeouts(KTest):
    def test_old_constructor_swallows_timeout(self):
        """Old defect: ``ArithGroup_nf_kleinian(..., timeout=T)`` never times out (``ArithGroup_nf_generic.__init__``
        consumes ``timeout`` and calls ``_init_geometric_data(**kwargs)`` without it). The new group honours it."""
        G = build_old_default("qi_l3", SEED, 1e-9)  # builds fine although the timeout is absurdly small
        self.assertGreater(len(G.Ugens), 0)
        count("group.pinned.old_timeout_swallowed")

    def test_group_timeout(self):
        G = old_group("qi_l3")
        with ambient(53):
            o = outcome(build_old, "qi_l3", SEED, 1e-9)  # the effective old path (see build_old)
        n = outcome(new_from_old, G, SEED, 1e-9)
        self.assertEqual(o[:2], ("err", "RuntimeError"))
        self.assertEqual(n[:2], ("err", "Timeout"))
        self.assertEqual(o[2], n[2])
        self.assertEqual(n[2], "Timed out (1e-09 sec) in NormalizedBasis")
        with self.assertRaises(Timeout):
            new_from_old(G, SEED, 1e-9)
        with self.assertRaises(RuntimeError):  # compatible with old callers
            new_from_old(G, SEED, 1e-9)
        count("group.timeout", 4)

    def test_forced_timeout_inside_non_maximal(self):
        G = old_group("d7_eich3")
        with self.assertRaises(Timeout) as e:
            new_from_old(G, SEED, 1e-9)
        self.assertEqual(str(e.exception), "Timed out (1e-09 sec) in NormalizedBasis")
        with ambient(53):
            o = outcome(build_old, "d7_eich3", SEED, 1e-9)
        self.assertEqual(o[1:], ("RuntimeError", "Timed out (1e-09 sec) in NormalizedBasis"))
        count("group.timeout.nonmaximal")


@isolated
class Independent(KTest):
    def test_known_abelianizations(self):
        """Independent of the old code: PSL2(Z[i]) (qi_l1) has abelianization Z/2 x Z/2; PSL2(Z[w]), w^2+w+1 = 0,
        has Z/3."""
        from darmonpoints.groups.relations import relation_matrix

        for case, expect in [("qi_l1", [2, 2]), ("q3_l1", [3])]:
            N = new_group(case)
            ed = relation_matrix(N.get_relation_words(), len(N.Ugens)).elementary_divisors()
            ed = [d for d in ed if d != 1]
            free = len(N.Ugens) - len(ed) - 0
            self.assertEqual(sorted(d for d in ed if d != 0), sorted(expect), (case, ed))
            count("group.abelianization_known")


if __name__ == "__main__":
    unittest.main()
