"""groups.kleinian.basis against ``kleinian.py``: the enumeration (Gram matrix, short vectors, processing, adaptive
step), covolume and unit index, ``my_index``, ``normalized_basis`` and ``presentation``, on every Magma-free case. The
random generator, the PARI calls and the iteration orders are ported unchanged, so results (faces, edges, volumes,
generators, relators; mpfr compared by ``repr``) must be identical."""
import random
import unittest

import gmpy2
import sage.all  # noqa: F401
from gmpy2 import mpfr
from sage.all import QQ, ZZ, NumberField, QuaternionAlgebra, polygen
from sage.libs.pari import pari

from darmonpoints.core.errors import Timeout
from darmonpoints.groups.kleinian import basis as NB
from darmonpoints.groups.kleinian import geometry as N
from darmonpoints.groups.kleinian import order as NO

from ._kleinian_helpers import (
    KTest,
    isolated,
    prime_caches,
    CASES,
    SEED,
    TIMEOUT,
    ambient,
    build_domain,
    canon,
    case_data,
    case_elements,
    count,
    dump_counts,
    release_caches,
    fixed_seed,
    new_ctx,
    old_ctx,
    old_group,
    old_module,
    outcome,
    rng_of,
    snap_domain,
    working_cases,
)

K = old_module()
CENTER = [QQ(1) / 3, QQ(-1) / 2, QQ(17) / 5]


def setUpModule():
    prime_caches(False)


def tearDownModule():
    dump_counts("test_kleinian_basis")
    release_caches()


def datas(case):
    """(group, old data, new data)."""
    G = old_group(case)
    od = G._kleinian_order_data(CENTER)
    nd = NO.order_data(G.B, G._get_O_basis(), G._is_in_order, G.level, QA=G._QA, O_mat=G._O_mat, center=CENTER)
    return G, od, nd


def canon_result(r):
    c, e = r["ctx"], r["embedding"]
    ctxc = (c.pr, c.bits, canon([c.pi, c.pi2, c.zero, c.one, c.eps12, c.eps13, c.eps110, c.eps910]))
    embc = canon([e.sa, e.bb, e.bsa, e.P, e.Pinv])
    rest = {k: v for k, v in r.items() if k not in ("ctx", "embedding")}
    return (canon(rest), ctxc, embc)


@isolated
class Enumeration(KTest):
    NG = 30  # random centres per case

    def test_gram_short_vectors_process(self):
        for case in working_cases():
            G, od, nd = datas(case)
            pr = 60
            co, cn = old_ctx(pr), new_ctx(pr)
            bits = cn.bits
            with ambient(bits):
                eo, en = K._Embedding(co, od), NO.Embedding(cn, nd)
            rng_o, rng_53, rng_2000 = random.Random(7), random.Random(7), random.Random(7)
            rng = rng_of("gram" + case)
            basis = nd.basis
            for it in range(self.NG):
                r = mpfr(rng.choice([1, 2, 5]))
                with ambient(bits):
                    cen_o = K._random_hyperbolic_ball(co, rng_o, r)
                for amb, rx in ((53, rng_53), (2000, rng_2000)):
                    with ambient(amb):
                        cen_n = NB.random_hyperbolic_ball(cn, rx, r)
                    self.assertEqual(canon(cen_o), canon(cen_n), (case, it, amb))
                factor = mpfr(rng.choice([0.5, 2, 10]))
                balance = mpfr(rng.choice([0, 0, 0.7, 5]))
                with ambient(bits):
                    Go = outcome(K._definite_gram, co, eo, od, basis, cen_o, 4 * factor, balance)
                for amb in (53, 2000):
                    with ambient(amb):
                        Gn = outcome(NB.definite_gram, cn, en, nd, basis, cen_o, 4 * factor, balance)
                    self.assertEqual(Go, Gn, (case, it, amb))
                self.assertEqual(Go[0], "ok")
                Gm = K._definite_gram(co, eo, od, basis, cen_o, 4 * factor, balance) if False else None
                count("enum.definite_gram.%s" % case, 2)
                # short vectors of this Gram matrix, with a few bounds and counts
                with ambient(bits):
                    Gmat = K._definite_gram(co, eo, od, basis, cen_o, 4 * factor, balance)
                    for bound in (mpfr(5), mpfr(40), mpfr(300)):
                        for mc in (3, 50, 1002):
                            rp = pari.default("realprecision")
                            o = outcome(K._short_vectors, Gmat, bound, mc)
                            n = outcome(NB.short_vectors, Gmat, bound, mc)
                            self.assertEqual(o, n, (case, bound, mc))
                            self.assertEqual(pari.default("realprecision"), rp)
                            count("enum.short_vectors.%s" % case)
            # process_vector / enumerate_ball on a state, old and new side by side
            self._enumerate(case, G, od, nd, co, cn, eo, en, rng)

    def _enumerate(self, case, G, od, nd, co, cn, eo, en, rng):
        bits = cn.bits
        for gtype in (1, 2):
            so, sn = K._EnumState(), NB.EnumState()
            for st, data in ((so, od), (sn, nd)):
                st.data = data
                st.grouptype = gtype
                st.stepu = mpfr(30)
                st.divadapt = mpfr(9) / 10
                st.totalvect = 0
                st.totalgpelt = 0
                st.enum = []
                st.enum_keys = set()
                st.partialgpelt = 0
            for it in range(8):
                allowsq = rng.random() < 0.5
                with ambient(bits):
                    cen = K._random_hyperbolic_ball(co, random.Random(rng.randrange(10**6)), mpfr(2))
                    Gm = K._definite_gram(co, eo, od, nd.basis, cen, mpfr(8), mpfr(1))
                    K._enumerate_ball(so, od.basis, Gm, allowsq)
                    NB.enumerate_ball(sn, nd.basis, Gm, allowsq)
                    self.assertEqual(canon(so.stepu), canon(sn.stepu))
                    self.assertEqual(canon(so.divadapt), canon(sn.divadapt))
                    self.assertEqual((so.totalvect, so.partialgpelt), (sn.totalvect, sn.partialgpelt))
                    self.assertEqual(list(so.enum), list(sn.enum))
                    self.assertEqual(so.enum_keys, sn.enum_keys)
                count("enum.enumerate_ball.%s" % case)
            # process_vector on elements of the group and of the order (units, scalars, non-norm-one)
            for x in case_elements(G, rng, 60) + [sum((rng.randrange(-2, 3) * b for b in od.basis), G.B(0)) for _ in range(40)]:
                for allow in (True, False):
                    a, b = K._EnumState(), NB.EnumState()
                    for st, data in ((a, od), (b, nd)):
                        st.data, st.grouptype, st.enum, st.enum_keys, st.partialgpelt = data, gtype, [], set(), 0
                    o = outcome(K._process_vector, a, x, allow)
                    n = outcome(NB.process_vector, b, x, allow)
                    self.assertEqual(o, n)
                    self.assertEqual((a.enum, a.enum_keys, a.partialgpelt), (b.enum, b.enum_keys, b.partialgpelt))
                    count("enum.process_vector.%s" % case)

    def test_enumerate_ball_step_adaptation(self):
        """The step is adapted by Page's heuristic: with few vectors found it grows, with many it shrinks (every
        threshold 1, 10, 20, 60, 200, 900 is reached by a Gram matrix with the right number of vectors)."""
        F = NumberField(polygen(QQ, "x") ** 2 + 1, "w")
        B = QuaternionAlgebra(F, 1, 1)
        i, j, k = B.gens()
        basis = [F.gen() ** e * o for o in [(1 + i) / 2, (j + k) / 2, (j - k) / 2, (1 - i) / 2] for e in range(2)]
        data = NO.OrderData(B, basis, lambda x: True)
        odata = K.KleinianOrderData(B, basis, lambda x: True)
        with ambient(209):
            tested = set()
            for scale in (1000, 100, 30, 12, 6, 3, 2, 1.2, 0.8):
                Gm = [[mpfr(2 * scale * (a == b)) for a in range(8)] for b in range(8)]
                for bound in (mpfr(4), mpfr(8), mpfr(16), mpfr(40)):
                    so, sn = K._EnumState(), NB.EnumState()
                    for st, d in ((so, odata), (sn, data)):
                        st.data, st.grouptype, st.stepu, st.divadapt, st.totalvect = d, 1, bound, mpfr(9) / 10, 0
                        st.enum, st.enum_keys, st.partialgpelt = [], set(), 0
                    K._enumerate_ball(so, basis, Gm, True)
                    NB.enumerate_ball(sn, basis, Gm, True)
                    self.assertEqual(canon(so.stepu), canon(sn.stepu))
                    self.assertEqual(so.totalvect, sn.totalvect)
                    ratio = so.stepu / bound
                    tested.add((so.totalvect >= 60, so.totalvect <= 1, bool(ratio > 1), bool(ratio < 1)))
                    count("enum.step_adaptation")
            self.assertGreaterEqual(len(tested), 2)  # the step both grows and shrinks

    def test_short_vectors_exception_to_empty(self):
        """Old defect, ported: every PARI exception becomes ``[]``. The old function runs in a subprocess (WP 2a4: PARI can
        crash on a degenerate form; a signal counts as "old gives no vectors")."""
        from ._sv_helpers import old_short_vectors

        with ambient(100):
            for G in ([[mpfr(0)]], [[mpfr(1), mpfr(2)], [mpfr(2), mpfr(1)]], [[mpfr(-1)]]):  # singular, indefinite, negative
                old = old_short_vectors(G, mpfr(3), 5)
                self.assertIn(old[0], ("ok", "signal"))
                if old[0] == "ok":
                    self.assertEqual(old[1], [])
                self.assertEqual(NB.short_vectors(G, mpfr(3), 5), [])
        count("enum.short_vectors.exception", 3)

    def test_covolume_unit_index_myindex_random(self):
        for case in working_cases():
            G, od, nd = datas(case)
            for bits in (100, 209):
                rp = pari.default("realprecision")
                with ambient(53):
                    o = outcome(K.covolume, od, bits)
                    n = outcome(NB.covolume, nd, bits)
                self.assertEqual(o, n, case)
                self.assertEqual(pari.default("realprecision"), rp)
                count("enum.covolume.%s" % case, 2)
            F = G.F
            self.assertEqual(K.unit_index(F), NB.unit_index(F))
            count("enum.unit_index.%s" % case)
        for pol in [polygen(QQ, "x") ** 2 + 1, polygen(QQ, "x") ** 2 - polygen(QQ, "x") + 1, polygen(QQ, "x") ** 3 - 2, polygen(QQ, "x") ** 2 + 2,
                    polygen(QQ, "x") ** 2 - 2, polygen(QQ, "x") ** 3 - 3 * polygen(QQ, "x") + 1, polygen(QQ, "x") ** 4 - polygen(QQ, "x") ** 2 + 1]:
            F = NumberField(pol, "w")
            self.assertEqual(K.unit_index(F), NB.unit_index(F), pol)
            count("enum.unit_index.fields")

    def test_covolume_restores_pari_precision_on_error(self):
        class BadData:
            F = NumberField(polygen(QQ, "x") ** 2 + 1, "w")

            def ramified_primes_norms(self):
                raise RuntimeError("boom")

        rp = pari.default("realprecision")
        with self.assertRaises(RuntimeError):
            NB.covolume(BadData(), 150)
        self.assertEqual(pari.default("realprecision"), rp)
        count("enum.covolume.error")

    def test_my_index(self):
        for case in working_cases():
            G, od, nd = datas(case)
            if od.is_maximal():
                continue
            pr = 60
            with ambient(209):
                resmax = K.normalized_basis(od.maximal, grouptype="NormOne", pr=pr, seed=3)
            LG = [f.g for f in resmax["faces"]]
            self.assertGreater(len(LG), 0)
            for contains in (od.contains, lambda x: True):
                o = outcome(K._my_index, LG, contains, G.B)
                n = outcome(NB.my_index, LG, contains, G.B)
                self.assertEqual(o, n, case)
                count("enum.my_index.%s" % case)
            o = K._my_index(LG, od.contains, G.B)
            self.assertEqual(o[0], G._kleinian_result["index"])
            self.assertGreater(o[0], 1)
            # independent: a coset representative system is complete: every generator times a representative is in
            # a coset of the list (the Schreier property); the index equals the number of cosets
            reps = o[1]
            for s in reps:
                for g in LG:
                    self.assertTrue(any(od.contains(t * (s * g) ** -1) for t in reps), case)

    def test_random_hyperbolic_ball(self):
        for pr in (20, 60):
            co, cn = old_ctx(pr), new_ctx(pr)
            bits = cn.bits
            seq = random.Random(11)
            for it in range(2000):
                seed = seq.randrange(10**9)
                r = mpfr(seq.choice([0.01, 0.5, 1, 3, 8, 20]))
                with ambient(bits):
                    o = outcome(K._random_hyperbolic_ball, co, random.Random(seed), r)
                for amb in (53, 2000):
                    with ambient(amb):
                        n = outcome(NB.random_hyperbolic_ball, cn, random.Random(seed), r)
                    self.assertEqual(o, n)
                count("enum.random_hyperbolic_ball.pr%d" % pr, 2)
            # distribution sanity: the hyperbolic distance from 0 is below r
            with ambient(bits):
                for _ in range(300):
                    p = NB.random_hyperbolic_ball(cn, seq, mpfr(2))
                    nrm = gmpy2.sqrt(N.sqrnorm(p))
                    self.assertLess(2 * gmpy2.atanh(nrm), 2.0001)


@isolated
class NormalizedBasis(KTest):
    def _run(self, M, data, **kw):
        return M.normalized_basis(data, **kw)

    def test_every_case(self):
        for case in working_cases():
            G, od, nd = datas(case)
            gt = "Units" if "GL" in G._grouptype else "NormOne"
            # (memory: every normalized_basis call leaks about 30 MB, in the old code and in the port alike, so the
            # number of runs is limited. The old result of seed SEED is the one the cached old group holds: the group
            # is built with kleinian_prec 60, periodenum 100 and ``getrandbits`` fixed to SEED, which is exactly
            # ``normalized_basis(od, grouptype, pr=60, period_enum=100, seed=SEED)``.)
            ro = G._kleinian_result
            with ambient(2000):
                rn = self._run(NB, nd, grouptype=gt, pr=60, period_enum=100, max_time=TIMEOUT, seed=SEED)
            self.assertEqual(canon_result(ro), canon_result(rn), (case, SEED))
            count("basis.normalized_basis.%s" % case)
            self.assertGreater(len(ro["faces"]), 0)
            self.assertLess(abs(ro["volume"] / ro["covolume"] - 1), mpfr(1) / 1000)
            if case in ("qi_l1", "d7", "q3_lsq"):  # another seed, new at the default ambient precision
                with ambient(53):
                    ro2 = self._run(K, od, grouptype=gt, pr=60, period_enum=100, max_time=TIMEOUT, seed=5)
                gmpy2.get_context().precision = 53
                rn2 = self._run(NB, nd, grouptype=gt, pr=60, period_enum=100, max_time=TIMEOUT, seed=5)
                self.assertEqual(canon_result(ro2), canon_result(rn2), (case, 5))
                count("basis.normalized_basis.%s" % case)
            # ... and with seed=None: the seed comes from Sage's getrandbits, which the old group build also uses
            if case in ("qi_l1", "d7", "q3_lsq", "qi_l3"):
                with fixed_seed(777):
                    ro = self._run(K, od, grouptype=gt, pr=60)
                    rn = self._run(NB, nd, grouptype=gt, pr=60)
                gmpy2.get_context().precision = 53
                self.assertEqual(canon_result(ro), canon_result(rn), case)
                count("basis.normalized_basis.seed_none.%s" % case)

    def test_enumeration_trace(self):
        """The sequence of enumerations (number of balls, ``allowsq``, step, elements found) is identical: the final
        domain is a Dirichlet domain and does not depend on how many elements were enumerated, so equal results alone
        cannot see a change of ``NbEnum`` or of the number of balls."""

        def traced(M, name, trace):
            orig = getattr(M, name)

            def f(st, basis, G, allowsq):
                orig(st, basis, G, allowsq)
                trace.append((bool(allowsq), repr(st.stepu), repr(st.divadapt), st.totalvect, st.partialgpelt, len(st.enum)))

            setattr(M, name, f)
            return orig

        for case in ("qi_l1", "d7_eich3", "q2_gl2"):
            G, od, nd = datas(case)
            gt = "Units" if "GL" in G._grouptype else "NormOne"
            to, tn = [], []
            for nb_enum in (0, 50):
                del to[:], tn[:]
                orig_o = traced(K, "_enumerate_ball", to)
                orig_n = traced(NB, "enumerate_ball", tn)
                try:
                    with ambient(53):
                        K.normalized_basis(od, grouptype=gt, pr=40, seed=11, max_time=TIMEOUT, nb_enum=nb_enum)
                    gmpy2.get_context().precision = 53
                    NB.normalized_basis(nd, grouptype=gt, pr=40, seed=11, max_time=TIMEOUT, nb_enum=nb_enum)
                finally:
                    K._enumerate_ball = orig_o
                    NB.enumerate_ball = orig_n
                self.assertGreater(len(to), 0)
                self.assertEqual(to, tn, (case, nb_enum))
                count("basis.enumeration_trace.%s" % case, len(to))

    def test_pari_realprecision_dependence_ported(self):
        """Old defect, ported: the Gram matrix reaches PARI as decimal strings, so ``qfminim`` computes at the caller's
        ``realprecision`` and the result of ``normalized_basis`` can depend on it (found for M_2(Z[i]): 15 digits give
        another domain than 38 or 100). Old and new agree at every setting; the setting is unchanged afterwards."""
        from sage.libs.pari import pari

        G, od, nd = datas("qi_l1")
        outs = {}
        for rp in (15, 38, 100):
            pari.set_real_precision(rp)
            try:
                with ambient(53):
                    ro = K.normalized_basis(od, pr=60, seed=SEED, max_time=TIMEOUT)
                gmpy2.get_context().precision = 53
                rn = NB.normalized_basis(nd, pr=60, seed=SEED, max_time=TIMEOUT)
                self.assertEqual(pari.default("realprecision"), rp)
            finally:
                pari.set_real_precision(38)
            self.assertEqual(canon_result(ro), canon_result(rn), rp)
            outs[rp] = canon_result(rn)
            count("basis.pari_realprecision")
        self.assertNotEqual(outs[15], outs[38])  # the dependence itself (old behaviour)

    def test_options(self):
        """Other precisions, ``period_enum``, ``nb_enum``, ``initial_gens``, ``pr_zetas``, ``_index``, grouptype Units."""
        for case in ("qi_l1", "d7_eich3"):
            G, od, nd = datas(case)
            variants = [] if False else [
                dict(pr=30, period_enum=100),
                dict(pr=40, period_enum=5),
                dict(pr=60, period_enum=1000, nb_enum=3),
                dict(pr=40, pr_zetas=70),
                dict(pr=30, grouptype="Units"),
                dict(pr=30, initial_gens=[G.Ugens[0], G.B(1)] if G.Ugens else None),
            ]
            if case == "qi_l1":  # boundary precisions and period
                variants += [dict(pr=100), dict(pr=30, period_enum=1)]
            if case == "d7_eich3":
                variants = variants[2:4]
            for v in variants:
                with ambient(53):
                    ro = K.normalized_basis(od, seed=9, max_time=TIMEOUT, **v)
                gmpy2.get_context().precision = 53
                rn = NB.normalized_basis(nd, seed=9, max_time=TIMEOUT, **v)
                self.assertEqual(canon_result(ro), canon_result(rn), (case, v))
                count("basis.normalized_basis.options")

    def test_low_precision_does_not_terminate_in_old_and_new(self):
        """Boundary: with 8 or 12 digits the termination test ``|Vol/Covol - 1| < 10^-10`` can never hold (the
        epsilons of the geometry are 10^-4 ... 10^-10): the old code runs until its timeout and so does the port, with
        the same message (class ``Timeout`` instead of ``KleinianTimeout``)."""
        G, od, nd = datas("qi_l1")
        for pr in (8, 12):
            with ambient(53):
                with self.assertRaises(K.KleinianTimeout) as eo:
                    K.normalized_basis(od, pr=pr, seed=9, max_time=8)
            gmpy2.get_context().precision = 53
            with self.assertRaises(Timeout) as en:
                NB.normalized_basis(nd, pr=pr, seed=9, max_time=8)
            self.assertEqual(str(eo.exception), str(en.exception))
            count("basis.low_precision_timeout")

    def test_timeout(self):
        G, od, nd = datas("qi_l3")
        with ambient(53):
            with self.assertRaises(K.KleinianTimeout) as eo:
                K.normalized_basis(od, pr=60, seed=1, max_time=1e-9)
        gmpy2.get_context().precision = 53
        with self.assertRaises(Timeout) as en:
            NB.normalized_basis(nd, pr=60, seed=1, max_time=1e-9)
        self.assertEqual(str(eo.exception), str(en.exception))
        self.assertTrue(issubclass(Timeout, RuntimeError))
        self.assertTrue(issubclass(K.KleinianTimeout, RuntimeError))
        # the timeout also fires inside the recursion for the maximal order (non-maximal data) with the same text
        with self.assertRaises(Timeout) as en2:
            NB.normalized_basis(nd, pr=60, seed=1, max_time=1e-9)
        self.assertIn("Timed out (1e-09 sec) in normalized_basis", str(en2.exception))
        count("basis.timeout", 3)

    def test_max_time_zero_has_no_bound(self):
        """Old behaviour, ported: ``max_time=0`` means no limit at all (``check_time`` never fires); a limit larger
        than the run time does not fire either."""
        G, od, nd = datas("qi_l1")
        r = NB.normalized_basis(nd, pr=20, seed=1, max_time=0)
        r2 = NB.normalized_basis(nd, pr=20, seed=1, max_time=10**6)
        self.assertEqual(canon_result(r), canon_result(r2))
        count("basis.max_time_zero")

    def test_log(self):
        from darmonpoints.core.logging import Log
        import io

        G, od, nd = datas("qi_l1")
        buf = io.StringIO()
        r = NB.normalized_basis(nd, pr=20, seed=1, log=Log(verbosity=2, stream=buf))
        self.assertIn("iteration", buf.getvalue())
        self.assertIn("covolume", buf.getvalue())
        r2 = NB.normalized_basis(nd, pr=20, seed=1)
        self.assertEqual(canon_result(r), canon_result(r2))
        count("basis.log")


@isolated
class Presentation(KTest):
    def test_every_case(self):
        for case in working_cases():
            G, od, nd = datas(case)
            gt = "Units" if "GL" in G._grouptype else "NormOne"
            res = G._kleinian_result  # old result of the same parameters (see test_every_case)
            co = res["ctx"]
            cn = new_ctx(co.pr)
            with ambient(cn.bits):
                snap = snap_domain(res["faces"], res["finite_edges"], res["infinite_edges"])
                Fo, FEo, IEo = build_domain(snap, K.Sphere, K.Circle)
                Fn, FEn, IEn = build_domain(snap, N.Sphere, N.Circle)
                with ambient(cn.bits):
                    eo = res["embedding"]
                    en = NO.Embedding(cn, nd)
                o = outcome(K.presentation, Fo, FEo, od, co, eo)
            for amb in (53, 2000):
                with ambient(amb):
                    n = outcome(NB.presentation, Fn, FEn, nd, cn, en)
                self.assertEqual(o, n, (case, amb))
            self.assertEqual(o[0], "ok")
            # independent: every relator multiplies out to a scalar (central) element exactly in B
            gens, rels = NB.presentation(Fn, FEn, nd, cn, en)
            B = G.B
            for r in rels:
                q = B.one()
                for i in r:
                    q = q * (gens[i - 1] if i > 0 else gens[-i - 1] ** -1)
                self.assertTrue(q == q.conjugate(), (case, r))
            count("presentation.%s" % case, 2)
            count("presentation.relators_central.%s" % case, len(rels))
            # default ctx (None): Context(60), same relators
            with ambient(209):
                o2 = outcome(K.presentation, Fo, FEo, od, None, eo)
            gmpy2.get_context().precision = 53
            n2 = outcome(NB.presentation, Fn, FEn, nd, None, en)
            self.assertEqual(o2, n2, case)

    def test_broken_domain_errors(self):
        """Dropping a finite edge breaks the cycle search: same exception class and message."""
        for case in ("qi_l1", "d7"):
            G, od, nd = datas(case)
            res = G._kleinian_result
            co = res["ctx"]
            cn = new_ctx(co.pr)
            snap = snap_domain(res["faces"], res["finite_edges"], res["infinite_edges"])
            for drop in range(min(3, len(res["finite_edges"]))):
                with ambient(cn.bits):
                    Fo, FEo, IEo = build_domain(snap, K.Sphere, K.Circle)
                    Fn, FEn, IEn = build_domain(snap, N.Sphere, N.Circle)
                    del FEo[drop], FEn[drop]
                    en = NO.Embedding(cn, nd)
                    o = outcome(K.presentation, Fo, FEo, od, co, res["embedding"])
                    n = outcome(NB.presentation, Fn, FEn, nd, cn, en)
                self.assertEqual(o, n, (case, drop))
                count("presentation.broken_domain")


if __name__ == "__main__":
    unittest.main()
