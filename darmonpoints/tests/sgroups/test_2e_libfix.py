"""WP 2e: mutable representatives (hecke data / ti / g0 / coset_ti), the ``get_hecke_ti`` cache, pickling of the new
groups and the ``outfile`` header of a `D = 1` group. Old code (``sarithgroup``, built without Magma) is the oracle.

`p = 2, 3, 5, 7` are named explicitly. The stored groups of (5, 6, 1) are used where the datasets are present.
"""
import os
import tempfile
import unittest
from copy import copy

import sage.all  # noqa: F401
from sage.all import QQ, NumberField, dumps, loads, matrix, polygen, set_random_seed, vector

from darmonpoints.sarithgroup import ArithGroup as OldArithGroup
from darmonpoints.sarithgroup import BigArithGroup as OldBigArithGroup
from darmonpoints.groups.fuchsian import FuchsianGroup
from darmonpoints.groups.hecke_reps import HeckeData, frozen, hecke_reps
from darmonpoints.groups.matrix import MatrixGroup
from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
from darmonpoints.groups.store import Store
from darmonpoints.qalg.algebra import QuaternionAlgebra
from darmonpoints.qalg.orders import eichler_order
from darmonpoints.sgroups.bigarith import BigArithGroup, make_big_arith_group

STORE = os.path.join(os.environ.get("DARMON_DATASETS") or os.path.expanduser("~/DarmonVonk/datasets"), "arith_groups_v2")
NEEDS_STORE = unittest.skipUnless(os.path.isdir(STORE), "no datasets")
# (p, N) with p not dividing N
BIG = [(2, 11), (3, 11), (5, 11), (7, 5)]
_CACHE = {}


def cached(key, f):
    if key not in _CACHE:
        _CACHE[key] = f()
    return _CACHE[key]


def build_new(p, N, **kw):
    """A new `D = 1` group, built under the ``set_random_seed`` of :func:`build_old` (same wp)."""
    set_random_seed(4)
    return make_big_arith_group(p, 1, N, **kw)


def build_old(p, N, outfile=None):
    set_random_seed(4)
    return OldBigArithGroup(p, 1, N, use_shapiro=False, grouptype="PSL2", outfile=outfile)


def old_big(p, N):
    return cached(("old", p, N), lambda: build_old(p, N))


def new_big(p, N):
    """With the old group's wp and BT representatives (the searches draw random words: two builds need not agree)."""

    def f():
        H = old_big(p, N)
        return build_new(p, N, wp=H.wp(), BT_reps=H.get_BT_reps())

    return cached(("new", p, N), f)


def new_matrix(N):
    return cached(("newm", N), lambda: MatrixGroup(N, grouptype="PSL2"))


def old_matrix(N):
    return cached(("oldm", N), lambda: OldArithGroup(QQ, 1, None, N, grouptype="PSL2"))


def stored_big():
    return cached("stored", lambda: BigArithGroup.from_parts(*Store([STORE]).load_parts(5, 6, 1)))


def mutable(reps):
    return tuple(copy(m) for m in reps)


def raw(data):
    return {(g, q): t.quaternion_rep for (g, q), t in data.items()}


class TestMutableHeckeData(unittest.TestCase):
    def check(self, new, old, ell, reps):
        """``reps``: immutable representatives of ``new``'s order; the call gets mutable copies."""
        mine = mutable(reps)
        theirs = mutable(reps)
        self.assertTrue(all(m.is_mutable() for m in mine))
        d = new.get_hecke_data(ell, hecke_reps=mine)
        self.assertTrue(all(m.is_mutable() for m in mine), "the caller's representatives were changed")
        e = old.get_hecke_data(ell, hecke_reps=theirs, use_magma=False)
        self.assertEqual(len(d), len(e))
        self.assertEqual(len(d), len(reps) * len(new.gens()))
        self.assertEqual(raw(d), raw(e))
        # the old caller indexes with the same (still mutable) objects
        for gamma in new.gens():
            for g in mine:
                self.assertIn((g, gamma.quaternion_rep), d)
                self.assertEqual(d[(g, gamma.quaternion_rep)], d.get((g, gamma.quaternion_rep)))
        self.assertTrue(all(m.is_mutable() for m in mine))
        self.assertIs(d, new.get_hecke_data(ell, hecke_reps=mutable(reps)))
        self.assertIs(d, new.get_hecke_data(ell, hecke_reps=reps))
        return len(d)

    def test_matrix_group(self):
        for N, ell in ((3, 5), (11, 2), (11, 3), (11, 5)):
            new, old = new_matrix(N), old_matrix(N)
            reps = old.get_hecke_reps(ell, use_magma=False)
            self.assertGreater(self.check(new, old, ell, tuple(reps)), 0)
            self.assertIs(new.get_hecke_data(ell), new.get_hecke_data(ell, hecke_reps=mutable(reps)))
            self.assertIs(type(new.get_hecke_data(ell)), HeckeData)

    def test_up_reps_of_darmonvonk(self):
        """The call of darmonvonk.py: ``wp^-1 * o * wp`` (mutable) over ``Up_reps``, then indexing with them."""
        for p, N in BIG:
            G, H = new_big(p, N), old_big(p, N)
            wp = G.wp()
            reps = [wp**-1 * o * wp for o in G.get_Up_reps()]
            owp = H.wp()
            self.assertEqual(reps, [owp**-1 * o * owp for o in H.get_Up_reps()], p)
            for m in reps:
                m.set_immutable()
            self.check(G.small_group(), H.small_group(), p, tuple(reps))

    def test_mutable_g0(self):
        new, old = new_matrix(11), old_matrix(11)
        r = old.get_hecke_reps(5, use_magma=False)
        g0, og0 = copy(r[1]), copy(r[1])
        reps = new.get_hecke_reps(5, g0=g0)
        self.assertTrue(g0.is_mutable())
        self.assertEqual(reps, old.get_hecke_reps(5, g0=og0, use_magma=False))
        self.assertNotEqual(reps, new.get_hecke_reps(5))
        self.assertTrue(new.get_hecke_reps.is_in_cache(5, g0=g0))
        self.assertIs(reps, new.get_hecke_reps(5, g0=copy(r[1])))
        g0 = copy(r[2])
        d = new.get_hecke_data(5, g0=g0)
        self.assertTrue(g0.is_mutable())
        self.assertEqual(raw(d), raw(old.get_hecke_data(5, g0=copy(r[2]), use_magma=False)))
        g0 = copy(r[3])
        new.get_hecke_reps.set_cache((r[3],), 13, True, g0, False)
        self.assertEqual(new.get_hecke_reps(13, g0=copy(r[3])), (r[3],))
        self.assertTrue(g0.is_mutable())
        new.get_hecke_reps.clear_cache()

    def test_hecke_reps_function_leaves_g0(self):
        G = new_matrix(11)
        r = G.get_hecke_reps(5)
        g0 = copy(r[4])
        reps = hecke_reps(G, 5, g0=g0)
        self.assertTrue(g0.is_mutable())
        self.assertEqual(reps[0], g0)
        self.assertFalse(any(m.is_mutable() for m in reps))

    def test_frozen(self):
        m = matrix(QQ, 2, 2, [1, 2, 3, 4])
        a = frozen((m, (m, 1)))
        self.assertTrue(m.is_mutable())
        self.assertFalse(a[0].is_mutable() or a[1][0].is_mutable())
        l = [m]
        self.assertIs(frozen(l), l)
        q = QuaternionAlgebra(QQ, 6, 5).B.gen(0)
        self.assertIs(frozen(q), q)

    @NEEDS_STORE
    def test_stored_group(self):
        S = stored_big()
        G = S.small_group()
        from darmonpoints.groups.store import load_group

        old = cached("oldstored", lambda: load_group(5, 6, 1, [STORE])).small_group()
        for ell in (7, 11):
            reps = G.get_hecke_reps(ell)
            d = G.get_hecke_data(ell, hecke_reps=list(reps))
            e = old.get_hecke_data(ell, hecke_reps=tuple(old.B(list(r.coefficient_tuple())) for r in reps), use_magma=False)
            self.assertEqual({(str(g), str(q)): str(t.quaternion_rep) for (g, q), t in d.items()},
                             {(str(g), str(q)): str(t.quaternion_rep) for (g, q), t in e.items()})


class TestHeckeTiCache(unittest.TestCase):
    def test_values_identity_and_key(self):
        for N, ell in ((3, 5), (11, 2), (11, 3)):
            G, H = MatrixGroup(N, grouptype="PSL2"), old_matrix(N)
            reps = G.get_hecke_reps(ell)
            g0 = G.get_hecke_reps(ell, g0=reps[1])
            for gamma, ogamma in zip(G.gens(), H.gens()):
                for gk1 in reps:
                    a = G.get_hecke_ti(gk1, gamma, ell, reps=reps)
                    self.assertIs(a, G.get_hecke_ti(copy(gk1), gamma, ell, reps=mutable(reps)))
                    self.assertIs(a, G.get_hecke_ti(gk1, gamma, l=ell, use_magma=False, reps=reps, conservative=False))
                    self.assertEqual(
                        a.quaternion_rep, H.get_hecke_ti(gk1, ogamma, ell, reps=reps).quaternion_rep
                    )
                    self.assertFalse(a.quaternion_rep.is_mutable())
                    # conservative and use_magma are part of the key, as in the old cached_method
                    b = G.get_hecke_ti(gk1, gamma, ell, reps=reps, conservative=True)
                    c = G.get_hecke_ti(gk1, gamma, ell, True, reps=reps)
                    self.assertIsNot(a, b)
                    self.assertIsNot(a, c)
                    self.assertEqual(a, b)
                # reps is part of the key
                for gk1 in g0:
                    self.assertEqual(
                        G.get_hecke_ti(gk1, gamma, ell, reps=g0).quaternion_rep,
                        H.get_hecke_ti(gk1, ogamma, ell, reps=g0).quaternion_rep,
                    )
            # same gk1 and gamma, two representative sets: two different answers
            gk1 = reps[1]
            differ = 0
            for gamma in G.gens():
                x = G.get_hecke_ti(gk1, gamma, ell, reps=reps)
                y = G.get_hecke_ti(gk1, gamma, ell, reps=g0[::-1])
                z = [gk1**-1 * gamma.quaternion_rep * r for r in g0[::-1]]
                self.assertIn(y.quaternion_rep, z)
                differ += x.quaternion_rep != y.quaternion_rep
            self.assertGreater(differ, 0, (N, ell))

    def test_reps_with_same_first_entry(self):
        """All of ``reps`` is in the key: two sets with the same first entry give their own answers."""
        for N, ell in ((3, 5), (11, 2), (11, 3)):
            G, H = MatrixGroup(N, grouptype="PSL2"), old_matrix(N)
            reps = G.get_hecke_reps(ell)
            h = G.gen(0).quaternion_rep
            other = [r * h for r in reps[1:]]  # the same cosets, other representatives
            for m in other:
                m.set_immutable()
            other = (reps[0],) + tuple(other)
            differ = 0
            for gamma, ogamma in zip(G.gens(), H.gens()):
                for gk1 in reps:
                    a = G.get_hecke_ti(gk1, gamma, ell, reps=reps)
                    b = G.get_hecke_ti(gk1, gamma, ell, reps=other)
                    self.assertEqual(b.quaternion_rep, H.get_hecke_ti(gk1, ogamma, ell, reps=other).quaternion_rep)
                    differ += a.quaternion_rep != b.quaternion_rep
            self.assertGreater(differ, 0, (N, ell))

    def test_minus_gamma_shares_entry_as_old(self):
        G, H = MatrixGroup(11, grouptype="PSL2"), OldArithGroup(QQ, 1, None, 11, grouptype="PSL2")
        reps = G.get_hecke_reps(3)
        for gamma, ogamma in zip(G.gens(), H.gens()):
            minus, ominus = G(-gamma.quaternion_rep), H(-ogamma.quaternion_rep)
            self.assertEqual(minus, gamma)
            a = G.get_hecke_ti(reps[0], gamma, 3, reps=reps)
            oa = H.get_hecke_ti(reps[0], ogamma, 3, reps=reps)
            self.assertIs(a, G.get_hecke_ti(reps[0], minus, 3, reps=reps))
            self.assertIs(oa, H.get_hecke_ti(reps[0], ominus, 3, reps=reps))

    def test_embedding_and_l_are_part_of_key(self):
        for p, N in BIG:
            G = new_big(p, N).small_group()
            reps = new_big(p, N).get_Up_reps()
            reps = tuple(reps)
            calls = []

            def emb(g, prec):
                calls.append(g)
                return G.embed(g, prec)

            gamma = G.gen(0)
            a = G.get_hecke_ti(reps[0], gamma, None, reps=reps)
            b = G.get_hecke_ti(reps[0], gamma, None, reps=reps, embedding=emb)
            self.assertGreater(len(calls), 0, p)
            self.assertIsNot(a, b)
            self.assertEqual(a, b)
            c = G.get_hecke_ti(reps[0], gamma, p, reps=reps)
            self.assertIsNot(a, c)
            old = old_big(p, N).small_group()
            for gk1 in reps:
                for x, y in zip(G.gens(), old.gens()):
                    self.assertEqual(
                        G.get_hecke_ti(gk1, x, None, reps=reps).quaternion_rep,
                        old.get_hecke_ti(gk1, y, None, reps=reps).quaternion_rep,
                    )

    def test_unhashable_reps_refused_as_old(self):
        G, H = new_matrix(11), old_matrix(11)
        reps = G.get_hecke_reps(3)
        for X in (G, H):
            with self.assertRaises(TypeError):
                X.get_hecke_ti(reps[0], X.gen(0), 3, reps=list(reps))

    def test_data_uses_the_cache(self):
        G = MatrixGroup(11, grouptype="PSL2")
        d = G.get_hecke_data(3)
        reps = G.get_hecke_reps(3)
        for gamma in G.gens():
            for g in reps:
                self.assertIs(d[(g, gamma.quaternion_rep)], G.get_hecke_ti(g, gamma, 3, True, reps=reps))


class TestCosetTi(unittest.TestCase):
    def test_mutable_input(self):
        for p, N in BIG:
            G, H = new_big(p, N), old_big(p, N)
            reps = G.get_BT_reps()
            gn = [g.quaternion_rep for g in G.Gn.gens()]
            xs = [G.Gn.B(1)] + list(reps) + [g * r for g in gn for r in reps]
            for x in xs:
                mine = copy(x)
                self.assertTrue(mine.is_mutable())
                a, i = G.get_coset_ti(mine)
                self.assertTrue(mine.is_mutable(), (p, x))
                oa, oi = H.get_coset_ti(copy(x))
                self.assertEqual((a, i), (oa, oi), (p, x))
                self.assertEqual(a * reps[i], x)
                self.assertFalse(a.is_mutable())
                self.assertIs(G.get_coset_ti(copy(x))[0], a)


class TestPickle(unittest.TestCase):
    def same_group(self, G, H, ell=None):
        self.assertIs(type(H), type(G))
        self.assertEqual([g.quaternion_rep for g in G.gens()], [g.quaternion_rep for g in H.gens()])
        self.assertTrue(all(g.parent() is H for g in H.gens()))
        self.assertEqual(G.get_relation_words(), H.get_relation_words())
        for g, h in zip(G.gens(), H.gens()):
            self.assertEqual((g * g).word_rep, (h * h).word_rep)
        if ell is not None:
            d, e = G.get_hecke_data(ell), H.get_hecke_data(ell)
            self.assertEqual(raw(d), raw(e))

    def roundtrip(self, G):
        return loads(dumps(G))

    def test_fuchsian_splitting_precisions(self):
        """Layout B caches the matrices per precision: they and the embeddings survive the round trip."""
        G = FuchsianGroup.from_order(
            eichler_order(QuaternionAlgebra(QQ, 6, 5), 1), compute_presentation=False
        )
        qs = [G.B([1, 2, 3, 4]), G.B([0, 1, 0, 0]), G.B([1, 1, 1, 1]) / 7]
        precs = (53, 100, 200, 80)  # 80 is asked after 200: it gets the matrices of precision 200
        values = {p: [G.get_archimedean_embedding(p)(q) for q in qs] for p in precs}
        splits = {p: G._splitting_at_infinity(p) for p in precs}
        self.assertEqual([splits[p][1].base_ring().precision() for p in precs], [53, 100, 200, 200])
        for p, got in zip(precs, (53, 100, 200, 200)):
            # the embedding itself, not only the splitting: its precision and the relation i^2 = a
            m = G.get_archimedean_embedding(p)(G.B.gen(0))
            self.assertEqual(m.base_ring().precision(), got, p)
            self.assertLess(max(abs(c) for c in (m * m - 6).list()), 2.0 ** (10 - got), p)
        H = self.roundtrip(G)
        for p in precs:
            got = H._splitting_at_infinity(p)
            self.assertEqual([m.base_ring().precision() for m in got], [m.base_ring().precision() for m in splits[p]], p)
            self.assertEqual([m.list() for m in got], [m.list() for m in splits[p]], p)
            got = [H.get_archimedean_embedding(p)(q) for q in qs]
            self.assertEqual([m.base_ring().precision() for m in got], [m.base_ring().precision() for m in values[p]], p)
            self.assertEqual([m.list() for m in got], [m.list() for m in values[p]], p)

    def test_fuchsian_group(self):
        G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
        ell = 7
        G.get_hecke_data(ell)
        G.get_hecke_ti(G.get_hecke_reps(ell)[0], G.gen(0), ell, reps=G.get_hecke_reps(ell))
        qs = [g.quaternion_rep for g in G.gens()]
        values = [G.get_archimedean_embedding(53)(q) for q in qs]
        H = self.roundtrip(G)
        # the caches of the old cached_method (hecke data / ti) are not pickled
        self.assertFalse([k for k in H._cache if k[0] in ("hecke_ti", "hecke_data")])
        self.assertTrue([k for k in G._cache if k[0] == "hecke_data"])
        self.assertEqual([H.get_archimedean_embedding(53)(q) for q in qs], values)
        self.same_group(G, H, ell)
        self.same_group(G, self.roundtrip(H), ell)
        x = H.gen(0)
        self.assertIs(self.roundtrip(x).parent().__class__, FuchsianGroup)

    def test_equality_and_hash_after_roundtrip(self):
        """Elements hashed before ``dumps`` must equal freshly built ones (the hash contains ``hash(parent)``)."""
        order = eichler_order(QuaternionAlgebra(QQ, 6, 5), 1)
        for grouptype in ("PSL2", "SL2"):
            for G in (FuchsianGroup.from_order(order, grouptype=grouptype), MatrixGroup(11, grouptype=grouptype)):
                reps = G.get_hecke_reps(3 if G.discriminant == 1 else 7)
                ell = 3 if G.discriminant == 1 else 7
                elements = [G.gen(i) for i in range(len(G.gens()))] + [G.gen(0) * G.gen(1)]
                stored = {x: k for k, x in enumerate(elements)}  # hashes every element
                G2, elements2, stored2 = loads(dumps((G, elements, stored)))
                for H, loaded in (self.roundtrip((G, elements)), (G2, elements2)):
                    for k, a in enumerate(loaded):
                        self.assertIs(a.parent(), H)
                        c = H(a.quaternion_rep)
                        self.assertTrue(a == c and c == a and not a != c, (grouptype, k))
                        self.assertEqual(hash(a), hash(c), (grouptype, k))
                        self.assertEqual(len({a, c}), 1)
                        t = H.get_hecke_ti(reps[0], a, ell, reps=reps)
                        self.assertIs(t, H.get_hecke_ti(reps[0], c, ell, reps=reps))
                    for i in range(len(H.gens())):
                        self.assertIn(H(H.gen(i).quaternion_rep), H.gens())
                for k, a in enumerate(elements2):
                    self.assertEqual(stored2[G2(a.quaternion_rep)], k)
                x = loads(dumps(elements[0]))
                self.assertEqual(hash(x), hash(x.parent()(x.quaternion_rep)))
                self.assertEqual(x, x.parent()(x.quaternion_rep))

    def test_matrix_groups(self):
        for N, grouptype in ((11, "PSL2"), (5, "SL2")):
            G = MatrixGroup(N, grouptype=grouptype)
            G.get_hecke_data(3)
            self.same_group(G, self.roundtrip(G), 3)

    def test_bianchi(self):
        x = polygen(QQ)
        K = NumberField(x**2 + 1, "i")
        G = BianchiMatrixGroup(K, K.ideal(2 + K.gen()), seed=1, timeout=600)
        H = self.roundtrip(G)
        self.same_group(G, H)

    def check_big(self, S, ell):
        S.get_coset_ti(S.get_BT_reps()[1])
        Up = S.get_Up_reps()
        S.small_group().get_hecke_data(ell)
        T = self.roundtrip(S)
        self.assertEqual(T.wp(), S.wp())
        self.assertEqual(T.get_Up_reps(), Up)
        self.assertEqual(T.get_BT_reps(), S.get_BT_reps())
        for name in ("Gn", "Gpn"):
            self.same_group(getattr(S, name), getattr(T, name))
        self.assertEqual(raw(T.small_group().get_hecke_data(ell)), raw(S.small_group().get_hecke_data(ell)))
        x = S.Gn.gen(0).quaternion_rep
        self.assertEqual(T.get_coset_ti(x), S.get_coset_ti(x))
        self.assertEqual(T.embed(x, 20), S.embed(x, 20))

    def test_big_matrix(self):
        for p, N in BIG:
            S = make_big_arith_group(p, 1, N, seed=3)
            self.check_big(S, 13)

    def test_big_after_wp_search(self):
        S = BigArithGroup.from_orders(5, 1, 11, seed=2)
        S._iter_candidates = (x for x in ())  # the state the search leaves (a generator)
        T = self.roundtrip(S)
        self.assertIsNone(T._iter_candidates)
        self.assertIsNotNone(S._iter_candidates)

    @NEEDS_STORE
    def test_big_stored(self):
        S = BigArithGroup.from_parts(*Store([STORE]).load_parts(5, 6, 1))
        S.Gn.get_archimedean_embedding(53)
        self.check_big(S, 11)
        T = self.roundtrip(S)
        q = S.Gn.gen(0).quaternion_rep
        self.assertEqual(S.Gn.get_archimedean_embedding(53)(q), T.Gn.get_archimedean_embedding(53)(q))


class TestOutfile(unittest.TestCase):
    def read(self, f):
        with tempfile.NamedTemporaryFile(delete=False) as t:
            path = t.name
        try:
            G = f(path)
            with open(path) as h:
                return G, h.read().splitlines()
        finally:
            os.remove(path)

    def test_matrix_header(self):
        for p, N in ((7, 5), (5, 7), (3, 7), (2, 5)):
            G, lines = self.read(lambda path: build_new(p, N, outfile=path))
            H, olines = self.read(lambda path: build_old(p, N, outfile=path))
            for prefix in ("# B = M_2(F)", "# R with basis", "# R(p) with basis"):
                a = [l for l in lines if l.startswith(prefix)]
                b = [l for l in olines if l.startswith(prefix)]
                self.assertEqual(a, b, (p, prefix))
                self.assertEqual(len(a), 1, (p, prefix))
            self.assertEqual(G.wp(), H.wp())
            self.assertEqual(G.get_BT_reps()[0], 1)
            self.assertEqual(len(G.get_BT_reps()), p + 1)
            for name in ("Gn", "Gpn"):
                self.assertEqual(
                    [g.quaternion_rep for g in getattr(G, name).gens()],
                    [g.quaternion_rep for g in getattr(H, name).gens()],
                )
            make_big_arith_group(p, 1, N, seed=3, outfile="/dev/null")

    def test_quaternion_header(self):
        G, lines = self.read(lambda path: make_big_arith_group(5, 6, 1, outfile=path, seed=3))
        found = {}
        for name, H in (("R", G.Gn), ("R(p)", G.Gpn)):
            columns = [vector(QQ, b.coefficient_tuple()) for b in H._get_O_basis()]
            found[name] = [l for l in lines if l.startswith("# %s with basis " % name)]
            self.assertEqual(found[name], ["# %s with basis %s" % (name, columns)])
        # the Eichler order of level p is not the maximal order
        self.assertNotEqual(found["R"][0].split("basis ")[1], found["R(p)"][0].split("basis ")[1])


if __name__ == "__main__":
    unittest.main()
