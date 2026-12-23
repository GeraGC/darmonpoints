"""FuchsianGroup layout A (stored groups) against the old ``ArithGroup_rationalquaternion`` rebuilt from the same
data: ``from_data``, the splitting at infinity, the fundamental domain and its tests, ``find_fundom_rep``
(``reduce_to_fundom``) and ``mat_list``, on the 11 stored groups. The word problem has its own file.
"""
import itertools
import math
import os
import unittest
from collections import Counter

import sage.all  # noqa: F401
from sage.all import ComplexField, Infinity, QQ, RealField, ZZ, matrix, set_random_seed

from darmonpoints.core.errors import DomainReductionError, PrecisionError, StoredGroupMismatch
from darmonpoints.groups import store
from darmonpoints.groups.fuchsian import FuchsianGroup
from darmonpoints.groups.words import multiply_out

from ._h2 import count, dump_counts, new_fuchsian, outcome, random_group_quaternion, rng, seed_of, timed, with_timeout
from ._helpers import type_tree

NPTS = int(os.environ.get("FA_NPTS", 2000))


def tearDownModule():
    dump_counts("test_fuchsian_a")


class TestFromData(unittest.TestCase):
    def test_attributes_equal_old_restore(self):
        n = 0
        for label, data, old, new in new_fuchsian():
            for attr in ("abtuple", "discriminant", "level", "_grouptype", "Ugens", "Uside", "F_unit_offset", "ngquats", "gquats",
                         "findex", "fdargs", "minus_one_long", "translate", "translate_inv", "_prec_inf", "_II_inf", "_JJ_inf",
                         "_KK_inf", "_11_inf", "rimg", "pi", "embgquats", "_fundamental_domain", "_stored_O_basis", "_stored_Omax_basis"):
                o, nw = getattr(old, attr), getattr(new, attr)
                self.assertEqual(o, nw, (label, attr))
                self.assertEqual(type_tree(o), type_tree(nw), (label, attr))
                n += 1
            self.assertEqual(old._relation_words, new.get_relation_words())
            self.assertEqual(old.B, new.B)
            self.assertIs(old.B, new.B)  # Sage's unique algebra
            self.assertEqual(old.O, new.O)
            self.assertEqual(new.layout, "A")
            self.assertEqual(new.F, QQ)
            # reals at the stored precision, bit for bit
            for a, b in zip(old.fdargs, new.fdargs):
                self.assertEqual((a.prec(), a.sign_mantissa_exponent()), (b.prec(), b.sign_mantissa_exponent()))
            for a, b in zip(old._fundamental_domain, new._fundamental_domain):
                self.assertEqual((a.prec(), a.real().sign_mantissa_exponent(), a.imag().sign_mantissa_exponent()),
                                 (b.prec(), b.real().sign_mantissa_exponent(), b.imag().sign_mantissa_exponent()))
            for a, b in zip(old.embgquats[1:], new.embgquats[1:]):
                self.assertEqual(a, b)
                self.assertEqual(a.base_ring(), b.base_ring())
            self.assertEqual(new.word_prec, 800)
        count("from_data_attributes", n)

    def test_dictionary_roundtrip(self):
        # the object's attributes, encoded with the store's encoders, are the stored dictionary field by field
        for label, data, old, new in new_fuchsian():
            a, b = new.B.invariants()
            enc = store
            got = {
                "abtuple": [enc.encode_rational(a), enc.encode_rational(b)],
                "discriminant": int(new.discriminant),
                "level": int(new.level),
                "grouptype": new._grouptype,
                "O_basis": [enc.encode_quaternion(o) for o in new._get_O_basis()],
                "Omax_basis": [enc.encode_quaternion(o) for o in new._stored_Omax_basis],
                "order_discriminant": int(new.order_discriminant().gen()),
                "Ugens": [enc.encode_quaternion(g) for g in new.Ugens],
                "Uside": [enc.encode_quaternion(g) for g in new.Uside],
                "F_unit_offset": int(new.F_unit_offset),
                "ngquats": int(new.ngquats),
                "gquats": [enc.encode_quaternion(g) for g in new.gquats[1:]],
                "findex": [int(i) for i in new.findex],
                "fdargs": [enc.encode_real(x) for x in new.fdargs],
                "fundamental_domain": [enc.encode_complex(z) for z in new._fundamental_domain],
                "minus_one_long": enc.encode_word(new.minus_one_long),
                "translate": [enc.encode_word(w) for w in new.translate[1:]],
                "relation_words": [enc.encode_word(w) for w in new._relation_words],
            }
            _, II, JJ, KK = new._splitting_at_infinity(new._prec_inf)
            got["splitting_at_infinity"] = {"prec": int(new._prec_inf), "I": enc.encode_real_matrix(II), "J": enc.encode_real_matrix(JJ), "K": enc.encode_real_matrix(KK)}
            for k, v in got.items():
                self.assertEqual(v, data[k], (label, k))
            count("from_data_fields", len(got))

    def test_codec_copies_equal_store_decoders(self):
        from darmonpoints.groups.fuchsian import _codec

        for label, data, old, new in new_fuchsian()[:3]:
            self.assertEqual(_codec.decode_rational(data["abtuple"][0]), store.decode_rational(data["abtuple"][0]))
            for v in data["fdargs"]:
                a, b = _codec.decode_real(v), store.decode_real(v)
                self.assertEqual((a, a.prec()), (b, b.prec()))
            for v in data["fundamental_domain"]:
                self.assertEqual(_codec.decode_complex(v), store.decode_complex(v))
            self.assertEqual(_codec.decode_real_matrix(data["splitting_at_infinity"]["I"], 1000), store.decode_real_matrix(data["splitting_at_infinity"]["I"], 1000))
        with self.assertRaises(StoredGroupMismatch):
            _codec.decode_quaternion(new.B, ["1", "2"])

    def test_validate_arithgroup_holds_on_the_new_object(self):
        for label, data, old, new in new_fuchsian():
            self.assertTrue(store.validate_arithgroup(new))
            self.assertTrue(store.validate_arithgroup(new, expected_order_basis=[x for x in new._get_O_basis()]))

    def test_corrupted_data_is_refused_like_old(self):
        import copy

        label, data, old, new = new_fuchsian()[7]  # EO_6_1: 9 fdargs, 5 sides
        cases = {}
        d = copy.deepcopy(data); d["fdargs"] = list(reversed(d["fdargs"])); cases["fdargs not increasing"] = d
        d = copy.deepcopy(data); d["translate"][0] = [1]; cases["translate wrong"] = d
        d = copy.deepcopy(data); d["relation_words"][0] = [1]; cases["relation wrong"] = d
        d = copy.deepcopy(data); d["findex"][0] = 0; cases["findex zero"] = d
        d = copy.deepcopy(data); d["Ugens"][0] = ["1", "1", "0", "0"]; cases["generator not norm 1"] = d
        d = copy.deepcopy(data); d["ngquats"] = d["ngquats"] + 1; cases["ngquats"] = d
        d = copy.deepcopy(data); d["kind"] = "other"; cases["kind"] = d
        for name, dd in cases.items():
            o = outcome(store.import_arithgroup, dd)
            nw = outcome(FuchsianGroup.from_data, dd)
            self.assertEqual(o[0], "err", name)
            self.assertEqual(nw[0], "err", name)
            self.assertIs(nw[1], StoredGroupMismatch if name != "ngquats" else nw[1], name)
            if name != "ngquats":
                self.assertIs(o[1], nw[1], name)
            # without validation the object builds (as the old import with validate=False), except for the kind
            if name not in ("kind", "ngquats"):
                FuchsianGroup.from_data(dd, validate=False)
            count("corrupted_refused")

    def test_schema_1_style_data_without_checks_builds(self):
        # schema 1 (and the files without the recorded checks / provenance) carry the same group fields
        for label, data, old, new in new_fuchsian()[:4]:
            d = {k: v for k, v in data.items() if k not in ("checks", "provenance", "header")}
            d["schema_version"] = 1
            G = FuchsianGroup.from_data(d)
            self.assertEqual(G.Ugens, new.Ugens)
            self.assertEqual(G.get_relation_words(), new.get_relation_words())
            self.assertIsNot(G.domain, new.domain)
            self.assertIsNot(G._cache, new._cache)

    def test_precision_parameter_is_recorded(self):
        label, data, old, new = new_fuchsian()[0]
        G = FuchsianGroup.from_data(data, validate=False, word_prec=300)
        self.assertEqual(G.word_prec, 300)
        self.assertEqual(new.word_prec, 800)


class TestSplittingAtInfinity(unittest.TestCase):
    def test_stored_matrices_at_every_precision_up_to_1000(self):
        n = 0
        for label, data, old, new in new_fuchsian():
            for prec in (53, 100, 800, 1000):
                so, sn = old._splitting_at_infinity(prec), new._splitting_at_infinity(prec)
                self.assertEqual(len(so), 4)
                for a, b in zip(so, sn):
                    self.assertEqual(a, b)
                    self.assertEqual(a.base_ring().precision(), b.base_ring().precision())
                    self.assertEqual(b.base_ring().precision(), 1000)  # the STORED precision, also for prec = 53 and 800
                    n += 1
            for prec in (1001, 1200):
                o = outcome(old._splitting_at_infinity, prec)
                nw = outcome(new._splitting_at_infinity, prec)
                self.assertEqual(o[0], "err")  # old: asks Magma (forbidden here)
                self.assertIs(nw[1], PrecisionError)
                self.assertEqual(new._prec_inf, 1000)  # a failed request does not change the group
                with self.assertRaises(PrecisionError):
                    new.get_archimedean_embedding(prec)
                n += 1
        count("splitting_checks", n)

    def test_archimedean_embedding_values(self):
        n = 0
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("arch" + label))
            for prec in (53, 800, 1000):
                eo, en = old.get_archimedean_embedding(prec), new.get_archimedean_embedding(prec)
                self.assertIs(new.get_archimedean_embedding(prec), en)
                for _ in range(15):
                    q = random_group_quaternion(new, r, 8) * r.choice([1, QQ(1) / 3])
                    a, b = eo(q), en(q)
                    self.assertEqual(a, b)
                    self.assertEqual(type_tree(a.base_ring().precision()), type_tree(b.base_ring().precision()))
                    n += 1
        count("arch_embedding", n)


def random_points(r, prec, n, near=None):
    """Points of the upper half plane: real part in [-2, 2], imaginary part log-uniform in [1e-3, 1e3]."""
    CC = ComplexField(prec)
    out = []
    for _ in range(n):
        out.append(CC(r.uniform(-2, 2), 10 ** r.uniform(-3, 3)))
    return out


def boundary_points(G, prec, r, per_side=6):
    """Points on the sides of the domain (and at the vertices, and moved off by 1e-4 / 1e-7 / 1e-12)."""
    from darmonpoints.groups.hyperbolic import geodesic_circle

    CC = ComplexField(prec)
    pts = []
    for v1, v2 in G.fundamental_domain_data():
        pts += [CC(v1), CC(v2)]
        c, r2 = geodesic_circle(v1, v2, False)
        if r2 is Infinity:
            for t in range(per_side):
                s = r.random()
                pts.append(CC(v1.real(), v1.imag() * (1 - s) + v2.imag() * s))
            continue
        rad = r2.sqrt()
        a1, a2 = (v1 - c).arg(), (v2 - c).arg()
        for _ in range(per_side):
            th = RealField(prec)(a1 + (a2 - a1) * r.random())
            pts.append(CC(c + rad * th.cos(), rad * th.sin()))
    out = list(pts)
    for z in pts:
        for eps in (10**-4, 10**-7, 10**-12):
            out.append(z + CC(eps * r.choice([-1, 1]), eps * r.choice([-1, 1])))
    return [z for z in out if z.imag() > 0]


class TestDomain(unittest.TestCase):
    def test_domain_data_equal_old(self):
        for label, data, old, new in new_fuchsian():
            self.assertEqual(old.fundamental_domain(), new.fundamental_domain())
            self.assertEqual(old.fundamental_domain_data(), new.fundamental_domain_data())
            self.assertIs(new.fundamental_domain_data(), new.fundamental_domain_data())
            io, inn = old.fundamental_domain_interior_data(), new.fundamental_domain_interior_data()
            self.assertEqual(list(io.keys()), list(inn.keys()))
            for k in io:
                self.assertEqual(io[k], inn[k], label)
                self.assertEqual(type_tree(list(io[k])), type_tree(list(inn[k])))
            # defect (g): no centre is stored, the interior point is the 53-bit 0.9 i, for every stored group
            self.assertIsNone(new.domain.centre)
            self.assertIsNone(getattr(old, "_fundom_center", None))
            count("domain_data_groups")

    def test_membership_tests(self):
        n = 0
        tally = Counter()
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("dom" + label))
            for prec in (53, 100):
                pts = random_points(r, prec, NPTS // 2) + boundary_points(new, prec, r) + [new.find_fundom_rep(z)[0] for z in random_points(r, prec, 40)]
                for z in pts:
                    for name in ("is_in_fundom", "is_in_fundom_interior", "is_in_fundom_exterior", "is_in_fundom_boundary"):
                        tols = (None,) if name == "is_in_fundom" else (None, 10**-3, 10**-8, 0)
                        for tol in tols:
                            args = (z,) if tol is None else (z, tol)
                            if name == "is_in_fundom" or tol is None:
                                a, b = getattr(old, name)(z), getattr(new, name)(z)
                            else:
                                a, b = getattr(old, name)(z, tol), getattr(new, name)(z, tol)
                            self.assertIs(a, b, (label, name, tol, z))
                            tally[(name, a)] += 1
                            n += 1
        count("domain_tests", n)
        for name in ("is_in_fundom", "is_in_fundom_interior", "is_in_fundom_exterior", "is_in_fundom_boundary"):
            self.assertGreater(tally[(name, True)], 20, name)
            self.assertGreater(tally[(name, False)], 20, name)
        print("domain tests: %d calls; tally %s" % (n, dict(tally)))


class TestFindFundomRep(unittest.TestCase):
    def test_reduction_equal_old(self):
        n = 0
        nerr = Counter()
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("ffr" + label))
            for prec, npts in ((53, 200), (100, 200), (800, 30)):
                pts = random_points(r, prec, npts) + [z for z in boundary_points(new, prec, r, 2)][: npts // 2]
                for z in pts:
                    for alt in (False, True):
                        o = outcome(old.find_fundom_rep, z, return_alternative=alt)
                        nw = outcome(new.find_fundom_rep, z, return_alternative=alt)
                        self.assertEqual(o[0], nw[0], (label, prec, alt, z, o, nw))
                        if o[0] == "ok":
                            self.assertEqual(o[1], nw[1], (label, prec, alt, z))
                            self.assertEqual(type_tree(o[1]), type_tree(nw[1]))
                            self.assertEqual(multiply_out([], [], 1), 1)
                        else:
                            if o[1] is AssertionError:  # the old bare assert: a DomainReductionError (an AssertionError)
                                self.assertIs(nw[1], DomainReductionError)
                            else:
                                self.assertIs(o[1], nw[1])
                            nerr[o[1].__name__] += 1
                        n += 1
        count("find_fundom_rep", n)
        print("find_fundom_rep: %d calls; errors %s" % (n, dict(nerr)))

    def test_result_is_a_translate_in_the_domain(self):
        # independent check (not old vs new): g * t0 = z0 (to the working precision), t0 in the domain, g in the group
        n = 0
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("ffr2" + label))
            for prec in (53, 100):
                emb = new.get_archimedean_embedding(prec)
                for z in random_points(r, prec, 60):
                    t0, g = new.find_fundom_rep(z)
                    self.assertTrue(new.is_in_fundom(t0) or new.is_in_fundom_boundary(t0))
                    from darmonpoints.groups.fuchsian import act_flt

                    w = act_flt(emb(g), t0)
                    self.assertLess(abs(w - z) / abs(z), 2.0 ** (-prec + 20))
                    self.assertEqual(g.reduced_norm(), 1)
                    self.assertTrue(new._is_in_order(g))
                    n += 1
        count("ffr_independent", n)

    def test_max_iters_and_domain_errors(self):
        n = 0
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("ffr3" + label))
            for z in random_points(r, 53, 25):
                for mi in (1, 2, 3, 5, 100):
                    o = outcome(old.find_fundom_rep, z, max_iters=mi)
                    nw = outcome(new.find_fundom_rep, z, max_iters=mi)
                    self.assertEqual(o[0], nw[0], (label, z, mi))
                    if o[0] == "err":
                        if o[1] is AssertionError:
                            self.assertIs(nw[1], DomainReductionError)
                        else:
                            self.assertIs(o[1], nw[1])
                        if o[1] is RuntimeError:
                            count("ffr_max_iters_error")
                    else:
                        self.assertEqual(o[1], nw[1])
                    n += 1
            CC = ComplexField(53)
            for z in (CC(0.3, -1), CC(0, -1e-9), CC(1, -5)):
                o, nw = outcome(old.find_fundom_rep, z), outcome(new.find_fundom_rep, z)
                self.assertEqual((o[0], o[1]), (nw[0], nw[1]))
                self.assertIs(nw[1], ValueError)
                n += 1
        count("ffr_errors", n)

    def test_precision_above_stored_raises_precision_error(self):
        label, data, old, new = new_fuchsian()[0]
        z = ComplexField(1200)(0.3, 1.1)
        with self.assertRaises(PrecisionError):
            new.find_fundom_rep(z)
        self.assertEqual(outcome(old.find_fundom_rep, z)[0], "err")


class TestMatList(unittest.TestCase):
    def test_mat_list_equal_old(self):
        n = 0
        tally = Counter()
        CC = ComplexField(100)
        x0 = CC(0.8312, 1.3621)
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("ml" + label))
            starts = [x0, CC(0.1, 1.0), CC(-1.3, 0.5), CC(0.4, 3.0)]
            for it in range(48):
                x1 = starts[it % len(starts)] if it < 40 else CC(r.uniform(-1.5, 1.5), r.uniform(0.2, 4))
                gamma = random_group_quaternion(new, r, r.randint(1, 12))
                from darmonpoints.groups.element import GroupElement

                x2 = GroupElement(new, quaternion_rep=gamma).act(x1)
                for check in (True, False):
                    if not check:  # check_fundom=False assumes x1 is in the domain (else old and new never return)
                        x1, x2 = new.find_fundom_rep(x1)[0], None
                        x2 = GroupElement(new, quaternion_rep=gamma).act(x1)
                    seed = r.randrange(10**6)
                    set_random_seed(seed)
                    o = with_timeout(10, old.mat_list, x1, x2, check)
                    set_random_seed(seed)
                    tr = {}
                    nw = with_timeout(10, new.mat_list, x1, x2, check, _trace=tr)
                    self.assertEqual(o[0], nw[0], (label, it, check, o, nw))
                    if o[0] == "timeout":  # a geodesic the old loop never finishes: the new one does not either
                        count("mat_list_both_time_out")
                        continue
                    if o[0] == "ok":
                        self.assertEqual(o[1], nw[1], (label, it, check))
                        self.assertEqual(type_tree([q.parent() for q in o[1]]), type_tree([q.parent() for q in nw[1]]))
                        self.assertTrue(all(q.parent() is new.B for q in nw[1]))
                        self.assertEqual(len(o[1]), len(nw[1]))
                    else:
                        if o[1] is AssertionError:
                            self.assertIs(nw[1], DomainReductionError)
                            tally["assertion"] += 1
                        else:
                            self.assertIs(o[1], nw[1])
                    for k, v in tr.items():
                        tally[k] += v
                    n += 1
        count("mat_list", n)
        for k, v in tally.items():
            count("mat_list_branch_" + k, v)
        print("mat_list: %d calls; branches %s" % (n, dict(tally)))
        self.assertGreater(tally["fundom_rep"], 10)
        self.assertGreater(tally["single"], 10)

    def test_mat_list_through_vertices(self):
        # geodesics from a point of the domain through a vertex and beyond: the _point_past_vertex branch
        n = 0
        vertex_hits = 0
        several = 0
        distinct = 0
        CC = ComplexField(100)
        from darmonpoints.groups.hyperbolic import geodesic_circle

        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("mlv" + label))
            for v in new.fundamental_domain():
                v = CC(v)
                for _ in range(8):
                    # x1: a point of the domain near v, on some geodesic through v
                    x1 = v + CC(r.uniform(-1, 1), r.uniform(-1, 1)) * 10**-2 * v.imag() ** 2
                    if x1.imag() <= 0 or not new.is_in_fundom(x1):
                        continue
                    c, r2 = geodesic_circle(x1, v, False)
                    if r2 is Infinity:
                        x2 = v + (v - x1)
                    else:
                        rad = r2.sqrt()
                        a1, a0 = (x1 - c).arg(), (v - c).arg()
                        th = RealField(100)(a0 + (a0 - a1) * r.uniform(0.5, 3))
                        x2 = CC(c + rad * th.cos(), rad * th.sin())
                    if x2.imag() <= 0:
                        continue
                    x2 = x2 + CC(r.choice([0, 0, 10**-9, -(10**-9), 10**-6, -(10**-6), 10**-3, -(10**-3)]), 0)  # near, not on, the vertex
                    if x2.imag() <= 0:
                        continue
                    seed = r.randrange(10**6)
                    set_random_seed(seed)
                    o = with_timeout(20, old.mat_list, x1, x2, False)
                    set_random_seed(seed)
                    tr = {}
                    nw = with_timeout(20, new.mat_list, x1, x2, False, _trace=tr)
                    self.assertEqual(o[0], nw[0], (label, v, o, nw))
                    if o[0] == "timeout":
                        count("mat_list_vertex_both_time_out")
                        continue
                    if o[0] == "ok":
                        self.assertEqual(o[1], nw[1])
                    else:
                        self.assertTrue(issubclass(nw[1], o[1]))
                    if tr.get("several", 0) and o[0] == "ok":
                        # is the random choice observable? (forcing the index 0 and 1 of the candidates)
                        import darmonpoints.groups.fuchsian as fmod

                        outs = []
                        for forced in (0, 1):
                            class _Z:
                                def __init__(self, k):
                                    self.k = k

                                def random_element(self, n):
                                    return min(self.k, n - 1)

                                def __getattr__(self, name):
                                    return getattr(ZZ, name)

                                def __call__(self, *a, **kw):
                                    return ZZ(*a, **kw)

                            saved = fmod.ZZ
                            fmod.ZZ = _Z(forced)
                            try:
                                outs.append(with_timeout(10, new.mat_list, x1, x2, False))
                            finally:
                                fmod.ZZ = saved
                        count("mat_list_choice_observable" if outs[0] != outs[1] else "mat_list_choice_not_observable")
                    vertex_hits += tr.get("vertex", 0)
                    several += tr.get("several", 0)
                    distinct += tr.get("several_distinct", 0)
                    n += 1
        count("mat_list_vertex_inputs", n)
        count("mat_list_vertex_hits", vertex_hits)
        count("mat_list_several_candidates", several)
        count("mat_list_several_distinct_candidates", distinct)
        print("mat_list through vertices: %d inputs, %d vertex crossings, %d several-candidate steps (%d with distinct candidates)" % (n, vertex_hits, several, distinct))
        self.assertGreater(vertex_hits, 20)

    def test_assertion_errors_are_typed_subclasses(self):
        # the two old asserts: a geodesic whose side cannot be crossed (synthetic: a domain of the wrong group)
        label, data, old, new = new_fuchsian()[7]
        CC = ComplexField(100)
        other = new_fuchsian()[0][3]
        old2 = old
        # x1 in the domain, x2 outside, but with the vertex list of another group: no candidate and no vertex
        import copy

        n2 = copy.copy(new)
        n2._domain = other.domain
        x1, x2 = CC(0.0, 1.0), CC(0.4, 1e-3)
        with self.assertRaisesRegex(DomainReductionError, "^No side pairing moves the geodesic past the side$") as cm:
            n2.mat_list(x1, x2, False)
        self.assertIs(type(cm.exception), DomainReductionError)

        # the other old assert: no side is crossed and no vertex lies on the geodesic (synthetic: a domain without sides)
        class _NoSides:
            def is_in(self, z):
                return False

            def data(self):
                return []

        n3 = copy.copy(new)
        n3._domain, n3._fundamental_domain = _NoSides(), []
        with self.assertRaisesRegex(DomainReductionError, "^No intersection candidates!!$") as cm:
            n3.mat_list(x1, x2, False)
        self.assertIs(type(cm.exception), DomainReductionError)


if __name__ == "__main__":
    unittest.main()
