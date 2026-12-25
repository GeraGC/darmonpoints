"""WP 2c part i: the tree-facing methods (``edge_from_quaternion``, coverings, ``construct_edge_reps``) and the amalgam
(``reduce_in_amalgam``, ``get_coset_ti``) of ``BigArithGroup`` on the 7 stored levels against the OLD object, with the
properties that define them (independent of the old object) and the exceptions of the old code.
"""
import sys
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ

from darmonpoints.sgroups._local import is_in_gamma0loc
from darmonpoints.sgroups.amalgam import PREC
from darmonpoints.sgroups.bt_tree import Edge

from ._helpers import PRIMES, SARITH_LEVELS, count, dump_counts, isolated, label, new_group, old_group, random_quaternions, rng, seed_of

NINPUT = 300
RECURSION_MARGIN = 14  # frames above the test: the reduction of a 60-letter product needs a deeper recursion than that


def tearDownModule():
    dump_counts("test_amalgam")


def pairs(edges):
    return [(bool(rev), gamma) for rev, gamma in edges]


def key(m):
    return tuple(int(x) for x in m.list())


def base_letters(G):
    gens = [g.quaternion_rep for g in G.Gn.gens()]
    base = gens + G.get_BT_reps() + G.get_BT_reps_twisted()[1:] + [G.do_tilde(g) for g in gens]
    return base + [g**-1 for g in base]


def products(G, r, n, maxlen=12):
    """Seeded products, length up to ``maxlen``, of the letters of the S-arithmetic group (the amalgam of Gn and its
    conjugate by wp): Gn generators, their conjugates by wp (``do_tilde``), the BT representatives and the twisted ones, and
    inverses. A product of Gn elements alone has a word of length at most one (Gn = union of the cosets of Gpn)."""
    letters = base_letters(G)
    out = []
    while len(out) < n:
        q = G.Gn.B.one()
        for _ in range(r.randint(1, maxlen)):
            q = q * r.choice(letters)
        out.append(q)
    return out


@isolated
class TestTreeMethods(unittest.TestCase):
    def test_edge_from_quaternion_equals_old(self):
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            r = rng(seed_of("efq" + label(level)))
            qs = random_quaternions(G, r, NINPUT) + products(G, r, 100)
            for q in qs:
                e_new, e_old = G.edge_from_quaternion(q), old.edge_from_quaternion(q)
                self.assertEqual(e_new, e_old, (level, q))
                self.assertEqual(type(e_new), type(e_old))
                self.assertTrue(e_new.is_immutable())
                count("edge_from_quaternion.%d" % level[0])
            # the p + 1 BT representatives give p + 1 different edges (the reps are in different cosets)
            edges = [G.edge_from_quaternion(g) for g in G.get_BT_reps()]
            self.assertEqual(len(set(edges)), level[0] + 1)

    def test_coverings_equal_old(self):
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            for depth in range(0, 4 if level[0] == 3 else 3):
                for name in ("get_covering", "get_Zp_covering"):
                    a, b = pairs(getattr(G, name)(depth)), pairs(getattr(old, name)(depth))
                    self.assertEqual(a, b, (level, name, depth))
                    self.assertTrue(all(isinstance(e, Edge) for e in getattr(G, name)(depth)))
                    count("covering.%s" % name, len(a))
                self.assertEqual(G.get_edges_upto(depth), old.get_edges_upto(depth), (level, depth))
                er_new, er_old = G.construct_edge_reps(depth), old.construct_edge_reps(depth)
                self.assertEqual({key(k): v for k, v in er_new.items()}, {key(k): v for k, v in er_old.items()}, (level, depth))
                self.assertEqual(er_new, er_old)
                self.assertTrue(all(k.is_immutable() for k in er_new))
                # the edges are pairwise different: the dictionary keeps every element (no collision at depth 2)
                self.assertEqual(len(er_new), len(G.get_edges_upto(depth)), (level, depth))
                count("covering.depths")

    def test_covering_sizes_and_subdivide_parity(self):
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            p = level[0]
            self.assertEqual(len(G.get_covering(1)), p + 1)
            self.assertEqual(len(G.get_covering(2)), (p + 1) * p)
            self.assertEqual(len(G.get_Zp_covering(1)), p)
            edges = [Edge(False, o) for o in G.get_BT_reps_twisted()]
            for parity in (0, 1):
                for depth in (0, 1, 2):
                    self.assertEqual(pairs(G.subdivide(edges, parity, depth)), pairs(old.subdivide([type(old.get_covering(1)[0])(False, o) for o in G.get_BT_reps_twisted()], parity, depth)))
                    count("subdivide.cases")
            self.assertEqual(G.subdivide(edges, 1, -1), [])
            self.assertEqual(G.subdivide([], 1, 3), [])
            self.assertEqual(G.get_covering(0), [])

    def test_edges_of_the_covering_are_the_edges_below_the_origin_edge(self):
        # independent: the p + 1 edges of get_covering(1) are the p + 1 distinct edges of the tree adjacent to one vertex
        for level in SARITH_LEVELS:
            G = new_group(level)
            es = [G.edge_from_quaternion(gamma) for rev, gamma in G.get_covering(1)]
            self.assertEqual(len(set(es)), level[0] + 1)
            origins = {G.BT.origin(e) for e in es}
            targets = {G.BT.target(e) for e in es}
            self.assertEqual(len(origins) + len(targets), 2 + level[0])  # a star: one end shared (p+1 distinct on the other)
            count("covering.star")

    def test_edges_leaving_entering(self):
        for level in SARITH_LEVELS[:3]:
            old, G = old_group(level), new_group(level)
            g = G.get_BT_reps()[1] * G.wp()
            self.assertEqual(G.edges_leaving_even_vertex(g), old.edges_leaving_even_vertex(g))
            self.assertEqual(G.edges_entering_odd_vertex(g), old.edges_entering_odd_vertex(g))


@isolated
class TestReduceInAmalgam(unittest.TestCase):
    def test_reduce_equals_old_word_and_element(self):
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            r = rng(seed_of("red" + label(level)))
            xs = products(G, r, NINPUT)
            for x in xs:
                a_n, wd_n = G.reduce_in_amalgam(x, return_word=True)
                a_o, wd_o = old.reduce_in_amalgam(x, return_word=True)
                self.assertEqual(a_n, a_o, (level, x))
                self.assertEqual(wd_n, wd_o, (level, x))
                self.assertEqual(type(wd_n), type(wd_o))
                self.assertIs(type(a_n), type(a_o))
                self.assertEqual([type(t) for t in wd_n], [type(t) for t in wd_o])
                self.assertEqual([[type(i) for i in t] for t in wd_n], [[type(i) for i in t] for t in wd_o])
                fast_n, fast_o = _outcome(lambda: G.reduce_in_amalgam(x)), _outcome(lambda: old.reduce_in_amalgam(x))
                self.assertEqual(fast_n, fast_o, (level, x))  # same value, or the same exception (see test_fast_path_defect)
                count("reduce.fast_path_%s" % fast_n[0])
                # the defining properties (independent of the old object)
                self.assertTrue(G.is_in_Gpn_order(a_n))
                self.assertTrue(is_in_gamma0loc(G.embed(a_n, 10)))
                reps = [G.get_BT_reps(), G.get_BT_reps_twisted()]
                y = a_n
                for i, j in wd_n:
                    y = y * reps[j][i]
                self.assertEqual(y, x)
                self.assertEqual(G.reduce_in_amalgam(x, return_word=True, check=True), (a_n, wd_n))
                count("reduce.%d" % level[0])
                count("reduce.word_letters", len(wd_n))

    def test_boundary_inputs(self):
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            B = G.Gn.B
            for x in [B(1), B(-1), G.Gpn.gen(0).quaternion_rep, G.Gpn.gen(0).quaternion_rep ** -1] + G.get_BT_reps() + [g**-1 for g in G.get_BT_reps()]:
                self.assertEqual(G.reduce_in_amalgam(x, return_word=True), old.reduce_in_amalgam(x, return_word=True), (level, x))
                self.assertEqual(G.reduce_in_amalgam(x), old.reduce_in_amalgam(x))
                count("reduce.boundary")
            self.assertEqual(G.reduce_in_amalgam(B(1), return_word=True), (B(1), []))

    def test_get_coset_ti_equals_old_and_is_a_decomposition(self):
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            r = rng(seed_of("ti" + label(level)))
            reps = G.get_BT_reps()
            gpn = [g.quaternion_rep for g in G.Gpn.gens()]
            gpn += [g**-1 for g in gpn]
            seen = set()
            for _ in range(100):
                a = G.Gn.B.one()
                for _ in range(r.randint(0, 5)):
                    a = a * r.choice(gpn)
                x = a * r.choice(reps)
                tn, to = G.get_coset_ti(x), old.get_coset_ti(x)
                self.assertEqual(tn, to, (level, x))
                self.assertEqual(tn[0] * reps[tn[1]], x)
                self.assertTrue(G.is_in_Gpn_order(tn[0]))
                seen.add(tn[1])
                count("coset_ti.%d" % level[0])
            self.assertEqual(seen, set(range(level[0] + 1)), level)  # every coset occurs

    def test_coset_reps_and_amalgam_reps(self):
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            self.assertEqual(G.coset_reps(), old.coset_reps())
            self.assertEqual(G.get_amalgam_reps(), old.get_amalgam_reps())

    def test_old_exceptions_ported(self):
        level = SARITH_LEVELS[0]
        old, G = old_group(level), new_group(level)
        x = products(G, rng(seed_of("exc")), 1, 12)[0]
        # old defect: check=True without return_word reads the word before assignment
        with self.assertRaises(UnboundLocalError):
            old.reduce_in_amalgam(x, return_word=False, check=True)
        with self.assertRaises(UnboundLocalError):
            G.reduce_in_amalgam(x, return_word=False, check=True)
        # RecursionError of the fast path becomes RuntimeError("Error in reduce_in_amalgam: ..."); the word path lets it through.
        # An element with a long word (>= 6 letters) that the fast path reduces when the limit is the default:
        letters = base_letters(G)
        r = rng(seed_of("deep"))
        long_x = None
        for _ in range(400):
            cand = G.Gn.B.one()
            for _ in range(r.randint(20, 40)):
                cand = cand * r.choice(letters)
            a, wd = G.reduce_in_amalgam(cand, return_word=True)
            if len(wd) >= 6 and _outcome(lambda: G.reduce_in_amalgam(cand))[0] == "ok" and _outcome(lambda: old.reduce_in_amalgam(cand))[0] == "ok":
                long_x = cand
                break
        self.assertIsNotNone(long_x)
        limit = sys.getrecursionlimit()
        outs = {}
        try:
            depth = len(__import__("inspect").stack())
            for margin in range(8, 200, 4):
                sys.setrecursionlimit(depth + margin)
                outs[margin] = (
                    _outcome(lambda: G.reduce_in_amalgam(long_x)), _outcome(lambda: old.reduce_in_amalgam(long_x)),
                    _outcome(lambda: G.reduce_in_amalgam(long_x, return_word=True)), _outcome(lambda: old.reduce_in_amalgam(long_x, return_word=True)),
                )
        finally:
            sys.setrecursionlimit(limit)
        for margin, (out_n, out_o, out_nw, out_ow) in outs.items():
            self.assertEqual(out_n, out_o, margin)
            self.assertEqual(out_nw[:2], out_ow[:2], margin)
            if out_n[0] == "err":
                self.assertEqual(out_n[1], RuntimeError, margin)
                self.assertTrue(out_n[2].startswith("Error in reduce_in_amalgam: "))
                self.assertEqual(out_nw[:2], ("err", RecursionError), margin)  # the word path lets it through
        errs = [m for m, o in outs.items() if o[0][0] == "err"]
        self.assertTrue(errs and any(o[0][0] == "ok" for o in outs.values()), "the limits do not straddle the depth needed")
        self.assertEqual(errs, sorted(errs)[: len(errs)])  # monotone: errors at the small limits only
        self.assertEqual(max(errs), max(m for m in outs if outs[m][0][0] == "err"))
        self.assertTrue(all(outs[m][0][0] == "ok" for m in outs if m > max(errs)))
        # and without the low limit the same element reduces, new = old
        self.assertEqual(G.reduce_in_amalgam(long_x, return_word=True), old.reduce_in_amalgam(long_x, return_word=True))
        count("reduce.exceptions", 6)

    def test_fast_path_defect_is_ported(self):
        # old defect: ``_reduce_fast`` unpacks a 3-tuple from ``next(..., (False, None))``: when no twisted representative
        # improves the second step it raises ValueError. Old and new raise on exactly the same inputs; this pins that
        # both do, on at least one seeded input of the S-arithmetic group
        found = 0
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            r = rng(seed_of("fastdefect" + label(level)))
            for x in products(G, r, 400, 16):
                fn, fo = _outcome(lambda: G.reduce_in_amalgam(x)), _outcome(lambda: old.reduce_in_amalgam(x))
                self.assertEqual(fn, fo, (level, x))
                if fn[0] == "err":
                    self.assertIn(fn[1], (ValueError, RuntimeError))  # RuntimeError: the old loop runs away (RecursionError)
                    self.assertEqual(G.reduce_in_amalgam(x, return_word=True), old.reduce_in_amalgam(x, return_word=True))  # the word path works
                    found += fn[1] is ValueError
                    count("reduce.fast_path_%s" % fn[1].__name__)
                count("reduce.fast_vs_old")
        self.assertGreater(found, 0)  # a ValueError was seen (the pinned defect)
        count("reduce.fast_path_value_errors", found)

    def test_precision_of_the_local_reduction_is_ten(self):
        # the old code hardcodes 10: the reduction of an element whose local image needs more than a few digits
        self.assertEqual(PREC, 10)


def _outcome(f):
    try:
        return ("ok", f(), "")
    except Exception as e:  # noqa: BLE001
        return ("err", type(e), str(e)[:80])


if __name__ == "__main__":
    unittest.main()
