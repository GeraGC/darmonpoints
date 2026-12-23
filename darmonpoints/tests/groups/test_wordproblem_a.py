"""The word problem of the stored groups ("layout A"): ``FuchsianGroup.get_word_rep`` against the old
``mixed_extension.get_word_rep_fast`` word for word on ALL 11 stored Fuchsian groups (the PLAN exit criterion of
WP 2a2), against the recorded ``checks.samples -> checks.words`` of each file, and against ``multiply_out``.

Inputs per group (``WP_N`` random elements, default 5000): the 20 recorded samples; products of 1..40 random generators
and inverses; >= 50 products with words of length >= 200; the identity, -1, every generator and inverse, every side
pairing (both signs), the conjugates of the ``translate`` elements; norm-1 elements of the order found by the box search
of ``qalg.search`` (not products of generators); inputs whose first image angle ``az0`` is within 1e-3 of an entry of
``fdargs`` (natural), and synthetic copies of the group whose ``fdargs`` entry is moved to within 1e-6, 1e-9, 0 of
``az0``, to the float32 value of ``az0`` and to the middle of the double and the float32 value (these are the inputs
where the C ``float`` of the old code changes the word). Branch counts come from the ``_trace`` hook.
"""
import copy
import os
import unittest
from collections import Counter

import sage.all  # noqa: F401
from sage.all import RealField, ZZ

from darmonpoints.core.errors import NotInOrderError
from darmonpoints.groups.fuchsian._worda import word_rep_angular
from darmonpoints.groups.words import multiply_out
from darmonpoints.mixed_extension import get_word_rep_fast

from ._h2 import az0_pair, count, dump_counts, new_fuchsian, norm_one_elements, random_group_quaternion, ref_word_rep, rng, seed_of, timed
from ._helpers import type_tree

N = int(os.environ.get("WP_N", 5000))
TRACE = {}


def tearDownModule():
    dump_counts("test_wordproblem_a")


LONG_LIMITED = {}  # groups whose terminating inputs cannot reach words of length 200 (filled from the measurement)


def compare(tc, label, old, new, q, kind, trace=None, max_steps=20000):
    """New word == old word. The old function does not return when its VERY RARE loop reaches ``ii + ji == 0`` (defect
    5a): the new function reports that through ``rare_skip`` in its trace; then the old function is NOT called (it
    would hang) and the new word is checked by ``multiply_out`` and by the Python reference port instead."""
    tr = {}
    wn = new.get_word_rep(q, _trace=tr, _max_steps=max_steps)  # a guard: a hang is a failure, not a stuck job
    if trace is not None:
        for k, v in tr.items():
            trace[k] = trace.get(k, 0) + v
    m = multiply_out(wn, new.Ugens, new.B.one())
    tc.assertIn(m, (q, -q), (label, kind))
    if tr.get("rare_skip", 0):
        count("wp_old_would_hang_" + kind)
        tc.assertEqual(wn, ref_word_rep(new, q), (label, kind, "reference port, old would hang"))
        return wn
    wo = get_word_rep_fast(old, q)
    tc.assertEqual(wo, wn, (label, kind, q))
    tc.assertEqual(type_tree(wo), type_tree(wn))
    count("wp_" + kind)
    return wn


def run_group(tc, label, data, old, new):
    from darmonpoints.groups.fuchsian._codec import decode_quaternion

    r = rng(seed_of("wp" + label))
    trace = TRACE.setdefault(label, {})
    # (a) the recorded samples (independent oracle, recorded 2026-11-12 / 2026-12-22)
    chk = data["checks"]
    for s, w in zip(chk["samples"], chk["words"]):
        q = decode_quaternion(new.B, s)
        tc.assertEqual(new.get_word_rep(q, _max_steps=20000), [int(i) for i in w], (label, "recorded"))
        count("wp_recorded")
    tc.assertEqual(len(chk["samples"]), 20)
    # (b) random products
    for _ in range(N):
        compare(tc, label, old, new, random_group_quaternion(new, r, 40), "random", trace)
    long_words = 0
    longest = 0
    beyond = 0
    for _ in range(2500):
        U = new.Ugens
        q = new.B.one()
        # products until the entries have 240..410 bits. Beyond about 2^400 the 800-bit working precision is exhausted
        # and the angular algorithm does not return, old and new (old defect (g)): such inputs are detected with the
        # step guard of the new function and skipped (the old function is never called on them: it would hang).
        target = r.randint(240, 410)
        while max(c.numerator().nbits() for c in q.coefficient_tuple()) < target and max(c.denominator().nbits() for c in q.coefficient_tuple()) < target:
            i = r.randrange(len(U))
            q = q * (U[i] if r.random() < 0.5 else U[i] ** -1)
        try:
            w = compare(tc, label, old, new, q, "long", trace, max_steps=1500)
        except RuntimeError:
            beyond += 1
            continue
        longest = max(longest, len(w))
        long_words += len(w) >= 200
        if long_words >= 60:
            break
    count("wp_long_beyond_working_precision", beyond)
    count("wp_long_words_ge_200", long_words)
    count("wp_longest_word_" + label, longest)
    print("%s: %d words of length >= 200 (longest %d); %d long products beyond the working precision" % (label, long_words, longest, beyond))
    tc.assertGreaterEqual(long_words, 50 if label not in LONG_LIMITED else 0, label)
    if label in LONG_LIMITED:
        tc.assertGreater(longest, 100, label)
    # identity, -1, generators, side pairings, translates and their conjugates
    one = new.B.one()
    tc.assertEqual(new.get_word_rep(one), [])
    tc.assertEqual(new.get_word_rep(-one), [])
    tc.assertEqual(get_word_rep_fast(old, -one), [])
    tc.assertEqual(get_word_rep_fast(old, one), [])
    special = [one, -one]
    for g in new.Ugens:
        special += [g, g**-1, -g]
    for g in new.gquats[1:]:
        special += [g, -g, g**-1]
    for i in range(1, len(new.translate)):
        t = multiply_out(new.translate[i], new.Ugens, one)
        special += [t] + [u**-1 * t * u for u in new.Ugens]
    for q in special:
        compare(tc, label, old, new, q, "special", trace)
    # (c) norm-1 elements of the order not obtained from the generators
    nb = norm_one_elements(new, 4, 250)
    tc.assertGreaterEqual(len(nb), 200, label)
    for q in nb:
        compare(tc, label, old, new, q, "box_search", trace)
    # (d) boundary: natural inputs within 1e-3 of an fdargs entry, then synthetic copies
    natural = []
    for _ in range(max(N, 20000)):
        q = random_group_quaternion(new, r, 40)
        d, f = az0_pair(new, q)
        dist, k = min((abs(d - float(x)), j) for j, x in enumerate(new.fdargs))
        if dist < 1e-3:
            natural.append((q, d, f, k, dist))
    count("wp_natural_boundary", len(natural))
    for q, d, f, k, dist in natural[:200]:
        compare(tc, label, old, new, q, "boundary_natural", trace)
        for cls, t in boundary_values(d, f):
            fd = list(new.fdargs)
            RRp = fd[0].parent()
            t = RRp(t)
            lo = fd[k - 1] if k > 0 else None
            hi = fd[k + 1] if k + 1 < len(fd) else None
            if (lo is not None and not t > lo) or (hi is not None and not t < hi):
                continue
            fd[k] = t
            old2, new2 = copy.copy(old), copy.copy(new)
            old2.fdargs = fd
            new2.fdargs = fd
            sensitive = (d < float(t)) != (f < float(t)) or (d > float(t)) != (f > float(t))
            tr2 = {}
            wn = new2.get_word_rep(q, _trace=tr2, _max_steps=20000)
            for k2, v2 in tr2.items():
                trace[k2] = trace.get(k2, 0) + v2
            if tr2.get("rare_skip", 0):
                count("wp_old_would_hang_boundary")
                continue
            wo = get_word_rep_fast(old2, q)
            tc.assertEqual(wo, wn, (label, "boundary_synthetic", cls, d, f, float(t)))
            tc.assertIn(multiply_out(wn, new.Ugens, new.B.one()), (q, -q))
            count("wp_boundary_" + cls)
            if sensitive:
                count("wp_boundary_float32_sensitive")
                # the Python reference with float32 agrees with old; the double version does not (on some inputs)
                tc.assertEqual(ref_word_rep(new2, q, f32=True), wo, (label, cls))
                if ref_word_rep(new2, q, f32=False) != wo:
                    count("wp_boundary_double_differs")
    for key, v in trace.items():
        count("wp_trace_%s" % key, v)
    return trace


def boundary_values(d, f):
    out = [("exact_double", d), ("plus_1e-6", d + 1e-6), ("minus_1e-6", d - 1e-6), ("plus_1e-9", d + 1e-9), ("minus_1e-9", d - 1e-9)]
    if d != f:
        out += [("exact_float32", f), ("between", (d + f) / 2)]
    return out


class TestWordProblemA(unittest.TestCase):
    pass


def _make(label):
    def test(self):
        for lab, data, old, new in new_fuchsian():
            if lab == label:
                with timed("wp_" + label):
                    tr = run_group(self, lab, data, old, new)
                print("%s: branches %s" % (label, dict(tr)))
                return
        self.fail("no such group")

    return test


for _label in ["EO_10_1", "EO_10_21", "EO_10_3", "EO_10_7", "EO_14_15", "EO_14_3", "EO_14_5", "EO_6_1", "EO_6_35", "EO_6_5", "EO_6_7"]:
    setattr(TestWordProblemA, "test_" + _label, _make(_label))


class TestLastEntryEquality(unittest.TestCase):
    def test_az0_equal_to_the_last_entry_of_fdargs(self):
        """``az0 > fdargs[-1]`` against ``>=``: synthetic copies whose last entry is exactly the float32 value of ``az0`` of
        an input whose ``az0`` lies within 2e-3 of the true last entry (so that the data stay consistent and the
        algorithm stops). Natural inputs near the last entry are rare in some groups (the sector there is hit
        seldom): the total over the 11 groups must be at least 20."""
        total = 0
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("last" + label))
            eq_done = 0
            for _ in range(150000):
                q = random_group_quaternion(new, r, 40)
                d, f = az0_pair(new, q)
                if not abs(d - float(new.fdargs[-1])) < 2e-3:
                    continue
                fd = list(new.fdargs)
                fd[-1] = fd[0].parent()(f)
                if not fd[-1] > fd[-2]:
                    continue
                old2, new2 = copy.copy(old), copy.copy(new)
                old2.fdargs = fd
                new2.fdargs = fd
                tr2 = {}
                try:
                    wn = new2.get_word_rep(q, _trace=tr2, _max_steps=3000)
                except RuntimeError:
                    count("wp_boundary_last_entry_nonterminating")
                    continue
                if tr2.get("rare_skip", 0):
                    continue
                wo = get_word_rep_fast(old2, q)
                self.assertEqual(wo, wn, (label, "last entry equal to az0 (float32)"))
                self.assertEqual(ref_word_rep(new2, q, fdargs=fd), wn)
                count("wp_boundary_last_entry_equality")
                eq_done += 1
                if eq_done >= 12:
                    break
            total += eq_done
            print("%s: %d last-entry equality inputs" % (label, eq_done))
        self.assertGreaterEqual(total, 20)


class TestWordProblemErrors(unittest.TestCase):
    def test_not_in_order_or_not_norm_one_raises_typed_error(self):
        n = 0
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("err" + label))
            g = random_group_quaternion(new, r, 5)
            for bad in (g / 2, g * 2, g / 7, new.B([QQ_(1, 2), 0, 0, 0]), new.B(2), new.B(0) + new.gen(0).quaternion_rep * 3):
                with self.assertRaises(NotInOrderError, msg=(label, bad)):
                    new.get_word_rep(bad, _max_steps=3000)  # (a hang would be a RuntimeError: a failure)
                n += 1
            # norm 1 but NOT in the order: a conjugate of a group element by a quaternion that does not normalize the order
            c = new.B.gen(0) + 1
            for bad in (c * g * c**-1, c**-1 * g * c, c * new.gen(0).quaternion_rep * c**-1):
                if new._is_in_order(bad):
                    continue
                self.assertEqual(bad.reduced_norm(), 1)
                with self.assertRaises(NotInOrderError, msg=(label, bad)):
                    new.get_word_rep(bad, _max_steps=3000)  # (a hang would be a RuntimeError: a failure)
                count("wp_norm_one_not_in_order")
                n += 1
            # in the order, norm != 1: the first two basis elements of the order, and a norm 4 element 2*g
            for bad in (new._get_O_basis()[1] if new._get_O_basis()[1].reduced_norm() != 1 else new._get_O_basis()[1] * 3, g + g):
                self.assertTrue(new._is_in_order(bad))
                with self.assertRaises(NotInOrderError):
                    new.get_word_rep(bad, _max_steps=3000)
                n += 1
            self.assertEqual(new.get_word_rep(g, P="ignored"), new.get_word_rep(g))  # P is accepted and ignored, as old
        count("wp_errors", n)
        from ._helpers import COUNTS

        self.assertGreater(COUNTS.get("wp_norm_one_not_in_order", 0), 5)  # the order check is tested on its own

    def test_reference_port_equals_pyx_and_old(self):
        # the Python reference (float32 emulation) equals the compiled function and the old code on random inputs
        n = 0
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("ref" + label))
            for _ in range(60):
                q = random_group_quaternion(new, r, 30)
                w = get_word_rep_fast(old, q)
                self.assertEqual(w, ref_word_rep(new, q), label)
                self.assertEqual(w, new.get_word_rep(q))
                n += 1
        count("wp_reference_port", n)


def QQ_(a, b):
    from sage.all import QQ

    return QQ(a) / b


class TestBranchesSynthetic(unittest.TestCase):
    """The VERY RARE branch (stale z0, advancing loop) and the exit tests, on synthetic parents: a stored group with
    a random ``findex``; the inputs are kept only where the new function stops (``_max_steps``)."""

    def test_very_rare_branch(self):
        import random

        found = 0
        differs = 0
        old_checked = 0
        skipped_hang = 0
        for label, data, old, new in new_fuchsian():
            r = random.Random(seed_of("vr" + label))
            n = int(new.ngquats)
            tries = 0
            if old_checked >= 6 and differs >= 2 and skipped_hang >= 2:
                break
            while tries < 700 and found < 60:
                tries += 1
                pr = r.choice([0.1, 0.3, 0.6])
                fi = [r.choice([j for j in range(-n, n + 1) if j != 0]) if r.random() < pr else j0 for j0 in new.findex]
                q = random_group_quaternion(new, r, r.randint(1, 8))
                old2, new2 = copy.copy(old), copy.copy(new)
                old2.findex = fi
                new2.findex = fi
                tr = {}
                try:
                    wn = new2.get_word_rep(q, _trace=tr, _max_steps=40)
                except RuntimeError:
                    continue
                if tr.get("very_rare", 0) == 0:
                    continue
                found += 1
                count("vr_found")
                if tr.get("rare_skip", 0) > 0:
                    # the old loop does not advance at ii + ji == 0 and would not return: new only (defect 5a)
                    skipped_hang += 1
                    count("vr_old_would_hang")
                    continue
                # the reference port first (it terminates by construction): a wrong new word must fail here and not make the
                # old oracle loop (the old function does not return where the new trace is wrong about rare_skip)
                self.assertEqual(ref_word_rep(new2, q, findex=fi), wn, (label, fi, q))
                wo = get_word_rep_fast(old2, q)
                self.assertEqual(wo, wn, (label, fi, q))
                old_checked += 1
                count("vr_old_equal")
                try:
                    wr = ref_word_rep(new2, q, findex=fi, recompute_z0=True)
                except RuntimeError:
                    wr = None
                if wr != wn:
                    differs += 1
                    count("vr_stale_z0_differs")
        print("VERY RARE: %d inputs reached it; %d equal to old, %d skipped (old would hang), stale-z0 differs on %d" % (found, old_checked, skipped_hang, differs))
        self.assertGreaterEqual(old_checked, 3)
        self.assertGreater(differs, 0)  # a synthetic input whose answer depends on the stale z0
        self.assertGreater(skipped_hang, 0)  # and one where the old loop does not terminate (new does)


if __name__ == "__main__":
    unittest.main()
