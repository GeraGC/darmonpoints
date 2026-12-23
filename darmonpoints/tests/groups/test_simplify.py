"""groups.relations.simplify_presentation: method="gap" equals the old kleinian.simplify_presentation; method="tietze"
is certified on every input by replaying the log of elementary moves with an independent free reduction (a complete
proof that the output presents the same group, with the stated maps), plus the necessary condition of equal abelian
invariants. GAP is used only as the oracle of "gap" and as a cross-check on finite groups."""
import copy
import random
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, matrix

from darmonpoints import kleinian
from darmonpoints.groups import relations as R

from ._helpers import built_groups, count, dump_counts, outcome, rng, stored_fuchsian


def tearDownModule():
    dump_counts("test_simplify")


class ReplayError(AssertionError):
    pass


def fr(w):
    """Free reduction, written independently of relations._reduce (an index scan, not a stack)."""
    w = list(w)
    i = 0
    while i < len(w) - 1:
        if w[i] == -w[i + 1]:
            del w[i : i + 2]
            i = max(i - 1, 0)
        else:
            i += 1
    return w


def inv(w):
    return [-a for a in w[::-1]]


def subst(w, x, s):
    out = []
    for a in w:
        if abs(a) == x:
            out += s if a > 0 else inv(s)
        else:
            out.append(a)
    return fr(out)


def need(cond, msg):
    if not cond:
        raise ReplayError(msg)


def replay(ngens, rels, log):
    """Replay the log with its own free reduction; return (new_rels, images, preimages) it proves."""
    R_ = [fr([int(a) for a in r]) for r in rels]
    alive = set(range(1, ngens + 1))
    subs = []
    renumbered = None
    for mv in log:
        need(renumbered is None, "move after renumber")
        kind = mv[0]
        if kind == "replace":
            _, i, eps, c, others, result = mv
            need(eps in (1, -1) and 0 <= i < len(R_), "replace: bad eps or index")
            need(all(abs(a) in alive for a in c), "replace: conjugator uses a dead generator")
            term = fr(c + (R_[i] if eps == 1 else inv(R_[i])) + inv(c))
            seen = set()
            for j, delta, cj in others:
                need(j != i and 0 <= j < len(R_) and delta in (1, -1) and j not in seen, "replace: bad other relator")
                seen.add(j)
                need(all(abs(a) in alive for a in cj), "replace: conjugator uses a dead generator")
                term = fr(term + fr(cj + (R_[j] if delta == 1 else inv(R_[j])) + inv(cj)))
            need(term == list(result), "replace: result is not the stated product")
            if term == []:
                del R_[i]
            else:
                R_[i] = term
        elif kind == "eliminate":
            _, i, x, e, u, v, s = mv
            need(0 <= i < len(R_) and x in alive and e in (1, -1), "eliminate: bad data")
            need(R_[i] == list(u) + [e * x] + list(v), "eliminate: R[i] is not u x^e v")
            need(all(abs(a) != x for a in list(u) + list(v)), "eliminate: x occurs twice")
            want = fr(inv(u) + inv(v)) if e == 1 else fr(list(v) + list(u))
            need(list(s) == want, "eliminate: wrong substitution word")
            del R_[i]
            R_ = [subst(q, x, list(s)) for q in R_]
            alive.discard(x)
            subs.append((x, list(s)))
        elif kind == "renumber":
            _, survivors = mv
            need(list(survivors) == sorted(alive), "renumber: not the survivors")
            renumbered = {g: k + 1 for k, g in enumerate(sorted(alive))}
        else:
            raise ReplayError("unknown move %r" % (mv,))
    need(renumbered is not None, "no renumber move")

    def lab(w):
        return [renumbered[abs(a)] * (1 if a > 0 else -1) for a in w]

    new_rels = [lab(q) for q in R_]
    images = []
    for g in range(1, ngens + 1):
        w = [g]
        for x, s in subs:  # chronological order
            w = subst(w, x, s)
        images.append(lab(w))
    preimages = [[g] for g in sorted(alive)]
    return new_rels, images, preimages


def check_output(tc, ngens, rels, method_out):
    new_rels, images, preimages, log = method_out
    # the result of the replay equals the output (value and type of entries)
    r2, i2, p2 = replay(ngens, rels, log)
    tc.assertEqual([[int(a) for a in r] for r in new_rels], r2)
    tc.assertEqual([[int(a) for a in w] for w in images], i2)
    tc.assertEqual([[int(a) for a in w] for w in preimages], p2)
    for w in list(new_rels) + list(images) + list(preimages):
        for a in w:
            tc.assertIs(type(a), type(ZZ(1)))
    # free-group sanity of the maps (necessary conditions only): the preimage of each new generator is one old letter
    tc.assertTrue(all(len(p) == 1 for p in preimages))
    # equal abelian invariants of old and new presentations (necessary condition)
    tc.assertEqual(abelian_invariants(ngens, rels), abelian_invariants(len(preimages), new_rels))
    # new relators are freely and cyclically reduced
    for r in new_rels:
        tc.assertEqual(fr(r), list(r))
        tc.assertTrue(len(r) >= 1)
    return len(log)


def abelian_invariants(n, rels):
    M = matrix(ZZ, len(rels), n, 0)
    for i, r in enumerate(rels):
        for a in r:
            M[i, abs(a) - 1] += 1 if a > 0 else -1
    divs = [d for d in M.elementary_divisors() if d != 0]
    return sorted([d for d in divs if d != 1]) + [0] * (n - len(divs))


def random_presentation(r):
    n = r.randint(0, 5)
    k = r.randint(0, 6)
    rels = []
    for _ in range(k):
        if n == 0:
            rels.append([])
            continue
        kind = r.randint(0, 6)
        L = r.randint(0, 8)
        w = [r.randint(1, n) * r.choice([1, -1]) for _ in range(L)]
        if kind == 0 and rels:
            w = list(r.choice(rels))  # repeated relator
        elif kind == 1 and rels:
            w = inv(list(r.choice(rels)))
        elif kind == 2 and rels:
            q = list(r.choice(rels))
            t = r.randint(0, max(0, len(q)))
            w = q[t:] + q[:t]  # rotation
        elif kind == 3:
            g = r.randint(1, n)
            w = [g] * r.randint(1, 5)  # torsion
        elif kind == 4:
            w = []  # empty relator
        elif kind == 5 and rels:
            q = list(r.choice(rels))
            c = [r.randint(1, n) * r.choice([1, -1]) for _ in range(r.randint(0, 3))]
            w = c + q + inv(c)  # conjugate
        rels.append(w)
    return n, rels


def curated():
    return [
        (0, []),
        (1, []),
        (1, [[1]]),  # trivial group
        (1, [[1, 1, 1, 1, 1, 1]]),
        (2, [[1, 1], [2, 2, 2], [1, 2, 1, 2]]),  # S3
        (2, [[1, 1], [2, 2], [1, 2, 1, 2]]),  # Klein four
        (2, [[1], [2]]),
        (2, [[1, 2, -1, -2]]),  # Z^2
        (2, [[1, 2], [1, 2]]),  # repeated, Z
        (2, [[1, 2], [-2, -1]]),  # inverse repeated
        (3, [[1, 2, 3], [1, 2, 3]]),
        (3, [[1, 1], [2, 2], [3, 3], [1, 2, 1, 2, 1, 2], [2, 3, 2, 3, 2, 3], [1, 3, 1, 3]]),
        (2, [[1, 1, 1], [2, 2, 2], [1, 2, 1, 2, 1, 2]]),  # (3,3,3) triangle group (infinite)
        (2, [[1, 1, 1, 2, -1, -1, -1, -2]]),
        (2, [[1, 2, 1, -2, -1, 2]]),
        (3, [[1, 2], [2, 3], [3, 1]]),
        (2, [[1, 1, 2, 2, 2]]),
        (4, [[1, 2, -1, -2], [3, 4, -3, -4], [1, 3], [2, 4]]),
    ]


FINITE = [
    (1, [[1]]),
    (1, [[1, 1, 1, 1, 1, 1]]),
    (2, [[1, 1], [2, 2, 2], [1, 2, 1, 2]]),  # S3
    (2, [[1, 1], [2, 2], [1, 2, 1, 2]]),  # Klein four
    (2, [[1, 1, 1], [2, 2, 2], [1, 2, 1, 2]]),  # A4
    (2, [[1, 1], [2, 2, 2], [1, 2, 1, 2, 1, 2, 1, 2]]),  # S4
    (2, [[1, 1], [2, 2, 2], [1, 2, 1, 2, 1, 2, 1, 2, 1, 2]]),  # A5
    (2, [[1, 1, 1, 1], [1, 1, -2, -2], [-2, 1, 2, 1]]),  # Q8
    (2, [[1, 1, 1, 1, 1], [2, 2], [1, 2, 1, 2]]),  # D5
]


class TestTietze(unittest.TestCase):
    def test_curated_and_random(self):
        k = 0
        moves = 0
        inputs = curated()
        r = rng(77)
        while len(inputs) < 18 + 600:
            inputs.append(random_presentation(r))
        for n, rels in inputs:
            rels0 = copy.deepcopy(rels)
            out = R._tietze_simplify(n, rels)
            self.assertEqual(rels, rels0)  # the input is not modified
            moves += check_output(self, n, rels, out)
            # public function: same result, deterministic
            pub = R.simplify_presentation(n, rels)
            self.assertEqual(pub, tuple(out[:3]))
            self.assertEqual(R.simplify_presentation(n, rels, method="tietze"), pub)
            self.assertEqual(R._tietze_simplify(n, rels), out)
            k += 1
        self.assertGreaterEqual(k, 600)
        count("simplify_tietze_inputs", k)
        count("simplify_tietze_moves_replayed", moves)

    def test_stored_and_built_presentations(self):
        k = 0
        for label, G in [(l, G) for l, d, G in stored_fuchsian()] + built_groups():
            rels = [list(w) for w in G.get_relation_words()]
            n = len(G.gens())
            out = R._tietze_simplify(n, rels)
            check_output(self, n, rels, out)
            # fewer or equal generators and relators, not a bigger presentation
            self.assertLessEqual(len(out[2]), n)
            self.assertLessEqual(len(out[0]), len(rels))
            # the full relator sets as in the kleinian code: the old relators plus the words of the generators' orders
            count("simplify_tietze_stored_gens_removed", n - len(out[2]))
            k += 1
        self.assertGreaterEqual(k, 11 + 3)
        count("simplify_tietze_stored_presentations", k)

    def test_image_length_bound(self):
        # relators x_i = x_{i+1}^3: without a bound the images have (3^13 - 1)/2 or more letters
        n = 14
        chain = [[i, -(i + 1), -(i + 1), -(i + 1)] for i in range(1, n)]
        for bound, out in ((10**5, R._tietze_simplify(n, chain)), (50, R._tietze_simplify(n, chain, 50))):
            self.assertLessEqual(max(len(w) for w in out[1]), bound)
            self.assertLess(len(out[2]), n)  # it still eliminates
            check_output(self, n, chain, out)
        for bound in (50, 10**5):
            self.assertEqual(R.simplify_presentation(n, chain, max_image_length=bound), R._tietze_simplify(n, chain, bound)[:3])
        # the bound is also respected when earlier images grow by a later elimination (random presentations)
        r = rng(91)
        for _ in range(200):
            ng = r.randint(2, 7)
            rels = [[r.randint(1, ng) * r.choice([1, -1]) for _ in range(r.randint(1, 5))] for _ in range(r.randint(1, 6))]
            out = R._tietze_simplify(ng, rels, 4)
            self.assertLessEqual(max(len(w) for w in out[1]), 4, rels)
            check_output(self, ng, rels, out)
        count("tietze_image_bound", 202)

    def test_image_length_bound_new_image(self):
        # no earlier image involved: the image x = s of the eliminated generator itself is what the bound limits
        rels = [[1, 2, 3, 4, 5, 6]]
        out = R._tietze_simplify(6, rels, 4)
        self.assertEqual(out[0], rels)  # every elimination would give an image of 5 letters
        self.assertEqual(out[1], [[g] for g in range(1, 7)])
        check_output(self, 6, rels, out)
        out = R._tietze_simplify(6, rels, 5)
        self.assertEqual(max(len(w) for w in out[1]), 5)
        self.assertEqual(len(out[2]), 5)
        check_output(self, 6, rels, out)
        count("tietze_image_bound_new_image", 2)

    def test_image_length_bound_finite_quotients_p2_p3(self):
        # relators that hold for random generators of SL2(F_p): the output maps must hold there too
        for p in (2, 3):
            r = rng(1000 + p)
            one = (1, 0, 0, 1)

            def mul(a, b):
                return (
                    (a[0] * b[0] + a[1] * b[2]) % p,
                    (a[0] * b[1] + a[1] * b[3]) % p,
                    (a[2] * b[0] + a[3] * b[2]) % p,
                    (a[2] * b[1] + a[3] * b[3]) % p,
                )

            def inverse(a):
                return (a[3], -a[1] % p, -a[2] % p, a[0])

            def val(w, gens):
                x = one
                for a in w:
                    x = mul(x, gens[a - 1] if a > 0 else inverse(gens[-a - 1]))
                return x

            group = [(a, b, c, d) for a in range(p) for b in range(p) for c in range(p) for d in range(p) if (a * d - b * c) % p == 1]
            eliminated = 0
            for _ in range(150):
                ng = r.randint(2, 8)
                gens = [r.choice(group) for _ in range(ng)]
                letters = [s * (i + 1) for i in range(ng) for s in (1, -1)]
                r.shuffle(letters)
                words = {one: []}  # a shortest word for every element of the generated subgroup
                queue = [one]
                for x in queue:
                    for a in letters:
                        y = mul(x, val([a], gens))
                        if y not in words:
                            words[y] = words[x] + [a]
                            queue.append(y)
                rels = []
                for _ in range(r.randint(1, 8)):
                    w = [r.choice(letters) for _ in range(r.randint(1, 9))]
                    rels.append(w + words[inverse(val(w, gens))])
                for bound in (1, 2, 4, 10, 10**5):
                    out = R._tietze_simplify(ng, rels, bound)
                    new_rels, images, preimages = out[:3]
                    self.assertLessEqual(max(len(w) for w in images), bound)
                    new_gens = [val(w, gens) for w in preimages]
                    for w in new_rels:
                        self.assertEqual(val(w, new_gens), one, (p, ng, rels, bound))
                    for i in range(ng):
                        self.assertEqual(val(images[i], new_gens), gens[i], (p, ng, rels, bound))
                    check_output(self, ng, rels, out)
                    eliminated += ng - len(preimages)
                    count("tietze_finite_quotient_p%d" % p)
            self.assertGreater(eliminated, 500)

    def test_trivial_free_and_edge_cases(self):
        self.assertEqual(R.simplify_presentation(1, [[1]]), ([], [[]], []))
        self.assertEqual(R.simplify_presentation(0, []), ([], [], []))
        self.assertEqual(R.simplify_presentation(3, []), ([], [[1], [2], [3]], [[1], [2], [3]]))
        self.assertEqual(R.simplify_presentation(2, [[], [], [1, -1]]), ([], [[1], [2]], [[1], [2]]))
        # a repeated relator is removed once; its inverse too
        new, im, pre = R.simplify_presentation(2, [[1, 1], [1, 1], [-1, -1]])
        self.assertEqual(new, [[1, 1]])
        # relators of one letter kill a generator
        new, im, pre = R.simplify_presentation(3, [[2], [1, 3, 1, 3]])
        self.assertEqual(im[1], [])
        self.assertEqual(len(pre), 2)
        # input errors
        for bad in ([[0]], [[1, 5]], [[-3]]):
            with self.assertRaises(ValueError):
                R.simplify_presentation(2, bad)
        with self.assertRaises(ValueError):
            R.simplify_presentation(2, [[1]], method="nothing")
        # tuples and Sage integers as input
        self.assertEqual(R.simplify_presentation(2, ((ZZ(1), ZZ(1)), (2, 2, 2))), R.simplify_presentation(2, [[1, 1], [2, 2, 2]]))
        count("simplify_tietze_edge", 1)

    def test_replay_rejects_tampered_logs(self):
        # soundness of the checker: every kind of corruption of a log is rejected
        n, rels = 3, [[1, 2], [2, 3, -2, -3], [1, 1, 3, 3], [3, 3, 1, 1]]
        out = R._tietze_simplify(n, rels)
        log = out[3]
        replay(n, rels, log)  # the genuine log passes
        kinds = {m[0] for m in log}
        self.assertEqual(kinds, {"replace", "eliminate", "renumber"})
        tampered = 0

        def expect_reject(bad_log, what):
            nonlocal tampered
            with self.assertRaises(ReplayError, msg=what):
                replay(n, rels, bad_log)
            tampered += 1

        for idx, mv in enumerate(log):
            if mv[0] == "replace":
                _, i, eps, c, others, result = mv
                variants = [
                    ("wrong result", (mv[0], i, eps, c, others, list(result) + [1])),
                    ("bad index", (mv[0], i + 50, eps, c, others, result)),
                ]
                if result:  # a non-empty result: flipping the orientation or the conjugator changes the product
                    variants.append(("wrong orientation", (mv[0], i, -eps, c, others, result)))
                    if c:
                        variants.append(("wrong conjugator", (mv[0], i, eps, c[1:], others, result)))
                for what, repl in variants:
                    bad = list(log)
                    bad[idx] = repl
                    expect_reject(bad, what)
            elif mv[0] == "eliminate":
                _, i, x, e, u, v, s = mv
                for what, repl in (
                    ("wrong s", (mv[0], i, x, e, u, v, s + [1])),
                    ("wrong e", (mv[0], i, x, -e, u, v, s)),
                    ("wrong x", (mv[0], i, x % n + 1, e, u, v, s)),
                    ("wrong index", (mv[0], (i + 1) % max(1, len(rels)) + 40, x, e, u, v, s)),
                    ("u,v swapped", (mv[0], i, x, e, v, u, s) if (v != u) else (mv[0], i, x, e, u + [x], v, s)),
                ):
                    bad = list(log)
                    bad[idx] = repl
                    expect_reject(bad, what)
        bad = list(log)
        bad[-1] = ("renumber", [1, 2, 3])
        expect_reject(bad, "renumber wrong survivors")
        expect_reject(log[:-1], "no renumber")
        expect_reject([m for m in log if m[0] != "eliminate"], "missing elimination")
        # a log replayed on other input relators is rejected
        with self.assertRaises(ReplayError):
            replay(n, [[1, 2], [2, 3, -2, -3], [1, 1, 3, 3], [3, 3, 1, 2]], log)
        self.assertGreaterEqual(tampered, 6)
        count("simplify_replay_tamper_rejected", tampered)

    def test_finite_groups_gap_cross_check(self):
        # GAP word problems only on finite groups: the orders of the fp groups agree
        from sage.libs.gap.libgap import libgap

        def order(n, rels):
            Fr = libgap.FreeGroup(n)
            gens = Fr.GeneratorsOfGroup()
            ws = []
            for r in rels:
                w = Fr.One()
                for a in r:
                    w = w * (gens[abs(a) - 1] if a > 0 else gens[abs(a) - 1] ** -1)
                ws.append(w)
            return ZZ((Fr / ws).Size())

        k = 0
        for n, rels in FINITE:
            new, im, pre, log = R._tietze_simplify(n, rels)
            check_output(self, n, rels, (new, im, pre, log))
            self.assertEqual(order(n, rels), order(len(pre), new), (n, rels))
            k += 1
        count("simplify_tietze_finite_gap_cross_check", k)


class TestGap(unittest.TestCase):
    def test_gap_equals_old_on_stored_and_random(self):
        k = 0
        inputs = []
        for label, G in [(l, G) for l, d, G in stored_fuchsian()] + built_groups():
            inputs.append((len(G.gens()), [list(w) for w in G.get_relation_words()]))
        r = rng(5)
        inputs += [(n, rels) for n, rels in curated() if n > 0]
        while len(inputs) < 40 + 120:
            n, rels = random_presentation(r)
            if n > 0:
                inputs.append((n, rels))
        for n, rels in inputs:
            o = outcome(kleinian.simplify_presentation, n, rels)
            nw = outcome(R.simplify_presentation, n, rels, method="gap")
            self.assertEqual(o[0], nw[0], (n, rels))
            if o[0] == "ok":
                self.assertEqual(o[1], nw[1])
                self.assertEqual(repr(o[1]), repr(nw[1]))
            else:
                self.assertIs(o[1], nw[1])
            k += 1
        self.assertGreaterEqual(k, 150)
        count("simplify_gap_inputs", k)
        # n = 0 : GAP of the free group of rank 0 gives the trivial presentation too (same as old)
        self.assertEqual(outcome(kleinian.simplify_presentation, 0, [])[0], outcome(R.simplify_presentation, 0, [], method="gap")[0])


if __name__ == "__main__":
    unittest.main()
