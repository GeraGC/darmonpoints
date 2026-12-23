"""groups.words against util.py / schottky.py: exact equality (value, type, exception class) on seeded inputs."""
import itertools
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, matrix

from darmonpoints import schottky, util
from darmonpoints.groups import words as W

from ._helpers import count, dump_counts, outcome, same_outcome, rng, type_tree

N = 10000  # minimum number of inputs per function


def tearDownModule():
    dump_counts("test_words")


def rand_tietze(r, maxlen=40, ngens=4, zeros=False, sage_ints=False):
    n = r.choice([0, 1, 2, 3, 5, 10, maxlen, r.randint(0, maxlen)])
    w = []
    for _ in range(n):
        g = r.randint(1, ngens)
        if zeros and r.random() < 0.05:
            g = 0
        s = r.choice([1, -1])
        w.append(ZZ(g * s) if sage_ints and r.random() < 0.5 else g * s)
    return w


def cancelling(r, ngens=3):
    """A word that freely reduces to the empty word (random nested cancellation), possibly long."""
    w = []
    for _ in range(r.randint(0, 120)):
        g = r.randint(1, ngens) * r.choice([1, -1])
        pos = r.randint(0, len(w))
        w[pos:pos] = [g, -g]
    return w


def rand_syll(r, maxlen=30, ngens=3, ext=6):
    return [(r.randint(0, ngens - 1), r.randint(-ext, ext)) for _ in range(r.choice([0, 1, 2, maxlen, r.randint(0, maxlen)]))]


def words_pool(seed):
    r = rng(seed)
    pool = [[], [1], [-1], [1, -1], [-1, 1], [1, 1, -1, -1], [2, 1, -1, -2]]
    pool += [rand_tietze(r) for _ in range(N)]
    pool += [rand_tietze(r, zeros=True) for _ in range(1000)]
    pool += [rand_tietze(r, maxlen=30, sage_ints=True) for _ in range(1000)]
    pool += [cancelling(r) for _ in range(2000)]
    pool += [rand_tietze(r, maxlen=400, ngens=2) for _ in range(300)]  # length >= 200 frequently
    pool += [rand_tietze(r, maxlen=250, ngens=1) for _ in range(100)]
    return pool


class TestWords(unittest.TestCase):
    def test_reduce_word_tietze(self):
        k = 0
        for w in words_pool(1):
            same_outcome(self, outcome(util.reduce_word_tietze, w), outcome(W.reduce_word_tietze, w), str(w))
            k += 1
        # the input is not modified, a new list is returned
        w = [1, 2, -2, -1]
        w0 = list(w)
        self.assertEqual(W.reduce_word_tietze(w), [])
        self.assertEqual(w, w0)
        self.assertEqual(W.reduce_word_tietze((1, -1, 2)), [2])
        self.assertGreaterEqual(max(len(x) for x in words_pool(1)), 200)
        self.assertGreater(k, N)
        count("reduce_word_tietze", k)

    def test_reduce_word_tietze_cancels_fully(self):
        r = rng(11)
        for _ in range(500):
            w = cancelling(r)
            self.assertEqual(W.reduce_word_tietze(w), [])
        count("reduce_word_tietze_cancel", 500)

    def test_reduce_word_syllables(self):
        r = rng(2)
        pool = [[], [(0, 0)], [(0, 1), (0, -1)], [(0, 1), (1, 0), (0, -1)], [(1, 2), (0, 0), (1, -2), (0, 3)]]
        pool += [rand_syll(r) for _ in range(N)]
        pool += [rand_syll(r, maxlen=300, ngens=2, ext=2) for _ in range(400)]
        pool += [[(g, ZZ(a)) for g, a in rand_syll(r)] for _ in range(500)]
        for w in pool:
            same_outcome(self, outcome(util.reduce_word, w), outcome(W.reduce_word, w), str(w))
        self.assertGreater(len(pool), N)
        # syllables are tuples in the result
        for s in W.reduce_word([[0, 1], [0, 1]]):
            self.assertIs(type(s), tuple)
        count("reduce_word", len(pool))

    def test_syllables_roundtrip_and_conversion(self):
        k = 0
        for w in words_pool(3):
            same_outcome(self, outcome(util.tietze_to_syllables, w), outcome(W.tietze_to_syllables, w), str(w))
            wr = W.reduce_word_tietze(w)
            if all(x != 0 for x in wr):
                self.assertEqual(W.syllables_to_tietze(W.tietze_to_syllables(wr)), wr)
            k += 1
        count("tietze_to_syllables", k)
        r = rng(4)
        pool = [rand_syll(r) for _ in range(N)] + [[], [(0, 0)], [(2, -3), (0, 2)]]
        pool += [[(ZZ(g), ZZ(a)) for g, a in rand_syll(r)] for _ in range(300)]
        for s in pool:
            same_outcome(self, outcome(util.syllables_to_tietze, s), outcome(W.syllables_to_tietze, s), str(s))
        count("syllables_to_tietze", len(pool))

    def test_get_weight_vector(self):
        r = rng(5)
        k = 0
        for w in words_pool(5):
            for ng in (None, 0, 1, 2, 4, 7):
                same_outcome(self, outcome(util.get_weight_vector, w, ng), outcome(W.get_weight_vector, w, ng), str((w, ng)))
                k += 1
        # positional and keyword forms, and the default
        w = [1, -2, 3, 3]
        self.assertEqual(W.get_weight_vector(w), [1, -1, 2])
        self.assertEqual(W.get_weight_vector(w, ngens=5), [1, -1, 2, 0, 0])
        self.assertEqual(W.get_weight_vector(w, 2), [1, -1])  # ngens smaller than the largest generator: truncated
        # the empty word: error without ngens (old: ValueError from max), all zero with it
        self.assertEqual(outcome(util.get_weight_vector, [])[1], ValueError)
        self.assertEqual(outcome(W.get_weight_vector, [])[1], ValueError)
        self.assertEqual(W.get_weight_vector([], 3), [0, 0, 0])
        self.assertGreater(k, N)
        count("get_weight_vector", k)

    def test_multiply_out(self):
        r = rng(6)
        # free-ish matrices over ZZ: values are compared exactly; z default and given
        gens = [matrix(ZZ, 2, [1, 2, 0, 1]), matrix(ZZ, 2, [1, 0, 3, 1]), matrix(ZZ, 2, [2, 1, 1, 1])]
        k = 0
        for _ in range(N):
            w = rand_tietze(r, maxlen=15, ngens=3)
            z = r.choice([1, matrix(ZZ, 2, [0, 1, -1, 0]), ZZ(7)])
            same_outcome(self, outcome(util.multiply_out, w, gens, z), outcome(W.multiply_out, w, gens, z), str(w))
            same_outcome(self, outcome(util.multiply_out, w, gens), outcome(W.multiply_out, w, gens), str(w))
            k += 1
        # out of range generator: same exception class
        for w in ([4], [-4], [0], [1, 5]):
            same_outcome(self, outcome(util.multiply_out, w, gens), outcome(W.multiply_out, w, gens), str(w))
        # a long word
        w = [1, 2, -3] * 100
        self.assertEqual(util.multiply_out(w, gens), W.multiply_out(w, gens))
        count("multiply_out", k + 5)

    def test_translate_into_twosided_list(self):
        r = rng(7)
        for _ in range(N):
            V = ([r.randint(-9, 9) for _ in range(r.randint(0, 6))], [r.randint(-9, 9) for _ in range(r.randint(0, 6))])
            same_outcome(self, outcome(util.translate_into_twosided_list, V), outcome(W.translate_into_twosided_list, V))
        count("translate_into_twosided_list", N)

    def test_enumerate_words_infinite(self):
        r = rng(8)
        k = 0
        for _ in range(60):
            letters = [r.randint(-5, 5) for _ in range(r.randint(1, 4))]
            n0 = [r.randint(0, len(letters) - 1) for _ in range(r.randint(0, 3))]
            old = list(itertools.islice(util.enumerate_words(letters, list(n0)), N))
            new = list(itertools.islice(W.enumerate_words(letters, list(n0)), N))
            self.assertEqual(old, new)
            self.assertEqual(len(new), N)
            k += len(new)
        # first 10 000 items, default arguments
        for v in (["a"], ["a", "b"], [1, -1, 2]):
            self.assertEqual(list(itertools.islice(util.enumerate_words(v), N)), list(itertools.islice(W.enumerate_words(v), N)))
            k += N
        count("enumerate_words_items", k)

    def test_enumerate_words_finite_exhaustion(self):
        # the one deviation: the old generator raises RuntimeError (StopIteration inside a generator), the new stops
        for v in (["a"], ["a", "b"], [1, 2, 3]):
            for ml in (0, 1, 2, 3):
                got_old = []
                gen = util.enumerate_words(v, max_length=ml)
                with self.assertRaises(RuntimeError):
                    for x in gen:
                        got_old.append(x)
                got_new = list(W.enumerate_words(v, max_length=ml))
                self.assertEqual(got_old, got_new, (v, ml))
                self.assertEqual(len(got_new), sum(len(v) ** j for j in range(ml + 1)))
                count("enumerate_words_exhaustion")
        # passed list n is modified as in the old code
        n1, n2 = [0], [0]
        next(iter(util.enumerate_words([1, 2], n1)))
        next(iter(W.enumerate_words([1, 2], n2)))
        self.assertEqual(n1, n2)
        # empty alphabet: same error class
        for f in (util.enumerate_words, W.enumerate_words):
            self.assertEqual(next(f([])), [])
        self.assertEqual(outcome(lambda: list(itertools.islice(util.enumerate_words([]), 3)))[1], IndexError)
        self.assertEqual(outcome(lambda: list(itertools.islice(W.enumerate_words([]), 3)))[1], IndexError)

    def test_cantor_diagonal(self):
        k = 0
        pairs = [(itertools.count, itertools.count), (lambda: iter("abc"), itertools.count), (itertools.count, lambda: iter("xy"))]
        for a, b in pairs[:1]:
            old = list(itertools.islice(util.cantor_diagonal(a(), b()), N))
            new = list(itertools.islice(W.cantor_diagonal(a(), b()), N))
            self.assertEqual(old, new)
            self.assertEqual(len(new), N)
            k += N
        # finite iterators: same items up to exhaustion, then RuntimeError (old) / clean stop (new)
        for n1 in range(0, 5):
            for n2 in range(0, 5):
                got_old = []
                gen = util.cantor_diagonal(iter(range(n1)), iter(range(10, 10 + n2)))
                with self.assertRaises(RuntimeError):
                    for x in gen:
                        got_old.append(x)
                got_new = list(W.cantor_diagonal(iter(range(n1)), iter(range(10, 10 + n2))))
                self.assertEqual(got_old, got_new, (n1, n2))
                k += 1
        # the pairs enumerated are the first diagonals of the product
        self.assertEqual(list(itertools.islice(W.cantor_diagonal(itertools.count(), itertools.count()), 3)), [(0, 0), (0, 1), (1, 0)])
        # a non-iterator argument is an error in both
        self.assertEqual(outcome(lambda: list(util.cantor_diagonal([1], [2])))[1], TypeError)
        self.assertEqual(outcome(lambda: list(W.cantor_diagonal([1], [2])))[1], TypeError)
        count("cantor_diagonal", k)

    def test_schottky(self):
        r = rng(9)
        k = 0
        for _ in range(N):
            m = r.randint(1, 5)
            w = tuple(r.randint(0, 2 * m - 1) for _ in range(r.choice([0, 1, 2, 10, r.randint(0, 60)])))
            same_outcome(self, outcome(schottky.reduce_word, w), outcome(W.reduce_word_paired, w), str(w))
            same_outcome(self, outcome(schottky.invert_word, w), outcome(W.invert_word_paired, w), str(w))
            wl = list(w)
            same_outcome(self, outcome(schottky.reduce_word, wl), outcome(W.reduce_word_paired, wl), str(w))
            k += 1
        # cancelling words
        for _ in range(500):
            m = r.randint(1, 4)
            w = []
            for _ in range(r.randint(0, 80)):
                a = r.randint(0, 2 * m - 1)
                pos = r.randint(0, len(w))
                w[pos:pos] = [a, a + (-1) ** a]
            self.assertEqual(W.reduce_word_paired(w), ())
            self.assertEqual(schottky.reduce_word(w), ())
        # inverse: reduce(w + inverse(w)) is empty; invert is an involution
        for _ in range(500):
            w = tuple(r.randint(0, 7) for _ in range(r.randint(0, 30)))
            self.assertEqual(W.reduce_word_paired(w + W.invert_word_paired(w)), ())
            self.assertEqual(W.invert_word_paired(W.invert_word_paired(w)), w)
        count("schottky_words", k)

    def test_free_reduction_independent_check(self):
        # independent of the old code: free reduction preserves the image in a free group (sage FreeGroup)
        from sage.groups.free_group import FreeGroup

        F = FreeGroup(3)
        gens = F.gens()
        r = rng(10)
        for _ in range(300):
            w = rand_tietze(r, maxlen=60, ngens=3)
            red = W.reduce_word_tietze(w)
            a = F.one()
            for i in w:
                a = a * (gens[i - 1] if i > 0 else gens[-i - 1] ** -1)
            self.assertEqual(a, F(red))
            self.assertTrue(all(red[j] != -red[j + 1] for j in range(len(red) - 1)))
        count("free_reduction_freegroup", 300)


if __name__ == "__main__":
    unittest.main()
