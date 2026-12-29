"""Test 1: ``word_terms`` = ``darmonvonk._word_terms`` (>= 200 words per group, on all 31 groups)."""
import unittest

import sage.all  # noqa: F401

from darmonpoints.coh.cocycle import word_terms

from ._helpers import all_groups, count, dump_counts, word_list


def tearDownModule():
    dump_counts("test_word_terms")


def record(terms):
    return [(i, None if h is None else (h.quaternion_rep, type(h.quaternion_rep)), s) for i, h, s in terms]


class TestWordTerms(unittest.TestCase):
    def test_equals_old(self):
        from darmonpoints.darmonvonk import _word_terms

        for lab, p, old, new in all_groups():
            words = word_list(lab, new, n=200, maxlen=12, name="wt")
            self.assertTrue(len(words) >= 200)
            for w in words:
                a, b = _word_terms(old, w), word_terms(new, w)
                self.assertEqual(record(a), record(b), (lab, w))
                count("word_terms")

    def test_words_of_length_zero_one_and_leading_inverse(self):
        for lab, p, old, new in all_groups():
            self.assertEqual(word_terms(new, []), [])
            (i, h, s), = word_terms(new, [1])
            self.assertEqual((i, h, s), (0, None, 1))
            (i, h, s), = word_terms(new, [-1])
            self.assertEqual((i, s), (0, -1))
            self.assertEqual(h.quaternion_rep, (new.gen(0) ** -1).quaternion_rep)


if __name__ == "__main__":
    unittest.main()
