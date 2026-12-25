"""WP 2c part i, Stage 2 exit items: on the 7 stored levels the groups reached THROUGH the S-arithmetic route (``from_parts``)
have the abelianizations of the old object and of the recorded ``checks`` of the Fuchsian files, and the same word
representations (``get_word_rep``) as the old object, on the recorded words and on seeded elements.
"""
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ

from darmonpoints.groups import schema, store

from ._helpers import SARITH_LEVELS, STORE, count, dump_counts, isolated, label, new_group, old_group, parts, read_checks, rng, seed_of


def tearDownModule():
    dump_counts("test_abelian_words")


def fuchsian_data(level, key):
    d = read_checks(level)
    return store.read_json(store.find(d["files"][key], [STORE]))


@isolated
class TestAbelianization(unittest.TestCase):
    def test_invariants_equal_old_and_recorded(self):
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            for key, Hn, Ho in (("Gn", G.Gn, old.Gn), ("Gpn", G.Gpn, old.Gpn)):
                inv_new = [ZZ(x) for x in schema.abelian_invariants_of(Hn.relation_matrix())]
                inv_old = [ZZ(x) for x in Ho.abelianization().abelian_invariants()]
                rec = [ZZ(x) for x in fuchsian_data(level, key)["checks"]["abelian_invariants"]]
                self.assertEqual(inv_new, inv_old, (level, key))
                self.assertEqual(inv_new, rec, (level, key))
                self.assertEqual(Hn.relation_matrix(), Ho.get_relation_matrix(), (level, key))
                self.assertEqual(Hn.relation_matrix(), matrix_of(fuchsian_data(level, key)["checks"]["relation_matrix"]))
                count("abelian.invariants")

    def test_invariants_discriminate(self):
        # the comparison is not vacuous: the 14 groups do not all have the same invariants, and a wrong one would be caught
        seen = set()
        for level in SARITH_LEVELS:
            G = new_group(level)
            for H in (G.Gn, G.Gpn):
                seen.add(tuple(schema.abelian_invariants_of(H.relation_matrix())))
        self.assertGreater(len(seen), 5)


def matrix_of(rows):
    from sage.all import matrix

    return matrix(ZZ, rows)


@isolated
class TestWordReps(unittest.TestCase):
    def test_recorded_words_and_seeded_elements(self):
        from darmonpoints.groups.fuchsian._codec import decode_quaternion

        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            for key, Hn, Ho in (("Gn", G.Gn, old.Gn), ("Gpn", G.Gpn, old.Gpn)):
                checks = fuchsian_data(level, key)["checks"]
                B = Hn.B
                for s, w in zip(checks["samples"], checks["words"]):
                    q = decode_quaternion(B, s)
                    self.assertEqual(Hn.get_word_rep(q), w, (level, key))
                    self.assertEqual(Ho.get_word_rep(q), w, (level, key))
                    count("words.recorded")
                r = rng(seed_of("words" + label(level) + key))
                gens = [g.quaternion_rep for g in Hn.gens()]
                for _ in range(100):
                    q = B.one()
                    for _ in range(r.randint(1, 8)):
                        g = r.choice(gens)
                        q = q * (g if r.random() < 0.5 else g**-1)
                    wn, wo = Hn.get_word_rep(q), Ho.get_word_rep(q)
                    self.assertEqual(wn, wo, (level, key, q))
                    self.assertEqual(type(wn), type(wo))
                    # independent: the word multiplies out to the element
                    self.assertIn(prod_word(Hn, wn), (q, -q))  # the groups are projective: up to sign
                    count("words.seeded")
            # the groups of the S-arithmetic object are the groups of Store.load_parts (not copies with other words)
            self.assertIs(G.Gn, parts(level)[1])
            self.assertIs(G.Gpn, parts(level)[2])


def prod_word(H, wd):
    q = H.B.one()
    gens = [g.quaternion_rep for g in H.gens()]
    for i in wd:
        q = q * (gens[i - 1] if i > 0 else gens[-i - 1] ** -1)
    return q


if __name__ == "__main__":
    unittest.main()
