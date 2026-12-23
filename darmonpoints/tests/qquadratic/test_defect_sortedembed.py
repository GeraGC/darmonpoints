"""Defect 2 (VENDORED.md, patch sortedembed-guard): qa_sortedembed on some non-fundamental discriminants did not terminate
(it ended as a PARI stack overflow, after allocating up to the stack limit); it now raises a clear error."""
import unittest

from . import gpproc

# (ramified primes, level, D) on which upstream overflows the stack: D non-fundamental, a prime of the level divides D
# (from a sweep of 1480 cases: ramified sets (3,5), (2,3), (2,5), (), levels 1, 2, 3, 5, 5 <= D <= 300)
FAILING = [((3, 5), 2, 20), ((3, 5), 2, 32), ((3, 5), 2, 272), ((2, 5), 3, 45), ((2, 3), 5, 125), ((), 2, 20)]

CODE = ('Qa = qa_init_primes(%s); Oa = qa_maximalorder(Qa); if(%d > 1, Oa = qa_eichlerorder(Qa, %d, Oa));'
        'T = iferr(qa_sortedembed(Qa, Oa, %d), E, print("RESULT ", errname(E)); quit);'
        'print("RESULT ", if(T == 0, "none", Str("rows ", #T[, 1], " ", #T[1, 2])));')


def call(ram, level, D):
    return gpproc.result(CODE % (list(ram), level, level, D), timeout=60)


class TestSortedEmbedGuard(unittest.TestCase):
    def test_failing_cases_raise_a_clear_error(self):
        for ram, level, D in FAILING:
            with self.subTest(ram=ram, level=level, D=D):
                self.assertEqual(call(ram, level, D), "e_MISC")  # upstream: e_STACK after growing the stack

    def test_the_error_names_the_cause(self):
        out = gpproc.result('Qa = qa_init_primes([3,5]); Oa = qa_eichlerorder(Qa, 2, qa_maximalorder(Qa));'
                            'print("RESULT ", iferr(qa_sortedembed(Qa, Oa, 272), E, component(E, 1)));')
        self.assertIn("not implemented", out)
        self.assertIn("level divides D", out)

    def test_other_cases_are_unchanged(self):
        # the shapes returned for these inputs (the full outputs are compared with the unpatched build in the sweep of
        # stage1/1e2/results: 1415 of 1415 identical)
        expected = {((3, 5), 2, 53): "none", ((3, 5), 1, 272): "rows 4 2", ((3, 5), 2, 16): "none",
                    ((), 3, 48): "rows 1 2", ((), 2, 72): "rows 1 2", ((2, 3), 5, 245): "rows 4 2"}
        for case, shape in expected.items():
            with self.subTest(case=case):
                self.assertEqual(call(*case), shape)


if __name__ == "__main__":
    unittest.main()
