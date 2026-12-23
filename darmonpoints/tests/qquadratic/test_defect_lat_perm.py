"""Defect 4 (VENDORED.md, patch lat-perm): lat_smallvectors applied the inverse of its column permutation, so in dimension
>= 3 it returned wrong vectors (wrong values, or vectors that are not the short ones), and qa_smallnorm1elts was incomplete."""
import unittest

from . import brute, gpproc


class TestLatSmallvectorsPermutation(unittest.TestCase):
    def test_three_and_four_dimensional_lattices(self):
        cases = brute.random_cases(seed=20261225, count=80, dims=[3, 4], lower_bound=False)
        outcomes = brute.check(cases)
        self.assertEqual([o for o in outcomes if o != "match"], [])
        self.assertEqual(len(outcomes), 80)

    def test_with_lower_bound(self):
        cases = brute.random_cases(seed=20261226, count=40, dims=[3, 4], lower_bound=True)
        self.assertEqual([o for o in brute.check(cases) if o != "match"], [])

    def test_returned_values_are_the_norms(self):
        # A = [15,9,-5;9,16,5;-5,5,20]: upstream gave the value 20 for the vector (0,-1,0), of norm 16
        out = gpproc.result('A = [15,9,-5;9,16,5;-5,5,20]; R = lat_smallvectors(A, 1/2, 97/2, 1, 0);'
                            'print("RESULT ", vector(#R, j, abs(R[j][1]~*A*R[j][1] - R[j][2]) < 10^-10));')
        self.assertTrue(out.startswith("[1"), out)
        self.assertNotIn("0", out)

    def test_smallnorm1elts_of_gamma0_2(self):
        # elements of Gamma_0(2) = {[a b; 2c d]} of determinant 1 with a^2 + b^2 + (2c)^2 + d^2 <= C, up to sign (counted
        # independently by enumeration: 3, 3, 7, 9, 9 for C = 4, 5, 6, 7, 8). Upstream returned 5 for C = 6.
        out = gpproc.result('Qa = qa_init_primes([]); Oa = qa_eichlerorder(Qa, 2, qa_maximalorder(Qa));'
                            'print("RESULT ", vector(5, k, #qa_smallnorm1elts(Qa, Oa, I, 0, k + 3 + 0.0)));')
        self.assertEqual(out, "[3, 3, 7, 9, 9]")


if __name__ == "__main__":
    unittest.main()
