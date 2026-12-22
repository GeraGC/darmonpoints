"""Tests of darmonpoints.padic.integers (moved from darmonpoints/padic_integers.py): identity of the re-exports
(padic_integers, theta_additive), the compiled Moebius kernel against the Python reference that used to be its
fallback, and coordinates in a basis of the ring of integers (round trip, moduli).
"""
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, PolynomialRing, Qq, matrix

from darmonpoints import padic_integers, theta_additive
from darmonpoints.padic import integers
from darmonpoints.tests.padic._helpers import PRIMES, count, dump_counts, field, random_integral, seeded

OLD_NAMES = (
    "_check_integral", "_coordinate_moebius_entries", "_coordinates", "_from_coordinates", "_integer_moebius_matrix",
    "_integral_basis", "_IntegerOperator", "_OKCoordinates", "_PrecisionTracker", "_ramification_data",
    "_reduce_columns", "_to_integer", "moebius_moment_matrix",
)
ALIASES = {
    "OKCoordinates": "_OKCoordinates", "IntegerOperator": "_IntegerOperator", "PrecisionTracker": "_PrecisionTracker",
    "integer_moebius_matrix": "_integer_moebius_matrix", "coordinates": "_coordinates",
    "from_coordinates": "_from_coordinates", "integral_basis": "_integral_basis", "ramification_data": "_ramification_data",
}


def tearDownModule():
    dump_counts("test_integers")


def python_moebius_matrix(a1, b1, c1, P, pN):
    """The Python fallback of the old _integer_moebius_matrix (padic_integers.py before WP 1b1), the reference."""
    rows = [[1] + [0] * (P - 1)]
    w = rows[0]
    for _ in range(1, P):
        u = []
        prev_w = 0
        prev_u = 0
        for wk in w:
            uk = (b1 * wk + a1 * prev_w - c1 * prev_u) % pN
            prev_w = wk
            prev_u = uk
            u.append(uk)
        if not any(u):
            break
        rows.append(u)
        w = u
    rows += [[0] * P for _ in range(P - len(rows))]
    return matrix(ZZ, rows)


class TestReexports(unittest.TestCase):
    def test_identity(self):
        for n in OLD_NAMES:
            self.assertIs(getattr(padic_integers, n), getattr(integers, n), n)
            self.assertIs(getattr(theta_additive, n), getattr(integers, n), n)
        for new, old in ALIASES.items():
            self.assertIs(getattr(integers, new), getattr(integers, old))
        self.assertIs(theta_additive._ok_coordinates, padic_integers._ok_coordinates)
        K = Qq(ZZ(25), 10, names="a")
        self.assertIs(padic_integers._ok_coordinates(K), padic_integers._ok_coordinates(K))  # the old cache
        self.assertIsNot(integers.ok_coordinates(K), integers.ok_coordinates(K))  # no module-level cache
        self.assertFalse(hasattr(integers, "_ok_coordinates"))
        count("reexports", len(OLD_NAMES) * 2 + len(ALIASES) + 4)


class TestMoebiusKernel(unittest.TestCase):
    def test_against_python(self):
        rng = seeded(6001)
        n = 0
        for _ in range(400):
            p = rng.choice(PRIMES)
            pN = ZZ(p) ** rng.randrange(1, 40)
            P = rng.randrange(1, 25)
            a1, b1, c1 = (rng.randrange(pN) * rng.choice((1, p, p * p)) % pN for _ in range(3))
            self.assertEqual(integers.integer_moebius_matrix(a1, b1, c1, P, pN), python_moebius_matrix(a1, b1, c1, P, pN))
            n += 1
        count("moebius_kernel_vs_python", n)


class TestCoordinates(unittest.TestCase):
    def test_round_trip_and_moduli(self):
        rng = seeded(6002)
        n = 0
        Q = Qq(ZZ(25), 12, names="b")
        y = PolynomialRing(Q, "y").gen()
        two_step = Q.extension(y ** 2 - 5, names="pi")
        for _ in range(300):
            kind = rng.choice(("Qp", "Qq", "B1", "eis", "eis2", "two"))
            K = two_step if kind == "two" else field(kind, rng.choice(PRIMES), rng.choice((10, 20)))
            O = integers.ok_coordinates(K)
            x = random_integral(K, rng)
            N = rng.randrange(1, K.precision_cap() + 1)
            c = O.coords(x)
            self.assertEqual(O.element(c, N), x.add_bigoh(N))
            # pi^N O_K = the elements whose coordinates are divisible by the moduli
            mods = O.moduli(N)
            z = O.element([ZZ(m) * rng.randrange(1, 50) for m in mods], K.precision_cap())
            self.assertGreaterEqual(z.valuation(), N)
            n += 1
        count("ok_coordinates", n)


if __name__ == "__main__":
    unittest.main()
