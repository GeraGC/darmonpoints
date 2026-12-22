"""Tests of darmonpoints.padic.points: the contract of point_key (module documentation) on seeded random points of
Q_p, Z_p, unramified and Eisenstein extensions and a two-step extension; equivalence with the old divisors._hash
where the old key is right (same parent, same precision); is_infinity against util.is_infinity.
"""
import unittest

import sage.all  # noqa: F401
from sage.all import CC, QQ, RR, ZZ, Infinity, PolynomialRing, Qp, Qq, oo

from darmonpoints import util as old_util
from darmonpoints.core.errors import PrecisionError
from darmonpoints.divisors import _hash as old_hash
from darmonpoints.padic.points import INFINITY_KEY, PointKeys, field_id, is_infinity, point_key
from darmonpoints.tests.padic._helpers import PRIMES, count, dump_counts, field, random_integral, seeded

KINDS = ("Qp", "Zp", "Qq", "B1", "leg", "eis", "eis2", "two-step")


def tearDownModule():
    dump_counts("test_points")


def _field(kind, p, prec):
    if kind == "two-step":
        Q = Qq(ZZ(p) ** 2, prec, names="a")
        y = PolynomialRing(Q, "y").gen()
        return Q.extension(y ** 2 - p, names="pi")
    return field(kind, p, prec)


def _from_coordinates(K, coords, j):
    """pi^j * sum_i c_i b_i, b_i = (base generator)^k * (generator)^i: the same point in fields of other caps."""
    B = K.base_ring()
    if K.absolute_degree() == 1:
        y = K(coords[0])
    elif B.absolute_degree() == 1:
        y = sum((K(c) * K.gen() ** i for i, c in enumerate(coords)), K(0))
    else:  # two-step: coordinates over the unramified base, then powers of pi
        f = B.absolute_degree()
        y = sum((K(sum((B(c) * B.gen() ** k for k, c in enumerate(coords[i * f:(i + 1) * f])), B(0))) * K.gen() ** i
                 for i in range(K.relative_degree())), K(0))
    return K.uniformizer() ** j * y


def _random_coordinates(K, rng, unit=False):
    p = ZZ(K.prime())
    while True:
        c = [ZZ(rng.randrange(p ** 25)) for _ in range(K.absolute_degree())]
        if not unit or any(o % p for o in c[: max(1, K.absolute_degree() // ZZ(K.absolute_e()))]):
            return c


def _random_point(K, rng):
    j = rng.randrange(-3, 4) if K.is_field() else rng.randrange(0, 4)
    return _from_coordinates(K, _random_coordinates(K, rng, unit=rng.random() < 0.7), j)


class TestContract(unittest.TestCase):
    def test_congruent_points_share_keys(self):
        rng = seeded(3001)
        bad = []
        for _ in range(1500):
            kind = rng.choice(KINDS)
            p = rng.choice(PRIMES[:3] if kind == "two-step" else PRIMES)
            K = _field(kind, p, rng.choice((10, 20)))
            keys = PointKeys(K)
            x = _random_point(K, rng)
            A = x.precision_absolute()
            N = rng.randrange(min(A, 0) - 2, A + 1) if A != Infinity else rng.randrange(-3, 15)
            pi = K.uniformizer()
            t = random_integral(K, rng)
            u = random_integral(K, rng, unit=True)
            k = keys(x, N)
            # (1) approximations to precisions >= N, and congruent points
            for y in (x.add_bigoh(N), x + pi ** N * t):
                if y.precision_absolute() >= N and keys(y, N) != k:
                    bad.append(("same", kind, p, x, y, N))
            # (2) points that differ below N
            y = x + pi ** (N - 1) * u
            if keys(y, N) == k:
                bad.append(("different", kind, p, x, y, N))
            # (3) keys at different N differ, keys are hashable and exact
            if N > -3 and keys(x, N - 1) == k:
                bad.append(("other N", kind, p, x, N))
            hash(k)
            count("contract_" + kind)
        self.assertEqual(bad[:5], [])

    def test_other_precision_cap(self):
        rng = seeded(3002)
        n = 0
        for kind in ("Qp", "Qq", "B1", "leg", "eis", "eis2", "two-step"):
            for p in PRIMES[:3] if kind == "two-step" else PRIMES:
                K1, K2 = _field(kind, p, 15), _field(kind, p, 40)
                self.assertEqual(field_id(K1), field_id(K2))
                for _ in range(10):
                    c, j = _random_coordinates(K1, rng), rng.randrange(-2, 3)
                    x1, x2 = _from_coordinates(K1, c, j), _from_coordinates(K2, c, j)
                    N = min(x1.precision_absolute(), x2.precision_absolute()) - rng.randrange(0, 3)
                    self.assertEqual(point_key(x1, N), point_key(x2, N), (kind, p, x1, x2, N))
                    self.assertNotEqual(point_key(x1, N), point_key(x2 + K2.uniformizer() ** (N - 1), N))
                    n += 1
        count("other_cap", n)

    def test_precision_error_and_zero(self):
        K = Qq(ZZ(25), 20, names="a")
        a = K.gen()
        with self.assertRaises(PrecisionError):
            point_key((3 + a).add_bigoh(4), 5)
        with self.assertRaises(PrecisionError):
            point_key(K(0).add_bigoh(4), 5)
        self.assertEqual(point_key(K(0).add_bigoh(4), 4), point_key(5 ** 4 * a, 4))
        self.assertEqual(point_key(K(0), 100), point_key(K(0).add_bigoh(100), 100))
        self.assertNotEqual(point_key(K(0), 4), point_key(5 ** 3 * a, 4))
        self.assertEqual(point_key(Infinity, 3), INFINITY_KEY)
        self.assertNotEqual(point_key(1 / K(5) ** 5, 0), INFINITY_KEY)
        with self.assertRaises(ValueError):
            PointKeys(K)(Qp(5, 20)(1), 3)  # another field
        with self.assertRaises(TypeError):
            PointKeys(QQ)
        count("edge_cases", 8)


class TestOldHash(unittest.TestCase):
    """Where the old key is right (same parent and same absolute precision N), old-equal iff new-equal at N; on
    approximations to different precisions the old keys differ (the hazard) and the new ones agree."""

    def test_same_precision(self):
        rng = seeded(3003)
        bad = []
        for _ in range(1500):
            kind = rng.choice(("Qp", "Qq", "B1", "leg", "eis", "eis2"))
            p = rng.choice(PRIMES)
            K = field(kind, p, 20)
            x = _random_point(K, rng)
            N = rng.randrange(x.valuation() + 1, x.precision_absolute() + 1)
            pi = K.uniformizer()
            choice = rng.randrange(3)
            if choice == 0:
                y = x + pi ** N * random_integral(K, rng)
            elif choice == 1:
                y = x + pi ** rng.randrange(x.valuation(), N) * random_integral(K, rng, unit=True)
            else:
                y = _random_point(K, rng)
            x, y = x.add_bigoh(N), y.add_bigoh(N)
            if y.precision_absolute() != N:
                continue
            old_eq = old_hash(x) == old_hash(y)
            new_eq = point_key(x, N) == point_key(y, N)
            if old_eq != new_eq:
                bad.append((kind, p, x, y, N, old_eq, new_eq))
            count("old_hash_same_precision")
            count("old_hash_same_precision_equal" if new_eq else "old_hash_same_precision_unequal")
        self.assertEqual(bad[:5], [])

    def test_hazard(self):
        rng = seeded(3004)
        hazards = 0
        for _ in range(300):
            kind = rng.choice(("Qq", "B1", "eis"))
            K = field(kind, rng.choice(PRIMES), 20)
            x = random_integral(K, rng, unit=True)
            N = rng.randrange(2, 18)
            x1, x2 = x.add_bigoh(N), x.add_bigoh(N + 1)
            self.assertEqual(point_key(x1, N), point_key(x2, N))
            if old_hash(x1) != old_hash(x2):
                hazards += 1
            count("old_hash_hazard_pairs")
        count("old_hash_hazard_old_keys_differ", hazards)
        self.assertGreater(hazards, 250)


class TestIsInfinity(unittest.TestCase):
    def test_equivalence(self):
        K = Qq(ZZ(25), 10, names="a")
        objects = [Infinity, -Infinity, oo, K(0), K(1), K.gen(), Qp(5, 10)(3), QQ(1) / 2, ZZ(0), 0, 1.5, RR(2),
                   CC(1, 2), CC(0), None, "x", RR("inf"), [], (Infinity,)]
        for o in objects:
            old_r, old_e = _r(old_util.is_infinity, o)
            new_r, new_e = _r(is_infinity, o)
            self.assertEqual((old_r, old_e), (new_r, new_e), o)
        count("is_infinity", len(objects))


def _r(f, x):
    try:
        return f(x), None
    except Exception as e:  # noqa: BLE001
        return None, type(e)


if __name__ == "__main__":
    unittest.main()
