"""Equivalence tests of darmonpoints.padic.affinoid against util.is_in_principal_affinoid, find_containing_affinoid,
point_radius, find_center, act_flt, affine_transformation, act_flt_in_disc (value-equal wherever the digits of the
inputs determine the answer), and of the PrecisionError cases where the old functions return precision artefacts.
"""
import unittest

import sage.all  # noqa: F401
from sage.all import CC, ZZ, Infinity, Matrix, Qp, Qq

from darmonpoints import util as old
from darmonpoints.core.errors import PrecisionError
from darmonpoints.padic import affinoid as new
from darmonpoints.tests.padic._helpers import PRIMES, count, dump_counts, field, fingerprint, random_integral, run, seeded


TAILS = ("zero", "rational", "rational", "random", "random", "random", "random", "random")


def tearDownModule():
    dump_counts("test_affinoid")


def _lift(t, rng, tail):
    """t, known modulo p^A, completed beyond A (to the precision cap) by zeros, a random p-adic integer of Z_p
    (``rational``: the point stays in Q_p as long as t does) or a random integer of the field."""
    K = t.parent()
    p = K.prime()
    if tail == "zero":
        u = K(0).add_bigoh(K.precision_cap())  # (an exact zero lift of 0 would make the old find_center loop)
    elif tail == "rational":
        u = K(ZZ(rng.randrange(p ** K.precision_cap())))
    else:
        u = random_integral(K, rng)
    return t.lift_to_precision() + K(p) ** t.precision_absolute() * u


def _lift_pairs(t1, t2, rng):
    """Pairs of lifts of (t1, t2): all combinations of tails, and the pairs (c, c) of one common point c when t1
    and t2 agree to the smaller precision."""
    pairs = [(_lift(t1, rng, a), _lift(t2, rng, b)) for a in TAILS for b in TAILS[:5]]
    lo, hi = (t1, t2) if t1.precision_absolute() <= t2.precision_absolute() else (t2, t1)
    for tail in TAILS[:4]:
        c = _lift(hi, rng, tail)
        if (c - lo).valuation() >= lo.precision_absolute():
            pairs.append((c, c))
    return pairs


def _upper_half_plane_point(K, rng, p):
    """A random point of K - Q_p: p^j (r + p^m (a + u)), r rational digits, a the generator, u integral."""
    a = K.gen()
    m = rng.randrange(0, 6)
    j = rng.randrange(-3, 4)
    r = ZZ(rng.randrange(p ** m)) if m else 0
    u = random_integral(K, rng) * p
    return K(p) ** j * (K(r) + K(p) ** m * (rng.randrange(1, p) * a + rng.randrange(p) + u))


class TestAffinoid(unittest.TestCase):
    def test_containing_affinoid_and_radius(self):
        rng = seeded(4001)
        bad = []
        for _ in range(1500):
            p = rng.choice(PRIMES)
            K = field(rng.choice(("Qq", "B1", "leg")), p, rng.choice((10, 20)))
            z = _upper_half_plane_point(K, rng, p)
            level = rng.choice((1, 1, 2, 3))
            for name, args in (("find_containing_affinoid", (p, z, level)), ("point_radius", (z, level))):
                o, oe = run(getattr(old, name), *args)
                w, we = run(getattr(new, name), *args)
                if oe != we or o != w or (o is not None and o.parent() is not w.parent() if name[0] == "f" else False):
                    bad.append((name, z, o, w, oe, we))
                count(name)
            o, oe = run(old.is_in_principal_affinoid, p, z)
            w, we = run(new.is_in_principal_affinoid, p, z)
            if (o, oe) != (w, we):
                bad.append(("principal", z, o, w))
            count("is_in_principal_affinoid")
        self.assertEqual(bad[:5], [])

    def test_precision_artefacts(self):
        rng = seeded(4002)
        n = 0
        for p in PRIMES:
            K = Qq(ZZ(p) ** 2, 12, names="a")
            for _ in range(20):
                z = K(rng.randrange(p ** 12)).add_bigoh(rng.randrange(1, 13))  # in Q_p to its precision
                if z.is_zero():
                    continue
                # the old functions return the vertex at the depth of the precision
                M = old.find_containing_affinoid(p, z)
                self.assertEqual(M.determinant().valuation(p), z.precision_absolute())
                with self.assertRaises(PrecisionError):
                    new.find_containing_affinoid(p, z)
                with self.assertRaises(PrecisionError):
                    new.point_radius(z)
                n += 1
            zero = K(0).add_bigoh(0)
            self.assertTrue(old.is_in_principal_affinoid(p, zero))  # old: an unknown point "is" in the affinoid
            with self.assertRaises(PrecisionError):
                new.is_in_principal_affinoid(p, zero)
            self.assertFalse(new.is_in_principal_affinoid(p, K(0).add_bigoh(1)))
            with self.assertRaises(TypeError):
                new.find_containing_affinoid(p, Qp(p, 10)(1))
        count("affinoid_precision_artefacts", n)

    def test_find_center(self):
        """Inputs known to the cap: equal to the old answers (never PrecisionError). Inputs known to fewer digits
        (lift oracle): if the old answers on lifts of the inputs (completed beyond their precision by zeros, by
        p-adic integers of Z_p, by random integers of the field, and by one common point when the inputs agree) all
        agree, the new function must return that answer; if they differ, it must raise PrecisionError."""
        rng = seeded(4003)
        bad = []
        for _ in range(800):
            p = rng.choice(PRIMES)
            K = field(rng.choice(("Qq", "B1")), p, 15)
            t1 = _upper_half_plane_point(K, rng, p)
            if rng.random() < 0.5:
                t2 = t1 + K(p) ** rng.randrange(0, 8) * random_integral(K, rng, unit=True)
            else:
                t2 = _upper_half_plane_point(K, rng, p)
            reduced = rng.random() < 0.4
            if reduced:
                t1, t2 = t1.add_bigoh(rng.randrange(2, 10)), t2.add_bigoh(rng.randrange(2, 10))
            w, we = run(new.find_center, p, 1, t1, t2)
            if not reduced:
                o, oe = run(old.find_center, p, 1, t1, t2)
                count("find_center")
                if oe != we or o != w:
                    bad.append((t1, t2, o, w, oe, we))
                continue
            answers = {str(run(old.find_center, p, 1, a, b)) for a, b in _lift_pairs(t1, t2, rng)}
            count("find_center_lift_oracle")
            if len(answers) == 1:
                count("find_center_lift_oracle_determined")
                if we is not None or str((w, None)) not in answers:
                    bad.append(("determined", t1, t2, answers, w, we))
            else:
                count("find_center_lift_oracle_undetermined")
                if we is not PrecisionError:
                    bad.append(("undetermined", t1, t2, answers, w, we))
        self.assertEqual(bad[:5], [])

    def test_containing_affinoid_lift_oracle(self):
        """Inputs known to fewer digits: the lift oracle (see test_find_center) for find_containing_affinoid,
        point_radius and is_in_principal_affinoid."""
        rng = seeded(4006)
        bad = []
        for _ in range(500):
            p = rng.choice(PRIMES)
            K = field(rng.choice(("Qq", "B1")), p, 15)
            z = _upper_half_plane_point(K, rng, p)
            z = z.add_bigoh(rng.randrange(z.valuation() + 1, z.valuation() + 9))
            for name, args in (("find_containing_affinoid", (p, z)), ("point_radius", (z,)),
                               ("is_in_principal_affinoid", (p, z))):
                w, we = run(getattr(new, name), *args)
                lifts = [args[:-1] + (_lift(z, rng, tail),) for tail in TAILS]
                answers = {str(run(getattr(old, name), *a)) for a in lifts}
                count(name + "_lift_oracle")
                if len(answers) == 1:
                    if we is not None or str((w, None)) not in answers:
                        bad.append((name, "determined", z, answers, w, we))
                elif we is not PrecisionError:
                    bad.append((name, "undetermined", z, answers, w, we))
        self.assertEqual(bad[:5], [])

    def test_find_center_undetermined(self):
        K = Qq(ZZ(25), 10, names="a")
        t = K(3).add_bigoh(4)
        o = old.find_center(5, 1, t, t)  # the old function descends to the precision and stops there
        self.assertEqual(o.determinant().valuation(5), 4)
        with self.assertRaises(PrecisionError):
            new.find_center(5, 1, t, t)
        u = (3 + K.gen()).add_bigoh(4)  # in the standard affinoid: determined, same answer
        self.assertEqual(new.find_center(5, 1, u, u), old.find_center(5, 1, u, u))
        with self.assertRaises(ValueError):
            new.find_center(5, 1, K(0), K(0))  # (the old function loops for ever)
        with self.assertRaises(ValueError):
            new.find_containing_affinoid(5, K(0))
        count("find_center_undetermined", 4)


class TestMoebius(unittest.TestCase):
    def test_act_flt(self):
        rng = seeded(4004)
        bad = []
        for _ in range(1500):
            p = rng.choice(PRIMES)
            K = field(rng.choice(("Qp", "Zp", "Qq", "B1", "eis")), p, rng.choice((10, 20)))
            while True:
                g = Matrix(ZZ, 2, 2, [rng.randrange(-30, 30) for _ in range(4)])
                if g.determinant() != 0:
                    break
            if rng.random() < 0.2 and g[1, 0] != 0:
                x = K(-g[1, 1]) / K(g[1, 0]) + K.uniformizer() ** rng.randrange(1, 8)  # close to the pole
            else:
                j = rng.randrange(-2, 3) if K.is_field() else rng.randrange(0, 3)
                x = K.uniformizer() ** j * random_integral(K, rng, unit=True)
            o, oe = run(old.act_flt, g, x)
            w, we = run(new.act_flt, g, x)
            count("act_flt")
            if oe != we or fingerprint(o) != fingerprint(w):
                bad.append((g, x, o, w, oe, we))
        self.assertEqual(bad[:5], [])

    def test_act_flt_edges(self):
        K = Qp(5, 10)
        g = Matrix(ZZ, 2, 2, [1, 0, 1, 1])
        self.assertEqual(old.act_flt(g, K(-1).add_bigoh(4)), Infinity)  # old: a point near the pole is infinity
        with self.assertRaises(PrecisionError):
            new.act_flt(g, K(-1).add_bigoh(4))
        self.assertEqual(new.act_flt(g, CC(-1)), Infinity)
        self.assertEqual(old.act_flt(g, CC(-1)), Infinity)
        self.assertEqual(new.act_flt(Matrix(ZZ, 2, 2, [2, 1, 3, 1]), Infinity), 2 / ZZ(3))
        self.assertEqual(new.act_flt(Matrix(ZZ, 2, 2, [2, 1, 0, 1]), Infinity), Infinity)
        self.assertEqual(run(old.act_flt, Matrix(ZZ, 2, 2, [2, 1, 3, 1]), Infinity)[1], NotImplementedError)
        x = CC(0.3, 1.7)
        for M in (Matrix(ZZ, 2, 2, [1, 2, 3, 7]), Matrix(ZZ, 2, 2, [0, -1, 1, 0])):
            self.assertEqual(new.act_flt(M, x), old.act_flt(M, x))
        count("act_flt_edges", 7)

    def test_affine_transformation_and_disc(self):
        rng = seeded(4005)
        bad = []
        for _ in range(500):
            p = rng.choice(PRIMES)
            K = field(rng.choice(("Qp", "Qq", "B1", "eis")), p, 15)
            x1, x2, x3, x = (random_integral(K, rng) for _ in range(4))
            o, oe = run(lambda: old.affine_transformation(x1, x2, x3)(x))
            w, we = run(lambda: new.affine_transformation(x1, x2, x3)(x))
            if oe != we or fingerprint(o) != fingerprint(w):
                bad.append((x1, x2, x3, x, o, w))
            count("affine_transformation")
            P = CC(rng.uniform(-2, 2), rng.uniform(0.1, 3))
            M = Matrix(ZZ, 2, 2, [rng.randrange(-9, 9) for _ in range(4)])
            z = CC(rng.uniform(-0.9, 0.9), rng.uniform(-0.4, 0.4))
            o, oe = run(old.act_flt_in_disc, M, z, P)
            w, we = run(new.act_flt_in_disc, M, z, P)
            if oe != we or o != w:
                bad.append((M, z, P, o, w))
            count("act_flt_in_disc")
        self.assertEqual(bad[:5], [])


class TestValuationGe(unittest.TestCase):
    """The three-valued test v(A) >= v(C) of find_center at the precision boundaries (review fix: the boundary
    v(A) = PC for an inexact-zero C was not tested): True, False, or None when the digits do not decide it."""

    def test_boundaries(self):
        n = 0
        for p in PRIMES:
            for K in (Qp(p, 10), Qq(ZZ(p) ** 2, 10, names="a")):
                u = K(1) if K.absolute_degree() == 1 else 1 + K.gen()
                for PC in (0, 2, 5):
                    C = K(0).add_bigoh(PC)  # v(C) >= PC, unknown
                    for vA in range(PC - 2, PC + 3):
                        A = K(p) ** vA * u
                        # v(A) < PC <= v(C): surely smaller; v(A) >= PC: v(C) may be below or above v(A)
                        self.assertEqual(new._valuation_ge(A, C), False if vA < PC else None, (p, K, vA, PC))
                        n += 1
                    for PA in (PC - 1, PC, PC + 1):
                        A = K(0).add_bigoh(PA)  # v(A) >= PA
                        Cn = K(p) ** PC * u  # v(Cn) = PC
                        self.assertEqual(new._valuation_ge(A, Cn), True if PA >= PC else None, (p, K, PA, PC))
                        n += 1
                    self.assertIs(new._valuation_ge(K(0), C), True)  # A exactly zero
                    self.assertIs(new._valuation_ge(u, K(0)), False)  # C exactly zero, A not zero
                    self.assertIs(new._valuation_ge(K(0).add_bigoh(PC), K(0).add_bigoh(PC)), None)
                    n += 3
        count("valuation_ge_boundaries", n)


if __name__ == "__main__":
    unittest.main()
