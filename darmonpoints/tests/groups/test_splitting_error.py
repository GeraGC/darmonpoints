"""WP 2a4 (d): ``core.errors.SplittingError(TypeError)``. Matrices far from a splitting: the old lift
``util.lift_padic_splitting`` lets a bare ``TypeError`` escape from the Newton step; ``qalg.splitting.lift_splitting`` and
``groups.schema.decode_padic_splitting`` raise ``SplittingError`` on exactly those inputs. Primes 2, 3, 5, 7 by name,
seeded random sweeps (the same input to old and new; the sweeps count their inputs)."""
import random
import unittest

import sage.all  # noqa: F401
from sage.all import Qp, ZZ, matrix

from darmonpoints import util
from darmonpoints.core.errors import PrecisionError, SplittingError
from darmonpoints.groups import schema
from darmonpoints.qalg import splitting as sp

from . import _rng_guard
from ._h2 import count, dump_counts

SEED = 20261224


def setUpModule():
    _rng_guard.save('sperr')


def tearDownModule():
    _rng_guard.restore('sperr')
    dump_counts("test_splitting_error")


def entries(rng, R, p, prec, mode):
    if mode == "rand":
        return lambda: R(rng.randint(0, p**prec))
    if mode == "small":
        return lambda: R(rng.randint(-3, 3))
    if mode == "nearlyzero":
        return lambda: R(p ** rng.randint(1, 5) * rng.randint(0, 9))
    return lambda: R(rng.randint(1, 50)) * R(p) ** (-rng.randint(1, 3))  # negative valuation


def run(f, *args):
    try:
        return ("ok", f(*args))
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        return ("err", type(e), e)


def digits(m):
    return [(c.lift() if not c.is_zero() else 0, c.precision_absolute()) for c in m.list()]


class TestSweep(unittest.TestCase):
    def sweep(self, p, n=120):
        rng = random.Random(SEED + p)
        seen = {"type": 0, "runtime": 0, "ok": 0}
        for prec in (10, 25):
            R = Qp(p, prec)
            for t in range(n):
                a, b = R(rng.randint(-60, 60) or 1), R(rng.randint(-60, 60) or 1)
                mode = rng.choice(["rand", "small", "nearlyzero", "valneg"])
                ent = entries(rng, R, p, prec, mode)
                II = matrix(R, 2, 2, [ent() for _ in range(4)])
                JJ = matrix(R, 2, 2, [ent() for _ in range(4)])
                o = run(util.lift_padic_splitting, a, b, II, JJ, p, prec)
                nw = run(sp.lift_splitting, a, b, II, JJ, p, prec)
                label = (p, prec, t, mode)
                if o[0] == "err" and o[1] is TypeError:
                    self.assertEqual(nw[0], "err", label)
                    self.assertIs(nw[1], SplittingError, label)
                    self.assertIsInstance(nw[2], TypeError)
                    self.assertIs(type(nw[2].__cause__), TypeError, label)  # the original is kept
                    seen["type"] += 1
                elif o[0] == "err":
                    # RuntimeError (p-adic non-convergence) -> PrecisionError; never SplittingError
                    self.assertEqual(nw[0], "err", label)
                    self.assertIs(nw[1], PrecisionError, label)
                    self.assertIs(o[1], RuntimeError)
                    seen["runtime"] += 1
                else:
                    # old succeeds: new gives the same digits, or the typed PrecisionError (the old over-claims)
                    self.assertNotEqual(nw[0:2], ("err", SplittingError), label)
                    if nw[0] == "ok":
                        self.assertEqual(digits(nw[1][0]), digits(o[1][0]), label)
                        self.assertEqual(digits(nw[1][1]), digits(o[1][1]), label)
                    else:
                        self.assertIs(nw[1], PrecisionError, label)
                    seen["ok"] += 1
                count("splitting_error_sweep_p%d" % p)
        self.assertGreater(seen["type"], 20, seen)  # the sweep reaches the case it is about
        self.assertGreater(seen["ok"] + seen["runtime"], 3, seen)  # and the others
        count("splitting_error_type_p%d" % p, seen["type"])

    def test_p2(self):
        self.sweep(2)

    def test_p3(self):
        self.sweep(3)

    def test_p5(self):
        self.sweep(5)

    def test_p7(self):
        self.sweep(7)


class TestSageIntegerP(unittest.TestCase):
    """With a Sage ``Integer`` ``p`` the old function never raised ``TypeError`` (``p**n`` is a rational, not a float): the
    new one must not raise ``SplittingError`` there; every outcome class is as before (RuntimeError -> PrecisionError)."""

    def sweep(self, p):
        rng = random.Random(SEED + 77 + p)
        n_runtime = n_ok = 0
        for prec in (10, 25):
            R = Qp(p, prec)
            for t in range(120):
                a, b = R(rng.randint(-60, 60) or 1), R(rng.randint(-60, 60) or 1)
                ent = entries(rng, R, p, prec, rng.choice(["rand", "small", "nearlyzero", "valneg"]))
                II = matrix(R, 2, 2, [ent() for _ in range(4)])
                JJ = matrix(R, 2, 2, [ent() for _ in range(4)])
                P = ZZ(p)
                o = run(util.lift_padic_splitting, a, b, II, JJ, P, prec)
                nw = run(sp.lift_splitting, a, b, II, JJ, P, prec)
                self.assertNotEqual(nw[:2], ("err", SplittingError), (p, prec, t))
                if o[0] == "err":
                    self.assertIsNot(o[1], TypeError, (p, prec, t, o))  # (the premise: no TypeError with an Integer p)
                    self.assertEqual(nw[0], "err")
                    self.assertTrue(nw[1] is PrecisionError or issubclass(nw[1], o[1]), (p, prec, t, o, nw))
                    n_runtime += 1
                else:
                    n_ok += 1
                count("splitting_error_integer_p%d" % p)
        self.assertGreater(n_runtime, 10)

    def test_p2(self):
        self.sweep(2)

    def test_p3(self):
        self.sweep(3)

    def test_p5(self):
        self.sweep(5)

    def test_p7(self):
        self.sweep(7)


class TestDecode(unittest.TestCase):
    """``schema.decode_padic_splitting`` passes the typed error on (stored precision below the requested one)."""

    def decode_sweep(self, p, n=60):
        rng = random.Random(SEED * 3 + p)
        R0 = Qp(p, 30)
        hits = 0
        for t in range(n):
            a, b = rng.randint(-60, 60) or 1, rng.randint(-60, 60) or 1
            mode = rng.choice(["small", "nearlyzero", "rand"])
            ent = {"small": lambda: rng.randint(-3, 3), "nearlyzero": lambda: p ** rng.randint(1, 5) * rng.randint(0, 9),
                   "rand": lambda: rng.randint(0, p**10)}[mode]
            stored = {"p": int(p), "prec": 8, "I": [str(ent()) for _ in range(4)], "J": [str(ent()) for _ in range(4)]}
            prec = 20
            R = Qp(p, prec)
            II = matrix(R, 2, 2, [R(int(s)) for s in stored["I"]])
            JJ = matrix(R, 2, 2, [R(int(s)) for s in stored["J"]])
            o = run(util.lift_padic_splitting, R(a), R(b), II, JJ, p, prec)
            nw = run(schema.decode_padic_splitting, stored, p, prec, a, b)
            if o[0] == "err" and o[1] is TypeError:
                self.assertEqual(nw[:2], ("err", SplittingError), (p, t))
                self.assertIsInstance(nw[2], TypeError)
                hits += 1
            elif o[0] == "err":
                self.assertEqual(nw[:2], ("err", PrecisionError), (p, t))
            else:
                self.assertNotEqual(nw[:2], ("err", SplittingError), (p, t))
            count("splitting_error_decode_p%d" % p)
        self.assertGreater(hits, 5)

    def test_p2(self):
        self.decode_sweep(2)

    def test_p3(self):
        self.decode_sweep(3)

    def test_p5(self):
        self.decode_sweep(5)

    def test_p7(self):
        self.decode_sweep(7)


class TestBoundaries(unittest.TestCase):
    def test_precision_error_not_converted(self):
        """A PrecisionError (the lifted relations do not hold to ``prec`` digits) stays a PrecisionError, also a subclass
        check: it is not a ``TypeError`` and not a ``SplittingError``."""
        self.assertFalse(issubclass(PrecisionError, TypeError))
        self.assertFalse(issubclass(SplittingError, PrecisionError))
        p, prec = 3, 12
        R = Qp(p, prec)
        # a(1,0;0,-1)-type start with relations true only mod 3: the iteration is defined (valuation >= 0) but may not converge
        found = 0
        # integral inputs with honest residual: the old and new lift agree in class (no TypeError, so no SplittingError)
        for a, b in [(2, 5), (7, 11), (-1, -1), (5, 5)]:
            R5 = Qp(p, 6)
            try:
                I0, J0 = sp.initial_padic_splitting(R5(a), R5(b))
            except Exception:  # noqa: BLE001
                continue
            I1 = matrix(R, 2, 2, [R(c.lift()).add_bigoh(6) for c in I0.list()])
            J1 = matrix(R, 2, 2, [R(c.lift()).add_bigoh(6) for c in J0.list()])
            r = run(sp.lift_splitting, R(a), R(b), I1, J1, p, prec, True)
            self.assertNotEqual(r[:2], ("err", SplittingError))
            found += 1
        self.assertGreaterEqual(found, 1)
        count("splitting_error_boundary")

    def test_argument_type_errors_stay_type_errors(self):
        """A wrong argument type is not turned into a SplittingError."""
        R = Qp(3, 10)
        good = matrix(R, 2, 2, [1, 0, 0, -1])
        r = run(sp.lift_splitting, R(2), R(5), "not a matrix", good, 3, 10)
        self.assertEqual(r[0], "err")
        self.assertIsNot(r[1], SplittingError)
        count("splitting_error_argument_types")

    def test_exact_message_and_cause(self):
        R = Qp(7, 30)
        I = matrix(R, 2, 2, [1, 2, 3, -1]) / 49
        J = matrix(R, 2, 2, [1, 1, 5, -1])
        with self.assertRaises(SplittingError) as cm:
            sp.lift_splitting(R(6), R(5), I, J, 7, 30)
        self.assertIsInstance(cm.exception.__cause__, TypeError)
        self.assertIn("p = 7", str(cm.exception))
        count("splitting_error_cause")


if __name__ == "__main__":
    unittest.main()
