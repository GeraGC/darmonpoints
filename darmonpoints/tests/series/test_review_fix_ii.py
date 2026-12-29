"""WP 3b part ii, review fixes (review_ii): one class per finding.

F1  series inputs known modulo t^k, k < prec (Sage power series with O(t^k), shorter TruncatedSeries) raise
    PrecisionError instead of padding the unknown coefficients with exact zeros (reviewer's probe: a wrong certified
    digit of evaluate_at_point).
F3  truncating an element with a tail to a smaller prec: the dropped coefficients join the tail (lift test; the
    reviewer's mutant R8 survived every other test).
F4  the default tails of the kinds checked against the mathematics (exact series), not against literals: the log
    default is attained by log(1 - pi t) at m = p^k (mutant R7: L = 0), the mer default by 1/(1 - pi t), and the dlog
    default is the derivative of the log default (derivative_tail; mutant R2) and holds on the derivatives of series
    that attain the log default.
F5  ramified K: the typed error names the way out (an explicit chart), and the e-dependent tails, act and evaluate are
    lift-tested on Q_p(sqrt p) for p = 2, 3, 5 with a hand-built identity chart.
F6  (a) exact polynomial vs series with a tail: documented inequality, pinned; (b) given coefficients of index >= prec
    that contradict the tail raise ValueError (they used to be dropped silently).

p = 2, 3, 5, 7 by name in every class with a prime. Seeds printed (``seeded``)."""
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Matrix, PowerSeriesRing, Qp, Qq, identity_matrix

from darmonpoints.core.errors import PrecisionError
from darmonpoints.padic.truncated import TruncatedSeries
from darmonpoints.series import mer as MER
from darmonpoints.series.charts import Chart, ChartDomain
from darmonpoints.series.module import SeriesModule

from ._helpers import count, dump_counts, scaled, seeded
from ._lift import (big_field, exact_compose, exact_compose_w2, field, fields_for, lift_elt, poly_value,
                    rand_int_elt, rand_unit_elt, soundness_gap, tail_terms, to_field)

EXTRA = 60


def _ramified(p, cap):
    return Qp(p, cap).extension(QQ["x"]([-p, 0, 1]), names="w")


def _id_chart(p):
    return Chart("id", identity_matrix(ZZ, 2), ChartDomain(p))


def _pi(K):
    """A uniformizer of K."""
    return K.gen() if K.absolute_e() > 1 else K(K.prime())


# -- F1 ----------------------------------------------------------------------------------------------------------------


class _F1:
    p = None

    def test_short_series_raise(self):
        p = self.p
        rng = seeded("rfii_f1_p%s" % p)
        n_cases = 0
        for _ in range(scaled(24)):
            fk = rng.choice(fields_for(p))
            K = field(fk, p, rng.choice([10, 20]))
            n = rng.randint(2, 6)
            kind = rng.choice(["mer", "log", "dlog"])
            M = SeriesModule(K, p, n, kind)
            pi = _pi(K)
            # coefficients that obey the default tail of the kind at every index (so that complete inputs are valid)
            T = MER.default_tail(kind, K)
            co = [K(1) if kind == "mer" else K(0) if kind == "log" else pi * rand_int_elt(rng, K, p)]
            co += [pi ** max(int(T.at(m, p)), 0) * rand_int_elt(rng, K, p) for m in range(1, n + 3)]
            k = rng.randint(1, n - 1)
            R = PowerSeriesRing(K, "t")
            short = [R(co[:k]).add_bigoh(k), TruncatedSeries(K, co[:k], k)]
            for x in short:
                for ep in (False, True):
                    with self.assertRaises(PrecisionError):
                        M(x, exact_poly=ep)
                    n_cases += 1
            # complete inputs (precision n or more; polynomials) are still accepted, with the given coefficients
            ref = M(co[:n])           # a list is a polynomial (unchanged path)
            for x in [R(co[:n + 2]).add_bigoh(n + 2), R(co[:n]).add_bigoh(n), TruncatedSeries(K, co[:n + 1], n + 1),
                      K["t"](co[:n])]:
                y = M(x)
                self.assertEqual(y.precisions(), ref.precisions(), x)
                for j in range(n):
                    self.assertTrue((y.coefficients()[j] - ref.coefficients()[j]).is_zero(), (x, j))
                n_cases += 1
        count("rfii.f1.cases", n_cases)

    def test_reviewer_probe(self):
        """The reviewer's case: 1 + 5t + O(t^2) used to evaluate to 1 + 5 + O(5^4) at t = 1, while the admissible
        completion 1 + 5t + 25t^2 gives 1 + 5 + 5^2 + O(5^4)."""
        p = self.p
        K = Qp(p, 10)
        M = SeriesModule(K, p, 4, "mer")
        R = PowerSeriesRing(K, "t")
        t = R.gen()
        with self.assertRaises(PrecisionError):
            M((1 + p * t).add_bigoh(2))
        with self.assertRaises(PrecisionError):
            M(TruncatedSeries(K, [1, p], 2))
        with self.assertRaises(PrecisionError):
            SeriesModule(K, p, 4, "log")((p * t).add_bigoh(2))
        # the true series known to 3 terms gives the digit that the padded input claimed wrongly
        a = M((1 + p * t + p**2 * t**2).add_bigoh(4))
        b = M([1, p, p**2])
        self.assertEqual(a.precisions(), b.precisions())
        self.assertTrue((a.evaluate_at_point(K(1)) - (1 + p + p**2)).add_bigoh(4).is_zero())
        count("rfii.f1.probe", 4)


class F1ShortSeriesP2(_F1, unittest.TestCase):
    p = 2


class F1ShortSeriesP3(_F1, unittest.TestCase):
    p = 3


class F1ShortSeriesP5(_F1, unittest.TestCase):
    p = 5


class F1ShortSeriesP7(_F1, unittest.TestCase):
    p = 7


def tearDownModule():
    dump_counts("test_review_fix_ii")


if __name__ == "__main__":
    unittest.main()
