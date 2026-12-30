"""Helpers of the part ii tests of ``series`` (WP 3b): fields, random series with declared tails, random divisors and
charts, exact completions (lifts) in a field with a larger cap, an independent exact composition through Sage power
series, and comparisons with old objects (to the smaller precision, with the precisions recorded separately).

A *lift* of an element known to absolute precision A is its representative plus pi^A times a random integral element of
the bigger field; a lift of a series with a declared tail bound adds tail coefficients of index prec .. prec + T - 1 with
valuation >= the bound (T chosen so that the omitted terms are beyond every claimed digit)."""
import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Matrix, PowerSeriesRing

from ..padic._helpers import field

KINDS_E1 = ("Qp", "Qq", "B1", "leg")


def fields_for(p):
    """The field kinds used at the prime p (B1 and leg need a non-residue / an inert x^2 - x - c: not at p = 2)."""
    return ("Qp", "Qq") if p == 2 else ("Qp", "Qq", "B1", "leg")


def digits(x):
    """The representative of x (an element of a p-adic field of degree 1 or 2 over Qp, known to its precision) as
    a list of rationals [c0, c1] in the basis 1, gen."""
    K = x.parent()
    if x.is_zero():
        return [QQ(0)]
    if K.absolute_degree() == 1:
        return [QQ(x.lift())]
    poly = x.polynomial()
    return [QQ(c.lift()) if not c.is_zero() else QQ(0) for c in poly.list()]


def to_field(x, L):
    """The element of L with the same representative as x (L: the same field model with another cap)."""
    if not hasattr(x, "parent") or x.parent() in (ZZ, QQ):
        return L(x)
    c = digits(x)
    if L.absolute_degree() == 1:
        return L(c[0])
    g = L.gen()
    return sum(L(ci) * g**i for i, ci in enumerate(c))


def rand_int_elt(rng, L, p, k=6):
    """A random integral element of L (coordinates in [0, p^k))."""
    if L.absolute_degree() == 1:
        return L(rng.randrange(p**k))
    g = L.gen()
    return L(rng.randrange(p**k)) + L(rng.randrange(p**k)) * g


def lift_elt(rng, x, L, p):
    """A random exact completion in L of x (an element of K known to its absolute precision)."""
    A = x.precision_absolute()
    y = to_field(x, L)
    if A == Infinity:
        return y
    return y + L(p) ** int(A) * rand_int_elt(rng, L, p)


def rand_elt(rng, K, p, vmin=0, vmax=4, prec=None):
    """A random element of K of valuation in [vmin, vmax] (sometimes zero), known to absolute precision prec (default:
    the cap)."""
    if rng.random() < 0.05:
        x = K(0)
    else:
        x = K(p) ** rng.randint(vmin, vmax) * (rand_int_elt(rng, K, p) + 1 if rng.random() < 0.5 else
                                              rand_unit_elt(rng, K, p))
    if prec is not None:
        x = x.add_bigoh(prec)
    return x


def rand_unit_elt(rng, K, p):
    while True:
        x = rand_int_elt(rng, K, p)
        if x.valuation() == 0:
            return x


def rand_point(rng, K, p, vmin=-3, vmax=3, inf_prob=0.0):
    """A random point of P^1(K): valuation in [vmin, vmax], sometimes infinity."""
    if rng.random() < inf_prob:
        return Infinity
    return K(p) ** rng.randint(vmin, vmax) * rand_unit_elt(rng, K, p)


def rand_divisor(rng, K, p, npts=3, vmax=-1, vmin=-3, repeat=True, inf=False):
    """A random divisor [(Q, n)] with points of valuation in [vmin, vmax] (vmax <= -1: x_Q = 1/Q has v >= 1 in e0),
    multiplicities +-1..3 (repeated points sometimes), optionally infinity (new code only)."""
    D = []
    for _ in range(npts):
        Q = rand_point(rng, K, p, vmin, vmax)
        n = rng.choice([1, -1, 2, -2, 3])
        D.append((Q, n))
        if repeat and rng.random() < 0.2:
            D.append((Q, rng.choice([1, -1])))
    if inf:
        D.append((Infinity, rng.choice([1, -1])))
    return D


def lower_precisions(rng, coeffs, prob=0.5, low=1):
    """Some coefficients known to fewer digits (absolute precision max(low, v + random))."""
    out = []
    for c in coeffs:
        if c.precision_absolute() != Infinity and rng.random() < prob:
            A = c.precision_absolute()
            v = c.valuation() if not c.is_zero() else A
            B = max(low, min(A, v + rng.randint(1, 4)))
            c = c.add_bigoh(B)
        out.append(c)
    return out


def tail_terms(rng, tail, prec, upto, L, p):
    """Random exact tail coefficients f_i (prec <= i < upto) with v(f_i) >= tail.at(i) (a third of them exactly at
    the bound when it is an integer)."""
    out = []
    for i in range(prec, upto):
        b = tail.at(i, p)
        if b == Infinity:
            out.append(L(0))
            continue
        b = max(int(b), -50)
        u = rand_unit_elt(rng, L, p) if rng.random() < 0.34 else rand_int_elt(rng, L, p)
        out.append(L(p) ** b * u)
    return out


def tail_length(tail, prec, w, target, p, cap=400):
    """The smallest U >= prec such that tail(i) + i w >= target for all i >= U (the omitted terms do not reach the
    claimed digits); tail.min_from is used as the certificate."""
    if tail.is_zero_tail():
        return prec
    U = prec
    while U < cap:
        try:
            if tail.min_from(U, w, p) >= target:
                return U
        except Exception:  # noqa: BLE001 (divergent: no finite U)
            return None
        U += 1
    return None


def exact_compose(coeffs, abcd, n, L):
    """sum_i coeffs[i] z^i modulo t^n, z = (a t + b)/(c t + d), in L[[t]] (independent of the series code)."""
    R = PowerSeriesRing(L, "t", default_prec=n)
    t = R.gen()
    a, b, c, d = abcd
    z = ((a * t + b) / (c * t + d)).add_bigoh(n)
    res = R(0).add_bigoh(n)
    for f in reversed(coeffs):
        res = (res * z + f).add_bigoh(n)
    return res.padded_list(n)


def exact_compose_w2(coeffs, abcd, n, L):
    """sum_i coeffs[i] z^i z' modulo t^n (weight 2)."""
    R = PowerSeriesRing(L, "t", default_prec=n + 1)
    t = R.gen()
    a, b, c, d = abcd
    z = ((a * t + b) / (c * t + d)).add_bigoh(n + 1)
    zp = z.derivative().add_bigoh(n)
    res = R(0).add_bigoh(n)
    zt = z.add_bigoh(n)
    for f in reversed(coeffs):
        res = (res * zt + f).add_bigoh(n)
    return (res * zp).add_bigoh(n).padded_list(n)


def agree(x, y, A):
    """x == y modulo pi^A (A an integer or Infinity)."""
    d = x - y
    if A == Infinity:
        return d.is_zero()
    return d.add_bigoh(A).is_zero()


def soundness_gap(claimed, exact):
    """None if claimed (an element with its precision) agrees with exact (an element of a bigger field, converted)
    to the claimed precision; otherwise the valuation of the difference. Inconclusive cases (the exact value known
    to less than the claim) return 'inconclusive'."""
    A = claimed.precision_absolute()
    E = exact.precision_absolute()
    L = exact.parent()
    d = to_field(claimed, L) - exact
    if A == Infinity:
        A = E
    if E < A:
        return "inconclusive"
    if d.is_zero() or d.valuation() >= A:
        return None
    return d.valuation()


def chart_matrices(p, rng):
    """Random parameter matrices of charts (integral, invertible) for the old code's ``parameter``: identity, the
    ebar matrix, and two random ones with c != 0 (so that the chain-rule factor is not 1)."""
    mats = [Matrix(ZZ, 2, 2, [1, 0, 0, 1]), Matrix(ZZ, 2, 2, [0, 1, p, 0])]
    while len(mats) < 4:
        a, b, c, d = [rng.randrange(-p**2, p**2) for _ in range(4)]
        if c % p == 0 or a * d - b * c == 0:
            continue
        mats.append(Matrix(ZZ, 2, 2, [a, b, c, d]))
    return mats


def chart_of(P, p, name="X"):
    """A Chart with parameter matrix P (domain: the closed unit disc; the domain is not used by these tests)."""
    from darmonpoints.series.charts import Chart, ChartDomain, standard_charts

    for c in standard_charts(None, p).values():
        if c.matrix == P:
            return c
    return Chart(name + "_" + "_".join(str(x) for x in P.list()), P, ChartDomain(p, included=((0, 0),)))


# -- exact values for completions of the inputs (the oracle that decides old/new disagreements) -----------------------


def big_field(kind, p, cap, extra=40):
    """The field of kind ``kind`` with the cap increased by ``extra`` (the home of exact completions)."""
    return field(kind, p, cap + extra)


def lift_or_rep(rng, x, L, p):
    """A random completion of x in L (rng given) or its representative (rng None); infinity stays."""
    if x == Infinity:
        return x
    return to_field(x, L) if rng is None else lift_elt(rng, x, L, p)


def chart_x(Q, P, L):
    """x_Q = (cQ + d)/(aQ + b) for the chart matrix P (Q = infinity: c/a)."""
    a, b, c, d = [L(e) for e in P.list()]
    if Q == Infinity:
        return c / a
    return (c * Q + d) / (a * Q + b)


def exact_divisor_coeffs(D, P, prec, L, rng=None, kind="mer"):
    """Exact coefficients (t^0 .. t^(prec-1)) in L of the series of the divisor D in the chart P for a completion of
    its points (rng) or their representatives: mer prod (1 - x t)^n; log -sum n sum x^k/k (k >= 1); dlog -sum n x^(m+1)."""
    p = ZZ(L.prime())
    xs = [(chart_x(lift_or_rep(rng, Q, L, p), P, L), n) for Q, n in D]
    if kind == "mer":
        R = PowerSeriesRing(L, "t", default_prec=prec)
        t = R.gen()
        F = R(1).add_bigoh(prec)
        for x, n in xs:
            F = (F * (1 - x * t).add_bigoh(prec) ** n).add_bigoh(prec)
        return F.padded_list(prec)
    if kind == "log":
        return [L(0)] + [-sum(n * x**k for x, n in xs) / k for k in range(1, prec)]
    if kind == "dlog":
        return [-sum(n * x**(m + 1) for x, n in xs) for m in range(prec)]
    raise ValueError(kind)


def moebius_exact(g, P0, P1, L, rng=None):
    """(a, b, c, d) = P0 adj(P1 g) in L for a completion of the entries of g (or their representatives)."""
    p = ZZ(L.prime())
    gl = Matrix(L, 2, 2, [lift_or_rep(rng, x, L, p) for x in g.list()])
    h = Matrix(L, P1) * gl
    a, b, c, d = h.list()
    return tuple((Matrix(L, P0) * Matrix(L, 2, 2, [d, -b, -c, a])).list())


def poly_value(coeffs, t):
    res = t.parent()(0)
    for c in reversed(coeffs):
        res = res * t + c
    return res


def series_dlog_coeffs(coeffs, n):
    """The first n coefficients of F'/F for the polynomial F = sum coeffs[i] t^i (constant term invertible)."""
    L = coeffs[0].parent()
    R = PowerSeriesRing(L, "t", default_prec=n + 1)
    F = R(list(coeffs)).add_bigoh(n + 1)
    return (F.derivative() / F).add_bigoh(n).padded_list(n)


def resolve(tc, j, new_val, old_val, exact_fn, stats, label, tries=12):
    """A disagreement or a dominance violation at index j: the new value must agree with the exact value of the
    representatives (its digits are certified for every completion; the lift tests check the others), and the old
    claim must be refuted by the exact value of some completion of the inputs (a proof of an old over-claim)."""
    ex = exact_fn(None)[j]
    gap = soundness_gap(new_val, ex)
    tc.assertIn(gap, (None, "inconclusive"), (label, j, "new value wrong", new_val, ex))
    import random

    rng = random.Random(hash(repr((label, j))) & 0xFFFFFFFF)
    for k in range(tries):
        exo = ex if k == 0 else exact_fn(rng)[j]
        g = soundness_gap(old_val, exo)
        if g not in (None, "inconclusive"):
            stats["old_overclaim_proven"] = stats.get("old_overclaim_proven", 0) + 1
            return
    tc.fail((label, j, "old claim not refuted by %s completions" % tries, new_val, old_val))


def compare(tc, new_vals, new_precs, old_vals, label, stats, exact_fn=None, dominance=True):
    """Values agree to the smaller precision and the new precision dominates the old one; each exception is resolved
    by ``resolve`` (exact completions), which must prove an old over-claim."""
    for j, (x, A, y) in enumerate(zip(new_vals, new_precs, old_vals)):
        B = y.precision_absolute()
        C = min(A, B)
        ok = agree(x, y, C)
        if ok and (A >= B or not dominance):
            stats["compared"] = stats.get("compared", 0) + 1
            continue
        tc.assertIsNotNone(exact_fn, (label, j, "disagreement without an oracle", x, A, y, B))
        xv = x if A == Infinity or not hasattr(x, "add_bigoh") else x.add_bigoh(A)
        resolve(tc, j, xv, y, exact_fn, stats, label)
        stats["compared"] = stats.get("compared", 0) + 1
