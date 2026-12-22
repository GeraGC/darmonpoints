r"""
Additive version of ThetaOC.

The multiplicative implementation (ThetaOC) represents the theta function on
each ball by power series F_i(t) with F_i(0) = 1, and improves them with
products of power series. Here we store log F_i instead, so that products
become sums.

This is possible because all the series F_i are principal units: they are
products of factors (1 - x t) with |x| < 1 (the points of their divisors lie
in the interior of the balls, and the parameters send the complement of the
ball to the closed unit disk). So log F_i converges on the closed unit disk,
and composing with the action of the group (the matrices of get_action_data)
commutes with taking logarithms. The normalization F_i(0) = 1 becomes
log F_i(0) = 0.

What is not a principal unit is the finite rational part coming from the
words of length at most 1 (self.val). For it we compute, multiplicatively,
only the valuation and the first p-adic digit, which is then lifted with the
Teichmuller character. The rest (principal units) is again computed with
logarithms. Altogether, a value of theta is obtained as

    Theta(z) = pi^v * teichmuller(d) * exp(L),

where v and d (a residue field element) are computed multiplicatively and L
additively. This needs exp and log to be inverse isomorphisms between the
principal units and the maximal ideal, that is e < p - 1.
"""
from copy import copy

from sage.functions.log import log
from sage.matrix.constructor import Matrix, matrix
from sage.misc.cachefunc import cached_function
from sage.misc.lazy_attribute import lazy_attribute
from sage.misc.misc_c import prod
from sage.misc.verbose import verbose
from sage.modules.free_module_element import free_module_element as vector
from sage.rings.infinity import Infinity
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ
from sage.structure.sage_object import SageObject

from .divisors import Divisors, DivisorsElement
from .meromorphic import MeromorphicFunctions, evalpoly
from .theta import eval_rat_dlog, pair_divisors

from .padic_integers import (  # noqa: F401  (re-exported: other modules import these from here)
    _check_integral,
    _coordinate_moebius_entries,
    _coordinates,
    _from_coordinates,
    _integer_moebius_matrix,
    _integral_basis,
    _IntegerOperator,
    _OKCoordinates,
    _ok_coordinates,
    _PrecisionTracker,
    _ramification_data,
    _reduce_columns,
    _to_integer,
    moebius_moment_matrix,
)


@cached_function
def _inverse_integers(K, n):
    r"""
    The list [1/1, 1/2, ..., 1/n] of elements of K.
    """
    return [None] + [K(QQ(1) / k) for k in range(1, n + 1)]


def log_principal(u, prec=None):
    r"""
    Logarithm of a principal unit u (that is, u = 1 mod the maximal ideal),
    computed with the power series of log(1 + y).

    This is much faster than u.log() for extensions of extensions.

    EXAMPLES::

        sage: from darmonpoints.theta_additive import log_principal
        sage: K = Qq(5^2, 10, names='g')
        sage: u = K(1 + 5 * K.gen())
        sage: log_principal(u) == u.log()
        True
    """
    K = u.parent()
    p, e = _ramification_data(K)
    y = u - 1
    if y.is_zero():
        return K(0).add_bigoh(u.precision_absolute())
    vy = y.valuation()
    if vy <= 0:
        raise ValueError("Not a principal unit")
    if prec is None:
        prec = u.precision_absolute()
    # The k-th term has valuation k * vy - e * v_p(k) >= f(k) = k * vy - e * log_p(k),
    # and f is increasing for k >= e / (vy * ln(p)). Stop when all the
    # remaining terms are negligible.
    lnp = float(log(p))
    kmax = 1
    while (
        kmax * vy * lnp < e or (kmax + 1) * vy - e * float(log(kmax + 1)) / lnp < prec
    ):
        kmax += 1
    inv = _inverse_integers(K, kmax)
    # Horner: log(1+y) = y (1 - y (1/2 - y (1/3 - ...)))
    ans = inv[kmax]
    for k in range(kmax - 1, 0, -1):
        ans = inv[k] - y * ans
    return (y * ans).add_bigoh(prec)


def exp_small(s, prec=None):
    r"""
    Exponential of s, which is assumed to have valuation > e / (p - 1).

    EXAMPLES::

        sage: from darmonpoints.theta_additive import exp_small, log_principal
        sage: K = Qq(5^2, 10, names='g')
        sage: u = K(1 + 5 * K.gen())
        sage: exp_small(log_principal(u)) == u
        True
    """
    K = s.parent()
    p, e = _ramification_data(K)
    if prec is None:
        prec = min(s.precision_absolute(), K.precision_cap())
    if s.is_zero():
        return K(1).add_bigoh(prec)
    vs = s.valuation()
    if vs * (p - 1) <= e:
        raise ValueError("exp does not converge")
    # The k-th term has valuation k * vs - e * v_p(k!) >= k * vs - e * (k - 1) / (p - 1),
    # which is increasing in k. Stop when all the remaining terms are negligible.
    kmax = 1
    while (kmax + 1) * vs - e * QQ(kmax) / (p - 1) < prec:
        kmax += 1
    inv = _inverse_integers(K, kmax)
    # Horner: exp(s) = 1 + s (1 + s/2 (1 + s/3 (...)))
    ans = K(1)
    for k in range(kmax, 0, -1):
        ans = 1 + s * inv[k] * ans
    return ans.add_bigoh(prec)


def principal_part_log(w, q):
    r"""
    For a unit w, return log of its principal part w / teichmuller(w), computed
    as log(w^(q-1)) / (q-1), which avoids computing the Teichmuller lift.
    """
    return log_principal(w ** (q - 1)) / (q - 1)


class LogSeries(SageObject):
    r"""
    Power series log F(t), where t is the coordinate given by the parameter.
    """

    def __init__(self, value, parameter):
        self._value = value
        self._parameter = parameter

    def evaluate(self, D, prec=None):
        a, b, c, d = self._parameter.list()
        phi = lambda Q: a / c if Q == Infinity else (a * Q + b) / (c * Q + d)
        if isinstance(D, DivisorsElement):
            return sum(n * evalpoly(self._value, phi(P), prec=prec) for P, n in D)
        else:
            return evalpoly(self._value, phi(D), prec=prec)

    def eval_dlog(self, D):
        r"""
        Logarithmic derivative of the corresponding multiplicative series,
        which here is just the derivative of the log-series.
        """
        a, b, c, d = self._parameter.list()
        phiD = (a * D + b) / (c * D + d)
        try:
            der = self._der_coeffs
        except AttributeError:
            der = [k * o for k, o in enumerate(self._value)][1:]
            self._der_coeffs = der
        chainrule = (a * d - b * c) / (c * D + d) ** 2
        return chainrule * evalpoly(der, phiD)

    def act(self, action_data):
        r"""
        Log of the result of fast_act on the corresponding multiplicative
        series: compose with the Mobius transformation, and normalize so that
        the value at 0 is 0 (the multiplicative version divides by the value at
        0 instead).
        """
        M, param = action_data
        ans = self._value * M
        ans[0] = 0
        return LogSeries(ans, param)

    def _repr_(self):
        return f"log-series {self._value}"


def log_series_of_divisor(D, parameter, prec):
    r"""
    log of the power series that MeromorphicFunctions(K, p, prec)(D, parameter)
    represents, namely the sum over (Q, n) in D of n * log(1 - x_Q t), where
    x_Q = (c Q + d) / (a Q + b).
    """
    K = parameter.base_ring()
    a, b, c, d = parameter.list()
    coeffs = [K(0) for _ in range(prec)]
    for Q, n in D:
        x = c / a if Q == Infinity else (c * Q + d) / (a * Q + b)
        if x.valuation() <= 0:
            raise NotImplementedError("The series is not a principal unit")
        xk = x
        for k in range(1, prec):
            coeffs[k] += n * xk
            xk *= x
    inv = _inverse_integers(K, prec)
    coeffs = [K(0)] + [-inv[k] * coeffs[k] for k in range(1, prec)]
    return vector(K, [o.add_bigoh(prec) for o in coeffs])


class ThetaOCAdditive(SageObject):
    r"""
    Additive version of ThetaOC (see the module documentation).

    The interface is the same as that of ThetaOC (including initial_F, which
    is here a dictionary of lists of coefficients of log F_i (or of LogSeries,
    such as the Fnlist[-1] of a previous ThetaOCAdditive), and improve with
    tol), and evaluate returns the same values. evaluate_log returns the
    triple (v, d, L) such that the value is pi^v * teichmuller(d) * exp(L).
    """

    def __init__(self, G, a=None, b=None, prec=None, **kwargs):
        K = kwargs.get("base_ring", None)
        if K is None:
            K = G.K
        self.K = K
        self.G = G
        self.p = G.pi
        p, e = _ramification_data(K)
        if e >= p - 1:
            raise NotImplementedError("The additive implementation needs e < p - 1")
        self.q = K.residue_field().cardinality()
        _ = G.generators()
        _ = G.balls()
        if prec is None:
            prec = K.precision_cap()
        self.prec = prec
        self.Div = Divisors(K)
        if b is None:
            D = self.Div(a)
            if D.degree() != 0:
                raise ValueError(
                    "Must specify a degree-0 divisor, or parameters a and b"
                )
        else:
            D = self.Div([(1, K(a)), (-1, K(b))])
        D = G.find_equivalent_divisor(D)
        self.a = a
        self.b = b
        # Only used to get the action data
        self.MM = MeromorphicFunctions(self.K, self.p, self.prec)
        params = G.parameters
        gens_ext = G.gens_extended()

        # Corresponding to words of length exactly 1
        D1dict = {i: g * D for i, g in gens_ext}

        # Corresponding to words of length exactly 2
        verbose("Computing L2", level=2)
        self.F2 = {
            i: LogSeries(
                log_series_of_divisor(
                    sum(g * val for j, val in D1dict.items() if j != -i), tau, prec
                ),
                tau,
            )
            for (i, g), tau in zip(gens_ext, params)
        }
        verbose("L2 computed", level=2)

        # self.val will contain the 0, 1 terms
        self.val = sum(D1dict.values(), D)
        initial_F = kwargs.get("initial_F", None)
        if initial_F is not None:
            self.Fnlist = [
                {
                    i: LogSeries(self._to_vector(initial_F[i]), tau)
                    for (i, _), tau in zip(gens_ext, params)
                }
            ]
        else:
            self.Fnlist = [copy(self.F2)]
        # How to compute the products with integer matrices (see _IntegerOperator)
        self._integral_mode = kwargs.get("integral_mode", "auto")
        # Last term of the list implementation (None means Fnlist[-1]). Since
        # improve collapses Fnlist into its sum, it is needed to continue the
        # iteration in a later call to improve.
        self._last_term = None

    def _to_vector(self, data):
        K = self.K
        if isinstance(data, LogSeries):
            # e.g. Fnlist[-1] of a previous theta, as for ThetaOC
            data = data._value
        data = [K(o) for o in list(data)[: self.prec]]
        data += [K(0)] * (self.prec - len(data))
        data[0] = K(0)
        return vector(K, [o.add_bigoh(self.prec) for o in data])

    def _get_action_data(self):
        try:
            return self._action_data
        except AttributeError:
            pass
        gens_ext = self.G.gens_extended()
        params = self.G.parameters
        action_data = {}
        for (i, gi), tau in zip(gens_ext, params):
            for j, Fj in self.Fnlist[-1].items():
                if i != -j:
                    action_data[i, j] = (
                        self.MM.compute_action_data(gi, Fj._parameter, tau),
                        tau,
                    )
        self._action_data = action_data
        return action_data

    def _integral_data(self):
        r"""
        When all the data (the coefficients of the Mobius transformations of
        the action, and the series in F2) is integral, return what is needed
        to do the iteration with integer matrices (which is much faster than
        with generic matrices over K): the keys, the series length P, the
        iteration matrix (see _IntegerOperator), the vector of F2, the
        coordinates of O_K (see _OKCoordinates) and the data to keep track of
        the precision (see _PrecisionTracker). Otherwise return None.

        Each element of O_K is replaced by its coordinates in a Z_p-basis of
        O_K, and the multiplication by an element of O_K by an integer
        matrix. The matrices of the action are computed directly in these
        coordinates, with the recurrence that defines the powers of the
        Mobius transformations, and everything is computed modulo pi^P.
        """
        try:
            return self._integral
        except AttributeError:
            pass
        try:
            self._integral = self._build_integral_data()
        except (TypeError, ValueError, ArithmeticError, NotImplementedError) as e:
            verbose(f"Not using integer matrices: {e}", level=2)
            self._integral = None
        return self._integral

    def _build_integral_data(self):
        K = self.K
        O = _ok_coordinates(K)
        keys = list(self.F2.keys())
        P = self.prec
        n = len(keys)
        d = O.d
        N = P
        # Build the integer matrices directly, without computing the action
        # matrices over K. They are those of get_action_data: row r contains
        # the coefficients of zz^r, where zz = (b1 + a1 t) / (1 + c1 t), for a1,
        # b1 and c1 integral.
        gens = dict(self.G.gens_extended())
        params = {i: F._parameter for i, F in self.F2.items()}
        moebius = {}
        for i in keys:
            for j in keys:
                if i == -j:
                    continue
                tau = params[i].change_ring(K)
                a, b, c, dd = (params[j] * (tau * gens[i]).adjugate()).list()
                if dd.is_zero():
                    raise ValueError("d = 0")
                coeffs = [a / dd, b / dd, c / dd]
                _check_integral(coeffs)
                moebius[i, j] = coeffs
        series = [o for F in self.F2.values() for o in F._value]
        _check_integral(series)
        # We compute modulo pi^P, and keep track of the precision of each
        # coefficient separately (see _improve_integral). The entries of the
        # action matrices are known to the precision of a1, b1 and c1, since
        # products and sums of integral elements do not lose absolute precision.
        mods = O.moduli(P)
        moebius_prec = {
            ij: min([P + 1] + [o.precision_absolute() for o in coeffs])
            for ij, coeffs in moebius.items()
        }
        # For the precision tracking: the nonzero entries of the action
        # matrices, as (sources, targets, valuations, precision) for each pair
        track = []
        if d == 1:
            pN = mods[0]
            A = matrix(ZZ, n * P, n * P)
            for bi, i in enumerate(keys):
                for bj, j in enumerate(keys):
                    if i == -j:
                        continue
                    a1, b1, c1 = [int(_to_integer(o, pN)) for o in moebius[i, j]]
                    M = _integer_moebius_matrix(a1, b1, c1, P, int(pN))
                    # The normalization (value 0 at t = 0) is linear: kill column 0
                    M.set_column(0, [0] * P)
                    track.append((bj * P, bi * P, M.dict(), moebius_prec[i, j]))
                    # As row vectors: new_i = sum_j F_j * M_ij
                    A.set_block(bj * P, bi * P, M)
        else:
            # The multiplication by x is the integer matrix sum_b x_b R[b]. Compute
            # all of them at once: rows of X are coordinates, and the rows of
            # Rflat the matrices R[b], flattened.
            Rflat = matrix(ZZ, [Rb.list() for Rb in O.R])
            mult = lambda y: _reduce_columns(
                sum((ZZ(c) * Rb for c, Rb in zip(O.coords(y), O.R)), matrix(ZZ, d, d)),
                mods,
            )
            positions = []
            X = []
            for bi, i in enumerate(keys):
                for bj, j in enumerate(keys):
                    if i == -j:
                        continue
                    Ra, Rb, Rc = [mult(o) for o in moebius[i, j]]
                    pair_entries = {}
                    # The coordinates of the entries of the action matrix
                    for r, c, u in _coordinate_moebius_entries(Ra, Rb, Rc, P, mods):
                        if c == 0:
                            continue  # The normalization (value 0 at t = 0) kills column 0
                        # As row vectors: new_i = sum_j F_j * M_ij
                        positions.append(((bj * P + r) * d, (bi * P + c) * d))
                        X.append(u)
                        pair_entries[r, c] = u
                    track.append((bj * P, bi * P, pair_entries, moebius_prec[i, j]))
            Y = (matrix(ZZ, len(X), d, X) * Rflat).list() if X else []
            entries_A = {}
            k = 0
            for row, col in positions:
                for b1 in range(d):
                    for b2 in range(d):
                        val = Y[k] % mods[b2]
                        k += 1
                        if val:
                            entries_A[row + b1, col + b2] = val
            A = entries_A
        L2 = vector(
            ZZ,
            [
                c % m
                for i in keys
                for o in self.F2[i]._value
                for c, m in zip(O.coords(o), mods)
            ],
        )
        exps = [ZZ(md).valuation(O.p) if md > 1 else 0 for md in mods] * (n * P)
        L2prec = [
            int(min(o.precision_absolute(), P))
            for i in keys
            for o in self.F2[i]._value
        ]
        tracker = _PrecisionTracker(
            track, O, P, min(list(moebius_prec.values()) + L2prec)
        )
        return (
            keys,
            P,
            _IntegerOperator(
                A, O.p, exps, d, mode=self._integral_mode, size=(n * P * d, n * P * d)
            ),
            L2,
            O,
            (tracker, L2prec),
        )

    def _improve_integral(self, m, implementation, tol, data):
        r"""
        Same as improve, using integer matrices (see _integral_data). Return
        False if it cannot be used for the current approximation.
        """
        keys, P, A, L2, O, (tracker, L2prec) = data
        K = self.K
        d = O.d
        p = K.prime()
        N = P
        if implementation == "list" and self._last_term is not None:
            source = self._last_term
        else:
            source = self.Fnlist[-1]
        current = [o for i in keys for o in source[i]._value]
        summed = [o for i in keys for o in self.Fnlist[0][i]._value]
        try:
            _check_integral(current + summed)
        except ValueError:
            return False
        # We compute modulo pi^N (lifting the inputs), and keep track of the
        # precision of each coefficient as the p-adic elements would: the
        # error of a sum of products F_j[r] * M[r, c] has valuation at least
        # min(prec(F_j[r]) + val(M[r, c]), prec(M[r, c]) + val(F_j[r])).
        # Precisions are lists of Python integers, one for each coefficient
        initial_prec = lambda elts: [int(min(o.precision_absolute(), N)) for o in elts]
        elementwise_min = lambda a, b: [min(x, y) for x, y in zip(a, b)]
        prec_v = initial_prec(current)
        prec_total = initial_prec(summed)
        # If all the inputs are known modulo pi^N, so are all the results
        tracking = (
            min(prec_v + prec_total + [tracker.min_input_prec]) < N
        )
        if tracking:
            entries = tracker.entries

        def propagate(precs, w):
            if not tracking:
                return precs
            vals = [int(o) for o in O.element_valuations(w, N)]
            ans = [int(N)] * len(precs)
            for t, s, mval, mprec in entries:
                q = min(precs[s] + mval, mprec + vals[s])
                if q < ans[t]:
                    ans[t] = q
            return ans

        size = lambda w: O.valuation(w, N)
        if d == 1 and A.mode == "dense":
            # A single modulus: use Sage's integer vectors (FLINT)
            pN = O.moduli(N)[0]
            reduce = lambda w: vector(ZZ, w).apply_map(lambda o: o % pN)
            apply = lambda w: w * A.A
            add = lambda a, b: a + b
            sub = lambda a, b: a - b
        else:
            # Vectors are lists of python integers, coordinate k reduced modulo mods[k]
            mods = [int(o) for o in O.moduli(N)] * (len(keys) * P)
            reduce = lambda w: [o % md for o, md in zip(w, mods)]
            apply = A.apply
            add = lambda a, b: [x + y for x, y in zip(a, b)]
            sub = lambda a, b: [x - y for x, y in zip(a, b)]
        to_vector = lambda elts: reduce([int(c) for o in elts for c in O.coords(o)])

        def to_series(w, precs):
            return {
                i: LogSeries(
                    vector(
                        K,
                        [
                            O.element(
                                w[(bi * P + r) * d : (bi * P + r + 1) * d],
                                int(precs[bi * P + r]),
                            )
                            for r in range(P)
                        ],
                    ),
                    self.F2[i]._parameter,
                )
                for bi, i in enumerate(keys)
            }

        v = to_vector(current)
        total = to_vector(summed)
        L2 = reduce([int(o) for o in L2])
        self.last_change = None
        best = None
        stalled = 0
        for _ in range(m):
            if implementation == "list":
                prec_v = propagate(prec_v, v)
                prec_total = elementwise_min(prec_total, prec_v)
                v = reduce(apply(v))
                total = add(total, v)
                change = size(v)
                done = not any(v)  # All the remaining terms vanish too
            else:
                prec_v = elementwise_min(propagate(prec_v, v), L2prec)
                w = reduce(add(L2, apply(v)))
                change = size(sub(w, v))
                done = w == v  # Fixed point reached
                v = w
            self.last_change = change
            if done:
                break
            if tol is not None:
                if best is None or change > best:
                    best = change
                    stalled = 0
                else:
                    stalled += 1
                if change >= tol or stalled >= 2:
                    break
        if implementation == "list":
            self._last_term = to_series(v, prec_v)
            self.Fnlist = [to_series(reduce(total), prec_total)]
        else:
            self._last_term = None
            self.Fnlist = [to_series(v, prec_v)]
        return True

    def improve(self, m, **kwargs):
        r"""
        Same as ThetaOC.improve. In addition, it stops as soon as the
        iteration is exactly done (the new term of the list implementation is
        zero, or the fixed point iteration does not change anything).

        The keyword integral (True by default) selects whether to do the
        iteration with integer matrices when possible (see _integral_data),
        which is much faster: in our tests, from 2 to 15 times for Qp,
        unramified extensions and Eisenstein extensions of both.
        """
        gens_ext = self.G.gens_extended()
        implementation = kwargs.get("implementation", "list")
        tol = kwargs.get("tol", None)
        if implementation not in ["list", "fixedpoint"]:
            raise ValueError("implementation must be 'list' or 'fixedpoint'")
        if len(self.Fnlist) == 1 and kwargs.get("integral", True):
            data = self._integral_data()
            if data is not None and self._improve_integral(
                m, implementation, tol, data
            ):
                return self
        action_data = self._get_action_data()
        prec = self.prec
        self.last_change = None
        best = None
        stalled = 0
        if implementation == "list" and self._last_term is not None:
            source = self._last_term
        else:
            source = self.Fnlist[-1]
        for _ in range(m):
            tmp = {}
            for i, _ in gens_ext:
                vl = sum(
                    Fj._value * action_data[i, j][0]
                    for j, Fj in source.items()
                    if i != -j
                )
                vl[0] = 0
                tmp[i] = vector(self.K, [o.add_bigoh(prec) for o in vl])
            if implementation == "list":
                new = {i: LogSeries(v, self.F2[i]._parameter) for i, v in tmp.items()}
                self.Fnlist.append(new)
                source = new
                change = min(min(o.valuation() for o in v) for v in tmp.values())
                # All the remaining terms vanish too
                done = all(o.is_zero() for v in tmp.values() for o in v)
            else:
                new = {
                    i: LogSeries(tmp[i] + self.F2[i]._value, self.F2[i]._parameter)
                    for i in tmp
                }
                old = self.Fnlist[-1]
                diffs = [new[i]._value - old[i]._value for i in new]
                change = min(min(o.valuation() for o in v) for v in diffs)
                # Fixed point reached
                done = all(o.is_zero() for v in diffs for o in v)
                self.Fnlist = [new]
                source = new
            self.last_change = change
            if done:
                break
            if tol is not None:
                if best is None or change > best:
                    best = change
                    stalled = 0
                else:
                    stalled += 1
                if change >= tol or stalled >= 2:
                    break
        self._last_term = source if implementation == "list" else None
        if len(self.Fnlist) > 1:
            self.Fnlist = [
                {
                    ky: LogSeries(
                        sum(
                            (F[ky]._value for F in self.Fnlist[1:]),
                            self.Fnlist[0][ky]._value,
                        ),
                        self.Fnlist[0][ky]._parameter,
                    )
                    for ky in self.Fnlist[0]
                }
            ]
        return self

    def _prepare_divisor(self, z):
        if not isinstance(z, DivisorsElement):
            z = self.Div([(1, z)])
        if z.degree() != 0:
            z -= self.Div([(z.degree(), Infinity)])
        return self.G.find_equivalent_divisor(z)

    def log_series_part(self, z, prec=None):
        r"""
        The sum of the log F_i evaluated at the divisor z (already in the
        fundamental domain).
        """
        return sum(F.evaluate(z, prec) for FF in self.Fnlist for F in FF.values())

    def __call__(self, z, **kwargs):
        return self.evaluate(z, **kwargs)

    def evaluate(self, z, **kwargs):
        r"""
        Value of theta at z. The rational part is computed exactly, and the
        rest as the exponential of a sum of logarithms.
        """
        z = self._prepare_divisor(z)
        prec = kwargs.get("prec", None)
        ans0 = pair_divisors(self.val, z)
        return ans0 * exp_small(self.log_series_part(z, prec))

    def eval_derivative(self, z, return_value=False):
        r"""
        Same as ThetaOC.eval_derivative.
        """
        dlog = self.eval_dlog(z)
        z0 = self.G.to_fundamental_domain(z)[0]
        value = self.evaluate(z0)
        if return_value:
            return value * dlog, value
        else:
            return value * dlog

    def eval_dlog(self, z):
        r"""
        Same as ThetaOC.eval_dlog.
        """
        if isinstance(z, DivisorsElement):
            raise NotImplementedError
        if not self.G.in_fundamental_domain(z):
            raise ValueError("z must be in the fundamental domain of G")
        z0, wd = self.G.to_fundamental_domain(z)
        if len(wd) > 0:
            gens = self.G.gens_extended(as_dict=True)
            g = prod((gens[i] for i in wd), gens[1].parent()(1)).adjugate()
            a, b, c, d = g.list()
            fact = (a * d - b * c) * (c * z + d) ** -2
        else:
            fact = 1
        valdlog = eval_rat_dlog(self.val, z0)
        fdlog = sum(
            (f.eval_dlog(z0) for FF in self.Fnlist for f in FF.values()), valdlog
        )
        return fact * fdlog

    def evaluate_log(self, z, **kwargs):
        r"""
        Return (v, d, L) such that theta(z) = pi^v * teichmuller(d) * exp(L).

        Only the valuation v and the first digit d (an element of the residue
        field) are computed multiplicatively. L is a sum of logarithms.
        """
        z = self._prepare_divisor(z)
        prec = kwargs.get("prec", None)
        K = self.K
        q = self.q
        v = 0
        d = K.residue_field()(1)
        L = self.log_series_part(z, prec)
        for P, n in self.val:
            if P is Infinity:
                continue
            for Q, m in z:
                if Q is Infinity:
                    continue
                diff = P - Q
                if diff == 0:
                    continue
                vi = diff.valuation()
                w = diff >> vi
                v += m * n * vi
                d *= w.residue() ** (m * n)
                L += (m * n) * principal_part_log(w, q)
        return v, d, L

    def value_from_log(self, v, d, L):
        r"""
        Inverse of evaluate_log.
        """
        K = self.K
        return (
            K.uniformizer() ** v * K.teichmuller(self._lift_residue(d)) * exp_small(L)
        )

    def _lift_residue(self, d):
        K = self.K
        try:
            return K(d)
        except (TypeError, ValueError, NotImplementedError):
            pass
        # Lift through the unramified subfield
        F = K.base_ring()
        return K(F(d))
