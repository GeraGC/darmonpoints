r"""
Integer-coefficient helpers for p-adic computations (``padic.integers``).

Coordinates of the elements of a `p`-adic field in a `\ZZ_p`-basis of its ring of integers
(:class:`OKCoordinates`), integer matrices of the action of Moebius transformations
(:func:`integer_moebius_matrix`), products of integer matrices with vectors of elements
(:class:`IntegerOperator`) and the tracking of the precision of such iterations
(:class:`PrecisionTracker`).

History: WP 0g moved these helpers from ``theta_additive`` to ``darmonpoints/padic_integers.py``; WP 1b1 moved them
here. ``darmonpoints.padic_integers`` and ``darmonpoints.theta_additive`` re-export the same objects (identity, not
copies) under their old underscore names, for ``integrals``, ``meromorphic`` and ``schottky``. The public names are
aliases of the old ones. The per-field cache of the old ``_ok_coordinates`` (a module-level ``cached_function``)
stays in ``darmonpoints.padic_integers``; here :func:`ok_coordinates` builds a new object, which the caller keeps.

The compiled kernel ``moebius_moment_matrix`` (``darmonpoints.moments``) is required: there is no Python fallback
(the Python reference used to check it lives in ``darmonpoints/tests/padic/test_integers.py``).

EXAMPLES::

    sage: from darmonpoints.padic.integers import OKCoordinates, integer_moebius_matrix
    sage: K.<a> = Qq(5^2, 10)
    sage: O = OKCoordinates(K)
    sage: x = 3 + 7*a
    sage: c = O.coords(x); c
    [3, 7]
    sage: O.element(c, 10) == x
    True
    sage: integer_moebius_matrix(1, 2, 0, 3, 5^4)
    [1 0 0]
    [2 1 0]
    [4 4 1]
"""

from sage.matrix.constructor import matrix
from sage.misc.lazy_attribute import lazy_attribute
from sage.modules.free_module_element import free_module_element as vector
from sage.rings.infinity import Infinity
from sage.rings.integer_ring import ZZ
from sage.structure.sage_object import SageObject

from ..moments import moebius_moment_matrix

__all__ = [
    "OKCoordinates",
    "IntegerOperator",
    "PrecisionTracker",
    "integer_moebius_matrix",
    "coordinates",
    "from_coordinates",
    "integral_basis",
    "ok_coordinates",
    "ramification_data",
]


def _to_integer(x, pN):
    r"""
    An integer congruent to the p-adic integer x modulo pN.
    """
    return ZZ(0) if x.is_zero() else ZZ(x.lift()) % pN


def _reduce_columns(R, mods):
    return [
        [int(R[b, k]) % int(mods[k]) for k in range(R.ncols())]
        for b in range(R.nrows())
    ]


def _coordinate_moebius_entries(Ra, Rb, Rc, P, mods):
    r"""
    The nonzero entries (r, c, u) of the matrix whose row r contains the
    coefficients of zz^r, where zz = (b1 + a1 t) / (1 + c1 t) is a power series
    over the ring of integers O_K, given in coordinates: u is the list of
    coordinates of the entry, reduced modulo mods (see _OKCoordinates).

    The input are the matrices (as lists of rows) of the multiplication by a1,
    b1 and c1, acting on row vectors of coordinates. The rows are computed with
    zz^r = zz^(r-1) * (b1 + a1 t) / (1 + c1 t), that is, the coefficients satisfy
    u_k = b1 w_k + a1 w_(k-1) - c1 u_(k-1).
    """
    from operator import mul

    d = len(mods)
    mods = [int(o) for o in mods]
    # Columns of the matrices, to compute the products with sum(map(mul, ...))
    columns = lambda R: [[R[b][k] for b in range(d)] for k in range(d)]
    Ca, Cb, Cc = columns(Ra), columns(Rb), columns(Rc)
    zero = [0] * d
    w = [[1] + [0] * (d - 1)] + [zero] * (P - 1)  # zz^0 = 1
    entries = []
    for r in range(1, P):
        u = []
        prev_w = zero
        prev_u = zero
        nonzero = False
        for k in range(P):
            wk = w[k]
            if any(wk) or any(prev_w) or any(prev_u):
                uk = [
                    (
                        sum(map(mul, wk, Cb[j]))
                        + sum(map(mul, prev_w, Ca[j]))
                        - sum(map(mul, prev_u, Cc[j]))
                    )
                    % mods[j]
                    for j in range(d)
                ]
                if any(uk):
                    nonzero = True
                    entries.append((r, k, uk))
            else:
                uk = zero
            u.append(uk)
            prev_w = wk
            prev_u = uk
        if not nonzero:
            break  # All the remaining powers vanish
        w = u
    return entries


def _integer_moebius_matrix(a1, b1, c1, P, pN):
    r"""
    The P x P integer matrix whose row r contains the coefficients of zz^r
    modulo pN, where zz = (b1 + a1 t) / (1 + c1 t) (as in
    MeromorphicFunctions._action_matrix_moebius, but with integers), computed by the
    compiled kernel ``moments.moebius_moment_matrix``.

    EXAMPLES::

        sage: from darmonpoints.padic.integers import integer_moebius_matrix
        sage: integer_moebius_matrix(1, 1, 1, 3, 7^3)
        [1 0 0]
        [1 0 0]
        [1 0 0]
    """
    return moebius_moment_matrix(a1, b1, c1, 1, pN, P)


def _check_integral(elements):
    if any(o.valuation() < 0 for o in elements if not o.is_zero()):
        raise ValueError("Not integral")


def _coordinates(x, F):
    r"""
    Coordinates of the integral element x of F in the basis given by
    _integral_basis(F).
    """
    if F.absolute_degree() == 1:
        return [ZZ(0) if x.is_zero() else ZZ(x.lift())]
    if x.is_zero():
        return [ZZ(0)] * F.absolute_degree()
    try:
        # Unramified extensions (FLINT): x = p^v * poly(g)
        poly, v = x._flint_rep_abs()
        if v < 0:
            raise ValueError("Not integral")
        coeffs = poly.list()
        pv = ZZ(F.prime()) ** v
        return [ZZ(c) * pv for c in coeffs] + [ZZ(0)] * (
            F.absolute_degree() - len(coeffs)
        )
    except AttributeError:
        pass
    B = F.base_ring()
    try:
        # Relative extensions: the underlying polynomial in the generator,
        # over the (floating point) base ring. Much faster than x.polynomial()
        coeffs = x._poly_rep().list()
    except AttributeError:
        coeffs = x.polynomial().list()
    ans = [c for a in coeffs for c in _coordinates(a, B)]
    return ans + [ZZ(0)] * (F.absolute_degree() - len(ans))


def _from_coordinates(c, F):
    r"""
    Inverse of _coordinates. The element is built from its coefficients (and
    not as a linear combination of the basis), so that it has the best
    precision that F can represent.
    """
    if F.absolute_degree() == 1:
        return F(ZZ(c[0]))
    B = F.base_ring()
    n = F.relative_degree()
    k = len(c) // n
    gen = F.gen()
    # (F(list) loses precision for absolute Eisenstein extensions)
    return sum(
        (F(_from_coordinates(c[i * k : (i + 1) * k], B)) * gen**i for i in range(n)),
        F(0),
    )


def _integral_basis(F):
    r"""
    A Z_p-basis of the ring of integers of F: the products gen^i * b, where
    gen is the generator of F over its base ring and b runs over the basis of
    the base ring. For an Eisenstein extension of an unramified extension, it
    is (pi^i * g^j).
    """
    if F.absolute_degree() == 1:
        return [F(1)]
    gen = F.gen()
    return [
        gen**i * F(b)
        for i in range(F.relative_degree())
        for b in _integral_basis(F.base_ring())
    ]


class _IntegerOperator(SageObject):
    r"""
    The linear map v |-> v * A on row vectors of integers (given as lists),
    for an integer matrix A whose column c is only needed modulo p^exps[c].

    There are three ways of computing the product:

    - 'dense': with FLINT (Sage's integer matrices).

    - 'sparse': with python integers, from the nonzero entries of A (column by
      column). Much faster than Sage's products when A is sparse.

    - 'banded': write each entry of A, and of v, as p^val times a smaller
      number. The rows and the columns of A are grouped in bands according
      to the valuations of their entries, and each block (row band, column
      band) is stored divided by p^mu, where mu is the smallest valuation of
      its entries, and reduced modulo p^(M - mu) (M being the largest
      exponent of its columns). In the product, the part of v corresponding
      to a row band is also divided by the power of p of its valuation
      beta, so that the block only needs to be computed modulo
      p^(M - mu - beta), with much smaller numbers (and not at all when
      mu + beta >= M). Integers modulo p^N cannot take advantage of the
      valuations of their entries by themselves, but this way the products
      only involve their significant digits.
    """

    def __init__(self, A, p, exps, d, mode="auto", nbands=8, size=None):
        r"""
        A is either an integer matrix or a dictionary {(r, c) : A[r, c]} of
        its nonzero entries, in which case size = (number of rows, number of
        columns).
        """
        if isinstance(A, dict):
            self._entries = A
            self._matrix = None
            self.nrows, self.ncols = size
        else:
            self._entries = None
            self._matrix = A
            self.nrows, self.ncols = A.nrows(), A.ncols()
        self.p = ZZ(p)
        self.exps = list(exps)
        if mode == "auto":
            # In our tests (theta functions with series length 120 and 200),
            # FLINT was the fastest for Qp and the sparse products for all the
            # extensions, also when A is not very sparse. The banded products
            # are faster than the dense ones when the moduli are large, but
            # still slower than the sparse ones: the cost of Sage's products of
            # integer vectors and matrices per entry depends little on the
            # size of the entries.
            mode = "dense" if d == 1 else "sparse"
        self.mode = mode
        self.sparse = mode == "sparse"
        if mode == "sparse":
            cols = [([], []) for _ in range(self.ncols)]
            for (r, c), a in sorted(self.entries.items(), key=lambda o: o[0][::-1]):
                cols[c][0].append(r)
                cols[c][1].append(int(a))
            self.cols = cols
        elif mode == "banded":
            self._init_bands(nbands)

    @lazy_attribute
    def entries(self):
        if self._entries is None:
            self._entries = self._matrix.dict()
        return self._entries

    @lazy_attribute
    def A(self):
        if self._matrix is None:
            self._matrix = matrix(ZZ, self.nrows, self.ncols, self._entries)
        return self._matrix

    def _init_bands(self, nbands):
        p, exps = self.p, self.exps
        n, m = self.nrows, self.ncols
        entries = self.entries
        Mmax = max(exps)
        vals = {}
        rowval = [Infinity] * n
        colval = [Infinity] * m
        for (r, c), a in entries.items():
            v = ZZ(a).valuation(p)
            vals[r, c] = v
            rowval[r] = min(rowval[r], v)
            colval[c] = min(colval[c], v)
        width = max(1, -((-Mmax) // nbands))
        rowband = {r: v // width for r, v in enumerate(rowval) if v is not Infinity}
        colband = {c: v // width for c, v in enumerate(colval) if v is not Infinity}
        self.row_bands = {}
        for r, k in sorted(rowband.items()):
            self.row_bands.setdefault(k, []).append(r)
        self.col_bands = {}
        for c, l in sorted(colband.items()):
            self.col_bands.setdefault(l, []).append(c)
        rowpos = {r: i for rows in self.row_bands.values() for i, r in enumerate(rows)}
        colpos = {c: j for cols in self.col_bands.values() for j, c in enumerate(cols)}
        block_entries = {}
        for (r, c), v in vals.items():
            block_entries.setdefault((rowband[r], colband[c]), []).append(
                (rowpos[r], colpos[c], r, c, v)
            )
        self.col_exps = {
            l: max(exps[c] for c in cols) for l, cols in self.col_bands.items()
        }
        self.blocks = []
        for (k, l), ents in sorted(block_entries.items()):
            mu = min(o[4] for o in ents)
            M = self.col_exps[l]
            if mu >= M:
                continue
            pmu = p**mu
            mod = p ** (M - mu)
            B = matrix(
                ZZ,
                len(self.row_bands[k]),
                len(self.col_bands[l]),
                {(i, j): (ZZ(entries[r, c]) // pmu) % mod for i, j, r, c, _ in ents},
            )
            self.blocks.append((k, l, mu, M, B))

    def apply(self, v):
        if self.mode == "sparse":
            return [
                sum([v[r] * a for r, a in zip(rows, vals)]) for rows, vals in self.cols
            ]
        if self.mode == "dense":
            return [int(o) for o in vector(ZZ, v) * self.A]
        p = self.p
        # The parts of v in each row band, divided by the power of p of their valuation
        chunks = {}
        for k, rows in self.row_bands.items():
            chunk = [v[r] for r in rows]
            nonzero = [o for o in chunk if o]
            if not nonzero:
                continue
            beta = min(ZZ(o).valuation(p) for o in nonzero)
            pb = p**beta
            chunks[k] = (beta, [ZZ(o) // pb for o in chunk])
        acc = {}
        for k, l, mu, M, B in self.blocks:
            try:
                beta, w = chunks[k]
            except KeyError:
                continue
            s = beta + mu
            if s >= M:
                continue
            mod = p ** (M - s)
            prod = vector(ZZ, [o % mod for o in w]) * B
            ps = p**s
            try:
                acc[l] += ps * prod
            except KeyError:
                acc[l] = ps * prod
        ans = [0] * self.ncols
        for l, w in acc.items():
            for c, o in zip(self.col_bands[l], w):
                ans[c] = o
        return ans


class _PrecisionTracker(SageObject):
    r"""
    The data needed to keep track of the precision of the coefficients in
    _improve_integral: the nonzero entries of the action matrices, with their
    valuations and precisions. They are only computed when needed (when some
    input is not known to the full precision).
    """

    def __init__(self, blocks, O, N, min_input_prec):
        # blocks: list of (row offset, column offset, {(r, c) : entry}, precision),
        # where the entries are integers (d = 1) or lists of coordinates
        self._blocks = blocks
        self._O = O
        self._N = int(N)
        self.min_input_prec = int(min(min_input_prec, N))

    @lazy_attribute
    def entries(self):
        r"""
        The nonzero entries of the action matrices, as a list of tuples
        ``(target, source, valuation, precision)`` of Python integers.
        """
        O, N = self._O, self._N
        p, e = O.p, int(O.e)
        ans = []
        for r0, c0, entries, prec in self._blocks:
            if not entries:
                continue
            if O.d == 1:
                vals = [e * int(ZZ(x).valuation(p)) for x in entries.values()]
            else:
                vals = O.element_valuations(
                    [c for u in entries.values() for c in u], N
                )
            prec = int(prec)
            ans.extend(
                (int(c) + c0, int(r) + r0, int(v), prec)
                for (r, c), v in zip(entries.keys(), vals)
            )
        return ans


class _OKCoordinates(SageObject):
    r"""
    Coordinates of the elements of the ring of integers O_K of a p-adic field
    K in a Z_p-basis.

    The basis elements (pi^i * g^j) have valuations i, so that the elements of
    pi^N O_K are those whose coordinate (i, j) is divisible by
    p^ceil((N - i) / e). Since all the maps that we use are O_K-linear, we can
    reduce each coordinate modulo its own power of p without losing anything.
    """

    def __init__(self, K):
        self.K = K
        self.p = ZZ(K.prime())
        self.e = ZZ(K.absolute_e())
        self.basis = _integral_basis(K)
        self.d = len(self.basis)
        self.offsets = [ZZ(b.valuation()) for b in self.basis]
        # For absolute Eisenstein extensions, Sage's x.polynomial() can be wrong
        # in the last digits when the absolute precision of x is larger than
        # the precision cap (as happens for elements of positive valuation).
        # So in that case we compute everything from the Eisenstein polynomial.
        self._absolute_eisenstein = (
            K.absolute_degree() > 1
            and self.e > 1
            and K.base_ring().absolute_degree() == 1
        )
        if self._absolute_eisenstein:
            # Multiplication by pi: pi * pi^b = pi^(b+1), and pi^e = -sum_k f_k pi^k
            e = self.e
            f = [ZZ(c.lift()) for c in K.defining_polynomial().list()]
            Rpi = matrix(ZZ, e, e)
            for b in range(e - 1):
                Rpi[b, b + 1] = 1
            for k in range(e):
                Rpi[e - 1, k] = -f[k]
            self._Rpi_powers = {0: matrix.identity(ZZ, e), 1: Rpi}
            # The b-th basis element is pi^b
            self.R = [self._Rpi_power(b) for b in range(e)]
        else:
            # Matrix of the multiplication by the b-th basis element, acting on row vectors
            self.R = [
                matrix(ZZ, [self.coords(bb * b) for bb in self.basis])
                for b in self.basis
            ]

    def _Rpi_power(self, v):
        try:
            return self._Rpi_powers[v]
        except KeyError:
            ans = self._Rpi_powers[v] = self._Rpi_powers[1] ** v
            return ans

    @lazy_attribute
    def _kind(self):
        K = self.K
        if K.absolute_degree() == 1:
            return "Qp"
        if self._absolute_eisenstein:
            return "absolute eisenstein"
        try:
            if self.e == 1:
                _ = K(1)._flint_rep_abs()
                return "unramified"
            B = K.base_ring()
            if B.absolute_e() == 1 and B.absolute_degree() > 1:
                _ = K(1)._poly_rep().list()[0]._flint_rep_abs()
                return "eisenstein over unramified"
        except AttributeError:
            pass
        return "generic"

    def coords(self, x):
        kind = self._kind
        if x.is_zero():
            return [ZZ(0)] * self.d
        if kind == "Qp":
            return [ZZ(x.lift())]
        if kind == "unramified":
            return self._unramified_coords(x, self.d)
        if kind == "eisenstein over unramified":
            # The underlying polynomial in pi, over the (floating point)
            # unramified ring. Much faster than x.polynomial()
            f = self.d // self.e
            ans = [
                c for a in x._poly_rep().list() for c in self._unramified_coords(a, f)
            ]
            return ans + [ZZ(0)] * (self.d - len(ans))
        if kind == "absolute eisenstein":
            v = x.valuation()
            if v > 0:
                # x = pi^v * u, and the precision of the unit u is at most the cap
                return list(
                    vector(ZZ, _coordinates(x.unit_part(), self.K)) * self._Rpi_power(v)
                )
        return _coordinates(x, self.K)

    def _unramified_coords(self, x, f):
        if x.is_zero():
            return [ZZ(0)] * f
        # x = p^v * poly(g)
        poly, v = x._flint_rep_abs()
        if v < 0:
            raise ValueError("Not integral")
        pv = self.p**v
        coeffs = poly.list()
        return [ZZ(c) * pv for c in coeffs] + [ZZ(0)] * (f - len(coeffs))

    def moduli(self, N):
        r"""
        The moduli of the coordinates of the elements of pi^N O_K.
        """
        return [self.p ** max(0, -((o - N) // self.e)) for o in self.offsets]

    def valuation(self, w, N):
        r"""
        Valuation of a vector of coordinates of elements (at most N).
        """
        p, e, d = self.p, self.e, self.d
        return min(
            [N]
            + [
                e * ZZ(c).valuation(p) + self.offsets[k % d]
                for k, c in enumerate(w)
                if c != 0
            ]
        )

    def element_valuations(self, w, N):
        r"""
        The valuations (at most N) of the elements whose coordinates are the
        consecutive blocks of d entries of w, as a list of python integers.
        """
        p, e, d, offsets = self.p, int(self.e), self.d, self.offsets
        N = int(N)
        w = [ZZ(c) for c in w]
        if d == 1:
            return [e * int(c.valuation(p)) if c else N for c in w]
        ans = []
        for k in range(0, len(w), d):
            v = N
            for c, o in zip(w[k : k + d], offsets):
                if c:
                    v = min(v, e * int(c.valuation(p)) + int(o))
            ans.append(v)
        return ans

    def element(self, c, N):
        K = self.K
        kind = self._kind
        c = [ZZ(o) for o in c]
        if kind == "Qp":
            return K(c[0]).add_bigoh(N)
        if kind == "unramified":
            return K(c).add_bigoh(N)
        if kind == "eisenstein over unramified":
            B = K.base_ring()
            f = self.d // self.e
            return K([B(c[i * f : (i + 1) * f]) for i in range(self.e)]).add_bigoh(N)
        return _from_coordinates(c, K).add_bigoh(N)


def ok_coordinates(K):
    r"""
    A new :class:`OKCoordinates` object of the p-adic field ``K`` (not cached: the caller keeps it).

    The old ``darmonpoints.padic_integers._ok_coordinates`` is the same constructor behind a per-field
    ``cached_function`` (module-level state, kept there for the old callers).

    EXAMPLES::

        sage: from darmonpoints.padic.integers import ok_coordinates
        sage: K = Qp(7, 10)
        sage: O = ok_coordinates(K); O.d, O.e, O.moduli(3)
        (1, 1, [343])
        sage: ok_coordinates(K) is O
        False
    """
    return _OKCoordinates(K)


def _ramification_data(K):
    p = K.prime()
    try:
        e = K.absolute_e()
    except AttributeError:
        e = K.ramification_index()
    return p, ZZ(e)


# Public names (aliases of the classes and functions above: same objects)
OKCoordinates = _OKCoordinates
IntegerOperator = _IntegerOperator
PrecisionTracker = _PrecisionTracker
integer_moebius_matrix = _integer_moebius_matrix
coordinates = _coordinates
from_coordinates = _from_coordinates
integral_basis = _integral_basis
ramification_data = _ramification_data
