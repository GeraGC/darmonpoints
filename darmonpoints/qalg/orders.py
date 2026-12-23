r"""
Orders of quaternion algebras: lattices with an algebra handle.

Successor of the order part of ``quatorder.QuaternionAlgebraPari`` (``maximal_order_matrix``, ``order_basis``,
``order_matrix_from_basis``, ``is_in_order``, ``eichler_order_matrix``, ``intersect_orders``; MAP row 354) and of
``ArithGroup_generic._get_basis_invmat``, ``_is_in_order``, ``_denominator``, ``_denominator_valuation``,
``_quaternion_to_list`` (row 78). An :class:`Order` is an integer matrix whose *columns* are coordinates in PARI's
maximal order basis (the convention of ``afuchinit``), together with its :class:`~darmonpoints.qalg.algebra.QuaternionAlgebra`.

Eichler orders are built by a cypari2 port of Aurel Page's ``eichler.gp`` (:mod:`darmonpoints.qalg._pari_alg`); the
local splittings it uses come from PARI's random generator, so :func:`eichler_order` seeds it (``seed``, default
from ``core.config`` ``qalg.seed``) and records the seed on the order. With PARI >= 2.19 the native
``algeichlerbasis`` can be used instead (``method="native"``; not available with PARI 2.17.2).

EXAMPLES::

    sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
    sage: from darmonpoints.qalg.orders import maximal_order, eichler_order
    sage: QA = QuaternionAlgebra(QQ, -1, 3)
    sage: O = eichler_order(QA, 5)
    sage: O.matrix.det(), O.level, O.seed, O.reduced_discriminant()
    (5, 5, 1, 30)
    sage: O.contains(O.basis()[2] * O.basis()[3]), O.eichler_level()
    (True, 5)
    sage: O <= maximal_order(QA), maximal_order(QA) <= O
    (True, False)
"""

from sage.arith.functions import lcm
from sage.libs.pari import pari
from sage.matrix.constructor import Matrix as matrix
from sage.modules.free_module import FreeModule
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ

from . import _pari_alg

__all__ = ["Order", "maximal_order", "eichler_order", "order_from_basis", "lattice_matrix", "default_seed"]


def default_seed(settings=None):
    r"""
    The seed for PARI's random choices in ``qalg``: ``settings.qalg.seed`` (default settings if ``None``).
    """
    if settings is None:
        from ..core.config import Settings

        settings = Settings()
    return settings.qalg.seed


class Order:
    r"""
    The lattice spanned by the columns of ``M`` (coordinates in the maximal order basis of ``algebra``; rational
    when the order is not inside PARI's maximal order, e.g. a stored order computed by Magma).

    ``level`` (an integer or an ideal of ``F``) is set by :func:`eichler_order` and means "Eichler order of this level
    by construction"; ``seed`` is the seed used for its random choices.

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import Order
        sage: QA = QuaternionAlgebra(QQ, -1, 3)
        sage: O = Order(QA, identity_matrix(ZZ, 4))
        sage: i, j, k = QA.B.gens()
        sage: O.contains(i), O.contains(i / 2), O.denominator(i / 6), O.denominator_valuation(i / 12, 2)
        (True, False, 6, 2)
    """

    def __init__(self, algebra, M, level=None, seed=None):
        self.algebra = algebra
        if M.base_ring() is not ZZ:
            M = matrix(QQ, M)
            # integral matrices (orders inside PARI's maximal order) are kept over ZZ, as the old Eichler matrices
            if all(c in ZZ for c in M.list()):
                M = M.change_ring(ZZ)
        if M.nrows() != algebra.dim or M.ncols() != algebra.dim or M.det() == 0:
            raise ValueError("an order is given by a nonsingular %s x %s rational matrix" % (algebra.dim, algebra.dim))
        self.matrix = M
        self.level = level
        self.seed = seed
        self._cache = {}

    def __repr__(self):
        return "Order of covolume %s (maximal order: 1) in %s" % (abs(self.matrix.det()), self.algebra)

    # lattice structure

    def basis(self):
        r"""
        The `\ZZ`-basis (elements of ``algebra.B``) given by the columns of the matrix.
        """
        if "basis" not in self._cache:
            self._cache["basis"] = [self.algebra.from_basis(c) for c in self.matrix.columns()]
        return list(self._cache["basis"])

    def hnf(self):
        r"""
        The canonical (echelon) basis matrix of the lattice, as columns: equal lattices have equal ``hnf()``.
        """
        if "hnf" not in self._cache:
            n = self.algebra.dim
            L = FreeModule(QQ, n).span(self.matrix.columns(), ZZ)
            self._cache["hnf"] = L.basis_matrix().transpose()
        return self._cache["hnf"]

    def __eq__(self, other):
        return isinstance(other, Order) and self.algebra is other.algebra and self.hnf() == other.hnf()

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash((id(self.algebra), tuple(self.hnf().list())))

    def __le__(self, other):
        r"""
        Inclusion of lattices.
        """
        return all(other.contains(x) for x in self.basis())

    def coordinates(self, x):
        r"""
        The coordinates (rational vector) of ``x`` in :meth:`basis`.
        """
        return self.matrix.solve_right(self.algebra.to_basis(x))

    def contains(self, x):
        return all(c in ZZ for c in self.coordinates(x))

    def denominator(self, x):
        r"""
        The least positive integer ``d`` with ``d * x`` in the order.
        """
        return lcm([ZZ(c.denominator()) for c in self.coordinates(x)] + [ZZ(1)])

    def denominator_valuation(self, x, l):
        return max(c.denominator().valuation(l) for c in self.coordinates(x))

    def basis_invmat(self):
        r"""
        The inverse of the matrix whose columns are the flat coordinates (:meth:`QuaternionAlgebra.flat_coordinates`)
        of :meth:`basis` (``ArithGroup_generic._get_basis_invmat``).
        """
        if "invmat" not in self._cache:
            n = self.algebra.dim
            rows = [self.algebra.flat_coordinates(o) for o in self.basis()]
            self._cache["invmat"] = matrix(QQ, n, n, rows).transpose().inverse()
        return self._cache["invmat"]

    def intersect(self, other):
        r"""
        The intersection of two orders of the same algebra (``quatorder.intersect_orders``: echelon basis).
        """
        n = self.algebra.dim
        V = FreeModule(QQ, n)
        L = V.span(self.matrix.columns(), ZZ).intersection(V.span(other.matrix.columns(), ZZ))
        return Order(self.algebra, L.basis_matrix().transpose())

    def is_order(self):
        r"""
        Whether the lattice contains 1 and is closed under multiplication (PARI ``algisorder`` plus the unit).
        """
        if not self.contains(self.algebra.B.one()):
            return False
        return _pari_alg.algisorder(self.algebra.A, pari(self.matrix))

    # invariants

    def reduced_discriminant(self):
        r"""
        The reduced discriminant: a positive integer over `\QQ`, an ideal of ``F`` otherwise
        (`\mathrm{disc}(A) \cdot` level, PARI ``algorderlevel``).
        """
        if "disc" not in self._cache:
            QA = self.algebra
            if QA.F is QQ:
                basis = self.basis()
                T = matrix(QQ, 4, 4, [(x * y).reduced_trace() for x in basis for y in basis])
                d = T.det().abs()
                r = d.sqrt()
                if r not in ZZ:
                    raise ArithmeticError("the trace form has non-square determinant %s" % d)
                self._cache["disc"] = ZZ(r)
            else:
                lev = _pari_alg.algorderlevel(QA.A, pari(self.matrix))
                lev = QA.F.ideal([QA.pari_to_F(pari.nfbasistoalg(QA.nf, c)) for c in pari.idealtwoelt(QA.nf, lev)])
                self._cache["disc"] = QA.discriminant() * lev
        return self._cache["disc"]

    def eichler_level(self):
        if "eichler_level" not in self._cache:
            self._cache["eichler_level"] = self._eichler_level()
        return self._cache["eichler_level"]

    def _eichler_level(self):
        r"""
        The level `N` if the order is an Eichler order, else ``None``.

        An order built by :func:`eichler_order` has its level. Otherwise the order is Eichler of level `N` when
        it is an order whose reduced discriminant is `D N` with `D N` squarefree (and `N` prime to the
        discriminant `D` of the algebra): such an order is hereditary, so maximal at the primes dividing `D` and
        Eichler of level `\ell` at each `\ell \mid N` (Voight, Quaternion algebras, 23.3.18 and 23.4.3).
        Non-squarefree levels are only known by construction.
        """
        if self.level is not None:
            return self.level
        QA = self.algebra
        if not self.is_order():
            return None
        disc = self.reduced_discriminant()
        D = QA.discriminant()
        if QA.F is QQ:
            if disc % D != 0:
                return None
            N = ZZ(disc // D)
            if not (ZZ(disc).is_squarefree() and N.gcd(D) == 1):
                return None
            return N
        Nid = disc / QA.F.ideal(D)
        if not Nid.is_integral():
            return None
        if any(e > 1 for _, e in QA.F.ideal(disc).factor()):
            return None
        return Nid

    def normalizes(self, x):
        r"""
        Whether ``x`` (invertible) normalizes the order: `x O x^{-1} = O`.
        """
        xinv = x**-1
        conj = order_from_basis(self.algebra, [x * o * xinv for o in self.basis()])
        return conj == self


def maximal_order(algebra):
    r"""
    PARI's maximal order (identity matrix).
    """
    return Order(algebra, matrix(ZZ, algebra.dim, algebra.dim, 1), level=1 if algebra.F is QQ else algebra.F.ideal(1))


def lattice_matrix(algebra, elements):
    r"""
    The echelon matrix (rational, columns in the maximal order basis) of the lattice spanned by ``elements``
    (``quatorder.order_matrix_from_basis``, which also served for ideals).
    """
    n = algebra.dim
    rows = [algebra.to_basis(x) for x in elements]
    return FreeModule(QQ, n).span(rows, ZZ).basis_matrix().transpose()


def order_from_basis(algebra, basis):
    r"""
    The lattice spanned by ``basis`` (elements of ``algebra.B``), with its echelon matrix
    (``quatorder.order_matrix_from_basis``).

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import order_from_basis, eichler_order
        sage: QA = QuaternionAlgebra(QQ, 6, 5)
        sage: O = eichler_order(QA, 5)
        sage: order_from_basis(QA, O.basis()) == O
        True
    """
    n = algebra.dim
    M = lattice_matrix(algebra, basis)
    if M.ncols() != n:
        raise ValueError("the elements do not span a full lattice")
    return Order(algebra, M)


def _pari_ideal(algebra, N):
    if algebra.F is QQ:
        return pari.idealhnf(algebra.nf, ZZ(N))
    N = algebra.F.ideal(N)
    gens = [algebra.F_to_pari(g) for g in N.gens()]
    I = pari.idealhnf(algebra.nf, gens[0])
    for g in gens[1:]:
        I = pari.idealadd(algebra.nf, I, g)
    return I


def eichler_order(algebra, N, seed=None, method="vendored", settings=None):
    r"""
    An Eichler order of level ``N`` (prime to the discriminant) inside the maximal order: the intersection, over the
    prime powers `\mathfrak{p}^e \| N`, of the orders of level `\mathfrak{p}^e` (``quatorder.eichler_order_matrix``).

    The order depends on random choices of PARI; they are made with PARI's generator seeded by ``seed`` (default
    ``core.config`` ``qalg.seed``), which is restored afterwards. ``method="native"`` uses PARI's
    ``algeichlerbasis`` (PARI >= 2.19 only).

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: QA = QuaternionAlgebra(QQ, 6, 5)
        sage: O = eichler_order(QA, 35, seed=3)
        sage: O.matrix.det(), O.reduced_discriminant(), O.seed
        (35, 210, 3)
        sage: O == eichler_order(QA, 35, seed=3)
        True
        sage: eichler_order(QA, 3)
        Traceback (most recent call last):
        ...
        ValueError: the level 3 is not prime to the discriminant 6
    """
    if seed is None:
        seed = default_seed(settings)
    F = algebra.F
    D = algebra.discriminant()
    if F is QQ:
        N = ZZ(N)
        if N <= 0 or N.gcd(D) != 1:
            raise ValueError("the level %s is not prime to the discriminant %s" % (N, D))
    else:
        N = F.ideal(N)
        if N + F.ideal(D) != F.ideal(1):
            raise ValueError("the level %s is not prime to the discriminant %s" % (N, D))
    n = algebra.dim
    if method == "native":
        if not _pari_alg.has_algeichlerbasis():
            raise NotImplementedError("algeichlerbasis needs PARI >= 2.19 (this is PARI %s)" % (pari.version(),))
        with _pari_alg.pari_seed(seed):
            Mp = pari.algeichlerbasis(algebra.A, _pari_ideal(algebra, N))
        M = matrix(ZZ, n, n, [[ZZ(Mp[j][i]) for j in range(n)] for i in range(n)])
        return Order(algebra, FreeModule(QQ, n).span(M.columns(), ZZ).basis_matrix().transpose(), level=N, seed=seed)
    if method != "vendored":
        raise ValueError("unknown method %r" % method)
    O = maximal_order(algebra)
    # the HNF of the level is canonical; it is computed before seeding, because Sage computes (and caches) data of
    # its ideals with the same PARI generator, so the old code depended on Sage's caches over number fields.
    # One seeded block for the factorization and all the primes, as the old code consumed the generator.
    I = _pari_ideal(algebra, N)
    with _pari_alg.pari_seed(seed):
        fact = pari.idealfactor(algebra.nf, I)
        for pr, e in zip(fact[0], fact[1]):
            Mp = _pari_alg.eichler_prime_power(algebra.A, pr, e)
            Mp = matrix(ZZ, n, n, [[ZZ(Mp[j][i]) for j in range(n)] for i in range(n)])
            O = O.intersect(Order(algebra, Mp))
    return Order(algebra, O.matrix, level=N, seed=seed)
