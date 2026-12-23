r"""
Quaternion algebras `B = (a, b)_F` with their PARI counterpart (``alginit``).

Successor of the conversion part of ``quatorder.QuaternionAlgebraPari`` (MAP row 353) and of
``util.conjugate_quaternion_over_base`` (row 428). Coordinates are taken in the `\ZZ`-basis of the maximal order
stored by PARI (``Omax_basis``); orders are lattices given by integer matrices whose columns are such coordinates
(see :mod:`darmonpoints.qalg.orders`).

EXAMPLES::

    sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
    sage: QA = QuaternionAlgebra(QQ, -1, 3)
    sage: QA
    Quaternion algebra (-1, 3) over Rational Field (PARI)
    sage: QA.discriminant(), QA.ramified_primes(), QA.is_definite()
    (6, [2, 3], False)
    sage: i, j, k = QA.B.gens()
    sage: QA.from_basis(QA.to_basis(i + 2 * k)) == i + 2 * k
    True
"""

from sage.algebras.quatalg.quaternion_algebra import QuaternionAlgebra as _SageQuaternionAlgebra
from sage.libs.pari import pari
from sage.matrix.constructor import Matrix as matrix
from sage.modules.free_module_element import free_module_element as vector
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ
from sage.rings.real_mpfr import RealField

from . import _pari_alg

__all__ = ["QuaternionAlgebra", "conjugate_over_base"]


class QuaternionAlgebra:
    r"""
    The quaternion algebra `(a, b)_F` and its PARI data.

    INPUT:

    - ``F`` -- ``QQ`` or a number field defined by a monic integral polynomial
    - ``a``, ``b`` -- nonzero elements of ``F``, ``a`` not a square
    - ``seed`` -- seed of PARI's random generator for ``alginit`` (default ``core.config`` ``qalg.seed``):
      ``alginit`` makes random choices, so the maximal order it returns (and the coordinates of everything in its
      basis) depends on the generator; ``quatorder.QuaternionAlgebraPari`` used whatever state PARI was in. The
      generator is restored afterwards; the seed is recorded as ``seed``.

    Attributes: ``F``, ``B`` (Sage quaternion algebra), ``nf`` and ``A`` (PARI ``nfinit`` / ``alginit``),
    ``degree`` (of ``F``), ``dim`` (`4 [F:\QQ]`), ``Omax_basis`` (the `\ZZ`-basis of PARI's maximal order).
    Per-object caches only (no module state).

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: F.<w> = NumberField(x^2 - x - 9)
        sage: QA = QuaternionAlgebra(F, -1, -4*w + 9)
        sage: QA.dim, len(QA.Omax_basis), QA.discriminant()
        (8, 8, Fractional ideal (w - 5))
        sage: QuaternionAlgebra(NumberField(2*x^2 - 1, 'c'), -1, -1)
        Traceback (most recent call last):
        ...
        NotImplementedError: The base field must be defined by a monic integral polynomial
    """

    def __init__(self, F, a, b, seed=None, settings=None):
        if seed is None:
            if settings is None:
                from ..core.config import Settings

                settings = Settings()
            seed = settings.qalg.seed
        self.seed = seed
        self._cache = {}
        self.F = F
        a, b = F(a), F(b)
        self.B = _SageQuaternionAlgebra(F, a, b)
        self.degree = 1 if F is QQ else F.degree()
        if F is QQ:
            nfpol = pari("y")
        else:
            f = F.defining_polynomial()
            if not (f.is_monic() and all(c in ZZ for c in f.list())):
                raise NotImplementedError("The base field must be defined by a monic integral polynomial")
            nfpol = pari(f.change_ring(QQ)).subst(f.variable_name(), "y")
        with _pari_alg.pari_seed(seed):
            self.nf = pari.nfinit(nfpol)
            self.A = pari.alginit(self.nf, [self.F_to_pari(a), self.F_to_pari(b)])
        ab = _pari_alg.algab(self.A)
        if self.pari_to_F(ab[0]) != a or self.pari_to_F(ab[1]) != b:
            raise RuntimeError("PARI changed the Hilbert symbol presentation")
        n = 4 * self.degree
        self.dim = n
        self.Omax_basis = [
            self.B([self.pari_to_F(c) for c in _pari_alg.algbasisto1ijk(self.A, pari.matid(n)[i])]) for i in range(n)
        ]
        self._Omax_mat = matrix(QQ, n, n, [self.flat_coordinates(o) for o in self.Omax_basis])
        self._Omax_mat_inv = self._Omax_mat.inverse()

    def __repr__(self):
        return "Quaternion algebra (%s, %s) over %s (PARI)" % (self.B.invariants() + (self.F,))

    # Conversions

    def F_to_pari(self, x):
        r"""
        ``x`` in ``F`` as a PARI rational or polynomial in ``y``.
        """
        x = self.F(x)
        if self.F is QQ:
            return pari(QQ(x))
        return pari(x.polynomial("y"))

    def pari_to_F(self, z):
        r"""
        A PARI rational, polynomial or polmod in ``y`` as an element of ``F``.
        """
        z = pari(z)
        if z.type() == "t_POLMOD":
            z = z.lift()
        if z.type() == "t_POL":
            coeffs = [QQ(c) for c in z.Vecrev()]
            if self.F is QQ:
                if len(coeffs) > 1:
                    raise ValueError("%s is not a rational number" % z)
                return QQ(coeffs[0]) if coeffs else QQ(0)
            coeffs += [0] * (self.degree - len(coeffs))
            return self.F(coeffs)
        return self.F(QQ(z))

    def coords(self, z):
        r"""
        The coordinates of ``z`` in ``F`` (power basis).
        """
        z = self.F(z)
        return [QQ(z)] if self.F is QQ else list(z.list())

    def flat_coordinates(self, x):
        r"""
        The rational coordinates of ``x`` in the basis `1, i, j, k` (each in the power basis of ``F``).
        """
        x = self.B(x)
        if self.F is QQ:
            return [QQ(o) for o in x.coefficient_tuple()]
        return [u for o in x.coefficient_tuple() for u in o.list()]

    def to_basis(self, x):
        r"""
        The coordinates of ``x`` in ``Omax_basis`` (a rational vector).
        """
        return vector(QQ, self.flat_coordinates(x)) * self._Omax_mat_inv

    def to_pari(self, x):
        r"""
        ``x`` in basis form (PARI column).
        """
        return pari(list(self.to_basis(x))).Col()

    def from_basis(self, v):
        r"""
        The element with coordinates ``v`` in ``Omax_basis``.
        """
        return sum((QQ(c) * o for c, o in zip(v, self.Omax_basis)), self.B(0))

    def from_pari(self, v):
        r"""
        The element with basis form ``v``.
        """
        return self.from_basis([QQ(c) for c in v])

    # Invariants

    def invariants(self):
        return self.B.invariants()

    def ramified_primes(self):
        r"""
        The finite ramified primes (integers over `\QQ`, ideals of ``F`` otherwise), sorted as Sage does.
        """
        if "ramified_primes" not in self._cache:
            self._cache["ramified_primes"] = list(self.B.ramified_primes())
        return list(self._cache["ramified_primes"])

    def discriminant(self):
        if "discriminant" not in self._cache:
            self._cache["discriminant"] = self.B.discriminant()
        return self._cache["discriminant"]

    def real_places(self, prec=53):
        r"""
        The real embeddings of ``F`` with precision ``prec``, in PARI's order (increasing roots).
        """
        key = ("real_places", prec)
        if key not in self._cache:
            RR = RealField(prec)
            if self.F is QQ:
                ans = [QQ.hom(RR)]
            else:
                roots = sorted(self.F.defining_polynomial().roots(RR, multiplicities=False))
                ans = [self.F.hom([r], check=False) for r in roots]
            self._cache[key] = ans
        return self._cache[key]

    def ramified_real_places(self, prec=53):
        r"""
        The real places of ``F`` (as in :meth:`real_places`) where the algebra ramifies.
        """
        a, b = self.invariants()
        return [s for s in self.real_places(prec) if s(a) < 0 and s(b) < 0]

    def is_definite(self):
        r"""
        Whether the algebra ramifies at every real place (and ``F`` is totally real).
        """
        if self.F is not QQ and self.F.signature()[1] > 0:
            return False
        return len(self.ramified_real_places()) == len(self.real_places())


def conjugate_over_base(q):
    r"""
    The conjugate of the quaternion ``q`` under the nontrivial automorphism of a quadratic base field (``q`` itself
    over `\QQ`); successor of ``util.conjugate_quaternion_over_base``.

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import conjugate_over_base
        sage: F.<r> = QuadraticField(5)
        sage: B.<i, j, k> = QuaternionAlgebra(F, -1, -1)
        sage: conjugate_over_base(r + i - r * k)
        -r + i + r*k
        sage: conjugate_over_base(QuaternionAlgebra(QQ, -1, -1)([1, 2, 3, 4]))
        1 + 2*i + 3*j + 4*k
        sage: conjugate_over_base(QuaternionAlgebra(NumberField(x^3 - 2, 'c'), -1, -1).one())
        Traceback (most recent call last):
        ...
        NotImplementedError: only base fields of degree at most 2
    """
    v = q.coefficient_tuple()
    B = q.parent()
    F = B.base_ring()
    deg = F.degree()
    if deg == 1:
        return q
    if deg > 2:
        raise NotImplementedError("only base fields of degree at most 2")
    return B([F(o).trace() - o for o in v])
