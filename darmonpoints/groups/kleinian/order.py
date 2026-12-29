r"""
The arithmetic input of the Kleinian algorithm and the embedding of an order into `M_2(\mathbb{H})` (WP 2b):
port of ``kleinian.KleinianOrderData``, ``_Embedding``, ``cmatrix_to_ball``, ``isometric_sphere``, ``reduce_point``,
``reduce_element`` and of ``ArithGroup_nf_kleinian._kleinian_order_data`` (arithgroup.py:3102-3152).

:class:`OrderData` describes an order in a quaternion algebra `B` over a number field with exactly one complex place,
ramified at all the real places, by a `\ZZ`-basis and a membership test (and, for a non-maximal order, the data of a
maximal order containing it). :func:`order_data` builds it from the group's inputs as the old group did. An
:class:`Embedding` holds a :class:`~.geometry.Context` and runs every method in its precision.

EXAMPLES:

The order data of the maximal order of the matrix algebra over `\QQ(i)` (level 1)::

    sage: from darmonpoints.groups.kleinian.order import order_data
    sage: F.<w> = NumberField(x^2 + 1)
    sage: B = QuaternionAlgebra(F, 1, 1)
    sage: i, j, k = B.gens()
    sage: basis = [w^e * o for o in [(1 + i)/2, (j + k)/2, (j - k)/2, (1 - i)/2] for e in range(2)]
    sage: data = order_data(B, basis, lambda x: True, F.ideal(1))
    sage: data.is_maximal(), data.discriminant_norm(), data.ramified_primes_norms()
    (True, 1, [])
"""

from functools import partial

import gmpy2
from gmpy2 import mpc, mpfr
from sage.matrix.constructor import matrix
from sage.modules.free_module_element import vector
from sage.rings.complex_mpfr import ComplexField
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ

from .geometry.context import with_ctx, with_self_ctx
from .geometry.quat import (
    action,
    mmul,
    point,
    qadd,
    qconj,
    qinv,
    qmul,
    qscal,
    qsub,
    qzero,
    sqrnorm,
)
from .geometry.spheres import Sphere, _key, delta_dist

__all__ = [
    "OrderData",
    "order_data",
    "Embedding",
    "cmatrix_to_ball",
    "isometric_sphere",
    "reduce_point",
    "reduce_element",
]


class OrderData:
    r"""
    An order in a quaternion algebra over a number field with exactly one
    complex place, ramified at all the real places.

    INPUT:

    - ``B`` -- the quaternion algebra (``B.invariants() == (a, b)``)
    - ``basis`` -- a `\ZZ`-basis of the order (elements of ``B``)
    - ``contains`` -- a function testing membership in the order
    - ``maximal`` -- optional :class:`OrderData` of a maximal order
      containing this one (needed when the order is not maximal)
    - ``center`` -- the point of upper half space (``[x, y, t]``) used to
      conjugate (default as in Page's code)
    - ``vC`` -- the complex place (default: the one with positive imaginary
      part on the generator of ``F``)

    ``ValueError`` if the base field has not exactly one complex place or ``B`` is not ramified at every real place.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.order import OrderData
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, -1, -1)
        sage: D = OrderData(B, [B(1), B.gen(0), B.gen(1), B.gen(2)], lambda x: True)
        sage: D.center, D.is_maximal()
        ([1/3, -1/2, 17/5], True)
        sage: OrderData(QuaternionAlgebra(F, 1, 1), [], None).B.invariants()
        (1, 1)
        sage: G.<u> = NumberField(x^2 - 2)
        sage: OrderData(QuaternionAlgebra(G, -1, -1), [], None)
        Traceback (most recent call last):
        ...
        ValueError: The base field must have exactly one complex place
    """

    def __init__(
        self, B, basis, contains, maximal=None, center=None, vC=None, discriminant=None
    ):
        self.B = B
        self.F = B.base_ring()
        self.basis = list(basis)
        self.contains = contains
        self.maximal = maximal
        if center is None:
            center = [QQ(1) / 3, QQ(-1) / 2, QQ(17) / 5]
        self.center = [QQ(c) for c in center[:3]]
        self._vC = vC
        self._discriminant = discriminant
        F = self.F
        if F.signature()[1] != 1:
            raise ValueError("The base field must have exactly one complex place")
        a, b = B.invariants()
        if any(v(a) > 0 or v(b) > 0 for v in F.real_embeddings()):
            raise ValueError("The algebra must be ramified at all the real places")

    def complex_place(self, bits):
        r"""
        The complex embedding of the base field used (``vC`` if given, otherwise the first embedding into
        ``ComplexField(bits)`` with positive imaginary part on the generator).

        EXAMPLES::

            sage: from darmonpoints.groups.kleinian.order import OrderData
            sage: F.<w> = NumberField(x^2 + 1)
            sage: B = QuaternionAlgebra(F, -1, -1)
            sage: D = OrderData(B, [], None)
            sage: D.complex_place(60)(w)
            1.0000000000000000*I
        """
        CC = ComplexField(bits)
        if self._vC is not None:
            return self._vC
        embs = [v for v in self.F.embeddings(CC) if v(self.F.gen()).imag() > 0]
        return embs[0]

    def discriminant_norm(self):
        r"""
        The norm of the discriminant of the algebra (or the given ``discriminant``).

        EXAMPLES::

            sage: from darmonpoints.groups.kleinian.order import OrderData
            sage: F.<w> = NumberField(x^2 + 1)
            sage: OrderData(QuaternionAlgebra(F, 1, 1), [], None).discriminant_norm()
            1
        """
        if self._discriminant is not None:
            return ZZ(self._discriminant)
        D = self.B.discriminant()
        return ZZ(D.norm()) if hasattr(D, "norm") else ZZ(D)

    def ramified_primes_norms(self):
        r"""
        The norms of the finite primes ramified in the algebra.

        EXAMPLES::

            sage: from darmonpoints.groups.kleinian.order import OrderData
            sage: F.<w> = NumberField(x^2 - x + 2)
            sage: B = QuaternionAlgebra(F, -4*w - 1, 12*w - 33)
            sage: OrderData(B, [], None).ramified_primes_norms()
            [2, 2]
        """
        D = self.B.discriminant()
        return [ZZ(P.norm()) for P, _ in self.F.ideal(D).factor()]

    def is_maximal(self):
        r"""
        Whether no maximal order was given (the order is then taken to be maximal).

        EXAMPLES::

            sage: from darmonpoints.groups.kleinian.order import OrderData
            sage: F.<w> = NumberField(x^2 + 1)
            sage: D = OrderData(QuaternionAlgebra(F, 1, 1), [], None)
            sage: D.is_maximal(), OrderData(D.B, [], None, maximal=D).is_maximal()
            (True, False)
        """
        return self.maximal is None


class _InBasisLattice:
    r"""
    Membership in the `\ZZ`-lattice whose basis has inverse coordinate matrix ``Minv`` (a class, so that it pickles).

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.order import _InBasisLattice
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, -1, -1)
        sage: f = loads(dumps(_InBasisLattice(identity_matrix(QQ, 8))))
        sage: f(B(w)), f(B(w / 2))
        (True, False)
    """

    def __init__(self, Minv):
        self.Minv = Minv

    def __call__(self, x):
        v = self.Minv * vector(QQ, [u for o in x.coefficient_tuple() for u in o.list()])
        return all(c in ZZ for c in v)


def order_data(B, basis, contains, level, QA=None, O_mat=None, center=None):
    r"""
    The :class:`OrderData` of the order with `\ZZ`-basis ``basis`` and membership test ``contains`` of the group of
    level ``level`` (port of ``ArithGroup_nf_kleinian._kleinian_order_data``, arithgroup.py:3102-3152), with the data
    of a maximal order containing it when the order is not maximal:

    - ``QA`` given (a quaternion algebra with PARI data: ``maximal_order_matrix()``, ``order_basis(M)``,
      ``is_in_order(M, x)``; and ``O_mat`` the matrix of the order in the basis of PARI's maximal order): the maximal
      order is PARI's, and the order is maximal iff ``|det(O_mat)| = 1``;
    - ``QA=None``: `B = M_2(F)` (``B.invariants() == (1, 1)``) with the standard maximal order spanned by
      `F.gen()^e \cdot o`, `o` in `(1 \pm i)/2, (j \pm k)/2` (this is a basis of the maximal order only when
      `\ZZ[F.gen()] = O_F`), and the order is maximal iff ``level`` is the unit ideal.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.order import order_data
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, 1, 1)
        sage: i, j, k = B.gens()
        sage: basis = [w^e * o for o in [(1 + i)/2, (j + k)/2, (3/2) * (j - k), (1 - i)/2] for e in range(2)]
        sage: D = order_data(B, basis, lambda x: True, F.ideal(3))   # level 3: not maximal
        sage: D.is_maximal(), D.maximal.is_maximal(), len(D.maximal.basis)
        (False, True, 8)
        sage: [D.maximal.contains(o) for o in D.maximal.basis[:2]], D.maximal.contains(B(1/3)), D.maximal.contains(B(i/2))
        ([True, True], False, False)
    """
    F = B.base_ring()
    if QA is not None:
        Mmax = QA.maximal_order_matrix()
        if O_mat.det().abs() == 1:
            maximal = None
        else:
            maximal = OrderData(
                B,
                QA.order_basis(Mmax),
                partial(QA.is_in_order, Mmax),  # not a lambda: the data is pickled with the group
                center=center,
            )
    else:
        # B = M_2(F) with the standard maximal order
        i, j, k = B.gens()
        r = F.gen()
        basis_max = [
            r**e * o
            for o in [(1 + i) / 2, (j + k) / 2, (j - k) / 2, (1 - i) / 2]
            for e in range(F.degree())
        ]
        if level == F.ideal(1):
            maximal = None
        else:
            Mmat = matrix(
                QQ,
                [
                    [u for o in x.coefficient_tuple() for u in o.list()]
                    for x in basis_max
                ],
            ).transpose()
            Mmatinv = Mmat.inverse()

            maximal = OrderData(B, basis_max, _InBasisLattice(Mmatinv), center=center)
    return OrderData(B, basis, contains, maximal=maximal, center=center)


class Embedding:
    r"""
    The map from the order to `M_2(\mathbb{H})` (Page's ``KleinianInjection``), at the precision of ``ctx``.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.order import OrderData, Embedding
        sage: from darmonpoints.groups.kleinian.geometry import Context
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, 1, 1)
        sage: emb = Embedding(Context(20), OrderData(B, [], None))
        sage: m = emb.matrix(B(1))
        sage: [float(c) for q in m for c in q]
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    """

    def __init__(self, ctx, data):
        self.ctx = ctx
        self.data = data
        with ctx.local():
            self._init(ctx, data)

    def _init(self, ctx, data):
        bits = ctx.bits
        CC = ComplexField(bits)
        self.vC = data.complex_place(bits)
        a, b = data.B.invariants()
        sa = CC(self.vC(a)).sqrt()
        bb = CC(self.vC(b))
        self.sa = self._c(sa)
        self.bb = self._c(bb)
        self.bsa = self.bb * self.sa
        x, y, t = (
            ctx.R(c)
            for c in [QQ(data.center[0]), QQ(data.center[1]), QQ(data.center[2])]
        )
        aa = mpc(x, y)
        st = gmpy2.sqrt(t)
        self.P = (mpc(st), aa / st, mpc(0), mpc(1 / st))
        self.Pinv = (mpc(1 / st), -aa / st, mpc(0), mpc(st))
        self.real_places = [v for v in data.F.real_embeddings(prec=bits)]
        self._cache = {}

    @staticmethod
    def _c(z):
        return mpc(mpfr(z.real()), mpfr(z.imag()))

    def _cf(self, x):
        return self._c(self.vC(x))

    @with_self_ctx
    def complex_matrix(self, x, normalize):
        r"""
        The complex matrix (upper half space) of ``x``, conjugated by the centre; with ``normalize`` and
        `\mathrm{nrd}(x) \ne 1` scaled to determinant 1.

        EXAMPLES::

            sage: from darmonpoints.groups.kleinian.order import OrderData, Embedding
            sage: from darmonpoints.groups.kleinian.geometry import Context
            sage: F.<w> = NumberField(x^2 + 1)
            sage: B = QuaternionAlgebra(F, 1, 1)
            sage: emb = Embedding(Context(20), OrderData(B, [], None))
            sage: m = emb.complex_matrix(B(1), True)
            sage: abs(m[0] * m[3] - m[1] * m[2] - 1) < 1e-15
            True
        """
        c = [self._cf(o) for o in x.coefficient_tuple()]
        x1, x2, x3, x4 = c
        M = (
            x1 + x2 * self.sa,
            x3 + x4 * self.sa,
            x3 * self.bb - x4 * self.bsa,
            x1 - x2 * self.sa,
        )
        m = _cmul(_cmul(self.Pinv, M), self.P)
        if normalize and x.reduced_norm() != 1:
            det = m[0] * m[3] - m[1] * m[2]
            s = 1 / gmpy2.sqrt(det)
            m = tuple(s * o for o in m)
        return m

    @with_self_ctx
    def matrix(self, x, normalize=True):
        r"""
        The matrix in `M_2(\mathbb{H})` of ``x`` acting on the unit ball (cached per ``(x, normalize)``).

        EXAMPLES::

            sage: from darmonpoints.groups.kleinian.order import OrderData, Embedding
            sage: from darmonpoints.groups.kleinian.geometry import Context
            sage: F.<w> = NumberField(x^2 + 1)
            sage: B = QuaternionAlgebra(F, 1, 1)
            sage: emb = Embedding(Context(20), OrderData(B, [], None))
            sage: emb.matrix(B(2)) is emb.matrix(B(2))
            True
        """
        key = (_key(x), normalize)
        try:
            return self._cache[key]
        except KeyError:
            pass
        m = self.complex_matrix(x, normalize)
        ans = cmatrix_to_ball(m)
        if len(self._cache) < 100000:
            self._cache[key] = ans
        return ans


def _cmul(m, n):
    return (
        m[0] * n[0] + m[1] * n[2],
        m[0] * n[1] + m[1] * n[3],
        m[2] * n[0] + m[3] * n[2],
        m[2] * n[1] + m[3] * n[3],
    )


def cmatrix_to_ball(m):
    r"""
    Convert a complex 2x2 matrix acting on upper half space into the
    corresponding matrix over the quaternions acting on the unit ball (ambient precision).

    EXAMPLES::

        sage: from gmpy2 import mpc
        sage: from darmonpoints.groups.kleinian.order import cmatrix_to_ball
        sage: A, B, C, D = cmatrix_to_ball((mpc(1), mpc(0), mpc(0), mpc(1)))
        sage: [float(c) for c in A], [float(c) for c in B]
        ([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
    """
    z = mpfr(0)
    j = (z, z, mpfr(1), z)
    a, b, c, d = ((o.real, o.imag, z, z) for o in m)
    half = mpfr(1) / 2
    A = qscal(half, qadd(qadd(a, qconj(d)), qmul(qsub(b, qconj(c)), j)))
    B = qscal(half, qadd(qadd(b, qconj(c)), qmul(qsub(a, qconj(d)), j)))
    C = qscal(half, qadd(qadd(c, qconj(b)), qmul(qsub(d, qconj(a)), j)))
    D = qscal(half, qadd(qadd(d, qconj(a)), qmul(qsub(c, qconj(b)), j)))
    return (A, B, C, D)


@with_self_ctx
def isometric_sphere(emb, g):
    r"""
    The isometric sphere of the element ``g`` (a :class:`~.geometry.Sphere` with ``g`` and its ball matrix);
    ``ValueError`` if ``g`` fixes infinity.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.order import OrderData, Embedding, isometric_sphere
        sage: from darmonpoints.groups.kleinian.geometry import Context
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, 1, 1)
        sage: emb = Embedding(Context(20), OrderData(B, [], None))
        sage: isometric_sphere(emb, B(1))
        Traceback (most recent call last):
        ...
        ValueError: This element has no isometric sphere.
    """
    m = emb.matrix(g)
    C, D = m[2], m[3]
    n = sqrnorm(C)
    if n <= 0:
        raise ValueError("This element has no isometric sphere.")
    center = point(qscal(-1, qmul(qinv(C), D)))
    return Sphere(center, 1 / gmpy2.sqrt(n), g, m)


@with_ctx
def reduce_point(ctx, emb, z, boundary, word=True, evaluate=True):
    r"""
    Reduce ``z`` into the exterior domain with faces ``boundary``.
    Returns ``(z', deltaword, delta, length)`` with ``z' = delta * z``.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.basis import normalized_basis
        sage: from darmonpoints.groups.kleinian.order import order_data, reduce_point
        sage: from darmonpoints.groups.kleinian.geometry import qzero
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, 1, 1); i, j, k = B.gens()
        sage: basis = [w^e * o for o in [(1 + i)/2, (j + k)/2, (j - k)/2, (1 - i)/2] for e in range(2)]
        sage: res = normalized_basis(order_data(B, basis, lambda x: True, F.ideal(1)), pr=20, seed=1)
        sage: ctx, emb, faces = res['ctx'], res['embedding'], res['faces']
        sage: z, word, delta, length = reduce_point(ctx, emb, qzero(), faces)   # 0 is in the domain
        sage: word, delta, length
        ([], 1, 0)
    """
    B = boundary[0].g.parent()
    eps12 = ctx.eps12
    deltaword = []
    delta = B.one()
    length = 0
    while True:
        i0 = None
        d = mpfr(1)
        for i, S in enumerate(boundary):
            d1 = sqrnorm(qsub(z, S.center)) / S.radius**2
            if d >= (1 + eps12) * d1:
                d = d1
                i0 = i
        if i0 is None:
            break
        S = boundary[i0]
        z = action(ctx, S.matrix, z)
        if word:
            deltaword.append(i0)
        if evaluate:
            delta = S.g * delta
        length += 1
        g = S.g
        if not word and g.reduced_trace() ** 2 == 4 * g.reduced_norm():
            gg = g
            zz = z
            while True:
                z = zz
                gg = gg**2
                zz = action(ctx, emb.matrix(gg), z)
                delta = gg * delta
                if delta_dist(z, qzero()) <= (1 + eps12) * delta_dist(zz, qzero()):
                    break
            delta = gg**-1 * delta
    deltaword.reverse()
    return z, deltaword, delta, length


@with_ctx
def reduce_element(ctx, emb, gamma, boundary, z=None, word=True, evaluate=True):
    r"""
    Reduce the point ``gamma * z`` (``z = 0`` by default) into the exterior domain: returns
    ``(deltaword, delta, z1, length)``.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.basis import normalized_basis
        sage: from darmonpoints.groups.kleinian.order import order_data, reduce_element
        sage: from darmonpoints.groups.kleinian.geometry import sqrnorm
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, 1, 1); i, j, k = B.gens()
        sage: basis = [w^e * o for o in [(1 + i)/2, (j + k)/2, (j - k)/2, (1 - i)/2] for e in range(2)]
        sage: res = normalized_basis(order_data(B, basis, lambda x: True, F.ideal(1)), pr=20, seed=1)
        sage: ctx, emb, faces = res['ctx'], res['embedding'], res['faces']
        sage: g = faces[0].g
        sage: deltaword, delta, z1, length = reduce_element(ctx, emb, g, faces)   # g * 0 goes back to 0
        sage: sqrnorm(z1) < ctx.eps12
        True
    """
    if z is None:
        z = qzero()
    z0 = action(ctx, emb.matrix(gamma), z)
    z1, deltaword, delta, length = reduce_point(ctx, emb, z0, boundary, word, evaluate)
    return deltaword, delta, z1, length
