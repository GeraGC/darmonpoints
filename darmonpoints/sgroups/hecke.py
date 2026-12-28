r"""
Hecke data of the S-arithmetic group (WP 2c).

Part i: :func:`up_reps` (the `U_p` representatives). Part ii:

- the Hecke representatives and data of the arithmetic groups are in :mod:`darmonpoints.groups.hecke_reps`
  (``hecke_reps``, ``hecke_data``, ``hecke_ti``; re-exported here);
- the stored Hecke representatives (:func:`install_stored_hecke_reps`, with the ``_stored_hecke_g0_hints`` seeding of
  ``Gpn``) and their checks (:func:`validate_hecke_reps`);
- :func:`up_reps_local` (the local images of the `U_p` representatives; MAP row 162, old
  ``cohomology_arithmetic.get_Up_reps_local``);
- the pure helpers of level-computations ``hecke_killers`` that need no GP session (MAP rows 471-472, 532, 654):
  :func:`same_coset`, :func:`check_coset_reps`, :func:`normalises`, :func:`atkin_lehner_rep`, :func:`orbit_reps_U`,
  :func:`elements_of_norm_p` (native: the conjugates of the Hecke representatives, see its docstring);
- :func:`abelianization_hecke_matrix`, the matrix of `T_\ell` on the free part of `G^{ab}`. **Superseded by
  ``coh.hecke`` (Stage 3, WP 3a)**; it exists so that the Stage 2 exit (Hecke characteristic polynomials on the
  abelianization of the stored groups) is measurable without ``coh``.

Not ported (needs the Q-Quadratic GP library, lc ``hecke_killers.py:67, :125``): ``orbit_reps_T`` of lc, ``operator_reps``.
The reduced-norm-`\ell` cosets are produced here by :func:`~darmonpoints.groups.hecke_reps.hecke_reps`.
"""

import itertools

from sage.all import QQ, ZZ, matrix, vector

from ..core.errors import StoredGroupMismatch
from ..groups.fuchsian._codec import decode_quaternion
from ..groups.hecke_reps import hecke_data, hecke_reps, hecke_ti, number_of_hecke_reps  # noqa: F401
from ._local import set_immutable

__all__ = [
    "up_reps",
    "up_reps_local",
    "same_coset",
    "check_coset_reps",
    "normalises",
    "norm_elements",
    "atkin_lehner_rep",
    "orbit_reps_U",
    "elements_of_norm_p",
    "validate_hecke_reps",
    "decode_hecke_reps",
    "install_stored_hecke_reps",
    "word_weight",
    "hecke_lift_matrix",
    "abelianization_hecke_matrix",
    "hecke_reps",
    "hecke_data",
    "hecke_ti",
]


def up_reps(G):
    r"""
    The `p` representatives of `U_p`: ``lam * g^-1 * wp^-1`` for ``g`` in the BT representatives other than 1
    (``BigArithGroup.get_Up_reps``), with ``lam`` minus the reduced norm of ``wp`` (minus its determinant for
    `D = 1`). A list of immutable quaternions.

    EXAMPLES::

        sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
        sage: G = BigArithGroup.from_parts(*Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1))
        sage: from darmonpoints.sgroups.hecke import up_reps
        sage: up_reps(G) == G.get_Up_reps()
        True
        sage: len(up_reps(G))
        5
    """
    wp = G.wp()
    lam = G._lam(wp)
    ans = [lam * o**-1 * wp**-1 for o in G.get_BT_reps()[1:]]
    for o in ans:
        set_immutable(o)
    return ans


def up_reps_local(G, prec, S0=None):
    r"""
    The images of the `U_p` representatives in `M_2(\QQ_p)` at precision ``prec`` (``embed(g, prec)``). With ``prec``
    None the quaternions themselves. With ``S0`` (the semigroup `\Sigma_0` of a coefficient module) each matrix is
    wrapped by ``S0(matrix, check=False)``, as the old ``get_Up_reps_local`` of the coefficient-module cohomology
    class did (it took ``S0`` from the module; the module is a Stage 3 object).

    EXAMPLES::

        sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
        sage: G = BigArithGroup.from_parts(*Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1))
        sage: from darmonpoints.sgroups.hecke import up_reps_local
        sage: [m[1, 0].valuation() > 0 for m in up_reps_local(G, 10)]
        [True, True, True, True, True]
        sage: up_reps_local(G, None) == G.get_Up_reps()
        True
        sage: up_reps_local(G, 10, S0=lambda m, check: (m, check))[0][1]
        False
    """
    reps = G.get_Up_reps()
    if prec is None:
        return reps
    if S0 is None:
        return [G.embed(g, prec) for g in reps]
    return [S0(G.embed(g, prec), check=False) for g in reps]


# ---------------------------------------------------------------------------------------------------------------
# coset helpers (lc hecke_killers)


def _nrd(x):
    """The reduced norm of a quaternion; the determinant of a matrix (the elements of ``MatrixGroup``)."""
    return x.reduced_norm() if hasattr(x, "reduced_norm") else x.determinant()


def _conj(x):
    """The conjugate of a quaternion; the adjugate of a matrix (``matrix.conjugate()`` is complex conjugation)."""
    return x.conjugate() if hasattr(x, "reduced_norm") else x.adjugate()


def same_coset(Gn, x, y):
    r"""
    ``x Gamma = y Gamma``, the convention of ``get_hecke_reps``: `x^{-1} y` lies in the order.

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.sgroups.hecke import same_coset
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
        sage: x = G.element_of_norm(7, use_magma=False); y = G.element_of_norm(11, use_magma=False)
        sage: same_coset(G, x, x), same_coset(G, x, y)
        (True, False)
    """
    return Gn._is_in_order(x**-1 * y)


def check_coset_reps(Gn, reps, ell):
    r"""
    Raise ``ValueError`` unless ``reps`` are elements of the order of reduced norm ``ell`` in pairwise distinct cosets
    `x \Gamma`.

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.sgroups.hecke import check_coset_reps
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
        sage: x = G.element_of_norm(7, use_magma=False)
        sage: check_coset_reps(G, [x], 7)
        sage: check_coset_reps(G, [x, x], 7)
        Traceback (most recent call last):
        ...
        ValueError: Representatives ... lie in the same coset
        sage: check_coset_reps(G, [x], 11)
        Traceback (most recent call last):
        ...
        ValueError: Representative ... has norm 7, not 11
    """
    for x in reps:
        if not Gn._is_in_order(x):
            raise ValueError("Representative %s is not in the order" % (x,))
        if _nrd(x) != ell:
            raise ValueError("Representative %s has norm %s, not %s" % (x, _nrd(x), ell))
    for x, y in itertools.combinations(reps, 2):
        if same_coset(Gn, x, y):
            raise ValueError("Representatives %s and %s lie in the same coset" % (x, y))


def norm_elements(Gn, ell, radius=4):
    r"""
    All elements of the order of reduced norm ``ell`` with coordinates in `[-radius, radius]` in the order basis
    (deterministic enumeration, first coordinate non-negative; lc ``hecke_killers.norm_elements``).

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.sgroups.hecke import norm_elements
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
        sage: all(x.reduced_norm() == 7 for x in norm_elements(G, 7, 2))
        True
    """
    return Gn.element_of_norm(ell, use_magma=False, return_all=True, radius=radius + 1)


def normalises(Gn, x):
    r"""
    Whether ``x`` normalises the order: `x b x^{-1}` and `x^{-1} b x` are in the order for every basis element `b`.

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.sgroups.hecke import normalises
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
        sage: normalises(G, G.B(1)), normalises(G, G.element_of_norm(7, use_magma=False))
        (True, False)
    """
    basis = Gn._get_O_basis()
    xi = x**-1
    return all(Gn._is_in_order(x * b * xi) and Gn._is_in_order(xi * b * x) for b in basis)


def atkin_lehner_rep(Gn, ell, radius=4):
    r"""
    An element of the order of norm ``ell`` normalising it (`\ell \mid D N`), found by deterministic enumeration
    (:func:`norm_elements`); ``ValueError`` if there is none with coordinates up to ``radius``. This is the
    representative of `W_\ell`, the only correct one for such `\ell` (``get_hecke_reps`` does not apply, see
    :mod:`darmonpoints.groups.hecke_reps`).

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.sgroups.hecke import atkin_lehner_rep, normalises
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
        sage: w = atkin_lehner_rep(G, 2); w.reduced_norm(), normalises(G, w), G._is_in_order(w)
        (2, True, True)
    """
    for x in norm_elements(Gn, ell, radius):
        if normalises(Gn, x):
            return set_immutable(x)
    raise ValueError("No normalising element of norm %s with coordinates up to %s" % (ell, radius))


def orbit_reps_U(Gn, ell, radius=4, max_iters=100000):
    r"""
    The `\ell` coset representatives of `U_\ell` (`\ell \mid N`): the cosets `x \Gamma` inside `\Gamma g_0 \Gamma`,
    ``g0`` a non-normalising element of norm ``ell``, enumerated as in ``get_hecke_reps`` (``gamma * g0`` over the words
    in the generators, deterministic). ``ValueError`` if no non-normalising element of norm ``ell`` has coordinates up to
    ``radius``; ``RuntimeError`` if fewer than `\ell` cosets are found in ``max_iters`` iterations.

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.sgroups.hecke import orbit_reps_U
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 7))
        sage: reps = orbit_reps_U(G, 7); len(reps), all(r.reduced_norm() == 7 for r in reps)
        (7, True)
    """
    g0 = next((x for x in norm_elements(Gn, ell, radius) if not normalises(Gn, x)), None)
    if g0 is None:
        raise ValueError("No non-normalising element of norm %s with coordinates up to %s" % (ell, radius))
    reps = [set_immutable(g0)]
    words = Gn.enumerate_elements()
    for _ in range(max_iters):
        if len(reps) == ell:
            break
        candidate = next(words) * g0
        if not any(same_coset(Gn, candidate, old) for old in reps):
            reps.append(set_immutable(candidate))
    if len(reps) != ell:
        raise RuntimeError("Found only %s of the %s cosets of U_%s after %s iterations" % (len(reps), ell, ell, max_iters))
    check_coset_reps(Gn, reps, ell)
    return tuple(reps)


def elements_of_norm_p(Gn, ell):
    r"""
    The `\ell + 1` elements of norm `\ell` of the order that represent `\Gamma \backslash \{x : \mathrm{nrd}(x) = \ell\}`
    (the same set of classes as lc's ``data_management.elements_of_norm_p``, which uses the Q-Quadratic library
    ``qa_orbitreps``; ``orbit_reps_T`` of lc takes their conjugates as the coset representatives `x \Gamma` of
    ``get_hecke_reps``). Here they are the conjugates of ``hecke_reps(Gn, ell)``, computed natively (deterministic: the
    first element of norm `\ell` by enumeration and the words in the generators). ``ValueError`` for `\ell` dividing the
    discriminant. The elements and the representatives may differ from lc's within each class; the classes are the same
    (tested against lc on the stored levels).

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.sgroups.hecke import elements_of_norm_p
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
        sage: E = elements_of_norm_p(G, 7); len(E), all(e.reduced_norm() == 7 for e in E)
        (8, True)
        sage: elements_of_norm_p(G, 3)
        Traceback (most recent call last):
        ...
        ValueError: l = 3 divides ...
    """
    reps = hecke_reps(Gn, ell)
    if len(reps) != ZZ(ell).abs() + 1:
        raise ValueError("l = %s divides the level of the order: there are no l + 1 classes of norm-l elements" % (ell,))
    return tuple(set_immutable(_conj(x)) for x in reps)


# ---------------------------------------------------------------------------------------------------------------
# stored Hecke representatives


def decode_hecke_reps(B, entry):
    r"""
    The tuple of immutable quaternions of a stored ``hecke_reps`` entry (``entry["reps"]``, strings of rationals).

    EXAMPLES::

        sage: from darmonpoints.sgroups.hecke import decode_hecke_reps
        sage: B = QuaternionAlgebra(QQ, 6, 5)
        sage: decode_hecke_reps(B, {"reps": [["1", "0", "0", "1/2"]]})
        (1 + 1/2*k,)
    """
    return tuple(set_immutable(decode_quaternion(B, v)) for v in entry["reps"])


def validate_hecke_reps(Gn, ell, reps, full=False):
    r"""
    Check that ``reps`` can represent `T_\ell` of ``Gn``: the right number of elements of the order of reduced norm `\ell`,
    and with ``full`` in pairwise distinct cosets. ``StoredGroupMismatch`` otherwise (the number is `\ell + 1`, and `\ell`
    for `\ell` dividing the level; ``ValueError`` for `\ell` dividing the discriminant of the algebra).

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.sgroups.hecke import validate_hecke_reps
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
        sage: validate_hecke_reps(G, 7, G.get_hecke_reps(7), full=True)
        True
        sage: validate_hecke_reps(G, 7, G.get_hecke_reps(7)[:3])
        Traceback (most recent call last):
        ...
        StoredGroupMismatch: T_7: 3 representatives, expected 8
    """
    ell = ZZ(ell)
    expected = number_of_hecke_reps(Gn, ell)
    if len(reps) != expected:
        raise StoredGroupMismatch("T_%s: %s representatives, expected %s" % (ell, len(reps), expected))
    for r in reps:
        if _nrd(r) != ell or not Gn._is_in_order(r):
            raise StoredGroupMismatch("T_%s: %s is not an element of the order of reduced norm %s" % (ell, r, ell))
    if full:
        invs = [r**-1 for r in reps]
        for i in range(len(reps)):
            for j in range(i):
                if Gn._is_in_order(invs[i] * reps[j]):
                    raise StoredGroupMismatch("T_%s: two representatives are in the same coset" % ell)
    return True


def install_stored_hecke_reps(G, validate=True):
    r"""
    Seed the Hecke representatives of the group of level `N` of ``G`` with the stored ones (``record.extra["hecke_reps"]``,
    the record of :meth:`BigArithGroup.from_parts`), so that ``G.Gn.get_hecke_reps(l)`` (default arguments, which is
    what the Hecke operators ask for) returns them without a search. Returns the list of `\ell` installed. The group of
    level `pN` (``Gpn``, if it is another object) gets the stored elements as **hints**: ``Gpn._stored_hecke_g0_hints[l]``
    is the tuple of stored representatives, and ``Gpn.get_hecke_reps(l)`` starts from the first one that lies in its
    order (``groups.hecke_reps.stored_hecke_g0``): under Shapiro ``Gpn`` has no representatives of its own. With
    ``validate`` every entry is checked (:func:`validate_hecke_reps`, without the distinctness test).

    EXAMPLES::

        sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
        sage: G = BigArithGroup.from_parts(*Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1))
        sage: from darmonpoints.sgroups.hecke import install_stored_hecke_reps
        sage: ls = install_stored_hecke_reps(G); ls[:3]
        [7, 11, 13]
        sage: len(G.Gn.get_hecke_reps(7)), 7 in G.Gpn._stored_hecke_g0_hints
        (8, True)
    """
    record = G._record
    entries = ((record.extra.get("hecke_reps") if record is not None else None)) or {}
    Gn, Gpn = G.Gn, G.Gpn
    done = []
    for ls, entry in entries.items():
        ell = ZZ(ls)
        reps = decode_hecke_reps(Gn.B, entry)
        if validate:
            validate_hecke_reps(Gn, ell, reps)
        for use_magma in (True, False):
            Gn.get_hecke_reps.set_cache(reps, ell, use_magma, None, False)
        if Gpn is not Gn:
            Gpn.__dict__.setdefault("_stored_hecke_g0_hints", {})[ell] = tuple(reps)
        done.append(int(ell))
    return done


# ---------------------------------------------------------------------------------------------------------------
# the Hecke matrix on the abelianization (superseded by coh.hecke)


def word_weight(H, word):
    r"""
    The weight vector in `\ZZ^n` of a word (Tietze letters `\pm i`, generator `i - 1`), `n` the number of generators of ``H``.

    EXAMPLES::

        sage: from darmonpoints.sgroups.hecke import word_weight
        sage: class H:
        ....:     def gens(self): return [1, 2, 3]
        sage: word_weight(H(), [1, 1, -3, 2])
        (2, 1, -1)
    """
    n = len(H.gens())
    w = [0] * n
    for i in word:
        if i > 0:
            w[i - 1] += 1
        else:
            w[-i - 1] -= 1
    return vector(ZZ, w)


def hecke_lift_matrix(H, ell, hecke_reps=None):
    r"""
    The integer matrix `M` (`n \times n`, `n` the number of generators of ``H``) whose column `j` is
    `\sum_g w(t_g(\gamma_j))` over the Hecke representatives (``w`` the weight vector of the word of `t_g(\gamma_j)`): the
    action of `T_\ell` on `\ZZ^n` before the quotient by the relations. Columns, as in lc ``hecke_killers.operator_matrix``.

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.sgroups.hecke import hecke_lift_matrix
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, 6, 5), 1))
        sage: hecke_lift_matrix(G, 7).dimensions()
        (4, 4)
    """
    reps = tuple(H.get_hecke_reps(ell) if hecke_reps is None else hecke_reps)
    n = len(H.gens())
    M = matrix(ZZ, n, n, 0)
    for j, gamma in enumerate(H.gens()):
        col = vector(ZZ, n)
        for g in reps:
            ti = H.get_hecke_ti(g, gamma, ell, False, reps=reps)
            col += word_weight(H, ti.word_rep)
        M.set_column(j, col)
    return M


def abelianization_hecke_matrix(G, ell, group="Gn", hecke_reps=None):
    r"""
    The matrix of `T_\ell` on the free part of `G^{ab}` (rank `r`), in the basis of the free quotient `\ZZ^n / R_{sat}`
    given by the Smith form of the relation matrix (`R` the lattice of the rows of ``get_relation_matrix()``).

    With `A = U R V` the Smith form (`R` the relation matrix, `n` columns), the coordinates `y = x V` of `x \in \ZZ^n`
    split `\ZZ^n / R` into `\bigoplus \ZZ/d_i \oplus \ZZ^r`; `P` is the projection `x \mapsto` (the last `r`
    coordinates of `y`) and `S` a right inverse. The returned matrix is `P M S` with `M` = :func:`hecke_lift_matrix`:
    it satisfies `\bar M P = P M` (the integer matrix on the free part of the abelianization, columns acting on column vectors). ``ValueError``
    if `M` does not preserve the relation lattice (the operator would not be defined on `G^{ab}`). ``group``: ``"Gn"`` or
    ``"Gpn"`` of the S-arithmetic group ``G`` (an arithmetic group is accepted as ``G`` with any ``group``).
    **Superseded by ``coh.hecke``** (Stage 3).

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian import FuchsianGroup
        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.sgroups.hecke import abelianization_hecke_matrix
        sage: import sage.all as S; a, b = S.QuaternionAlgebra(14).invariants()
        sage: G = FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, a, b), 1))
        sage: T = abelianization_hecke_matrix(G, 3); T.dimensions(), T.charpoly()   # 14a: a_3 = -2, each system twice
        ((2, 2), x^2 + 4*x + 4)
    """
    H = getattr(G, group, G)
    M = hecke_lift_matrix(H, ell, hecke_reps)
    P, S = free_quotient(H)
    # M must preserve the relation lattice: every column image of a relation is in R
    R = H.get_relation_matrix().change_ring(ZZ)
    if R.nrows() > 0:
        lattice = R.row_module()
        for r in R.rows():
            if vector(ZZ, M * r) not in lattice:
                raise ValueError("the Hecke operator T_%s does not preserve the relation lattice" % (ell,))
    return P * M * S


def free_quotient(H):
    r"""
    ``(P, S)``: the projection `P` (`r \times n`) of `\ZZ^n` onto the free part of `\ZZ^n / R` and a right inverse `S`
    (`n \times r`, `P S = 1`), from the Smith form of the relation matrix (see :func:`abelianization_hecke_matrix`).

    EXAMPLES::

        sage: from darmonpoints.sgroups.hecke import free_quotient
        sage: class H:
        ....:     def gens(self): return [1, 2, 3]
        ....:     def get_relation_matrix(self): return matrix(ZZ, [[2, 0, 0], [0, 1, 1]])
        sage: P, S = free_quotient(H()); P.dimensions(), S.dimensions(), (P * S).is_one()
        ((1, 3), (3, 1), True)
    """
    n = len(H.gens())
    R = H.get_relation_matrix().change_ring(ZZ)
    if R.nrows() == 0:
        return matrix(ZZ, n, n, 1), matrix(ZZ, n, n, 1)
    D, U, V = R.smith_form()
    rank = sum(1 for i in range(min(D.nrows(), D.ncols())) if D[i, i] != 0)
    r = n - rank
    Vinv = V.inverse()
    # rows of P are the columns rank..n-1 of V
    P = matrix(ZZ, [V.column(k) for k in range(rank, n)]) if r else matrix(ZZ, 0, n)
    S = matrix(ZZ, [Vinv.row(k) for k in range(rank, n)]).transpose() if r else matrix(ZZ, n, 0)
    return P, S
