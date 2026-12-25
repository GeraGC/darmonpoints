r"""
The Bianchi matrix group :class:`BianchiMatrixGroup` (WP 2a4 part ii): successor of ``ArithGroup_nf_matrix``
(arithgroup.py:3653-3731) and of the cusp algorithms of ``ArithGroup_matrix_generic`` for a number field.

It is the group `\Gamma_0(N)` (norm one elements, units, or their images modulo the centre, according to the
``grouptype``) of the Eichler order of level `N` in `M_2(F)`, `F` an imaginary quadratic field (or a field with one
complex place), with the presentation and the word problem of the normalized basis: it **is** a
:class:`~darmonpoints.groups.kleinian.group.KleinianGroup` with the algebra `B = (1, 1) = M_2(F)` and the order basis
of the old ``ArithGroup_generic._get_O_basis`` (the branch ``invariants() == (1, 1)``). What is added:

- the identification of `B` with the matrices (:meth:`matrix_to_quaternion`, :meth:`quaternion_to_matrix`,
  :meth:`matrix_basis`);
- the arithmetic of the matrix order: :meth:`element_of_norm` (`\mathrm{diag}(N, 1)`), :meth:`non_positive_unit`
  (`\mathrm{diag}(-1, 1)`), :meth:`wp_candidates`, :meth:`compute_quadratic_embedding` (the old ``_matrix_embedding``
  path), whence :meth:`embed_order` of the base class;
- the cusps: :meth:`get_P1List` (a :class:`~darmonpoints.groups.matrix_nf.p1nf.P1NF`), :meth:`cusp_reduction_table`,
  :meth:`find_matrix_from_cusp`, :meth:`compute_cusp_stabiliser` (the module functions of
  :mod:`darmonpoints.groups.matrix`, not copies);
- :meth:`local_splitting` (the trivial splitting, old ``_compute_padic_splitting`` of ``ArithGroup_matrix_generic``).

Which old class provides what (``ArithGroup_nf_matrix.__mro__`` = ``nf_matrix, nf_kleinian, nf_generic,
matrix_generic, generic``; the first class that defines a member wins):
- ``matrix_to_quaternion``, ``matrix_basis``, ``quaternion_to_matrix``, ``element_of_norm``, ``non_positive_unit``,
  ``generate_wp_candidates``: ``ArithGroup_nf_matrix`` (they shadow those of ``ArithGroup_matrix_generic`` and
  ``ArithGroup_nf_generic``) -> here (``generate_wp_candidates`` is :meth:`wp_candidates`);
- ``_init_geometric_data``, ``get_word_rep``, ``_kleinianmatrix``, ``fundamental_domain``, ``_fix_sign``:
  ``ArithGroup_nf_kleinian`` -> :class:`~darmonpoints.groups.kleinian.group.KleinianGroup`;
- ``_is_in_order``, ``_quaternion_to_list``, ``embed_order``, ``element_of_prime_norm``:
  ``ArithGroup_nf_generic`` -> the base class; ``compute_quadratic_embedding`` and ``_matrix_embedding``:
  ``ArithGroup_nf_generic`` -> here (the base class has no matrix algebra);
- ``_compute_padic_splitting``, ``get_P1List``, ``cusp_reduction_table``, ``find_matrix_from_cusp``,
  ``compute_cusp_stabiliser``: ``ArithGroup_matrix_generic`` -> here (:meth:`local_splitting` and the calls of the module
  functions of :mod:`darmonpoints.groups.matrix`);
- ``gens``, ``gen``, ``one``, ``get_relation_words``, ``get_relation_matrix``, ``enumerate_elements``,
  ``order_discriminant``, ``_get_O_basis``, ``_get_basis_invmat``: ``ArithGroup_generic`` -> the base class.

Named deviations from the old class: see :mod:`darmonpoints.groups.matrix_nf.p1nf` (the symbol class, ``lift_to_sl2_Ok``),
``cusp_reduction_table`` prints no progress, and ``non_positive_unit`` takes the (ignored) argument ``radius`` of the
base class. Defining polynomials must give `\ZZ[w] = O_F` (Kleinian defect 3: the order basis is `w^i` times the matrix
units).

EXAMPLES::

    sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
    sage: F.<w> = NumberField(x^2 + 1)
    sage: G = BianchiMatrixGroup(F, F.ideal(2 + w), seed=1, timeout=600)
    sage: G, len(G.gens())
    (Arithmetic Group attached to quaternion algebra with a = 1, b = 1 and level = Fractional ideal (w + 2), 3)
    sage: G.matrix_to_quaternion(matrix(F, 2, [1, w, 0, 1])).parent() is G.B
    True
    sage: len(G.get_P1List()), len(G.cusp_reduction_table()[1])
    (6, 2)
"""

from sage.matrix.constructor import Matrix as matrix
from sage.matrix.matrix_space import MatrixSpace
from sage.algebras.quatalg.quaternion_algebra import QuaternionAlgebra
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing

from ...core.errors import EmbeddingError, MatrixGroupError, NoSuchElementError
from ...fields.numfield import module_generators
from ...qalg.splitting import trivial_splitting
from ..kleinian.group import KleinianGroup
from ..matrix import _set_immutable, compute_cusp_stabiliser, cusp_reduction_table, find_matrix_from_cusp
from ..words import cantor_diagonal
from .p1nf import P1NF, lift_to_sl2_Ok

__all__ = ["BianchiMatrixGroup"]


def _order_basis(F, level):
    r"""
    The `\ZZ`-basis of the Eichler order of level ``level`` in `M_2(F)` of the old ``_get_O_basis`` (branch
    ``invariants() == (1, 1)``): ``w^e`` times `(1+i)/2`, `(j+k)/2`, `(P/2)(j-k)`, `(1-i)/2` for `e < [F:\QQ]`,
    `P` the first generator of the reduced generators of the level (so for a non-principal level this is the basis for
    `P`, not for the level).

    EXAMPLES::

        sage: from darmonpoints.groups.matrix_nf.group import _order_basis
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, 1, 1)
        sage: [b.coefficient_tuple() for b in _order_basis(F, F.ideal(2 + w))[1]][:2]
        [(1/2, 1/2, 0, 0), (1/2*w, 1/2*w, 0, 0)]
    """
    B = QuaternionAlgebra(F, F(1), F(1))
    i, j, k = B.gens()
    Pgen = level.gens_reduced()[0]
    tmpObasis_F = [(1 + i) / 2, (j + k) / 2, (Pgen / 2) * (j - k), (1 - i) / 2]
    return B, [F.gen() ** e * o for o in tmpObasis_F for e in range(F.degree())]


class BianchiMatrixGroup(KleinianGroup):
    r"""
    The group `\Gamma_0(N)` of `M_2(F)` over a field `F` with one complex place.

    INPUT:

    - ``F`` -- the number field (generated by an element with `\ZZ[w] = O_F`)
    - ``level`` -- an element or an ideal of ``F`` (turned into an ideal by ``F.ideal``)
    - ``grouptype``, ``center``, ``precision``, ``periodenum``, ``seed``, ``timeout``, ``magma`` (must be ``None``),
      ``log``, ``simplify_method`` -- as for :class:`~darmonpoints.groups.kleinian.group.KleinianGroup`

    EXAMPLES::

        sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
        sage: F.<w> = NumberField(x^2 + 1)
        sage: BianchiMatrixGroup(F, 1, magma=1)
        Traceback (most recent call last):
        ...
        ValueError: Magma is not supported: pass magma=None
        sage: BianchiMatrixGroup(F, 1, grouptype="PSU2")
        Traceback (most recent call last):
        ...
        ValueError: grouptype must be one of SL2, PSL2, GL2, PGL2
    """

    def __init__(
        self,
        F,
        level,
        grouptype="PSL2",
        center=None,
        precision=60,
        periodenum=100,
        seed=None,
        timeout=0,
        magma=None,
        log=None,
        simplify_method="gap",
    ):
        # (the checks of KleinianGroup come first, before anything is computed from the level)
        if magma is not None:
            raise ValueError("Magma is not supported: pass magma=None")
        if grouptype not in ["SL2", "PSL2", "GL2", "PGL2"]:
            raise ValueError("grouptype must be one of SL2, PSL2, GL2, PGL2")
        level = F.ideal(level)
        B, basis = _order_basis(F, level)
        super().__init__(
            B,
            basis,
            contains=None,  # the old group's _is_in_order is nf_generic's, which is the one of the base class
            level=level,
            QA=None,
            O_mat=None,
            center=center,
            grouptype=grouptype,
            precision=precision,
            periodenum=periodenum,
            seed=seed,
            timeout=timeout,
            magma=None,
            log=log,
            simplify_method=simplify_method,
        )

    # ------------------------------------------------------------------ matrices and quaternions

    def matrix_basis(self):
        r"""
        The four matrices that correspond to `1, i, j, k` of `B = (1, 1)`: ``[1, 0; 0, 1]``, ``[1, 0; 0, -1]``,
        ``[0, -1; -1, 0]``, ``[0, -1; 1, 0]``. The same list object every time.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
            sage: F.<w> = NumberField(x^2 + 1)
            sage: G = BianchiMatrixGroup(F, 1, seed=1, timeout=600)
            sage: [m.list() for m in G.matrix_basis()], G.matrix_basis() is G.matrix_basis()
            ([[1, 0, 0, 1], [1, 0, 0, -1], [0, -1, -1, 0], [0, -1, 1, 0]], True)
        """
        ans = self._cache.get("matrix_basis")
        if ans is None:
            M = MatrixSpace(self.F, 2, 2)
            ans = [M([1, 0, 0, 1]), M([1, 0, 0, -1]), M([0, -1, -1, 0]), M([0, -1, 1, 0])]
            self._cache["matrix_basis"] = ans
        return ans

    def matrix_to_quaternion(self, x):
        r"""
        The quaternion `((a + d)/2, (a - d)/2, (-b - c)/2, (c - b)/2)` of the matrix ``x = [a, b; c, d]``.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
            sage: F.<w> = NumberField(x^2 + 1)
            sage: G = BianchiMatrixGroup(F, 1, seed=1, timeout=600)
            sage: q = G.matrix_to_quaternion(matrix(F, 2, [1, 2, 3, 4])); q
            5/2 + (-3/2)*i + (-5/2)*j + 1/2*k
            sage: G.quaternion_to_matrix(q).list()
            [1, 2, 3, 4]
        """
        a, b, c, d = x.list()
        return self.B([(a + d) / 2, (a - d) / 2, (-b - c) / 2, (c - b) / 2])

    def quaternion_to_matrix(self, x):
        r"""
        The matrix of the element ``x`` (a group element or an element of ``B``); immutable.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
            sage: F.<w> = NumberField(x^2 + 1)
            sage: G = BianchiMatrixGroup(F, 1, seed=1, timeout=600)
            sage: m = G.quaternion_to_matrix(G.gen(0)); m.is_immutable(), m.det() in (1, -1)
            (True, True)
        """
        try:
            x = x.quaternion_rep
        except AttributeError:
            pass
        ans = sum((a * b for a, b in zip(list(self.B(x)), self.matrix_basis())))
        _set_immutable(ans)
        return ans

    # ------------------------------------------------------------------ arithmetic of the matrix order

    def element_of_norm(self, N, use_magma=True, return_all=False, radius=-1, max_elements=-1, force_sign=None):
        r"""
        The element that corresponds to the matrix `\mathrm{diag}(g, 1)`, `g` the first reduced generator of the ideal
        `(N)`, or the list of it with ``return_all``. The other arguments are ignored (as in the old method, whose
        defaults were different, and which ignored them too). Cached by ``(N, return_all)``: the same object is
        returned each time. ``MatrixGroupError`` (an ``AssertionError``, the old ``assert``) if its reduced norm is not
        ``N`` (``N`` is an ideal that is not generated by the element that ``gens_reduced`` gives first, e.g. a
        non-principal ideal).

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
            sage: F.<w> = NumberField(x^2 + 1)
            sage: G = BianchiMatrixGroup(F, 1, seed=1, timeout=600)
            sage: x = G.element_of_norm(2 + w); x.reduced_norm(), G.element_of_norm(2 + w) is x
            (w + 2, True)
            sage: G.element_of_norm(2 + w, return_all=True) == [x]
            True
        """
        key = (N, return_all)
        table = self._cache.setdefault("element_of_norm", {})
        if key not in table:
            mat = matrix(2, 2, [self.F.ideal(N).gens_reduced()[0], 0, 0, 1])
            candidate = self.matrix_to_quaternion(mat)
            if candidate.reduced_norm() != N:
                raise MatrixGroupError("element_of_norm: the reduced norm of %s is not %s" % (candidate, N))
            _set_immutable(candidate)
            table[key] = [candidate] if return_all else candidate
        ans = table[key]
        return ans

    def non_positive_unit(self, radius=-1):
        r"""
        The element of `\mathrm{diag}(-1, 1)` (``radius`` is ignored: it is the argument of the base class).

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
            sage: F.<w> = NumberField(x^2 + 1)
            sage: G = BianchiMatrixGroup(F, 1, seed=1, timeout=600)
            sage: G.non_positive_unit(), G.non_positive_unit().reduced_norm()
            (-i, -1)
        """
        mat = matrix(self.F, 2, 2, [-1, 0, 0, 1])
        return self.matrix_to_quaternion(mat)

    def wp_candidates(self, p, ideal_p, **kwargs):
        r"""
        A generator of candidates for the Atkin-Lehner-like element at the prime ``ideal_p`` (the old
        ``generate_wp_candidates``): at level 1 the matrix `[0, -1; g, 0]`, `g` a generator of ``ideal_p`` (``ideal_p``
        itself if it has no ``gens_reduced``); else the products `v_1 w v_2` of random elements of the group
        (:meth:`~darmonpoints.groups.base.ArithGroup.enumerate_elements` with ``random=True``, Sage's random generator,
        as the old code) with the starting matrix `w` of Atkin and Li, or the matrix ``initial_wp`` if given. The
        argument ``p`` is not used. ``MatrixGroupError`` if the starting matrix does not have determinant `g`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
            sage: F.<w> = NumberField(x^2 + 1)
            sage: G = BianchiMatrixGroup(F, 1, seed=1, timeout=600)
            sage: x = next(G.wp_candidates(5, F.ideal(2 + w))); x, x.reduced_norm()
            ((-1/2*w - 1/2)*j + (1/2*w + 3/2)*k, w + 2)
        """
        initial_wp = kwargs.get("initial_wp")
        if self.level == 1:
            try:
                ans = matrix(self.F, 2, 2, [0, -1, ideal_p.gens_reduced()[0], 0])
            except AttributeError:
                ans = matrix(self.F, 2, 2, [0, -1, ideal_p, 0])
            yield self.matrix_to_quaternion(ans)
        else:
            # Follow Atkin--Li # DEBUG!!!
            if initial_wp is None:
                F = self.F
                p = ideal_p.gens_reduced()[0]
                m = self.level.gens_reduced()[0]
                ideal_m = F.ideal(m)
                w = next(x for x in ideal_m.residues() if p * x - 1 in ideal_m)
                z = -(1 - p * w) / m
                ans = matrix(self.F, 2, 2, [p, 1, p * m * z, p * w])
                if ans.determinant() != p:
                    raise MatrixGroupError("wp_candidates: the starting matrix has determinant %s, not %s" % (ans.determinant(), p))
                all_initial = [self.matrix_to_quaternion(ans)]
            else:
                all_initial = [self.matrix_to_quaternion(initial_wp)]
            for v1, v2 in cantor_diagonal(
                self.enumerate_elements(random=True),
                self.enumerate_elements(random=True),
            ):
                for tmp in all_initial:
                    yield v1 * tmp * v2

    # ------------------------------------------------------------------ quadratic embeddings

    def _matrix_embedding(self, t, n):
        r"""
        For the level `N` (principal), the element of the order of level `N` (upper triangular modulo `N`) with reduced
        trace ``t`` and norm ``n``: the matrix `\begin{pmatrix} s & (s(t-s)-n)/g \\ g & t-s \end{pmatrix}`, `g` the
        generator of `N` and `s` a root of `x^2 - t x + n` modulo `N` (found by running through ``N.residues()``).
        ``NotImplementedError`` if the level has more than one reduced generator, ``NoSuchElementError`` (a
        ``ValueError``, as in the old code) if there is no such `s` (the Heegner condition fails), ``RuntimeError`` if
        the element is not in the order.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
            sage: F.<w> = NumberField(x^2 + 1)
            sage: G = BianchiMatrixGroup(F, 2 + w, seed=1, timeout=600)
            sage: x = G._matrix_embedding(F(3), F(2)); x.reduced_trace(), x.reduced_norm(), G._is_in_order(x)
            (3, 2, True)
            sage: G._matrix_embedding(F(0), F(2))
            Traceback (most recent call last):
            ...
            NoSuchElementError: The quadratic order does not embed in the Eichler order (Heegner condition)
        """
        F = self.F
        N = self.F.ideal(self.level)
        g = N.gens_reduced()[0]
        if len(N.gens_reduced()) > 1:
            raise NotImplementedError("The level must be principal")
        s0 = None
        for res in N.residues():
            res = F(res)
            if res * res - t * res + n in N:
                s0 = res
                break
        if s0 is None:
            raise NoSuchElementError("The quadratic order does not embed in the Eichler order (Heegner condition)")
        A, Bm, Cm, D = s0, (s0 * (t - s0) - n) / g, g, t - s0
        # Matrix units of B = (1, 1) as in _order_basis: e11 = (1+i)/2,
        # e12 = (j+k)/2, e21 = (j-k)/2, e22 = (1-i)/2
        x = self.B([(A + D) / 2, (A - D) / 2, (Bm + Cm) / 2, (Bm - Cm) / 2])
        if not self._is_in_order(x):
            raise RuntimeError("Could not embed the quadratic order in the matrix order")
        return x

    def compute_quadratic_embedding(self, D, return_generator=False, **kwargs):
        r"""
        The image of `\sqrt{D}` under an embedding of the maximal order of `K = F(\sqrt{D})` into the order of level
        `N` (the old PARI path of ``compute_quadratic_embedding`` for a matrix algebra: :meth:`_matrix_embedding` of
        the trace and norm of the generator `w` of `O_K` over `O_F`; ``(image, w)`` with ``return_generator``). The
        base class raises for a matrix algebra: this is the override that ``embed_order`` needs. Errors as the old
        method: ``ValueError`` if `t^2 - D` is reducible ("defining polynomial ... must be irreducible"), the errors
        of :meth:`_matrix_embedding` (the Heegner condition fails: ``NoSuchElementError``, a ``ValueError``).
        ``EmbeddingError`` (an ``AssertionError``, the old ``assert``) if the image has the wrong norm or trace.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
            sage: F.<w> = NumberField(x^2 + 1)
            sage: G = BianchiMatrixGroup(F, 2 + w, seed=1, timeout=600)
            sage: x = G.compute_quadratic_embedding(5); x.reduced_norm(), x.reduced_trace()
            (-5, 0)
            sage: G.compute_quadratic_embedding(3)
            Traceback (most recent call last):
            ...
            NoSuchElementError: The quadratic order does not embed in the Eichler order (Heegner condition)
        """
        F = self.base_ring()
        t = PolynomialRing(F, names="t").gen()
        K = F.extension(t * t - D, names="beta")
        w = module_generators(K)[1]
        wl = K(w).list()
        x = self._matrix_embedding(w.trace(F), w.norm(F))
        # K.gen() = (w - wl[0]) / wl[1]
        ans = (x - wl[0]) / wl[1]
        if ans.reduced_norm() != K.gen().norm(F) or ans.reduced_trace() != K.gen().trace(F):
            raise EmbeddingError("the element found does not have the norm and trace of the generator of K")
        if return_generator:
            return ans, w
        return ans

    # ------------------------------------------------------------------ p-adic splitting

    def local_splitting(self, P, prec):
        r"""
        ``((I, J, K), F_to_local)``: the trivial splitting ``I = diag(1, -1)``, ``J = [[0, 1], [1, 0]]``, ``K = I J``
        over ``Qp(p, prec + 10)`` (`p` the norm of ``P``, or ``P`` itself) and the first root of the defining
        polynomial of `F` (:func:`~darmonpoints.qalg.splitting.trivial_splitting`); the old
        ``_compute_padic_splitting``. It also stores ``_II``, ``_JJ``, ``_KK`` and ``_prec`` on the group.
        ``IndexError`` if the defining polynomial has no root in `\QQ_p`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
            sage: F.<w> = NumberField(x^2 + 1)
            sage: G = BianchiMatrixGroup(F, 1, seed=1, timeout=600)
            sage: (I, J, K), v = G.local_splitting(5, 10); I.base_ring(), v(w)^2
            (5-adic Field with capped relative precision 20, 4 + 4*5 + 4*5^2 + 4*5^3 + 4*5^4 + 4*5^5 + 4*5^6 + 4*5^7 + 4*5^8 + 4*5^9 + 4*5^10 + 4*5^11 + 4*5^12 + 4*5^13 + 4*5^14 + 4*5^15 + 4*5^16 + 4*5^17 + 4*5^18 + 4*5^19 + O(5^20))
        """
        (II, JJ, KK), F_to_local = trivial_splitting(self.F, P, prec)
        self._II = II
        self._JJ = JJ
        self._KK = KK
        self._prec = prec
        return (self._II, self._JJ, self._KK), F_to_local

    # ------------------------------------------------------------------ cusps

    def get_P1List(self):
        r"""
        The projective line `\mathbb{P}^1(O_F/N)` of the level (a :class:`~darmonpoints.groups.matrix_nf.p1nf.P1NF`),
        built once.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
            sage: F.<w> = NumberField(x^2 + 1)
            sage: G = BianchiMatrixGroup(F, 2 + w, seed=1, timeout=600)
            sage: len(G.get_P1List()), G.get_P1List() is G.get_P1List()
            (6, True)
        """
        ans = self._cache.get("P1List")
        if ans is None:
            ans = P1NF(self.level)
            self._cache["P1List"] = ans
        return ans

    def cusp_reduction_table(self):
        r"""
        ``(reduction_table, cusp_set)`` for the level, see :func:`~darmonpoints.groups.matrix.cusp_reduction_table`
        (called with the lift of :mod:`~darmonpoints.groups.matrix_nf.p1nf`); built once.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
            sage: F.<w> = NumberField(x^2 + 1)
            sage: G = BianchiMatrixGroup(F, 2 + w, seed=1, timeout=600)
            sage: table, cusps = G.cusp_reduction_table(); len(table), len(cusps)
            (6, 2)
        """
        ans = self._cache.get("cusp_reduction_table")
        if ans is None:
            ans = cusp_reduction_table(self.get_P1List(), lift_to_sl2=lift_to_sl2_Ok)
            self._cache["cusp_reduction_table"] = ans
        return ans

    def find_matrix_from_cusp(self, cusp):
        r"""
        ``(gamma, A)`` for the cusp ``(a, c)`` (coprime elements of `F`), see
        :func:`~darmonpoints.groups.matrix.find_matrix_from_cusp`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
            sage: F.<w> = NumberField(x^2 + 1)
            sage: G = BianchiMatrixGroup(F, 2 + w, seed=1, timeout=600)
            sage: gamma, A = G.find_matrix_from_cusp((F(w), F(3))); gamma.det(), gamma[1, 0] in F.ideal(2 + w)
            (1, True)
        """
        reduction_table, _ = self.cusp_reduction_table()
        return find_matrix_from_cusp(cusp, self.get_P1List(), reduction_table)

    def compute_cusp_stabiliser(self, cusp_matrix):
        r"""
        Generators of a finite index subgroup of the stabiliser of a cusp, see
        :func:`~darmonpoints.groups.matrix.compute_cusp_stabiliser`.

        EXAMPLES::

            sage: from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
            sage: F.<w> = NumberField(x^2 + 1)
            sage: G = BianchiMatrixGroup(F, 2 + w, seed=1, timeout=600)
            sage: table, cusps = G.cusp_reduction_table()
            sage: [m[1, 0] in F.ideal(2 + w) for m in G.compute_cusp_stabiliser(cusps[0])]
            [True, True]
        """
        return compute_cusp_stabiliser(cusp_matrix, self.get_P1List())
