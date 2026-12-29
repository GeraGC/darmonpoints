r"""
The S-arithmetic group `\Gamma = \mathcal{O}[1/p]^\times / \pm 1`-style object glueing two arithmetic groups (WP 2c).

Successor of ``sarithgroup.BigArithGroup_class`` over `\QQ`. ``BigArithGroup`` holds the group ``Gn`` of the Eichler
order of level `N`, the group ``Gpn`` of level `pN`, the `p`-adic splitting `\iota_p` that sends the order of ``Gpn`` to
the Eichler order of level `p` of `M_2(\ZZ_p)`, the Atkin-Lehner element ``wp``, representatives of the cosets of
``Gpn`` in ``Gn`` (the Bruhat-Tits representatives) and the Bruhat-Tits tree. It is plain Python: no Sage parent, no
Magma, every cache is a dictionary of the object.

**Part i** (this file): the group built from stored parts (:meth:`BigArithGroup.from_parts`: the decoded record of
``arith_groups_v2/sarith`` and the two Fuchsian groups of :meth:`groups.store.Store.load_parts`). From-scratch
construction, the search for ``wp`` and the BT representatives, the Hecke representatives and the store are later parts.

What the old object assigned from outside is assigned by :meth:`BigArithGroup._attach_to_groups`: ``Gn.embed``,
``Gn.get_embedding``, ``Gn.embedding_precision`` (and the same on ``Gpn``) and ``get_Up_reps``; Stage 3 calls
``G.Gn.embed(...)``. This is a documented wart of the interface (a later stage replaces it by an embedding object).

Semantics kept from the old object (see the REPORT): ``embedding_precision()`` is one number shared by ``Gn`` and
``Gpn`` that only grows, and only through :meth:`get_embedding` (``embed`` never raises it); ``embed(q, prec)`` at a
precision below the current one uses the splitting at the current (higher) precision, the scalar coordinates are
converted at ``prec`` so the result carries ``prec`` digits.

The splitting is read from the record, never computed: ``local_splitting`` at `p = 2` raises ``NotImplementedError``
(the strict Hensel lift is needed there and no stored level has `p = 2`).
"""

from sage.algebras.quatalg.quaternion_algebra import QuaternionAlgebra as SageQuaternionAlgebra
from sage.all import QQ, ZZ, Qp, matrix

from ..core.errors import StoredGroupMismatch
from ..groups.fuchsian import FuchsianGroup
from ..groups.matrix import MatrixGroup
from ..qalg import search as qsearch
from ..qalg import splitting as qsplitting
from ..qalg.algebra import QuaternionAlgebra
from ..qalg.orders import eichler_order, order_from_basis
from . import _validate, amalgam, hecke
from ..groups.hecke_reps import frozen
from ._local import is_in_gamma0loc, set_immutable
from .bt_tree import BruhatTitsTree, Edge


class BigArithGroup:
    r"""
    The S-arithmetic group of the data `(p, D, N)`; see the module. Build it with :meth:`from_parts`.

    The members are the ones of ``BigArithGroup_class``: ``Gn``, ``Gpn``, ``F``, ``p``, ``norm_p``, ``ideal_p``,
    ``discriminant``, ``level``, ``seed``, ``magma`` (always ``None``), ``BT`` (the tree, with the attribute ``_p``)
    and the methods listed in the REPORT.
    """

    def __init__(self, p, discriminant, level, Gn, Gpn, grouptype="PSL2", use_shapiro=False, seed=None):
        self.F = QQ
        self.p = ZZ(p)
        self.norm_p = self.p
        self.ideal_p = self.p
        self.discriminant = ZZ(discriminant)
        self.level = ZZ(level)
        self.Gn = Gn
        self.Gpn = Gpn
        self._grouptype = grouptype
        self._use_shapiro = use_shapiro
        self.seed = seed
        self.magma = None
        self._prec = -1
        self._record = None
        self._stored_BT_reps = None
        self._cache = {}
        self._split_memo = {}
        self._current_splitting = None
        self._splitting0 = None  # (prec, I, J): the first splitting of a from-scratch group (never cleared)
        self._found_BT_reps = None  # the reps found by the search (never cleared, as the stored ones)
        self._iter_candidates = None
        self.BT = BruhatTitsTree(self.p) if self.p.is_prime() else None

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_parts(cls, record, Gn, Gpn, validate=True, seed=None, outfile=None):
        r"""
        The S-arithmetic group of a stored entry: ``record`` is the :class:`~darmonpoints.groups.schema.SArithRecord`
        and ``Gn``, ``Gpn`` the two Fuchsian groups of
        :meth:`~darmonpoints.groups.store.Store.load_parts` (levels `N` and `pN`). The splitting, ``wp`` (checked by
        :meth:`set_wp`) and the BT representatives come from the record. With ``validate`` the checks of
        :func:`darmonpoints.sgroups.store.validate_sarithgroup` run (``StoredGroupMismatch``). ``NotImplementedError`` at `p = 2`. With ``outfile``, the
        commentary lines of the old constructor are appended to that file.

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G
            S-Arithmetic Rational Group attached to data p = 5,  disc = 6, level = 1
            sage: G.embedding_precision(), len(G.get_BT_reps()), G.magma
            (200, 6, None)
            sage: import dataclasses
            sage: BigArithGroup.from_parts(dataclasses.replace(rec, p=ZZ(2)), Gn, Gpn)
            Traceback (most recent call last):
            ...
            NotImplementedError: p = 2: the p-adic splitting of an S-arithmetic group is not implemented (D2)
            sage: BigArithGroup.from_parts(rec, Gpn, Gn)
            Traceback (most recent call last):
            ...
            TypeError: Wrong wp (code 2)
        """
        self = cls._from_record(record, Gn, Gpn, seed=seed, outfile=outfile)
        self.set_wp(record.wp)
        if validate:
            _validate.validate_group(self)
        return self

    @classmethod
    def _from_record(cls, record, Gn, Gpn, seed=None, outfile=None):
        r"""
        The object of :meth:`from_parts` before ``wp`` is set and before the validation (used by :meth:`from_parts`
        and by :func:`darmonpoints.sgroups.store.validate_sarithgroup`, which check ``wp`` themselves).

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup._from_record(rec, Gn, Gpn)
            sage: G._wp_code(rec.wp), G._wp_code(Gn.B(1))
            (0, 1)
        """
        p = ZZ(record.p)
        if p == 2:
            raise NotImplementedError("p = 2: the p-adic splitting of an S-arithmetic group is not implemented (D2)")
        if not p.is_prime():
            raise ValueError("p (=%s) must be prime" % p)
        if Gn.B != record.B or Gpn.B is not Gn.B:
            raise StoredGroupMismatch("The record and the two arithmetic groups are not in the same quaternion algebra")
        self = cls(
            p,
            record.discriminant,
            record.level,
            Gn,
            Gpn,
            grouptype=record.grouptype,
            use_shapiro=False,
            seed=seed,
        )
        self._record = record
        self._stored_BT_reps = [set_immutable(Gn.B(o)) for o in record.BT_reps]
        self._attach_to_groups()
        self._prec = -1
        iotap = self.get_embedding(200)
        if outfile is not None:
            self._write_header(outfile, iotap)
        return self

    @classmethod
    def from_orders(
        cls,
        p,
        D,
        N,
        grouptype="PSL2",
        use_shapiro=False,
        seed=None,
        wp=None,
        BT_reps=None,
        splitting=None,
        base=None,
        abtuple=None,
        outfile=None,
        GnBasis=None,
        GpnBasis=None,
        Gn=None,
        Gpn=None,
        validate=True,
    ):
        r"""
        The S-arithmetic group of `(p, D, N)` built from scratch, without Magma: ``Gn`` is the group of an Eichler order of
        level `N` and ``Gpn`` the group of level `pN` (the intersection of ``Gn``'s order with an Eichler order of level
        `p`, as the old code), the p-adic splitting is computed by :func:`darmonpoints.qalg.splitting.local_splitting` (so
        that ``Gpn``'s order goes to the Eichler order of level `p` and ``Gn``'s to `M_2(\ZZ_p)`) and every increase of
        the precision is the **strict** Hensel lift (:func:`~darmonpoints.qalg.splitting.lift_splitting`); then ``wp`` and
        the BT representatives are searched (or given: ``wp=``, ``BT_reps=``, checked) and the groups are validated.

        - `D = 1`: the groups are :class:`~darmonpoints.groups.matrix.MatrixGroup` of levels `N`, `pN`;
        - `D > 1`: :meth:`FuchsianGroup.from_order` (layout B) of the orders; ``abtuple`` (a pair `(a, b)`) overrides
          Sage's ``QuaternionAlgebra(D)``; ``seed`` seeds the algebra, the orders and Rickards' algorithm (default: the
          ``qalg`` seed for the algebra and the orders, PARI's global generator for Rickards' algorithm);
        - ``use_shapiro``: ``Gpn`` is built without presentation (``compute_presentation=False``);
        - ``splitting``: a pair `(I, J)` of matrices over a ``Qp(p, prec)`` (an existing splitting, known to the least absolute
          precision of its entries; higher precisions are its strict lift; it is checked by :meth:`check_orders`), ``Gn``, ``Gpn``: ready-made groups (as the old keywords), ``GnBasis``, ``GpnBasis``: a
          `\ZZ`-basis of the order (turned into an :class:`~darmonpoints.qalg.orders.Order`; checked to be the Eichler order
          of the level by :meth:`check_orders`, ``ValueError`` otherwise: the old code accepted any basis);
        - ``base`` other than `\QQ`: ``NotImplementedError`` (number fields: not covered, see the REPORT); `p = 2` with
          `D > 1`: ``NotImplementedError`` (a splitting is needed; `D = 1` needs none); `p \mid N`: ``ValueError`` before
          anything is built (old: an endless search for `D = 1`, a bare ``RuntimeError`` otherwise);
        - with ``validate`` the checks of :meth:`_check_parts` run (``StoredGroupMismatch``).

        EXAMPLES::

            sage: from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: G = BigArithGroup.from_orders(5, 6, 1, seed=2)
            sage: G
            S-Arithmetic Rational Group attached to data p = 5,  disc = 6, level = 1
            sage: len(G.get_BT_reps()), G.embedding_precision(), G.wp().reduced_norm()
            (6, 200, 5)
            sage: BigArithGroup.from_orders(5, 6, 1, base=QuadraticField(5))
            Traceback (most recent call last):
            ...
            NotImplementedError: number fields: not covered by sgroups (WP 2c part ii)
            sage: BigArithGroup.from_orders(2, 6, 1)
            Traceback (most recent call last):
            ...
            NotImplementedError: p = 2: the p-adic splitting of an S-arithmetic group is not implemented (D2)
        """
        if base is not None and base != QQ:
            raise NotImplementedError("number fields: not covered by sgroups (WP 2c part ii)")
        p, D, N = ZZ(p), ZZ(D), ZZ(N)
        if not p.is_prime():
            raise ValueError("p (=%s) must be prime" % p)
        if D != 1 and p == 2:
            raise NotImplementedError("p = 2: the p-adic splitting of an S-arithmetic group is not implemented (D2)")
        if N % p == 0:
            raise ValueError("p (=%s) must not divide the level N (=%s)" % (p, N))
        if grouptype is None:
            grouptype = "PSL2"
        if Gn is None or Gpn is None:
            Gn, Gpn = _build_groups(p, D, N, grouptype, use_shapiro, seed, abtuple, GnBasis, GpnBasis, Gn, Gpn)
        self = cls(p, D, N, Gn, Gpn, grouptype=grouptype, use_shapiro=use_shapiro, seed=seed)
        self._attach_to_groups()
        self._prec = -1
        if splitting is not None:
            II, JJ = splitting
            # the precision of a given splitting is the least absolute precision of its entries (the cap of the ring says nothing:
            # ``change_ring`` keeps the precision of each entry), so an inexact input is never certified at its ring's precision
            cap = int(II.base_ring().precision_cap())
            prec0 = int(min([cap] + [x.precision_absolute() for x in II.list() + JJ.list()]))
            R0 = Qp(p, prec0)
            self._splitting0 = (prec0, II.change_ring(R0), JJ.change_ring(R0))
        if BT_reps is not None:
            self._stored_BT_reps = [set_immutable(Gn.B(o)) for o in BT_reps]
        iotap = self.get_embedding(200)
        if validate and D != 1:
            # before the searches: with a splitting that does not send ``Gpn`` to Gamma_0(p) no ``wp`` is accepted and the enumeration of
            # candidates (no iteration bound, as old) would never end
            self.check_orders()
        if outfile is not None:
            self._write_header(outfile, iotap)
        if wp is not None:
            self.set_wp(wp)
        else:
            self.wp()
        if validate:
            self._check_parts()
        return self

    def _write_header(self, outfile, iotap):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: import tempfile, os
            sage: f = tempfile.mktemp(); G._write_header(f, G.get_embedding(20)); print(open(f).read().splitlines()[0]); os.remove(f)
            # B = F<i,j,k>, with i^2 = 6 and j^2 = 5
        """
        from ..core.logging import fwrite

        B = self.Gn.B
        if self.discriminant == 1:
            fwrite("# B = M_2(F)", outfile)
        else:
            fwrite("# B = F<i,j,k>, with i^2 = %s and j^2 = %s" % (B.gens()[0] ** 2, B.gens()[1] ** 2), outfile)
            fwrite("# disc(B) = %s" % B.discriminant(), outfile)
        fwrite(
            "# Local embedding B to M_2(Q_p) sends i to %s and j to %s"
            % (
                iotap(B.gen(0)).apply_map(lambda o: o.add_bigoh(5)).list(),
                iotap(B.gen(1)).apply_map(lambda o: o.add_bigoh(5)).list(),
            ),
            outfile,
        )
        for name, H in (("R", self.Gn), ("R(p)", self.Gpn)):
            try:
                basis = H._get_basis_invmat().inverse().columns()
            except NotImplementedError:  # a matrix group (D = 1); the old header has "?" there too
                basis = "?"
            fwrite("# %s with basis %s" % (name, basis), outfile)

    def _attach_to_groups(self):
        r"""
        Assign to ``Gn`` and ``Gpn`` what the S-arithmetic object provides to them: ``embed``, ``get_embedding``,
        ``embedding_precision`` (both groups) and ``get_Up_reps`` (the groups that have a presentation). The bound
        methods of the two groups are the object's own (``Gn.embed == G.embed``).

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.Gn.embed == G.embed, G.Gpn.get_embedding == G.get_embedding
            (True, True)
            sage: G.Gn.embedding_precision()
            200
        """
        for H in (self.Gn, self.Gpn):
            H.embed = self.embed
            H.get_embedding = self.get_embedding
            H.embedding_precision = self.embedding_precision
            H._wp_hook = self.wp
        self.Gn.get_Up_reps = self.get_Up_reps
        if not self.use_shapiro():
            self.Gpn.get_Up_reps = self.get_Up_reps

    # ------------------------------------------------------------------ simple accessors

    def __repr__(self):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: repr(G)
            'S-Arithmetic Rational Group attached to data p = 5,  disc = 6, level = 1'
        """
        return "S-Arithmetic Rational Group attached to data p = %s,  disc = %s, level = %s" % (
            self.p,
            self.discriminant,
            self.level,
        )

    _repr_ = __repr__

    def base_field(self):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.base_field()
            Rational Field
        """
        return self.F

    def quaternion_algebra(self):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.quaternion_algebra()
            Quaternion Algebra (6, 5) with base ring Rational Field
        """
        return self.Gn.B

    def prime(self):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.prime()
            5
        """
        return self.p

    def use_shapiro(self):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.use_shapiro()
            False
        """
        return self._use_shapiro

    def small_group(self):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.small_group() is Gpn
            True
        """
        return self.Gpn

    def large_group(self):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.large_group() is Gn
            True
        """
        return self.Gn

    def is_in_Gpn_order(self, x):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.is_in_Gpn_order(G.wp()), G.is_in_Gpn_order(G.get_BT_reps()[1])
            (True, False)
        """
        return self.Gpn._is_in_order(x)

    def Gpn_Obasis(self):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: len(G.Gpn_Obasis())
            4
        """
        return self.Gpn._get_O_basis()

    def Gpn_denominator(self, x):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.Gpn_denominator(G.get_BT_reps()[1]), G.Gpn_denominator(G.wp())
            (5, 1)
        """
        return self.Gpn._denominator(x)

    def clear_cache(self):
        r"""
        Forget the cached values of the object (the splittings, the local images, the coverings, the amalgam data);
        the next call recomputes them. The stored data (BT representatives, ``wp``) is kept.

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: t = G.get_BT_reps_twisted(); G.clear_cache(); G.get_BT_reps_twisted() == t
            True
        """
        self._cache.clear()
        self._split_memo.clear()
        self._current_splitting = None
        for H in {id(self.Gn): self.Gn, id(self.Gpn): self.Gpn}.values():
            clear = getattr(H, "clear_cache", None)
            if clear is not None:
                clear()

    def __getstate__(self):
        r"""
        The attributes, without the iterator of candidates of :meth:`wp` (a generator; a fresh one is made if needed).

        EXAMPLES::

            sage: from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: G = BigArithGroup.from_orders(5, 1, 11, seed=2)
            sage: loads(dumps(G)).wp() == G.wp()
            True
        """
        state = dict(self.__dict__)
        state["_iter_candidates"] = None
        return state

    def _memo(self, key, f):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G._memo("k", lambda: 3), G._memo("k", lambda: 4)
            (3, 3)
        """
        try:
            return self._cache[key]
        except KeyError:
            val = self._cache[key] = f()
            return val

    def _norm(self, x):
        r"""
        The reduced norm of ``x`` (its determinant for the matrix algebra `D = 1`).

        EXAMPLES::

            sage: from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: BigArithGroup.from_orders(5, 1, 11, seed=2)._norm(matrix(QQ, 2, 2, [1, 2, 3, 7]))
            1
        """
        return x.determinant() if self.discriminant == 1 else x.reduced_norm()

    def _lam(self, wp):
        r"""
        Minus the reduced norm of ``wp`` (minus its determinant for the matrix algebra over `\QQ`).

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G._lam(G.wp())
            -5
        """
        if self.F == QQ and self.discriminant == 1:
            return -wp.determinant()
        return -wp.reduced_norm()

    # ------------------------------------------------------------------ the p-adic splitting

    def base_ring_local_embedding(self, prec=None):
        r"""
        The embedding of the base field into `\QQ_p`: over `\QQ`, the map to ``Qp(p, prec)`` (the identity if
        ``prec`` is None).

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.base_ring_local_embedding(5)(1)
            1 + O(5^5)
        """
        if self.F != QQ:
            raise NotImplementedError("number fields: part ii")
        if prec is not None:
            return self.F.hom([Qp(self.p, prec)(1)], check=False)
        return self.F.Hom(self.F).identity()

    def local_splitting(self, prec):
        r"""
        The matrices ``(1, I, J, K)`` of the splitting `B \to M_2(\QQ_p)` at precision ``prec``, with `K = IJ`:
        the cached ones if ``prec`` is at most the current :meth:`embedding_precision` (after a clear, they are
        decoded again at that precision, never at a lower one; ``prec = None`` too), else the stored splitting
        decoded (and Hensel-lifted if ``prec`` is above the stored precision; non-strict: the stored splitting of
        ``7_6_5`` is a lift only modulo `7^{199}`, see the REPORT) from the record. Computing a precision above the
        current one does not raise it (as old: only :meth:`get_embedding` does). ``NotImplementedError`` at `p = 2`.
        For `D = 1` the matrices are ``diag(1, -1)``, ``[[0, 1], [1, 0]]`` over ``Qp(p, prec + 10)`` at every `p`.

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: one, I, J, K = G.local_splitting(30)
            sage: I^2 == 6 and J^2 == 5 and I*J == -J*I and K == I*J
            True
            sage: G.local_splitting(250)[1].base_ring()
            5-adic Field with capped relative precision 250
            sage: G.embedding_precision()  # not raised by local_splitting
            200
            sage: BigArithGroup.from_orders(7, 1, 3, seed=2).local_splitting(20)[1].base_ring()
            7-adic Field with capped relative precision 30
        """
        if self.F == QQ and self.discriminant == 1:
            # M_2(QQ) needs no splitting: the exact matrices of the old matrix groups, over ``Qp(p, prec + 10)`` (also p = 2)
            if prec is None:
                prec = self._prec
            if prec < 1:
                raise ValueError("a precision is needed to compute the splitting")
            (II, JJ, KK), _ = qsplitting.trivial_splitting(QQ, self.p, prec)
            return II.parent()(1), II, JJ, KK
        if self.p == 2:
            raise NotImplementedError("p = 2: the p-adic splitting is not implemented (D2)")
        if prec is None or prec <= self._prec:
            if self._current_splitting is not None:
                return self._current_splitting
            if self._prec > 0:  # after a clear: a low request must not become the current splitting
                prec = self._prec
        if prec is None:
            raise ValueError("a precision is needed to compute the splitting")
        res = self._split_memo.get(prec)
        if res is None:
            if self._record is not None:
                II, JJ = self._record.splitting(prec)
            else:
                II, JJ = self._scratch_splitting(prec)
            res = (II.parent()(1), II, JJ, II * JJ)
            self._split_memo[prec] = res
        self._current_splitting = res
        return res

    def _scratch_splitting(self, prec):
        r"""
        The splitting `(I, J)` of a group built from scratch at precision ``prec``: the first one is computed (or given) once,
        at the first precision asked, by :func:`darmonpoints.qalg.splitting.local_splitting` for the order of ``Gpn``
        (level `p^e`, `e` the valuation of the level of ``Gpn`` at `p`) and kept (never cleared); every precision above it is
        its **strict** Hensel lift (``PrecisionError`` if the lift does not converge: no silent over-claim, D2), so a splitting
        recomputed after :meth:`clear_cache` is the same one. A precision below the first one is the truncation of the first.

        EXAMPLES::

            sage: from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: G = BigArithGroup.from_orders(5, 6, 1, seed=2)
            sage: I, J = G._scratch_splitting(250); I.base_ring().precision_cap()
            250
            sage: a, b = G.Gn.B.invariants()
            sage: I * J == -J * I, I**2 == a, J**2 == b
            (True, True, True)
        """
        p = self.p
        if self._splitting0 is None:
            Gpn = self.Gpn
            e = ZZ(Gpn.level).valuation(p)
            (II, JJ, _), _phi = qsplitting.local_splitting(Gpn._order, p, e, prec)
            self._splitting0 = (prec, II, JJ)
        prec0, II0, JJ0 = self._splitting0
        if prec == prec0:
            return II0, JJ0
        R = Qp(p, prec)
        if prec < prec0:
            return II0.change_ring(R), JJ0.change_ring(R)
        a, b = self.Gn.B.invariants()
        return qsplitting.lift_splitting(R(a), R(b), II0, JJ0, p, prec, strict=True)

    def clear_local_splitting(self):
        r"""
        Forget the splitting (as ``clear_local_splitting``: the next call decodes it again).

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: a = G.local_splitting(200)[1]; G.clear_local_splitting(); G.local_splitting(200)[1] == a
            True
            sage: G.clear_local_splitting(); G.local_splitting(10)[1].base_ring()
            5-adic Field with capped relative precision 200
        """
        self._current_splitting = None
        self._split_memo.clear()

    def embedding_precision(self):
        r"""
        The current precision of the `p`-adic embedding, the one ``embed(q, -1)`` and ``get_embedding(-1)`` use. It
        only grows, and only through :meth:`get_embedding`. Shared by ``Gn`` and ``Gpn``.

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.embedding_precision()
            200
        """
        return self._prec

    def get_embedding(self, prec):
        r"""
        The embedding of the quaternion algebra into `M_2(\QQ_p)` at precision ``prec`` (a function of a quaternion);
        raises :meth:`embedding_precision` to ``prec`` if it is larger. ``prec = -1`` is the current precision.

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: iota = G.get_embedding(10)
            sage: iota(Gn.B.gen(0))^2 == 6
            True
            sage: _ = G.get_embedding(300); G.embedding_precision()
            300
        """
        if prec == -1:
            prec = self._prec
        if self.F == QQ and self.discriminant == 1:
            R = Qp(self.p, prec)

            def iota(q):
                return q.change_ring(R)

        else:
            mats = self.local_splitting(prec)
            v = self.base_ring_local_embedding(prec)

            def iota(q):
                try:
                    q = q.coefficient_tuple()
                except AttributeError:
                    q = q.list()
                return sum(v(a) * b for a, b in zip(q, mats))

        self._prec = max(prec, self._prec)
        return iota

    def embed(self, q, prec):
        r"""
        The immutable matrix of ``q`` (a quaternion, or a group element: its ``quaternion_rep``) in
        `M_2(\QQ_p)` at precision ``prec`` (``None``: returns ``None``; ``-1``: the current precision).

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: M = G.embed(G.wp(), 10); M.determinant().valuation(), M.is_immutable()
            (1, True)
            sage: G.embed(G.wp(), None) is None
            True
            sage: G.embed(Gn.gen(0), 10) == G.embed(Gn.gen(0).quaternion_rep, 10)
            True
        """
        try:
            q = q.quaternion_rep
        except AttributeError:
            pass
        if prec is None:
            return None
        if prec == -1:
            prec = self._prec
        if self.F == QQ and self.discriminant == 1:
            return set_immutable(q.change_ring(Qp(self.p, prec)))
        v = self.base_ring_local_embedding(prec)
        if hasattr(q, "rows"):
            return set_immutable(q.apply_map(v))
        try:
            return set_immutable(self.Gn.quaternion_to_matrix(q).apply_map(v))
        except AttributeError:
            pass
        try:
            q = q.coefficient_tuple()
        except AttributeError:
            q = q.list()
        mats = self.local_splitting(prec)
        return set_immutable(v(q[0]) + v(q[1]) * mats[1] + v(q[2]) * mats[2] + v(q[3]) * mats[3])

    def embed_wp(self, prec):
        r"""
        ``embed(wp, prec)`` (cached per precision).

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.embed_wp(10) == G.embed(G.wp(), 10)
            True
        """
        return self._memo(("embed_wp", prec), lambda: self.embed(self.wp(), prec))

    # ------------------------------------------------------------------ wp

    def set_wp(self, wp):
        r"""
        Set the Atkin-Lehner element ``wp`` after checking it: ``TypeError("Wrong wp (code c)")`` where the code is
        the sum of 1 (``iota_p(wp)`` is not in the Iwahori coset of `[[0, -1], [p, 0]]`), 2 (``wp`` does not
        normalise the order of level `pN`) and 4 (``wp`` is not in that order).

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: w = G.wp(); G.set_wp(w * Gpn.gen(0).quaternion_rep) == w * Gpn.gen(0).quaternion_rep
            True
            sage: G.set_wp(w) == w
            True
            sage: G.set_wp(Gn.B(1))
            Traceback (most recent call last):
            ...
            TypeError: Wrong wp (code 1)
            sage: G.wp() == w
            True
        """
        wp = self.quaternion_algebra()(wp)
        set_immutable(wp)
        ans = self._wp_code(wp)
        if ans > 0:
            raise TypeError("Wrong wp (code %s)" % ans)
        self._wp = wp
        self._cache.clear()
        return self._wp

    def _wp_code(self, wp):
        r"""
        The code of the three tests of :meth:`set_wp` on ``wp`` (0 if all pass). Changes nothing.

        EXAMPLES::

            sage: from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: G = BigArithGroup.from_orders(5, 6, 1, seed=2)
            sage: G._wp_code(G.wp())
            0
        """
        wp = self.quaternion_algebra()(wp)
        epsinv = matrix(QQ, 2, 2, [0, -1, self.prime(), 0]) ** -1
        set_immutable(wp)
        ans = 0
        if not is_in_gamma0loc(self.embed(wp, 20) * epsinv, det_condition=False):
            ans += 1
        if not all(self.Gpn._is_in_order(wp**-1 * g * wp) for g in self.Gpn._get_O_basis()):
            ans += 2
        if not self.Gpn._is_in_order(wp):
            ans += 4
        return ans

    def wp(self, **kwargs):
        r"""
        The Atkin-Lehner element (set by :meth:`set_wp`), searched for by :meth:`_search_wp` if none was set.

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.wp()
            5/2 - i + 11/10*j - 3/5*k
        """
        try:
            return self._wp
        except AttributeError:
            pass
        return self._search_wp(**kwargs)

    def _search_wp(self, **kwargs):
        r"""
        The search of the old ``wp`` (without the number-field closed form): for a group of layout B (the order is known
        to PARI) ``qalg.search.normalizer_element_of_norm`` of the order of ``Gpn`` (in a forked child: an interrupt never
        reaches this process), then ``qalg.search.search_elements_of_norm`` (the first short element of norm `p` accepted
        by :meth:`set_wp`), then, as in every other case, the first candidate accepted of ``Gn.wp_candidates(p, p)`` (the
        random enumeration, kept as an iterator on the object). ``RuntimeError`` after ``max_iterations`` candidates
        (default: no bound, as old). Over `\QQ` only.

        EXAMPLES::

            sage: from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: G = BigArithGroup.from_orders(5, 6, 1, seed=2)
            sage: G.wp().reduced_norm(), G.Gpn._is_in_order(G.wp())
            (5, True)
        """
        if self.F != QQ:
            raise NotImplementedError("number fields: not covered by sgroups (WP 2c part ii)")
        pgen = self.ideal_p
        Gpn = self.Gpn
        if getattr(Gpn, "layout", None) == "B" and getattr(Gpn, "QA", None) is not None:
            w = qsearch.normalizer_element_of_norm(Gpn._order, pgen, seed=self.seed)
            if w is not None:
                try:
                    return self.set_wp(w)
                except TypeError:
                    pass  # as old: fall back to the search

            def test(x):
                try:
                    self.set_wp(x)
                    return True
                except TypeError:
                    return False

            w = qsearch.search_elements_of_norm(Gpn._order, pgen, test)
            if w is not None:
                return self._wp
        i = 0
        max_iterations = kwargs.get("max_iterations", -1)
        if self._iter_candidates is None:
            self._iter_candidates = self.Gn.wp_candidates(self.p, self.ideal_p)
        for wp in self._iter_candidates:
            if i == max_iterations:
                raise RuntimeError("Trouble finding wp by enumeration")
            i += 1
            try:
                return self.set_wp(wp)
            except TypeError:
                continue
        raise RuntimeError("Trouble finding wp by enumeration")

    # ------------------------------------------------------------------ BT representatives

    def get_BT_reps(self):
        r"""
        The `p + 1` representatives of the cosets `G_{pn} \backslash G_n`, the first one 1 (stored data in part i;
        a fresh list at every call).

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: reps = G.get_BT_reps(); reps[:2]
            [1, 1/2 + 1/2*i - 3/10*j + 3/10*k]
            sage: reps is G.get_BT_reps()
            False
        """
        if self._stored_BT_reps is not None:
            return list(self._stored_BT_reps)
        if self._found_BT_reps is None:
            self._found_BT_reps = self._search_BT_reps()
        return list(self._found_BT_reps)

    def _search_BT_reps(self):
        r"""
        The search of the old ``get_BT_reps``: a random walk in ``Gn`` (``Gn.enumerate_elements(random=p > 17)``, products
        ``r1 * elt0 * r2`` with ``r1``, ``r2`` random among the representatives found so far) keeping the elements
        ``elt`` with ``(iota(elt)[0, 0] - 1)`` of positive valuation, not in the same coset of ``Gpn`` as a representative
        already found, and such that ``iota(elt) * [[i, 1], [-1, 0]]`` lies in `\Gamma_0(p)` for a matrix not yet used (one
        representative for each of the `p` matrices, `p + 1` in all with the identity). The draws are those of the old code
        (the Sage random generator): the same ``set_random_seed`` gives the same representatives. No iteration bound (an
        old defect, kept: a level with no solution never ends).

        EXAMPLES::

            sage: from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: G = BigArithGroup.from_orders(5, 6, 1, seed=2)
            sage: reps = G.get_BT_reps(); len(reps), reps[0], all(r.reduced_norm() == 1 for r in reps)
            (6, 1, True)
        """
        if hasattr(self.Gpn, "nebentypus"):
            raise NotImplementedError("a level with a nebentypus: not ported (WP 2c)")
        reps = [self.Gpn.B(1)] + [None for i in range(self.p)]
        emb = self.get_embedding(20)
        matrices = [(i + 1, matrix(QQ, 2, 2, [i, 1, -1, 0])) for i in range(self.p)]
        wp = self.wp()
        lam = self._lam(wp)
        n_iters = 0
        random = False if self.p <= 17 else True  # as old: hardcoded bound
        for elt0 in self.Gn.enumerate_elements(random=random):
            replist = [r for r in reps if r is not None]
            elt = replist[ZZ.random_element(0, len(replist))] * elt0 * replist[ZZ.random_element(0, len(replist))]
            n_iters += 1
            new_inv = elt**-1
            embelt = emb(elt)
            sk = lam * new_inv * wp**-1
            if (embelt[0, 0] - 1).valuation() > 0 and all(
                not self.is_in_Gpn_order(o * new_inv) for o in reps if o is not None
            ):
                local_condition = getattr(self, "local_condition", None)  # plectic hook (Stage 4), as old
                if local_condition is not None and (
                    (local_condition(sk)[0, 0] - 1).valuation() == 0 or (local_condition(sk)[1, 0]).valuation() == 0
                ):
                    continue
                for idx, o1 in enumerate(matrices):
                    i, mat = o1
                    if is_in_gamma0loc(embelt * mat, det_condition=False):
                        reps[i] = set_immutable(elt)
                        del matrices[idx]
                        if len(matrices) == 0:
                            return reps
                        break

    def do_tilde(self, g, wp=None):
        r"""
        The conjugate ``wp * g * wp / lam`` (`lam` minus the reduced norm of ``wp``).

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: g = G.get_BT_reps()[1]; G.do_tilde(g) == -G.wp() * g * G.wp() / 5
            True
        """
        if wp is None:
            wp = self.wp()
        ans = 1 / self._lam(wp) * wp * g * wp
        set_immutable(ans)
        return ans

    def get_BT_reps_twisted(self):
        r"""
        ``[1] + [do_tilde(g) for g in get_BT_reps()[1:]]``.

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.get_BT_reps_twisted()[0], len(G.get_BT_reps_twisted())
            (1, 6)
        """
        def compute():
            ans = [self.Gn.B(1)] + [self.do_tilde(g) for g in self.get_BT_reps()[1:]]
            for o in ans:
                set_immutable(o)
            return ans

        return list(self._memo("BT_reps_twisted", compute))

    def get_gis(self):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: all(g * h == 1 for g, h in zip(G.get_gis(), G.get_BT_reps()))
            True
        """
        return list(self._memo("gis", lambda: [g**-1 for g in self.get_BT_reps()]))

    def get_gitildes(self):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.get_gitildes()[0]
            1
        """
        return list(self._memo("gitildes", lambda: [self.Gn.B(1)] + [g**-1 for g in self.get_BT_reps_twisted()[1:]]))

    def get_gis_local(self, prec):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.get_gis_local(10)[1] == G.embed(G.get_gis()[1], 10)
            True
        """
        return self._memo(("gis_local", prec), lambda: [self.embed(o, prec) for o in self.get_gis()])

    def get_gitildes_local(self, prec):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.get_gitildes_local(10)[1] == G.embed(G.get_gitildes()[1], 10)
            True
        """
        return self._memo(("gitildes_local", prec), lambda: [self.embed(o, prec) for o in self.get_gitildes()])

    def get_Up_reps(self):
        r"""
        The `U_p` representatives (:func:`darmonpoints.sgroups.hecke.up_reps`; a fresh list at every call).

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: len(G.get_Up_reps())
            5
            sage: all(u * G.wp() * g == -5 for u, g in zip(G.get_Up_reps(), G.get_BT_reps()[1:]))
            True
        """
        return list(self._memo("Up_reps", lambda: hecke.up_reps(self)))

    def get_Up_reps_bianchi(self, pi, pi_bar):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.get_Up_reps_bianchi(1, 1)
            Traceback (most recent call last):
            ...
            NotImplementedError: Bianchi: experimental.plectic
        """
        raise NotImplementedError("Bianchi: experimental.plectic")

    # ------------------------------------------------------------------ the tree

    def edge_from_quaternion(self, gamma):
        r"""
        The (immutable) edge of the Bruhat-Tits tree of ``gamma`` (a quaternion): the opposite of the edge of
        ``embed(gamma^bar, 20)`` scaled to have a unit entry.

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: e = G.edge_from_quaternion(G.get_BT_reps()[1]); e.is_immutable(), e.dimensions()
            (True, (2, 2))
            sage: len({G.edge_from_quaternion(g) for g in G.get_BT_reps()})
            6
        """
        p = self.norm_p
        g = self.embed(gamma.conjugate(), 20)
        vv = min([o.valuation() for o in g.list()])
        g = p**-vv * g
        e = self.BT.opposite(self.BT.edge(g))
        e.set_immutable()
        return e

    def edges_leaving_even_vertex(self, gamma):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: len(G.edges_leaving_even_vertex(G.wp()))
            6
        """
        return [g * gamma for g in self.get_BT_reps()]

    def edges_entering_odd_vertex(self, gamma):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: len(G.edges_entering_odd_vertex(G.wp()))
            6
        """
        return [g * gamma for g in self.get_BT_reps_twisted()]

    def subdivide(self, edgelist, parity, depth):
        r"""
        The edges of the ``depth``-th subdivision of ``edgelist`` (a list of :class:`Edge`), ``parity`` telling
        whether the representatives used are the twisted ones (even) or not (odd).

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: from darmonpoints.sgroups.bt_tree import Edge
            sage: len(G.subdivide([Edge(False, o) for o in G.get_BT_reps_twisted()], 1, 1)), G.subdivide([], 1, 2)
            (30, [])
        """
        if depth < 0:
            return []
        if depth == 0:
            for rev, gamma in edgelist:
                set_immutable(gamma)
            return edgelist
        newE = []
        for rev, gamma in edgelist:
            if parity % 2 == 0:
                newE.extend([Edge(not rev, e * gamma) for e in self.get_BT_reps_twisted()[1:]])
            else:
                newE.extend([Edge(not rev, e * gamma) for e in self.get_BT_reps()[1:]])
        return self.subdivide(newE, 1 - parity, depth - 1)

    def get_covering(self, depth):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: len(G.get_covering(1)), len(G.get_covering(2)), G.get_covering(0)
            (6, 30, [])
        """
        return self.subdivide([Edge(False, o) for o in self.get_BT_reps_twisted()], 1, depth - 1)

    def get_Zp_covering(self, depth):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: len(G.get_Zp_covering(1))
            5
        """
        return self.subdivide([Edge(False, o) for o in self.get_BT_reps_twisted()[1:]], 1, depth - 1)

    def get_edges_upto(self, depth):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: len(G.get_edges_upto(2))
            36
        """
        return [gamma for d in range(depth + 1) for rev, gamma in self.get_covering(d)]

    def construct_edge_reps(self, depth):
        r"""
        ``{edge_from_quaternion(gamma): gamma}`` for the ``gamma`` of :meth:`get_edges_upto`.

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: d = G.construct_edge_reps(1); len(d), all(k.is_immutable() for k in d)
            (6, True)
        """
        return self._memo(
            ("edge_reps", depth),
            lambda: {self.edge_from_quaternion(gamma): gamma for gamma in self.get_edges_upto(depth)},
        )

    # ------------------------------------------------------------------ the amalgam

    def get_amalgam_reps(self):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: [len(x) for x in G.get_amalgam_reps()]
            [6, 6]
        """
        return self._memo("amalgam_reps", lambda: amalgam.amalgam_reps(self))

    def reduce_in_amalgam(self, x, return_word=False, check=False):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: x = G.get_BT_reps()[1] * G.get_BT_reps_twisted()[2]
            sage: a, wd = G.reduce_in_amalgam(x, return_word=True); G.is_in_Gpn_order(a), len(wd)
            (True, 2)
            sage: G.reduce_in_amalgam(x, return_word=True, check=True) == (a, wd)
            True
        """
        return amalgam.reduce_in_amalgam(self, x, return_word=return_word, check=check)

    def coset_reps(self):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.coset_reps() == G.get_BT_reps()
            True
        """
        return amalgam.coset_reps(self)

    def get_coset_ti(self, x):
        r"""
        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: g = G.get_BT_reps()[2]; G.get_coset_ti(g)
            (1, 2)

        A mutable matrix (`D = 1`) is accepted and left mutable::

            sage: G = BigArithGroup.from_orders(5, 1, 11, seed=2); m = matrix(QQ, 2, 2, [1, 0, 0, 1])
            sage: G.get_coset_ti(m)[1], m.is_mutable()
            (0, True)
        """
        x = frozen(x)
        return self._memo(("coset_ti", x), lambda: amalgam.coset_ti(self, x))

    # ------------------------------------------------------------------ checks

    def check_orders(self):
        r"""
        Check the orders of ``Gn`` and ``Gpn``: reduced discriminants `D N` and `D N p`, ``Gpn``'s order contained in
        ``Gn``'s with `\ZZ`-index `p` (`p + 1` is the index of the unit groups, not of the orders), and the splitting
        sends ``Gn``'s order into the Eichler order of level `p^{v_p(N)}` of `M_2(\ZZ_p)` and ``Gpn``'s order into
        the one of level `p^{v_p(N)+1}` (the same `\iota_p` for both). ``StoredGroupMismatch`` on the first failure; returns True.

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G.check_orders()
            True
        """
        p, D, N = self.p, self.discriminant, self.level
        for name, H, M in (("Gn", self.Gn, N), ("Gpn", self.Gpn, p * N)):
            disc = _as_integer(H.order_discriminant())
            if disc != D * M:
                raise StoredGroupMismatch("%s: the order has reduced discriminant %s, not %s" % (name, disc, D * M))
        basis_n, basis_pn = self.Gn._get_O_basis(), self.Gpn._get_O_basis()
        for b in basis_pn:
            if not self.Gn._is_in_order(b):
                raise StoredGroupMismatch("the order of Gpn is not contained in the order of Gn")
        dn = matrix(QQ, [_flat(b) for b in basis_n]).determinant()
        dpn = matrix(QQ, [_flat(b) for b in basis_pn]).determinant()
        index = abs(dpn / dn)
        if index != p:
            raise StoredGroupMismatch("the index of the order of Gpn in the order of Gn is %s, not %s" % (index, p))
        if self.discriminant != 1:
            e = N.valuation(p)
            prec = 20 + e
            for name, basis, k in (("Gn", basis_n, e), ("Gpn", basis_pn, e + 1)):
                for b in basis:
                    m = self.embed(b, prec)
                    if min(x.valuation() for x in m.list()) < 0 or m[1, 0].valuation() < k:
                        raise StoredGroupMismatch(
                            "the p-adic splitting does not send the order of %s into the Eichler order of level p^%s" % (name, k)
                        )
        return True

    def _check_parts(self):
        r"""
        The checks of the old ``validate_sarithgroup`` on the data of a rebuilt group (``StoredGroupMismatch``): the
        stored splitting is a splitting of the algebra and sends the order of level `pN` to the Eichler order of
        level `p`; there are `p + 1` BT representatives, the first one 1, units of reduced norm 1 of the order of
        level `N`, in pairwise distinct cosets of the order of level `pN`; plus :meth:`check_orders`.

        EXAMPLES::

            sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
            sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
            sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
            sage: G._check_parts()
            True
        """
        Gn, Gpn = self.Gn, self.Gpn
        p = self.p
        if self.discriminant == 1:
            prec = 20
        else:
            a, b = Gn.B.invariants()
            prec = int(self._record.padic_splitting["prec"]) if self._record is not None else self._prec
            _, II, JJ, KK = self.local_splitting(prec)
            one = II.parent()(1)
            if II * II != a * one or JJ * JJ != b * one or II * JJ != -JJ * II:
                raise StoredGroupMismatch("The p-adic splitting is not a splitting of the quaternion algebra")
        for o in Gpn._get_O_basis():
            if not is_in_gamma0loc(self.embed(o, prec), det_condition=False):
                raise StoredGroupMismatch("The p-adic splitting does not send the order of level pN to an Eichler order")
        reps = self.get_BT_reps()
        if len(reps) != p + 1 or reps[0] != 1:
            raise StoredGroupMismatch("Expected %s representatives of the Bruhat-Tits edges, starting with 1" % (p + 1))
        for r in reps:
            if self._norm(r) != 1 or not Gn._is_in_order(r):
                raise StoredGroupMismatch("BT representative %s is not a unit of norm 1 of the order of level N" % r)
        for i, r in enumerate(reps):
            rinv = r**-1
            for s in reps[:i]:
                if self.is_in_Gpn_order(s * rinv):
                    raise StoredGroupMismatch("Two BT representatives are in the same coset")
        self.check_orders()
        return True


def _build_groups(p, D, N, grouptype, use_shapiro, seed, abtuple, GnBasis, GpnBasis, Gn, Gpn):
    r"""
    The two arithmetic groups of :meth:`BigArithGroup.from_orders` (those not given): ``MatrixGroup`` for `D = 1`, the
    Fuchsian groups of the orders of level `N` and `pN` (``Gpn``'s order inside ``Gn``'s: the intersection with an Eichler
    order of level `p`, or a given basis) for `D > 1`.

    EXAMPLES::

        sage: from darmonpoints.sgroups.bigarith import _build_groups
        sage: Gn, Gpn = _build_groups(ZZ(5), ZZ(6), ZZ(1), "PSL2", True, 2, None, None, None, None, None)
        sage: Gn.level, Gpn.level, Gpn.ngens(), Gn.B is Gpn.B
        (1, 5, 0, True)
    """
    if D == 1:
        if Gn is None:
            Gn = MatrixGroup(N, grouptype=grouptype)
        if Gpn is None:
            Gpn = MatrixGroup(p * N, grouptype=grouptype, compute_presentation=not use_shapiro)
        return Gn, Gpn
    seedkw = {} if seed is None else {"seed": seed}
    if Gn is not None:
        QA = Gn.QA
    elif abtuple is not None:
        QA = QuaternionAlgebra(QQ, *abtuple, **seedkw)
    else:
        QA = QuaternionAlgebra(QQ, *SageQuaternionAlgebra(D).invariants(), **seedkw)
    if QA.B.discriminant() != D:
        raise ValueError("the quaternion algebra has discriminant %s, not %s" % (QA.B.discriminant(), D))
    if Gn is None:
        On = order_from_basis(QA, GnBasis) if GnBasis is not None else eichler_order(QA, N, **seedkw)
        Gn = FuchsianGroup.from_order(On, level=N, grouptype=grouptype, seed=seed)
    if Gpn is None:
        if GpnBasis is not None:
            Opn = order_from_basis(QA, GpnBasis)
        else:
            Opn = Gn._order.intersect(eichler_order(QA, p, **seedkw))
        Gpn = FuchsianGroup.from_order(
            Opn, level=p * N, grouptype=grouptype, compute_presentation=not use_shapiro, seed=seed
        )
    Gpn.B = Gn.B  # one algebra object (as the old: info_magma.B)
    return Gn, Gpn


def make_big_arith_group(
    p, quat_data, level, base=None, grouptype=None, seed=None, use_sage_db=False, magma=None, logfile=None, **kwargs
):
    r"""
    The keyword-compatible successor of the old factory ``sarithgroup.BigArithGroup(p, quat_data, level, base, grouptype,
    seed, use_sage_db, magma, logfile, **kwargs)``: ``quat_data`` is a discriminant or a pair `(a, b)`; returns
    :meth:`BigArithGroup.from_orders`, or :meth:`BigArithGroup.from_parts` if ``store=`` (a
    :class:`~darmonpoints.groups.store.Store`, looked up for `(p, D, N)`) is given and holds the level (then ``None`` from the
    store raises ``ValueError``). ``magma``, ``use_sage_db``, ``logfile``, ``backend``, ``implementation`` ``"pari"``
    are accepted and ignored (no Magma; ``logfile`` was a Magma log); ``outfile``, ``use_shapiro``, ``GnBasis``,
    ``GpnBasis``, ``Gn``, ``Gpn``, ``wp``, ``BT_reps`` as in :meth:`from_orders`; ``padic_splitting`` (the old stored-splitting
    dictionary) is not accepted: use ``splitting=(I, J)``; ``Omax_magma``, ``info_magma``, ``extra_q``: ``extra_q != 1`` and
    ``character``, ``nscartan`` raise ``NotImplementedError`` (MAP row 374, not ported).

    EXAMPLES::

        sage: from darmonpoints.sgroups.bigarith import make_big_arith_group
        sage: G = make_big_arith_group(5, 6, 1, seed=2, magma=None, use_sage_db=False); G.p, G.discriminant
        (5, 6)
        sage: make_big_arith_group(5, 6, 1, nscartan=3)
        Traceback (most recent call last):
        ...
        NotImplementedError: nscartan: not ported (MAP row 374)
    """
    for key in ("nscartan", "character"):
        if kwargs.pop(key, None) is not None:
            raise NotImplementedError("%s: not ported (MAP row 374)" % key)
    if kwargs.pop("implementation", None) not in (None, "pari"):
        raise NotImplementedError("implementation: not ported (MAP row 374)")
    if kwargs.pop("backend", None) not in (None, "pari"):
        raise NotImplementedError("backend: no Magma backend (WP 2c)")
    if kwargs.pop("extra_q", 1) != 1:
        raise NotImplementedError("extra_q: not ported (MAP row 374)")
    kwargs.pop("Omax_magma", None)
    kwargs.pop("info_magma", None)
    store = kwargs.pop("store", None)
    abtuple = None
    try:
        D = ZZ(quat_data)
    except TypeError:
        abtuple = tuple(quat_data)
        D = ZZ(SageQuaternionAlgebra(QQ, *abtuple).discriminant())
    if store is not None:
        parts = store.load_parts(p, D, level, grouptype or "PSL2")
        if parts is None:
            raise ValueError("(p, D, N) = (%s, %s, %s) is not in the store" % (p, D, level))
        record, Gn, Gpn = parts
        return BigArithGroup.from_parts(record, Gn, Gpn, seed=seed, outfile=kwargs.get("outfile"))
    return BigArithGroup.from_orders(
        p, D, level, grouptype=grouptype or "PSL2", seed=seed, base=base, abtuple=abtuple, **kwargs
    )


def _flat(b):
    r"""
    The coordinates of a basis element of an order: the entries of a matrix (`D = 1`), the coefficients of a quaternion.

    EXAMPLES::

        sage: from darmonpoints.sgroups.bigarith import _flat
        sage: _flat(matrix(QQ, 2, 2, [1, 2, 3, 4])), _flat(QuaternionAlgebra(QQ, 6, 5)([1, 2, 3, 4]))
        ([1, 2, 3, 4], [1, 2, 3, 4])
    """
    return b.list() if hasattr(b, "rows") else list(b)


def _as_integer(d):
    try:
        return ZZ(d)
    except TypeError:
        return ZZ(d.gen())
