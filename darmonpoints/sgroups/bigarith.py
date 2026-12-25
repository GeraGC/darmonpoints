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

from sage.all import QQ, ZZ, Qp, matrix

from ..core.errors import StoredGroupMismatch
from . import amalgam, hecke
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
        self.BT = BruhatTitsTree(self.p) if self.p.is_prime() else None

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_parts(cls, record, Gn, Gpn, validate=True, seed=None, outfile=None):
        r"""
        The S-arithmetic group of a stored entry: ``record`` is the :class:`~darmonpoints.groups.schema.SArithRecord`
        and ``Gn``, ``Gpn`` the two Fuchsian groups of
        :meth:`~darmonpoints.groups.store.Store.load_parts` (levels `N` and `pN`). The splitting, ``wp`` (checked by
        :meth:`set_wp`) and the BT representatives come from the record. With ``validate`` the checks of
        :meth:`_check_parts` run (``StoredGroupMismatch``). ``NotImplementedError`` at `p = 2`. With ``outfile``, the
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
        self.set_wp(record.wp)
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
        fwrite("# R with basis %s" % self.Gn._get_basis_invmat().inverse().columns(), outfile)
        fwrite("# R(p) with basis %s" % self.Gpn._get_basis_invmat().inverse().columns(), outfile)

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
        """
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
            if self._record is None:
                raise NotImplementedError("a splitting from scratch: part ii")
            II, JJ = self._record.splitting(prec)
            res = (II.parent()(1), II, JJ, II * JJ)
            self._split_memo[prec] = res
        self._current_splitting = res
        return res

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
        epsinv = matrix(QQ, 2, 2, [0, -1, self.prime(), 0]) ** -1
        set_immutable(wp)
        ans = 0
        if not is_in_gamma0loc(self.embed(wp, 20) * epsinv, det_condition=False):
            ans += 1
        if not all(self.Gpn._is_in_order(wp**-1 * g * wp) for g in self.Gpn._get_O_basis()):
            ans += 2
        if not self.Gpn._is_in_order(wp):
            ans += 4
        if ans > 0:
            raise TypeError("Wrong wp (code %s)" % ans)
        self._wp = wp
        self._cache.clear()
        return self._wp

    def wp(self, **kwargs):
        r"""
        The Atkin-Lehner element (set by :meth:`set_wp`). Part i has no search: ``NotImplementedError`` if none was set.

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
            raise NotImplementedError("the search for wp is part ii of WP 2c")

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
        raise NotImplementedError("the search for the BT representatives is part ii of WP 2c")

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
        """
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
        dn = matrix(QQ, [list(b) for b in basis_n]).determinant()
        dpn = matrix(QQ, [list(b) for b in basis_pn]).determinant()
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
        a, b = Gn.B.invariants()
        prec = int(self._record.padic_splitting["prec"])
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
            if r.reduced_norm() != 1 or not Gn._is_in_order(r):
                raise StoredGroupMismatch("BT representative %s is not a unit of norm 1 of the order of level N" % r)
        for i, r in enumerate(reps):
            rinv = r**-1
            for s in reps[:i]:
                if self.is_in_Gpn_order(s * rinv):
                    raise StoredGroupMismatch("Two BT representatives are in the same coset")
        self.check_orders()
        return True


def _as_integer(d):
    try:
        return ZZ(d)
    except TypeError:
        return ZZ(d.gen())
