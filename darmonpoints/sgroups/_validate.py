r"""
The checks of a stored S-arithmetic group (WP 2c part iii), private module: the public names are re-exported by
:mod:`darmonpoints.sgroups.store` (which also needs ``groups.store``; this module does not, so that
``sgroups.bigarith`` can use it).

- :func:`check_stored_splitting` / :func:`congruence`: the checker of a stored p-adic splitting (cancelled WP 2c0);
- :func:`check_record`: what can be checked on the decoded record and the two Fuchsian groups, before the
  S-arithmetic object exists;
- :func:`validate_group`: all the checks of a :class:`~darmonpoints.sgroups.bigarith.BigArithGroup`;
- :func:`sarithgroup_invariants`: ``wp``, BT and `U_p` representatives and the splitting, as stored under ``checks``.

Every failed check raises ``StoredGroupMismatch`` with a message that starts with the name of the field.
"""

import dataclasses

from sage.all import QQ, ZZ, Infinity, matrix

from ..core.errors import StoredGroupMismatch
from ..groups import schema
from ..core.records import encode_quaternion, encode_rational
from .hecke import decode_hecke_reps, validate_hecke_reps

KNOWN_BACKENDS = (None, "magma", "pari")


def _fail(field, msg):
    raise StoredGroupMismatch("%s: %s" % (field, msg))


def fuchsian_relpath(D, M, grouptype="PSL2"):
    r"""
    The path of the file of a Fuchsian group in a store (private copy of ``groups.store.fuchsian_relpath``).

    EXAMPLES::

        sage: from darmonpoints.sgroups._validate import fuchsian_relpath
        sage: fuchsian_relpath(6, 5)
        'fuchsian/EO_6_5/PSL2.json.gz'
    """
    return "fuchsian/EO_%s_%s/%s.json.gz" % (int(D), int(M), grouptype)


def lattice_hnf(vectors):
    r"""
    A canonical form of the `\ZZ`-module spanned by rational coordinate vectors (as ``groups.store.lattice_hnf``).

    EXAMPLES::

        sage: from darmonpoints.sgroups._validate import lattice_hnf
        sage: lattice_hnf([[1, 0], [0, 1/2]]) == lattice_hnf([[1, 1/2], [0, -1/2]])
        True
        sage: lattice_hnf([[1, 0], [0, 1/2]]) == lattice_hnf([[1, 0], [0, 1]])
        False
    """
    M = matrix(QQ, [list(v) for v in vectors])
    d = M.denominator()
    H = (d * M).change_ring(ZZ).hermite_form(include_zero_rows=False)
    return (d, tuple(tuple(row) for row in H.rows()))


def first_difference(a, b, prefix=""):
    r"""
    The first difference between two JSON-like values, or None (private copy of ``groups.store.first_difference``).

    EXAMPLES::

        sage: from darmonpoints.sgroups._validate import first_difference
        sage: first_difference({"a": [1, 2]}, {"a": [1, 3]}), first_difference([1], [1])
        ('a.1: 2 != 3', None)
    """
    if type(a) != type(b):
        return "%s: %s != %s" % (prefix or "value", type(a).__name__, type(b).__name__)
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return "%s%s: only in one of them" % (prefix, k)
            d = first_difference(a[k], b[k], "%s%s." % (prefix, k))
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return "%s: lengths %s != %s" % (prefix.rstrip("."), len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, "%s%s." % (prefix, i))
            if d:
                return d
        return None
    return None if a == b else "%s: %r != %r" % (prefix.rstrip("."), a, b)


# ---------------------------------------------------------------------------------- the stored splitting


@dataclasses.dataclass(frozen=True)
class SplittingCheck:
    r"""
    The result of :func:`check_stored_splitting`. ``relations``, ``order_Gn``, ``order_Gpn``, ``agreement`` and
    ``congruence`` are ``"ok"``, ``"failed"`` or ``"skipped"`` (the data for the criterion was not given; a skipped
    criterion is never reported as passed). ``n_rel`` is the least valuation of the residuals of the relations,
    ``congruence_valuation`` the least valuation of the difference with the reference. ``failures`` is a tuple of
    ``(field, message)``.
    """

    p: object
    prec: object
    n_rel: object
    delta: object
    relations: str
    order_Gn: str
    order_Gpn: str
    agreement: str
    congruence: str
    congruence_valuation: object
    failures: tuple

    @property
    def ok(self):
        return not self.failures

    def raise_if_failed(self):
        r"""
        ``StoredGroupMismatch`` with the first failure, if there is one; otherwise ``self``.

        EXAMPLES::

            sage: from darmonpoints.sgroups._validate import check_stored_splitting
            sage: data = {"abtuple": ["1", "1"], "padic_splitting": {"p": 5, "prec": 10, "I": ["1", "0", "0", "-1"],
            ....:         "J": ["0", "1", "1", "0"]}}
            sage: check_stored_splitting(data).raise_if_failed().ok
            True
            sage: data["padic_splitting"]["J"] = ["0", "1", "2", "0"]
            sage: check_stored_splitting(data).raise_if_failed()
            Traceback (most recent call last):
            ...
            StoredGroupMismatch: padic_splitting: The p-adic splitting is not a splitting of the quaternion algebra (residual valuation 0 < 10)
        """
        if self.failures:
            _fail(*self.failures[0])
        return self


def _parse_splitting(spl):
    """``(p, prec, I, J)`` of a stored splitting dictionary, the matrices over QQ."""
    try:
        p, prec = ZZ(spl["p"]), ZZ(spl["prec"])
        entries = []
        for key in ("I", "J"):
            if not isinstance(spl[key], (list, tuple)) or len(spl[key]) != 4:
                raise ValueError("%s does not have 4 entries" % key)
            entries.append(matrix(QQ, 2, 2, [QQ(x) for x in spl[key]]))
    except (TypeError, ValueError, KeyError, ArithmeticError) as e:
        _fail("padic_splitting", "cannot decode the stored splitting (%r)" % e)
    if not p.is_prime():
        _fail("padic_splitting.p", "%s is not a prime" % p)
    if prec < 1:
        _fail("padic_splitting.prec", "%s is not a positive precision" % prec)
    return p, prec, entries[0], entries[1]


def _min_valuation(entries, p):
    return min((QQ(x).valuation(p) for x in entries), default=Infinity)


def _splitting_entries(x):
    """The 8 rationals of I and J of: a splitting dictionary, the data of a file, a record, or a pair ``(I, J)``."""
    if hasattr(x, "padic_splitting"):
        x = x.padic_splitting
    if isinstance(x, dict) and "padic_splitting" in x:
        x = x["padic_splitting"]
    if isinstance(x, dict):
        _, _, I, J = _parse_splitting(x)
    else:
        I, J = x
    return [QQ(v.lift()) if hasattr(v, "lift") else QQ(v) for M in (I, J) for v in (M.list() if hasattr(M, "list") else M)]


def congruence(new, reference, n_rel, P, delta=None, p=None):
    r"""
    Whether the splitting ``new`` is the splitting ``reference`` at its real precision: ``(accepted, v)`` where ``v``
    is the least valuation of the differences of the entries of `I` and `J`, and ``accepted`` is
    ``v >= min(n_rel, P) - delta``. ``new`` and ``reference`` are splitting dictionaries, data of files, records or
    pairs ``(I, J)``; ``delta`` defaults to `v_p(2)`; ``p`` is read from ``new`` if not given.

    This is the only check that sees a changed embedding: every consistent conjugate satisfies the relations and can
    satisfy the order conditions.

    EXAMPLES::

        sage: from darmonpoints.sgroups._validate import congruence
        sage: ref = {"p": 3, "prec": 10, "I": ["1", "0", "0", "-1"], "J": ["0", "1", "1", "0"]}
        sage: new = dict(ref, I=[str(1 + 3^9), "0", "0", "-1"])
        sage: congruence(new, ref, 10, 10), congruence(new, ref, 9, 10)
        ((False, 9), (True, 9))
        sage: ref2 = dict(ref, p=2); new2 = dict(ref2, I=[str(1 + 2^9), "0", "0", "-1"])
        sage: congruence(new2, ref2, 10, 10), congruence(new2, ref2, 11, 11)
        ((True, 9), (False, 9))
    """
    if p is None:
        spl = new.padic_splitting if hasattr(new, "padic_splitting") else new
        spl = spl.get("padic_splitting", spl) if isinstance(spl, dict) else spl
        if not isinstance(spl, dict):
            raise ValueError("p is needed to compare two pairs of matrices")
        p = ZZ(spl["p"])
    p = ZZ(p)
    if delta is None:
        delta = ZZ(2).valuation(p)
    v = _min_valuation([x - y for x, y in zip(_splitting_entries(new), _splitting_entries(reference))], p)
    return v >= min(n_rel, P) - delta, v


def _record_view(x):
    """``(abtuple, Gn basis or None, Gpn basis or None, splitting dict, checks dict or None, p or None)``."""
    if isinstance(x, schema.SArithRecord):
        return (
            x.abtuple,
            [o.coefficient_tuple() for o in x.Gn_O_basis],
            [o.coefficient_tuple() for o in x.Gpn_O_basis],
            x.padic_splitting,
            x.extra.get("checks"),
            x.p,
        )
    try:
        abtuple = tuple(QQ(c) for c in x["abtuple"])
        bases = []
        for key in ("Gn_O_basis", "Gpn_O_basis"):
            basis = x.get(key)
            bases.append(None if basis is None else [[QQ(c) for c in v] for v in basis])
            if basis is not None and any(len(v) != 4 for v in bases[-1]):
                raise ValueError("%s: a quaternion has 4 coordinates" % key)
        a, b = abtuple
        spl = x["padic_splitting"]
    except (TypeError, ValueError, KeyError, ArithmeticError) as e:
        _fail("padic_splitting", "cannot decode the data of the splitting check (%r)" % e)
    return abtuple, bases[0], bases[1], spl, x.get("checks"), x.get("p")


def check_stored_splitting(record_or_data, reference=None, delta=None):
    r"""
    Check the stored p-adic splitting of an S-arithmetic entry (an
    :class:`~darmonpoints.groups.schema.SArithRecord`, or the dictionary of the file; synthetic data need only
    ``abtuple`` and ``padic_splitting``) in exact rational arithmetic on the stored digits, returning a
    :class:`SplittingCheck`:

    (a) relations: the residuals of `I^2 = a`, `J^2 = b`, `IJ = -JI` and the traces of `I`, `J` have valuation at
        least the recorded precision `P`;
    (b) order: the images `c_0 + c_1 I + c_2 J + c_3 IJ` of the basis of ``Gn_O_basis`` are `p`-integral, those of
        ``Gpn_O_basis`` also have the lower left entry divisible by `p` (skipped, and reported as skipped, without a
        non-empty basis);
    (c) agreement: ``checks.padic_splitting``, if present, is the stored splitting, string by string;
    (d) congruence with ``reference`` (see :func:`congruence`), if one is given.

    EXAMPLES::

        sage: from darmonpoints.sgroups._validate import check_stored_splitting
        sage: data = {"abtuple": ["1", "1"], "padic_splitting": {"p": 2, "prec": 10, "I": ["1", "0", "0", "-1"],
        ....:         "J": ["0", "1", "1", "0"]}}
        sage: r = check_stored_splitting(data, reference=data)
        sage: r.ok, r.relations, r.order_Gpn, r.agreement, r.congruence, r.delta
        (True, 'ok', 'skipped', 'skipped', 'ok', 1)
    """
    abtuple, basis_n, basis_pn, spl, checks, rec_p = _record_view(record_or_data)
    p, prec, I, J = _parse_splitting(spl)
    if delta is None:
        delta = ZZ(2).valuation(p)
    failures = []
    if rec_p is not None and ZZ(rec_p) != p:
        failures.append(("padic_splitting.p", "The stored p-adic splitting is at %s, not at %s" % (p, rec_p)))
    a, b = (QQ(c) for c in abtuple)
    # (a)
    residuals = (I * I - a).list() + (J * J - b).list() + (I * J + J * I).list() + [I.trace(), J.trace()]
    n_rel = _min_valuation(residuals, p)
    relations = "ok"
    if not n_rel >= prec:
        relations = "failed"
        failures.append(
            ("padic_splitting", "The p-adic splitting is not a splitting of the quaternion algebra (residual valuation %s < %s)" % (n_rel, prec))
        )
    # (b)
    K = I * J
    status = {}
    for key, basis, k in (("Gn", basis_n, 0), ("Gpn", basis_pn, 1)):
        if not basis:
            status[key] = "skipped"
            continue
        status[key] = "ok"
        for c in basis:
            m = c[0] + c[1] * I + c[2] * J + c[3] * K
            if _min_valuation(m.list(), p) < 0 or m[1, 0].valuation(p) < k:
                status[key] = "failed"
                failures.append(
                    ("padic_splitting", "The p-adic splitting does not send the order of %s to an Eichler order of level p^%s" % (key, k))
                )
                break
    # (c)
    agreement = "skipped"
    if checks is not None and "padic_splitting" in checks:
        agreement = "ok" if checks["padic_splitting"] == [spl["I"], spl["J"]] else "failed"
        if agreement == "failed":
            failures.append(("checks", "checks.padic_splitting is not the stored splitting"))
    # (d)
    cong, v = "skipped", None
    if reference is not None:
        ref_spl = reference.padic_splitting if hasattr(reference, "padic_splitting") else reference
        if isinstance(ref_spl, dict):
            ref_spl = ref_spl.get("padic_splitting", ref_spl)
        accepted, v = congruence(spl, reference, n_rel, prec, delta=delta, p=p)
        if isinstance(ref_spl, dict) and ZZ(ref_spl["p"]) != p:
            accepted = False
        cong = "ok" if accepted else "failed"
        if not accepted:
            failures.append(
                ("padic_splitting", "not congruent to the reference splitting (valuation of the difference %s, needed %s)" % (v, min(n_rel, prec) - delta))
            )
    return SplittingCheck(p, prec, n_rel, delta, relations, status["Gn"], status["Gpn"], agreement, cong, v, tuple(failures))


# ---------------------------------------------------------------------------------- the record


def check_record(record, Gn, Gpn):
    r"""
    The checks of an S-arithmetic record and its two Fuchsian groups that need no S-arithmetic object: kind, schema
    version and backend; `p` prime, not dividing `D` or `N`; the grouptype, the algebra, the discriminant, the levels
    `N` and `pN`, the two orders; the keys ``files`` (if present); the stored splitting
    (:func:`check_stored_splitting`). Raises ``StoredGroupMismatch`` naming the field (``NotImplementedError`` at
    `p = 2`); returns True.

    EXAMPLES::

        sage: import os, dataclasses; from darmonpoints.groups.store import Store
        sage: from darmonpoints.sgroups._validate import check_record
        sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
        sage: check_record(rec, Gn, Gpn)
        True
        sage: check_record(dataclasses.replace(rec, level=ZZ(7)), Gn, Gpn)
        Traceback (most recent call last):
        ...
        StoredGroupMismatch: level: Gn has level 1, not N = 7
    """
    if record.kind != schema.SARITH_KIND:
        _fail("kind", "expected %s, got %s" % (schema.SARITH_KIND, record.kind))
    if record.schema_version not in schema.READABLE_SCHEMA_VERSIONS:
        _fail("schema_version", "unsupported version %s" % (record.schema_version,))
    header = record.extra.get("header")
    if header is not None:
        if not isinstance(header, dict) or header.get("backend") not in KNOWN_BACKENDS:
            _fail("header.backend", "unknown backend in the header %r" % (header,))
    p, D, N = record.p, record.discriminant, record.level
    if not p.is_prime():
        _fail("p", "%s is not a prime" % p)
    if D % p == 0:
        _fail("p", "p = %s divides the discriminant %s" % (p, D))
    if N % p == 0:
        _fail("level", "p = %s divides the level %s" % (p, N))
    if p == 2:
        raise NotImplementedError("p = 2: the p-adic splitting of an S-arithmetic group is not implemented (D2)")
    for name, H in (("Gn", Gn), ("Gpn", Gpn)):
        kind = getattr(H, "_grouptype", None)
        if kind != record.grouptype:
            _fail("grouptype", "%s has type %s, not %s" % (name, kind, record.grouptype))
        if tuple(H.B.invariants()) != tuple(record.abtuple):
            _fail("abtuple", "%s is in the algebra %s, not %s" % (name, tuple(H.B.invariants()), tuple(record.abtuple)))
    if Gn.B != record.B or Gpn.B is not Gn.B:
        _fail("abtuple", "The record and the two arithmetic groups are not in the same quaternion algebra")
    if record.B.discriminant() != D or Gn.discriminant != D or Gpn.discriminant != D:
        _fail("discriminant", "the algebra and the groups do not all have discriminant %s" % D)
    if Gn.level != N:
        _fail("level", "Gn has level %s, not N = %s" % (Gn.level, N))
    if Gpn.level != p * N:
        _fail("p", "Gpn has level %s, not p N = %s * %s" % (Gpn.level, p, N))
    for name, H, basis in (("Gn", Gn, record.Gn_O_basis), ("Gpn", Gpn, record.Gpn_O_basis)):
        stored = [o.coefficient_tuple() for o in basis]
        if len(stored) != 4 or lattice_hnf(stored) != lattice_hnf([H.B(o).coefficient_tuple() for o in H._get_O_basis()]):
            _fail(name + "_O_basis", "the stored basis does not span the order of %s" % name)
    files = record.extra.get("files")
    if files is not None:
        check_files(files, D, N, p, record.grouptype)
    check_stored_splitting(record).raise_if_failed()
    return True


def check_files(files, D, N, p, grouptype):
    r"""
    The keys ``files`` of a stored entry must point to the Fuchsian files of `(D, N)` and `(D, pN)`.

    EXAMPLES::

        sage: from darmonpoints.sgroups._validate import check_files
        sage: check_files({"Gn": "fuchsian/EO_6_1/PSL2.json.gz"}, 6, 1, 5, "PSL2")
        Traceback (most recent call last):
        ...
        StoredGroupMismatch: files.Gpn: None, expected 'fuchsian/EO_6_5/PSL2.json.gz'
    """
    if not isinstance(files, dict):
        _fail("files", "not a dictionary: %r" % (files,))
    for key, M in (("Gn", N), ("Gpn", p * N)):
        expected = fuchsian_relpath(D, M, grouptype)
        if files.get(key) != expected:
            _fail("files." + key, "%r, expected %r" % (files.get(key), expected))


# ---------------------------------------------------------------------------------- the group


def padic_splitting_at(G, prec):
    """``(I, J)`` of ``G`` at ``prec`` computed afresh (not the current splitting of the object, whose precision may be higher)."""
    if G._record is not None:
        return G._record.splitting(prec)
    return G._scratch_splitting(prec)


def sarithgroup_invariants(G, prec=None):
    r"""
    Invariants of the S-arithmetic group ``G`` that must be the same for a group and its rebuilt copy (besides
    those of its two arithmetic groups): ``wp``, ``BT_reps``, ``Up_reps`` and ``padic_splitting``, encoded as stored
    under ``checks``. The splitting is taken at ``prec`` (default: the stored precision if there is one, else the
    current one). ``NotImplementedError`` for `D = 1` (matrix groups are not stored).

    EXAMPLES::

        sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
        sage: from darmonpoints.sgroups._validate import sarithgroup_invariants
        sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
        sage: sarithgroup_invariants(BigArithGroup.from_parts(rec, Gn, Gpn)) == rec.extra["checks"]
        True
    """
    if G.discriminant == 1:
        raise NotImplementedError("matrix groups (D = 1) are not stored")
    if prec is None:
        prec = int(G._record.padic_splitting["prec"]) if G._record is not None else max(G._prec, 1)
    II, JJ = padic_splitting_at(G, prec)
    return {
        "wp": encode_quaternion(G.wp()),
        "BT_reps": [encode_quaternion(g) for g in G.get_BT_reps()],
        "Up_reps": [encode_quaternion(g) for g in G.get_Up_reps()],
        "padic_splitting": [schema.encode_padic_matrix(II), schema.encode_padic_matrix(JJ)],
    }


def check_wp(G, wp):
    r"""
    ``wp`` must pass the three tests of :meth:`~darmonpoints.sgroups.bigarith.BigArithGroup.set_wp` (in the Iwahori
    coset, normalises the order of level `pN`, lies in it) and have reduced norm `\pm p`.

    EXAMPLES::

        sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
        sage: from darmonpoints.sgroups._validate import check_wp
        sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
        sage: G = BigArithGroup.from_parts(rec, Gn, Gpn)
        sage: check_wp(G, G.wp())
        sage: check_wp(G, 5 * G.wp())
        Traceback (most recent call last):
        ...
        StoredGroupMismatch: wp: the reduced norm is 125, not p = 5 (up to sign)
    """
    code = G._wp_code(wp)
    if code:
        _fail("wp", "Wrong wp (code %s)" % code)
    n = G._norm(wp)
    if abs(n) != G.p:
        _fail("wp", "the reduced norm is %s, not p = %s (up to sign)" % (n, G.p))


def _parts_field(message):
    r"""
    The field named by a failure of ``BigArithGroup._check_parts`` / ``check_orders``.

    EXAMPLES::

        sage: from darmonpoints.sgroups._validate import _parts_field
        sage: _parts_field("Gn: the order has reduced discriminant 30, not 6")
        'Gn_O_basis'
        sage: _parts_field("the p-adic splitting does not send the order of Gpn into the Eichler order of level p^1")
        'padic_splitting'
    """
    if "p-adic splitting" in message:  # first: these messages may name the order of Gn or Gpn
        return "padic_splitting"
    if "BT representative" in message or "Bruhat-Tits" in message:
        return "BT_reps"
    if message.startswith("Gn:"):
        return "Gn_O_basis"
    if message.startswith("Gpn:") or "order of Gpn" in message:
        return "Gpn_O_basis"
    return "stored data"


def validate_group(G):
    r"""
    All the checks of the S-arithmetic group ``G``, raising ``StoredGroupMismatch`` with a message that starts with
    the name of the field; returns True. For a group of a stored record: :func:`check_record`, the stored Hecke
    representatives (norms, number, distinct cosets) and, if the entry has ``checks``, their equality with
    :func:`sarithgroup_invariants`. For every group: the grouptype, the levels, ``wp``, the `p + 1` BT
    representatives (first 1, units of norm 1 of the order of level `N`, all in distinct cosets), the orders
    (:meth:`~darmonpoints.sgroups.bigarith.BigArithGroup.check_orders`) and the splitting.

    EXAMPLES::

        sage: from darmonpoints.sgroups.bigarith import BigArithGroup
        sage: from darmonpoints.sgroups._validate import validate_group
        sage: validate_group(BigArithGroup.from_orders(5, 6, 1, seed=2))
        True
    """
    Gn, Gpn, p, D, N = G.Gn, G.Gpn, G.p, G.discriminant, G.level
    record = G._record
    if record is not None:
        for name, mine, stored in (("p", p, record.p), ("discriminant", D, record.discriminant), ("level", N, record.level)):
            if mine != stored:
                _fail(name, "the group has %s, the record %s" % (mine, stored))
        check_record(record, Gn, Gpn)
    else:
        if not p.is_prime() or D % p == 0 or N % p == 0:
            _fail("p", "p = %s must be a prime not dividing D N" % p)
        for name, H, M in (("Gn", Gn, N), ("Gpn", Gpn, p * N)):
            if D != 1 and H.discriminant != D:
                _fail("discriminant", "%s has discriminant %s, not %s" % (name, H.discriminant, D))
            if H.level != M:
                _fail("level" if name == "Gn" else "p", "%s has level %s, not %s" % (name, H.level, M))
    for name, H in (("Gn", Gn), ("Gpn", Gpn)):
        kind = getattr(H, "_grouptype", None)
        if kind != G._grouptype:
            _fail("grouptype", "%s has type %s, not %s" % (name, kind, G._grouptype))
    check_wp(G, G.wp())
    reps = G.get_BT_reps()
    if len(reps) != p + 1:
        _fail("BT_reps", "Expected %s representatives of the Bruhat-Tits edges, got %s" % (p + 1, len(reps)))
    if reps[0] != 1:
        _fail("BT_reps", "the representatives of the Bruhat-Tits edges must start with 1")
    for r in reps:
        if G._norm(r) != 1 or not Gn._is_in_order(r):
            _fail("BT_reps", "BT representative %s is not a unit of norm 1 of the order of level N" % r)
    for i, r in enumerate(reps):
        rinv = r**-1
        for s in reps[:i]:
            if G.is_in_Gpn_order(s * rinv):
                _fail("BT_reps", "Two BT representatives are in the same coset")
    try:
        G._check_parts()
    except StoredGroupMismatch as e:
        _fail(_parts_field(str(e)), str(e))
    if record is not None:
        _check_hecke_reps(Gn, record.extra.get("hecke_reps"))
        checks = record.extra.get("checks")
        if checks is not None:
            d = first_difference(sarithgroup_invariants(G), checks)
            if d:
                _fail("checks", "the group does not have the recorded invariants (%s)" % d)
    return True


def _check_hecke_reps(Gn, entries):
    if entries is None:
        return
    if not isinstance(entries, dict):
        _fail("hecke_reps", "not a dictionary")
    for ls, entry in entries.items():
        try:
            ell = ZZ(ls)
            validate_hecke_reps(Gn, ell, decode_hecke_reps(Gn.B, entry), full=True)
        except (StoredGroupMismatch, TypeError, ValueError, KeyError, IndexError, ArithmeticError) as e:
            _fail("hecke_reps", "entry %s: %s" % (ls, e))
