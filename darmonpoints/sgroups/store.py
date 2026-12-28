r"""
The store of S-arithmetic groups for the new :class:`~darmonpoints.sgroups.bigarith.BigArithGroup` (WP 2c part iii).

Successor of the S-arithmetic functions of ``groups/store.py`` (the former ``arithgroup_io``: ``export_sarithgroup``,
``import_sarithgroup``, ``validate_sarithgroup``, ``sarithgroup_invariants``, ``verify_stored_group``,
``save_group``) and of lc ``arith_group_store.load_arith_group`` / ``save_arith_group``. The file format is unchanged.

**The entry points here always return the new object.** Nothing is switched for old callers: ``groups.store.load_group``,
``groups.store.Store.load`` and ``import_arithgroup`` keep returning the old classes (the switch is a Stage 5
``compat`` change).

- :func:`load` / :meth:`Store.load_sarith`: the validated group of a stored entry, with its stored Hecke
  representatives installed;
- :func:`validate_sarithgroup`: every check, on a group or on ``(record, Gn, Gpn)``; ``StoredGroupMismatch`` with a
  message that starts with the name of the field;
- :func:`check_stored_splitting` and :func:`congruence`: the checker of the stored p-adic splitting;
- :func:`sarithgroup_invariants`, :func:`export`, :func:`save`, :func:`verify`.

This module imports ``groups.store`` (hence, through it, the old ``util``): :class:`Store` extends the store object of
``groups.store``. The checks themselves (``sgroups._validate``) do not.

No pinned digits of a stored splitting are kept in the code or the tests: the reference of the congruence check is a
dataset file read at the time (``verify(G, reference_path=...)``). The check (c), the agreement of
``padic_splitting`` with ``checks.padic_splitting``, is vacuous on files whose two copies are byte identical (all
stored files today): a changed embedding that was written to both fields is seen only by the congruence check.
"""

import re
from pathlib import Path

from sage.all import ZZ

from ..core.errors import StoredGroupMismatch
from ..core.provenance import make_header
from ..groups import schema
from ..groups import store as gstore
from ..core.records import encode_quaternion, encode_rational
from ._validate import (  # noqa: F401
    SplittingCheck,
    check_record,
    check_stored_splitting,
    check_files,
    check_wp,
    congruence,
    first_difference,
    padic_splitting_at,
    sarithgroup_invariants,
    validate_group,
)
from .bigarith import BigArithGroup
from .hecke import install_stored_hecke_reps  # noqa: F401

__all__ = [
    "Store",
    "load",
    "save",
    "export",
    "validate_sarithgroup",
    "validate",
    "sarithgroup_invariants",
    "invariants",
    "verify",
    "check_stored_splitting",
    "congruence",
    "SplittingCheck",
    "install_stored_hecke_reps",
]


def validate_sarithgroup(obj, Gn=None, Gpn=None):
    r"""
    All the checks of an S-arithmetic group, raising ``StoredGroupMismatch`` (the message starts with the name of the
    field); returns True. ``obj`` is a :class:`~darmonpoints.sgroups.bigarith.BigArithGroup`, or an
    :class:`~darmonpoints.groups.schema.SArithRecord` together with the groups ``Gn`` and ``Gpn`` of
    ``Store.load_parts`` (on success the groups have the attributes a ``BigArithGroup`` gives them).

    The checks: :func:`darmonpoints.sgroups._validate.check_record` (the record against the two groups, and the
    stored splitting) and :func:`darmonpoints.sgroups._validate.validate_group` (``wp``, the BT representatives,
    the orders, the stored Hecke representatives and ``checks``). The congruence of the splitting with a reference
    needs a reference: see :func:`verify`.

    EXAMPLES::

        sage: import os, dataclasses; from darmonpoints.groups.store import Store
        sage: from darmonpoints.sgroups.store import validate_sarithgroup
        sage: rec, Gn, Gpn = Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1)
        sage: validate_sarithgroup(rec, Gn, Gpn)
        True
        sage: validate_sarithgroup(dataclasses.replace(rec, wp=Gn.B(1)), Gn, Gpn)
        Traceback (most recent call last):
        ...
        StoredGroupMismatch: wp: Wrong wp (code 1)
    """
    if isinstance(obj, BigArithGroup):
        return validate_group(obj)
    if not isinstance(obj, schema.SArithRecord) or Gn is None or Gpn is None:
        raise TypeError("expected a BigArithGroup, or a record with its groups Gn and Gpn")
    _build(obj, Gn, Gpn)
    return True


def _build(record, Gn, Gpn, seed=None, validate=True):
    """The group of a record: record checks, object, ``wp``, object checks."""
    if validate:
        check_record(record, Gn, Gpn)
    G = BigArithGroup._from_record(record, Gn, Gpn, seed=seed)
    if validate:
        check_wp(G, record.wp)
    G.set_wp(record.wp)
    if validate:
        validate_group(G)
    return G


_LOAD_FIELDS = (
    ("schema version", "schema_version"),
    ("order of Gn ", "Gn_O_basis"),
    ("order of Gpn ", "Gpn_O_basis"),
    ("Gn: ", "Gn_O_basis"),
    ("quaternion algebra", "abtuple"),
    ("discriminant", "discriminant"),
    ("level", "level"),
)


def _field_of(message):
    """The field named by a failure of ``groups.store.load_parts_new`` (whose messages start with the path)."""
    both = re.search(r"has discriminant (\S+) and level (\S+), not (\S+) and (\S+)$", message)
    if both is not None:
        return "discriminant" if both.group(1) != both.group(3) else "level"
    for text, field in _LOAD_FIELDS:
        if text in message:
            return field
    return "stored data"


def load(p, D, N, roots, grouptype="PSL2", order_basis=None, seed=None, validate=True):
    r"""
    The stored S-arithmetic group of ``(p, D, N)`` found in ``roots`` as a new
    :class:`~darmonpoints.sgroups.bigarith.BigArithGroup`, validated, with the stored Hecke representatives
    installed; None if it is not stored. No Magma.

    The keys ``files`` of the entry must be those of `(D, N)` and `(D, pN)`; the record must agree with the request and
    with the two groups (``Store.load_parts``); then :func:`validate_sarithgroup`. ``order_basis(D, M)`` (optional)
    gives the basis the order of level `M` must span.

    EXAMPLES::

        sage: import os; from darmonpoints.sgroups.store import load
        sage: roots = [os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]
        sage: G = load(5, 6, 1, roots); G
        S-Arithmetic Rational Group attached to data p = 5,  disc = 6, level = 1
        sage: len(G.Gn.get_hecke_reps(7)), load(5, 6, 1000003, roots) is None
        (8, True)
    """
    path = gstore.find(gstore.sarith_relpath(p, D, N, grouptype), roots)
    if path is None:
        return None
    data = gstore.read_json(path)
    try:
        if data.get("kind") != schema.SARITH_KIND:
            raise StoredGroupMismatch("kind: expected %s, got %s" % (schema.SARITH_KIND, data.get("kind")))
        for name, key, asked in (("p", "p", p), ("discriminant", "discriminant", D), ("level", "level", N)):
            if data.get(key) != asked:
                raise StoredGroupMismatch("%s: the stored %s is %s, not %s" % (name, key, data.get(key), asked))
        check_files(data.get("files"), ZZ(D), ZZ(N), ZZ(p), grouptype)
        try:
            record, Gn, Gpn = gstore.load_parts_new(p, D, N, roots, grouptype, order_basis=order_basis)
        except StoredGroupMismatch as e:
            raise StoredGroupMismatch("%s: %s" % (_field_of(str(e)), e)) from e
        if record.grouptype != grouptype:
            raise StoredGroupMismatch("grouptype: the entry is %s, not %s" % (record.grouptype, grouptype))
        G = _build(record, Gn, Gpn, seed=seed, validate=validate)
    except StoredGroupMismatch as e:
        raise StoredGroupMismatch(str(e) if str(path) in str(e) else "%s (%s)" % (e, path)) from e
    G._files = {key: gstore.find(record.extra["files"][key], roots) for key in ("Gn", "Gpn")}
    install_stored_hecke_reps(G, validate=False)  # validated above when ``validate``
    return G


def _backend(G):
    record = G._record
    if record is None:
        return "pari"
    header = record.extra.get("header") or {}
    return header.get("backend") or "magma"


def _exportable(H):
    return getattr(H, "layout", None) == "A"


def export(G, seed=None, roots=None):
    r"""
    The data of the S-arithmetic group ``G`` that is not in its two arithmetic groups (``wp``, the BT
    representatives, the p-adic splitting, the two orders), as a dictionary of the store (``payload`` as
    ``groups.store.export_sarithgroup``). The splitting of a loaded group is the stored one; of a group built from
    scratch it is taken at precision at least 200.

    ``NotImplementedError`` for `D = 1` (matrix groups are not stored), under Shapiro, and when the Fuchsian groups
    cannot be written (built from scratch: layout B) and are not already stored in ``roots``.

    EXAMPLES::

        sage: from darmonpoints.sgroups.bigarith import BigArithGroup
        sage: from darmonpoints.sgroups.store import export
        sage: export(BigArithGroup.from_orders(5, 6, 1, seed=2))
        Traceback (most recent call last):
        ...
        NotImplementedError: Fuchsian groups built from scratch cannot be exported yet: fuchsian/EO_6_1/PSL2.json.gz, fuchsian/EO_6_5/PSL2.json.gz not in the store
    """
    if G.discriminant == 1:
        raise NotImplementedError("matrix groups (D = 1) are not stored")
    if G.use_shapiro():
        raise NotImplementedError("Groups using Shapiro's lemma cannot be exported")
    p, D, N, grouptype = G.p, G.discriminant, G.level, G._grouptype
    missing = [
        rel
        for rel, H in (
            (gstore.fuchsian_relpath(D, N, grouptype), G.Gn),
            (gstore.fuchsian_relpath(D, p * N, grouptype), G.Gpn),
        )
        if not _exportable(H) and (roots is None or gstore.find(rel, roots) is None)
    ]
    if missing:
        raise NotImplementedError(
            "Fuchsian groups built from scratch cannot be exported yet: %s not in the store" % ", ".join(missing)
        )
    if G._record is not None:
        splitting = dict(G._record.padic_splitting)
    else:
        prec = max(G._prec, 200)
        II, JJ = padic_splitting_at(G, prec)
        splitting = {
            "p": int(p),
            "prec": int(prec),
            "I": schema.encode_padic_matrix(II),
            "J": schema.encode_padic_matrix(JJ),
        }
    return {
        "kind": schema.SARITH_KIND,
        "schema_version": schema.SCHEMA_VERSION,
        "header": make_header(seed=seed, backend=_backend(G)),
        "provenance": {"origin": "computed"},
        "p": int(p),
        "discriminant": int(D),
        "level": int(N),
        "grouptype": grouptype,
        "abtuple": [encode_rational(x) for x in G.Gn.B.invariants()],
        "Gn_O_basis": [encode_quaternion(o) for o in G.Gn._get_O_basis()],
        "Gpn_O_basis": [encode_quaternion(o) for o in G.Gpn._get_O_basis()],
        "wp": encode_quaternion(G.wp()),
        "BT_reps": [encode_quaternion(g) for g in G.get_BT_reps()],
        "padic_splitting": splitting,
    }


def save(G, root, roots=None, seed=None, hecke_reps=None, verify=True, order_basis=None):
    r"""
    Store the S-arithmetic group ``G`` under the directory ``root`` and return it loaded from the store. ``roots``
    are further directories where already stored files are looked for (``root`` comes first). If the entry exists,
    nothing is written and the stored group is returned; existing files are never overwritten. The written files are
    loaded and (with ``verify``) verified at once; if that fails they are removed and the error is raised.
    ``hecke_reps`` is an optional dictionary ``{l: groups.store.hecke_reps_entry(...)}``.

    ``NotImplementedError`` (and nothing written) as for :func:`export`: in particular for groups built from scratch
    whose Fuchsian groups are not already stored.

    EXAMPLES::

        sage: import os, tempfile; from darmonpoints.sgroups.store import load, save
        sage: from darmonpoints.groups.store import stored_files
        sage: roots = [os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]
        sage: with tempfile.TemporaryDirectory() as tmp:
        ....:     H = save(load(5, 6, 1, roots), tmp)
        ....:     stored_files(tmp)
        ['fuchsian/EO_6_1/PSL2.json.gz', 'fuchsian/EO_6_5/PSL2.json.gz', 'sarith/5_6_1/PSL2.json.gz']
    """
    if G.discriminant == 1:
        raise NotImplementedError("matrix groups (D = 1) are not stored")
    if G.use_shapiro():
        raise NotImplementedError("Groups using Shapiro's lemma cannot be exported")
    p, D, N, grouptype = int(G.p), int(G.discriminant), int(G.level), G._grouptype
    root = Path(root)
    roots = [root] + [Path(r) for r in (roots or []) if Path(r) != root]
    rel_s = gstore.sarith_relpath(p, D, N, grouptype)

    def reload():
        return load(p, D, N, roots, grouptype, order_basis=order_basis)

    if gstore.find(rel_s, roots) is not None:
        return reload()
    data = export(G, seed=seed, roots=roots)
    data["checks"] = sarithgroup_invariants(G, prec=data["padic_splitting"]["prec"])
    if hecke_reps:
        data["hecke_reps"] = {str(int(l)): e for l, e in hecke_reps.items()}
    data["files"] = {}
    written = []
    try:
        for key, H, M in (("Gn", G.Gn, N), ("Gpn", G.Gpn, p * N)):
            rel = gstore.fuchsian_relpath(D, M, grouptype)
            data["files"][key] = rel
            if gstore.find(rel, roots) is None:
                hdata = gstore.export_arithgroup(H, seed=seed)
                hdata["checks"] = schema.fuchsian_invariants(H)
                hdata["header"]["backend"] = _backend(G)
                if gstore.write_json_once(root / rel, hdata):
                    written.append(root / rel)
        if not gstore.write_json_once(root / rel_s, data):  # written meanwhile by another process
            return reload()
        written.append(root / rel_s)
        loaded = reload()
        if verify:
            verify_stored_group(loaded)
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return loaded


def _compare(exported, stored, backend, what):
    exported, stored = schema.payload(exported), schema.payload(stored)
    if backend == "pari":  # the bases of the orders are compared as lattices
        exported, stored = gstore._with_lattices(exported), gstore._with_lattices(stored)
    d = first_difference(exported, stored)
    if d:
        raise StoredGroupMismatch("%s: exporting the rebuilt group does not give the stored data (%s)" % (what, d))


def verify(G, reference_path=None):
    r"""
    Check that the group ``G``, loaded from the store, reproduces the stored data: :func:`validate_sarithgroup`
    (which includes the recorded ``checks``), the data round trip of the S-arithmetic entry and of the two Fuchsian
    files and the invariants recorded in the latter (word problems, relations, abelianization), and, with
    ``reference_path`` (an S-arithmetic file of the same group), the congruence of the stored splitting with the one
    of that file. Returns the list of what was checked; raises ``StoredGroupMismatch`` otherwise. A group of a record
    that was not read from files (``from_parts``) has no Fuchsian files to compare with: the list then has one
    ``"Gn: skipped, ..."`` / ``"Gpn: skipped, ..."`` entry for each instead. For a group built
    from scratch only the validation is run (``ValueError`` with ``reference_path``).

    EXAMPLES::

        sage: import os; from darmonpoints.sgroups.store import load, verify
        sage: root = os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")
        sage: verify(load(5, 6, 1, [root]), reference_path=os.path.join(root, "sarith/5_6_1/PSL2.json.gz"))
        ['validate_sarithgroup', 'S-arithmetic data round trip', 'Gn: data round trip and recorded invariants', 'Gpn: data round trip and recorded invariants', 'splitting congruent to the reference']
    """
    validate_group(G)
    done = ["validate_sarithgroup"]
    record = G._record
    if record is None:
        if reference_path is not None:
            raise ValueError("a group built from scratch has no stored splitting to compare")
        return done
    if "checks" not in record.extra:
        raise StoredGroupMismatch("checks: the stored data has no recorded invariants")
    backend = _backend(G)
    _compare(export(G), record.to_data(), backend, "S-arithmetic entry")
    done.append("S-arithmetic data round trip")
    for key, H in (("Gn", G.Gn), ("Gpn", G.Gpn)):
        path = getattr(G, "_files", {}).get(key)
        if path is None:
            done.append("%s: skipped, no stored file (data round trip and recorded invariants not checked)" % key)
            continue
        stored = gstore.read_json(path)
        _compare(gstore.export_arithgroup(H), stored, backend, key)
        if "checks" not in stored:
            raise StoredGroupMismatch("%s: the stored data has no recorded invariants" % key)
        d = first_difference(schema.fuchsian_invariants(H), stored["checks"])
        if d:
            raise StoredGroupMismatch("%s: the rebuilt group does not have the recorded invariants (%s)" % (key, d))
        done.append("%s: data round trip and recorded invariants" % key)
    if reference_path is not None:
        check_stored_splitting(record, reference=gstore.read_json(reference_path)).raise_if_failed()
        done.append("splitting congruent to the reference")
    return done


# the names of MAP row 109
validate = validate_sarithgroup
invariants = sarithgroup_invariants
# the old names
export_sarithgroup = export
save_group = save
verify_stored_group = verify


class Store(gstore.Store):
    r"""
    The store object of ``groups.store`` with the S-arithmetic entry points that return the new object:
    :meth:`load_sarith` and :meth:`save_sarith`. ``load``, ``save``, ``verify`` of the base class are unchanged (they
    return the old object).

    EXAMPLES::

        sage: from darmonpoints.sgroups.store import Store
        sage: S = Store(["/nonexistent"])
        sage: S.load_sarith(5, 6, 1) is None
        True
    """

    def load_sarith(self, p, D, N, grouptype="PSL2", check_orders=True, seed=None, validate=True):
        r"""
        :func:`load` from the roots of the store; with ``check_orders`` the orders must be those of the
        ``order_basis`` callback of the store.

        EXAMPLES::

            sage: import os; from darmonpoints.sgroups.store import Store
            sage: Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_sarith(3, 10, 1).p
            3
        """
        return load(
            p,
            D,
            N,
            self.roots,
            grouptype,
            order_basis=self.order_basis if check_orders else None,
            seed=seed,
            validate=validate,
        )

    def save_sarith(self, G, root=None, seed=None, hecke_reps=None, verify=True):
        r"""
        :func:`save` under ``root`` (default: ``write_root``); ``ValueError`` if there is nowhere to write.

        EXAMPLES::

            sage: from darmonpoints.sgroups.store import Store
            sage: Store([]).save_sarith(None)
            Traceback (most recent call last):
            ...
            ValueError: This store has no write_root and no root was given
        """
        root = root if root is not None else self.write_root
        if root is None:
            raise ValueError("This store has no write_root and no root was given")
        return save(
            G, root, roots=self.roots, seed=seed, hecke_reps=hecke_reps, verify=verify, order_basis=self.order_basis
        )
