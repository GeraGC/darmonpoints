r"""
The data layer of the group store (WP 2a3): records, export and validation of stored arithmetic groups, without any
group class, without Magma and without importing :mod:`darmonpoints.groups.store`.

The file formats (schema versions 1 and 2) are those of ``groups/store.py`` (the former ``arithgroup_io``); this
module holds what does not need a group object:

- :func:`read_record` turns the data read from a stored file (a dictionary of strings, integers and lists) into a
  frozen :class:`FuchsianRecord` or :class:`SArithRecord` holding the decoded exact objects; ``record.to_data()``
  gives back the data (the keys of the file in their order, ``checks``, ``provenance``, ``header``, ``files`` and
  ``hecke_reps`` kept as they were);
- :func:`fuchsian_data` and :func:`sarith_data` export ANY object with the attributes listed below (duck typing; no
  ``isinstance`` on group classes) to the data of a file: the successors of ``export_arithgroup`` and
  ``export_sarithgroup``, with no Magma handle (the header is built by
  :func:`darmonpoints.core.provenance.make_header`);
- :func:`validate_fuchsian` runs the checks of ``validate_arithgroup`` on such an object or on a record;
- :func:`fuchsian_invariants` is ``arithgroup_invariants`` on the protocol only (the abelian invariants come from the
  relation matrix: elementary divisors, the 1s dropped, zeros up to the number of generators);
- the p-adic matrices and the stored p-adic splitting (:func:`encode_padic_matrix`, :func:`decode_padic_splitting`,
  a non-strict :func:`~darmonpoints.qalg.splitting.lift_splitting` above the stored precision, which unlike the
  old lift raises ``PrecisionError`` when the lifted matrices do not reach the requested precision).

``validate_sarithgroup`` and ``sarithgroup_invariants`` (they need ``local_splitting``, ``embed`` and the
Bruhat-Tits representatives of a ``BigArithGroup``) and the construction of the groups from a record are not here:
they belong to the classes that implement the contract below (WP 2a2 ``from_store`` for the Fuchsian groups, WP 2c
``sgroups.store`` for the S-arithmetic ones).

**Contract: the attributes an object needs** (the names of the old classes; the object is a Fuchsian group
``G`` of a rational quaternion algebra, or an S-arithmetic group ``S`` over `\QQ`).

``fuchsian_data(G)``:

- ``G.B`` (a quaternion algebra with ``invariants()``), ``G.discriminant``, ``G.level``, ``G._grouptype``;
- ``G._get_O_basis()`` (the basis of the order), ``G._stored_Omax_basis`` (the basis of a maximal order containing it;
  without it ``NotImplementedError``), ``G.order_discriminant()`` (an ideal of `\ZZ` or an integer);
- ``G.Ugens``, ``G.Uside``, ``G.F_unit_offset``, ``G.ngquats``, ``G.gquats`` (``gquats[0]`` is a placeholder),
  ``G.findex``, ``G.fdargs``, ``G._fundamental_domain``, ``G.minus_one_long``, ``G.translate`` (``translate[0]`` is a
  placeholder), ``G._relation_words``;
- ``G._prec_inf`` and ``G._splitting_at_infinity(prec)``, returning ``(_, I, J, K)`` (real matrices);
- optionally ``G._compute_presentation`` (``False`` raises ``ValueError``), and ``G._backend`` or the stored data
  ``G.__dict__["_stored_data"]`` for the backend recorded in the header.

``validate_fuchsian(G)`` needs besides: ``G.O`` (the order, with ``discriminant()``) and ``G._is_in_order(q)``.

``sarith_data(S)``: ``S.F``, ``S.use_shapiro()``, ``S.large_group()`` / ``S.Gn`` and ``S.small_group()`` (Fuchsian
objects as above, with ``B``, ``_grouptype`` and ``_get_O_basis()``), ``S.p``, ``S.discriminant``, ``S.level``,
``S.wp()``, ``S.get_BT_reps()``, and the p-adic splitting: ``Gpn._stored_padic_splitting`` (a dictionary) or
``S._prec`` and ``S.local_splitting(prec)`` returning ``(_, I, J, _)``.

``fuchsian_invariants(G)``: ``G.gens()`` (elements with ``quaternion_rep``), ``G.B``, ``G.get_word_rep(q)``,
``G.get_relation_matrix()``.

EXAMPLES::

    sage: from darmonpoints.groups.schema import read_record, FuchsianRecord, SArithRecord, payload
    sage: read_record({"kind": "sarithmetic_rational_quaternion", "schema_version": 3})
    Traceback (most recent call last):
    ...
    StoredGroupMismatch: Unsupported schema version 3 (this code reads versions [1, 2])
"""

import copy
import dataclasses
import random

from sage.algebras.quatalg.quaternion_algebra import QuaternionAlgebra
from sage.matrix.constructor import Matrix as matrix
from sage.rings.integer_ring import Z as ZZ
from sage.rings.padics.factory import Qp
from sage.rings.rational_field import Q as QQ
from sage.rings.real_mpfr import RealField

from ..core import provenance
from ..core.errors import StoredGroupMismatch
from ..core.records import (
    decode_complex,
    decode_quaternion,
    decode_rational,
    decode_real,
    decode_real_matrix,
    encode_complex,
    encode_quaternion,
    encode_rational,
    encode_real,
    encode_real_matrix,
    encode_word,
)
from ..qalg.splitting import lift_splitting
from .words import multiply_out

SCHEMA_VERSION = 2
READABLE_SCHEMA_VERSIONS = (1, 2)
FUCHSIAN_KIND = "fuchsian_rational_quaternion"
SARITH_KIND = "sarithmetic_rational_quaternion"
NON_PAYLOAD_KEYS = ("header", "checks", "files", "provenance", "hecke_reps", "schema_version")

__all__ = [
    "SCHEMA_VERSION",
    "READABLE_SCHEMA_VERSIONS",
    "FUCHSIAN_KIND",
    "SARITH_KIND",
    "NON_PAYLOAD_KEYS",
    "FuchsianRecord",
    "SArithRecord",
    "read_record",
    "payload",
    "fuchsian_data",
    "sarith_data",
    "validate_fuchsian",
    "fuchsian_invariants",
    "abelian_invariants_of",
    "backend_of",
    "encode_padic_matrix",
    "decode_padic_splitting",
]


def _fail(msg):
    raise StoredGroupMismatch(msg)


def payload(data):
    r"""
    The data produced by :func:`fuchsian_data` / :func:`sarith_data` (without header, checks, references,
    provenance, stored Hecke representatives and schema version): what exporting a group has to reproduce.

    EXAMPLES::

        sage: from darmonpoints.groups.schema import payload
        sage: payload({"kind": "k", "header": {}, "level": 3, "checks": 1})
        {'kind': 'k', 'level': 3}
    """
    return {k: v for k, v in data.items() if k not in NON_PAYLOAD_KEYS}


def _check_kind(data, kind):
    if data.get("kind") != kind:
        raise StoredGroupMismatch("Expected data of kind %s, got %s" % (kind, data.get("kind")))
    if data.get("schema_version") not in READABLE_SCHEMA_VERSIONS:
        raise StoredGroupMismatch(
            "Unsupported schema version %s (this code reads versions %s)"
            % (data.get("schema_version"), list(READABLE_SCHEMA_VERSIONS))
        )


def _ideal_generator(I):
    try:
        return ZZ(I)
    except TypeError:
        return ZZ(I.gen())


def backend_of(G):
    r"""
    The backend ("magma" or "pari") that computed the group ``G`` (a Fuchsian or S-arithmetic group): the recorded
    one if ``G`` was rebuilt from stored data, else the one it was built with (private copy of
    ``store.backend_of``).

    EXAMPLES::

        sage: from darmonpoints.groups.schema import backend_of
        sage: class G: pass
        sage: g = G(); g._backend = "pari"; backend_of(g)
        'pari'
        sage: g = G(); backend_of(g)
        'magma'
        sage: g._stored_data = {"header": {"backend": "pari"}}; backend_of(g)
        'pari'
        sage: g._stored_data = {"header": {}}; backend_of(g)
        'magma'
    """
    H = G.large_group() if hasattr(G, "large_group") else G
    stored = H.__dict__.get("_stored_data")
    if stored is not None:
        recorded = stored.get("header", {}).get("backend")
        if recorded is not None:
            return recorded
        return "magma"  # version 1 files were all computed with Magma
    return "pari" if getattr(H, "_backend", "magma") == "pari" else "magma"


# ---------------------------------------------------------------------------------- p-adic matrices


def encode_padic_matrix(M):
    r"""
    The entries of a matrix over `\QQ_p` as the strings of their rational lifts.

    EXAMPLES::

        sage: from darmonpoints.groups.schema import encode_padic_matrix
        sage: encode_padic_matrix(matrix(Qp(5, 4), 2, 2, [1, 2, 3, 4]))
        ['1', '2', '3', '4']
    """
    return [encode_rational(QQ(x.lift())) for x in M.list()]


def decode_padic_splitting(stored, p, prec, a, b):
    r"""
    The matrices I, J (in `M_2(Qp(p, prec))`) of the stored p-adic splitting ``stored`` (``{"p", "prec", "I",
    "J"}``): its entries if ``prec`` is at most the stored precision, and a Hensel lift of them
    (:func:`~darmonpoints.qalg.splitting.lift_splitting`, not strict) otherwise.
    ``StoredGroupMismatch`` if the stored splitting is at another prime.

    Differs from the old function above the stored precision: the same Newton steps, but ``lift_splitting``
    checks the result and raises ``PrecisionError`` if the relations do not hold to ``prec`` digits, where the old
    lift returned the matrices (over-claiming their precision) or raised a bare ``RuntimeError``. Seen at p = 2
    and p = 3 for stored matrices that satisfy the relations to fewer digits than the stored ``prec`` (on random
    matrices that are no splitting also once at p = 7). At or below the stored precision the entries are returned
    unchecked, as by the old function: they can satisfy the relations to fewer than ``prec`` digits. Matrices
    far from a splitting raise :class:`~darmonpoints.core.errors.SplittingError` (a ``TypeError``, as the bare one before).

    EXAMPLES::

        sage: from darmonpoints.groups.schema import decode_padic_splitting
        sage: R = Qp(5, 30)
        sage: I0 = matrix(R, 2, 2, [R(6).sqrt(), 0, 0, -R(6).sqrt()]); J0 = matrix(R, 2, 2, [0, 1, 5, 0])
        sage: stored = {"p": 5, "prec": 30, "I": [str(QQ(x.lift())) for x in I0.list()], "J": [str(QQ(x.lift())) for x in J0.list()]}
        sage: I, J = decode_padic_splitting(stored, 5, 20, 6, 5)
        sage: I == I0.change_ring(Qp(5, 20))
        True
        sage: decode_padic_splitting(stored, 7, 20, 6, 5)
        Traceback (most recent call last):
        ...
        StoredGroupMismatch: The stored p-adic splitting is at 5, not at 7
    """
    if ZZ(stored["p"]) != ZZ(p):
        raise StoredGroupMismatch("The stored p-adic splitting is at %s, not at %s" % (stored["p"], p))
    R = Qp(p, prec)
    II = matrix(R, 2, 2, [R(decode_rational(s)) for s in stored["I"]])
    JJ = matrix(R, 2, 2, [R(decode_rational(s)) for s in stored["J"]])
    if prec > int(stored["prec"]):
        II, JJ = lift_splitting(R(a), R(b), II, JJ, p, prec)
    return II, JJ


# ---------------------------------------------------------------------------------- records


def _algebra(abtuple):
    a, b = abtuple
    return QuaternionAlgebra(a, b)


def _tup(x):
    return tuple(x)


@dataclasses.dataclass(frozen=True, eq=False)
class FuchsianRecord:
    r"""
    The decoded data of a stored Fuchsian group (a file ``fuchsian/EO_<D>_<N>/<grouptype>.json.gz``): exact objects
    (rationals, quaternions of ``B``, real numbers at their precision, words as tuples of integers). The values of
    the non-payload keys (``header``, ``provenance``, ``checks``) are kept as read, in ``extra``; ``key_order`` is
    the order of the keys of the file. ``to_data()`` encodes it all again.
    """

    schema_version: int
    kind: str
    abtuple: tuple
    B: object
    discriminant: object
    level: object
    grouptype: str
    O_basis: tuple
    Omax_basis: tuple
    order_discriminant: object
    Ugens: tuple
    Uside: tuple
    F_unit_offset: object
    ngquats: object
    gquats: tuple
    findex: tuple
    fdargs: tuple
    fundamental_domain: tuple
    minus_one_long: tuple
    translate: tuple
    relation_words: tuple
    splitting_prec: int
    splitting_I: object
    splitting_J: object
    splitting_K: object
    extra: dict
    key_order: tuple

    def to_data(self):
        r"""
        The data (a dictionary of strings, integers and lists, the keys in the order of the file).

        EXAMPLES::

            sage: from darmonpoints.groups.schema import read_record
            sage: import os
            sage: from darmonpoints.core.records import read_json
            sage: path = os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2/fuchsian/EO_6_1/PSL2.json.gz")
            sage: if os.path.exists(path):
            ....:     d = read_json(path); read_record(d).to_data() == d
            ....: else:
            ....:     True
            True
        """
        fields = {
            "kind": lambda: self.kind,
            "schema_version": lambda: self.schema_version,
            "abtuple": lambda: [encode_rational(x) for x in self.abtuple],
            "discriminant": lambda: int(self.discriminant),
            "level": lambda: int(self.level),
            "grouptype": lambda: self.grouptype,
            "O_basis": lambda: [encode_quaternion(o) for o in self.O_basis],
            "Omax_basis": lambda: [encode_quaternion(o) for o in self.Omax_basis],
            "order_discriminant": lambda: int(self.order_discriminant),
            "Ugens": lambda: [encode_quaternion(g) for g in self.Ugens],
            "Uside": lambda: [encode_quaternion(g) for g in self.Uside],
            "F_unit_offset": lambda: int(self.F_unit_offset),
            "ngquats": lambda: int(self.ngquats),
            "gquats": lambda: [encode_quaternion(g) for g in self.gquats],
            "findex": lambda: [int(i) for i in self.findex],
            "fdargs": lambda: [encode_real(x) for x in self.fdargs],
            "fundamental_domain": lambda: [encode_complex(z) for z in self.fundamental_domain],
            "minus_one_long": lambda: encode_word(self.minus_one_long),
            "translate": lambda: [encode_word(w) for w in self.translate],
            "relation_words": lambda: [encode_word(w) for w in self.relation_words],
            "splitting_at_infinity": lambda: {
                "prec": int(self.splitting_prec),
                "I": encode_real_matrix(self.splitting_I),
                "J": encode_real_matrix(self.splitting_J),
                "K": encode_real_matrix(self.splitting_K),
            },
        }
        out = {}
        for key in self.key_order:
            if key in fields:
                out[key] = fields[key]()
            else:
                out[key] = copy.deepcopy(self.extra[key])
        return out


@dataclasses.dataclass(frozen=True, eq=False)
class SArithRecord:
    r"""
    The decoded data of a stored S-arithmetic group (``sarith/<p>_<D>_<N>/<grouptype>.json.gz``): the quaternions
    ``wp`` and ``BT_reps`` of ``B``, the orders of ``Gn`` and ``Gpn`` as bases, and the p-adic splitting as stored
    (``padic_splitting``; :meth:`splitting` decodes it at a precision). ``extra`` holds ``header``, ``provenance``,
    ``checks``, ``files`` and ``hecke_reps`` as read.
    """

    schema_version: int
    kind: str
    p: object
    discriminant: object
    level: object
    grouptype: str
    abtuple: tuple
    B: object
    Gn_O_basis: tuple
    Gpn_O_basis: tuple
    wp: object
    BT_reps: tuple
    padic_splitting: dict
    extra: dict
    key_order: tuple

    def splitting(self, prec):
        r"""
        The matrices ``(I, J)`` of the splitting over ``Qp(p, prec)`` (see :func:`decode_padic_splitting`).
        """
        a, b = self.abtuple
        return decode_padic_splitting(self.padic_splitting, self.p, prec, a, b)

    def to_data(self):
        r"""
        The data (the keys in the order of the file).
        """
        fields = {
            "kind": lambda: self.kind,
            "schema_version": lambda: self.schema_version,
            "p": lambda: int(self.p),
            "discriminant": lambda: int(self.discriminant),
            "level": lambda: int(self.level),
            "grouptype": lambda: self.grouptype,
            "abtuple": lambda: [encode_rational(x) for x in self.abtuple],
            "Gn_O_basis": lambda: [encode_quaternion(o) for o in self.Gn_O_basis],
            "Gpn_O_basis": lambda: [encode_quaternion(o) for o in self.Gpn_O_basis],
            "wp": lambda: encode_quaternion(self.wp),
            "BT_reps": lambda: [encode_quaternion(g) for g in self.BT_reps],
            "padic_splitting": lambda: copy.deepcopy(self.padic_splitting),
        }
        out = {}
        for key in self.key_order:
            out[key] = fields[key]() if key in fields else copy.deepcopy(self.extra[key])
        return out


def _need(data, keys):
    missing = [k for k in keys if k not in data]
    if missing:
        raise StoredGroupMismatch("The stored data lacks the keys %s" % missing)


def _decode_list(f, v):
    try:
        return tuple(f(x) for x in v)
    except (TypeError, ValueError, KeyError, IndexError, ArithmeticError) as e:
        raise StoredGroupMismatch("Cannot decode the stored data: %s" % e) from e


_FUCHSIAN_KEYS = (
    "kind schema_version abtuple discriminant level grouptype O_basis Omax_basis order_discriminant Ugens Uside "
    "F_unit_offset ngquats gquats findex fdargs fundamental_domain minus_one_long translate relation_words "
    "splitting_at_infinity"
).split()
_SARITH_KEYS = (
    "kind schema_version p discriminant level grouptype abtuple Gn_O_basis Gpn_O_basis wp BT_reps padic_splitting"
).split()


def read_record(data):
    r"""
    The :class:`FuchsianRecord` or :class:`SArithRecord` of the data read from a stored file (schema 1 or 2).
    ``StoredGroupMismatch`` if the kind or the schema version is not known, a key is missing or a value cannot be
    decoded (e.g. a quaternion with other than 4 coordinates).

    EXAMPLES::

        sage: from darmonpoints.groups.schema import read_record
        sage: read_record({"kind": "other", "schema_version": 2})
        Traceback (most recent call last):
        ...
        StoredGroupMismatch: Unsupported kind 'other'
        sage: from darmonpoints.core.records import read_json
        sage: import os
        sage: path = os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2/fuchsian/EO_6_1/PSL2.json.gz")
        sage: if os.path.exists(path):
        ....:     d = read_json(path); r = read_record(d)
        ....:     (type(r).__name__, r.to_data() == d, list(r.to_data()) == list(d))
        ....: else:
        ....:     ('FuchsianRecord', True, True)
        ('FuchsianRecord', True, True)
    """
    kind = data.get("kind")
    if kind == FUCHSIAN_KIND:
        return _read_fuchsian(data)
    if kind == SARITH_KIND:
        return _read_sarith(data)
    raise StoredGroupMismatch("Unsupported kind %r" % (kind,))


def _read_fuchsian(data):
    _check_kind(data, FUCHSIAN_KIND)
    _need(data, _FUCHSIAN_KEYS)
    try:
        abtuple = tuple(decode_rational(x) for x in data["abtuple"])
        if len(abtuple) != 2:
            raise ValueError("abtuple")
        B = _algebra(abtuple)
    except (TypeError, ValueError, ArithmeticError) as e:
        raise StoredGroupMismatch("Cannot build the quaternion algebra of the stored data: %s" % e) from e
    dq = lambda v: decode_quaternion(B, v)
    split = data["splitting_at_infinity"]
    try:
        prec = int(split["prec"])
        keys = [k for k in data.keys()]
        extra = {k: copy.deepcopy(v) for k, v in data.items() if k not in _FUCHSIAN_KEYS}
        return FuchsianRecord(
            schema_version=data["schema_version"],
            kind=data["kind"],
            abtuple=abtuple,
            B=B,
            discriminant=ZZ(data["discriminant"]),
            level=ZZ(data["level"]),
            grouptype=data["grouptype"],
            O_basis=_decode_list(dq, data["O_basis"]),
            Omax_basis=_decode_list(dq, data["Omax_basis"]),
            order_discriminant=ZZ(data["order_discriminant"]),
            Ugens=_decode_list(dq, data["Ugens"]),
            Uside=_decode_list(dq, data["Uside"]),
            F_unit_offset=ZZ(data["F_unit_offset"]),
            ngquats=ZZ(data["ngquats"]),
            gquats=_decode_list(dq, data["gquats"]),
            findex=_decode_list(ZZ, data["findex"]),
            fdargs=_decode_list(decode_real, data["fdargs"]),
            fundamental_domain=_decode_list(decode_complex, data["fundamental_domain"]),
            minus_one_long=_decode_list(ZZ, data["minus_one_long"]),
            translate=_decode_list(lambda w: tuple(ZZ(i) for i in w), data["translate"]),
            relation_words=_decode_list(lambda w: tuple(ZZ(i) for i in w), data["relation_words"]),
            splitting_prec=prec,
            splitting_I=decode_real_matrix(split["I"], prec),
            splitting_J=decode_real_matrix(split["J"], prec),
            splitting_K=decode_real_matrix(split["K"], prec),
            extra=extra,
            key_order=tuple(keys),
        )
    except StoredGroupMismatch:
        raise
    except (TypeError, ValueError, KeyError, IndexError, ArithmeticError) as e:
        raise StoredGroupMismatch("Cannot decode the stored data: %s" % e) from e


def _read_sarith(data):
    _check_kind(data, SARITH_KIND)
    _need(data, _SARITH_KEYS)
    try:
        abtuple = tuple(decode_rational(x) for x in data["abtuple"])
        if len(abtuple) != 2:
            raise ValueError("abtuple")
        B = _algebra(abtuple)
    except (TypeError, ValueError, ArithmeticError) as e:
        raise StoredGroupMismatch("Cannot build the quaternion algebra of the stored data: %s" % e) from e
    dq = lambda v: decode_quaternion(B, v)
    try:
        extra = {k: copy.deepcopy(v) for k, v in data.items() if k not in _SARITH_KEYS}
        return SArithRecord(
            schema_version=data["schema_version"],
            kind=data["kind"],
            p=ZZ(data["p"]),
            discriminant=ZZ(data["discriminant"]),
            level=ZZ(data["level"]),
            grouptype=data["grouptype"],
            abtuple=abtuple,
            B=B,
            Gn_O_basis=_decode_list(dq, data["Gn_O_basis"]),
            Gpn_O_basis=_decode_list(dq, data["Gpn_O_basis"]),
            wp=dq(data["wp"]),
            BT_reps=_decode_list(dq, data["BT_reps"]),
            padic_splitting=copy.deepcopy(data["padic_splitting"]),
            extra=extra,
            key_order=tuple(data.keys()),
        )
    except StoredGroupMismatch:
        raise
    except (TypeError, ValueError, KeyError, IndexError, ArithmeticError) as e:
        raise StoredGroupMismatch("Cannot decode the stored data: %s" % e) from e


class _AttributeGroup:
    r"""
    A plain attribute-only object with the attributes of the contract (the module docstring), made from a
    :class:`FuchsianRecord`: the reference for what :func:`fuchsian_data` and :func:`validate_fuchsian` need.
    ``fuchsian_data(_AttributeGroup(r))`` has the payload of ``r.to_data()``.

    EXAMPLES::

        sage: from darmonpoints.groups.schema import _AttributeGroup, fuchsian_data, payload, read_record
        sage: from darmonpoints.core.records import read_json
        sage: import os
        sage: path = os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2/fuchsian/EO_6_1/PSL2.json.gz")
        sage: if os.path.exists(path):
        ....:     d = read_json(path); r = read_record(d)
        ....:     payload(fuchsian_data(_AttributeGroup(r))) == payload(d)
        ....: else:
        ....:     True
        True
    """

    def __init__(self, r):
        self.B = r.B
        self.discriminant = r.discriminant
        self.level = r.level
        self._grouptype = r.grouptype
        self._O_basis = list(r.O_basis)
        self._stored_Omax_basis = list(r.Omax_basis)
        self._order_discriminant = r.order_discriminant
        self.Ugens = list(r.Ugens)
        self.Uside = list(r.Uside)
        self.F_unit_offset = r.F_unit_offset
        self.ngquats = r.ngquats
        self.gquats = [None] + list(r.gquats)
        self.findex = list(r.findex)
        self.fdargs = list(r.fdargs)
        self._fundamental_domain = list(r.fundamental_domain)
        self.minus_one_long = list(r.minus_one_long)
        self.translate = [None] + [list(w) for w in r.translate]
        self._relation_words = [list(w) for w in r.relation_words]
        self._prec_inf = r.splitting_prec
        self._splitting = (r.splitting_I, r.splitting_J, r.splitting_K)
        self.O = r.B.quaternion_order(list(r.O_basis))
        self._stored_data = {"header": {"backend": (r.extra.get("header") or {}).get("backend")}}

    def _get_O_basis(self):
        return self._O_basis

    def order_discriminant(self):
        return self._order_discriminant

    def _splitting_at_infinity(self, prec):
        return (None,) + self._splitting

    def _is_in_order(self, q):
        return q in self.O


# ---------------------------------------------------------------------------------- export


def fuchsian_data(G, seed=None, backend=None, magma_version=None):
    r"""
    The data of the Fuchsian group ``G`` (any object with the attributes of the module docstring) as a dictionary
    that can be written as JSON (the successor of ``export_arithgroup``; the header comes from
    :func:`darmonpoints.core.provenance.make_header`, ``backend`` defaults to :func:`backend_of`).
    ``ValueError`` if the presentation was not computed, ``NotImplementedError`` without a stored basis of a
    maximal order.

    EXAMPLES::

        sage: from darmonpoints.groups.schema import fuchsian_data
        sage: class G: pass
        sage: g = G(); g.B = QuaternionAlgebra(-1, -1); g._compute_presentation = False
        sage: fuchsian_data(g)
        Traceback (most recent call last):
        ...
        ValueError: The presentation of the group has not been computed
        sage: g._compute_presentation = True
        sage: fuchsian_data(g)
        Traceback (most recent call last):
        ...
        NotImplementedError: The basis of a maximal order is needed (G._stored_Omax_basis); there is no Magma here
    """
    if not getattr(G, "_compute_presentation", True):
        raise ValueError("The presentation of the group has not been computed")
    B = G.B
    a, b = B.invariants()
    try:
        Omax_basis = G._stored_Omax_basis
    except AttributeError:
        if getattr(G, "_backend", "magma") == "pari":
            raise NotImplementedError(
                "Fuchsian groups computed with the PARI backend cannot be exported yet: their presentation is "
                "Rickards' (afuch) data, not the layout of the store. Only the S-arithmetic part of such a group "
                "can be stored, on top of Fuchsian files that are already in the store"
            )
        raise NotImplementedError("The basis of a maximal order is needed (G._stored_Omax_basis); there is no Magma here")
    _, II, JJ, KK = G._splitting_at_infinity(G._prec_inf)
    return {
        "kind": FUCHSIAN_KIND,
        "schema_version": SCHEMA_VERSION,
        "header": provenance.make_header(
            seed=seed, backend=backend if backend is not None else backend_of(G), magma_version=magma_version
        ),
        "provenance": {"origin": "computed"},
        "abtuple": [encode_rational(a), encode_rational(b)],
        "discriminant": int(G.discriminant),
        "level": int(G.level),
        "grouptype": G._grouptype,
        "O_basis": [encode_quaternion(o) for o in G._get_O_basis()],
        "Omax_basis": [encode_quaternion(o) for o in Omax_basis],
        "order_discriminant": int(_ideal_generator(G.order_discriminant())),
        "Ugens": [encode_quaternion(g) for g in G.Ugens],
        "Uside": [encode_quaternion(g) for g in G.Uside],
        "F_unit_offset": int(G.F_unit_offset),
        "ngquats": int(G.ngquats),
        "gquats": [encode_quaternion(g) for g in G.gquats[1:]],
        "findex": [int(i) for i in G.findex],
        "fdargs": [encode_real(x) for x in G.fdargs],
        "fundamental_domain": [encode_complex(z) for z in G._fundamental_domain],
        "minus_one_long": encode_word(G.minus_one_long),
        "translate": [encode_word(w) for w in G.translate[1:]],
        "relation_words": [encode_word(w) for w in G._relation_words],
        "splitting_at_infinity": {
            "prec": int(G._prec_inf),
            "I": encode_real_matrix(II),
            "J": encode_real_matrix(JJ),
            "K": encode_real_matrix(KK),
        },
    }


def sarith_data(G, seed=None, padic_prec=None, backend=None, magma_version=None):
    r"""
    The data of the S-arithmetic group ``G`` over `\QQ` (any object with the attributes of the module docstring)
    that is not in its two arithmetic groups: ``wp``, the representatives of the Bruhat-Tits edges and the p-adic
    splitting (at the precision it was computed at, or at least ``padic_prec``): the successor of
    ``export_sarithgroup``.

    EXAMPLES::

        sage: from darmonpoints.groups.schema import sarith_data
        sage: class G: F = QuadraticField(5, "a"); use_shapiro = lambda self: False
        sage: sarith_data(G())
        Traceback (most recent call last):
        ...
        NotImplementedError: Only S-arithmetic groups over QQ can be exported
    """
    if G.F != QQ:
        raise NotImplementedError("Only S-arithmetic groups over QQ can be exported")
    if G.use_shapiro():
        raise NotImplementedError("Groups using Shapiro's lemma cannot be exported")
    Gpn = G.small_group()
    try:
        splitting = dict(Gpn._stored_padic_splitting)
    except AttributeError:
        prec = max(G._prec, 200 if padic_prec is None else padic_prec)
        _, II, JJ, _ = G.local_splitting(prec)
        splitting = {
            "p": int(G.p),
            "prec": int(II.base_ring().precision_cap()),
            "I": encode_padic_matrix(II),
            "J": encode_padic_matrix(JJ),
        }
    return {
        "kind": SARITH_KIND,
        "schema_version": SCHEMA_VERSION,
        "header": provenance.make_header(
            seed=seed, backend=backend if backend is not None else backend_of(G), magma_version=magma_version
        ),
        "provenance": {"origin": "computed"},
        "p": int(G.p),
        "discriminant": int(G.discriminant),
        "level": int(G.level),
        "grouptype": G.Gn._grouptype,
        "abtuple": [encode_rational(x) for x in G.Gn.B.invariants()],
        "Gn_O_basis": [encode_quaternion(o) for o in G.Gn._get_O_basis()],
        "Gpn_O_basis": [encode_quaternion(o) for o in Gpn._get_O_basis()],
        "wp": encode_quaternion(G.wp()),
        "BT_reps": [encode_quaternion(g) for g in G.get_BT_reps()],
        "padic_splitting": splitting,
    }


# ---------------------------------------------------------------------------------- validation


def _close(x, y, prec):
    # Entrywise, as matrix norms may be computed in double precision
    size = max([1] + [abs(c) for c in y.list()])
    return max(abs(c) for c in (x - y).list()) <= RealField(prec)(2) ** (-(prec - 40)) * size


class _View:
    r"""
    What :func:`validate_fuchsian` reads, from a group object or from a record.
    """

    def __init__(self, X):
        if isinstance(X, FuchsianRecord):
            self.B = X.B
            self.discriminant = X.discriminant
            self.level = X.level
            try:
                self.O = X.B.quaternion_order(list(X.O_basis))
            except (TypeError, ValueError, ArithmeticError, NotImplementedError) as e:
                raise StoredGroupMismatch("The stored basis does not span an order: %s" % e) from e
            M = matrix(QQ, [list(o.coefficient_tuple()) for o in X.O_basis])
            self._inv = M.inverse() if M.is_invertible() else None
            self.Ugens = list(X.Ugens)
            self.gquats = [None] + list(X.gquats)
            self.translate = [None] + [list(w) for w in X.translate]
            self.ngquats = X.ngquats
            self.findex = list(X.findex)
            self.fdargs = list(X.fdargs)
            self.relation_words = [list(w) for w in X.relation_words]
            self.prec = X.splitting_prec
            self._splitting = (X.splitting_I, X.splitting_J, X.splitting_K)
        else:
            G = X
            self.B = G.B
            self.discriminant = G.discriminant
            self.level = G.level
            self.O = G.O
            self._inv = None
            self._G = G
            self.Ugens = G.Ugens
            self.gquats = G.gquats
            self.translate = G.translate
            self.ngquats = G.ngquats
            self.findex = G.findex
            self.fdargs = G.fdargs
            self.relation_words = G._relation_words
            self.prec = G._prec_inf
            self._splitting = None
        self._record = isinstance(X, FuchsianRecord)

    def splitting(self):
        if self._splitting is None:
            _, II, JJ, KK = self._G._splitting_at_infinity(self.prec)
            return II, JJ, KK
        return self._splitting

    def is_in_order(self, q):
        if not self._record:
            return self._G._is_in_order(q)
        if self._inv is None:
            return False
        coords = matrix(QQ, [list(q.coefficient_tuple())]) * self._inv
        return all(c.denominator() == 1 for c in coords.list())


def validate_fuchsian(X, expected_order_basis=None):
    r"""
    Check that the data of ``X`` (a group object, or a :class:`FuchsianRecord`) is consistent, raising
    ``StoredGroupMismatch`` (the checks of ``validate_arithgroup``): the algebra and the order have the right
    discriminants; the generators and the side pairings are units of norm 1 of the order; the numbers of side
    pairings and translations, the indices and arguments of the fundamental domain; the relation words and the
    translation words multiply out to the right elements; the splitting at infinity is a splitting of the algebra.
    If ``expected_order_basis`` is given, also that the order is the one it spans. For a record the order is that
    of ``O_basis`` and membership is integrality of the coordinates in that basis.

    EXAMPLES::

        sage: from darmonpoints.groups.schema import validate_fuchsian, read_record
        sage: from darmonpoints.core.records import read_json
        sage: import os
        sage: path = os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2/fuchsian/EO_6_1/PSL2.json.gz")
        sage: if os.path.exists(path):
        ....:     d = read_json(path); d["relation_words"][0] = d["relation_words"][0] + [1]
        ....:     try:
        ....:         validate_fuchsian(read_record(d))
        ....:     except Exception as e:
        ....:         type(e).__name__
        ....: else:
        ....:     'StoredGroupMismatch'
        'StoredGroupMismatch'
    """
    V = _View(X)
    B = V.B
    one = B.one()
    if B.discriminant() != V.discriminant:
        _fail("The quaternion algebra has discriminant %s, not %s" % (B.discriminant(), V.discriminant))
    if V.O.discriminant() != V.discriminant * V.level:
        _fail("The order has discriminant %s, not %s" % (V.O.discriminant(), V.discriminant * V.level))
    if expected_order_basis is not None:
        expected = B.quaternion_order([B(o) for o in expected_order_basis])
        if expected != V.O:
            _fail("The stored order is not the expected order %s" % (expected.basis(),))
    for g in V.Ugens:
        if g.reduced_norm() != 1 or not V.is_in_order(g):
            _fail("Generator %s is not a unit of norm 1 of the order" % g)
    for g in V.gquats[1:]:
        if g.reduced_norm() != 1 or not V.is_in_order(g):
            _fail("Side pairing %s is not a unit of norm 1 of the order" % g)
    n = V.ngquats
    if len(V.gquats) != 2 * n + 1 or len(V.translate) != 2 * n + 1:
        _fail("Expected %s side pairings and translations" % (2 * n))
    if len(V.findex) != len(V.fdargs) + 1 or any(abs(i) > n or i == 0 for i in V.findex):
        _fail("Inconsistent fundamental domain indices")
    if any(x >= y for x, y in zip(V.fdargs, V.fdargs[1:])):
        _fail("The fundamental domain arguments are not increasing")
    ngens = len(V.Ugens)
    for w in V.relation_words:
        if any(i == 0 or abs(i) > ngens for i in w):
            _fail("Relation %s uses a nonexisting generator" % (list(w),))
        if multiply_out(w, V.Ugens, one) not in (one, -one):
            _fail("Relation %s does not hold" % (list(w),))
    for i in range(1, 2 * n + 1):
        w = V.translate[i]
        if any(j == 0 or abs(j) > ngens for j in w):
            _fail("Translation %s uses a nonexisting generator" % i)
        target = V.gquats[i] ** -1
        if multiply_out(w, V.Ugens, one) not in (target, -target):
            _fail("Translation %s does not give the inverse of its side pairing" % i)
    prec = V.prec
    a, b = B.invariants()
    II, JJ, KK = V.splitting()
    if not (
        _close(II * II, a * II.parent()(1), prec)
        and _close(JJ * JJ, b * JJ.parent()(1), prec)
        and _close(II * JJ, KK, prec)
        and _close(JJ * II, -KK, prec)
    ):
        _fail("The splitting at infinity is not a splitting of the quaternion algebra")
    return True


# ---------------------------------------------------------------------------------- invariants


def abelian_invariants_of(relmat):
    r"""
    The abelian invariants of the presentation with the relation matrix ``relmat``: the non-zero elementary
    divisors with the 1s dropped, then one 0 for each free generator (as many as the number of generators minus the
    number of non-zero elementary divisors).

    EXAMPLES::

        sage: from darmonpoints.groups.schema import abelian_invariants_of
        sage: abelian_invariants_of(matrix(ZZ, 2, 4, [2, 0, 0, 0, 0, 3, 0, 0]))
        [6, 0, 0]
        sage: abelian_invariants_of(matrix(ZZ, 2, 4, [2, 0, 0, 0, 0, 4, 0, 0]))
        [2, 4, 0, 0]
        sage: abelian_invariants_of(matrix(ZZ, 0, 2))
        [0, 0]
        sage: abelian_invariants_of(matrix(ZZ, 1, 2, [1, 0]))
        [0]
    """
    ngens = relmat.ncols()
    divs = [d for d in relmat.elementary_divisors() if d != 0]
    return [ZZ(d) for d in divs if d != 1] + [ZZ(0)] * (ngens - len(divs))


def fuchsian_invariants(G, nsamples=20, seed=0, max_length=6):
    r"""
    Cheap invariants of ``G`` that must be the same for a group and its rebuilt copy: the relation matrix, the
    abelian invariants (from the relation matrix, see :func:`abelian_invariants_of`), and the word problem on
    ``nsamples`` random products of the generators (the successor of ``arithgroup_invariants``; it needs only
    ``G.gens()``, ``G.B``, ``G.get_word_rep`` and ``G.get_relation_matrix``).

    EXAMPLES::

        sage: from darmonpoints.groups.schema import fuchsian_invariants
        sage: B = QuaternionAlgebra(-1, -1); g = B.gen(0)
        sage: class Elt:
        ....:     def __init__(self, q): self.quaternion_rep = q
        sage: class Stub:
        ....:     B = B
        ....:     def gens(self): return [Elt(g)]
        ....:     def get_word_rep(self, q): return [1] * next(k for k in range(4) if g**k == q)
        ....:     def get_relation_matrix(self): return matrix(ZZ, 1, 1, [4])
        sage: inv = fuchsian_invariants(Stub(), nsamples=3)
        sage: sorted(inv), inv["abelian_invariants"], inv["relation_matrix"]
        (['abelian_invariants', 'relation_matrix', 'samples', 'words'], [4], [[4]])
    """
    rng = random.Random(seed)
    Ugens = [g.quaternion_rep for g in G.gens()]
    samples = []
    for _ in range(nsamples):
        length = rng.randint(1, max_length)
        x = G.B.one()
        for _ in range(length):
            i = rng.randrange(len(Ugens))
            x = x * (Ugens[i] if rng.random() < 0.5 else Ugens[i] ** -1)
        samples.append(x)
    words = []
    for x in samples:
        w = G.get_word_rep(x)
        if multiply_out(w, Ugens, G.B.one()) not in (x, -x):
            _fail("The word problem gives a wrong word for %s" % x)
        words.append(encode_word(w))
    relmat = G.get_relation_matrix()
    return {
        "relation_matrix": [[int(c) for c in row] for row in relmat.rows()],
        "abelian_invariants": [int(c) for c in abelian_invariants_of(relmat)],
        "samples": [encode_quaternion(x) for x in samples],
        "words": words,
    }
