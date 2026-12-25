r"""
Persistence of arithmetic groups as plain data (the store of groups).

This module was ``darmonpoints.arithgroup_io``, which still imports it. Schema version 2 (what is written) is
version 1 plus ``header["backend"]`` ("magma" or "pari"), ``provenance`` (how the file was made: computed, or
converted from version 1 and from which text) and, in S-arithmetic files, ``hecke_reps`` (representatives of
Hecke operators, see below). Version 1 files are read forever.

The groups attached to rational quaternion algebras (``ArithGroup_rationalquaternion``) and the
S-arithmetic groups built on them (``BigArithGroup_class``) are exported to dictionaries of strings,
integers and lists only, which can be written as JSON. Nothing in them depends on Magma or on Sage's
pickling, so a group can be rebuilt in a new session without starting Magma.

All the data is stored exactly:

- rationals as strings ``"a/b"``, quaternions as their 4 coordinates in ``1, i, j, k``,
- words in the generators as lists of integers,
- real numbers as ``[sign * mantissa, exponent, precision]`` (so ``x = sign * mantissa * 2^exponent``,
  exactly representable at that precision), complex numbers as pairs of reals,
- p-adic matrices as rational lifts of their entries together with the precision.

``export_*`` produce the data and ``import_*`` rebuild the groups from it; ``validate_*`` check that
the data is consistent (raising StoredGroupMismatch otherwise) and ``*_invariants`` compute cheap
invariants used to check that a rebuilt group reproduces the original one.

The magma session of a rebuilt group is a LazyMagma, which only starts Magma when some computation
needs it (for example Hecke operators at a new prime). Setting the environment variable
``DARMONPOINTS_FORBID_MAGMA`` to a nonempty value other than ``0`` makes it raise instead.

EXAMPLES:

The encodings are exact, also for real and complex numbers (at their precision), and only use
strings, integers and lists::

    sage: import json
    sage: from darmonpoints.groups.store import encode_real, decode_real, encode_complex, decode_complex
    sage: from darmonpoints.groups.store import encode_rational, decode_rational
    sage: x = RealField(100)(pi)
    sage: v = json.loads(json.dumps(encode_real(x)))
    sage: y = decode_real(v)
    sage: y == x, y.prec()
    (True, 100)
    sage: decode_real(encode_real(RealField(53)(0))).is_zero()
    True
    sage: z = ComplexField(80)(1/3, -2)
    sage: decode_complex(json.loads(json.dumps(encode_complex(z)))) == z
    True
    sage: encode_rational(-7/12), decode_rational(encode_rational(-7/12))
    ('-7/12', -7/12)
"""

import datetime
import os
import random
import subprocess

from sage.matrix.constructor import Matrix as matrix
from sage.rings.complex_mpfr import ComplexField
from sage.rings.integer_ring import Z as ZZ
from sage.rings.padics.factory import Qp
from sage.rings.rational_field import Q as QQ
from sage.rings.real_mpfr import RealField

from ..core.errors import MagmaForbiddenError, StoredGroupMismatch
from ..util import is_in_Gamma0loc, lift_padic_splitting, multiply_out

SCHEMA_VERSION = 2  # what export_* and the writers produce
READABLE_SCHEMA_VERSIONS = (1, 2)  # what import_* accepts (version 1 is read forever)
FORBID_MAGMA_ENV = "DARMONPOINTS_FORBID_MAGMA"
FUCHSIAN_KIND = "fuchsian_rational_quaternion"
SARITH_KIND = "sarithmetic_rational_quaternion"


def magma_forbidden():
    return os.environ.get(FORBID_MAGMA_ENV, "") not in ("", "0")


class LazyMagma:
    r"""
    A Magma session that is only started when it is used.

    It forwards attribute access and calls to the session, starting it on the first one. The
    session can also be given (``magma``), in which case it is just a wrapper.

    EXAMPLES::

        sage: from darmonpoints.groups.store import LazyMagma
        sage: m = LazyMagma(seed=1)
        sage: m.started()
        False
    """

    def __init__(self, seed=None, server=None, magma=None):
        self._lazy_seed = seed
        self._lazy_server = server
        self._lazy_magma = magma

    def started(self):
        return self._lazy_magma is not None

    def session(self):
        if self._lazy_magma is None:
            if magma_forbidden():
                raise MagmaForbiddenError(
                    "Magma is needed here, but %s is set" % FORBID_MAGMA_ENV
                )
            from sage.interfaces.magma import Magma

            kwds = {}
            if self._lazy_seed is not None:
                kwds["seed"] = self._lazy_seed
            if self._lazy_server is not None:
                kwds["server"] = self._lazy_server
            self._lazy_magma = Magma(**kwds)
        return self._lazy_magma

    def __getattr__(self, name):
        if name.startswith("_lazy") or (name.startswith("__") and name.endswith("__")):
            raise AttributeError(name)
        return getattr(self.session(), name)

    def __call__(self, *args, **kwds):
        return self.session()(*args, **kwds)

    def __repr__(self):
        state = "started" if self.started() else "not started"
        return "Lazy Magma session (%s, seed = %s)" % (state, self._lazy_seed)


def as_lazy_magma(magma=None, seed=None, server=None):
    r"""
    A LazyMagma for ``magma``: itself if it is already one, a wrapper if it is a session, and a
    new unstarted session if it is None.
    """
    if isinstance(magma, LazyMagma):
        return magma
    return LazyMagma(seed=seed, server=server, magma=magma)


def magma_started(magma):
    if magma is None:
        return False
    if isinstance(magma, LazyMagma):
        return magma.started()
    return True


######################
# Encoding of values #
######################


def encode_rational(x):
    return str(QQ(x))


def decode_rational(s):
    return QQ(s)


def encode_quaternion(x):
    return [encode_rational(c) for c in x.coefficient_tuple()]


def decode_quaternion(B, v):
    if len(v) != 4:
        raise StoredGroupMismatch(
            "A quaternion should have 4 coordinates, got %s" % (v,)
        )
    return B([decode_rational(c) for c in v])


def encode_word(w):
    return [int(i) for i in w]


def encode_real(x):
    prec = int(x.prec())
    if x.is_zero():
        return ["0", 0, prec]
    s, m, e = x.sign_mantissa_exponent()
    return [str(ZZ(s) * ZZ(m)), int(e), prec]


def decode_real(v):
    m, e, prec = v
    return RealField(int(prec))(QQ(ZZ(m)) * QQ(2) ** int(e))


def encode_complex(z):
    return [encode_real(z.real()), encode_real(z.imag())]


def decode_complex(v):
    re, im = decode_real(v[0]), decode_real(v[1])
    return ComplexField(re.prec())(re, im)


def encode_real_matrix(M):
    return [encode_real(x) for x in M.list()]


def decode_real_matrix(v, prec):
    return matrix(RealField(prec), 2, 2, [decode_real(x) for x in v])


def encode_padic_matrix(M):
    return [encode_rational(QQ(x.lift())) for x in M.list()]


def decode_padic_splitting(stored, p, prec, a, b):
    r"""
    The matrices I, J (in M_2(Qp(p, prec))) of the stored p-adic splitting: its entries if ``prec``
    is at most the stored precision, and a Hensel lift of them otherwise.
    """
    if ZZ(stored["p"]) != ZZ(p):
        raise StoredGroupMismatch(
            "The stored p-adic splitting is at %s, not at %s" % (stored["p"], p)
        )
    R = Qp(p, prec)
    II = matrix(R, 2, 2, [R(decode_rational(s)) for s in stored["I"]])
    JJ = matrix(R, 2, 2, [R(decode_rational(s)) for s in stored["J"]])
    if prec > int(stored["prec"]):
        II, JJ = lift_padic_splitting(R(a), R(b), II, JJ, p, prec)
    return II, JJ


##########
# Header #
##########


def _git_commit():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _magma_version(magma):
    if not magma_started(magma):
        return None
    try:
        return str(magma.version()[1])
    except Exception:
        return None


def make_header(magma=None, seed=None, backend=None):
    from sage.version import version as sage_version

    return {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "darmonpoints_commit": _git_commit(),
        "sage_version": sage_version,
        "magma_version": _magma_version(magma),
        "seed": None if seed is None else int(seed),
        "backend": backend,
    }


def backend_of(G):
    r"""
    The backend ("magma" or "pari") that computed the group ``G`` (an arithmetic or S-arithmetic group): the
    recorded one if ``G`` was rebuilt from stored data, else the one it was built with (a rebuilt group always
    has the magma layout, whatever computed it).
    """
    H = G.large_group() if hasattr(G, "large_group") else G
    stored = H.__dict__.get("_stored_data")
    if stored is not None:
        recorded = stored.get("header", {}).get("backend")
        if recorded is not None:
            return recorded
        return "magma"  # version 1 files were all computed with Magma
    return "pari" if getattr(H, "_backend", "magma") == "pari" else "magma"


# Keys of the stored data that are not produced by export_*: the header, the invariants recorded to check
# rebuilt groups (see arithgroup_invariants), and references to other files
NON_PAYLOAD_KEYS = ("header", "checks", "files", "provenance", "hecke_reps", "schema_version")


def payload(data):
    r"""
    The data produced by export_* (without header, checks, references, provenance, stored Hecke representatives
    or schema version): what exporting a rebuilt group has to reproduce. It is the same in schema versions 1 and 2.
    """
    return {k: v for k, v in data.items() if k not in NON_PAYLOAD_KEYS}


def _check_kind(data, kind):
    if data.get("kind") != kind:
        raise StoredGroupMismatch(
            "Expected data of kind %s, got %s" % (kind, data.get("kind"))
        )
    if data.get("schema_version") not in READABLE_SCHEMA_VERSIONS:
        raise StoredGroupMismatch(
            "Unsupported schema version %s (this code reads versions %s)"
            % (data.get("schema_version"), list(READABLE_SCHEMA_VERSIONS))
        )


###################################
# Groups of rational quaternions  #
###################################


def _ideal_generator(I):
    try:
        return ZZ(I)
    except TypeError:
        return ZZ(I.gen())


def export_arithgroup(G, seed=None):
    r"""
    The data of the arithmetic group ``G`` (an ``ArithGroup_rationalquaternion`` with its
    presentation computed), as a dictionary that can be written as JSON.
    """
    from ..arithgroup import ArithGroup_rationalquaternion
    from .base import NFArithGroup
    from .fuchsian import FuchsianGroup

    if isinstance(G, FuchsianGroup):
        # the groups.fuchsian classes: only layout A of a group over QQ (NFQuaternionGroup is a FuchsianGroup)
        if isinstance(G, NFArithGroup) or G.layout != "A":
            raise NotImplementedError(
                "Only groups of rational quaternion algebras can be exported (layout A of the new classes)"
            )
        from . import schema

        return schema.fuchsian_data(G, seed=seed)
    if not isinstance(G, ArithGroup_rationalquaternion):
        raise NotImplementedError(
            "Only groups of rational quaternion algebras can be exported"
        )
    if not G._compute_presentation:
        raise ValueError("The presentation of the group has not been computed")
    B = G.B
    a, b = B.invariants()
    try:
        Omax_basis = G._stored_Omax_basis
    except AttributeError:
        if G._is_pari_backend():
            raise NotImplementedError(
                "Fuchsian groups computed with the PARI backend cannot be exported yet: their presentation is "
                "Rickards' (afuch) data, not the layout of the store. Only the S-arithmetic part of such a group "
                "can be stored, on top of Fuchsian files that are already in the store"
            )
        from ..util import magma_quaternion_to_sage

        Omax_basis = [
            magma_quaternion_to_sage(B, o, G.magma) for o in G._Omax_magma.ZBasis()
        ]
    _, II, JJ, KK = G._splitting_at_infinity(G._prec_inf)
    return {
        "kind": FUCHSIAN_KIND,
        "schema_version": SCHEMA_VERSION,
        "header": make_header(G.magma, seed, backend_of(G)),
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


def import_arithgroup(data, magma=None, validate=True, group_class="legacy"):
    r"""
    The ``ArithGroup_rationalquaternion`` described by ``data`` (see export_arithgroup), built
    without Magma. Its magma session is ``magma`` (made lazy) or a new LazyMagma.

    With ``group_class="new"`` the result is a :class:`darmonpoints.groups.fuchsian.FuchsianGroup`
    (``FuchsianGroup.from_store(data, validate=validate)``; ``magma`` is accepted and ignored). The default
    ``"legacy"`` is the old class. Any other value is a ``ValueError``.
    """
    if group_class == "new":
        from .fuchsian import FuchsianGroup

        _check_kind(data, FUCHSIAN_KIND)
        return FuchsianGroup.from_store(data, validate=validate)
    if group_class != "legacy":
        raise ValueError("group_class must be 'legacy' or 'new', not %r" % (group_class,))
    from ..arithgroup import ArithGroup_rationalquaternion

    _check_kind(data, FUCHSIAN_KIND)
    abtuple = [decode_rational(x) for x in data["abtuple"]]
    G = ArithGroup_rationalquaternion(
        abtuple,
        ZZ(data["level"]),
        grouptype=data["grouptype"],
        magma=as_lazy_magma(magma),
        compute_presentation=True,
        stored_data=data,
    )
    if validate:
        validate_arithgroup(G)
    return G


def _fail(msg):
    raise StoredGroupMismatch(msg)


def _close(x, y, prec):
    # Entrywise, as matrix norms may be computed in double precision
    size = max([1] + [abs(c) for c in y.list()])
    return (
        max(abs(c) for c in (x - y).list())
        <= RealField(prec)(2) ** (-(prec - 40)) * size
    )


def validate_arithgroup(G, expected_order_basis=None):
    r"""
    Check that the data of the rebuilt group ``G`` is consistent, raising StoredGroupMismatch.

    If ``expected_order_basis`` (a list of quaternions, or of their coordinates) is given, also
    check that the order of ``G`` is the one they span.
    """
    B = G.B
    one = B.one()
    if B.discriminant() != G.discriminant:
        _fail(
            "The quaternion algebra has discriminant %s, not %s"
            % (B.discriminant(), G.discriminant)
        )
    if G.O.discriminant() != G.discriminant * G.level:
        _fail(
            "The order has discriminant %s, not %s"
            % (G.O.discriminant(), G.discriminant * G.level)
        )
    if expected_order_basis is not None:
        expected = B.quaternion_order([B(o) for o in expected_order_basis])
        if expected != G.O:
            _fail("The stored order is not the expected order %s" % (expected.basis(),))
    for g in G.Ugens:
        if g.reduced_norm() != 1 or not G._is_in_order(g):
            _fail("Generator %s is not a unit of norm 1 of the order" % g)
    for g in G.gquats[1:]:
        if g.reduced_norm() != 1 or not G._is_in_order(g):
            _fail("Side pairing %s is not a unit of norm 1 of the order" % g)
    n = G.ngquats
    if len(G.gquats) != 2 * n + 1 or len(G.translate) != 2 * n + 1:
        _fail("Expected %s side pairings and translations" % (2 * n))
    if len(G.findex) != len(G.fdargs) + 1 or any(
        abs(i) > n or i == 0 for i in G.findex
    ):
        _fail("Inconsistent fundamental domain indices")
    if any(x >= y for x, y in zip(G.fdargs, G.fdargs[1:])):
        _fail("The fundamental domain arguments are not increasing")
    ngens = len(G.Ugens)
    for w in G._relation_words:
        if any(i == 0 or abs(i) > ngens for i in w):
            _fail("Relation %s uses a nonexisting generator" % w)
        if multiply_out(w, G.Ugens, one) not in (one, -one):
            _fail("Relation %s does not hold" % w)
    for i in range(1, 2 * n + 1):
        w = G.translate[i]
        if any(j == 0 or abs(j) > ngens for j in w):
            _fail("Translation %s uses a nonexisting generator" % i)
        target = G.gquats[i] ** -1
        if multiply_out(w, G.Ugens, one) not in (target, -target):
            _fail("Translation %s does not give the inverse of its side pairing" % i)
    prec = G._prec_inf
    _, II, JJ, KK = G._splitting_at_infinity(prec)
    a, b = B.invariants()
    if not (
        _close(II * II, a * II.parent()(1), prec)
        and _close(JJ * JJ, b * JJ.parent()(1), prec)
        and _close(II * JJ, KK, prec)
        and _close(JJ * II, -KK, prec)
    ):
        _fail("The splitting at infinity is not a splitting of the quaternion algebra")
    return True


def arithgroup_invariants(G, nsamples=20, seed=0, max_length=6):
    r"""
    Cheap invariants of ``G`` that must be the same for a group and its rebuilt copy: the relation
    matrix, the abelian invariants, and the word problem on some products of the generators.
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
    return {
        "relation_matrix": [
            [int(c) for c in row] for row in G.get_relation_matrix().rows()
        ],
        "abelian_invariants": [int(c) for c in G.abelianization().abelian_invariants()],
        "samples": [encode_quaternion(x) for x in samples],
        "words": words,
    }


#########################
# S-arithmetic groups   #
#########################


def export_sarithgroup(G, seed=None, padic_prec=None):
    r"""
    The data of the S-arithmetic group ``G`` (a ``BigArithGroup_class`` over QQ) that is not in
    its two arithmetic groups: wp, the representatives of the Bruhat-Tits edges, and the p-adic
    splitting (at the precision it was computed at, or at least ``padic_prec``). The two arithmetic
    groups are exported separately (see export_arithgroup).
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
        "header": make_header(G.magma, seed, backend_of(G)),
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


def import_sarithgroup(data, Gn, Gpn, magma=None, validate=True):
    r"""
    The ``BigArithGroup_class`` described by ``data`` (see export_sarithgroup), built on the
    arithmetic groups ``Gn`` and ``Gpn`` (see import_arithgroup) without Magma.
    """
    from ..sarithgroup import BigArithGroup_class

    _check_kind(data, SARITH_KIND)
    B = Gn.B
    if [encode_rational(x) for x in B.invariants()] != data["abtuple"]:
        _fail(
            "The arithmetic groups are not in the quaternion algebra %s"
            % data["abtuple"]
        )
    if Gpn.B is not B:
        _fail("The two arithmetic groups are not in the same quaternion algebra")
    for name, H in (("Gn", Gn), ("Gpn", Gpn)):
        expected = B.quaternion_order(
            [decode_quaternion(B, v) for v in data[name + "_O_basis"]]
        )
        if expected != H.O:
            _fail("The order of %s is not the stored one" % name)
    p, D, N = ZZ(data["p"]), ZZ(data["discriminant"]), ZZ(data["level"])
    if Gn.level != N or Gpn.level != p * N or Gn.discriminant != D:
        _fail(
            "The arithmetic groups do not have the levels N = %s and pN = %s"
            % (N, p * N)
        )
    G = BigArithGroup_class(
        QQ,
        p,
        D,
        abtuple=tuple(B.invariants()),
        level=N,
        magma=as_lazy_magma(magma if magma is not None else Gn.magma),
        grouptype=data["grouptype"],
        use_shapiro=False,
        Gn=Gn,
        Gpn=Gpn,
        padic_splitting=dict(data["padic_splitting"]),
        wp=decode_quaternion(B, data["wp"]),
        BT_reps=[decode_quaternion(B, v) for v in data["BT_reps"]],
    )
    G._stored_data = data
    if validate:
        validate_sarithgroup(G)
    return G


def validate_sarithgroup(G):
    r"""
    Check the data of the rebuilt S-arithmetic group ``G`` (the arithmetic groups are checked by
    validate_arithgroup), raising StoredGroupMismatch.
    """
    Gn, Gpn = G.large_group(), G.small_group()
    B = Gn.B
    p = G.p
    a, b = B.invariants()
    prec = int(Gpn._stored_padic_splitting["prec"])
    _, II, JJ, KK = G.local_splitting(prec)
    one = II.parent()(1)
    if II * II != a * one or JJ * JJ != b * one or II * JJ != -JJ * II:
        _fail("The p-adic splitting is not a splitting of the quaternion algebra")
    for o in Gpn._get_O_basis():
        if not is_in_Gamma0loc(G.embed(o, prec), det_condition=False):
            _fail(
                "The p-adic splitting does not send the order of level pN to an Eichler order"
            )
    # wp was checked when it was set (BigArithGroup_class.set_wp)
    reps = G.get_BT_reps()
    if len(reps) != p + 1 or reps[0] != 1:
        _fail(
            "Expected %s representatives of the Bruhat-Tits edges, starting with 1"
            % (p + 1)
        )
    for r in reps:
        if r.reduced_norm() != 1 or not Gn._is_in_order(r):
            _fail(
                "BT representative %s is not a unit of norm 1 of the order of level N"
                % r
            )
    for i, r in enumerate(reps):
        rinv = r**-1
        for s in reps[:i]:
            if G.is_in_Gpn_order(s * rinv):
                _fail("Two BT representatives are in the same coset")
    return True


def sarithgroup_invariants(G, prec=None):
    r"""
    Invariants of the S-arithmetic group ``G`` that must be the same for a group and its rebuilt
    copy (besides those of its two arithmetic groups). The p-adic splitting is taken at ``prec``
    (by default, the stored precision if there is one, and the current one otherwise).
    """
    if prec is None:
        stored = G.small_group().__dict__.get("_stored_padic_splitting")
        prec = int(stored["prec"]) if stored is not None else G._prec
    _, II, JJ, _ = G.local_splitting(prec)
    return {
        "wp": encode_quaternion(G.wp()),
        "BT_reps": [encode_quaternion(g) for g in G.get_BT_reps()],
        "Up_reps": [encode_quaternion(g) for g in G.get_Up_reps()],
        "padic_splitting": [encode_padic_matrix(II), encode_padic_matrix(JJ)],
    }


#########################################
# Stored Hecke representatives (v2)     #
#########################################
#
# A stored S-arithmetic group may carry, under "hecke_reps", representatives of the Hecke operators T_l of the
# group of level N (``get_hecke_reps(l)``), so that they are found without Magma and do not depend on a random
# element of norm l. One entry per l (a string key):
#
#   {"reps": [quaternion, ...], "source": "pari" | "magma" | ..., "seed": int | None,
#    "magma_version": str | None, "recorded": ISO date, "note": str | None, "harvested_from": {...} | None}
#
# ``reps[0]`` is the element of norm l the others were built from (``get_hecke_reps(l, g0=reps[0])``).


def hecke_reps_entry(
    reps, source, seed=None, magma_version=None, note=None, harvested_from=None
):
    r"""
    The entry of "hecke_reps" for the representatives ``reps`` (quaternions) of some T_l.
    """
    return {
        "reps": [encode_quaternion(r) for r in reps],
        "source": str(source),
        "seed": None if seed is None else int(seed),
        "magma_version": magma_version,
        "recorded": datetime.datetime.now().isoformat(timespec="seconds"),
        "note": note,
        "harvested_from": harvested_from,
    }


def stored_hecke_reps_entry(G, l):
    r"""
    The stored entry of "hecke_reps" for T_l of the S-arithmetic group ``G`` (rebuilt from the store), or None.
    """
    data = G.__dict__.get("_stored_data") or {}
    return (data.get("hecke_reps") or {}).get(str(int(l)))


def decode_hecke_reps(B, entry):
    from ..util import set_immutable

    return tuple(set_immutable(decode_quaternion(B, v)) for v in entry["reps"])


def expected_number_of_hecke_reps(Gn, l):
    lnorm = ZZ(l).abs()
    try:
        disc = ZZ(Gn.order_discriminant())
    except TypeError:
        disc = ZZ(Gn.order_discriminant().gen())
    return lnorm if disc % lnorm == 0 else lnorm + 1


def validate_hecke_reps(Gn, l, reps, full=False):
    r"""
    Check that ``reps`` can represent T_l of the arithmetic group ``Gn``: the right number of elements of the
    order of reduced norm l. If ``full``, also that they are in distinct cosets. Raises StoredGroupMismatch.
    """
    l = ZZ(l)
    if len(reps) != expected_number_of_hecke_reps(Gn, l):
        _fail("T_%s: %s representatives, expected %s" % (l, len(reps), expected_number_of_hecke_reps(Gn, l)))
    for r in reps:
        if r.reduced_norm() != l or not Gn._is_in_order(r):
            _fail("T_%s: %s is not an element of the order of reduced norm %s" % (l, r, l))
    if full:
        invs = [r**-1 for r in reps]
        for i in range(len(reps)):
            for j in range(i):
                if Gn._is_in_order(invs[i] * reps[j]):
                    _fail("T_%s: two representatives are in the same coset" % l)
    return True


def install_stored_hecke_reps(G, validate=True):
    r"""
    Seed the cache of ``get_hecke_reps`` of the group of level N of ``G`` with the stored representatives, so that
    ``G.large_group().get_hecke_reps(l)`` (default arguments, which is what the Hecke operators ask for) returns
    them without Magma. Returns the list of l installed.
    """
    entries = (G.__dict__.get("_stored_data") or {}).get("hecke_reps") or {}
    Gn = G.large_group()
    done = []
    for ls, entry in entries.items():
        l = ZZ(ls)
        reps = decode_hecke_reps(Gn.B, entry)
        if validate:
            validate_hecke_reps(Gn, l, reps)
        for use_magma in (True, False):
            Gn.get_hecke_reps.set_cache(reps, l, use_magma, None, False)
        # The group of level pN (the small group, used by the Hecke operators under Shapiro) is
        # seeded through an element of norm l: the stored ones that lie in its order.
        Gpn = G.small_group()
        if Gpn is not Gn:
            Gpn.__dict__.setdefault("_stored_hecke_g0_hints", {})[l] = tuple(reps)
        done.append(int(l))
    return done


#########################################
# Schema 1 -> schema 2                  #
#########################################


def to_schema_2(data, hecke_reps=None, source_sha256=None, tool=None):
    r"""
    The schema 2 version of the stored data ``data`` (of any readable version): the same payload, ``checks`` and
    ``files``; the header gets ``backend`` (version 1 files were all computed with Magma); ``provenance`` records
    the conversion (the sha256 of the version 1 text ``source_sha256``, the converting ``tool``); ``hecke_reps``
    (a dictionary ``{str(l): hecke_reps_entry(...)}``) is added to S-arithmetic data.
    """
    import copy

    new = copy.deepcopy(data)
    old_version = new.get("schema_version")
    new["schema_version"] = SCHEMA_VERSION
    header = new.setdefault("header", {})
    if header.get("backend") is None:
        header["backend"] = "magma"
    if old_version != SCHEMA_VERSION:
        new["provenance"] = {
            "origin": "converted_from_schema_%s" % old_version,
            "converted": datetime.datetime.now().isoformat(timespec="seconds"),
            "source_sha256": source_sha256,
            "tool": tool,
        }
    else:
        new.setdefault("provenance", {"origin": "computed"})
    if hecke_reps:
        if new.get("kind") != SARITH_KIND:
            raise ValueError("Hecke representatives belong to S-arithmetic groups")
        merged = dict(new.get("hecke_reps") or {})
        merged.update({str(int(l)): e for l, e in hecke_reps.items()})
        new["hecke_reps"] = merged
    return new


#########################################
# The store of files                    #
#########################################
#
#   <root>/fuchsian/EO_<D>_<M>/<grouptype>.json.gz   arithmetic group of the Eichler order EO_<D>_<M>
#   <root>/sarith/<p>_<D>_<N>/<grouptype>.json.gz    the rest of the S-arithmetic group, paths of its two files
#
# Files are written atomically and never overwritten (the first writer wins). Roots are given by the caller
# (level-computations passes its datasets and working directory).

import contextlib  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402


class NoMagma(LazyMagma):
    r"""
    A Magma handle that never starts a session: any use raises MagmaForbiddenError, whatever the environment.
    Stored groups are rebuilt with it (they never use it).
    """

    def session(self):
        raise MagmaForbiddenError(
            "Magma is not available here (no oracle Magma has been set)"
        )

    def __repr__(self):
        return "NoMagma (never starts Magma)"


def eichler_order_id(D, M):
    return "EO_%s_%s" % (int(D), int(M))


def fuchsian_relpath(D, M, grouptype="PSL2"):
    return "fuchsian/%s/%s.json.gz" % (eichler_order_id(D, M), grouptype)


def sarith_relpath(p, D, N, grouptype="PSL2"):
    return "sarith/%s_%s_%s/%s.json.gz" % (int(p), int(D), int(N), grouptype)


def find(relpath, roots):
    r"""
    The first existing file ``root/relpath`` among ``roots``, or None.
    """
    for root in roots:
        path = Path(root) / relpath
        if path.is_file():
            return path
    return None


def read_json_text(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return f.read()


def read_json(path):
    return json.loads(read_json_text(path))


def sha256_of_file_text(path):
    r"""
    The sha256 of the (uncompressed) JSON text of a stored file: independent of how it was compressed.
    """
    return hashlib.sha256(read_json_text(path).encode("utf-8")).hexdigest()


def write_json_once(path, data):
    r"""
    Write ``data`` to ``path`` atomically, unless the file exists. Returns whether it was written.
    """
    path = Path(path)
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=path.parent, prefix=".tmp_" + path.name.split(".")[0], suffix=".json.gz"
    )
    try:
        with os.fdopen(fd, "wb") as raw, gzip.GzipFile(
            fileobj=raw, mode="wb", mtime=0
        ) as f:
            f.write(json.dumps(data, separators=(",", ":")).encode("utf-8"))
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)  # mkstemp creates it readable by the owner only
        try:
            os.link(tmp, path)  # Fails if the file exists: a concurrent writer is never overwritten
        except FileExistsError:
            return False
        return True
    finally:
        os.unlink(tmp)


@contextlib.contextmanager
def magma_forbidden_block():
    r"""
    Within the block, any use of a LazyMagma that has not been started raises MagmaForbiddenError.
    """
    old = os.environ.get(FORBID_MAGMA_ENV)
    os.environ[FORBID_MAGMA_ENV] = "1"
    try:
        yield
    finally:
        if old is None:
            del os.environ[FORBID_MAGMA_ENV]
        else:
            os.environ[FORBID_MAGMA_ENV] = old


def _import_fuchsian(path, magma, expected_basis):
    G = import_arithgroup(read_json(path), magma=magma, validate=False)
    try:
        validate_arithgroup(G, expected_order_basis=expected_basis)
    except StoredGroupMismatch as e:
        raise StoredGroupMismatch("%s: %s" % (path, e)) from e
    return G


def load_group(p, D, N, roots, grouptype="PSL2", magma=None, order_basis=None):
    r"""
    The stored S-arithmetic group of (p, D, N) found in ``roots``, rebuilt without Magma, or None if it is not
    stored. Its Magma session is ``magma`` (made lazy) or a NoMagma. ``order_basis(D, M)`` (optional) gives the
    expected basis of the Eichler order EO_<D>_<M> (M = N for Gn, p*N for Gpn), which the stored orders must
    match. Stored Hecke representatives are installed (see install_stored_hecke_reps).
    """
    path = find(sarith_relpath(p, D, N, grouptype), roots)
    if path is None:
        return None
    data = read_json(path)
    magma = NoMagma() if magma is None else as_lazy_magma(magma)
    groups = []
    for key, M in (("Gn", N), ("Gpn", p * N)):
        fpath = find(data["files"][key], roots)
        if fpath is None:
            raise StoredGroupMismatch(
                "%s: the file %s of %s is missing" % (path, data["files"][key], key)
            )
        expected = order_basis(D, M) if order_basis is not None else None
        groups.append(_import_fuchsian(fpath, magma, expected))
    try:
        G = import_sarithgroup(data, groups[0], groups[1], magma=magma)
    except StoredGroupMismatch as e:
        raise StoredGroupMismatch("%s: %s" % (path, e)) from e
    install_stored_hecke_reps(G)
    return G


def _load_new_fuchsian(path, expected_basis):
    from .fuchsian import FuchsianGroup

    try:
        return FuchsianGroup.from_store(read_json(path), validate=True, expected_order_basis=expected_basis)
    except StoredGroupMismatch as e:
        raise StoredGroupMismatch("%s: %s" % (path, e)) from e


def load_fuchsian_new(D, M, roots, grouptype="PSL2", order_basis=None):
    r"""
    The stored Fuchsian group of the Eichler order ``EO_<D>_<M>`` found in ``roots`` as a
    :class:`darmonpoints.groups.fuchsian.FuchsianGroup`, or None if it is not stored. ``order_basis(D, M)``
    (optional) gives the basis the stored order must span.
    """
    path = find(fuchsian_relpath(D, M, grouptype), roots)
    if path is None:
        return None
    expected = order_basis(D, M) if order_basis is not None else None
    return _load_new_fuchsian(path, expected)


def load_parts_new(p, D, N, roots, grouptype="PSL2", order_basis=None):
    r"""
    The stored S-arithmetic entry of ``(p, D, N)`` in ``roots`` as ``(record, Gn, Gpn)``: the
    :class:`darmonpoints.groups.schema.SArithRecord` and the two Fuchsian groups of the new class (levels ``N`` and
    ``p*N``), or None if it is not stored. The same lookup, missing-file error and order check as
    :func:`load_group`; no S-arithmetic object is built (that is the work of ``sgroups``).

    ``StoredGroupMismatch`` if the record does not agree with the request (``p``, ``D``, ``N``) or with the two groups
    (their algebra, discriminant, levels ``N`` and ``p*N``, and the orders ``Gn_O_basis`` and ``Gpn_O_basis``).
    **Not checked here:** ``wp``, ``BT_reps`` and ``padic_splitting`` need the S-arithmetic structure; whoever builds
    it from these parts must validate them (the checks of :func:`validate_sarithgroup`).
    """
    from . import schema

    path = find(sarith_relpath(p, D, N, grouptype), roots)
    if path is None:
        return None
    data = read_json(path)
    try:
        record = schema.read_record(data)
    except StoredGroupMismatch as e:
        raise StoredGroupMismatch("%s: %s" % (path, e)) from e
    if not isinstance(record, schema.SArithRecord):
        raise StoredGroupMismatch("%s: not the data of an S-arithmetic group" % path)
    for name, stored, asked in (("p", record.p, p), ("discriminant", record.discriminant, D), ("level", record.level, N)):
        if stored != asked:
            raise StoredGroupMismatch("%s: the stored %s is %s, not %s" % (path, name, stored, asked))
    groups = []
    for key, M in (("Gn", N), ("Gpn", p * N)):
        fpath = find(data["files"][key], roots)
        if fpath is None:
            raise StoredGroupMismatch("%s: the file %s of %s is missing" % (path, data["files"][key], key))
        expected = order_basis(D, M) if order_basis is not None else None
        groups.append(_load_new_fuchsian(fpath, expected))
    for key, H, M, stored_basis in (("Gn", groups[0], N, record.Gn_O_basis), ("Gpn", groups[1], p * N, record.Gpn_O_basis)):
        if tuple(H.B.invariants()) != record.abtuple:
            raise StoredGroupMismatch("%s: %s is not in the quaternion algebra %s" % (path, key, record.abtuple))
        if H.discriminant != D or H.level != M:
            raise StoredGroupMismatch(
                "%s: %s has discriminant %s and level %s, not %s and %s" % (path, key, H.discriminant, H.level, D, M)
            )
        try:
            same_order = H.B.quaternion_order(list(stored_basis)) == H.O
        except (TypeError, ValueError, ArithmeticError) as e:
            raise StoredGroupMismatch("%s: the stored order of %s is not an order: %s" % (path, key, e)) from e
        if not same_order:
            raise StoredGroupMismatch("%s: the order of %s is not the stored one" % (path, key))
    return record, groups[0], groups[1]


def first_difference(a, b, prefix=""):
    r"""
    A description of the first difference between two JSON-like values, or None if they are equal.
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


_ORDER_BASIS_KEYS = ("O_basis", "Gn_O_basis", "Gpn_O_basis")


def lattice_hnf(encoded_basis):
    r"""
    A canonical form of the lattice spanned by the quaternions ``encoded_basis`` (encoded as by
    encode_quaternion): the Hermite normal form of the basis scaled to integers, as strings. Two bases give the
    same Z-module exactly when this is the same.

    EXAMPLES::

        sage: from darmonpoints.groups.store import lattice_hnf
        sage: lattice_hnf([["1","0","0","0"], ["0","1/2","0","0"]]) == lattice_hnf([["1","1/2","0","0"], ["0","-1/2","0","0"]])
        True
    """
    M = matrix(QQ, [[decode_rational(x) for x in v] for v in encoded_basis])
    d = M.denominator()
    H = (d * M).change_ring(ZZ).hermite_form()
    return {"denominator": str(d), "hnf": [[str(x) for x in row] for row in H.rows()]}


def _with_lattices(d):
    return {
        k: (lattice_hnf(v) if k in _ORDER_BASIS_KEYS else v) for k, v in d.items()
    }


def verify_stored_group(G_reloaded):
    r"""
    Raise StoredGroupMismatch unless the group ``G_reloaded``, rebuilt from the store, reproduces the stored
    data: exporting it gives the data stored, and it has the invariants recorded (under ``checks``) when the
    files were written (word problems, relations, abelianization, wp, Bruhat-Tits and Up representatives,
    p-adic splitting). Returns a list of what was checked.

    Groups computed with Magma must reproduce the data bit for bit. For groups computed with the PARI backend
    the bases of the orders are only compared as lattices (the rebuilt group has the magma layout, whose
    reduced basis of the same order can differ).
    """
    done = []
    for name, H in (("Gn", G_reloaded.large_group()), ("Gpn", G_reloaded.small_group())):
        stored = H._stored_data
        exported = payload(export_arithgroup(H))
        recorded = payload(stored)
        if stored.get("header", {}).get("backend") == "pari":
            exported, recorded = _with_lattices(exported), _with_lattices(recorded)
        d = first_difference(exported, recorded)
        if d:
            raise StoredGroupMismatch(
                "%s: exporting the rebuilt group does not give the stored data (%s)" % (name, d)
            )
        if "checks" not in stored:
            raise StoredGroupMismatch("%s: the stored data has no recorded invariants" % name)
        d = first_difference(arithgroup_invariants(H), stored["checks"])
        if d:
            raise StoredGroupMismatch(
                "%s: the rebuilt group does not have the recorded invariants (%s)" % (name, d)
            )
        done.append(
            "%s: data round trip, %s word problems, relations, abelianization"
            % (name, len(stored["checks"]["words"]))
        )
    stored = G_reloaded._stored_data
    exported = payload(export_sarithgroup(G_reloaded))
    recorded = payload(stored)
    if stored.get("header", {}).get("backend") == "pari":
        exported, recorded = _with_lattices(exported), _with_lattices(recorded)
    d = first_difference(exported, recorded)
    if d:
        raise StoredGroupMismatch(
            "Exporting the rebuilt S-arithmetic group does not give the stored data (%s)" % d
        )
    if "checks" not in stored:
        raise StoredGroupMismatch("The stored S-arithmetic data has no recorded invariants")
    d = first_difference(sarithgroup_invariants(G_reloaded), stored["checks"])
    if d:
        raise StoredGroupMismatch(
            "The rebuilt S-arithmetic group does not have the recorded invariants (%s)" % d
        )
    done.append("S-arithmetic: data round trip, wp, BT and Up representatives, p-adic splitting")
    Gn = G_reloaded.large_group()
    for ls, entry in (stored.get("hecke_reps") or {}).items():
        validate_hecke_reps(Gn, ls, decode_hecke_reps(Gn.B, entry), full=True)
    if stored.get("hecke_reps"):
        done.append("Hecke representatives of %s primes (norms, cosets)" % len(stored["hecke_reps"]))
    return done


def save_group(
    G, D, root, roots, magma=None, seed=None, grouptype="PSL2", verify=True,
    order_basis=None, hecke_reps=None,
):
    r"""
    Store the S-arithmetic group ``G`` of (p, D, N) under ``root`` (``roots``, which should start with ``root``,
    is where already stored files are looked for) and return it rebuilt from the store. If the group is already
    stored, nothing is written and the stored group is returned. The files are verified at once
    (verify_stored_group): if anything differs the files written are removed and StoredGroupMismatch is
    raised. ``hecke_reps`` is an optional dictionary ``{l: hecke_reps_entry(...)}`` stored with the group.
    """
    p, N = int(G.prime()), int(G.level)
    root = Path(root)
    magma = NoMagma() if magma is None else as_lazy_magma(magma)
    if find(sarith_relpath(p, D, N, grouptype), roots) is not None:
        return load_group(p, D, N, roots, grouptype, magma=magma, order_basis=order_basis)
    backend = backend_of(G)
    if backend == "pari":
        missing = [
            fuchsian_relpath(D, M, grouptype)
            for M in (N, p * N)
            if find(fuchsian_relpath(D, M, grouptype), roots) is None
        ]
        if missing:  # nothing is written
            raise NotImplementedError(
                "The group was computed with the PARI backend and its Fuchsian groups %s are not stored; "
                "PARI Fuchsian groups cannot be exported yet (see export_arithgroup)" % missing
            )
    G.get_BT_reps()
    data = export_sarithgroup(G, seed=seed)
    data["checks"] = sarithgroup_invariants(G, prec=data["padic_splitting"]["prec"])
    if hecke_reps:
        data["hecke_reps"] = {str(int(l)): e for l, e in hecke_reps.items()}
    data["files"] = {}
    written = []
    for key, H, M in (("Gn", G.large_group(), N), ("Gpn", G.small_group(), p * N)):
        rel = fuchsian_relpath(D, M, grouptype)
        data["files"][key] = rel
        if find(rel, roots) is None:
            hdata = export_arithgroup(H, seed=seed)
            hdata["checks"] = arithgroup_invariants(H)
            hdata["header"]["backend"] = backend
            if write_json_once(root / rel, hdata):
                written.append(root / rel)
    spath = root / sarith_relpath(p, D, N, grouptype)
    if not write_json_once(spath, data):  # Written meanwhile by another process
        return load_group(p, D, N, roots, grouptype, magma=magma, order_basis=order_basis)
    written.append(spath)
    try:
        with magma_forbidden_block():
            G_reloaded = load_group(p, D, N, roots, grouptype, magma=NoMagma(), order_basis=order_basis)
            if verify:
                verify_stored_group(G_reloaded)
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    # The rebuilt group uses the session of G whenever it needs Magma
    return load_group(p, D, N, roots, grouptype, magma=magma, order_basis=order_basis)


def stored_files(root):
    r"""
    The relative paths of all the files of the store under ``root``, sorted (fuchsian first).
    """
    root = Path(root)
    return sorted(
        str(p.relative_to(root)) for p in root.glob("*/*/*.json.gz")
    )


def convert_store_to_schema_2(src_root, dst_root, hecke_reps=None, tool=None):
    r"""
    Write a schema 2 copy of every file of the store ``src_root`` under ``dst_root`` (a staging directory: the
    source is never touched and existing files of ``dst_root`` are not overwritten). ``hecke_reps`` maps
    ``(p, D, N)`` to a dictionary ``{l: hecke_reps_entry(...)}``. Returns the list of relative paths written.
    """
    out = []
    for rel in stored_files(src_root):
        src = Path(src_root) / rel
        data = json.loads(read_json_text(src))
        extra = None
        if data.get("kind") == SARITH_KIND:
            extra = (hecke_reps or {}).get((data["p"], data["discriminant"], data["level"]))
        new = to_schema_2(data, hecke_reps=extra, source_sha256=sha256_of_file_text(src), tool=tool)
        if write_json_once(Path(dst_root) / rel, new):
            out.append(rel)
    return out


def compare_stores(v1_root, v2_root, order_basis=None):
    r"""
    Compare the store ``v1_root`` with its schema 2 copy ``v2_root`` (see convert_store_to_schema_2), with Magma
    forbidden: every group is rebuilt from both and must have the same data (payload), recorded ``checks`` and
    invariants (``sarithgroup_invariants`` / ``arithgroup_invariants`` of the rebuilt groups). Returns a list of
    ``(relative path, schema versions, what was compared)``; raises StoredGroupMismatch at the first difference.
    """
    report = []
    with magma_forbidden_block():
        for rel in stored_files(v1_root):
            d1 = read_json(Path(v1_root) / rel)
            path2 = Path(v2_root) / rel
            if not path2.is_file():
                raise StoredGroupMismatch("%s: missing in %s" % (rel, v2_root))
            d2 = read_json(path2)
            if d1["schema_version"] != 1 or d2["schema_version"] != 2:
                raise StoredGroupMismatch("%s: schema versions %s, %s" % (rel, d1["schema_version"], d2["schema_version"]))
            for k in ("payload", "checks", "files"):
                a = payload(d1) if k == "payload" else d1.get(k)
                b = payload(d2) if k == "payload" else d2.get(k)
                d = first_difference(a, b)
                if d:
                    raise StoredGroupMismatch("%s: %s differs (%s)" % (rel, k, d))
            d = first_difference(
                {k: v for k, v in d1["header"].items()},
                {k: v for k, v in d2["header"].items() if k in d1["header"]},
            )
            if d:
                raise StoredGroupMismatch("%s: header differs (%s)" % (rel, d))
            report.append((rel, (1, 2), "payload, checks, files, header keys"))
        for rel in stored_files(v1_root):
            if not rel.startswith("sarith/"):
                continue
            p, D, N = [int(x) for x in Path(rel).parent.name.split("_")]
            invs = []
            for root in (v1_root, v2_root):
                G = load_group(p, D, N, [root], order_basis=order_basis)
                inv = {
                    "sarith": sarithgroup_invariants(G),
                    "Gn": arithgroup_invariants(G.large_group()),
                    "Gpn": arithgroup_invariants(G.small_group()),
                }
                invs.append(inv)
                verify_stored_group(G)
            d = first_difference(invs[0], invs[1])
            if d:
                raise StoredGroupMismatch("%s: invariants of the rebuilt groups differ (%s)" % (rel, d))
            report.append((rel, (1, 2), "rebuilt groups: verify_stored_group and invariants equal"))
    return report


#########################################
# The store as an object (WP 2a3)       #
#########################################


class Store:
    r"""
    A store of groups: the directories ``roots`` it reads from (searched in order), the directory ``write_root`` it
    writes to (default: none, the store is read-only) and the callback ``order_basis(D, M)`` that gives the expected
    basis of the Eichler order ``EO_<D>_<M>`` (``None`` to skip the check). The successor of the module-level
    functions of ``level_computations.arith_group_store`` (``read_roots``, ``write_root``, ``find``,
    ``load_arith_group``, ``save_arith_group``, ``_order_basis``), whose roots and Eichler orders are arguments here.
    The methods call :func:`load_group`, :func:`verify_stored_group` and :func:`save_group`, which are unchanged.

    EXAMPLES::

        sage: from darmonpoints.groups.store import Store
        sage: S = Store(["/nonexistent"])
        sage: S.find("fuchsian/EO_6_1/PSL2.json.gz") is None, S.load(5, 6, 1) is None
        (True, True)
        sage: S.write_root is None
        True
    """

    def __init__(self, roots, write_root=None, order_basis=None):
        self.roots = [Path(r) for r in roots]
        self.write_root = None if write_root is None else Path(write_root)
        self.order_basis = order_basis

    first_difference = staticmethod(first_difference)

    def find(self, relpath):
        r"""
        The first existing file ``root/relpath`` among the roots, or None.

        EXAMPLES::

            sage: from darmonpoints.groups.store import Store
            sage: Store([]).find("x") is None
            True
        """
        return find(relpath, self.roots)

    def load(self, p, D, N, grouptype="PSL2", magma=None, check_orders=True):
        r"""
        The stored S-arithmetic group of ``(p, D, N)``, rebuilt without Magma, or None if it is not stored (see
        :func:`load_group`). With ``check_orders`` the stored orders must be those of the ``order_basis``
        callback.

        EXAMPLES::

            sage: from darmonpoints.groups.store import Store
            sage: Store(["/nonexistent"]).load(7, 6, 5) is None
            True
        """
        return load_group(
            p, D, N, self.roots, grouptype, magma=magma, order_basis=self.order_basis if check_orders else None
        )

    def load_fuchsian(self, D, M, grouptype="PSL2", check_orders=True):
        r"""
        The stored Fuchsian group of ``EO_<D>_<M>`` as a new :class:`~darmonpoints.groups.fuchsian.FuchsianGroup`,
        or None if it is not stored (see :func:`load_fuchsian_new`). With ``check_orders`` the stored order must
        be the one of the ``order_basis`` callback.

        EXAMPLES::

            sage: from darmonpoints.groups.store import Store
            sage: Store(["/nonexistent"]).load_fuchsian(6, 1) is None
            True
        """
        return load_fuchsian_new(
            D, M, self.roots, grouptype, order_basis=self.order_basis if check_orders else None
        )

    def load_parts(self, p, D, N, grouptype="PSL2", check_orders=True):
        r"""
        ``(SArithRecord, Gn, Gpn)`` of the stored ``(p, D, N)`` with ``Gn`` and ``Gpn`` of the new Fuchsian class, or
        None if it is not stored (see :func:`load_parts_new`).

        EXAMPLES::

            sage: from darmonpoints.groups.store import Store
            sage: Store(["/nonexistent"]).load_parts(7, 6, 5) is None
            True
        """
        return load_parts_new(
            p, D, N, self.roots, grouptype, order_basis=self.order_basis if check_orders else None
        )

    def verify(self, G):
        r"""
        The list of what was checked on the rebuilt group ``G`` (see :func:`verify_stored_group`); raises
        ``StoredGroupMismatch`` if it does not reproduce the stored data.
        """
        return verify_stored_group(G)

    def save(self, G, D, seed=None, grouptype="PSL2", root=None, verify=True, hecke_reps=None):
        r"""
        Store the S-arithmetic group ``G`` of ``(p, D, N)`` under ``root`` (default: ``write_root``) and return it
        rebuilt from the store (see :func:`save_group`; the first writer wins, a failed verification removes the
        files written). ``ValueError`` if there is nowhere to write.

        EXAMPLES::

            sage: from darmonpoints.groups.store import Store
            sage: Store([]).save(None, 6)
            Traceback (most recent call last):
            ...
            ValueError: This store has no write_root and no root was given
        """
        root = root if root is not None else self.write_root
        if root is None:
            raise ValueError("This store has no write_root and no root was given")
        root = Path(root)
        roots = [root] + [r for r in self.roots if r != root]
        return save_group(
            G,
            D,
            root,
            roots,
            magma=G.magma,
            seed=seed,
            grouptype=grouptype,
            verify=verify,
            order_basis=self.order_basis,
            hecke_reps=hecke_reps,
        )
