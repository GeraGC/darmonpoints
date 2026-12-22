r"""
Versioned JSON: one codec for rationals, reals, complexes, quaternions and p-adic values.

Two encodings, both frozen:

- the *tagged values* of the result files (schema :data:`SCHEMA_VERSION`, written by
  ``level_computations.data_json``): :class:`Encoder`, :class:`Decoder`, :func:`dumps`, :func:`load_document`.
  Everything that is not plain JSON is an object with a ``"$"`` key; p-adic numbers are
  ``{"$": "padic", "f": field id, "p", "v", "prec" (relative), "u": [decimal strings]}`` with a table
  ``fields: {id: {p, cap, modulus, var, type}}``; a zero is ``{"$": "padic", "f", "p", "zero": true,
  "prec": absolute}``. In a ramified field only zeros and units can be written, and nothing in an extension of an
  extension of `\QQ_p` (``Unsupported`` otherwise: ``data_json`` writes such values wrongly);
- the untagged values of the group store (schema of :mod:`darmonpoints.groups.store`): ``encode_rational``,
  ``encode_real``, ``encode_complex``, ``encode_quaternion``, ``encode_word``, ``encode_real_matrix`` and their
  decoders.

:func:`read_json` and :func:`write_json_once` read and write gzipped JSON.

EXAMPLES::

    sage: from darmonpoints.core.records import Encoder, Decoder, dumps
    sage: K = Qp(5, 10)
    sage: e = Encoder()
    sage: data = e.enc({(1, 2): [K(10), 3/7, ZZ(4)]})
    sage: Decoder(e.field_defs).dec(data) == {(1, 2): [K(10), 3/7, 4]}
    True
    sage: dumps(e.enc(K(10)))
    '{"$":"padic","f":"f0","p":5,"v":1,"prec":10,"u":["2"]}'
"""

import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path

from sage.matrix.constructor import Matrix as matrix
from sage.rings.complex_mpfr import ComplexField
from sage.rings.integer import Integer
from sage.rings.integer_ring import Z as ZZ
from sage.rings.padics.factory import Qp
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational import Rational
from sage.rings.rational_field import Q as QQ
from sage.rings.real_mpfr import RealField

from .errors import StoredGroupMismatch

SCHEMA_VERSION = 1  # of the documents with tagged values
_SAFE = 2 ** 53


class Unsupported(TypeError):
    r"""
    A value the format cannot hold.
    """


class CProd(tuple):
    r"""
    A tuple that is written with the tag ``cprod`` (an element of a Cartesian product). Only produced by a
    ``Decoder(..., keep_cprod=True)``, so that a document can be written back unchanged.
    """


class Encoder:
    r"""
    Python/Sage objects to tagged values; collects the p-adic fields used in ``field_defs``.
    """

    def __init__(self):
        self.fields = {}  # key -> id
        self.field_defs = {}  # id -> definition

    def _field(self, K):
        if K.relative_degree() != K.absolute_degree():
            # only one defining polynomial is stored: the layer below would be lost
            raise Unsupported("p-adic value in an extension of an extension of Qp")
        p = int(K.prime())
        cap = int(K.precision_cap())
        mod = [str(c) for c in K.defining_polynomial(exact=True).list()]
        var = str(K.variable_name())
        key = (p, cap, tuple(mod), var)
        if key not in self.fields:
            fid = f"f{len(self.fields)}"
            self.fields[key] = fid
            self.field_defs[fid] = {"p": p, "cap": cap, "modulus": mod, "var": var, "type": str(type(K).__name__)}
        return self.fields[key]

    def enc(self, o):
        if o is None or isinstance(o, (bool, str)):
            return o
        if isinstance(o, int):
            return o if abs(o) < _SAFE else {"$": "int", "v": str(o)}
        if isinstance(o, float):
            if o != o or o in (float("inf"), float("-inf")):
                return {"$": "float", "v": repr(o)}
            return o
        if isinstance(o, Integer):
            return {"$": "ZZ", "v": str(o)}
        if isinstance(o, Rational):
            return {"$": "QQ", "v": str(o)}
        if isinstance(o, CProd):
            return {"$": "cprod", "v": [self.enc(x) for x in o]}
        if isinstance(o, tuple):
            return {"$": "tuple", "v": [self.enc(x) for x in o]}
        if isinstance(o, list):
            return [self.enc(x) for x in o]
        if isinstance(o, dict):
            if all(isinstance(k, str) for k in o) and "$" not in o:
                return {k: self.enc(v) for k, v in o.items()}
            return {"$": "dict", "items": [[self.enc(k), self.enc(v)] for k, v in o.items()]}
        module = type(o).__module__
        if "cartesian_product" in module:
            return {"$": "cprod", "v": [self.enc(x) for x in o]}
        if "qadic" in module or "padic" in module:
            return self._padic(o)
        if "quaternion_algebra_element" in module:
            a, b = o.parent().invariants()
            return {"$": "quat", "a": str(a), "b": str(b), "c": [str(c) for c in o.coefficient_tuple()]}
        if hasattr(o, "list") and hasattr(o, "degree") and hasattr(o, "variable_name") and hasattr(o, "base_ring"):
            R = o.base_ring()
            if R is ZZ or R is QQ:
                return {"$": "poly", "ring": "ZZ" if R is ZZ else "QQ", "var": str(o.variable_name()),
                        "c": [str(c) for c in o.list()]}
        raise Unsupported(module + "." + type(o).__name__)

    def _padic(self, x):
        K = x.parent()
        fid = self._field(K)
        p = int(K.prime())
        if x.is_zero():
            return {"$": "padic", "f": fid, "p": p, "zero": True, "prec": int(x.precision_absolute())}
        v = int(x.valuation())
        if v != 0 and K.absolute_e() != 1:
            # the format writes p^v times a unit, with v counted in uniformizers: it cannot hold these
            raise Unsupported("p-adic value of nonzero valuation in a ramified field")
        r = int(x.precision_relative())
        unit = x / K(p) ** v
        coeffs = [QQ(c) for c in unit.polynomial().list()]
        coeffs += [QQ(0)] * (K.degree() - len(coeffs))
        mod = ZZ(p) ** r
        u = []
        for c in coeffs:
            if c.denominator() % p == 0:
                raise ValueError(f"non-integral unit coefficient {c}")
            u.append(str(ZZ(c.numerator() * c.denominator().inverse_mod(mod)) % mod))
        return {"$": "padic", "f": fid, "p": p, "v": v, "prec": r, "u": u}


class Decoder:
    r"""
    Tagged values back to objects, with the table ``fields`` of the document. Elements of Cartesian products
    become tuples, or :class:`CProd` if ``keep_cprod``.
    """

    def __init__(self, fields, keep_cprod=False):
        self.fdefs = fields
        self.keep_cprod = keep_cprod
        self.K = {}

    def _field(self, fid):
        if fid not in self.K:
            d = self.fdefs[fid]
            self.K[fid] = Qp(d["p"], d["cap"])
            if len(d["modulus"]) > 2:  # else the field is Qp itself
                R = PolynomialRing(QQ, "x")
                f = R([QQ(c) for c in d["modulus"]])
                self.K[fid] = self.K[fid].extension(f, names=d["var"])
        return self.K[fid]

    def dec(self, o):
        if isinstance(o, list):
            return [self.dec(x) for x in o]
        if not isinstance(o, dict):
            return o
        t = o.get("$")
        if t is None:
            return {k: self.dec(v) for k, v in o.items()}
        if t == "int":
            return int(o["v"])
        if t == "float":
            return float(o["v"])
        if t == "ZZ":
            return Integer(o["v"])
        if t == "QQ":
            return QQ(o["v"])
        if t == "tuple" or (t == "cprod" and not self.keep_cprod):
            return tuple(self.dec(x) for x in o["v"])
        if t == "cprod":
            return CProd(self.dec(x) for x in o["v"])
        if t == "dict":
            return {self.dec(k): self.dec(v) for k, v in o["items"]}
        if t == "poly":
            R = ZZ if o["ring"] == "ZZ" else QQ
            return PolynomialRing(R, o["var"])([R(c) for c in o["c"]])
        if t == "quat":
            from sage.algebras.quatalg.quaternion_algebra import QuaternionAlgebra

            B = QuaternionAlgebra(QQ, QQ(o["a"]), QQ(o["b"]))
            return B([QQ(c) for c in o["c"]])
        if t == "padic":
            K = self._field(o["f"])
            if o.get("zero"):
                return K(0).add_bigoh(o["prec"])
            g = K.gen()
            unit = sum((K(ZZ(c)) * g ** i for i, c in enumerate(o["u"])), K(0)).add_bigoh(o["prec"])
            return K(o["p"]) ** o["v"] * unit
        raise Unsupported(f"tag {t}")


def dumps(doc):
    r"""
    The JSON text of a document, as the result files are written.
    """
    return json.dumps(doc, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def load_document(doc):
    r"""
    The object stored in a result document.

    EXAMPLES::

        sage: from darmonpoints.core.records import load_document
        sage: load_document({"schema_version": 1, "fields": {}, "data": {"$": "QQ", "v": "1/3"}})
        1/3
    """
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {doc.get('schema_version')}")
    return Decoder(doc["fields"]).dec(doc["data"])


# ---------------------------------------------------------------- values of the group store


def encode_rational(x):
    r"""
    EXAMPLES::

        sage: from darmonpoints.core.records import encode_rational, decode_rational
        sage: encode_rational(-7/12), decode_rational("-7/12")
        ('-7/12', -7/12)
    """
    return str(QQ(x))


def decode_rational(s):
    r"""
    EXAMPLES::

        sage: from darmonpoints.core.records import decode_rational
        sage: decode_rational("5/10")
        1/2
    """
    return QQ(s)


def encode_quaternion(x):
    r"""
    EXAMPLES::

        sage: from darmonpoints.core.records import encode_quaternion, decode_quaternion
        sage: B.<i,j,k> = QuaternionAlgebra(6, -1)
        sage: encode_quaternion(1/2 + 3*k), decode_quaternion(B, ["1/2", "0", "0", "3"])
        (['1/2', '0', '0', '3'], 1/2 + 3*k)
    """
    return [encode_rational(c) for c in x.coefficient_tuple()]


def decode_quaternion(B, v):
    if len(v) != 4:
        raise StoredGroupMismatch("A quaternion should have 4 coordinates, got %s" % (v,))
    return B([decode_rational(c) for c in v])


def encode_word(w):
    r"""
    EXAMPLES::

        sage: from darmonpoints.core.records import encode_word
        sage: encode_word((ZZ(1), ZZ(-2)))
        [1, -2]
    """
    return [int(i) for i in w]


def encode_real(x):
    r"""
    ``[sign * mantissa, exponent, precision]``.

    EXAMPLES::

        sage: from darmonpoints.core.records import encode_real, decode_real
        sage: x = RealField(100)(pi)
        sage: decode_real(encode_real(x)) == x
        True
    """
    prec = int(x.prec())
    if x.is_zero():
        return ["0", 0, prec]
    s, m, e = x.sign_mantissa_exponent()
    return [str(ZZ(s) * ZZ(m)), int(e), prec]


def decode_real(v):
    m, e, prec = v
    return RealField(int(prec))(QQ(ZZ(m)) * QQ(2) ** int(e))


def encode_complex(z):
    r"""
    EXAMPLES::

        sage: from darmonpoints.core.records import encode_complex, decode_complex
        sage: z = ComplexField(80)(1/3, -2)
        sage: decode_complex(encode_complex(z)) == z
        True
    """
    return [encode_real(z.real()), encode_real(z.imag())]


def decode_complex(v):
    re, im = decode_real(v[0]), decode_real(v[1])
    return ComplexField(re.prec())(re, im)


def encode_real_matrix(M):
    r"""
    EXAMPLES::

        sage: from darmonpoints.core.records import encode_real_matrix, decode_real_matrix
        sage: M = matrix(RealField(60), 2, 2, [1, 2, 3, 4])
        sage: decode_real_matrix(encode_real_matrix(M), 60) == M
        True
    """
    return [encode_real(x) for x in M.list()]


def decode_real_matrix(v, prec):
    return matrix(RealField(prec), 2, 2, [decode_real(x) for x in v])


# ---------------------------------------------------------------- files


def read_json_text(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return f.read()


def read_json(path):
    r"""
    The content of a gzipped JSON file.

    EXAMPLES::

        sage: from darmonpoints.core.records import read_json, write_json_once
        sage: path = tmp_dir() + "/a/b.json.gz"
        sage: write_json_once(path, {"a": int(1)}), write_json_once(path, {"a": int(2)}), read_json(path)
        (True, False, {'a': 1})
    """
    return json.loads(read_json_text(path))


def sha256_of_file_text(path):
    r"""
    The sha256 of the (uncompressed) JSON text of a stored file: independent of how it was compressed.

    EXAMPLES::

        sage: from darmonpoints.core.records import sha256_of_file_text, write_json_once
        sage: path = tmp_dir() + "/b.json.gz"
        sage: _ = write_json_once(path, [int(1)])
        sage: sha256_of_file_text(path)[:16]
        '080a9ed428559ef6'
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
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_" + path.name.split(".")[0], suffix=".json.gz")
    try:
        with os.fdopen(fd, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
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
