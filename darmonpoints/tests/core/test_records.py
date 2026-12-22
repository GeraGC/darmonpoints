"""Byte identity with the stored files. DARMON_DATASETS overrides the location of the datasets repository."""
import gzip
import json
import os
import random
import re
import tempfile
import unittest
from pathlib import Path

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, ComplexField, PolynomialRing, Qq, QuaternionAlgebra, RealField

from darmonpoints.core import records
from darmonpoints.groups import store

DATASETS = Path(os.environ.get("DARMON_DATASETS", Path.home() / "DarmonVonk/datasets"))


def _import_data_json():
    try:
        from level_computations import data_json
        return data_json
    except ImportError:
        if os.environ.get("COMPAT_REQUIRE_LC") == "1":
            raise
        return None


class TestUnsupportedFields(unittest.TestCase):
    def test_two_step_extensions(self):
        R = PolynomialRing(QQ, "y")
        y = R.gen()
        K0 = Qq(ZZ(25), 10, names="g")
        for K in (K0.extension(y ** 2 - 5, names="pi"),):
            for x in (K(0), K(0).add_bigoh(3), K(1), K.gen()):
                self.assertRaises(records.Unsupported, records.Encoder().enc, x)


@unittest.skipUnless((DATASETS / "json").is_dir(), "no datasets")
class TestResultFiles(unittest.TestCase):
    def test_byte_identity(self):
        old = _import_data_json()
        files = sorted(str(f) for f in (DATASETS / "json").rglob("*.json.gz"))
        sample = random.Random(20261222).sample(files, 200)
        kinds, npadic, ncprod = set(), 0, 0
        for path in sample:
            text = records.read_json_text(path)
            doc = json.loads(text)
            kinds.add(doc["kind"])
            npadic += bool(doc["fields"])
            ncprod += '"cprod"' in text
            obj = records.Decoder(doc["fields"], keep_cprod=True).dec(doc["data"])
            enc = records.Encoder()
            new = dict(doc, data=enc.enc(obj))
            new["fields"] = enc.field_defs
            self.assertEqual(records.dumps(new).encode(), text.encode(), path)
            if old is not None:
                a, b = old.load_document(doc), records.load_document(doc)
                self.assertTrue(old.strict_equal(a, b), path)
                e1, e2 = old.Encoder(), records.Encoder()
                self.assertEqual(records.dumps([e1.enc(a), e1.field_defs]), records.dumps([e2.enc(b), e2.field_defs]))
        print("\nresult files: %d of %d byte-identical (%d with p-adics, %d with cprod), kinds %s; compared with "
              "data_json: %s" % (len(sample), len(files), npadic, ncprod, sorted(kinds), old is not None))


_RATIONAL = re.compile(r"^-?\d+(/\d+)?$")


def _is_real(v):
    return (isinstance(v, list) and len(v) == 3 and isinstance(v[0], str) and bool(re.match(r"^-?\d+$", v[0]))
            and isinstance(v[1], int) and isinstance(v[2], int))


@unittest.skipUnless((DATASETS / "arith_groups_v2").is_dir(), "no datasets")
class TestStoreFiles(unittest.TestCase):
    def recode(self, v, counts):
        # decode and re-encode every encoded value, checking that old and new agree
        if _is_real(v):
            a, b = store.decode_real(v), records.decode_real(v)
            self.assertEqual((a, a.prec()), (b, b.prec()))
            self.assertEqual(store.encode_real(a), records.encode_real(b))
            counts["real"] += 1
            return records.encode_real(b)
        if isinstance(v, str) and _RATIONAL.match(v):
            self.assertEqual(store.decode_rational(v), records.decode_rational(v))
            counts["rational"] += 1
            new = records.encode_rational(records.decode_rational(v))
            self.assertEqual(new, store.encode_rational(store.decode_rational(v)))
            return new
        if isinstance(v, list):
            if len(v) == 4 and all(isinstance(c, str) and _RATIONAL.match(c) for c in v):
                B = QuaternionAlgebra(QQ, 6, -1)
                a, b = store.decode_quaternion(B, v), records.decode_quaternion(B, v)
                self.assertEqual(a, b)
                self.assertEqual(store.encode_quaternion(a), records.encode_quaternion(b))
                counts["quaternion"] += 1
            elif v and all(type(c) is int for c in v):
                self.assertEqual(store.encode_word(v), records.encode_word(v))
                counts["int list"] += 1
            return [self.recode(x, counts) for x in v]
        if isinstance(v, dict):
            return {k: self.recode(x, counts) for k, x in v.items()}
        return v

    def test_byte_identity(self):
        files = sorted((DATASETS / "arith_groups_v2").rglob("*.json.gz"))
        counts = dict.fromkeys(["rational", "real", "quaternion", "int list"], 0)
        with tempfile.TemporaryDirectory() as d:
            for i, path in enumerate(files):
                text = records.read_json_text(path)
                new = self.recode(json.loads(text), counts)
                self.assertEqual(json.dumps(new, separators=(",", ":")), text, path)
                self.assertEqual(records.sha256_of_file_text(path), store.sha256_of_file_text(path))
                a, b = Path(d) / "old" / ("%d.json.gz" % i), Path(d) / "new" / ("%d.json.gz" % i)
                self.assertTrue(store.write_json_once(a, new))
                self.assertTrue(records.write_json_once(b, new))
                self.assertFalse(records.write_json_once(b, new))
                self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertEqual(len(files), 18)
        print("\nstore files: %d byte-identical, values compared with the old codecs: %s" % (len(files), counts))


class TestCodecs(unittest.TestCase):
    def test_tagged_random(self):
        from sage.all import PolynomialRing, Qp, Qq

        rng = random.Random(8)
        R = PolynomialRing(QQ, "x")
        x = R.gen()
        fields = [Qp(5, 30), Qq(ZZ(49), 30, names="g"), Qp(3, 30).extension(x ** 2 - 3, names="pi")]
        old = _import_data_json()
        n = 0
        for _ in range(100):
            K = rng.choice(fields)
            z = sum((K(rng.randrange(-10 ** 8, 10 ** 8)) * K.gen() ** i for i in range(K.degree())), K(0))
            if K.absolute_e() == 1:
                z = (z * K(K.prime()) ** rng.randrange(-3, 4)).add_bigoh(rng.randrange(1, 20))
            else:  # only units (and zeros) of ramified fields fit the format
                z = (1 + K.uniformizer() * z).add_bigoh(rng.randrange(1, 20))
                self.assertRaises(records.Unsupported, records.Encoder().enc, K.uniformizer() * z)
            obj = {(1, 2): [z, K(0).add_bigoh(5), QQ(rng.randrange(100)) / 7, ZZ(-3), 2 ** 60, 1.5, None],
                   "p": R([1, rng.randrange(9)]), "i": float("inf")}
            e = records.Encoder()
            text = records.dumps(e.enc(obj))
            back = records.Decoder(e.field_defs).dec(json.loads(text))
            f = records.Encoder()
            self.assertEqual(records.dumps(f.enc(back)), text)
            if old is not None:
                g = old.Encoder()
                self.assertEqual(old.dumps(g.enc(obj)), text)
                self.assertEqual(g.field_defs, e.field_defs)
                if K.degree() > 1:  # data_json cannot read back values of Qp itself
                    self.assertTrue(old.strict_equal(old.Decoder(g.field_defs).dec(json.loads(text)), back))
            n += 1
        print("\ntagged values: %d random objects" % n)

    def test_random_values(self):
        rng = random.Random(7)
        B = QuaternionAlgebra(QQ, 14, -1)
        n = 300
        for _ in range(n):
            q = QQ(rng.randrange(-10 ** 9, 10 ** 9)) / rng.randrange(1, 10 ** 6)
            self.assertEqual(records.encode_rational(q), store.encode_rational(q))
            x = B([q, q ** 2, -q, rng.randrange(5)])
            self.assertEqual(records.encode_quaternion(x), store.encode_quaternion(x))
            prec = rng.randrange(2, 300)
            r = RealField(prec)(q) * rng.choice([0, 1, -1])
            self.assertEqual(records.encode_real(r), store.encode_real(r))
            z = ComplexField(prec)(r, q)
            self.assertEqual(records.encode_complex(z), store.encode_complex(z))
            v = store.encode_complex(z)
            self.assertEqual(records.decode_complex(v), store.decode_complex(v))
            M = sage.all.matrix(RealField(prec), 2, 2, [r, q, -r, 1])
            self.assertEqual(records.encode_real_matrix(M), store.encode_real_matrix(M))
            v = store.encode_real_matrix(M)
            self.assertEqual(records.decode_real_matrix(v, prec), store.decode_real_matrix(v, prec))
            w = [ZZ(rng.randrange(-9, 9)) for _ in range(5)]
            self.assertEqual(records.encode_word(w), store.encode_word(w))
        self.assertRaises(store.StoredGroupMismatch, records.decode_quaternion, B, ["1"])
        print("\nstore codecs: %d random inputs per function, equal to the old ones" % n)
