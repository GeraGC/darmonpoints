"""WP 2c part iii: every tampering of a stored entry is rejected by ``sgroups.store`` with ``StoredGroupMismatch`` and a
message that names the field, on the 7 stored levels; what ``Store.load_parts`` (2a4) alone does with each is recorded
in the counts (``load_parts.rejects`` / ``load_parts.accepts``)."""
import copy
import dataclasses
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, QuaternionAlgebra

from darmonpoints.core.errors import StoredGroupMismatch
from darmonpoints.core.records import encode_quaternion
from darmonpoints.groups import schema
from darmonpoints.groups import store as gstore
from darmonpoints.sgroups import store as S
from darmonpoints.sgroups.bigarith import BigArithGroup

from . import _store_helpers as sh
from ._helpers import SARITH_LEVELS, count, dump_counts, isolated, require_store


def tearDownModule():
    dump_counts("test_store_tamper")


def q(level, data):
    """The quaternion decoder of the algebra of an entry."""
    B = schema.read_record(data).B
    return B, lambda v: B([QQ(c) for c in v])


class Base(unittest.TestCase):
    def reject(self, level, data, field, name, load_level=None, **kw):
        """``load`` of the tampered entry raises ``StoredGroupMismatch``; the message starts with ``field``."""
        p, D, N = load_level or level
        with sh.root_with(level, data, rel=sh.sarith_rel((p, D, N)), **kw) as root:
            with self.assertRaises(StoredGroupMismatch, msg=(level, name)) as cm:
                S.load(p, D, N, [root])
            self.assertIs(type(cm.exception), StoredGroupMismatch)
            want = field if ":" in field else field + ":"
            self.assertTrue(str(cm.exception).startswith(want), (level, name, str(cm.exception)))
            try:
                gstore.Store([root]).load_parts(p, D, N)
                count("load_parts.accepts: " + name)
            except Exception as e:  # noqa: BLE001 (recorded, not asserted: the layer below)
                count("load_parts.rejects(%s): %s" % (type(e).__name__, name))
        count("rejected: " + name)

    def accept(self, level, data, name):
        with sh.root_with(level, data) as root:
            G = S.load(*level, [root])
        self.assertIsInstance(G, BigArithGroup, (level, name))
        count("accepted: " + name)
        return G


@isolated
class TestControls(Base):
    def test_the_untouched_copies_load(self):
        for level in SARITH_LEVELS:
            self.accept(level, sh.sarith_data(level), "untouched")


@isolated
class TestScalars(Base):
    def test_p_level_discriminant(self):
        for level in SARITH_LEVELS:
            p, D, N = level
            data = sh.sarith_data(level)
            other = next(x for x in (3, 5, 7, 11) if x != p and (D * N) % x != 0)
            self.reject(level, sh.mutated(level, lambda d: d.update(p=other)), "p", "p changed")
            for newN in (2 * N, 11 if N != 11 else 13):
                self.reject(level, sh.mutated(level, lambda d: d.update(level=newN)), "level", "level changed")
                # the request follows the data: the files still are those of N
                self.reject(level, sh.mutated(level, lambda d: d.update(level=newN)), "files.Gn", "level changed, request too",
                            load_level=(p, D, newN))
            self.reject(level, sh.mutated(level, lambda d: d.update(discriminant=D + 1)), "discriminant", "discriminant changed")
            self.reject(level, sh.mutated(level, lambda d: d.update(discriminant=15)), "files.Gn",
                        "discriminant changed, request too", load_level=(p, 15, N))

    def test_record_layer(self):
        require_store()
        for level in SARITH_LEVELS:
            p, D, N = level
            rec, Gn, Gpn = gstore.Store([sh.STORE]).load_parts(*level)
            other = next(x for x in (3, 5, 7, 11) if x != p and (D * N) % x != 0)
            extra = lambda **kw: dict(rec.extra, **kw)
            for name, kw, field in (
                ("p", dict(p=ZZ(other)), "p"),
                ("p composite", dict(p=ZZ(p * p)), "p"),
                ("p divides D", dict(p=ZZ(D).prime_divisors()[-1]), "p"),
                ("level", dict(level=ZZ(13 * N)), "level"),
                ("level divisible by p", dict(level=ZZ(p * N)), "level"),
                ("discriminant", dict(discriminant=ZZ(11 * 13)), "discriminant"),
                ("kind", dict(kind="other"), "kind"),
                ("schema_version", dict(schema_version=3), "schema_version"),
                ("grouptype", dict(grouptype="SL2"), "grouptype"),
                ("backend", dict(extra=extra(header=dict(rec.extra["header"], backend="gap"))), "header.backend"),
                ("files", dict(extra=extra(files=dict(rec.extra["files"], Gn=rec.extra["files"]["Gpn"]))), "files.Gn"),
                ("Gn_O_basis", dict(Gn_O_basis=rec.Gpn_O_basis), "Gn_O_basis"),
                ("Gpn_O_basis", dict(Gpn_O_basis=rec.Gn_O_basis), "Gpn_O_basis"),
                # the same numerators over twice the denominator: only the denominator of the lattice form sees it
                ("Gn_O_basis halved", dict(Gn_O_basis=[o / 2 for o in rec.Gn_O_basis]), "Gn_O_basis"),
                ("Gpn_O_basis halved", dict(Gpn_O_basis=[o / 2 for o in rec.Gpn_O_basis]), "Gpn_O_basis"),
            ):
                if name == "p divides D" and kw["p"] == 2:
                    continue
                with self.assertRaises(StoredGroupMismatch, msg=(level, name)) as cm:
                    S.validate_sarithgroup(dataclasses.replace(rec, **kw), Gn, Gpn)
                self.assertTrue(str(cm.exception).startswith(field + ":"), (level, name, str(cm.exception)))
                count("record layer: " + name)
            self.assertIs(S.validate_sarithgroup(rec, Gn, Gpn), True)
            with self.assertRaises(NotImplementedError):
                S.validate_sarithgroup(dataclasses.replace(rec, p=ZZ(2), discriminant=ZZ(11 * 13)), Gn, Gpn)

    def test_files(self):
        for level in SARITH_LEVELS:
            p, D, N = level
            other = (3, 10, 7) if level != (3, 10, 7) else (3, 14, 5)
            of = sh.sarith_data(other)["files"]

            def files(**kw):
                def fn(d):
                    for k, v in kw.items():
                        if v is None:
                            del d["files"][k]
                        else:
                            d["files"][k] = v

                return sh.mutated(level, fn)

            st = sh.sarith_data(level)["files"]
            extra = {of["Gn"]: of["Gn"], of["Gpn"]: of["Gpn"]}
            for name, data, field in (
                ("files swapped", files(Gn=st["Gpn"], Gpn=st["Gn"]), "files.Gn"),
                ("files.Gn of another level or D", files(Gn=of["Gn"]), "files.Gn"),
                ("files.Gpn of another level or D", files(Gpn=of["Gpn"]), "files.Gpn"),
                ("files.Gpn missing", files(Gpn=None), "files.Gpn"),
                ("files equal (Gn)", files(Gpn=st["Gn"]), "files.Gpn"),
                ("files equal (Gpn)", files(Gn=st["Gpn"]), "files.Gn"),
                ("no files", sh.mutated(level, lambda d: d.pop("files")), "files"),
            ):
                self.reject(level, data, field, name, fuchsian=extra)

    def test_grouptype_abtuple_kind_version(self):
        for level in SARITH_LEVELS:
            data = sh.sarith_data(level)
            a, b = (ZZ(x) for x in data["abtuple"])
            self.reject(level, sh.mutated(level, lambda d: d.update(grouptype="SL2")), "grouptype", "grouptype SL2")
            # same discriminant: (b, a) and (a, b (b^2 is a square factor)); different discriminant: (-1, -1)
            for name, ab in (("swapped", [b, a]), ("rescaled", [a, 4 * b]), ("other discriminant", [-1, -1])):
                self.assertEqual(QuaternionAlgebra(*ab).discriminant() == level[1], name != "other discriminant")
                self.reject(level, sh.mutated(level, lambda d: d.update(abtuple=[str(x) for x in ab])),
                            "abtuple:", "abtuple " + name)
            self.reject(level, sh.mutated(level, lambda d: d.update(kind="fuchsian_rational_quaternion")), "kind", "kind")
            self.reject(level, sh.mutated(level, lambda d: d.update(schema_version=3)), "schema_version:", "schema_version")
            self.reject(level, sh.mutated(level, lambda d: d["header"].update(backend="gap")), "header.backend", "backend")

    def test_unknown_keys_are_kept(self):
        for level in SARITH_LEVELS:
            G = self.accept(level, sh.mutated(level, lambda d: d.update(zzz={"a": [1]})), "extra key")
            self.assertEqual(G._record.to_data()["zzz"], {"a": [1]})


@isolated
class TestOrders(Base):
    def test_bases(self):
        for level in SARITH_LEVELS:
            p, D, N = level
            data = sh.sarith_data(level)
            for key in ("Gn_O_basis", "Gpn_O_basis"):

                def coefficient(d, key=key):
                    d[key][1][1] = str(QQ(d[key][1][1]) + 1)

                def suborder(d, key=key):
                    d[key][1] = [str(2 * QQ(c)) for c in d[key][1]]

                def reorder(d, key=key):
                    d[key] = d[key][::-1]

                def dependent(d, key=key):
                    d[key][3] = d[key][2]

                self.reject(level, sh.mutated(level, coefficient), key, "basis coefficient")
                self.reject(level, sh.mutated(level, suborder), key, "basis of a sub-order of index 2")
                self.reject(level, sh.mutated(level, dependent), key, "basis of rank 3")
                self.accept(level, sh.mutated(level, reorder), "basis reordered")
            self.reject(level, sh.mutated(level, lambda d: d.update(Gn_O_basis=d["Gpn_O_basis"], Gpn_O_basis=d["Gn_O_basis"])),
                        "Gn_O_basis", "Gn and Gpn bases swapped")
            self.reject(level, sh.mutated(level, lambda d: d.update(Gpn_O_basis=d["Gn_O_basis"])), "Gpn_O_basis", "basis of level N")
            self.reject(level, sh.mutated(level, lambda d: d.update(Gn_O_basis=d["Gpn_O_basis"])), "Gn_O_basis", "basis of level pN")


@isolated
class TestWpAndReps(Base):
    def test_wp(self):
        for level in SARITH_LEVELS:
            p = level[0]
            data = sh.sarith_data(level)
            B, dq = q(level, data)
            rec, Gn, Gpn = gstore.Store([sh.STORE]).load_parts(*level)
            wp = dq(data["wp"])
            reps = [dq(v) for v in data["BT_reps"]]
            g = Gpn.gen(0).quaternion_rep
            enc = encode_quaternion
            self.reject(level, sh.mutated(level, lambda d: d.update(wp=enc(B(1)))), "wp", "wp = 1")
            # norm p^3, passes the three tests of set_wp
            self.reject(level, sh.mutated(level, lambda d: d.update(wp=enc(p * wp))), "wp: the reduced norm", "wp of norm p^3")
            self.reject(level, sh.mutated(level, lambda d: d.update(wp=enc(B(p)))), "wp", "wp = p")
            self.reject(level, sh.mutated(level, lambda d: d.update(wp=enc(wp * reps[1]))), "wp", "wp not normalising")
            other = wp * g
            self.assertNotEqual(other, wp)
            stale = sh.mutated(level, lambda d: d.update(wp=enc(other)))
            self.reject(level, stale, "checks", "wp * g with stale checks")
            dropped = copy.deepcopy(stale)
            del dropped["checks"]
            G = self.accept(level, dropped, "wp * g without checks")
            fresh = copy.deepcopy(stale)
            fresh["checks"] = S.sarithgroup_invariants(G, prec=200)
            G = self.accept(level, fresh, "wp * g with recomputed checks")
            self.assertEqual(G.wp(), other)
            x = reps[1] * G.get_BT_reps_twisted()[2]
            y, word = G.reduce_in_amalgam(x, return_word=True, check=True)  # check: the word rebuilds x
            self.assertTrue(G.is_in_Gpn_order(y) and word)

    def test_bt_reps(self):
        for level in SARITH_LEVELS:
            p = level[0]
            data = sh.sarith_data(level)
            B, dq = q(level, data)
            rec, Gn, Gpn = gstore.Store([sh.STORE]).load_parts(*level)
            reps = [dq(v) for v in data["BT_reps"]]
            g = Gpn.gen(0).quaternion_rep
            y = next(y for y in (Gn.element_of_norm(l, use_magma=False) for l in (11, 13, 17, 19))
                     if not Gn._is_in_order(y * reps[1] * y**-1))
            outside = y * reps[1] * y**-1
            self.assertEqual(outside.reduced_norm(), 1)

            def put(new):
                return sh.mutated(level, lambda d: d.update(BT_reps=[encode_quaternion(r) for r in new]))

            def at(i, r):
                new = list(reps)
                new[i] = r
                return put(new)

            for name, d in (
                ("truncated", put(reps[:-1])),
                ("one too many", put(reps + [reps[1]])),
                ("duplicated", at(2, reps[1])),
                ("norm p^2", at(1, p * reps[1])),
                ("norm not 1", at(p, B(2))),
                ("first not 1", put([reps[1], reps[0]] + reps[2:])),
                ("first another unit of Gpn", at(0, g)),
                ("one not in Gn", at(1, outside)),
                ("one not in Gn (last)", at(p, outside)),
                ("same coset, adjacent", at(2, g * reps[1])),
                ("same coset, not adjacent", at(p, g * reps[1])),
                ("same coset as the first", at(p, g)),
            ):
                self.reject(level, d, "BT_reps", "BT " + name)
                if "checks" in d:
                    del d["checks"]
                    self.reject(level, d, "BT_reps", "BT " + name + " (no checks)")


@isolated
class TestSplittingAndChecks(Base):
    def test_splitting(self):
        for level in SARITH_LEVELS:
            p = level[0]
            data = sh.sarith_data(level)
            spl = data["padic_splitting"]

            def put(new, checks=True):
                def fn(d):
                    d["padic_splitting"] = new
                    if checks:
                        d["checks"]["padic_splitting"] = [new["I"], new["J"]]

                return sh.mutated(level, fn)

            for name, d, field in (
                ("digit below the precision", put(sh.shifted(spl, "I", 0, p**120)), "padic_splitting"),
                ("digit of J below the precision", put(sh.shifted(spl, "J", 2, p**199)), "padic_splitting"),
                ("precision over-claimed", put(dict(spl, prec=250)), "padic_splitting"),
                ("I and J swapped", put(dict(spl, I=spl["J"], J=spl["I"])), "padic_splitting"),
                ("J negated", put(sh.negated_J(spl)), "padic_splitting:"),
                ("other prime", put(dict(spl, p=11 if p != 11 else 13)), "padic_splitting.p"),
                ("missing J", sh.mutated(level, lambda d: d["padic_splitting"].pop("J")), "padic_splitting"),
                ("digit in padic_splitting only", put(sh.shifted(spl, "I", 1, p**150), checks=False), "padic_splitting"),
                ("digit beyond the precision", put(sh.shifted(spl, "I", 0, p**205), checks=False), "checks"),
            ):
                self.reject(level, d, field, "splitting: " + name)
            # a lower claim is legitimate if the checks say nothing else
            d = put(dict(spl, prec=150), checks=False)
            self.reject(level, d, "checks", "splitting: lower precision claimed, checks of 200 digits")
            del d["checks"]
            self.accept(level, d, "splitting: lower precision claimed, no checks")

    def test_consistent_conjugate_is_accepted_by_load_and_refused_by_verify(self):
        import os

        for level in SARITH_LEVELS:
            data = sh.sarith_data(level)
            new = sh.conjugated(data["padic_splitting"], [1, 0, 0, 2])
            from darmonpoints.groups.schema import encode_padic_matrix
            from sage.all import Qp, matrix

            R = Qp(level[0], 200)
            for k in "IJ":
                new[k] = encode_padic_matrix(matrix(R, 2, 2, [R(QQ(x)) for x in new[k]]))
            d = copy.deepcopy(data)
            d["padic_splitting"] = new
            del d["checks"]
            G = self.accept(level, d, "conjugate embedding without checks")
            with self.assertRaises(StoredGroupMismatch):
                S.check_stored_splitting(G._record, reference=data).raise_if_failed()

    def test_checks(self):
        for level in SARITH_LEVELS:
            data = sh.sarith_data(level)
            for key in ("wp", "BT_reps", "Up_reps"):

                def fn(d, key=key):
                    v = d["checks"][key]
                    target = v if key == "wp" else v[-1]
                    target[0] = str(QQ(target[0]) + 1)

                self.reject(level, sh.mutated(level, fn), "checks", "checks." + key)
            self.reject(level, sh.mutated(level, lambda d: d["checks"].pop("Up_reps")), "checks", "checks: key missing")
            self.reject(level, sh.mutated(level, lambda d: d["checks"].update(zz=1)), "checks", "checks: extra key")
            d = sh.mutated(level, lambda d: d.pop("checks"))
            self.accept(level, d, "no checks")

    def test_hecke_reps(self):
        level = (5, 6, 1)
        data = sh.sarith_data(level)
        B, dq = q(level, data)
        rec, Gn, Gpn = gstore.Store([sh.STORE]).load_parts(*level)
        g = Gn.gen(0).quaternion_rep
        reps = [dq(v) for v in data["hecke_reps"]["7"]["reps"]]

        def put(new, key="7"):
            def fn(d):
                d["hecke_reps"][key] = dict(d["hecke_reps"]["7"], reps=[encode_quaternion(r) for r in new])

            return sh.mutated(level, fn)

        z = Gn.element_of_norm(11, use_magma=False)
        for name, d in (
            ("wrong norm", put([z] + reps[1:])),
            ("missing rep", put(reps[:-1])),
            ("duplicate coset", put(reps[:-1] + [reps[0] * g])),
            ("duplicate coset, adjacent", put([reps[0], reps[0] * g] + reps[2:])),
            ("ramified l", put(reps, key="3")),
            ("not a number", put(reps, key="seven")),
            ("no reps", sh.mutated(level, lambda d: d["hecke_reps"]["7"].pop("reps"))),
            ("not a dictionary", sh.mutated(level, lambda d: d.update(hecke_reps=[1]))),
        ):
            self.reject(level, d, "hecke_reps", "hecke_reps: " + name)


@isolated
class TestLabelsAndGrouptype(Base):
    def group(self, level=(5, 6, 1)):
        require_store()
        return BigArithGroup.from_parts(*gstore.Store([sh.STORE]).load_parts(*level))

    def rejected(self, G, field):
        with self.assertRaises(StoredGroupMismatch) as cm:
            S.validate_sarithgroup(G)
        self.assertTrue(str(cm.exception).startswith(field + ":"), str(cm.exception))

    def test_order_discriminant_failures_name_the_order(self):
        for name in ("Gn", "Gpn"):
            G = self.group()
            getattr(G, name).order_discriminant = lambda: ZZ(6 * 5 * 7)
            self.rejected(G, name + "_O_basis")
            count("labels." + name)

    def test_splitting_and_bt_failures_of_the_parts_checks(self):
        for message, field in (
            ("the p-adic splitting does not send the order of Gpn into the Eichler order of level p^1", "padic_splitting"),
            ("The p-adic splitting is not a splitting of the quaternion algebra", "padic_splitting"),
            ("the order of Gpn is not contained in the order of Gn", "Gpn_O_basis"),
            ("the index of the order of Gpn in the order of Gn is 25, not 5", "Gpn_O_basis"),
            ("Two BT representatives are in the same coset", "BT_reps"),
        ):
            G = self.group()

            def fail(message=message):
                raise StoredGroupMismatch(message)

            G._check_parts = fail
            self.rejected(G, field)
            count("labels.parts")

    def test_a_group_without_a_grouptype_is_rejected(self):
        for name in ("Gn", "Gpn"):
            for with_record in (True, False):
                G = self.group()
                if not with_record:
                    G._record = None
                del getattr(G, name)._grouptype
                self.rejected(G, "grouptype")
                count("grouptype.missing")


@isolated
class TestOtherPrimeInThePath(Base):
    def test_3_10_1_as_5_10_1(self):
        # the Fuchsian files carry no p: 5_10_1 would need EO_10_5 as Gpn
        level = (3, 10, 1)
        self.reject(level, sh.sarith_data(level), "p: ", "3_10_1 at 5_10_1", load_level=(5, 10, 1))
        self.reject(level, sh.mutated(level, lambda d: d.update(p=5)), "files.Gpn", "3_10_1 at 5_10_1, p changed", load_level=(5, 10, 1))

        def fn(d):
            d.update(p=7)
            d["files"]["Gpn"] = "fuchsian/EO_10_7/PSL2.json.gz"

        self.reject(level, sh.mutated(level, fn), "Gpn_O_basis", "3_10_1 at 7_10_1, p and files changed",
                    load_level=(7, 10, 1), fuchsian={"fuchsian/EO_10_7/PSL2.json.gz": "fuchsian/EO_10_7/PSL2.json.gz"})

        order7 = sh.read("fuchsian/EO_10_7/PSL2.json.gz")["O_basis"]

        def fn1(d):
            fn(d)
            d["Gpn_O_basis"] = order7

        self.reject(level, sh.mutated(level, fn1), "padic_splitting.p", "3_10_1 at 7_10_1, p, files and order changed",
                    load_level=(7, 10, 1), fuchsian={"fuchsian/EO_10_7/PSL2.json.gz": "fuchsian/EO_10_7/PSL2.json.gz"})

        def fn2(d):
            fn1(d)
            d["padic_splitting"]["p"] = 7

        self.reject(level, sh.mutated(level, fn2), "padic_splitting", "3_10_1 at 7_10_1, every p changed",
                    load_level=(7, 10, 1), fuchsian={"fuchsian/EO_10_7/PSL2.json.gz": "fuchsian/EO_10_7/PSL2.json.gz"})
        # a level-3 file in the place of the level-5 one
        self.reject(level, sh.mutated(level, lambda d: (d.update(p=5), d["files"].update(Gpn="fuchsian/EO_10_5/PSL2.json.gz"))),
                    "level", "3_10_1 at 5_10_1, level 3 file as EO_10_5", load_level=(5, 10, 1),
                    fuchsian={"fuchsian/EO_10_5/PSL2.json.gz": "fuchsian/EO_10_3/PSL2.json.gz"})


if __name__ == "__main__":
    unittest.main()
