"""Digit-exact comparison of two value dumps of golden T1 (WP 2d; written by stage2/gate/dump_hook).

    python compare_switch.py DIR1 DIR2 [--allow-store-negation] [--items T1-11 ...]

Every entry of every item must be equal (``seconds`` is ignored); a missing item or entry fails.  With
``--allow-store-negation`` (the OLD / OFF pair only: v1 against v2 stored Hecke representatives) the J of exactly the
points of T1-12 marked ``replaces`` in refs/dp/expected_classes.json must be the negative of the first side's J, and all
of them must be present.  Prints the number of values compared.  Exit status: 0 equal; 1 some value differs; 3 no
value differs but something is missing (a dump, an entry, a negated point: a gap, e.g. a failing item).
"""
import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
DUMPED = {"T1-11": "dp_points", "T1-12": "dp_points", "T1-13": "dp_points", "T1-17": "dp_points",
          "T1-15": "darmon_point", "T1-18": "darmon_point", "T1-16": "darmon_vonk_point",
          "SYN-E-01": "periods_cell_E"}


def corpus_items():
    """{id: kind} of the T1 items that run."""
    return {i["id"]: i["kind"] for i in json.loads((HERE / "corpus_t1.json").read_text()) if i["kind"] != "listed"}


def negated_keys():
    """The points that differ by -1 between the v1 and the v2 stored Hecke representatives (re-frozen, 'replaces')."""
    d = json.loads((HERE / "refs/dp/expected_classes.json").read_text())
    return {k for k, v in d.items() if "replaces" in v}


def read_dump(path):
    lines = [json.loads(x) for x in Path(path).read_text().splitlines()]
    if not lines or lines[0].get("kind") != "start":
        raise ValueError("%s: no start record" % path)
    return lines[1:]


def strip_seconds(x):
    if isinstance(x, dict):
        return {k: strip_seconds(v) for k, v in x.items() if k != "seconds"}
    if isinstance(x, list):
        return [strip_seconds(v) for v in x]
    return x


def valuation(a, p):
    if a == 0:
        return float("inf")
    v, n, d = 0, a.numerator, a.denominator
    while n % p == 0:
        n //= p
        v += 1
    while d % p == 0:
        d //= p
        v -= 1
    return v


def lift_value(s):
    """The rational of a ``lift`` string of ``cases.padic_json``. An inexact zero of negative precision has no rational
    lift: it is written ``O(p^n)`` (with ``n`` its ``prec``)."""
    return Fraction(0) if s.startswith("O(") else Fraction(s)


def is_negation(a, b):
    """The padic_json ``b`` is exactly -``a``: same field, valuation and precisions, coordinates opposite modulo the
    precision of each."""
    if any(a[k] != b[k] for k in ("p", "modulus", "valuation", "precision_absolute")) or len(a["coords"]) != len(b["coords"]):
        return False
    for x, y in zip(a["coords"], b["coords"]):
        if x["prec"] != y["prec"]:
            return False
        s = lift_value(x["lift"]) + lift_value(y["lift"])
        if x["prec"] == "+Infinity":
            if s != 0:
                return False
        elif valuation(s, a["p"]) < int(x["prec"]):
            return False
    return True


class Comparison:
    def __init__(self, negated=()):
        self.negated, self.seen = set(negated), set()
        self.bad, self.gaps, self.values, self.points = [], [], 0, 0

    @property
    def status(self):
        return 1 if self.bad else 3 if self.gaps else 0

    def walk(self, a, b, where):
        if type(a) is not type(b):
            self.bad.append("%s: %s != %s" % (where, str(a)[:100], str(b)[:100]))
        elif isinstance(a, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a or k not in b:
                    self.bad.append("%s.%s: only on one side" % (where, k))
                else:
                    self.walk(a[k], b[k], "%s.%s" % (where, k))
        elif isinstance(a, list):
            if len(a) != len(b):
                self.bad.append("%s: lengths %d != %d" % (where, len(a), len(b)))
            for i, (x, y) in enumerate(zip(a, b)):
                self.walk(x, y, "%s[%d]" % (where, i))
        else:
            self.values += 1
            if a != b:
                self.bad.append("%s: %s != %s" % (where, str(a)[:100], str(b)[:100]))

    def dp_points(self, params, a, b, where):
        """The result of cases.dp_points: {sign: {disc: {emb: entry}}}."""
        tag = None
        if list(params.get("group", [])) == [5, 6, 1] and params.get("curve") == "30a1":
            tag = "561_p%s" % params.get("prec")
        a, b = json.loads(json.dumps(a)), json.loads(json.dumps(b))
        for s, bydisc in a.items():
            for d, byemb in bydisc.items():
                for i, ea in byemb.items():
                    eb = b.get(s, {}).get(d, {}).get(i)
                    if eb is None:
                        continue  # reported by walk
                    self.points += 1
                    key = "%s|30a1|s%s|d%s|e%s" % (tag, s, d, i)
                    if key in self.negated:
                        self.seen.add(key)
                        if not is_negation(ea["J"], eb["J"]):
                            self.bad.append("%s %s: J is not the negative of the first side's J" % (where, key))
                        ea.pop("J")
                        eb.pop("J")
        self.walk(a, b, where)


def compare_item(cmp, item, kind, a, b):
    if len(a) != len(b):
        cmp.gaps.append("%s: %d entries != %d" % (item, len(a), len(b)))
    for side, entries in (("first", a), ("second", b)):
        if kind == "check" and not any(e["name"].startswith("check:") for e in entries):
            cmp.gaps.append("%s: no check entry on the %s side" % (item, side))
        if item in DUMPED and not any(e["name"] == DUMPED[item] for e in entries):
            cmp.gaps.append("%s: no %s entry on the %s side" % (item, DUMPED[item], side))
    for n, (x, y) in enumerate(zip(a, b)):
        where = "%s[%d %s]" % (item, n, x["name"])
        if x["name"] != y["name"]:
            cmp.bad.append("%s: other entry %s" % (where, y["name"]))
            continue
        cmp.walk(strip_seconds(x["params"]), strip_seconds(y["params"]), where + ".params")
        if x["name"] == "dp_points":
            cmp.dp_points(x["params"], strip_seconds(x["value"]), strip_seconds(y["value"]), where)
        else:
            cmp.walk(strip_seconds(x["value"]), strip_seconds(y["value"]), where)


def compare(dir1, dir2, items=None, allow_store_negation=False):
    """The :class:`Comparison` of two dump directories over ``items`` (default: all T1 items)."""
    kinds = corpus_items()
    items = list(items or kinds)
    cmp = Comparison(negated_keys() if allow_store_negation else ())
    for item in items:
        paths = [Path(d) / ("%s.dump.jsonl" % item) for d in (dir1, dir2)]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            cmp.gaps.append("%s: missing dump %s" % (item, ", ".join(missing)))
            continue
        compare_item(cmp, item, kinds[item], read_dump(paths[0]), read_dump(paths[1]))
    if allow_store_negation and "T1-12" in items and cmp.seen != cmp.negated:
        cmp.gaps.append("T1-12: %d of the %d negated points were not compared" % (
            len(cmp.negated - cmp.seen), len(cmp.negated)))
    return cmp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir1")
    ap.add_argument("dir2")
    ap.add_argument("--items", nargs="*")
    ap.add_argument("--allow-store-negation", action="store_true")
    a = ap.parse_args(argv)
    cmp = compare(a.dir1, a.dir2, a.items, a.allow_store_negation)
    for line in cmp.bad[:200]:
        print("DIFF", line)
    for line in cmp.gaps[:200]:
        print("MISSING", line)
    print("items %d, values compared %d, Darmon points %d (%d as negatives), differences %d, missing %d" % (
        len(a.items or corpus_items()), cmp.values, cmp.points, len(cmp.seen), len(cmp.bad), len(cmp.gaps)))
    return cmp.status


if __name__ == "__main__":
    sys.exit(main())
