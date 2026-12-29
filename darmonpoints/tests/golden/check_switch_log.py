"""Provenance check of a switched golden T1 run (WP 2d, C7): ``python check_switch_log.py LOGDIR``.

Every item that uses a group (T1-11, 12, 13, 16, 17, 18, SYN-E-01) has at least one group record, and every class of
``G`` / ``Gn`` / ``Gpn`` in it is from ``darmonpoints.groups`` or ``darmonpoints.sgroups``; the other items have none.
T1-15 is one of the others: ``darmon_point(..., cohomological=False)`` works with modular symbols and builds no
arithmetic group (the factory is not called and no old constructor is reached, or the guard would fail the item).
Every item has a log (with the ``installed`` record) without ``leak`` or ``gap`` events.  Missing adapter members that
were looked up (``missing``) are printed, not judged.  Exit status 1 otherwise.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WITH_GROUP = ("T1-11", "T1-12", "T1-13", "T1-16", "T1-17", "T1-18", "SYN-E-01")
NEW_PACKAGES = ("darmonpoints.groups.", "darmonpoints.sgroups.")


def all_items():
    return [i["id"] for i in json.loads((HERE / "corpus_t1.json").read_text()) if i["kind"] != "listed"]


def check(logdir, items=None):
    """(problems, {item: group records}, {missing member lines})."""
    bad, groups, missing = [], {}, set()
    for item in items or all_items():
        path = Path(logdir) / ("%s.switch.jsonl" % item)
        if not path.exists():
            bad.append("%s: no switch log" % item)
            continue
        records = [json.loads(x) for x in path.read_text().splitlines()]
        if not records or records[0].get("event") != "installed":
            bad.append("%s: the switch was not installed" % item)
        for r in records:
            if r.get("event") in ("leak", "gap"):
                bad.append("%s: %s %s" % (item, r["event"], r.get("class") or r.get("message")))
            elif r.get("event") == "missing":
                missing.add("%s: %s.%s" % (item, r["class"], r["member"]))
        groups[item] = [r for r in records if r.get("event") == "group"]
        if item not in WITH_GROUP:
            if groups[item]:
                bad.append("%s: %d group records, none expected" % (item, len(groups[item])))
            continue
        if not groups[item]:
            bad.append("%s: no group record" % item)
        for r in groups[item]:
            for key in ("G", "Gn", "Gpn"):
                if not str(r.get(key)).startswith(NEW_PACKAGES):
                    bad.append("%s: %s is %s, not a new class" % (item, key, r.get(key)))
    return bad, groups, missing


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("logdir")
    ap.add_argument("--items", nargs="*")
    a = ap.parse_args(argv)
    bad, groups, missing = check(a.logdir, a.items)
    for item, rs in groups.items():
        for r in sorted({(r["how"], r["p"], r["D"], r["N"], r["G"], r["Gn"], r["Gpn"]) for r in rs}):
            print("group %s: %s (%s, %s, %s) G=%s Gn=%s Gpn=%s" % ((item,) + r))
    for line in sorted(missing):
        print("missing member looked up:", line)
    for line in bad:
        print("BAD", line)
    print("items %d, problems %d" % (len(a.items or all_items()), len(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
