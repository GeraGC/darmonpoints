"""Run a tier of the golden corpus (nightly / manual).  Every item runs in its own watchdog subprocess with the item's
timeout (T1/T2): a job that exceeds it FAILS, it does not hang the run.  Writes <out>/t<k>_results.json.

    DARMONPOINTS_FORBID_MAGMA=1 DARMONPOINTS_NUM_THREADS=8 GOLDEN_LC_TREE=... \\
    sage -python -m darmonpoints.tests.golden.run_golden --tier T1 [--items T1-01 T1-11] [--out DIR]

Datasets: DVK_READ_FROM defaults to ~/DarmonVonk/datasets; an item that needs data and does not find it fails
(forbid_skips), it is never skipped silently.  Exit code 1 if any item is not pass (needs_magma, data_missing, timeout, error all fail).
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("DARMONPOINTS_FORBID_MAGMA", "1")
os.environ.setdefault("DVK_READ_FROM", str(Path.home() / "DarmonVonk/datasets"))

from darmonpoints.tests.golden import harness, switch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True, choices=["T0", "T1", "T2"])
    ap.add_argument("--items", nargs="*")
    ap.add_argument("--out", default=".")
    ap.add_argument("--timeout-scale", type=float, default=1.0)
    a = ap.parse_args()
    corpus = harness.load_corpus(a.tier)
    group_class = switch.requested()  # a bad GOLDEN_GROUP_CLASS fails here, before any item
    todo = [i for i in corpus if not a.items or i["id"] in a.items]
    meta = {"host": socket.gethostname(), "start": time.strftime("%Y-%m-%d %H:%M:%S"),
            "forbid_magma": os.environ.get("DARMONPOINTS_FORBID_MAGMA"),
            "group_class": group_class,
            "dp_commit": os.environ.get("GOLDEN_COMMIT") or subprocess.run(["git", "-C", str(harness.HERE), "rev-parse", "--short", "HEAD"], capture_output=True,
                                        text=True).stdout.strip()}
    results = []
    for item in todo:
        if item["kind"] == "listed":
            r = {"id": item["id"], "status": "listed", "detail": item.get("cost")}
        else:
            r = harness.run_item_watchdog(item, item.get("timeout_s", 1800) * a.timeout_scale)
        print(f"{r['id']:10s} {r['status']:12s} {r['seconds'] if 'seconds' in r else '-':>8} s  "
              f"{str(r.get('detail', ''))[:100]!r}", flush=True)
        results.append(r)
    meta["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out = Path(a.out) / f"{a.tier.lower()}_results.json"
    out.write_text(json.dumps({"meta": meta, "results": results}, indent=1, default=str))
    # needs_magma and data_missing are failures: after Stage 1 everything is Magma-free, and a missing dataset must
    # never leave the gate green (an item may be whitelisted explicitly with "allow_status": [...] in the corpus)
    allow = {i["id"]: set(i.get("allow_status", [])) for i in corpus}
    bad = [r for r in results if r["status"] not in ("pass", "listed") and r["status"] not in allow.get(r["id"], ())]
    print("failures:", [r["id"] for r in bad])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
