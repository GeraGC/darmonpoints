"""Execution of golden-corpus items (in process for T0, in a watchdog subprocess for T1/T2).

Item kinds (field ``kind`` of an entry of corpus_t*.json):
  unittest  {"lc_modules": ["tests.test_util"], "lc_tests": [optional node ids]}   level-computations unit tests
  doctest   {"module": "darmonpoints.util", "line": 2901, "long": false}            the docstring containing that line
            (or "name": the full docstring name, for cached/decorated methods whose finder lineno is None)
  check     {"func": "darmonpoints.tests.golden.checks:name", "params": {...}}     a python function that raises on failure
Status: pass | fail | needs_magma | data_missing | timeout | error. Everything but pass fails the gate (run_golden).
"""
from __future__ import annotations

import doctest
import importlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
LC_TREE = Path(os.environ.get("GOLDEN_LC_TREE", Path.home() / "DarmonVonk/level-computations-dev"))


def load_corpus(tier):
    return json.loads((HERE / f"corpus_{tier.lower()}.json").read_text())


def _is_magma(msg):
    """A failure caused by the Magma gate (the exception, not any traceback that happens to mention the variable)."""
    return "MagmaForbiddenError" in msg or "Magma is needed here" in msg


def run_unittest(item):
    if str(LC_TREE) not in sys.path:
        sys.path.insert(0, str(LC_TREE))
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for node in (item.get("lc_tests") or item.get("lc_modules") or []) + item.get("dp_modules", []):
        suite.addTests(loader.loadTestsFromName(node))
    with open(os.devnull, "w") as devnull:
        res = unittest.TextTestRunner(stream=devnull, verbosity=0).run(suite)
    msg = "".join(str(t) + "\n" + tb for t, tb in res.failures + res.errors)
    out = {"tests": res.testsRun, "skipped": len(res.skipped), "failures": len(res.failures) + len(res.errors)}
    if item.get("forbid_skips") and res.skipped:
        out["skip_reasons"] = sorted({r for _, r in res.skipped})
        return ("data_missing" if item.get("data_gap") else "fail"), dict(out, detail="skipped tests (datasets missing?) count as failures: %s" % out["skip_reasons"])
    if res.failures or res.errors:
        return ("needs_magma" if _is_magma(msg) else "fail"), dict(out, detail=msg[-1500:])
    return "pass", out


def run_doctest(item):
    if "targets" in item:
        outs = [_run_doctest1({k: v for k, v in dict(item, **t).items() if k != "targets"}) for t in item["targets"]]
        bad = [o for o in outs if o[0] != "pass"]
        return (bad[0][0] if bad else "pass"), {"targets": [o[1] for o in outs]}
    return _run_doctest1(item)


def _run_doctest1(item):
    import sage.all  # noqa: F401
    from sage.doctest.parsing import SageDocTestParser, SageOutputChecker
    mod = importlib.import_module(item["module"])
    if item.get("long") is None:
        item = dict(item, long=False)
    finder = doctest.DocTestFinder(parser=SageDocTestParser(set(["sage"]), bool(item.get("long"))))
    tests = [t for t in finder.find(mod, mod.__name__, globs={}) if t.examples]
    line = item.get("line")
    if item.get("name"):         # explicit docstring name (decorated / cached methods have no line number in the finder)
        cand = [t for t in tests if t.name == item["name"]]
        if not cand:
            return "error", {"detail": "no docstring named %s" % item["name"]}
        t = cand[0]
    else:
        cand = [t for t in tests if t.lineno is not None and t.lineno + 1 <= line]
        if not cand:
            return "error", {"detail": "no docstring found at line %s" % line}
        t = max(cand, key=lambda t: t.lineno)
    t.globs = dict(sage.all.__dict__)
    buf = []
    runner = doctest.DocTestRunner(checker=SageOutputChecker(), optionflags=doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS,
                                   verbose=False)
    runner.run(t, out=buf.append)
    msg = "".join(buf)
    out = {"docstring": t.name, "examples": len(t.examples), "failures": runner.failures}
    if runner.failures:
        return ("needs_magma" if _is_magma(msg) else "fail"), dict(out, detail=msg[-1500:])
    return "pass", out


def run_check(item):
    calls = item.get("checks") or [{"func": item["func"], "params": item.get("params", {})}]
    infos = []
    for c in calls:
        mod, fn = c["func"].split(":")
        f = getattr(importlib.import_module(mod), fn)
        try:
            info = f(**c.get("params", {}))
        except Exception as e:
            msg = traceback.format_exc()
            return ("needs_magma" if _is_magma(msg) else "fail"), {"detail": msg[-1800:], "exc": type(e).__name__}
        infos.append(info if isinstance(info, dict) else {})
    return "pass", ({"results": infos} if len(infos) > 1 else infos[0])


def run_item_inprocess(item):
    from darmonpoints.tests.golden import switch

    switch.install_from_env(item["id"])  # GOLDEN_GROUP_CLASS=new: old callers on the new group classes (WP 2d)
    t0 = time.time()
    try:
        status, info = {"unittest": run_unittest, "doctest": run_doctest, "check": run_check}[item["kind"]](item)
    except Exception:
        status, info = "error", {"detail": traceback.format_exc()[-1800:]}
    return {"id": item["id"], "status": status, "seconds": round(time.time() - t0, 1), **info}


def run_item_watchdog(item, timeout):
    """Run one item in a fresh interpreter with a hard timeout (T1/T2: a hung job fails, it does not hang the run)."""
    t0 = time.time()
    cmd = [sys.executable, "-m", "darmonpoints.tests.golden.harness", "--one", json.dumps(item)]
    # own session: on timeout the whole process group (gp, multiprocessing workers, ...) is killed, not only the child
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        return {"id": item["id"], "status": "timeout", "seconds": round(time.time() - t0, 1),
                "detail": "exceeded %s s" % timeout}
    p = subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("GOLDEN_RESULT "):
            r = json.loads(line[len("GOLDEN_RESULT "):])
            r["seconds"] = round(time.time() - t0, 1)
            return r
    return {"id": item["id"], "status": "error", "seconds": round(time.time() - t0, 1),
            "detail": (p.stderr or p.stdout)[-1800:], "exit": p.returncode}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        r = run_item_inprocess(json.loads(sys.argv[2]))
        print("GOLDEN_RESULT " + json.dumps(r, default=str))
