"""Helper of the WP 2a4 tests of ``short_vectors``: the OLD ``kleinian._short_vectors`` is run in a child process
(PARI can crash on a degenerate form: a signal must not take the test process down)."""
import json
import os
import subprocess
import sys

import darmonpoints

# the tree under test (the old function must be the one of this checkout, not of an editable install)
TREE = os.path.dirname(os.path.dirname(os.path.abspath(darmonpoints.__file__)))

CODE = r"""
import json, sys
import sage.all
import gmpy2
from gmpy2 import mpfr
gmpy2.get_context().precision = int(sys.argv[4])
from darmonpoints import kleinian as K
print("FILE" + K.__file__)
G = [[mpfr(x) for x in row] for row in json.loads(sys.argv[1])]
res = K._short_vectors(G, mpfr(sys.argv[2]), int(sys.argv[3]))
print("RESULT" + json.dumps([[int(c) for c in v] for v in res]))
"""


def _child(args, timeout):
    """Run ``CODE`` with the import path of this process (no ``-I``: it would drop PYTHONPATH and with it the tree)."""
    env = dict(os.environ)
    env.pop("PYTHONSTARTUP", None)
    paths = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(paths if TREE in paths else paths + [TREE])
    return subprocess.run([sys.executable, "-c", CODE] + args, capture_output=True, text=True, env=env, timeout=timeout)


def _line(out, tag):
    return [l for l in out.stdout.splitlines() if l.startswith(tag)][-1][len(tag):]


def old_module_file(timeout=300):
    """The file of the ``kleinian`` module that the child of :func:`old_short_vectors` imports."""
    out = _child(["[]", "1", "1", "53"], timeout)
    return _line(out, "FILE")


def old_short_vectors(G, bound, maxcount, bits=100, timeout=300):
    """('ok', vectors) | ('signal', n) | ('exit', code) for the old ``kleinian._short_vectors`` in a child process.
    ``G`` has entries that ``str`` turns into numbers (mpfr, int or str)."""
    out = _child([json.dumps([[str(x) for x in row] for row in G]), str(bound), str(maxcount), str(bits)], timeout)
    if out.returncode < 0:
        return ("signal", -out.returncode)
    if out.returncode != 0:
        return ("exit", out.returncode)
    return ("ok", json.loads(_line(out, "RESULT")))
