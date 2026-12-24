"""Helper of the WP 2a4 tests of ``short_vectors``: the OLD ``kleinian._short_vectors`` is run in a child process
(PARI can crash on a degenerate form: a signal must not take the test process down)."""
import json
import os
import subprocess
import sys

CODE = r"""
import json, sys
import sage.all
import gmpy2
from gmpy2 import mpfr
gmpy2.get_context().precision = int(sys.argv[4])
from darmonpoints import kleinian as K
G = [[mpfr(x) for x in row] for row in json.loads(sys.argv[1])]
res = K._short_vectors(G, mpfr(sys.argv[2]), int(sys.argv[3]))
print("RESULT" + json.dumps([[int(c) for c in v] for v in res]))
"""


def old_short_vectors(G, bound, maxcount, bits=100, timeout=300):
    """('ok', vectors) | ('signal', n) | ('exit', code) for the old ``kleinian._short_vectors`` in a child process.
    ``G`` has entries that ``str`` turns into numbers (mpfr, int or str)."""
    args = [sys.executable, "-I", "-c", CODE, json.dumps([[str(x) for x in row] for row in G]), str(bound), str(maxcount), str(bits)]
    env = dict(os.environ)
    env.pop("PYTHONSTARTUP", None)
    out = subprocess.run(args, capture_output=True, text=True, env=env, timeout=timeout)
    if out.returncode < 0:
        return ("signal", -out.returncode)
    if out.returncode != 0:
        return ("exit", out.returncode)
    line = [l for l in out.stdout.splitlines() if l.startswith("RESULT")][-1]
    return ("ok", json.loads(line[len("RESULT"):]))
