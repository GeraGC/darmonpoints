"""Run GP code with the bundled Q-Quadratic in a child process that is killed (whole process group) when it does not
return: for the tests of the defects of ``darmonpoints/qquadratic/VENDORED.md`` (some of them do not terminate).
``QQ_TEST_LIB`` replaces the shared library (used to show that a test fails on the unpatched upstream build)."""
import os
import signal
import subprocess
import functools
import tempfile

from darmonpoints import qquadratic

MEMORY = "512M"  # parisizemax: an unbounded loop that allocates ends as a stack overflow, quickly, instead of eating RAM


@functools.lru_cache(maxsize=None)
def paths():
    """``qquadratic.paths()``, computed once; call it from the main thread first (cypari2's ``pari.version()`` segfaults
    in a worker thread, so ``brute.check`` calls it before it starts its pool)."""
    return qquadratic.paths()


def run(code, timeout=20, library=None):
    """``(status, output)``; ``status`` is ``"ok"`` (gp returned) or ``"hang"`` (killed after ``timeout`` seconds)."""
    p = paths()
    library = library or os.environ.get("QQ_TEST_LIB") or p.library
    env = dict(os.environ, **{qquadratic.ENV_LIBRARY: library})
    with tempfile.NamedTemporaryFile("w", suffix=".gp", delete=False) as f:
        f.write('default(parisizemax, "%s");\n\\r %s\n%s\nquit\n' % (MEMORY, p.gp, code))
        name = f.name
    proc = subprocess.Popen([qquadratic.gp_executable(), "-q", "-f", "-s", "10M", name], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=timeout)
        status = "ok"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        status = "hang"
    finally:
        os.unlink(name)
    return status, out


def result(code, timeout=20, library=None):
    """The text printed after the marker ``RESULT``, or ``"hang"`` / ``"gp error: ..."``."""
    status, out = run(code, timeout, library)
    if status == "hang":
        return "hang"
    for line in out.splitlines():
        if line.startswith("RESULT"):
            return line[7:].strip()
    return "gp error: " + out.strip()[-300:]
