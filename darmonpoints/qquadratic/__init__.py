r"""
Loader of the bundled Q-Quadratic (James Rickards; see ``VENDORED.md``) and of ``embedding_labels.gp``.

Q-Quadratic is a C library with a GP interface: the functions (``qa_embed``, ``qa_orbitreps``, ...) are made available
to a GP interpreter with ``install()``. :func:`paths` returns the files and exports the location of the library to the
environment, so that a ``gp`` process started afterwards can read ``paths().gp``; :func:`install_into_gp` loads it into
a running external session and :func:`install_into_pari` into cypari2.

Setting ``DARMONPOINTS_QQUADRATIC_PATH`` to a ``qquadratic.gp`` file (or to the directory containing it) replaces the
bundled copy, for instance by a development version of Q-Quadratic. That file must take the library from
``qquad_library`` when it is already set (as the bundled one does), or name it by an absolute path: an unpatched
upstream ``qquadratic.gp``, which loads ``./libqquadratic-...so`` relative to the working directory, is refused.

An external ``gp`` must be the one of this Sage environment (:func:`gp_executable`), not the first on ``PATH``.

EXAMPLES::

    sage: from darmonpoints import qquadratic
    sage: qquadratic.install_into_pari()  # random (prints the Q-Quadratic banner)
    sage: from sage.libs.pari import pari
    sage: pari('qa_numemb(qa_init_primes([2, 3]), qa_maximalorder(qa_init_primes([2, 3])), 5)')[0]
    4
"""
import importlib.machinery
import os
import re
import sys
from collections import namedtuple

ENV_OVERRIDE = "DARMONPOINTS_QQUADRATIC_PATH"
ENV_LIBRARY = "DARMONPOINTS_QQUADRATIC_LIB"
ENV_PARI = "DARMONPOINTS_QQUADRATIC_PARI"

#: ``gp``: the file to read; ``library``: the shared library it loads (``None`` if an override file loads its own);
#: ``embedding_labels``: ``embedding_labels.gp`` (read after ``gp``).
QQuadraticPaths = namedtuple("QQuadraticPaths", ["gp", "library", "embedding_labels"])


def _here():
    return os.path.dirname(os.path.abspath(__file__))


def _bundled_library(directory):
    r"""
    The library built by ``setup.py`` in ``directory``; ``ImportError`` if it was not built.

    TESTS::

        sage: from darmonpoints.qquadratic import _bundled_library
        sage: _bundled_library(tmp_dir())
        Traceback (most recent call last):
        ...
        ImportError: darmonpoints: the Q-Quadratic library is not built in ...
    """
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        path = os.path.join(directory, "_libqquadratic" + suffix)
        if os.path.isfile(path):
            return path
    raise ImportError("darmonpoints: the Q-Quadratic library is not built in %s (install the package, or run "
                      "'python setup.py build_ext --inplace')" % directory)


def _pari_version():
    from sage.libs.pari import pari

    return tuple(int(a) for a in pari.version())[:3]


def gp_executable():
    r"""
    The ``gp`` of the active Sage environment, i.e. of the PARI that cypari2 and the bundled library use (which may
    differ from the first ``gp`` on ``PATH``). ``FileNotFoundError`` if the environment has none.

    EXAMPLES::

        sage: import os
        sage: from darmonpoints.qquadratic import gp_executable
        sage: os.access(gp_executable(), os.X_OK)
        True
    """
    from sage.env import SAGE_LOCAL

    candidates = [os.path.join(prefix, "bin", "gp") for prefix in (sys.prefix, SAGE_LOCAL)]
    for path in candidates:
        if os.access(path, os.X_OK):
            return path
    raise FileNotFoundError("darmonpoints: no gp in the Sage environment (looked for %s)" % ", ".join(candidates))


def paths():
    r"""
    The files of Q-Quadratic to use, and export the location of its library to the environment (inherited by ``gp``
    processes started later).

    EXAMPLES::

        sage: import os
        sage: from darmonpoints import qquadratic
        sage: p = qquadratic.paths()
        sage: os.path.isfile(p.gp) and os.path.isfile(p.library) and os.path.isfile(p.embedding_labels)
        True
        sage: os.environ["DARMONPOINTS_QQUADRATIC_LIB"] == p.library
        True
    """
    version = _pari_version()
    override = os.environ.get(ENV_OVERRIDE)
    if override:
        gp = os.path.abspath(override)
        if os.path.isdir(gp):
            gp = os.path.join(gp, "qquadratic.gp")
        if not os.path.isfile(gp):
            raise FileNotFoundError("%s=%r: no file %s" % (ENV_OVERRIDE, override, gp))
        with open(gp, errors="replace") as f:
            if re.search(r'^\s*qquad_library\s*=\s*strprintf\("\./', f.read(), re.M):
                raise ValueError("%s=%r: %s loads the library relative to the working directory (unpatched upstream); "
                                 "replace that line by the statements of the bundled qquadratic.gp (VENDORED.md)"
                                 % (ENV_OVERRIDE, override, gp))
        library = os.path.join(os.path.dirname(gp), "libqquadratic-%d-%d-%d.so" % version)
        if not os.path.isfile(library):
            library = None
    else:
        gp = os.path.join(_here(), "vendor", "qquadratic.gp")
        library = _bundled_library(_here())
    if library is None:
        os.environ.pop(ENV_LIBRARY, None)
    else:
        os.environ[ENV_LIBRARY] = library
    os.environ[ENV_PARI] = "%d.%d.%d" % version
    return QQuadraticPaths(gp, library, os.path.join(_here(), "embedding_labels.gp"))


def gp_string(s):
    r"""
    ``s`` as a GP string literal.

    EXAMPLES::

        sage: from darmonpoints.qquadratic import gp_string
        sage: print(gp_string('a "b"'))
        "a \"b\""
    """
    return '"%s"' % s.replace("\\", "\\\\").replace('"', '\\"')


def gp_error(output):
    r"""
    Whether GP's printed ``output`` reports an error. A warning does not hide an error printed with it.

    TESTS::

        sage: from darmonpoints.qquadratic import gp_error
        sage: gp_error("  ***   Warning: increasing stack size to 16000000.")
        False
        sage: gp_error("  *** install: Warning: [install] updating 'addoo' prototype; module not reloaded.")
        False
        sage: gp_error("  ***   Warning: new maximum stack size.\n  ***   at top-level: f()\n  ***   not a function")
        True
    """
    return any("***   " in line and "Warning" not in line for line in output.splitlines())


def install_into_gp(gp, embedding_labels=False):
    r"""
    Load Q-Quadratic (and ``embedding_labels.gp``) into the external GP session ``gp`` (an object with an ``eval``
    method returning the printed output, such as Sage's ``Gp``). Raise ``RuntimeError`` if GP reports an error.

    The session must be of the PARI version of this environment. The session may have been started before this call:
    the library path is set in it explicitly.

    TESTS::

        sage: from darmonpoints import qquadratic
        sage: class Broken:
        ....:     def eval(self, s):
        ....:         return "  ***   no"
        sage: qquadratic.install_into_gp(Broken())
        Traceback (most recent call last):
        ...
        RuntimeError: GP error while loading Q-Quadratic: ...
    """
    p = paths()
    commands = []
    if p.library is not None:
        commands.append("qquad_library = %s;" % gp_string(p.library))
        version = _pari_version()
        commands.append('if(version()[1..3] != %s, error("Q-Quadratic was built for PARI %d.%d.%d"));'
                        % ((list(version),) + version))
    commands.append("\\r %s" % p.gp)
    if embedding_labels:
        commands.append("\\r %s" % p.embedding_labels)
    for command in commands:
        out = str(gp.eval(command))
        if gp_error(out):
            raise RuntimeError("GP error while loading Q-Quadratic: %s: %s" % (command, out[:500]))


def install_into_pari(embedding_labels=False):
    r"""
    Load Q-Quadratic (and ``embedding_labels.gp``) into the PARI of this process (cypari2).

    EXAMPLES::

        sage: from darmonpoints import qquadratic
        sage: qquadratic.install_into_pari(embedding_labels=True)  # random (prints the banner)
        sage: from sage.libs.pari import pari
        sage: pari('el_classpos')
        (q,F)->bqf_isequiv(q/content(q),F)
    """
    from sage.libs.pari import pari

    p = paths()
    if p.library is not None:
        pari("qquad_library = %s" % gp_string(p.library))
    pari.read(p.gp)
    if embedding_labels:
        pari.read(p.embedding_labels)
