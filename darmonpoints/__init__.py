r"""
darmonpoints: compute non-archimedean Darmon points.

The compiled extensions are required: importing the package from a tree where
some Cython module has not been built raises an ``ImportError``.

EXAMPLES::

    sage: import darmonpoints
    sage: darmonpoints._missing_extensions(darmonpoints.__path__[0])
    []
"""


def _missing_extensions(root):
    r"""
    The Cython sources under ``root`` that have no compiled extension next to
    them, as a sorted list of paths relative to ``root``. A ``.py`` file or a
    directory with the same name does not count as a compiled extension.

    EXAMPLES::

        sage: from darmonpoints import _missing_extensions
        sage: d = tmp_dir()
        sage: open(os.path.join(d, 'foo.pyx'), 'w').close()
        sage: open(os.path.join(d, 'foo.py'), 'w').close()
        sage: _missing_extensions(d)
        ['foo.pyx']
    """
    import os
    from importlib.machinery import EXTENSION_SUFFIXES, PathFinder

    missing = []
    for dirpath, _, files in os.walk(root):
        for f in files:
            if not f.endswith(".pyx"):
                continue
            # What "import" would load: it must be a compiled module
            spec = PathFinder.find_spec(f[:-4], [dirpath])
            origin = (spec and spec.origin) or ""
            if not origin.endswith(tuple(EXTENSION_SUFFIXES)):
                missing.append(os.path.relpath(os.path.join(dirpath, f), root))
    return sorted(missing)


_missing = _missing_extensions(__path__[0])
if _missing:
    raise ImportError(
        "darmonpoints: compiled extensions missing for %s (in %s). Build them "
        "with 'pip install .' or 'python setup.py build_ext --inplace', using "
        "the version of Cython that built SageMath."
        % (", ".join(_missing), __path__[0])
    )
del _missing

# Add the import for which you want to give a direct access
from sage.all_cmdline import *

from .cohomology_arithmetic import (
    ArithCoh,
    get_overconvergent_class_matrices,
    get_overconvergent_class_quaternionic,
)
from .integrals import double_integral_zero_infty, integrate_H1
from .limits import find_optimal_embeddings, find_tau0_and_gtau, num_evals
from .sarithgroup import BigArithGroup_class
from .util import (
    Bunch,
    config_section_map,
    fwrite,
    get_heegner_params,
    quaternion_algebra_invariants_from_ramification,
    recognize_J,
)
