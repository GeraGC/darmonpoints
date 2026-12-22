import os
import sys

from Cython.Build import cythonize
from setuptools import Extension, setup

# The helpers of the build backend (see pyproject.toml)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_build"))
from darmonpoints_backend import _site_packages, sage_cython_version  # noqa: E402


def _package_dir(*parts):
    r"""
    The directory of the (sub)package ``parts`` (e.g. ``("sage", "libs",
    "flint")``), found by importing it or else in the ``site-packages``
    directories, or ``None``.
    """
    try:
        module = __import__(".".join(parts), fromlist=["__path__"])
        return list(module.__path__)[0]
    except ImportError:
        pass
    for d in _site_packages():
        path = os.path.join(d, *parts)
        if os.path.isdir(path):
            return path
    return None


def _include_dirs():
    r"""
    Directories with the PARI headers (both ``<pari.h>`` and ``<pari/pari.h>``
    styles are used), the cysignals headers, and ``flint_wrap.h`` (needed by
    the cimports from ``sage.libs.flint``).

    Override the PARI location with the environment variable ``PARI_PREFIX``.
    """
    prefix = os.environ.get("PARI_PREFIX", sys.prefix)
    dirs = [os.path.join(prefix, "include"), os.path.join(prefix, "include", "pari")]
    for parts in [("cysignals",), ("sage", "libs", "flint")]:
        path = _package_dir(*parts)
        if path is not None:
            dirs.append(path)
    return dirs


def _library_dirs():
    prefix = os.environ.get("PARI_PREFIX", sys.prefix)
    return [os.path.join(prefix, "lib")]


def _cython_include_path():
    r"""
    The directory containing the ``sage`` package (and ``cysignals``), so
    that Cython can resolve the (relative) cimports inside Sage's ``.pxd``
    files.
    """
    ans = []
    for parts in [("sage", "libs", "flint"), ("cysignals",)]:
        path = _package_dir(*parts)
        if path is not None:
            for _ in parts:
                path = os.path.dirname(path)
            if path not in ans:
                ans.append(path)
    if not ans:
        raise RuntimeError(
            "SageMath was not found: install darmonpoints from a Python "
            "environment with SageMath (for instance, an active conda "
            "environment with the sage package)"
        )
    return ans


def _check_cython_version():
    r"""
    Warn if the version of Cython differs from the one that built SageMath
    (see ``_build/darmonpoints_backend.py``): the extensions may then fail to
    import.
    """
    import Cython

    version = sage_cython_version()
    if version is not None and Cython.__version__ != version:
        sys.stderr.write(
            "WARNING: building darmonpoints with Cython %s, but SageMath was "
            "built with Cython %s; if importing darmonpoints fails, build it "
            "with Cython %s\n" % (Cython.__version__, version, version)
        )


_check_cython_version()
extensions = cythonize(
    os.path.join("darmonpoints", "**", "*.pyx"), include_path=_cython_include_path()
)
# The vendored Q-Quadratic library (darmonpoints/qquadratic/VENDORED.md): not a
# Python module, loaded by GP with install()
_QQ_DIR = os.path.join("darmonpoints", "qquadratic", "vendor")
extensions.append(
    Extension(
        "darmonpoints.qquadratic._libqquadratic",
        sources=[
            os.path.join(_QQ_DIR, "qq_%s.c" % name)
            for name in ["base", "bqf", "bqf_int", "geometry", "quat", "quat_int", "visual"]
        ],
        depends=[os.path.join(_QQ_DIR, "qquadraticdecl.h")],
        libraries=["pari"],
        extra_compile_args=["-O3", "-fno-strict-aliasing"],
    )
)
for ext in extensions:
    ext.include_dirs = list(ext.include_dirs) + _include_dirs()
    ext.library_dirs = list(ext.library_dirs) + _library_dirs()

setup(ext_modules=extensions)
