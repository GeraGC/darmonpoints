"""Shared helpers of the ``fields`` tests."""
import importlib
import unittest


def lc_module(name):
    """A module of level-computations (``LC`` on PYTHONPATH); the test is skipped without it, unless
    COMPAT_REQUIRE_LC is set."""
    import os

    try:
        return importlib.import_module(name)
    except ImportError as e:
        if os.environ.get("COMPAT_REQUIRE_LC"):
            raise
        raise unittest.SkipTest(f"level-computations is not importable: {e}")


def outcome(f, *args, **kwargs):
    """``("ok", value)`` or ``("error", exception class name)``."""
    try:
        return "ok", f(*args, **kwargs)
    except Exception as e:
        return "error", type(e).__name__
