import pickle
import unittest

import sage.all  # noqa: F401
from sage.rings.padics.precision_error import PrecisionError as SagePrecisionError

import darmonpoints.arithgroup_io as gio
from darmonpoints.core import errors
from darmonpoints.groups import store


class TestErrors(unittest.TestCase):
    def test_identity(self):
        for name in ("StoredGroupMismatch", "MagmaForbiddenError"):
            self.assertIs(getattr(store, name), getattr(errors, name))
            self.assertIs(getattr(gio, name), getattr(errors, name))

    def test_bases_and_names(self):
        self.assertEqual(errors.StoredGroupMismatch.__bases__, (ValueError,))
        self.assertEqual(errors.MagmaForbiddenError.__bases__, (RuntimeError,))
        self.assertTrue(issubclass(errors.PrecisionError, SagePrecisionError))
        self.assertTrue(issubclass(errors.Timeout, RuntimeError))
        self.assertEqual(errors.MagmaForbiddenError.__module__, "darmonpoints.groups.store")
        self.assertEqual(errors.OrderMismatchError.__bases__, (ValueError,))

    def test_pickle(self):
        for cls in (errors.StoredGroupMismatch, errors.MagmaForbiddenError, errors.PrecisionError, errors.Timeout):
            e = pickle.loads(pickle.dumps(cls("x")))
            self.assertIs(type(e), cls)
