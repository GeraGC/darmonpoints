"""Conventions of the WP 2a1 modules and of their tests."""
import glob
import inspect
import os
import unittest

import sage.all  # noqa: F401

from darmonpoints.groups import element, hyperbolic, relations, words

from ._helpers import seed_of


class TestConventions(unittest.TestCase):
    def test_every_public_function_has_a_doctest(self):
        missing = []
        for mod in (words, element, relations, hyperbolic):
            for name in mod.__all__:
                obj = getattr(mod, name)
                members = [(name, obj)]
                if inspect.isclass(obj):
                    for k, v in vars(obj).items():
                        if not k.startswith("_"):
                            members.append((name + "." + k, getattr(v, "__func__", getattr(v, "fget", v))))
                missing += ["%s.%s" % (mod.__name__, k) for k, f in members if "sage: " not in (f.__doc__ or "")]
        self.assertEqual(missing, [])

    def test_seeds_do_not_depend_on_the_process(self):
        self.assertEqual(seed_of("D6_N1"), 3872761301)
        forbidden = "hash(" + "label)"
        for path in glob.glob(os.path.join(os.path.dirname(__file__), "*.py")):
            with open(path) as f:
                self.assertNotIn(forbidden, f.read(), path)


if __name__ == "__main__":
    unittest.main()
