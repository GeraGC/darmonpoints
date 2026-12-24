"""Conventions of the WP 2a2 modules: every public function and method has a doctest (the walker of 2a1's
``test_api`` for the new modules)."""
import inspect
import unittest

import sage.all  # noqa: F401

from darmonpoints.groups import base
from darmonpoints.groups import fuchsian
from darmonpoints.groups import _algdep
from darmonpoints.groups.fuchsian import _afuch, _codec, _worda, domain


class TestConventions(unittest.TestCase):
    def test_every_public_function_has_a_doctest(self):
        missing = []
        for mod, names in (
            (base, base.__all__),
            (fuchsian, fuchsian.__all__),
            (domain, domain.__all__),
            (_worda, ["word_rep_angular"]),
            (_afuch, ["group_data", "word_problem"]),
            (_algdep, ["our_algdep"]),
        ):
            for name in names:
                obj = getattr(mod, name)
                members = [(name, obj)]
                if inspect.isclass(obj):
                    for k, v in vars(obj).items():
                        if not k.startswith("_") or k in ("__call__",):
                            members.append((name + "." + k, getattr(v, "__func__", getattr(v, "fget", v))))
                        elif k in ("_splitting_at_infinity", "_point_past_vertex", "_set_order", "_get_O_basis", "_get_basis_invmat",
                                   "_quaternion_to_list", "_is_in_order", "_denominator", "_denominator_valuation", "_calculate_relation",
                                   "_basis_order", "_init_nf", "_splitting_at_infinity_b", "_get_word_rep_b", "_find_fundom_rep_greedy",
                                   "_init_geometric_data"):
                            members.append((name + "." + k, v))
                missing += ["%s.%s" % (mod.__name__, k) for k, f in members if "sage: " not in (f.__doc__ or "")]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
