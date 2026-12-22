r"""
No entry point of the Darmon-point / Darmon-Vonk path starts Magma when it is forbidden (WP 0h).

The ``Magma`` class of Sage is replaced by a trap that raises, so that any attempt to start a session fails
the test. The stored group of level 3_10_1 (read from the level-computations store, which must be on the
path; the tests are skipped otherwise) is the Magma-built one that used to reach Magma through
``get_hecke_reps`` (cycle smoothing, homology kernel).

Run with ``python -m unittest darmonpoints.tests.test_magma_free`` (about 1 minute).
"""
import os
import unittest
from contextlib import contextmanager


class MagmaStarted(Exception):
    pass


@contextmanager
def magma_trap(forbid):
    import sage.interfaces.magma as sm

    old_cls = sm.Magma
    old_env = os.environ.get("DARMONPOINTS_FORBID_MAGMA")

    def trap(*args, **kwds):
        raise MagmaStarted("a Magma session was started")

    sm.Magma = trap
    if forbid:
        os.environ["DARMONPOINTS_FORBID_MAGMA"] = "1"
    else:
        os.environ.pop("DARMONPOINTS_FORBID_MAGMA", None)
    try:
        yield
    finally:
        sm.Magma = old_cls
        if old_env is None:
            os.environ.pop("DARMONPOINTS_FORBID_MAGMA", None)
        else:
            os.environ["DARMONPOINTS_FORBID_MAGMA"] = old_env


def _load(p, D, N):
    import arith_group_store as ags

    return ags.load_arith_group(p, D, N, magma=None)


class TestMagmaFree(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import arith_group_store  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("level-computations is not on the path")

    def _entry_points(self, use_magma):
        from sage.all import QQ, ZZ, EllipticCurve, sage_eval
        from darmonpoints.cohomology_arithmetic import ArithCoh
        from darmonpoints.darmonpoints import construct_homology_cycle
        from darmonpoints.homology import get_homology_kernel

        extra = {} if use_magma is None else {"use_magma": use_magma}
        G = _load(3, 10, 1)
        Gn, Gpn = G.large_group(), G.small_group()
        for H in (Gn, Gpn):
            reps = H.get_hecke_reps(7, **extra)
            self.assertEqual(len(reps), 8)
        E = EllipticCurve("30a1")
        Coh = ArithCoh(G)
        ker = get_homology_kernel(G, hecke_data=[(7, QQ["x"]([-E.ap(7), 1]))], **extra)
        self.assertEqual(len(ker), 2)
        # the stored optimal embedding of discriminant 53 (embed_order would search for one)
        import data_management as dm

        vec = dm.retrieve_data("EMB", dm.embeddings_id(10, 1, 53))["embeddings"][0]
        mu = 2 * Gn.B(sage_eval(str(vec))) - (53 % 2)
        cycle, nn, ell = construct_homology_cycle(
            3, G, 53, 30, lambda q: Coh.hecke_matrix(q, **extra).minpoly(), elliptic_curve=E,
            quadratic_embedding=mu, **extra
        )
        self.assertTrue(cycle.is_cycle())

    def test_forbidden_defaults(self):
        with magma_trap(forbid=True):
            self._entry_points(None)

    def test_explicit_use_magma_false(self):
        with magma_trap(forbid=False):
            self._entry_points(False)

    def test_trap_is_live(self):
        r"""The trap works: asking for Magma explicitly with Magma allowed reaches it."""
        with magma_trap(forbid=False):
            G = _load(3, 10, 1)
            from darmonpoints.groups.store import MagmaForbiddenError

            # the stored group has no session of its own: asking for one reaches the trap (or the
            # "no oracle Magma set" error of the store), never a real Magma
            with self.assertRaises((MagmaStarted, MagmaForbiddenError)):
                G.large_group().element_of_norm(11, use_magma=True)


class TestStoredHint(unittest.TestCase):
    r"""The stored g0 hint of the small group is used only when Magma is forbidden or absent."""

    def _group_with_hint(self):
        from sage.all import QQ, set_random_seed
        from darmonpoints.sarithgroup import ArithGroup

        set_random_seed(2000000)
        G = ArithGroup(QQ, 6, None, 5)
        reps = G.get_hecke_reps(11, use_magma=False)
        hint = reps[1]
        G.get_hecke_reps.clear_cache()
        G.__dict__["_stored_hecke_g0_hints"] = {11: (hint,)}
        return G, reps, hint

    def test_hint_used_when_forbidden(self):
        G, reps, hint = self._group_with_hint()
        with magma_trap(forbid=True):
            got = G.get_hecke_reps(11)
        self.assertEqual(got[0], hint)

    def test_hint_not_used_when_allowed(self):
        r"""Magma allowed and a session: element_of_norm is asked (with use_magma=True), the hint is ignored."""
        G, reps, hint = self._group_with_hint()
        calls = []
        orig = G.element_of_norm

        def recording(l, use_magma=True, **kwds):
            calls.append((l, use_magma))
            return orig(l, use_magma=False, **kwds)  # stands for Magma's answer

        G.element_of_norm = recording
        G.__dict__["magma"] = object()  # a session (never used: the Magma class is the recording stub)
        with magma_trap(forbid=False):
            got = G.get_hecke_reps(11)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], True)
        self.assertEqual(got[0], reps[0])
        self.assertNotEqual(got[0], hint)

    def test_small_group_hint_on_stored_561(self):
        r"""Stored 5_6_1 (hecke_reps in the v2 store): a hint is g0 of Gpn, the reps are valid, no Magma."""
        from sage.all import ZZ
        from darmonpoints.groups.store import validate_hecke_reps

        try:
            import arith_group_store as ags
        except ImportError:
            raise unittest.SkipTest("level-computations is not on the path")
        root = os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")
        if not os.path.isdir(root):
            raise unittest.SkipTest("v2 store not found")
        from pathlib import Path

        with magma_trap(forbid=True):
            G = ags.load_arith_group(5, 6, 1, magma=None, roots=[Path(root)])
            Gn, Gpn = G.large_group(), G.small_group()
            self.assertIsNot(Gn, Gpn)
            hints = Gpn.__dict__.get("_stored_hecke_g0_hints") or {}
            self.assertTrue(hints)
            chosen = {}
            for l in sorted(hints):
                g0 = Gpn._stored_hecke_g0(l)
                if g0 is not None:
                    chosen[l] = g0
            self.assertTrue(
                chosen,
                "no stored representative lies in the order of Gpn for any l: the seeding is a no-op",
            )
            l = sorted(chosen)[0]
            reps = Gpn.get_hecke_reps(l)
            self.assertEqual(reps[0], chosen[l])
            validate_hecke_reps(Gpn, l, reps, full=True)
            for r in reps:
                self.assertEqual(r.reduced_norm(), ZZ(l))
            print("5_6_1 Gpn hints in order for l in", sorted(chosen), "of", sorted(hints))


if __name__ == "__main__":
    unittest.main()
