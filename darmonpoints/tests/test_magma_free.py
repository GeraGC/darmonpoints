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


if __name__ == "__main__":
    unittest.main()
