"""Shared helpers of the divisor and chain tests (WP 3a part ii): embeddings, and the oracle of the divisor precision rule."""
import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Qp, Qq, fundamental_discriminant, kronecker_symbol

from ._helpers import level_pair, rng, seed_of  # noqa: F401

PREC = 20
_CACHE = {}


def old_pairs(D):
    return [(n, P) for P, n in D]


def pt_prec(P):
    f = getattr(P, "precision_absolute", None)
    return Infinity if f is None else f()


def min_prec(D):
    return min([pt_prec(P) for P, _ in D], default=Infinity)


def flat_divisor(D):
    return [(str(P), str(pt_prec(P)), int(n)) for P, n in D]


def same_divisor(case, newD, oldD, where):
    """``newD`` (new class) = the old divisor ``oldD``: the same points in the same order with the same precisions (no
    capping inside computations), and a working precision that claims no more than any of them."""
    case.assertEqual(type(newD).__name__, "Divisor", where)
    case.assertEqual(flat_divisor(newD), flat_divisor(oldD), where)
    case.assertLessEqual(newD.working_precision(), min_prec(newD), where)


def candidates(level, split):
    """Fundamental discriminants for the level; ``split``: whether p splits (needed on Gpn) or is inert (Gn)."""
    p, DB, N = level
    for D in range(2, 600):
        if D != fundamental_discriminant(D) or kronecker_symbol(D, p) != (1 if split else -1):
            continue
        if any(kronecker_symbol(D, l) == 1 for l, _ in ZZ(DB).factor()):
            continue
        if any(kronecker_symbol(D, l) == -1 for l, _ in ZZ(N).factor()):
            continue
        yield D


def embedding(label_, level, old, new, split):
    """``(D, gamma_old, gamma_new, tau)`` from ``embed_order`` on the old and new group (checked to agree). The old
    group is given the quadratic embedding of the new one (the old restored groups would ask Magma for it)."""
    key = (label_, split)
    if key not in _CACHE:
        from darmonpoints.core.errors import NoSuchElementError

        p = level[0]
        for D in candidates(level, split):
            try:
                mu = new.compute_quadratic_embedding(D)
            except NoSuchElementError:
                continue
            g_new, tau_new = new.embed_order(p, D, PREC, outfile="/dev/null", quadratic_embedding=mu)
            g_old, tau_old = old.embed_order(p, D, PREC, outfile="/dev/null", quadratic_embedding=old.B(list(mu)))
            assert g_new.quaternion_rep == g_old.quaternion_rep, (label_, D)
            assert str(tau_new) == str(tau_old), (label_, D)
            _CACHE[key] = (D, g_old, g_new, tau_old)
            break
        else:
            raise AssertionError("no embedding found for %s" % label_)
    return _CACHE[key]
