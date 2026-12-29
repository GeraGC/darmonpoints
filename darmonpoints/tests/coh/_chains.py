"""Shared helpers of the divisor and chain tests (WP 3a part ii): embeddings, and the oracle of the divisor cap rule."""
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


def same_divisor(case, newD, oldD, where, stats=None):
    """``newD`` (new class, one working precision) equals the old divisor ``oldD`` capped to that precision."""
    case.assertEqual(type(newD).__name__, "Divisor", where)
    N = newD.working_precision()
    seen = getattr(case, "seen", None)
    if seen is not None:  # pinned by the caller: the comparison below alone accepts any loss of precision
        seen.append(N)
    Div = newD.parent()
    case.assertIn({pt_prec(P) for P, _ in newD if pt_prec(P) != Infinity}, [{N}, set()], where)
    ref = Div(old_pairs(oldD)).capped(N)
    case.assertEqual(newD._data, ref._data, (where, N, newD.value(), oldD.value()))
    if len(ref._data) and N != Infinity:
        lost = max((pt_prec(P) - N for P, _ in oldD if pt_prec(P) != Infinity), default=0)
        old_min = min([pt_prec(P) for P, _ in oldD if pt_prec(P) != Infinity], default=N)
        if stats is not None:
            stats["below old minimum"] = stats.get("below old minimum", 0) + int(N < old_min)
            stats["max below old minimum"] = max(stats.get("max below old minimum", 0), old_min - N)
            stats["min old"] = min(stats.get("min old", old_min), old_min)
        if stats is not None:
            stats["divisors"] = stats.get("divisors", 0) + 1
            stats["lowered"] = stats.get("lowered", 0) + int(lost > 0)
            stats["max_lost"] = max(stats.get("max_lost", 0), lost)
            stats["min_N"] = min(stats.get("min_N", N), N)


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
