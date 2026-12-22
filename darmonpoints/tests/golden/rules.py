"""Comparison rules of the golden corpus (PLAN.md 0a, G1 section 4.4).  Every later stage is tested under these.

    1  exact on stored presentations / stored Hecke representatives        -> exact_equal
    2  Jp, Jq, Jn are the cross-backend assertions                         -> cross_backend
    3  Jeven, Jodd, J0 only modulo the (p, 1, 1-p) unit lattice            -> unit_lattice
         (a different lift of the cycle moves (Jeven, Jodd, J0) by (C^(pn), C^n, C^((1-p)n)), C a unit; the
         invariants are Jp = Jeven J0 / Jodd and Jq = Jeven Jodd^(-p); epsilon_24 / epsilon_8 powers live here)
    4  a per-item recorded eps_cy^(+-24) factor, checked against an allowed set -> epsilon_factor
    5  global inversion x -> 1/x allowed in Hecke cases only               -> up_to_inversion
    6  digits are compared up to min(stored precisions)                    -> min_precision, agree_to_min_precision
    7  no exact lindep comparison for files from before d81fc5c (2026-11-16) -> lindep_exact_allowed

p-adic values are Sage p-adic elements (or elements of unramified extensions); nothing here starts Magma.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

LINDEP_FIX_COMMIT = "d81fc5c"                     # level-computations: "the returned polynomial is that of the value"
_CET = timezone(timedelta(hours=1))               # commit dates of the author's repositories: CET; naive strings are read as CET
LINDEP_FIX_DATE = datetime(2026, 11, 16, 18, 12, 6, tzinfo=_CET)
DEFAULT_ALLOWED_EPS_EXPONENTS = (0, 24, -24)      # eps_cy^k observed between PARI- and Magma-built groups (7_6_5)
MIN_DIGITS = 8                                    # floor of compared digits: a precision-3 pair never "agrees" (rule 6)

# Where each rule is enforced by a corpus item (the rest of the corpus only calls rules 1, 5 and 6).  Rules 2, 3 and 7
# have no corpus data to act on before Stage 1 (they need a PARI-built reference, WP 0c); they are unit-tested here.
RULES_ENFORCED_BY = {1: ["T0-*", "T1-01", "T1-02"], 2: [], 3: [], 4: ["T0-22 (empty observed set until a PARI-built reference exists)"],
                     5: ["T1-16 (hecke=False: no inversion)"], 6: ["T1-11..14", "T1-16", "T1-17", "SYN-E-01"], 7: []}


class RuleViolation(AssertionError):
    """A golden comparison failed."""


def _inf():
    from sage.all import infinity
    return infinity


def agree_digits(x, y):
    """Number of p-adic digits in which x and y agree: valuation of x - y relative to x (capped by the precisions).
    Returns the minimum of the absolute precisions of x and y when x - y is zero to that precision."""
    d = x - y
    cap = min(x.precision_absolute(), y.precision_absolute())
    if d.is_zero():
        return cap - x.valuation() if x.valuation() < cap else 0
    return min(d.valuation(), cap) - x.valuation()


def agree_abs(x, y):
    """Absolute digits: min(v(x - y), min absolute precision)."""
    d = x - y
    cap = min(x.precision_absolute(), y.precision_absolute())
    return cap if d.is_zero() else min(d.valuation(), cap)


def min_precision(*precisions):
    """Rule 6: the precision at which two (or more) stored values are compared."""
    ps = [int(p) for p in precisions if p is not None]
    if not ps:
        raise ValueError("no precision given")
    return min(ps)


def agree_to_min_precision(x, y, stored_precisions=(), margin=0, what="", min_digits=MIN_DIGITS):
    """Rule 6: x == y modulo p^(min(precisions) - margin); the precisions default to those of x and y. The compared
    precision must be at least ``min_digits`` (a low-precision pair is a violation, not a pass).
    Returns the number of agreeing digits."""
    N = min_precision(x.precision_absolute(), y.precision_absolute(), *stored_precisions) - margin
    if N < min_digits:
        raise RuleViolation(f"{what}: only {N} digits to compare (floor {min_digits})")
    n = agree_abs(x, y)
    if n < N:
        raise RuleViolation(f"{what}: agreement {n} < required {N} digits")
    return n


def exact_equal(a, b, what=""):
    """Rule 1: exact equality of stored presentations / stored Hecke representatives (nested lists, dicts, strings,
    integers, rationals, matrices). No tolerance."""
    if a != b:
        raise RuleViolation(f"{what}: stored data differ")
    return True


def cross_backend(new, ref, p, N=None, names=("Jp", "Jq"), what=""):
    """Rule 2: the lift-free values Jp, Jq (and Jn when given) agree up to the min of the precisions (rule 6).
    ``new``, ``ref``: dicts name -> p-adic. Roots of unity are NOT absorbed: they are part of the claim (56-57 digits
    at 7_6_5 across backends). Returns {name: digits}."""
    out = {}
    for nm in names:
        if nm not in new or nm not in ref:
            continue
        n = agree_abs(new[nm], ref[nm]) - new[nm].valuation()
        need = (N if N is not None else min_precision(new[nm].precision_absolute(), ref[nm].precision_absolute())) \
            - new[nm].valuation()
        if n < need:
            raise RuleViolation(f"{what}: {nm} agrees to {n} relative digits, need {need}")
        out[nm] = int(n)
    if not out:
        raise RuleViolation(f"{what}: none of {names} present")
    return out


def lift_free(Jeven, Jodd, J0, p):
    """(Jp, Jq) = (Jeven J0 / Jodd, Jeven Jodd^(-p)): the invariants of the (p, 1, 1-p) lattice."""
    return {"Jp": Jeven * J0 / Jodd, "Jq": Jeven / Jodd ** int(p)}


def unit_lattice(new, ref, p, N=None, what="", eps=None, allowed=DEFAULT_ALLOWED_EPS_EXPONENTS):
    """Rule 3: the triples (Jeven, Jodd, J0) of ``new`` and ``ref`` differ by (C^(pn), C^n, C^((1-p)n)) with C a unit:
    with r_x = new_x / ref_x, r_even = r_odd^p and r_0 = r_odd^(1-p), r_odd a unit. Returns the unit r_odd.
    If ``eps`` (the fundamental unit of the cycle field) is given, r_odd must also be eps^k with k in ``allowed``
    (epsilon_24 / epsilon_8 powers): a unit that is consistent across the three values but is no such power fails.
    ``new``, ``ref``: dicts with Jeven, Jodd, J0."""
    r = {k: new[k] / ref[k] for k in ("Jeven", "Jodd", "J0")}
    ro = r["Jodd"]
    if ro.valuation() != 0:
        raise RuleViolation(f"{what}: Jodd ratio is not a unit (valuation {ro.valuation()})")
    cap = min(r[k].precision_absolute() for k in r)
    N = cap if N is None else min(N, cap)
    e = agree_abs(r["Jeven"], ro ** int(p))
    z = agree_abs(r["J0"], ro ** (1 - int(p)))
    if N < MIN_DIGITS:
        raise RuleViolation(f"{what}: only {N} digits to compare (floor {MIN_DIGITS})")
    if e < N or z < N:
        raise RuleViolation(f"{what}: not in the (p,1,1-p) lattice: even {e}, J0 {z}, need {N}")
    if eps is not None:
        epsilon_factor(ro, eps, allowed=allowed, N=N, what=what + " (r_odd)")
    return ro


def epsilon_factor(ratio, eps, allowed=DEFAULT_ALLOWED_EPS_EXPONENTS, recorded=None, N=None, what=""):
    """Rule 4: ratio = eps^k (modulo p^N) for some k in ``allowed``; if ``recorded`` is given k must equal it.
    ``eps``: the fundamental unit of the cycle field (cy), embedded. Returns k. Fails if outside the allowed set."""
    cap = ratio.precision_absolute() if N is None else N
    if cap < MIN_DIGITS:
        raise RuleViolation(f"{what}: only {cap} digits to compare (floor {MIN_DIGITS})")
    for k in sorted(allowed, key=abs):
        if agree_abs(ratio, eps ** k) >= cap:
            if recorded is not None and k != recorded:
                raise RuleViolation(f"{what}: factor eps^{k} differs from the recorded eps^{recorded}")
            return k
    raise RuleViolation(f"{what}: ratio is not eps^k for k in {sorted(allowed)}")


def up_to_inversion(new, ref, hecke, cmp, what=""):
    """Rule 5: ``cmp(new, ref)`` or, in Hecke cases only (``hecke`` true), ``cmp(1/new, ref)``. Returns False if the
    direct comparison held, True if the inverted one was needed. Raises RuleViolation otherwise."""
    try:
        cmp(new, ref)
        return False
    except RuleViolation as e:
        if not hecke:
            raise
        try:
            cmp(1 / new, ref)
            return True
        except RuleViolation:
            raise RuleViolation(f"{what}: neither new nor 1/new matches ({e})")


def lindep_exact_allowed(provenance):
    """Rule 7: an exact comparison of a lindep (polynomial / relation) is allowed only for files written by code at or
    after d81fc5c. ``provenance``: dict with 'commit_date' (datetime or ISO string, date of the producing
    level-computations commit) or 'generic_data' holding it; files with no provenance count as old."""
    d = provenance.get("commit_date") if provenance else None
    if d is None:
        return False
    if isinstance(d, str):
        d = datetime.fromisoformat(d.replace("Z", "+00:00"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=_CET)
    return d >= LINDEP_FIX_DATE


def require_lindep_exact(provenance, what=""):
    if not lindep_exact_allowed(provenance):
        raise RuleViolation(f"{what}: file predates {LINDEP_FIX_COMMIT}; no exact lindep comparison (rule 7)")
