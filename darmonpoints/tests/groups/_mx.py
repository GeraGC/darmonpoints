"""Helpers of the 2a3 tests: old/new matrix groups side by side and exact outcome comparison.

Exceptions: the new code raises a typed subclass where the old code used a bare ``assert`` (``AssertionError``), so
"same exception class" means: the same class, or (old ``AssertionError``) one of the typed subclasses of the new code.
"""
import random

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Integer, matrix

from darmonpoints.core.errors import MatrixGroupError, WordCheckError, WordProblemError
from darmonpoints.groups.element import GroupElement

TYPED_ASSERTIONS = (MatrixGroupError, WordProblemError, WordCheckError)

_CACHE = {}


def old_group(N, grouptype="PSL2"):
    from darmonpoints.arithgroup import ArithGroup_rationalmatrix

    key = ("old", str(N), grouptype)
    if key not in _CACHE:
        _CACHE[key] = ArithGroup_rationalmatrix(N, grouptype=grouptype)
    return _CACHE[key]


def new_group(N, grouptype="PSL2"):
    from darmonpoints.groups.matrix import MatrixGroup

    key = ("new", str(N), grouptype)
    if key not in _CACHE:
        _CACHE[key] = MatrixGroup(N, grouptype=grouptype)
    return _CACHE[key]


def fresh_pair(N, grouptype="PSL2"):
    """(old, new) built now, with empty caches (cached methods and instance caches start empty)."""
    from darmonpoints.arithgroup import ArithGroup_rationalmatrix
    from darmonpoints.groups.matrix import MatrixGroup

    return ArithGroup_rationalmatrix(N, grouptype=grouptype), MatrixGroup(N, grouptype=grouptype)


def outcome(f, *args, **kwargs):
    """('ok', value) or ('err', exception class)."""
    try:
        return ("ok", f(*args, **kwargs))
    except Exception as e:  # noqa: BLE001
        return ("err", type(e))


class Timeout(Exception):
    pass


def outcome_t(f, *args, seconds=2.0, **kwargs):
    """Like ``outcome`` but a call that runs longer than ``seconds`` gives ('timeout',) (the old ``find_fundom_rep`` loops
    forever on some inputs, see REPORT: the new port must loop on the same ones). Python-level loops only."""
    import signal

    def handler(signum, frame):
        raise Timeout()

    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return ("ok", f(*args, **kwargs))
    except Timeout:
        return ("timeout", None)
    except Exception as e:  # noqa: BLE001
        return ("err", type(e))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def exact_type_tree(x):
    if isinstance(x, (list, tuple)):
        return (type(x).__name__, [exact_type_tree(y) for y in x])
    if isinstance(x, GroupElement):
        return "GroupElement"
    # old group elements: compare by "is an element", not by their dynamic class
    if hasattr(x, "has_word_rep") and hasattr(type(x), "quaternion_rep"):
        return "GroupElement"
    try:
        return (type(x).__name__, repr(x.parent()))
    except AttributeError:
        return type(x).__name__


def elt_state(x):
    """What an element holds without computing anything lazily: (has word, word, has matrix, matrix)."""
    hw, hq = x.has_word_rep, x.has_quaternion_rep
    return (hw, list(x.word_rep) if hw else None, hq, x.quaternion_rep if hq else None)


def same_value(tc, a, b, msg=""):
    """a is the old value, b the new one: equal values, same types (elements: same state), same repr of scalars."""
    if isinstance(a, (list, tuple)):
        tc.assertIs(type(a), type(b), msg)
        tc.assertEqual(len(a), len(b), msg)
        for x, y in zip(a, b):
            same_value(tc, x, y, msg)
        return
    if isinstance(a, dict):
        tc.assertEqual(set(a), set(b), msg)
        for k in a:
            same_value(tc, a[k], b[k], msg)
        return
    if hasattr(a, "has_word_rep") and hasattr(type(a), "quaternion_rep"):
        tc.assertIsInstance(b, GroupElement, msg)
        sa, sb = elt_state(a), elt_state(b)
        tc.assertEqual(sa[:3], sb[:3], msg)
        if sa[3] is not None:
            tc.assertEqual(sa[3], sb[3], msg)
            tc.assertIs(sa[3].parent(), sb[3].parent(), msg)
            tc.assertEqual(sa[3].is_immutable(), sb[3].is_immutable(), msg)
        return
    tc.assertEqual(a, b, msg)
    tc.assertIs(type(a), type(b), msg)
    try:
        tc.assertIs(a.parent(), b.parent(), msg)
    except AttributeError:
        pass
    if hasattr(a, "is_immutable"):
        tc.assertEqual(a.is_immutable(), b.is_immutable(), msg)
    tc.assertEqual(repr(a), repr(b), msg)


def same_outcome(tc, o, n, msg=""):
    tc.assertEqual(o[0], n[0], (msg, o, n))
    if o[0] == "timeout":
        return
    if o[0] == "err":
        if o[1] is AssertionError:
            tc.assertTrue(n[1] is AssertionError or n[1] in TYPED_ASSERTIONS, (msg, o, n))
        else:
            tc.assertIs(o[1], n[1], (msg, o, n))
    else:
        same_value(tc, o[1], n[1], msg)


def random_word(r, ngens, maxlen):
    n = r.randint(0, maxlen)
    return [r.choice([-1, 1]) * r.randint(1, ngens) for _ in range(n)]


def random_element_matrix(r, G, maxlen=60):
    """A random product of generators (a matrix of Gamma_0(N)); same on old and new (reads the matrices only)."""
    Ugens = list(G.Ugens)
    x = G.B.one()
    for _ in range(r.randint(0, maxlen)):
        g = r.choice(Ugens)
        x = x * (g if r.random() < 0.5 else g**-1)
    if r.random() < 0.3:
        x = -x
    return x


def abelian_invariants_from(relmat):
    """The non-zero elementary divisors with the 1s dropped, then one 0 per free rank (binding correction 1)."""
    ngens = relmat.ncols()
    divs = [d for d in relmat.elementary_divisors() if d != 0]
    return [ZZ(d) for d in divs if d != 1] + [ZZ(0)] * (ngens - len(divs))
