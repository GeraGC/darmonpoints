"""WP 2a4: the new test modules leave PARI's random generator as they found it. The old groups of other modules draw random
Eichler orders and maximal orders from the shared generator (an unseeded ``eichler_order_matrix``), so a module that
consumed or re-seeded it would change the presentations (and the per-function counts) of the modules that run after it."""
import sage.all  # noqa: F401
from sage.libs.pari import pari

_STATE = {}


def save(name):
    _STATE[name] = pari.getrand()


def restore(name):
    pari.setrand(_STATE.pop(name))
