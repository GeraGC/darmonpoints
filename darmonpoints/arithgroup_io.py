"""Old name of :mod:`darmonpoints.groups.store` (kept so that existing imports keep working).

This module *is* ``darmonpoints.groups.store``: the same module object, with every public and private name.
"""

import sys

from .groups import store as _store

sys.modules[__name__] = _store
